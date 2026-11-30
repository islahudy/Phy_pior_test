"""Paired task/reference rollouts and exact-budget training-only simulator collection."""
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from .models import effect_tensor
from physical_prior.collection import atomic_json
from physical_prior.task_data import goal_encoding
from physical_prior.task_evaluation import _environment
from physical_prior.validation import sha256_file


def oracle_effect(current, reference_start, reference_end, mode):
    if mode not in ('feedback', 'fixed'):
        raise ValueError('unknown oracle')
    return effect_tensor(current if mode == 'feedback' else reference_start, reference_end)


@torch.inference_mode()
def evaluate(policy, data, split, output=None, oracle=None):
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    policy = deepcopy(policy).cpu().eval() if policy is not None else None
    bank = data.bank(split)
    arrays, goals = bank['arrays'], bank['arrays']['goals']
    if (oracle or policy.mode == 'reference') and np.any(arrays['lengths'] != 200):
        raise ValueError('reference evaluation requires complete 200-step episodes; padding is not a goal')
    count = len(goals)
    states = np.zeros((count, 201, 18), np.float32)
    actions = np.zeros((count, 200, 3), np.float32)
    lengths = np.zeros(count, np.int64)
    active = np.ones(count, bool)
    invalid, nonfinite, success = (np.zeros(count, bool) for _ in range(3))
    consecutive = np.zeros(count, np.int64)
    encoded = torch.tensor(np.asarray([goal_encoding(g) for g in goals]))
    envs = []
    try:
        for i, meta in enumerate(bank['episodes']):
            env = _environment(data, bank)
            envs.append(env)
            env.reset(seed=0)
            env.restore_state(meta['initial_snapshot'])
            states[i, 0] = env._observation()
        for start in range(0, 200, 10):
            ids = np.flatnonzero(active)
            if not len(ids):
                break
            current = torch.from_numpy(states[ids, start])
            reference = torch.tensor(arrays['states'][ids, start + 1:start + 11], dtype=torch.float32)
            if oracle == 'replay':
                commands = arrays['actions'][ids, start:start + 10]
            elif oracle:
                initial = torch.tensor(arrays['states'][ids, start], dtype=torch.float32)
                commands = policy.inverse_chunk(current, oracle_effect(current, initial, reference[:, -1], oracle)).numpy()
            else:
                condition = reference if policy.mode == 'reference' else encoded[ids]
                commands = policy(current, condition).numpy()
            for i, command in zip(ids, commands):
                if not np.isfinite(command).all():
                    invalid[i] = nonfinite[i] = True
                    active[i] = False
                    continue
                for offset, action in enumerate(command):
                    t = start + offset
                    state, _, terminated, truncated, info = envs[i].step(action)
                    states[i, t + 1], actions[i, t], lengths[i] = state, info['applied_action'], t + 1
                    finite = bool(np.isfinite(state).all())
                    invalid[i] |= bool(info['invalid_state']) or not finite
                    nonfinite[i] |= not finite
                    error = np.linalg.norm(state[10:12] - goals[i]) if finite else np.inf
                    consecutive[i] = consecutive[i] + 1 if error <= .01 else 0
                    success[i] = consecutive[i] >= 5 and not invalid[i]
                    if success[i] or terminated or truncated or invalid[i]:
                        active[i] = False
                        break
        rows = []
        for i, meta in enumerate(bank['episodes']):
            n = int(lengths[i])
            terminal = states[i, n]
            error = float(np.linalg.norm(terminal[10:12] - goals[i])) if np.isfinite(terminal).all() else None
            rows.append(dict(reset_seed=meta['initial_snapshot']['reset_seed'], success=bool(success[i]),
                             invalid=bool(invalid[i]), nonfinite=bool(nonfinite[i]), steps=n,
                             timeout=bool(n == 200 and not success[i] and not invalid[i]), position_error_m=error,
                             action_difference_mse=float(np.mean(np.diff(actions[i, :n], axis=0) ** 2)) if n > 1 else 0.))
            states[i, n + 1:] = terminal
        errors = [r['position_error_m'] for r in rows if r['position_error_m'] is not None]
        result = dict(split=split, data_fingerprint=data.fingerprint, protocol=data.manifest['protocol'],
                      interface='reference' if oracle or policy.mode == 'reference' else 'terminal_goal',
                      oracle=oracle, count=count, success_rate=float(success.mean()), invalid_rate=float(invalid.mean()),
                      nonfinite_rate=float(nonfinite.mean()), timeout_rate=float(np.mean([r['timeout'] for r in rows])),
                      position_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                      finite_error_count=len(errors), mean_steps=float(lengths.mean()), simulator_steps=int(lengths.sum()),
                      seconds=time.perf_counter() - began, episodes=rows)
        if output is not None:
            np.savez_compressed(Path(output) / 'trajectories.npz', states=states, actions=actions, lengths=lengths, goals=goals)
            result['trajectories_hash'] = sha256_file(Path(output) / 'trajectories.npz')
            atomic_json(Path(output) / 'summary.json', result)
        return result
    finally:
        for env in envs:
            env.close()


@torch.inference_mode()
def collect_online(policy, data, budget, seed, output):
    """Log partial/invalid chunks too, but exclude them from forward fitting."""
    if budget <= 0 or Path(output).exists():
        raise ValueError('positive budget and fresh output required')
    policy = deepcopy(policy).cpu().eval()
    bank = data.bank('train')
    if np.any(bank['arrays']['lengths'] != 200):
        raise ValueError('online reference collection requires complete 200-step episodes')
    env = _environment(data, bank)
    env.reset(seed=0)
    rng = np.random.default_rng(seed)
    total, phase, ordinal = 0, 200, -1
    traces, commands, lengths, invalid, resets, starts = [], [], [], [], [], []
    try:
        while total < budget:
            if phase >= 200:
                ordinal = int(rng.integers(len(bank['episodes'])))
                env.restore_state(bank['episodes'][ordinal]['initial_snapshot'])
                phase = 0
            initial = env._observation()
            reference = bank['arrays']['states'][ordinal, phase + 1:phase + 11]
            command = policy(torch.tensor(initial[None]), torch.tensor(reference[None], dtype=torch.float32))[0].numpy()
            command = np.clip(command + rng.normal(0., .02, command.shape), -1, 1).astype(np.float32)
            if not np.isfinite(command).all():
                raise FloatingPointError('nonfinite online action')
            rows, applied, bad = [initial], [], False
            starts.append(phase)
            for action in command[:min(10, budget - total)]:
                state, _, term, trunc, info = env.step(action)
                rows.append(state)
                applied.append(info['applied_action'])
                total += 1
                phase += 1
                bad |= bool(info['invalid_state']) or not np.isfinite(state).all()
                if term or trunc or bad:
                    phase = 200
                    break
            n = len(applied)
            lengths.append(n)
            invalid.append(bad)
            resets.append(bank['episodes'][ordinal]['initial_snapshot']['reset_seed'])
            rows.extend([rows[-1].copy() for _ in range(10 - n)])
            applied.extend([np.zeros(3, np.float32) for _ in range(10 - n)])
            traces.append(rows)
            commands.append(applied)
        valid = (np.asarray(lengths) == 10) & ~np.asarray(invalid) & np.isfinite(traces).all((1, 2))
        np.savez_compressed(output, states=np.asarray(traces, np.float32), actions=np.asarray(commands, np.float32),
                            lengths=lengths, invalid=invalid, valid=valid, reset_seeds=resets, reference_starts=starts)
        return dict(simulator_steps=total, reset_seeds=sorted(set(resets)), valid_chunks=int(valid.sum()),
                    artifact_hash=sha256_file(output), collection_seed=seed)
    finally:
        env.close()
