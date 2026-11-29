"""Paired L1 task rollouts with per-control-step success and failure accounting."""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from physical_prior.collection import atomic_json
from physical_prior.env import PlanarPushEnv
from physical_prior.task_data import goal_encoding
from physical_prior.validation import sha256_file


def success_step(errors, invalid=False):
    if invalid:
        return None
    consecutive = 0
    for step, error in enumerate(errors, 1):
        consecutive = consecutive + 1 if np.isfinite(error) and error <= .01 else 0
        if consecutive >= 5:
            return step
    return None


def _environment(data, bank):
    return PlanarPushEnv(config=bank['info']['environment_config'], model_path=data.manifest['model_path'])


def effect_diagnostics(effects, lengths, bounds, support_low, support_high):
    commands = np.asarray([effects[i, t] for i, n in enumerate(lengths) for t in range((int(n) + 9) // 10)])
    if not len(commands):
        return {'commands': 0}
    finite = np.isfinite(commands).all(1)
    commands = commands[finite]
    width = np.maximum(np.asarray(bounds['high']) - bounds['low'], 1e-8)
    edge = np.minimum(commands - bounds['low'], bounds['high'] - commands) / width
    outside = ((commands < support_low) | (commands > support_high)).any(1)
    return {'commands': int(len(finite)), 'finite_commands': int(finite.sum()),
            'outside_p2_support_fraction': float(outside.mean()) if len(commands) else None,
            'task_bound_saturation_fraction': float((edge < .001).mean()) if len(commands) else None,
            'scope': 'empirical per-dimension training bounds; membership is not joint support or reachability'}


@torch.inference_mode()
def evaluate_task(policy, data, split, output=None, support=None):
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    policy = deepcopy(policy).cpu().eval()
    bank = data.bank(split)
    goals = bank['arrays']['goals']
    count = len(goals)
    envs, states, actions = [], np.zeros((count, 201, 18), np.float32), np.zeros((count, 200, 3), np.float32)
    effects = np.full((count, 20, 5), np.nan, np.float32)
    lengths = np.zeros(count, np.int64)
    active, invalid, nonfinite, success = np.ones(count, bool), np.zeros(count, bool), np.zeros(count, bool), np.zeros(count, bool)
    consecutive = np.zeros(count, np.int64)
    encoded = np.asarray([goal_encoding(goal) for goal in goals])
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
            goal = torch.from_numpy(encoded[ids])
            commands = policy(current, goal).numpy()
            if policy.method != 'B0-direct':
                effects[ids, start // 10] = policy.effects(current, goal).numpy()
            for i, command in zip(ids, commands):
                if not np.isfinite(command).all():
                    invalid[i] = nonfinite[i] = True
                    active[i] = False
                    continue
                for offset, action in enumerate(command):
                    t = start + offset
                    state, _, terminated, truncated, info = envs[i].step(action)
                    states[i, t + 1], actions[i, t] = state, info['applied_action']
                    lengths[i] = t + 1
                    finite = bool(np.isfinite(state).all())
                    invalid[i] |= bool(info['invalid_state']) or not finite
                    nonfinite[i] |= not finite
                    distance = np.linalg.norm(state[10:12] - goals[i]) if finite else np.inf
                    consecutive[i] = consecutive[i] + 1 if distance <= .01 else 0
                    success[i] = consecutive[i] >= 5 and not invalid[i]
                    if success[i] or terminated or truncated or invalid[i]:
                        active[i] = False
                        break
        rows = []
        for i, meta in enumerate(bank['episodes']):
            length = int(lengths[i])
            terminal = states[i, length]
            finite = bool(np.isfinite(terminal).all())
            error = float(np.linalg.norm(terminal[10:12] - goals[i])) if finite else None
            actual = actions[i, :length]
            rows.append({'reset_seed': meta['initial_snapshot']['reset_seed'], 'success': bool(success[i]),
                         'invalid': bool(invalid[i]), 'nonfinite': bool(nonfinite[i]), 'steps': length,
                         'timeout': bool(length == 200 and not success[i] and not invalid[i]),
                         'position_error_m': error, 'saturation_fraction': float(np.mean(np.abs(actual) >= .999)) if length else 0.,
                         'action_difference_mse': float(np.mean(np.diff(actual, axis=0) ** 2)) if length > 1 else 0.})
            states[i, length + 1:] = terminal
        errors = [r['position_error_m'] for r in rows if r['position_error_m'] is not None]
        report = {'split': split, 'data_fingerprint': data.fingerprint, 'count': count,
                  'protocol': data.manifest['protocol'], 'oracle': False,
                  'policy_inputs': 'current state18 and numeric goal7 only',
                  'success_rate': float(success.mean()), 'invalid_rate': float(invalid.mean()),
                  'nonfinite_rate': float(nonfinite.mean()), 'timeout_rate': float(np.mean([r['timeout'] for r in rows])),
                  'position_rmse_m': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                  'finite_error_count': len(errors), 'mean_steps': float(lengths.mean()),
                  'simulator_steps': int(lengths.sum()), 'seconds': time.perf_counter() - began,
                  'saturation_fraction': float(np.mean([r['saturation_fraction'] for r in rows])),
                  'action_difference_mse': float(np.mean([r['action_difference_mse'] for r in rows])), 'episodes': rows}
        if policy.method != 'B0-direct' and support is not None:
            bounds = {k: getattr(policy, f'effect_{k}').numpy() for k in ('low', 'high')}
            report['effect_diagnostics'] = effect_diagnostics(effects, lengths, bounds, support['min'], support['max'])
        if output is not None:
            np.savez_compressed(Path(output) / 'trajectories.npz', states=states, actions=actions,
                                effects=effects, lengths=lengths, goals=goals)
            report['trajectories_hash'] = sha256_file(Path(output) / 'trajectories.npz')
            atomic_json(Path(output) / 'summary.json', report)
        return report
    finally:
        for env in envs:
            env.close()


def audit_expert_replay(data, split):
    """Replay all original actions, including after task success, to audit full trajectories."""
    bank = data.bank(split)
    arrays = bank['arrays']
    env = _environment(data, bank)
    env.reset(seed=0)
    rows, maximum = [], 0.
    try:
        for i, meta in enumerate(bank['episodes']):
            env.restore_state(meta['initial_snapshot'])
            maximum = max(maximum, float(np.max(np.abs(env._observation() - arrays['states'][i, 0]))))
            errors, invalid, first_success = [], False, None
            for t in range(int(arrays['lengths'][i])):
                state, _, terminated, truncated, info = env.step(arrays['actions'][i, t])
                maximum = max(maximum, float(np.max(np.abs(state - arrays['states'][i, t + 1]))))
                errors.append(float(np.linalg.norm(state[10:12] - arrays['goals'][i])))
                invalid |= bool(info['invalid_state']) or not np.isfinite(state).all()
                if first_success is None and not invalid:
                    first_success = success_step(errors)
                if terminated or truncated:
                    break
            rows.append({'reset_seed': meta['initial_snapshot']['reset_seed'], 'success_step': first_success,
                         'steps': len(errors), 'invalid': invalid,
                         'complete_replay': len(errors) == int(arrays['lengths'][i]),
                         'p2_step160_success': bool(len(errors) >= 160 and errors[159] <= .005),
                         'final_5mm_success': bool(errors and errors[-1] <= .005 and not invalid)})
    finally:
        env.close()
    return {'split': split, 'count': len(rows), 'max_state_error': maximum,
            'complete_replay_rate': float(np.mean([r['complete_replay'] for r in rows])),
            'passed': bool(maximum < 1e-6 and all(r['complete_replay'] and not r['invalid'] for r in rows)),
            'p2_step160_success_rate': float(np.mean([r['p2_step160_success'] for r in rows])),
            'final_5mm_success_rate': float(np.mean([r['final_5mm_success'] for r in rows])),
            'success_rate': float(np.mean([r['success_step'] is not None for r in rows])),
            'simulator_steps': sum(r['steps'] for r in rows), 'episodes': rows}
