"""Independent straight-push expert and explicitly privileged controller diagnostics."""

from copy import deepcopy
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import yaml

from physical_prior.collection import atomic_json
from physical_prior.env import PlanarPushEnv
from physical_prior.learning_data import LearningData
from physical_prior.physical_evaluation import _setup, effect_between
from physical_prior.physical_p2 import execute_chunk, execution_rows, summarize_execution, reference_strata, effect_coverage
from physical_prior.physical_training import provenance
from physical_prior.policies import cartesian_action
from physical_prior.validation import sha256_file


def build_expert_bank(dataset, output_dir, count=100, seed=900000):
    """Independent new resets; no learned physical model or future-state policy input."""
    if count < 1:
        raise ValueError('positive episode count required')
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    data = LearningData(dataset)
    config = yaml.safe_load((data.root / 'environment/config.yaml').read_text())
    config = deepcopy(config.get('environment', config))
    config['max_episode_steps'] = 160
    env = PlanarPushEnv(config=config, model_path=str(data.root / 'environment/scene.xml'))
    rng = np.random.default_rng(seed)
    # Reusing a physical-training reset seed would break the expert independence claim.
    source_seeds = {e.metadata.get('seed') for e in data.episodes}
    source_seeds.update(e.metadata['initial_snapshot'].get('reset_seed') for e in data.episodes)
    output.mkdir(parents=True, exist_ok=False)
    traces, commands, contacts, integrations, metas, lengths, goals = [], [], [], [], [], [], []
    began = time.perf_counter()
    try:
        for episode in range(count):
            for attempt in range(100):
                reset_seed = seed + episode * 100 + attempt
                if reset_seed in source_seeds:
                    raise ValueError('expert reset seed overlaps physical data')
                # Initial L1 diagnostic uses centered, axis-aligned leftward pushes.
                # Arbitrary-direction pushing requires a repositioning planner.
                yaw = 0.0
                normal = np.array([np.cos(yaw), np.sin(yaw)])
                xy = rng.uniform([-.02, -.07], [.07, .07])
                gap = rng.uniform(.015, .03)
                try:
                    initial, _ = env.reset(seed=reset_seed, options={'object_pose': [*xy, yaw],
                        'fingertip_xy': xy + normal * (.04 + .015 + gap)})
                    break
                except ValueError:
                    continue
            else:
                raise RuntimeError('expert reset failed after 100 attempts')
            goal = xy - .06 * normal
            meta = env.metadata_for_episode()
            meta.update(group=f'expert_{episode:04d}', goal_xy=goal.tolist(), reset_seed=reset_seed,
                        reset_attempts=attempt + 1, start_index=episode)
            states, actions, touching = [initial], [], []
            states64 = [env.save_state()['integration']]
            reached_at = None
            integral = np.zeros(2)
            bad = False
            for step in range(160):
                observation = env._observation()
                obj, tip = observation[10:12], observation[6:8]
                distance = float(np.linalg.norm(goal - obj))
                if reached_at is None and distance <= .004:
                    reached_at = step
                if reached_at is not None:
                    velocity = normal * .04 if step - reached_at < 20 else np.zeros(2)
                else:
                    # Centered contact on the face normal; object goal is six cm inward.
                    target_tip = obj + .053 * normal
                    if step < 20:
                        velocity = 5 * (target_tip - tip)
                    else:
                        # Velocity-only pushing stalls under support friction. PI on
                        # the desired final fingertip position supplies load compensation.
                        error = goal + .055 * normal - tip
                        integral = np.clip(integral + env.control_dt * error, -.04, .04)
                        velocity = 4 * error + 8 * integral
                speed = np.linalg.norm(velocity)
                limit = .08 if step < 20 else .25
                if speed > limit:
                    velocity *= limit / speed
                action = cartesian_action(env, velocity)
                state, _, terminated, truncated, info = env.step(action)
                actions.append(info['applied_action'])
                touching.append(info['contact_during_step'])
                states.append(state)
                states64.append(env.save_state()['integration'])
                bad |= bool(info['invalid_state'])
                if terminated or truncated:
                    break
            length = len(actions)
            meta.update(executed_steps=length, invalid=bad, reached_at=reached_at,
                        final_error_m=float(np.linalg.norm(states[-1][10:12] - goal)),
                        task_success=bool(not bad and np.linalg.norm(states[-1][10:12] - goal) <= .005))
            while len(actions) < 160:
                actions.append(np.zeros(3, np.float32))
                touching.append(False)
                states.append(states[-1].copy())
                states64.append(states64[-1].copy())
            traces.append(states)
            commands.append(actions)
            contacts.append(touching)
            integrations.append(states64)
            metas.append(meta)
            lengths.append(length)
            goals.append(goal)
    finally:
        env.close()
    np.savez_compressed(output / 'trajectories.npz', states=np.asarray(traces), actions=np.asarray(commands),
                        contacts=np.asarray(contacts), integration=np.asarray(integrations),
                        lengths=np.asarray(lengths), goals=np.asarray(goals))
    atomic_json(output / 'episodes.json', metas)
    report = {'controller': 'scripted_straight_push_v2', 'scope': 'independent L1 centered leftward 6cm push, yaw0; not arbitrary-direction or L2/L3 expert',
              'episodes': count, 'seed': seed, 'environment_config': config,
              'model_hash': data.hashes['environment/scene.xml'], 'source_fingerprint': data.fingerprint,
              'mujoco_version': mujoco.__version__, 'provenance': provenance(),
              'seconds': time.perf_counter() - began, 'steps': int(sum(lengths)),
              'task_success_rate': float(np.mean([m['task_success'] for m in metas])),
              'final_position_rmse_m': float(np.sqrt(np.mean([m['final_error_m'] ** 2 for m in metas]))),
              'invalid_rate': float(np.mean([m['invalid'] for m in metas])),
              'trajectories_hash': sha256_file(output / 'trajectories.npz'),
              'episodes_hash': sha256_file(output / 'episodes.json'),
              'policy_inputs': 'current object/EEF pose, joint angles and kinematic Jacobian, numeric goal; no hidden physics',
              'selection': 'all requested valid resets retained, including expert failures'}
    report['task_success_definition'] = 'final object position within5mm at160steps; narrow P2 diagnostic, not V2 default200steps/five-frame1cm protocol'
    atomic_json(output / 'summary.json', report)
    return report


def evaluate_expert(checkpoint, bank_dir, output_dir):
    model, saved, data, output = _setup(checkpoint, output_dir, 'inverse')
    bank = Path(bank_dir)
    info = json.loads((bank / 'summary.json').read_text())
    if (info['model_hash'] != data.hashes['environment/scene.xml']
            or info['mujoco_version'] != mujoco.__version__ or info['source_fingerprint'] != data.fingerprint
            or info['trajectories_hash'] != sha256_file(bank / 'trajectories.npz')
            or info['episodes_hash'] != sha256_file(bank / 'episodes.json')):
        raise ValueError('expert bank provenance mismatch')
    # NpzFile getters decompress an entire member on each access. Materialize
    # the immutable bank once before iterating over thousands of snapshots.
    with np.load(bank / 'trajectories.npz') as archive:
        arrays = {key: archive[key] for key in archive.files}
    metas = json.loads((bank / 'episodes.json').read_text())
    horizon, dim = model.horizon, model.effect_dim
    windows = [(i, t) for i, length in enumerate(arrays['lengths']) for t in range(0, int(length) - horizon + 1, horizon)]
    if not windows:
        raise ValueError('expert bank has no complete windows')
    initial = np.asarray([arrays['states'][i, t] for i, t in windows])
    target = np.asarray([arrays['states'][i, t + horizon] for i, t in windows])
    reference_actions = np.asarray([arrays['actions'][i, t:t + horizon] for i, t in windows])
    desired = effect_between(initial, target).astype(np.float32)
    contact = np.asarray([arrays['contacts'][i, t:t + horizon].any() for i, t in windows])
    strata = reference_strata({'state': initial, 'future': target[:, None], 'interval_contact': contact})
    groups = [metas[i]['group'] for i, _ in windows]
    scale = np.asarray(data.fit_normalizers(data.indices('train', horizon), horizon)['effect']['scale'])
    with torch.inference_mode():
        inverse = model.inverse_chunk(torch.from_numpy(initial), torch.from_numpy(desired[:, :dim])).numpy()
    commands = {'replay': reference_actions, 'zero': np.zeros_like(reference_actions), 'inverse': inverse}
    env = PlanarPushEnv(config=info['environment_config'], model_path=str(data.root / 'environment/scene.xml'))
    env.reset(seed=0)
    output.mkdir(parents=True, exist_ok=False)
    report = {'oracle': True, 'bank': str(bank), 'bank_hash': sha256_file(bank / 'summary.json'),
              'checkpoint': str(checkpoint), 'checkpoint_hash': sha256_file(checkpoint),
              'horizon': horizon, 'effect_dim': dim, 'training_seed': saved['config']['seed'],
              'data_fingerprint': data.fingerprint, 'expert_task_success_rate': info['task_success_rate'],
              'evaluation_provenance': provenance(), 'metrics': {}, 'coverage': {},
              'scope': 'independent L1 expert future effects; no learned task policy'}
    traces = {'indices': np.asarray(windows), 'desired_effect': desired, 'initial': initial, 'target': target}
    try:
        with (output / 'windows.jsonl').open('w') as log:
            for method, actions in commands.items():
                observed, invalid, lengths = [], [], []
                for (i, t), chunk in zip(windows, actions):
                    snapshot = deepcopy(metas[i]['initial_snapshot'])
                    snapshot['integration'] = arrays['integration'][i, t]
                    snapshot['steps'] = t
                    snapshot['contact_during_step'] = bool(arrays['contacts'][i, t - 1]) if t else False
                    env.restore_state(snapshot)
                    trace, bad, length = execute_chunk(env, chunk)
                    observed.append(trace)
                    invalid.append(bad)
                    lengths.append(length)
                observed = np.asarray(observed)
                rows = execution_rows(initial, target, observed[:, -1], actions, reference_actions, scale,
                                      dim, groups, strata, invalid, lengths)
                report['metrics'][method] = summarize_execution(rows)
                for (i, _), row in zip(windows, rows):
                    row['physics'] = {k: metas[i]['physics'][k] for k in ('mass_kg', 'friction')}
                report['coverage'][method] = effect_coverage(rows)
                for index, row in zip(windows, rows):
                    log.write(json.dumps({'method': method, 'index': list(index), **row}, allow_nan=False) + '\n')
                traces.update({f'{method}_states': observed, f'{method}_actions': actions})
        # Sequential replay of reference effect displacements, with no expert-state resets.
        # This is an oracle command schedule, not a shrinking residual/variable-time policy.
        continuous, continuous_actions, errors, successes, continuous_invalid, steps_done = [], [], [], [], [], []
        for i, meta in enumerate(metas):
            env.restore_state(meta['initial_snapshot'])
            trajectory = [env._observation()]
            executed_actions = []
            bad, total = False, 0
            for t in range(0, int(arrays['lengths'][i]) - horizon + 1, horizon):
                effect = effect_between(arrays['states'][i, t:t + 1], arrays['states'][i, t + horizon:t + horizon + 1]).astype(np.float32)
                with torch.inference_mode():
                    action = model.inverse_chunk(torch.from_numpy(trajectory[-1][None]), torch.from_numpy(effect[:, :dim])).numpy()[0]
                trace, failure, length = execute_chunk(env, action)
                trajectory.extend(trace[1:length + 1])
                executed_actions.extend(action[:length])
                total += length
                bad |= failure
                if failure or length < horizon or env._steps >= env.max_episode_steps:
                    break
            error = float(np.linalg.norm(trajectory[-1][10:12] - arrays['goals'][i]))
            errors.append(error)
            successes.append(bool(not bad and total == 160 and error <= .005))
            continuous_invalid.append(bad)
            steps_done.append(total)
            trajectory.extend([trajectory[-1].copy() for _ in range(160 - total)])
            executed_actions.extend([np.zeros(3) for _ in range(160 - total)])
            continuous.append(trajectory)
            continuous_actions.append(executed_actions)
        report['continuous'] = {'episodes': len(metas), 'resets_per_episode': 1,
            'task_success_definition': info['task_success_definition'],
            'command_source': 'fixed reference H-step displacements (privileged), current observation to inverse',
            'task_success_rate': float(np.mean(successes)),
            'object_goal_rmse_m': float(np.sqrt(np.mean(np.square(errors)))),
            'invalid_rate': float(np.mean(continuous_invalid)), 'executed_steps': steps_done,
            'per_episode_error_m': errors, 'per_episode_success': successes}
        traces.update(continuous_states=np.asarray(continuous), continuous_actions=np.asarray(continuous_actions),
                      goals=arrays['goals'])
    finally:
        env.close()
    np.savez_compressed(output / 'trajectories.npz', **traces)
    atomic_json(output / 'summary.json', report)
    return report
