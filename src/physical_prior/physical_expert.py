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


def build_expert_bank(dataset, output_dir, count=100, seed=900000, max_steps=160):
    """Independent new resets; no learned physical model or future-state policy input."""
    if count < 1 or max_steps < 10:
        raise ValueError('positive episode count and at least ten steps required')
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    data = LearningData(dataset)
    config = yaml.safe_load((data.root / 'environment/config.yaml').read_text())
    config = deepcopy(config.get('environment', config))
    config['max_episode_steps'] = max_steps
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
            for step in range(max_steps):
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
            while len(actions) < max_steps:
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
    report['task_success_definition'] = f'final object position within5mm at{max_steps}steps; expert final-position diagnostic, not five-frame1cm protocol'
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


def goal_effect(state, goal, maximum_displacement=.01):
    """Current-state fixed-H command, capped at 10mm; no future/expert inputs.

    This scripted L1 diagnostic has an explicit zero-action stop, and is not a
    learned task head or variable-time endpoint controller.
    """
    if maximum_displacement <= 0 or not np.isfinite(maximum_displacement):
        raise ValueError('positive finite displacement required')
    state, goal = np.asarray(state), np.asarray(goal)
    error = goal - state[10:12]
    distance = np.linalg.norm(error)
    if distance <= .004:
        return np.zeros(5, np.float32), 'stop'
    outward = -error / distance
    yaw = np.arctan2(state[12], state[13])
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[c, s], [-s, c]]) @ outward
    radius = np.min(np.array([.04, .025]) / np.maximum(np.abs(local), 1e-9)) + .015
    target_tip = state[10:12] + outward * radius
    alignment = target_tip - state[6:8]
    def cap(vector):
        return vector * min(1., maximum_displacement / max(np.linalg.norm(vector), 1e-9))
    if np.linalg.norm(alignment) > .006:
        return np.r_[np.zeros(3), cap(alignment)].astype(np.float32), 'approach'
    object_motion = cap(error)
    return np.r_[object_motion, 0., cap(object_motion + .5 * alignment)].astype(np.float32), 'push'


def evaluate_goal_feedback(checkpoint, bank_dir, output_dir):
    """Exploratory, one fixed configuration after the reference-schedule diagnostic."""
    model, saved, data, output = _setup(checkpoint, output_dir, 'inverse')
    if model.horizon != 10 or model.effect_dim != 5:
        raise ValueError('goal feedback diagnostic requires H10 D5')
    bank = Path(bank_dir)
    info = json.loads((bank / 'summary.json').read_text())
    if (info['model_hash'] != data.hashes['environment/scene.xml']
            or info['mujoco_version'] != mujoco.__version__
            or info['source_fingerprint'] != data.fingerprint
            or info['episodes_hash'] != sha256_file(bank / 'episodes.json')
            or info['trajectories_hash'] != sha256_file(bank / 'trajectories.npz')):
        raise ValueError('expert bank provenance mismatch')
    metas = json.loads((bank / 'episodes.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    env = PlanarPushEnv(config=info['environment_config'], model_path=str(data.root / 'environment/scene.xml'))
    env.reset(seed=0)
    trajectories, action_logs, effect_logs, phase_logs, episodes = [], [], [], [], []
    try:
        for meta in metas:
            env.restore_state(meta['initial_snapshot'])
            trace, actions, effects, phases = [env._observation()], [], [], []
            invalid, steps, nonfinite = False, 0, False
            for _ in range(16):
                effect, phase = goal_effect(trace[-1], meta['goal_xy'])
                if phase == 'stop':
                    chunk = np.zeros((10, 3), np.float32)
                else:
                    with torch.inference_mode():
                        chunk = model.inverse_chunk(torch.from_numpy(trace[-1][None]),
                                                    torch.from_numpy(effect[None])).numpy()[0]
                if not np.isfinite(chunk).all():
                    invalid, nonfinite = True, True
                    break
                rollout_states, bad, length = execute_chunk(env, chunk)
                trace.extend(rollout_states[1:length + 1])
                actions.extend(chunk[:length])
                effects.append(effect)
                phases.append(phase)
                steps += length
                invalid |= bad
                nonfinite |= not bool(np.isfinite(trace[-1]).all())
                if bad or nonfinite or length < 10:
                    break
            error = float(np.linalg.norm(trace[-1][10:12] - meta['goal_xy'])) if np.isfinite(trace[-1][10:12]).all() else None
            invalid |= nonfinite
            episodes.append({'group': meta['group'], 'goal_xy': meta['goal_xy'], 'error_m': error,
                             'invalid': invalid, 'nonfinite': nonfinite, 'steps': steps,
                             'success': bool(not invalid and steps == 160 and error is not None and error <= .005)})
            trace.extend([trace[-1].copy() for _ in range(160 - steps)])
            actions.extend([np.zeros(3) for _ in range(160 - steps)])
            effects.extend([np.zeros(5) for _ in range(16 - len(effects))])
            phases.extend(['terminated' for _ in range(16 - len(phases))])
            trajectories.append(trace)
            action_logs.append(actions)
            effect_logs.append(effects)
            phase_logs.append(phases)
    finally:
        env.close()
    finite_errors = [e['error_m'] for e in episodes if e['error_m'] is not None]
    report = {'oracle': False, 'exploratory': True, 'training_seed': saved['config']['seed'],
              'horizon': 10, 'effect_dim': 5, 'checkpoint': str(checkpoint),
              'checkpoint_hash': sha256_file(checkpoint), 'bank_hash': sha256_file(bank / 'summary.json'),
              'evaluation_provenance': provenance(), 'episodes': episodes,
              'task_success_rate': float(np.mean([e['success'] for e in episodes])),
              'object_goal_rmse_m': float(np.sqrt(np.mean(np.square(finite_errors)))) if finite_errors else None,
              'finite_error_count': len(finite_errors),
              'nonfinite_episode_count': sum(e['nonfinite'] for e in episodes),
              'invalid_rate': float(np.mean([e['invalid'] for e in episodes])),
              'task_success_definition': info['task_success_definition'],
              'policy': 'scripted approach/push; current-state+numericgoal;10mm fixed-H cap; zero-action stop within4mm',
              'scope': 'one preregistered exploratory configuration after oracle failures; not learned task transfer'}
    np.savez_compressed(output / 'trajectories.npz', states=np.asarray(trajectories), actions=np.asarray(action_logs),
                        effects=np.asarray(effect_logs), phases=np.asarray(phase_logs))
    atomic_json(output / 'summary.json', report)
    return report
