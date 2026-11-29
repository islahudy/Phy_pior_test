"""Paired simulator diagnostics for action intervention and open-loop action chunks."""

from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from physical_prior.collection import atomic_json
from physical_prior.dataset import read_episode
from physical_prior.env import PlanarPushEnv
from physical_prior.learning_data import wrap_angle
from physical_prior.physical_evaluation import _setup, _check_role, effect_between, rollout
from physical_prior.physical_training import model_from_checkpoint, provenance
from physical_prior.validation import sha256_file


class ReplayPool:
    """Restore complete integration state and physical parameters for each branch."""
    def __init__(self, data):
        self.data = data
        config = yaml.safe_load((data.root / 'environment/config.yaml').read_text())
        self.env = PlanarPushEnv(config=config.get('environment', config),
                                 model_path=str(data.root / 'environment/scene.xml'))
        self.cache = {}
        self.env.reset(seed=0)

    def snapshot(self, ordinal, start):
        entry = self.data.episodes[int(ordinal)].entry
        name = entry['episode_id']
        if name not in self.cache:
            meta, arrays = read_episode(self.data.root, name)
            if (meta['model_hash'] != self.data.hashes['environment/scene.xml']
                    or meta['config_hash'] != self.data.hashes['environment/config.yaml']
                    or meta['mujoco_version'] != mujoco.__version__):
                raise ValueError('replay model/config/MuJoCo mismatch')
            self.cache[name] = (meta, arrays)
        meta, arrays = self.cache[name]
        snapshot = deepcopy(meta['initial_snapshot'])
        snapshot['integration'] = arrays['simulator/integration_state'][start].copy()
        snapshot['steps'] += int(start)
        snapshot['contact_during_step'] = bool(arrays['contact/interval_any'][start - 1]) if start else snapshot['contact_during_step']
        return snapshot

    def close(self):
        self.env.close()


def execute_chunk(env, actions):
    """Stop on termination/truncation, pad logs only; incomplete chunks fail gates."""
    trajectory = [env._observation()]
    invalid = False
    steps = 0
    for action in actions:
        state, _, terminated, truncated, info = env.step(action)
        trajectory.append(state)
        steps += 1
        invalid |= bool(info['invalid_state'])
        if terminated or truncated:
            break
    trajectory.extend([trajectory[-1].copy() for _ in range(len(actions) - steps)])
    return np.asarray(trajectory), invalid, steps


def reference_strata(batch):
    initial, final = batch['state'], batch['future'][:, -1]
    distance0 = np.linalg.norm(initial[:, 6:8] - initial[:, 10:12], axis=1)
    distance1 = np.linalg.norm(final[:, 6:8] - final[:, 10:12], axis=1)
    movement = np.linalg.norm(final[:, 6:8] - initial[:, 6:8], axis=1)
    return np.where(batch['interval_contact'], 'contact',
                    np.where(distance0 - distance1 > .002, 'approach',
                             np.where(movement > .002, 'reposition', 'idle')))


def sample_strata(strata, per_stratum, seed):
    if per_stratum < 1:
        raise ValueError('positive per-stratum count required')
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(strata == key))[:per_stratum]
                                   for key in ('contact', 'approach', 'reposition', 'idle')]))


def execution_rows(initial, target, actual, actions, reference_actions, scale, dim, groups, strata, invalid, steps):
    desired = effect_between(initial.astype(float), target.astype(float))
    achieved = effect_between(initial.astype(float), actual.astype(float))
    rows = []
    for i in range(len(initial)):
        finite = bool(np.isfinite(actual[i]).all() and np.isfinite(actions[i]).all())
        error = achieved[i] - desired[i]
        error[2] = wrap_angle(error[2])
        position, angle, eef = np.linalg.norm(error[:2]), abs(error[2]), np.linalg.norm(error[3:])
        rows.append({'group': str(groups[i]), 'stratum': str(strata[i]), 'finite': finite,
                     'invalid': bool(invalid[i]), 'executed_steps': int(steps[i]),
                     'complete': bool(steps[i] == actions.shape[1]),
                     'success': bool(finite and not invalid[i] and steps[i] == actions.shape[1]
                                     and position <= .005 and angle <= np.deg2rad(5)
                                     and (dim == 3 or eef <= .01)),
                     'object_position_error_m': float(position) if finite else None,
                     'object_angle_error_rad': float(angle) if finite else None,
                     'eef_error_m': float(eef) if finite else None,
                     'object_standardized_squared_error': float(np.mean((error[:3] / scale[:3]) ** 2)) if finite else None,
                     'effect_standardized_squared_error': float(np.mean((error[:dim] / scale[:dim]) ** 2)) if finite else None,
                     'object_movement': bool(np.linalg.norm(desired[i, :2]) > .001 or abs(desired[i, 2]) > np.deg2rad(1)),
                     'eef_movement': bool(np.linalg.norm(desired[i, 3:]) > .002),
                     'saturated': bool(np.any(np.abs(actions[i]) >= .999)),
                     'action_mse': float(np.mean((actions[i] - reference_actions[i]) ** 2)),
                     'target_effect': desired[i].tolist(), 'achieved_effect': achieved[i].tolist() if finite else None})
    return rows


def summarize_execution(rows):
    report = {}
    predicates = {'all': lambda r: True, **{k: (lambda r, k=k: r['stratum'] == k)
                   for k in ('contact', 'approach', 'reposition', 'idle')},
                  'object_movement': lambda r: r['object_movement'],
                  'contact_object_movement': lambda r: r['stratum'] == 'contact' and r['object_movement'],
                  'eef_only_movement': lambda r: r['eef_movement'] and not r['object_movement']}
    for key, predicate in predicates.items():
        subset = [r for r in rows if predicate(r)]
        finite = [r for r in subset if r['finite']]
        metric = {'count': len(subset), 'groups': len({r['group'] for r in subset}),
                  'nonfinite_count': len(subset) - len(finite)}
        metric['sufficient'] = metric['count'] >= 50 and metric['groups'] >= 10
        if subset:
            metric.update(success_rate=float(np.mean([r['success'] for r in subset])),
                          invalid_rate=float(np.mean([r['invalid'] for r in subset])),
                          incomplete_rate=float(np.mean([not r['complete'] for r in subset])),
                          saturation_rate=float(np.mean([r['saturated'] for r in subset])))
        if finite:
            metric.update(object_position_rmse_m=float(np.sqrt(np.mean([r['object_position_error_m'] ** 2 for r in finite]))),
                          object_angle_mae_deg=float(np.rad2deg(np.mean([r['object_angle_error_rad'] for r in finite]))),
                          eef_position_rmse_m=float(np.sqrt(np.mean([r['eef_error_m'] ** 2 for r in finite]))),
                          object_standardized_rmse=float(np.sqrt(np.mean([r['object_standardized_squared_error'] for r in finite]))),
                          effect_standardized_rmse=float(np.sqrt(np.mean([r['effect_standardized_squared_error'] for r in finite]))),
                          action_mse=float(np.mean([r['action_mse'] for r in finite])))
        report[key] = metric
    return report


def natural_success(rows, population_counts):
    """Post-stratify balanced simulator samples to the original validation pool."""
    total = sum(population_counts.values())
    if not total:
        raise ValueError('empty population')
    value = 0.
    for key, count in population_counts.items():
        subset = [r['success'] for r in rows if r['stratum'] == key]
        if count and not subset:
            raise ValueError(f'missing sampled stratum {key}')
        if count:
            value += count / total * float(np.mean(subset))
    return value


def effect_coverage(rows):
    """Counts and execution success in fixed physical/effect bins; no support claim."""
    buckets = {}
    for row in rows:
        effect = np.asarray(row['target_effect'])
        movement = np.linalg.norm(effect[:2])
        keys = {'translation_mm': int(np.searchsorted([1, 5, 20], movement * 1000)),
                'direction_octant': int(np.floor((np.arctan2(effect[1], effect[0]) + np.pi) / (np.pi / 4))) % 8 if movement > .001 else 'near_zero',
                'rotation_abs_deg': int(np.searchsorted([1, 5, 15], abs(np.rad2deg(effect[2])))),
                'rotation_sign': 'near_zero' if abs(effect[2]) <= np.deg2rad(1) else 'positive' if effect[2] > 0 else 'negative',
                'eef_mm': int(np.searchsorted([2, 10, 30], np.linalg.norm(effect[3:]) * 1000))}
        if 'physics' in row:
            keys.update(mass_kg='[.1,.2)' if row['physics']['mass_kg'] < .2 else '[.2,.3]',
                        friction='[.3,.6)' if row['physics']['friction'] < .6 else '[.6,.9]')
        for name, key in keys.items():
            buckets.setdefault(name, {}).setdefault(str(key), []).append(row)
    result = {'boundaries': {'translation_mm': [1, 5, 20], 'rotation_abs_deg': [1, 5, 15],
                             'eef_mm': [2, 10, 30], 'direction': 'octants from -pi, near_zero <=1mm'}}
    for name, bins in buckets.items():
        result[name] = {key: {'count': len(values), 'groups': len({r['group'] for r in values}),
                             'success_rate': float(np.mean([r['success'] for r in values]))}
                        for key, values in bins.items()}
    return result


def evaluate_chunks(checkpoint, output_dir, count_per_stratum=100, seed=0):
    model, saved, data, output = _setup(checkpoint, output_dir, 'inverse')
    horizon, dim = model.horizon, model.effect_dim
    indices = data.indices('val', horizon)
    all_batch = data.batch(indices, horizon)
    strata = reference_strata(all_batch)
    population_counts = {str(k): int(np.sum(strata == k)) for k in np.unique(strata)}
    chosen = sample_strata(strata, count_per_stratum, seed)
    if not len(chosen):
        raise ValueError('no eligible validation windows')
    indices, strata = indices[chosen], strata[chosen]
    batch = data.batch(indices, horizon)
    scale = np.asarray(data.fit_normalizers(data.indices('train', horizon), horizon)['effect']['scale'])
    with torch.inference_mode():
        prediction = model.inverse_chunk(torch.from_numpy(batch['state']), torch.from_numpy(batch['effect'][:, :dim])).numpy()
    commands = {'replay': batch['actions'], 'zero': np.zeros_like(batch['actions']), 'inverse': prediction}
    output.mkdir(parents=True, exist_ok=False)
    report = {'split': 'val', 'oracle': True, 'horizon': horizon, 'effect_dim': dim,
              'checkpoint': str(checkpoint), 'checkpoint_hash': sha256_file(checkpoint),
              'data_fingerprint': data.fingerprint, 'evaluation_provenance': provenance(),
              'seed': seed, 'training_seed': saved['config']['seed'],
              'count_per_stratum': count_per_stratum, 'stride': horizon,
              'population_counts': population_counts, 'coverage': {},
              'tolerances': {'object_m': .005, 'yaw_deg': 5, 'eef_m': .01 if dim == 5 else None},
              'metrics': {}, 'scope': 'held-out achieved-effect oracle, not task success'}
    arrays = {'indices': indices, 'initial': batch['state'], 'target': batch['future'][:, -1],
              'desired_effect': batch['effect'], 'strata': strata}
    pool = ReplayPool(data)
    groups = [data.episodes[o].entry['lineage_id'] for o, _ in indices]
    try:
        snapshots = [pool.snapshot(o, t) for o, t in indices]
        with (output / 'windows.jsonl').open('w') as log:
            for method, actions in commands.items():
                trajectories, invalid, steps = [], [], []
                for snapshot, chunk in zip(snapshots, actions):
                    pool.env.restore_state(snapshot)
                    trace, bad, length = execute_chunk(pool.env, chunk)
                    trajectories.append(trace)
                    invalid.append(bad)
                    steps.append(length)
                trajectories = np.asarray(trajectories)
                rows = execution_rows(batch['state'], batch['future'][:, -1], trajectories[:, -1], actions,
                                      batch['actions'], scale, dim, groups, strata, invalid, steps)
                report['metrics'][method] = summarize_execution(rows)
                report['metrics'][method]['natural_all'] = {
                    'success_rate': natural_success(rows, population_counts),
                    'population_windows': sum(population_counts.values()),
                    'sampled_windows': len(rows), 'estimator': 'post-stratified by natural validation counts'}
                for (ordinal, _), row in zip(indices, rows):
                    physics = data.episodes[ordinal].metadata['physics']
                    row['physics'] = {k: physics[k] for k in ('mass_kg', 'friction')}
                report['coverage'][method] = effect_coverage(rows)
                for index, row in zip(indices, rows):
                    log.write(json.dumps({'method': method, 'index': index.tolist(), **row}, allow_nan=False) + '\n')
                arrays.update({f'{method}_states': trajectories, f'{method}_actions': actions,
                               f'{method}_executed_steps': np.asarray(steps), f'{method}_invalid': np.asarray(invalid)})
    finally:
        pool.close()
    np.savez_compressed(output / 'trajectories.npz', **arrays)
    atomic_json(output / 'summary.json', report)
    return report


def _reference(checkpoint, saved):
    model, reference = model_from_checkpoint(checkpoint)
    _check_role(reference, 'forward')
    keys = ('variant', 'seed', 'width', 'horizon', 'effect_dim', 'learning_rate', 'weight_decay',
            'batch_size', 'max_steps', 'validation_interval', 'gradient_clip', 'overfit_samples')
    if (not model.action_agnostic or reference['data_fingerprint'] != saved['data_fingerprint']
            or reference['normalizers'] != saved['normalizers']
            or any(reference['config'][k] != saved['config'][k] for k in keys)):
        raise ValueError('action-agnostic reference must be matched')
    return model


def intervention_metrics(predicted, actual, scale):
    """Pair differences cancel state-only responses; angles always wrapped."""
    residual = predicted - actual
    residual[..., 2] = wrap_angle(residual[..., 2])
    pair_errors = []
    for a in range(actual.shape[1]):
        for b in range(a):
            actual_change = actual[:, a] - actual[:, b]
            predicted_change = predicted[:, a] - predicted[:, b]
            error = predicted_change - actual_change
            error[:, 2] = wrap_angle(error[:, 2])
            pair_errors.append(error[:, :3] / scale[:3])
    return {'object_effect_rmse': float(np.sqrt(np.mean((residual[..., :3] / scale[:3]) ** 2))),
            'pairwise_response_rmse': float(np.sqrt(np.mean(np.asarray(pair_errors) ** 2))),
            'nonfinite_count': int(np.sum(~np.isfinite(predicted).all(axis=-1)))}


def evaluate_interventions(checkpoint, output_dir, action_agnostic, count=100, horizons=(1, 10), seed=0):
    if count < 1 or not horizons or any(h not in (1, 10) for h in horizons):
        raise ValueError('positive state count and H=1/10 required')
    model, saved, data, output = _setup(checkpoint, output_dir, 'forward')
    reference = _reference(action_agnostic, saved)
    longest = max(horizons)
    candidates = data.indices('val', longest)
    all_batch = data.batch(candidates, longest)
    rng = np.random.default_rng(seed)
    n = min(count, len(candidates))
    chosen = list(rng.permutation(np.flatnonzero(all_batch['interval_contact']))[:n // 2])
    chosen += list(rng.permutation(np.flatnonzero(~all_batch['interval_contact']))[:n - len(chosen)])
    rest = np.setdiff1d(np.arange(len(candidates)), chosen)
    chosen += list(rng.permutation(rest)[:n - len(chosen)])
    indices = candidates[np.sort(chosen)]
    if not len(indices):
        raise ValueError('no eligible intervention starts')
    output.mkdir(parents=True, exist_ok=False)
    pool = ReplayPool(data)
    report = {'split': 'val', 'states': len(indices), 'alternatives': 5,
              'groups': len({data.episodes[o].entry['lineage_id'] for o, _ in indices}),
              'seed': seed, 'training_seed': saved['config']['seed'],
              'checkpoint': str(checkpoint), 'checkpoint_hash': sha256_file(checkpoint),
              'reference_hash': sha256_file(action_agnostic), 'data_fingerprint': data.fingerprint,
              'evaluation_provenance': provenance(), 'metrics': {},
              'actions': 'recorded, zero, negated recorded, two uniform held bounded actions',
              'scope': 'validation-only counterfactual branches; never added to training'}
    arrays = {'indices': indices}
    try:
        snapshots = [pool.snapshot(o, t) for o, t in indices]
        for horizon in horizons:
            batch = data.batch(indices, horizon)
            actions = np.stack([batch['actions'], np.zeros_like(batch['actions']), -batch['actions'],
                np.repeat(rng.uniform(-.5, .5, (n, 1, 3)), horizon, axis=1),
                np.repeat(rng.uniform(-.5, .5, (n, 1, 3)), horizon, axis=1)], axis=1).astype(np.float32)
            state = np.repeat(batch['state'], 5, axis=0)
            flat = actions.reshape(-1, horizon, 3)
            predicted, agnostic = [effect_between(state, rollout(net, torch.from_numpy(state),
                                           torch.from_numpy(flat)).numpy()).reshape(n, 5, 5)
                                   for net in (model, reference)]
            traces, invalid, lengths = [], [], []
            for snapshot, alternatives in zip(snapshots, actions):
                for chunk in alternatives:
                    pool.env.restore_state(snapshot)
                    trace, bad, length = execute_chunk(pool.env, chunk)
                    traces.append(trace)
                    invalid.append(bad)
                    lengths.append(length)
            traces = np.asarray(traces).reshape(n, 5, horizon + 1, 18)
            actual = effect_between(state, traces[:, :, -1].reshape(-1, 18)).reshape(n, 5, 5)
            scale = np.asarray(data.fit_normalizers(data.indices('train', horizon), horizon)['effect']['scale'])
            report['metrics'][str(horizon)] = {
                'branches': n * 5, 'invalid_branches': int(np.sum(invalid)),
                'incomplete_branches': int(np.sum(np.asarray(lengths) < horizon)),
                'replay_max_error': float(np.max(np.abs(traces[:, 0, -1] - batch['future'][:, -1]))),
                'model': intervention_metrics(predicted, actual, scale),
                'action_agnostic': intervention_metrics(agnostic, actual, scale)}
            arrays.update({f'h{horizon}_actions': actions, f'h{horizon}_states': traces,
                           f'h{horizon}_actual_effects': actual, f'h{horizon}_model_effects': predicted,
                           f'h{horizon}_agnostic_effects': agnostic,
                           f'h{horizon}_invalid': np.asarray(invalid).reshape(n, 5),
                           f'h{horizon}_executed_steps': np.asarray(lengths).reshape(n, 5)})
    finally:
        pool.close()
    np.savez_compressed(output / 'trajectories.npz', **arrays)
    atomic_json(output / 'summary.json', report)
    return report
