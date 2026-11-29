"""Validation-only P1 prediction and explicitly privileged effect execution diagnostics."""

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
from physical_prior.learning_data import LearningData, wrap_angle
from physical_prior.physical_training import model_from_checkpoint, provenance
from physical_prior.validation import sha256_file


@torch.inference_mode()
def rollout(model, state, actions):
    current = state
    for t in range(actions.shape[1]):
        current = model.reconstruct_state(current, model.forward_step(current, actions[:, t]))
    return current


def effect_between(state, future):
    return np.column_stack((future[:, 10:12] - state[:, 10:12],
        wrap_angle(np.arctan2(future[:, 12], future[:, 13]) - np.arctan2(state[:, 12], state[:, 13])),
        future[:, 6:8] - state[:, 6:8]))


def _rows(data, indices, batch, predictions, effect_scale, actions=None, invalid=None):
    target = batch['future'][:, -1].astype(float)
    predictions = np.asarray(predictions, dtype=float)
    actual_effect = effect_between(batch['state'].astype(float), target)
    predicted_effect = effect_between(batch['state'].astype(float), predictions)
    result = []
    for i, (ordinal, start) in enumerate(indices):
        difference = predicted_effect[i] - actual_effect[i]
        difference[2] = wrap_angle(difference[2])
        finite = bool(np.isfinite(predictions[i]).all())
        position = float(np.linalg.norm(difference[:2])) if finite else None
        angle = float(abs(difference[2])) if finite else None
        eef = float(np.linalg.norm(difference[3:])) if finite else None
        invalid_state = bool(invalid[i]) if invalid is not None else None
        row = {'episode_id': data.episodes[ordinal].entry['episode_id'],
               'lineage_id': data.episodes[ordinal].entry['lineage_id'], 'start': int(start),
               'contact': bool(batch['interval_contact'][i]),
               'movement_qualified': bool(np.linalg.norm(actual_effect[i, :2]) > .001
                                         or abs(actual_effect[i, 2]) > np.deg2rad(1)
                                         or np.linalg.norm(actual_effect[i, 3:]) > .002),
               'object_position_error_m': position, 'object_angle_error_rad': angle, 'eef_error_m': eef,
               'object_standardized_squared_error': float(np.mean((difference[:3] / effect_scale[:3]) ** 2))
               if finite else None,
               'effect_standardized_squared_error': float(np.mean((difference / effect_scale) ** 2))
               if finite else None,
               'robot_squared_errors': ((predictions[i, :10] - target[i, :10]) ** 2).tolist() if finite else None,
               'true_contact': bool(target[i, 17] >= .5),
               'predicted_contact': bool(predictions[i, 17] >= .5) if finite else False,
               'finite': finite, 'invalid_state': invalid_state,
               'success': bool(finite and not invalid_state and position <= .005
                               and angle <= np.deg2rad(5) and eef <= .01),
               'target_effect': actual_effect[i].tolist(),
               'achieved_effect': predicted_effect[i].tolist() if finite else None}
        if actions is not None:
            row['action_mse'] = float(np.mean((actions[i] - batch['actions'][i, 0]) ** 2))
            row['saturated'] = bool(np.any(np.abs(actions[i]) >= .999))
            row['action'] = actions[i].tolist()
        result.append(row)
    return result


def summarize(rows):
    results = {}
    strata = {'all': lambda r: True, 'contact': lambda r: r['contact'],
              'noncontact': lambda r: not r['contact'],
              'movement': lambda r: r['movement_qualified'],
              'contact_movement': lambda r: r['contact'] and r['movement_qualified']}
    for name, predicate in strata.items():
        subset = [r for r in rows if predicate(r)]
        finite = [r for r in subset if r['finite']]
        metric = {'count': len(subset), 'episode_groups': len({r['lineage_id'] for r in subset}),
                  'nonfinite_count': len(subset) - len(finite)}
        if subset:
            metric.update(success_rate=float(np.mean([r['success'] for r in subset])))
            if subset[0]['invalid_state'] is not None:
                metric['invalid_rate'] = float(np.mean([r['invalid_state'] for r in subset]))
        if finite:
            metric.update(object_position_rmse_m=float(np.sqrt(np.mean([r['object_position_error_m'] ** 2 for r in finite]))),
                          object_angle_mae_deg=float(np.rad2deg(np.mean([r['object_angle_error_rad'] for r in finite]))),
                          eef_position_rmse_m=float(np.sqrt(np.mean([r['eef_error_m'] ** 2 for r in finite]))),
                          object_standardized_rmse=float(np.sqrt(np.mean([r['object_standardized_squared_error'] for r in finite]))),
                          effect_standardized_rmse=float(np.sqrt(np.mean([r['effect_standardized_squared_error'] for r in finite]))),
                          robot_rmse_by_dimension=np.sqrt(np.mean([r['robot_squared_errors'] for r in finite], axis=0)).tolist())
            tp = sum(r['true_contact'] and r['predicted_contact'] for r in finite)
            fp = sum(not r['true_contact'] and r['predicted_contact'] for r in finite)
            fn = sum(r['true_contact'] and not r['predicted_contact'] for r in finite)
            metric.update(contact_precision=tp / max(tp + fp, 1), contact_recall=tp / max(tp + fn, 1),
                          contact_f1=2 * tp / max(2 * tp + fp + fn, 1))
            if 'action_mse' in finite[0]:
                metric.update(action_mse=float(np.mean([r['action_mse'] for r in finite])),
                              saturation_rate=float(np.mean([r['saturated'] for r in finite])))
        results[name] = metric
    return results


def _check_role(saved, role):
    if saved.get('selected_for') != role or saved['config']['objective'] not in ('both', role):
        raise ValueError(f'checkpoint role must be validation-selected {role}')


def _setup(checkpoint, output_dir, role):
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    model, saved = model_from_checkpoint(checkpoint)
    _check_role(saved, role)
    torch.set_num_threads(saved['config']['torch_threads'])
    data = LearningData(saved['config']['dataset'])
    if data.fingerprint != saved['data_fingerprint']:
        raise ValueError('evaluation dataset fingerprint differs from training')
    data.verify_export(saved['config']['derived'])
    return model, saved, data, output


def evaluate_dynamics(checkpoint, output_dir, horizons=(1, 5, 10, 20), action_agnostic=None):
    model, saved, data, output = _setup(checkpoint, output_dir, 'forward')
    models = {'model': model}
    if action_agnostic:
        reference, reference_saved = model_from_checkpoint(action_agnostic)
        _check_role(reference_saved, 'forward')
        if not reference.action_agnostic or reference_saved['data_fingerprint'] != data.fingerprint:
            raise ValueError('invalid action-agnostic reference')
        matched_keys = ('variant', 'seed', 'width', 'horizon', 'effect_dim', 'learning_rate', 'weight_decay',
                        'batch_size', 'max_steps', 'validation_interval', 'gradient_clip', 'overfit_samples')
        if (any(saved['config'][k] != reference_saved['config'][k] for k in matched_keys)
                or saved['normalizers'] != reference_saved['normalizers']):
            raise ValueError('reference must use matched seed, architecture, data and training settings')
        models['action_agnostic'] = reference
    output.mkdir(parents=True, exist_ok=False)
    report = {'split': 'val', 'checkpoint': str(checkpoint), 'checkpoint_hash': sha256_file(checkpoint),
              'training_seed': saved['config']['seed'],
              'data_fingerprint': data.fingerprint, 'metrics': {}, 'evaluation_provenance': provenance(),
              'rollout': 'autoregressive; recorded actions; no future-state feedback',
              'aggregation': 'window-weighted descriptive metrics, not independent trials'}
    if action_agnostic:
        report['action_agnostic_checkpoint'] = str(action_agnostic)
        report['action_agnostic_hash'] = sha256_file(action_agnostic)
    with (output / 'windows.jsonl').open('w') as log:
        for horizon in horizons:
            indices = data.indices('val', horizon)
            if not len(indices):
                report['metrics'][str(horizon)] = {'count': 0}
                continue
            batch = data.batch(indices, horizon)
            effect_scale = np.asarray(data.fit_normalizers(data.indices('train', horizon), horizon)['effect']['scale'])
            methods = {**models, 'persistence': None, 'action_shuffled': model}
            permutation = np.random.default_rng(0).permutation(len(indices))
            report['metrics'][str(horizon)] = {}
            for name, network in methods.items():
                predictions = []
                for start in range(0, len(indices), 512):
                    stop = start + 512
                    current = torch.from_numpy(batch['state'][start:stop])
                    action = batch['actions'][permutation[start:stop]] if name == 'action_shuffled' else batch['actions'][start:stop]
                    predictions.append(current.numpy() if network is None else rollout(network, current, torch.from_numpy(action)).numpy())
                rows = _rows(data, indices, batch, np.concatenate(predictions), effect_scale)
                report['metrics'][str(horizon)][name] = summarize(rows)
                for row in rows:
                    log.write(json.dumps({'horizon': horizon, 'method': name, **row}, allow_nan=False) + '\n')
    atomic_json(output / 'summary.json', report)
    return report


def evaluate_inverse(checkpoint, output_dir, count=200, seed=0):
    if count < 1:
        raise ValueError('count must be positive')
    model, saved, data, output = _setup(checkpoint, output_dir, 'inverse')
    indices = data.indices('val', 1)
    all_batch = data.batch(indices)
    rng = np.random.default_rng(seed)
    n = min(count, len(indices))
    if n == 0:
        raise ValueError('validation windows must be nonempty')
    output.mkdir(parents=True, exist_ok=False)
    chosen = []
    for mask, budget in ((all_batch['interval_contact'], n // 2), (~all_batch['interval_contact'], n - n // 2)):
        chosen.extend(rng.permutation(np.flatnonzero(mask))[:budget])
    remainder = np.setdiff1d(np.arange(len(indices)), chosen)
    chosen.extend(rng.permutation(remainder)[:n - len(chosen)])
    indices = indices[np.sort(chosen)]
    batch = data.batch(indices)
    with torch.inference_mode():
        predicted_actions = model.inverse_1(torch.from_numpy(batch['state']), torch.from_numpy(batch['effect'])).numpy()
    commands = {'replay': batch['actions'][:, 0], 'zero': np.zeros((n, 3), np.float32), 'inverse': predicted_actions}
    observed = {key: [] for key in commands}
    invalid = {key: [] for key in commands}
    environment = yaml.safe_load((data.root / 'environment/config.yaml').read_text())
    env = PlanarPushEnv(config=environment.get('environment', environment), model_path=str(data.root / 'environment/scene.xml'))
    loaded_id, arrays = None, None
    try:
        for i, (ordinal, start) in enumerate(indices):
            entry = data.episodes[ordinal]
            if entry.entry['episode_id'] != loaded_id:
                meta, arrays = read_episode(data.root, entry.entry['episode_id'])
                if meta['model_hash'] != data.hashes['environment/scene.xml'] or meta['config_hash'] != data.hashes['environment/config.yaml']:
                    raise ValueError('replay model/config hash mismatch')
                if meta['mujoco_version'] != mujoco.__version__:
                    raise ValueError('replay MuJoCo version mismatch')
                loaded_id = entry.entry['episode_id']
            env.reset(seed=meta.get('seed', 0))
            snapshot = deepcopy(meta['initial_snapshot'])
            snapshot['integration'] = arrays['simulator/integration_state'][start].copy()
            snapshot['steps'] = int(snapshot.get('steps', 0)) + int(start)
            snapshot['contact_during_step'] = bool(arrays['contact/interval_any'][start - 1]) if start else bool(snapshot.get('contact_during_step', False))
            for method, action in commands.items():
                env.restore_state(snapshot)
                state, _, terminated, _, info = env.step(action[i])
                observed[method].append(state)
                invalid[method].append(bool(info['invalid_state']))
    finally:
        env.close()
    report = {'split': 'val', 'oracle': True, 'checkpoint': str(checkpoint),
              'checkpoint_hash': sha256_file(checkpoint), 'data_fingerprint': data.fingerprint,
              'seed': seed, 'evaluation_provenance': provenance(),
              'sampling': 'contact/noncontact balanced without replacement, remainder filled',
              'movement_definition': 'object translation>1mm OR |yaw|>1deg OR EEF translation>2mm',
              'tolerances': {'object_m': .005, 'yaw_deg': 5, 'eef_m': .01},
              'metrics': {}, 'warning': 'future achieved effects are privileged diagnostic commands, not task success'}
    with (output / 'windows.jsonl').open('w') as log:
        for method, predictions in observed.items():
            rows = _rows(data, indices, batch, predictions, np.asarray(saved['normalizers']['effect']['scale']),
                         commands[method], invalid[method])
            report['metrics'][method] = summarize(rows)
            for row in rows:
                log.write(json.dumps({'method': method, **row}, allow_nan=False) + '\n')
    np.savez_compressed(output / 'transitions.npz', indices=indices, state=batch['state'], target=batch['future'][:, 0],
                        desired_effect=batch['effect'], **{f'{k}_state': np.asarray(v) for k, v in observed.items()},
                        **{f'{k}_action': v for k, v in commands.items()})
    atomic_json(output / 'summary.json', report)
    return report
