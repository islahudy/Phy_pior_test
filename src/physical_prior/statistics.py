"""Descriptive statistics and predeclared coverage gates from raw episodes."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import h5py
import numpy as np
import yaml

from physical_prior.collection import atomic_json


def episodes(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    shards = defaultdict(list)
    for entry in manifest['episodes']:
        shards[entry['shard']].append(entry)
    for shard, entries in sorted(shards.items()):
        with h5py.File(path / shard, 'r') as handle:
            for entry in entries:
                group = handle['episodes'][entry['episode_id']]
                arrays = {}
                group.visititems(lambda name, item: arrays.update({name: item[:]})
                                 if isinstance(item, h5py.Dataset) else None)
                yield entry, json.loads(group.attrs['metadata']), arrays


def distribution(values, bins=20, bounds=None):
    data = np.asarray(values, dtype=float).reshape(-1)
    if not data.size:
        return {'count': 0, 'histogram': [], 'edges': []}
    counts, edges = np.histogram(data, bins=bins, range=bounds)
    return {'count': int(data.size), 'min': float(data.min()), 'max': float(data.max()),
            'mean': float(data.mean()), 'std': float(data.std()),
            'quantiles_0_25_50_75_95_100': np.quantile(data, [0, .25, .5, .75, .95, 1]).tolist(),
            'histogram': counts.tolist(), 'edges': edges.tolist()}


def dataset_statistics(path, *, plots=True):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    config = yaml.safe_load((path / 'environment/config.yaml').read_text())
    limits = config['validation']
    mode_data = defaultdict(lambda: defaultdict(list))
    split_counts = defaultdict(lambda: {'episodes': 0, 'transitions': 0, 'by_mode': Counter()})
    reasons = defaultdict(Counter)
    normalization = {}
    samples, parameter_values, local_points = [], [], []
    invalid_forces = 0
    for entry, metadata, arrays in episodes(path):
        mode, split = entry['collection_mode'], entry['split']
        target = mode_data[mode]
        n = entry['num_steps']
        split_counts[split]['episodes'] += 1
        split_counts[split]['transitions'] += n
        split_counts[split]['by_mode'][mode] += n
        reasons[mode][metadata['termination_reason']] += 1
        target['episode_lengths'].append(n)
        target['actions'].append(arrays['action/normalized'])
        target['contacts'].append(arrays['contact/interval_any'])
        target['impulses'].append(np.linalg.norm(arrays['contact/interval_impulse_world'], axis=1))
        flags = arrays['contact/interval_any']
        changes = np.diff(np.r_[False, flags, False].astype(int))
        target['contact_durations'].extend(((np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)) * .05).tolist())
        target['contact_establishments'].append(int(np.count_nonzero(np.diff(np.r_[arrays['contact/flag'][0], flags].astype(int)) == 1)))
        target['contact_losses'].append(int(np.count_nonzero(np.diff(np.r_[arrays['contact/flag'][0], flags].astype(int)) == -1)))
        positions, yaw = arrays['world/object_pos'], arrays['world/object_yaw'][:, 0]
        for horizon in [1, 10]:
            if n >= horizon:
                delta = positions[horizon:] - positions[:-horizon]
                angle = (yaw[horizon:] - yaw[:-horizon] + np.pi) % (2 * np.pi) - np.pi
                target[f'effect_{horizon}'].append(np.column_stack([delta, angle]))
        valid = arrays['contact/events/force_valid']
        invalid_forces += int(np.count_nonzero(~valid))
        is_robot = arrays['contact/events/pair_type'] == 0
        force = arrays['contact/events/force_on_object_world'][valid & is_robot]
        target['forces'].append(np.linalg.norm(force, axis=1))
        if 'contact/events/position_object' in arrays:
            local_points.append(arrays['contact/events/position_object'][is_robot, :2])
        physics = metadata['initial_snapshot']['physics']
        parameter_values.append([physics['mass_kg'], physics['friction']])
        if split == 'train':
            for name in ['robot/joint_pos', 'robot/joint_vel', 'robot/eef_pos', 'robot/eef_vel',
                         'world/object_pos', 'world/object_yaw', 'world/object_linvel', 'world/object_angvel']:
                values = arrays[name].astype(np.float64)
                if name not in normalization:
                    normalization[name] = {'count': 0, 'sum': np.zeros(values.shape[1]), 'sum_squared': np.zeros(values.shape[1])}
                norm = normalization[name]
                norm['count'] += len(values)
                norm['sum'] += values.sum(axis=0)
                norm['sum_squared'] += (values * values).sum(axis=0)
        if len(samples) < 6 and (mode == 'contact_exploration' or len(samples) < 1):
            samples.append((entry, arrays))

    modes = {}
    plot_effects = {}
    for mode, values in mode_data.items():
        contacts = np.concatenate(values['contacts'])
        actions = np.concatenate(values['actions'])
        result = {'episodes': len(values['episode_lengths']), 'transitions': len(contacts),
                  'termination_reasons': dict(reasons[mode]),
                  'invalid_episodes': int(sum(count for reason, count in reasons[mode].items()
                                              if reason not in ['time_limit', 'branch_horizon', 'budget_exhausted'])),
                  'contact_interval_fraction': float(contacts.mean()),
                  'contact_duration_s': distribution(values['contact_durations']),
                  'contact_establishments': int(sum(values['contact_establishments'])),
                  'contact_losses': int(sum(values['contact_losses'])),
                  'actions': [distribution(actions[:, i], bounds=(-1, 1)) for i in range(3)],
                  'force_norm_n': distribution(np.concatenate(values['forces'])),
                  'impulse_norm_ns': distribution(np.concatenate(values['impulses']))}
        for horizon in [1, 10]:
            effect = np.concatenate(values[f'effect_{horizon}']) if values[f'effect_{horizon}'] else np.empty((0, 3))
            displacement = np.linalg.norm(effect[:, :2], axis=1)
            nontrivial = (displacement > limits['nontrivial_translation_m']) | (abs(effect[:, 2]) > limits['nontrivial_rotation_rad'])
            bins = limits['translation_direction_bins']
            direction, _ = np.histogram(np.arctan2(effect[displacement > limits['nontrivial_translation_m'], 1],
                                                   effect[displacement > limits['nontrivial_translation_m'], 0]),
                                       bins=bins, range=(-np.pi, np.pi))
            result[f'window_{horizon}'] = {'count': len(effect),
                'nontrivial_fraction': float(nontrivial.mean()) if len(effect) else 0.,
                'near_zero_fraction': float((~nontrivial).mean()) if len(effect) else 0.,
                'translation_m': distribution(displacement), 'yaw_rad': distribution(effect[:, 2]),
                'positive_yaw_count': int(np.count_nonzero(effect[:, 2] > .001)),
                'negative_yaw_count': int(np.count_nonzero(effect[:, 2] < -.001)),
                'yaw_sign_threshold_rad': .001,
                'translation_direction_counts': direction.tolist(),
                'translation_direction_bins_covered': int(np.count_nonzero(direction))}
            if horizon == 10:
                plot_effects[mode] = effect
        modes[mode] = result

    d2 = modes.get('contact_exploration', {})
    motion = d2.get('window_10', {})
    d1 = modes.get('random_motor', {})
    gates = {
        'd2_contact': d2.get('contact_interval_fraction', 0) >= limits['d2_contact_fraction_min'],
        'd2_nontrivial_motion': motion.get('nontrivial_fraction', 0) >= limits['d2_nontrivial_window_fraction_min'],
        'translation_directions': motion.get('translation_direction_bins_covered', 0) >= limits['min_translation_direction_bins'],
        'both_yaw_signs': not limits['require_both_yaw_signs'] or (motion.get('positive_yaw_count', 0) > 0 and motion.get('negative_yaw_count', 0) > 0),
        'd2_better_contact_than_d1': not limits['require_d2_better_than_d1'] or d2.get('contact_interval_fraction', 0) > d1.get('contact_interval_fraction', 1),
        'd2_better_motion_than_d1': not limits['require_d2_better_than_d1'] or motion.get('nontrivial_fraction', 0) > d1.get('window_10', {}).get('nontrivial_fraction', 1),
        'all_contact_forces_valid': invalid_forces == 0,
    }
    parameters = np.array(parameter_values)
    points = np.concatenate(local_points) if local_points else np.empty((0, 2))
    contact_hist, x_edges, y_edges = np.histogram2d(points[:, 0], points[:, 1], bins=20,
                                                 range=[[-.05, .05], [-.035, .035]])
    stats = {'by_mode': modes, 'by_split': dict(split_counts),
             'physics': {'mass_kg': distribution(parameters[:, 0], bounds=(.1, .3)),
                         'friction': distribution(parameters[:, 1], bounds=(.3, .9))},
             'contact_locations_object_xy': {'histogram': contact_hist.tolist(),
                 'x_edges': x_edges.tolist(), 'y_edges': y_edges.tolist()},
             'invalid_force_records': invalid_forces, 'coverage_thresholds': limits,
             'coverage_gates': gates, 'coverage_pass': all(gates.values()),
             'collection_seconds': manifest['collection_seconds'],
             'transitions_per_second': manifest['transitions_per_second'],
             'dataset_bytes': sum(p.stat().st_size for p in path.rglob('*') if p.is_file()),
             'note': 'Descriptive random episode holdout, not an out-of-distribution test. No-contact/failure records retained.'}
    atomic_json(path / 'statistics.json', stats)
    train_stats = {'split': 'train', 'raw_fields_only': True, 'fields': {}}
    for name, value in normalization.items():
        mean = value['sum'] / value['count']
        std = np.sqrt(np.maximum(value['sum_squared'] / value['count'] - mean * mean, 0))
        train_stats['fields'][name] = {'count': value['count'], 'mean': mean, 'std': std}
    atomic_json(path / 'train_normalization.json', train_stats)
    if plots:
        plot_statistics(path, stats, plot_effects, points, samples)
    return stats


def plot_statistics(path, stats, effects, points, samples):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2] / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = path / 'plots'
    directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    modes = list(stats['by_mode'])
    x = np.arange(len(modes))
    axes[0, 0].bar(x - .18, [stats['by_mode'][m]['contact_interval_fraction'] for m in modes], .36, label='contact interval')
    axes[0, 0].bar(x + .18, [stats['by_mode'][m]['window_10']['nontrivial_fraction'] for m in modes], .36, label='nontrivial 10-step effect')
    axes[0, 0].axhline(.2, color='gray', ls='--')
    axes[0, 0].set(xticks=x, xticklabels=modes, ylim=(0, 1), title='Predeclared coverage gate')
    axes[0, 0].legend(fontsize=8)
    for mode, effect in effects.items():
        axes[0, 1].scatter(effect[::max(1, len(effect)//3000), 0] * 100,
                           effect[::max(1, len(effect)//3000), 1] * 100, s=3, alpha=.3, label=mode)
        axes[1, 0].hist(np.degrees(effect[:, 2]), bins=60, alpha=.5, label=mode)
    axes[0, 1].set(xlabel='10-step dx (cm)', ylabel='10-step dy (cm)', title='Translation coverage')
    axes[1, 0].set(xlabel='10-step wrapped yaw (deg)', ylabel='Windows', title='Rotation coverage')
    axes[1, 0].legend(fontsize=8)
    if len(points):
        axes[1, 1].hist2d(points[:, 0] * 100, points[:, 1] * 100, bins=30)
    axes[1, 1].set(xlabel='Contact object-frame x (cm)', ylabel='Contact object-frame y (cm)', title='Physics-substep contact locations')
    fig.tight_layout()
    fig.savefig(directory / 'coverage.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (entry, arrays) in zip(axes.flat, samples):
        pos, eef = arrays['world/object_pos'], arrays['robot/eef_pos']
        ax.plot(eef[:, 0], eef[:, 1], label='fingertip', alpha=.7)
        ax.plot(pos[:, 0], pos[:, 1], label='object', lw=2)
        ax.scatter(pos[[0, -1], 0], pos[[0, -1], 1], marker='x')
        ax.set(title=f"{entry['episode_id']} / {entry['collection_mode']}", xlabel='world x (m)', ylabel='world y (m)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(samples):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(directory / 'representative_rollouts.png', dpi=150)
    plt.close(fig)
