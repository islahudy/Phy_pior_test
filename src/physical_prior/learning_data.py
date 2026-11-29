"""Read-only physical-learning adapter; raw episodes remain the source of truth."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.validation import sha256_file


OBS_FIELDS = (
    'robot/joint_pos', 'robot/joint_vel', 'robot/eef_pos', 'robot/eef_vel',
    'world/object_pos', 'world/object_yaw', 'world/object_linvel',
    'world/object_angvel', 'contact/flag',
)
READ_FIELDS = (*OBS_FIELDS, 'action/normalized', 'action/command', 'terminated',
               'truncated', 'timestamp', 'contact/interval_any')


def wrap_angle(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def build_observations(arrays):
    yaw = arrays['world/object_yaw']
    state = np.column_stack([
        *(arrays[k] for k in OBS_FIELDS[:5]), np.sin(yaw), np.cos(yaw),
        arrays['world/object_linvel'], arrays['world/object_angvel'], arrays['contact/flag'],
    ]).astype(np.float32)
    if state.ndim != 2 or state.shape[1] != 18 or not np.isfinite(state).all():
        raise ValueError('invalid 18D observation shape or nonfinite state')
    return state


def interaction_effect(arrays, start, horizon, effect_dim=5):
    if effect_dim not in (3, 5) or horizon < 1 or start < 0:
        raise ValueError('invalid effect dimension, horizon or start')
    end = start + horizon
    if end >= len(arrays['world/object_pos']):
        raise ValueError('effect crosses episode boundary')
    return np.r_[
        arrays['world/object_pos'][end].astype(float) - arrays['world/object_pos'][start],
        wrap_angle(float(arrays['world/object_yaw'][end, 0]) - float(arrays['world/object_yaw'][start, 0])),
        arrays['robot/eef_pos'][end].astype(float) - arrays['robot/eef_pos'][start],
    ][:effect_dim].astype(np.float32)


@dataclass
class Episode:
    entry: dict
    metadata: dict
    state: np.ndarray
    arrays: dict
    stop: int


def _statistics(values, floor):
    values = np.asarray(values, dtype=np.float64)
    std = values.std(axis=0)
    return {'mean': values.mean(axis=0).tolist(), 'scale': np.maximum(std, floor).tolist(),
            'floor': floor, 'std': std.tolist(), 'min': values.min(axis=0).tolist(),
            'max': values.max(axis=0).tolist(), 'count': len(values),
            'floored_dimensions': np.flatnonzero(std < floor).tolist()}


class LearningData:
    """Load only learning fields, validate splits, and index by (episode ordinal, step)."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        entries = self.manifest['episodes']
        self.splits = {s: json.loads((self.root / f'splits/{s}.json').read_text())
                       for s in ('train', 'val', 'test')}
        all_ids = [x for values in self.splits.values() for x in values]
        if len(set(all_ids)) != len(all_ids) or set(all_ids) != {e['episode_id'] for e in entries}:
            raise ValueError('split overlap, missing or duplicate episode IDs')
        if len(entries) != len(all_ids):
            raise ValueError('duplicate manifest episode IDs')
        groups = {}
        for e in entries:
            if e['episode_id'] not in self.splits[e['split']]:
                raise ValueError('split metadata mismatch')
            for kind in ('lineage_id', 'counterfactual_group_id'):
                key = (kind, e.get(kind))
                if key[1] is not None:
                    if key in groups and groups[key] != e['split']:
                        raise ValueError(f'{kind} lineage leakage')
                    groups[key] = e['split']
        paths = ['manifest.json', 'environment/scene.xml', 'environment/config.yaml',
                 *(f'splits/{s}.json' for s in self.splits), *sorted({e['shard'] for e in entries})]
        self.hashes = {p: sha256_file(self.root / p) for p in paths}
        self.fingerprint = hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()
        self.episodes = []
        handles = {}
        try:
            for e in entries:
                shard = e['shard']
                if shard not in handles:
                    handles[shard] = h5py.File(self.root / shard, 'r')
                group = handles[shard][f'episodes/{e["episode_id"]}']
                meta = json.loads(group.attrs['metadata'])
                for key in ('episode_id', 'num_steps', 'split', 'lineage_id'):
                    if meta[key] != e[key]:
                        raise ValueError(f'{key} metadata mismatch')
                arrays = {k: group[k][:] for k in READ_FIELDS}
                state = build_observations(arrays)
                count = int(e['num_steps'])
                if state.shape != (count + 1, 18):
                    raise ValueError('state/action alignment mismatch')
                action = arrays['action/normalized']
                if action.shape != (count, 3) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
                    raise ValueError('invalid normalized action')
                dt = float(meta['control_dt'])
                if not np.isclose(dt, .05) or not np.allclose(np.diff(arrays['timestamp']), dt, atol=1e-9):
                    raise ValueError('unexpected control interval')
                if not np.allclose(arrays['action/command'], action * meta['max_joint_speed'], atol=1e-6):
                    raise ValueError('action scaling mismatch')
                for k in ('terminated', 'truncated', 'contact/interval_any'):
                    if arrays[k].shape != (count,):
                        raise ValueError(f'invalid transition shape: {k}')
                endings = np.flatnonzero(arrays['terminated'] | arrays['truncated'])
                stop = int(endings[0] + 1) if len(endings) else count
                self.episodes.append(Episode(e, meta, state, arrays, stop))
        finally:
            for handle in handles.values():
                handle.close()
        by_id = {e.entry['episode_id']: e for e in self.episodes}
        identities = {}
        for e in self.episodes:
            branch = e.metadata.get('branch')
            if branch and by_id[branch['source_episode']].entry['split'] != e.entry['split']:
                raise ValueError('branch source split leakage')
            lineage = e.metadata.get('seed_lineage', {})
            snapshot = e.metadata['initial_snapshot']
            physics = json.dumps(snapshot['physics'], sort_keys=True).encode()
            reset_hash = hashlib.sha256(np.asarray(snapshot['integration'], np.float64).tobytes() + physics).hexdigest()
            trajectory_hash = hashlib.sha256(e.state.tobytes() + e.arrays['action/normalized'].tobytes() + physics).hexdigest()
            source_keys = [('seed', lineage.get('dataset'), lineage.get('episode', e.metadata['seed'])),
                           ('reset', reset_hash), ('trajectory', trajectory_hash)]
            for key in source_keys:
                if key in identities and identities[key] != e.entry['split']:
                    raise ValueError(f'{key[0]} source identity crosses splits')
                identities[key] = e.entry['split']

    def indices(self, split, horizon=1):
        if split not in self.splits or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError('invalid split or horizon')
        result = []
        for ordinal, e in enumerate(self.episodes):
            if e.entry['split'] != split:
                continue
            for t in range(e.stop - horizon + 1):
                # Invalid-state endings are not eligible BC supervision; valid time limits remain.
                if e.metadata.get('termination_reason') == 'invalid_state' and t + horizon == e.stop:
                    continue
                yaw = e.arrays['world/object_yaw'][t:t + horizon + 1, 0].astype(float)
                if abs(yaw[-1] - yaw[0]) >= np.pi or np.ptp(yaw) >= 2 * np.pi:
                    continue
                result.append((ordinal, t))
        return np.asarray(result, dtype=np.int64).reshape(-1, 2)

    def batch(self, indices, horizon=1, effect_dim=5):
        state, future, action, effects, contact = [], [], [], [], []
        for ordinal, t in indices:
            e = self.episodes[int(ordinal)]
            t = int(t)
            if t < 0 or t + horizon > e.stop:
                raise ValueError('window crosses terminal or episode boundary')
            state.append(e.state[t])
            future.append(e.state[t + 1:t + horizon + 1])
            action.append(e.arrays['action/normalized'][t:t + horizon])
            effects.append(interaction_effect(e.arrays, t, horizon, effect_dim))
            contact.append(bool(np.any(e.arrays['contact/interval_any'][t:t + horizon])))
        return {'state': np.asarray(state, np.float32), 'future': np.asarray(future, np.float32),
                'actions': np.asarray(action, np.float32), 'effect': np.asarray(effects, np.float32),
                'interval_contact': np.asarray(contact, bool), 'indices': np.asarray(indices, np.int64)}

    def fit_normalizers(self, indices, horizon=1, effect_dim=5, floor=1e-6):
        if not len(indices) or not np.isfinite(floor) or floor <= 0:
            raise ValueError('nonempty train indices and positive finite scale floor required')
        allowed = set(map(tuple, self.indices('train', horizon)))
        if len(set(map(tuple, indices))) != len(indices) or any(tuple(i) not in allowed for i in indices):
            raise ValueError('normalizers require unique eligible train indices')
        state_rows, transitions = set(), set()
        for ordinal, t in indices:
            state_rows.update((int(ordinal), k) for k in range(int(t), int(t) + horizon + 1))
            transitions.update((int(ordinal), k) for k in range(int(t), int(t) + horizon))
        states = np.asarray([self.episodes[o].state[t, :17] for o, t in sorted(state_rows)])
        deltas = np.asarray([self.episodes[o].state[t + 1, :17] - self.episodes[o].state[t, :17]
                             for o, t in sorted(transitions)])
        effects = self.batch(indices, horizon, effect_dim)['effect']
        return {'state': _statistics(states, floor), 'delta': _statistics(deltas, floor),
                'effect': _statistics(effects, floor), 'horizon': horizon, 'effect_dim': effect_dim,
                'split': 'train', 'fingerprint': self.fingerprint,
                'train_indices_sha256': hashlib.sha256(np.asarray(indices, np.int64).tobytes()).hexdigest()}

    def export(self, output, horizons=(1, 10)):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        counts = {}
        for horizon in horizons:
            counts[str(horizon)] = {}
            for split in self.splits:
                indices = self.indices(split, horizon)
                np.save(output / f'{split}_h{horizon}.npy', indices, allow_pickle=False)
                counts[str(horizon)][split] = len(indices)
            for dim in (3, 5):
                norm = self.fit_normalizers(self.indices('train', horizon), horizon, dim)
                atomic_json(output / f'normalizers_h{horizon}_d{dim}.json', norm)
        validation = self.root / 'validation_report.json'
        prior = json.loads(validation.read_text()) if validation.exists() else None
        report = {'schema_version': 1, 'root': str(self.root), 'fingerprint': self.fingerprint,
                  'hashes': self.hashes, 'window_counts': counts,
                  'episodes': {s: len(ids) for s, ids in self.splits.items()},
                  'transitions': {s: sum(e.entry['num_steps'] for e in self.episodes if e.entry['split'] == s)
                                  for s in self.splits},
                  'exclusions_h1': {s: sum(e.entry['num_steps'] for e in self.episodes if e.entry['split'] == s)
                                    - counts['1'][s] for s in self.splits} if 1 in horizons else {},
                  'existing_validation': {'passed': prior.get('passed'), 'replay_segments': len(prior.get('replays', []))}
                  if prior else None,
                  'validation_scope': 'adapter checks added; existing raw validation reused, not rerun',
                  'evaluation_scope': 'IID episode/lineage holdout; no OOD claim'}
        atomic_json(output / 'audit.json', report)
        return report

    def verify_export(self, output):
        output = Path(output)
        report = json.loads((output / 'audit.json').read_text())
        if report.get('schema_version') != 1:
            raise ValueError('unsupported derived schema version')
        if report['fingerprint'] != self.fingerprint:
            raise ValueError('derived fingerprint differs from raw dataset')
        # Compare frozen artifacts to the current adapter rather than silently rebuilding a changed pool.
        for horizon_text, counts in report['window_counts'].items():
            horizon = int(horizon_text)
            for split in self.splits:
                stored = np.load(output / f'{split}_h{horizon}.npy', allow_pickle=False)
                expected = self.indices(split, horizon)
                if stored.dtype != np.int64 or not np.array_equal(stored, expected) or len(stored) != counts[split]:
                    raise ValueError('derived indices differ from eligible source windows')
            for dim in (3, 5):
                stored = json.loads((output / f'normalizers_h{horizon}_d{dim}.json').read_text())
                expected = self.fit_normalizers(self.indices('train', horizon), horizon, dim)
                if stored != expected:
                    raise ValueError('derived normalizers differ from train-only source statistics')
