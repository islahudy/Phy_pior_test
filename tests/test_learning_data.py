import json

import h5py
import numpy as np
import pytest

from test_dataset import real_dataset  # noqa: F401
from physical_prior.dataset import read_episode
from physical_prior.learning_data import LearningData, build_observations, interaction_effect


def test_observation_and_effect_are_causal(real_dataset):
    _, arrays = read_episode(real_dataset, 'ep_000000')
    state = build_observations(arrays)
    assert state.shape == (46, 18)
    np.testing.assert_array_equal(state[:, :3], arrays['robot/joint_pos'])
    np.testing.assert_array_equal(state[:, 17], arrays['contact/flag'])
    arrays['contact/interval_any'][:] = ~arrays['contact/interval_any']
    np.testing.assert_array_equal(build_observations(arrays), state)
    effect = interaction_effect(arrays, 0, 10)
    np.testing.assert_allclose(effect[:2], state[10, 10:12] - state[0, 10:12])
    np.testing.assert_allclose(effect[3:], state[10, 6:8] - state[0, 6:8])
    arrays['world/object_yaw'][:2, 0] = [np.pi - 0.01, -np.pi + 0.01]
    assert interaction_effect(arrays, 0, 1)[2] == pytest.approx(0.02, abs=1e-6)


def test_indices_and_training_only_normalizers(real_dataset):
    data = LearningData(real_dataset)
    indices = data.indices('train', 1)
    assert indices.shape == (45, 2)
    assert len(data.indices('train', 10)) == 36
    batch = data.batch(indices[:2], 1, 5)
    assert batch['state'].shape == (2, 18)
    assert batch['actions'].shape == (2, 1, 3)
    assert batch['effect'].shape == (2, 5)
    stats = data.fit_normalizers(indices, 1, 5)
    assert all(np.isfinite(v) for v in stats['effect']['scale'])
    with pytest.raises(ValueError, match='train'):
        data.fit_normalizers(data.indices('val', 1), 1, 5)
    with h5py.File(real_dataset / 'shards/shard_00000.hdf5', 'r+') as f:
        f['episodes/ep_000001/robot/joint_pos'][:] = 999
    changed = LearningData(real_dataset).fit_normalizers(indices, 1, 5)
    for field in ('state', 'delta', 'effect'):
        assert changed[field] == stats[field]


def test_intermediate_terminal_never_leaks(real_dataset):
    with h5py.File(real_dataset / 'shards/shard_00000.hdf5', 'r+') as f:
        f['episodes/ep_000000/truncated'][4] = True
    data = LearningData(real_dataset)
    assert len(data.indices('train', 1)) == 5
    assert len(data.indices('train', 5)) == 1
    assert len(data.indices('train', 6)) == 0


def test_lineage_leakage_and_invalid_shapes_fail(real_dataset):
    p = real_dataset / 'manifest.json'
    manifest = json.loads(p.read_text())
    manifest['episodes'][1]['lineage_id'] = manifest['episodes'][0]['lineage_id']
    p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='lineage'):
        LearningData(real_dataset)


def test_cache_detects_dataset_change(real_dataset, tmp_path):
    data = LearningData(real_dataset)
    output = tmp_path / 'derived'
    data.export(output)
    data.verify_export(output)
    with pytest.raises(FileExistsError):
        data.export(output)
    with h5py.File(real_dataset / 'shards/shard_00000.hdf5', 'r+') as f:
        f['episodes/ep_000000/robot/joint_pos'][0, 0] += .01
    with pytest.raises(ValueError, match='fingerprint'):
        LearningData(real_dataset).verify_export(output)


def test_invalid_action_and_nonfinite_are_rejected(real_dataset):
    with h5py.File(real_dataset / 'shards/shard_00000.hdf5', 'r+') as f:
        f['episodes/ep_000000/action/normalized'][0, 0] = 2
    with pytest.raises(ValueError, match='action'):
        LearningData(real_dataset)


@pytest.mark.parametrize('identity', ['seed', 'reset'])
def test_other_source_identities_cannot_cross_splits(real_dataset, identity):
    with h5py.File(real_dataset / 'shards/shard_00000.hdf5', 'r+') as f:
        source = json.loads(f['episodes/ep_000000'].attrs['metadata'])
        group = f['episodes/ep_000001']
        target = json.loads(group.attrs['metadata'])
        if identity == 'seed':
            target['seed'] = source['seed']
            target['seed_lineage']['episode'] = source['seed_lineage']['episode']
        else:
            target['initial_snapshot']['integration'] = source['initial_snapshot']['integration']
            target['initial_snapshot']['physics'] = source['initial_snapshot']['physics']
        group.attrs['metadata'] = json.dumps(target)
    with pytest.raises(ValueError, match='source identity'):
        LearningData(real_dataset)


@pytest.mark.parametrize('artifact', ['indices', 'schema', 'normalizer'])
def test_modified_derived_artifacts_are_rejected(real_dataset, tmp_path, artifact):
    data = LearningData(real_dataset)
    output = tmp_path / 'derived'
    data.export(output)
    if artifact == 'indices':
        np.save(output / 'val_h1.npy', np.zeros((1, 2), np.int64))
    else:
        file = output / ('audit.json' if artifact == 'schema' else 'normalizers_h1_d5.json')
        payload = json.loads(file.read_text())
        if artifact == 'schema':
            payload['schema_version'] = 99
        else:
            payload['effect']['mean'][0] += .1
        file.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='derived'):
        data.verify_export(output)
