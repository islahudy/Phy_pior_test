import numpy as np
import pytest
import yaml

from physical_prior.env import PlanarPushEnv
from physical_prior.policies import ContactExploration, RandomMotor
from physical_prior.collection import collect_dataset, split_episodes
from physical_prior.dataset import read_episode
from physical_prior.statistics import dataset_statistics
from physical_prior.validation import validate_dataset


def config():
    with open('configs/collection.yaml') as stream:
        return yaml.safe_load(stream)['collection']


def test_random_motor_is_bounded_correlated_and_has_zero_commands():
    env = PlanarPushEnv()
    env.reset(seed=4)
    policy = RandomMotor(config(), seed=4)
    actions = np.array([policy.act(env, k) for k in range(200)])
    assert actions.shape == (200, 3)
    assert np.max(abs(actions)) <= 1
    assert np.any(np.all(actions == 0, axis=1))
    assert np.mean(np.all(actions[1:] == actions[:-1], axis=1)) > .5


def test_contact_policy_records_all_faces_and_real_contact():
    env = PlanarPushEnv()
    faces, contact_steps = set(), 0
    for seed in range(12):
        policy = ContactExploration(config(), seed)
        policy.reset_environment(env)
        faces.add(policy.metadata['face'])
        for step in range(70):
            _, _, terminated, truncated, info = env.step(policy.act(env, step))
            contact_steps += info['contact_during_step']
            if terminated or truncated:
                break
    assert faces == {0, 1, 2, 3}
    assert contact_steps > 12 * 70 * .20


def test_exact_budget_schema_branches_and_train_statistics(tmp_path):
    output = tmp_path / 'dataset'
    manifest = collect_dataset('configs/collection.yaml', output, 400, require_clean=False)
    assert manifest['executed_transitions'] == 400
    assert manifest['mode_counts'] == {'random_motor': 80, 'contact_exploration': 320}
    assert sum(e['num_steps'] for e in manifest['episodes']) == 400
    report = validate_dataset(output, replay_count=3)
    assert report['passed'], report['errors']
    assert len(report['replays']) == 6
    branches = []
    for entry in manifest['episodes']:
        metadata, arrays = read_episode(output, entry['episode_id'])
        if metadata['branch']:
            branches.append(metadata)
        assert metadata['split'] == entry['split']
        assert len(arrays['robot/joint_pos']) == len(arrays['action/normalized']) + 1
    assert len(branches) == 3
    assert len({b['lineage_id'] for b in branches}) == 1
    result = dataset_statistics(output, plots=False)
    assert result['by_mode']['contact_exploration']['contact_interval_fraction'] > .2
    import json
    norms = json.loads((output / 'train_normalization.json').read_text())
    expected = []
    for entry in manifest['episodes']:
        if entry['split'] == 'train':
            expected.append(read_episode(output, entry['episode_id'])[1]['robot/joint_pos'])
    np.testing.assert_allclose(norms['fields']['robot/joint_pos']['mean'],
                               np.concatenate(expected).astype(float).mean(axis=0), atol=1e-10)
    # Metadata split assignment is stable even when iteration order changes.
    assert split_episodes(manifest['episodes'], 20261129) == split_episodes(list(reversed(manifest['episodes'])), 20261129)


def test_no_scaling_without_verified_smoke(tmp_path):
    with pytest.raises(ValueError, match='smoke-dataset'):
        collect_dataset('configs/collection.yaml', tmp_path / 'pilot', 100000, require_clean=False)
    assert not (tmp_path / 'pilot').exists()


def test_contact_approaches_stratify_world_directions_without_task_goals():
    env = PlanarPushEnv()
    seen = []
    for index in range(8):
        policy = ContactExploration(config(), 42 + index, direction_index=index)
        policy.reset_environment(env)
        angle = np.arctan2(-policy.normal[1], -policy.normal[0]) % (2 * np.pi)
        seen.append(int(angle / (2 * np.pi) * 8))
    assert seen == list(range(8))
