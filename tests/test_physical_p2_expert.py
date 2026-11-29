import numpy as np
import json
import h5py
import pytest

from test_dataset import real_dataset  # noqa: F401
from test_physical_training import training_config
from physical_prior.learning_data import LearningData
from physical_prior.physical_training import train_physical


def test_independent_expert_bank_replay_and_continuous_diagnostic(real_dataset, tmp_path):
    from physical_prior.physical_expert import build_expert_bank, evaluate_expert, evaluate_goal_feedback
    data = LearningData(real_dataset)
    bank = tmp_path / 'expert'
    report = build_expert_bank(real_dataset, bank, count=3, seed=700000)
    assert report['episodes'] == 3
    assert report['task_success_rate'] >= .95
    assert report['controller'].startswith('scripted_straight_push_')
    arrays = np.load(bank / 'trajectories.npz')
    assert arrays['states'].shape[1:] == (161, 18)
    assert arrays['actions'].shape[1:] == (160, 3)
    derived = tmp_path / 'derived'
    data.export(derived)
    config = {**training_config(real_dataset, derived), 'horizon': 10}
    train_physical(config, tmp_path / 'train')
    result = evaluate_expert(tmp_path / 'train/best_inverse.pt', bank, tmp_path / 'eval')
    assert result['metrics']['replay']['all']['success_rate'] == 1
    assert result['metrics']['replay']['all']['object_position_rmse_m'] < 1e-6
    assert result['continuous']['episodes'] == 3
    assert result['continuous']['resets_per_episode'] == 1
    assert result['oracle'] is True
    feedback = evaluate_goal_feedback(tmp_path / 'train/best_inverse.pt', bank, tmp_path / 'feedback')
    assert feedback['oracle'] is False
    assert len(feedback['episodes']) == 3
    assert all(e['steps'] <= 160 for e in feedback['episodes'])


def test_expert_rejects_actual_reset_seed_even_when_lineage_seed_differs(real_dataset, tmp_path):
    from physical_prior.physical_expert import build_expert_bank
    data = LearningData(real_dataset)
    entry = data.episodes[0].entry
    with h5py.File(real_dataset / entry['shard'], 'r+') as handle:
        group = handle['episodes'][entry['episode_id']]
        meta = json.loads(group.attrs['metadata'])
        meta['initial_snapshot']['reset_seed'] = 900000
        group.attrs['metadata'] = json.dumps(meta)
    with pytest.raises(ValueError, match='reset seed overlaps'):
        build_expert_bank(real_dataset, tmp_path / 'bad_bank', count=1, seed=900000)
