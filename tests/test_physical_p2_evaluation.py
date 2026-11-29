import json

import numpy as np
import pytest

from test_dataset import real_dataset  # noqa: F401
from test_physical_training import training_config
from physical_prior.learning_data import LearningData
from physical_prior.physical_training import train_physical


def test_chunk_replay_uses_all_ten_actions_and_three_dimensional_success(real_dataset, tmp_path):
    from physical_prior.physical_p2 import evaluate_chunks, execution_rows
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = {**training_config(real_dataset, derived), 'horizon': 10, 'effect_dim': 3}
    train_physical(config, tmp_path / 'train')
    report = evaluate_chunks(tmp_path / 'train/best_inverse.pt', tmp_path / 'eval', count_per_stratum=4)
    assert report['horizon'] == 10
    assert report['metrics']['replay']['all']['success_rate'] == 1
    assert report['metrics']['replay']['all']['object_position_rmse_m'] < 1e-6
    arrays = np.load(tmp_path / 'eval/trajectories.npz')
    assert arrays['inverse_actions'].shape[1:] == (10, 3)
    assert arrays['replay_states'].shape[1:] == (11, 18)
    state = np.zeros((1, 18), np.float32)
    state[:, 13] = 1
    future = state.copy()
    future[:, 6] = .1
    rows = execution_rows(state, state, future, np.zeros((1, 10, 3)), np.zeros((1, 10, 3)),
                          np.ones(5), 3, ['group'], ['reposition'], [False], [10])
    assert rows[0]['success'] is True  # unspecified EEF is diagnostic only
    assert rows[0]['eef_error_m'] == pytest.approx(.1)
    rows = execution_rows(state, state, future, np.zeros((1, 10, 3)), np.zeros((1, 10, 3)),
                          np.ones(5), 5, ['group'], ['reposition'], [False], [9])
    assert rows[0]['success'] is False


def test_intervention_pairs_share_snapshots_and_agnostic_response_is_zero(real_dataset, tmp_path):
    from physical_prior.physical_p2 import evaluate_interventions
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = training_config(real_dataset, derived)
    train_physical(config, tmp_path / 'train')
    train_physical({**config, 'action_agnostic': True, 'objective': 'forward'}, tmp_path / 'agnostic')
    result = evaluate_interventions(tmp_path / 'train/best_forward.pt', tmp_path / 'intervene',
                                   tmp_path / 'agnostic/best_forward.pt', count=3, horizons=(1, 10))
    assert result['states'] == 3
    assert result['metrics']['10']['branches'] == 15
    assert result['metrics']['10']['replay_max_error'] < 1e-6
    traces = np.load(tmp_path / 'intervene/trajectories.npz')
    assert np.max(np.ptp(traces['h10_agnostic_effects'], axis=1)) == 0
    assert np.max(np.ptp(traces['h10_actual_effects'], axis=1)) > 0
    assert result['metrics']['10']['action_agnostic']['pairwise_response_rmse'] > 0


def test_stop_early_is_not_success():
    from physical_prior.physical_p2 import execute_chunk, execution_rows
    from physical_prior.env import PlanarPushEnv
    env = PlanarPushEnv(config={'max_episode_steps': 2})
    state, _ = env.reset(seed=0)
    trajectory, invalid, steps = execute_chunk(env, np.zeros((10, 3)))
    assert steps == 2
    assert len(trajectory) == 11
    rows = execution_rows(state[None], trajectory[-1:], trajectory[-1:], np.zeros((1, 10, 3)),
                          np.zeros((1, 10, 3)), np.ones(5), 3, ['g'], ['idle'], [invalid], [steps])
    assert not rows[0]['success']
    env.close()


def test_stratified_samples_are_weighted_to_validation_population():
    from physical_prior.physical_p2 import natural_success
    rows = [{'stratum': 'contact', 'success': False}, {'stratum': 'idle', 'success': True}]
    assert natural_success(rows, {'contact': 99, 'idle': 1}) == pytest.approx(.01)
    with pytest.raises(ValueError, match='missing'):
        natural_success(rows, {'contact': 99, 'idle': 1, 'approach': 5})
