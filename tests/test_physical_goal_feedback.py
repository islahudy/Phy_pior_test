import numpy as np
import pytest
import torch

from test_dataset import real_dataset  # noqa: F401
from test_physical_training import training_config


def test_goal_effect_separates_approach_push_and_stop_from_current_state():
    from physical_prior.physical_expert import goal_effect
    state = np.zeros(18, np.float32)
    state[13] = 1
    state[6] = .1
    effect, phase = goal_effect(state, np.array([-.06, 0]))
    assert phase == 'approach'
    np.testing.assert_allclose(effect[:3], 0)
    np.testing.assert_allclose(effect[3:], [-.01, 0])
    state[6] = .055
    effect, phase = goal_effect(state, np.array([-.06, 0]))
    assert phase == 'push'
    np.testing.assert_allclose(effect, [-.01, 0, 0, -.01, 0])
    effect, phase = goal_effect(state, np.array([-.003, 0]))
    assert phase == 'stop'
    np.testing.assert_allclose(effect, 0)


@pytest.mark.parametrize('failure', ['action', 'state'])
def test_nonfinite_rollout_is_counted_without_losing_report(real_dataset, tmp_path, monkeypatch, failure):
    from physical_prior.physical_expert import build_expert_bank, evaluate_goal_feedback
    from physical_prior.physical_training import train_physical, load_checkpoint
    from physical_prior.learning_data import LearningData
    from physical_prior.env import PlanarPushEnv
    LearningData(real_dataset).export(tmp_path / 'derived')
    config = {**training_config(real_dataset, tmp_path / 'derived'), 'horizon': 10}
    train_physical(config, tmp_path / 'train')
    build_expert_bank(real_dataset, tmp_path / 'bank', count=1, seed=700000)
    checkpoint = tmp_path / 'train/best_inverse.pt'
    if failure == 'action':
        saved = load_checkpoint(checkpoint)
        for key, value in saved['model'].items():
            if key.startswith('inverse_net.'):
                value.fill_(float('nan'))
        checkpoint = tmp_path / 'nonfinite.pt'
        torch.save(saved, checkpoint)
    else:
        original = PlanarPushEnv.step
        def inject_invalid_state(self, action):
            state, reward, terminated, truncated, info = original(self, action)
            state[10] = np.nan
            info['invalid_state'] = True
            return state, reward, True, truncated, info
        monkeypatch.setattr(PlanarPushEnv, 'step', inject_invalid_state)
    result = evaluate_goal_feedback(checkpoint, tmp_path / 'bank', tmp_path / 'eval')
    assert result['task_success_rate'] == 0
    assert result['nonfinite_episode_count'] == 1
    assert result['invalid_rate'] == 1
    assert (tmp_path / 'eval/summary.json').is_file()
    if failure == 'state':
        assert result['object_goal_rmse_m'] is None
        assert result['finite_error_count'] == 0
