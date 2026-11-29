from pathlib import Path

import numpy as np
import pytest
import torch

from test_dataset import real_dataset  # noqa: F401
from test_physical_training import training_config
from physical_prior.learning_data import LearningData
from physical_prior.physical_evaluation import rollout, evaluate_dynamics, evaluate_inverse
from physical_prior.physical_training import train_physical


def test_rollout_uses_predicted_states_and_records_actions():
    class Increment:
        def forward_step(self, state, action):
            return {'action': action}

        def reconstruct_state(self, state, pred):
            result = state.clone()
            result[:, 0] += pred['action'][:, 0] + 1
            return result

    initial = torch.zeros(2, 18)
    actions = torch.zeros(2, 5, 3)
    actions[:, :, 0] = torch.arange(5)
    pred = rollout(Increment(), initial, actions)
    torch.testing.assert_close(pred[:, 0], torch.full((2,), 15.))
    assert torch.equal(initial, torch.zeros_like(initial))


def test_evaluation_replay_and_no_leaked_inputs(real_dataset, tmp_path):
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = training_config(real_dataset, derived)
    train_physical(config, tmp_path / 'training')
    summary = evaluate_dynamics(tmp_path / 'training/best_forward.pt', tmp_path / 'dynamics', horizons=(1, 5))
    assert summary['split'] == 'val'
    assert summary['metrics']['1']['model']['all']['count'] == 45
    result = evaluate_inverse(tmp_path / 'training/best_inverse.pt', tmp_path / 'inverse', count=8)
    assert result['oracle'] is True
    assert result['metrics']['replay']['all']['object_position_rmse_m'] < 1e-5
    assert result['metrics']['replay']['all']['eef_position_rmse_m'] < 1e-5
    assert result['metrics']['replay']['all']['success_rate'] == 1
    assert result['metrics']['inverse']['all']['count'] == 8
    with pytest.raises(FileExistsError):
        evaluate_inverse(tmp_path / 'training/best_inverse.pt', tmp_path / 'inverse', count=8)
