import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from test_dataset import real_dataset  # noqa: F401
from test_task_data import task_data  # noqa: F401


def test_success_requires_five_consecutive_observations():
    from physical_prior.task_evaluation import success_step
    assert success_step([.02, .009, .009, .009, .009]) is None
    assert success_step([.009, .009, .02, .009, .009, .009, .009, .009]) == 8
    assert success_step([.009] * 5) == 5
    assert success_step([.009] * 5, invalid=True) is None
    assert success_step([.009] * 4 + [np.nan]) is None


def test_selection_never_rewards_missing_terminal_errors():
    from physical_prior.task_training import selection_key
    valid = {'success_rate': 0., 'position_rmse_m': .1, 'finite_error_count': 20, 'count': 20}
    missing = {**valid, 'position_rmse_m': .001, 'finite_error_count': 19}
    assert selection_key(valid, .1) < selection_key(missing, .001)


def test_support_diagnostic_uses_executed_commands_only():
    from physical_prior.task_evaluation import effect_diagnostics
    bounds = {'low': [-.1] * 5, 'high': [.1] * 5}
    predicted = np.zeros((2, 20, 5))
    predicted[0, 0, 0] = .1
    predicted[0, 1, 0] = .3  # unexecuted padding must not count
    result = effect_diagnostics(predicted, [10, 0], bounds, [-.05] * 5, [.05] * 5)
    assert result['commands'] == 1
    assert result['outside_p2_support_fraction'] == 1
    assert result['task_bound_saturation_fraction'] == .2


def test_expert_audit_rejects_short_replay_and_checks_initial(task_data, monkeypatch):
    from physical_prior.task_evaluation import audit_expert_replay
    from physical_prior.env import PlanarPushEnv
    step = PlanarPushEnv.step
    def early_stop(self, action):
        state, reward, terminated, truncated, info = step(self, action)
        return state, reward, True, truncated, info
    monkeypatch.setattr(PlanarPushEnv, 'step', early_stop)
    result = audit_expert_replay(task_data, 'train')
    assert result['complete_replay_rate'] == 0
    assert result['passed'] is False
    monkeypatch.setattr(PlanarPushEnv, 'step', step)
    task_data.bank('train')['arrays']['states'][0, 0, 0] += .1
    result = audit_expert_replay(task_data, 'train')
    assert result['max_state_error'] > .09
    assert result['passed'] is False


def test_expert_full_replay_and_invalid_policy_counted(task_data, tmp_path):
    from physical_prior.task_evaluation import evaluate_task, audit_expert_replay
    from physical_prior.task_model import TaskPolicy
    replay = audit_expert_replay(task_data, 'train')
    assert replay['max_state_error'] < 1e-6
    assert replay['success_rate'] == 1
    policy = TaskPolicy('B0-direct', task_data.normalizers, width=8)
    with torch.no_grad():
        policy.head[-1].weight.fill_(float('nan'))
    result = evaluate_task(policy, task_data, 'val', tmp_path / 'bad')
    assert result['success_rate'] == 0
    assert result['invalid_rate'] == result['nonfinite_rate'] == 1
    assert result['episodes'][0]['steps'] == 0
    assert result['episodes'][0]['timeout'] is False


@pytest.mark.parametrize('method', ['B0-direct', 'A-frozen-direct', 'B6-direct'])
def test_small_training_selection_and_checkpoint_binding(task_data, tmp_path, method):
    from physical_prior.task_training import train_task, load_task_policy, evaluate_checkpoint
    from physical_prior.physical_training import load_checkpoint
    from test_task_model import physical, norms
    inverse = None
    if method == 'A-frozen-direct':
        physical_model = physical()
        inverse = tmp_path / 'inverse.pt'
        torch.save({'normalizers': {**norms(), 'delta': {'mean': [0.] * 17, 'scale': [1.] * 17},
                    'horizon': 10, 'effect_dim': 5}, 'model': physical_model.state_dict(),
                    'config': {'width': 8, 'action_agnostic': False, 'objective': 'both', 'seed': 0},
                    'selected_for': 'inverse', 'data_fingerprint': task_data.manifest['source_fingerprint']}, inverse)
    config = dict(data=str(task_data.root), method=method, inverse_checkpoint=str(inverse) if inverse else None,
                  seed=0, width=8, max_steps=2, validation_interval=1, batch_size=8,
                  learning_rate=.001, weight_decay=.0001, gradient_clip=1., torch_threads=1, device='cpu')
    path = train_task(config, tmp_path / method)
    policy, saved, data = load_task_policy(path)
    assert saved['selected_for'] == 'task_validation'
    assert saved['data_fingerprint'] == task_data.fingerprint
    assert saved['training_complete'] is True
    records = [json.loads(line) for line in (path.parent / 'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in records] == [0, 1, 2]
    best = min(records, key=lambda r: (-r['rollout']['success_rate'], r['rollout']['position_rmse_m'], r['validation']['action']))
    assert saved['step'] == best['step']
    if method == 'A-frozen-direct':
        for k, v in physical_model.inverse_net.state_dict().items():
            torch.testing.assert_close(v, policy.inverse.net.state_dict()[k], atol=0, rtol=0)
    result = evaluate_checkpoint(path, tmp_path / f'{method}_eval')
    assert result['split'] == 'test'
    assert result['data_fingerprint'] == task_data.fingerprint
    with pytest.raises(FileExistsError):
        train_task(config, path.parent)
    saved['training_complete'] = False
    torch.save(saved, tmp_path / 'unfinished.pt')
    with pytest.raises(ValueError, match='completed'):
        evaluate_checkpoint(tmp_path / 'unfinished.pt', tmp_path / 'unfinished_eval')
