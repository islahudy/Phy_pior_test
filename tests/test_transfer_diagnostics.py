import numpy as np
import torch
import pytest

from test_dataset import real_dataset  # noqa: F401
from test_task_data import task_data  # noqa: F401
from test_task_model import physical


def test_reference_oracle_corrects_actual_error():
    from experiments.transfer_followup.evaluation import oracle_effect
    current = torch.zeros(1, 18)
    start, target = current.clone(), current.clone()
    target[:, 10] = .06
    current[:, 10] = -.02
    assert torch.isclose(oracle_effect(current, start, target, 'feedback')[0, 0], torch.tensor(.08))
    assert torch.isclose(oracle_effect(current, start, target, 'fixed')[0, 0], torch.tensor(.06))


def test_replay_uses_p3_success_and_online_is_train_only(task_data, tmp_path):
    from experiments.transfer_followup.evaluation import evaluate, collect_online
    from experiments.transfer_followup.models import ReferencePolicy
    replay = evaluate(None, task_data, 'val', tmp_path / 'replay', oracle='replay')
    assert replay['count'] == 1 and replay['success_rate'] == 1
    assert replay['invalid_rate'] == 0
    policy = ReferencePolicy(task_data.normalizers, 8, physical())
    result = collect_online(policy, task_data, 23, 12, tmp_path / 'online.npz')
    assert result['simulator_steps'] == 23
    bank_seeds = [e['initial_snapshot']['reset_seed'] for e in task_data.bank('train')['episodes']]
    assert set(result['reset_seeds']) <= set(bank_seeds)
    with np.load(tmp_path / 'online.npz') as archive:
        assert archive['lengths'].sum() == 23
        assert all(archive['lengths'][archive['valid']] == 10)
        assert not archive['valid'][-1]


def test_gradient_gate_rejects_bad_or_incomplete_directions():
    from experiments.transfer_followup.diagnostics import gate_decision
    good = dict(count=20, complete=True, improved_fraction=.75, median_loss_change=-.1,
                median_object_prediction_rmse_m=.002, median_eef_prediction_rmse_m=.003)
    assert gate_decision(good)
    for change in [dict(count=19), dict(complete=False), dict(improved_fraction=.5),
                   dict(median_loss_change=0.), dict(median_object_prediction_rmse_m=.02)]:
        assert not gate_decision({**good, **change})


def test_short_reference_is_rejected_before_padding_is_read(task_data, tmp_path):
    from experiments.transfer_followup.evaluation import evaluate, collect_online
    from experiments.transfer_followup.models import ReferencePolicy
    policy = ReferencePolicy(task_data.normalizers, 8, physical())
    for split in ('train', 'val'):
        task_data.bank(split)['arrays']['lengths'][0] = 12
        task_data.bank(split)['arrays']['states'][0, 13:] = np.nan
    with pytest.raises(ValueError, match='200'):
        evaluate(policy, task_data, 'val')
    with pytest.raises(ValueError, match='200'):
        collect_online(policy, task_data, 30, 0, tmp_path / 'short.npz')


def test_empty_movement_is_scientific_gate_failure(task_data, tmp_path, monkeypatch):
    from experiments.transfer_followup import diagnostics
    from test_transfer_training import checkpoint
    task_data.bank('val')['arrays']['contacts'][:] = False
    monkeypatch.setattr(diagnostics, 'TaskData', lambda _: task_data)
    cfg = dict(data=str(task_data.root), seed=0,
               inverse_checkpoint=checkpoint(tmp_path / 'i.pt', task_data, 'inverse'),
               forward_checkpoint=checkpoint(tmp_path / 'f.pt', task_data, 'forward'))
    result = diagnostics.gradient_gate(cfg, tmp_path / 'gate')
    assert result['count'] == 0 and result['passed'] is False
    with np.load(tmp_path / 'gate/trajectories.npz') as trace:
        assert len(trace['before_invalid']) == 0
