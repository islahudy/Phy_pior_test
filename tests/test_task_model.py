from copy import deepcopy

import torch
import pytest

from physical_prior.physical_model import PhysicalModel


def norms():
    return {**{k: {'mean': [0.] * n, 'scale': [1.] * n} for k, n in [('state', 17), ('goal', 7), ('effect', 5)]},
            'effect': {'mean': [0.] * 5, 'scale': [.1] * 5, 'low': [-.2] * 5, 'high': [.2] * 5}}


def physical():
    return PhysicalModel({**norms(), 'delta': {'mean': [0.] * 17, 'scale': [1.] * 17},
                          'horizon': 10, 'effect_dim': 5}, width=8)


def batch():
    return {'state': torch.randn(4, 18), 'goal': torch.randn(4, 7),
            'effect': torch.zeros(4, 5), 'actions': torch.zeros(4, 10, 3)}


@pytest.mark.parametrize('method', ['B0-direct', 'A-frozen-direct', 'B6-direct'])
def test_task_network_contract_and_trainable_paths(method):
    from physical_prior.task_model import TaskPolicy, task_losses
    policy = TaskPolicy(method, norms(), width=8, inverse=physical() if method == 'A-frozen-direct' else None)
    data = batch()
    actions = policy(data['state'], data['goal'])
    assert actions.shape == (4, 10, 3)
    assert actions.abs().max() <= 1
    loss = task_losses(policy, data)
    loss['total'].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.head.parameters())
    if method != 'B0-direct':
        assert policy.effects(data['state'], data['goal']).abs().max() <= .2
        assert all(p.requires_grad == (method == 'B6-direct') for p in policy.inverse.parameters())
        if method == 'B6-direct':
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.inverse.parameters())
            assert set(loss) == {'effect', 'teacher_action', 'action', 'total'}


def test_frozen_controller_immutable_and_expert_labels_not_deployment_inputs():
    from physical_prior.task_model import TaskPolicy, task_losses
    policy = TaskPolicy('A-frozen-direct', norms(), width=8, inverse=physical())
    original = deepcopy(policy.inverse.state_dict())
    data = batch()
    before = policy(data['state'], data['goal']).detach()
    modified = {**data, 'effect': torch.ones(4, 5), 'actions': torch.ones(4, 10, 3)}
    assert task_losses(policy, data)['total'] != task_losses(policy, modified)['total']
    torch.testing.assert_close(before, policy(modified['state'], modified['goal']))
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=.01)
    task_losses(policy, data)['total'].backward()
    optimizer.step()
    for key, value in original.items():
        torch.testing.assert_close(value, policy.inverse.state_dict()[key], atol=0, rtol=0)
    assert not torch.equal(before, policy(data['state'], data['goal']))
