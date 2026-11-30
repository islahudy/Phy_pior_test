from copy import deepcopy

import torch

from test_task_model import norms, physical


def test_transfer_preserves_inverse_mapping_under_new_normalizers():
    from experiments.transfer_followup.models import JointPolicy
    source = physical()
    target = norms()
    target['state'] = {'mean': [0.4] * 17, 'scale': [2.] * 17}
    target['effect'].update(mean=[0.03] * 5, scale=[0.3] * 5)
    policy = JointPolicy(target, 8, source)
    state, effect = torch.randn(7, 18), torch.randn(7, 5) * .05
    torch.testing.assert_close(policy.inverse(state, effect), source.inverse_chunk(state, effect), atol=2e-7, rtol=2e-6)
    assert torch.equal(policy.inverse.state_mean, torch.tensor(target['state']['mean']))
    assert all(p.requires_grad for p in policy.inverse.parameters())


def test_matched_heads_and_reference_gradient_through_frozen_modules():
    from experiments.transfer_followup.models import JointPolicy, ReferencePolicy, policy_losses
    source = physical()
    torch.manual_seed(4)
    scratch = JointPolicy(norms(), 8)
    torch.manual_seed(4)
    pretrained = JointPolicy(norms(), 8, source)
    for a, b in zip(scratch.head.parameters(), pretrained.head.parameters()):
        assert torch.equal(a, b)
    policy = ReferencePolicy(norms(), 8, source)
    world = physical().requires_grad_(False)
    state = torch.randn(4, 18)
    state[:, 12:14] = torch.tensor([0., 1.])
    batch = {'state': state, 'future': state[:, None].repeat(1, 10, 1),
             'effect': torch.zeros(4, 5), 'actions': torch.zeros(4, 10, 3)}
    frozen = deepcopy(policy.inverse.state_dict())
    loss = policy_losses(policy, batch, world, forward_weight=.1)
    loss['tracking'].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.head.parameters())
    assert all(p.grad is None for p in policy.inverse.parameters())
    assert all(p.grad is None for p in world.parameters())
    for k, v in frozen.items():
        assert torch.equal(v, policy.inverse.state_dict()[k])


def test_reference_wraps_yaw_and_uses_actual_state():
    from experiments.transfer_followup.models import effect_tensor
    a = torch.zeros(2, 18)
    b = a.clone()
    a[:, 12:14] = torch.tensor([.01, -1.])
    b[:, 12:14] = torch.tensor([-.01, -1.])
    b[:, 10] = .1
    e = effect_tensor(a, b)
    assert (e[:, 2] - .02).abs().max() < 1e-5
    a[:, 10] = .03
    assert torch.allclose(effect_tensor(a, b)[:, 0], torch.tensor([.07, .07]))
