import numpy as np
import pytest
import torch

from physical_prior.physical_model import PhysicalModel, physical_losses


def unit_stats():
    return {**{k: {'mean': [0.] * d, 'scale': [1.] * d}
               for k, d in [('state', 17), ('delta', 17), ('effect', 5)]},
            'horizon': 1, 'effect_dim': 5}


def make_batch(size=8):
    state = torch.randn(size, 18)
    state[:, 12:14] = torch.tensor([0., 1.])
    state[:, 17] = 0
    future = state.clone()
    future[:, 10] += .01
    return {'state': state, 'future': future[:, None],
            'actions': torch.zeros(size, 1, 3), 'effect': torch.zeros(size, 5)}


def test_shapes_bounds_and_no_shared_parameters():
    model = PhysicalModel(unit_stats())
    b = make_batch()
    pred = model.forward_step(b['state'], b['actions'][:, 0])
    assert pred['delta_continuous'].shape == (8, 17)
    assert pred['contact_logit'].shape == (8, 1)
    action = model.inverse_1(b['state'], b['effect'])
    assert action.shape == (8, 3)
    assert torch.all(action.abs() <= 1)
    assert not ({id(p) for p in model.forward_net.parameters()} & {id(p) for p in model.inverse_net.parameters()})
    losses = physical_losses(model, b)
    losses['forward'].backward()
    assert any(p.grad is not None for p in model.forward_net.parameters())
    assert all(p.grad is None for p in model.inverse_net.parameters())
    losses['inverse'].backward()
    assert any(p.grad is not None for p in model.inverse_net.parameters())


def test_reconstruction_orientation_fallback_and_contact_probability():
    model = PhysicalModel(unit_stats())
    state = make_batch(2)['state']
    delta = torch.zeros(2, 17)
    delta[0, 12:14] = -state[0, 12:14]
    delta[1, 12:14] = torch.tensor([2., -1.])
    pred = model.reconstruct_state(state, {'delta_continuous': delta, 'contact_logit': torch.zeros(2, 1)})
    torch.testing.assert_close(pred[0, 12:14], state[0, 12:14])
    torch.testing.assert_close(pred[1, 12:14], torch.tensor([1., 0.]))
    torch.testing.assert_close(pred[:, 17], torch.full((2,), .5))


def test_normalization_roundtrip_and_action_agnostic():
    stats = unit_stats()
    stats['delta'] = {'mean': [.02] * 17, 'scale': [.1] * 17}
    model = PhysicalModel(stats, action_agnostic=True)
    for p in model.forward_net.parameters():
        p.data.zero_()
    state = make_batch()['state']
    a = model.forward_step(state, torch.zeros(8, 3))
    b = model.forward_step(state, torch.ones(8, 3))
    torch.testing.assert_close(a['delta_continuous'], torch.full((8, 17), .02))
    torch.testing.assert_close(a['delta_continuous'], b['delta_continuous'])
    with pytest.raises(ValueError, match='horizon'):
        PhysicalModel({**stats, 'horizon': 0})


def test_exact_continuous_prediction_has_zero_loss():
    model = PhysicalModel(unit_stats())
    for p in model.parameters():
        p.data.zero_()
    batch = make_batch()
    batch['future'] = batch['state'][:, None].clone()
    losses = physical_losses(model, batch)
    assert losses['robot'].item() == 0
    assert losses['object'].item() == 0
    assert losses['inverse'].item() == 0
    assert losses['contact'].item() == pytest.approx(np.log(2))
