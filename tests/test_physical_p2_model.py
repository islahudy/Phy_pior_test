import copy

import pytest
import torch

from test_physical_model import unit_stats, make_batch
from physical_prior.physical_model import PhysicalModel, physical_losses


@pytest.mark.parametrize('dim', [3, 5])
def test_chunk_inverse_uses_all_actions_and_forward_all_transitions(dim):
    norms = unit_stats()
    norms.update(horizon=10, effect_dim=dim)
    norms['effect'] = {'mean': [0.] * dim, 'scale': [1.] * dim}
    model = PhysicalModel(norms, width=16)
    for p in model.parameters():
        p.data.zero_()
    batch = make_batch(2)
    batch['effect'] = torch.zeros(2, dim)
    batch['future'] = batch['state'][:, None].repeat(1, 10, 1)
    batch['future'][:, -1, 10] += 1
    batch['actions'] = torch.zeros(2, 10, 3)
    batch['actions'][:, -1] = 1
    action = model.inverse_chunk(batch['state'], batch['effect'])
    assert action.shape == (2, 10, 3)
    assert (action.abs() <= 1).all()
    losses = physical_losses(model, batch)
    assert losses['inverse'].item() == pytest.approx(.1)
    assert losses['object'].item() == pytest.approx(1 / 70)
    with pytest.raises(ValueError, match='H=1'):
        model.inverse_1(batch['state'], batch['effect'])


def test_later_forward_transition_uses_its_own_start_state():
    norms = unit_stats()
    norms['horizon'] = 10
    model = PhysicalModel(norms, width=16)
    for p in model.parameters():
        p.data.zero_()
    batch = make_batch(2)
    batch['future'] = batch['state'][:, None].repeat(1, 10, 1)
    batch['future'][:, :, 10] += torch.arange(1, 11)
    batch['actions'] = torch.zeros(2, 10, 3)
    assert physical_losses(model, batch)['object'].item() == pytest.approx(1 / 7)
