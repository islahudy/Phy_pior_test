"""Matched task policies, physical-unit inverse transfer and differentiable rollouts."""
from copy import deepcopy

import torch
from torch.nn import functional as F

from physical_prior.physical_model import _mlp
from physical_prior.task_model import TaskPolicy


def transfer_inverse(target, source):
    """Change coordinates of the first affine layer without changing the function."""
    if source.horizon != 10 or source.effect_dim != 5:
        raise ValueError('H10 D5 inverse required')
    target.net.load_state_dict(deepcopy(source.inverse_net.state_dict()))
    old_mean = torch.cat((source.state_mean, source.state_mean.new_zeros(1), source.effect_mean))
    old_scale = torch.cat((source.state_scale, source.state_scale.new_ones(1), source.effect_scale))
    new_mean = torch.cat((target.state_mean, target.state_mean.new_zeros(1), target.effect_mean))
    new_scale = torch.cat((target.state_scale, target.state_scale.new_ones(1), target.effect_scale))
    with torch.no_grad():
        layer = target.net[0]
        weight = layer.weight.clone()
        layer.bias.add_(weight @ ((new_mean - old_mean) / old_scale))
        layer.weight.mul_(new_scale / old_scale)


class JointPolicy(TaskPolicy):
    mode = 'goal'

    def __init__(self, normalizers, width=256, inverse=None):
        super().__init__('B6-direct', normalizers, width)
        if inverse is not None:
            transfer_inverse(self.inverse, inverse)


def effect_tensor(start, end):
    yaw0 = torch.atan2(start[..., 12], start[..., 13])
    yaw1 = torch.atan2(end[..., 12], end[..., 13])
    angle = torch.atan2(torch.sin(yaw1 - yaw0), torch.cos(yaw1 - yaw0))
    return torch.cat((end[..., 10:12] - start[..., 10:12], angle[..., None],
                      end[..., 6:8] - start[..., 6:8]), -1)


class ReferencePolicy(JointPolicy):
    mode = 'reference'

    def __init__(self, normalizers, width=256, inverse=None):
        super().__init__(normalizers, width, inverse)
        self.head = _mlp(18 + 10 * 5, 5, width)
        self.inverse.requires_grad_(False)

    def effects(self, state, reference):
        if reference.shape[-2:] != (10, 18):
            raise ValueError('ten reference states required')
        robot = torch.cat(((state[..., :17] - self.state_mean) / self.state_scale, state[..., 17:18]), -1)
        relative = (effect_tensor(state[:, None], reference) - self.effect_mean) / self.effect_scale
        raw = self.head(torch.cat((robot, relative.flatten(1)), -1)).tanh()
        return (self.effect_low + self.effect_high) / 2 + (self.effect_high - self.effect_low) / 2 * raw


def rollout_forward(world, state, actions):
    predicted = []
    for action in actions.unbind(1):
        state = world.reconstruct_state(state, world.forward_step(state, action))
        predicted.append(state)
    return torch.stack(predicted, 1)


def tracking_loss(predicted, reference):
    scale = predicted.new_tensor([.01, .01, .1, .01, .01])
    return (effect_tensor(predicted, reference) / scale).square().mean((-1, -2))


def policy_losses(policy, batch, world=None, forward_weight=0.):
    state = batch['state']
    condition = batch['goal'] if policy.mode == 'goal' else batch['future']
    effect = policy.effects(state, condition)
    actions = policy.inverse(state, effect)
    losses = {'effect': ((effect - batch['effect']) / policy.effect_scale).square().mean(),
              'action': F.mse_loss(actions, batch['actions'])}
    if policy.mode == 'goal':
        losses['teacher_action'] = F.mse_loss(policy.inverse(state, batch['effect']), batch['actions'])
    else:
        losses['smoothness'] = .001 * actions.diff(dim=1).square().mean()
        if forward_weight:
            if world is None or any(p.requires_grad for p in world.forward_net.parameters()):
                raise ValueError('policy gradient requires frozen forward weights')
            losses['tracking'] = forward_weight * tracking_loss(rollout_forward(world, state, actions), batch['future']).mean()
    losses['total'] = sum(losses.values())
    return losses
