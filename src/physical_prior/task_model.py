"""Three task policies with causal inputs and separate supervised objectives."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from physical_prior.physical_model import _mlp

METHODS = ('B0-direct', 'A-frozen-direct', 'B6-direct')


class InverseController(nn.Module):
    def __init__(self, normalizers, width):
        super().__init__()
        for key in ('state', 'effect'):
            for field in ('mean', 'scale'):
                self.register_buffer(f'{key}_{field}', torch.tensor(normalizers[key][field], dtype=torch.float32))
        self.net = _mlp(23, 30, width)

    def forward(self, state, effect):
        state = torch.cat(((state[..., :17] - self.state_mean) / self.state_scale, state[..., 17:18]), -1)
        effect = (effect - self.effect_mean) / self.effect_scale
        return self.net(torch.cat((state, effect), -1)).tanh().reshape(-1, 10, 3)


class TaskPolicy(nn.Module):
    def __init__(self, method, normalizers, width=256, inverse=None):
        super().__init__()
        if method not in METHODS:
            raise ValueError('unknown task method')
        self.method, self.width = method, width
        for key in ('state', 'goal', 'effect'):
            for field in ('mean', 'scale'):
                self.register_buffer(f'{key}_{field}', torch.tensor(normalizers[key][field], dtype=torch.float32))
        for field in ('low', 'high'):
            self.register_buffer(f'effect_{field}', torch.tensor(normalizers['effect'][field], dtype=torch.float32))
        self.head = _mlp(25, 30 if method == 'B0-direct' else 5, width)
        if method != 'B0-direct':
            self.inverse = InverseController(normalizers, width)
            if inverse is not None:
                if inverse.horizon != 10 or inverse.effect_dim != 5 or inverse.width != width:
                    raise ValueError('requires matched-width H10 D5 controller')
                self.inverse.net.load_state_dict(deepcopy(inverse.inverse_net.state_dict()))
                for key in ('state_mean', 'state_scale', 'effect_mean', 'effect_scale'):
                    getattr(self.inverse, key).copy_(getattr(inverse, key))
            if method == 'A-frozen-direct':
                # For checkpoint reconstruction, weights/buffers are loaded afterward.
                self.inverse.requires_grad_(False)

    def _input(self, state, goal):
        state = torch.cat(((state[..., :17] - self.state_mean) / self.state_scale, state[..., 17:18]), -1)
        return torch.cat((state, (goal - self.goal_mean) / self.goal_scale), -1)

    def effects(self, state, goal):
        if self.method == 'B0-direct':
            raise ValueError('direct policy has no effect head')
        midpoint = (self.effect_low + self.effect_high) / 2
        radius = (self.effect_high - self.effect_low) / 2
        return midpoint + radius * self.head(self._input(state, goal)).tanh()

    def forward(self, state, goal):
        if self.method == 'B0-direct':
            return self.head(self._input(state, goal)).tanh().reshape(-1, 10, 3)
        return self.inverse(state, self.effects(state, goal))

    def parameter_counts(self):
        return {'total': sum(p.numel() for p in self.parameters()),
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad)}


def task_losses(policy, batch):
    state, goal = batch['state'], batch['goal']
    if policy.method == 'B0-direct':
        loss = F.mse_loss(policy(state, goal), batch['actions'])
        return {'action': loss, 'total': loss}
    effect = policy.effects(state, goal)
    losses = {'effect': ((effect - batch['effect']) / policy.effect_scale).square().mean()}
    if policy.method == 'B6-direct':
        losses['teacher_action'] = F.mse_loss(policy.inverse(state, batch['effect']), batch['actions'])
        losses['action'] = F.mse_loss(policy.inverse(state, effect), batch['actions'])
    losses['total'] = sum(losses.values())
    return losses
