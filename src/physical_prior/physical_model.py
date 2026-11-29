"""Independent direct-concat forward and inverse models, in physical-unit APIs."""

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(input_dim, output_dim, width):
    return nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, output_dim))


class PhysicalModel(nn.Module):
    def __init__(self, normalizers, width=256, action_agnostic=False):
        super().__init__()
        self.horizon = normalizers['horizon']
        self.effect_dim = normalizers['effect_dim']
        if self.horizon not in (1, 10) or self.effect_dim not in (3, 5):
            raise ValueError('supported horizon is 1 or 10 and effect_dim is 3 or 5')
        self.action_agnostic = bool(action_agnostic)
        self.width = width
        for key in ('state', 'delta', 'effect'):
            for field in ('mean', 'scale'):
                value = torch.tensor(normalizers[key][field], dtype=torch.float32)
                if not torch.isfinite(value).all() or (field == 'scale' and torch.any(value <= 0)):
                    raise ValueError('invalid normalization values')
                self.register_buffer(f'{key}_{field}', value)
        self.forward_net = _mlp(21, 18, width)
        self.inverse_net = _mlp(18 + self.effect_dim, 3 * self.horizon, width)

    def normalize_state(self, state):
        return torch.cat(((state[..., :17] - self.state_mean) / self.state_scale, state[..., 17:18]), -1)

    def forward_step(self, state, action):
        if self.action_agnostic:
            action = torch.zeros_like(action)
        raw = self.forward_net(torch.cat((self.normalize_state(state), action), -1))
        return {'delta_continuous': raw[..., :17] * self.delta_scale + self.delta_mean,
                'contact_logit': raw[..., 17:18]}

    @staticmethod
    def reconstruct_state(state, prediction):
        continuous = state[..., :17] + prediction['delta_continuous']
        pair = continuous[..., 12:14]
        norm = pair.norm(dim=-1, keepdim=True)
        orientation = torch.where(norm >= 1e-6, pair / norm.clamp_min(1e-6), state[..., 12:14])
        return torch.cat((continuous[..., :12], orientation, continuous[..., 14:17],
                          prediction['contact_logit'].sigmoid()), -1)

    def inverse_1(self, state, effect):
        if self.horizon != 1:
            raise ValueError('inverse_1 requires H=1')
        return self.inverse_chunk(state, effect)[..., 0, :]

    def inverse_chunk(self, state, effect):
        effect = (effect - self.effect_mean) / self.effect_scale
        raw = self.inverse_net(torch.cat((self.normalize_state(state), effect), -1)).tanh()
        return raw.reshape(*state.shape[:-1], self.horizon, 3)


def physical_losses(model, batch, objective='both'):
    if objective not in ('both', 'forward', 'inverse'):
        raise ValueError('unknown objective')
    losses = {}
    if objective != 'inverse':
        starts = torch.cat((batch['state'][:, None], batch['future'][:, :-1]), dim=1).reshape(-1, 18)
        ends = batch['future'].reshape(-1, 18)
        prediction = model.forward_step(starts, batch['actions'].reshape(-1, 3))
        target = ends[:, :17] - starts[:, :17]
        residual = (prediction['delta_continuous'] - target) / model.delta_scale
        losses['robot'] = residual[:, :10].square().mean()
        losses['object'] = residual[:, 10:].square().mean()
        losses['contact'] = F.binary_cross_entropy_with_logits(
            prediction['contact_logit'][:, 0], ends[:, 17])
        losses['forward'] = losses['robot'] + losses['object'] + losses['contact']
    if objective != 'forward':
        losses['inverse'] = F.mse_loss(model.inverse_chunk(batch['state'], batch['effect']), batch['actions'])
    losses['total'] = sum(losses[k] for k in ('forward', 'inverse') if k in losses)
    return losses
