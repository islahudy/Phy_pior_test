"""Variable-capacity inverse-only models; no changes to existing P2 checkpoints."""
import torch
from torch import nn

CONDITIONS = ('effect_only', 'state_effect')
ARCHITECTURES = [(w, 3) for w in (64,128,256,512,1024)] + [(256,d) for d in (1,2,4,6)]


def experiment_grid():
    return [dict(condition=c, width=w, depth=d, seed=s, name=f'{c}_w{w}_d{d}_s{s}')
            for s in (0,1,2) for c in CONDITIONS for w,d in ARCHITECTURES]


def parameter_count(condition, width, depth):
    inputs = 5 if condition == 'effect_only' else 23
    return (inputs + 1)*width + (depth-1)*(width+1)*width + (width+1)*30


class CapacityInverse(nn.Module):
    def __init__(self, normalizers, condition, width, depth):
        super().__init__()
        if condition not in CONDITIONS or min(width,depth) < 1 or normalizers['horizon'] != 10 or normalizers['effect_dim'] != 5:
            raise ValueError('positive width/depth and H10D5 inverse condition required')
        self.condition = condition
        for key in ('state','effect'):
            for field in ('mean','scale'):
                value = torch.tensor(normalizers[key][field], dtype=torch.float32)
                if not torch.isfinite(value).all() or (field == 'scale' and (value <= 0).any()):
                    raise ValueError('invalid training normalization')
                self.register_buffer(f'{key}_{field}', value)
        layers, inputs = [], 5 if condition == 'effect_only' else 23
        for _ in range(depth):
            layers.extend((nn.Linear(inputs,width),nn.SiLU()))
            inputs = width
        self.net = nn.Sequential(*layers, nn.Linear(width,30))

    def inverse_chunk(self, state, effect):
        inputs = (effect-self.effect_mean)/self.effect_scale
        if self.condition == 'state_effect':
            normalized = torch.cat(((state[...,:17]-self.state_mean)/self.state_scale,state[...,17:18]),-1)
            inputs = torch.cat((normalized,inputs),-1)
        return self.net(inputs).tanh().reshape(-1,10,3)
