"""Full reference windows, immutable source manifests and split-bound data helpers."""
import hashlib

import numpy as np
import torch

from . import ROOT
from physical_prior.validation import sha256_file


def sources():
    paths = sorted([*ROOT.glob('src/**/*.py'), *ROOT.glob('scripts/*.py'),
                    *ROOT.glob('experiments/transfer_followup/*.py')])
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def training_batch(data, split):
    batch = data.batch(split)
    bank = data.bank(split)['arrays']
    batch['future'] = np.asarray([bank['states'][i, t + 1:t + 11] for i, t in batch['indices']], np.float32)
    return batch


def tensors(batch, device='cpu'):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items() if k != 'indices'}


def indices_hash(indices):
    return hashlib.sha256(np.asarray(indices, np.int64).tobytes()).hexdigest()
