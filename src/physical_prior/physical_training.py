"""Physical window training with independent selection and explicit CPU/CUDA devices."""

from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch

from physical_prior.collection import atomic_json
from physical_prior.learning_data import LearningData
from physical_prior.physical_model import PhysicalModel, physical_losses
from physical_prior.validation import sha256_file


def load_checkpoint(path):
    """Load a trusted, locally produced checkpoint (contains Python RNG state)."""
    return torch.load(path, map_location='cpu', weights_only=False)


def model_from_checkpoint(path):
    saved = load_checkpoint(path)
    model = PhysicalModel(saved['normalizers'], saved['config']['width'], saved['config']['action_agnostic'])
    model.load_state_dict(saved['model'])
    return model.eval(), saved


def tensors(batch, device='cpu'):
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


@torch.inference_mode()
def evaluate_losses(model, batch, objective, batch_size=1024):
    model.eval()
    count = len(batch['state'])
    if count == 0:
        raise ValueError('validation must not be empty')
    totals = {}
    for start in range(0, count, batch_size):
        stop = min(count, start + batch_size)
        losses = physical_losses(model, {k: v[start:stop] for k, v in batch.items()}, objective)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.) + float(v) * (stop - start)
    return {k: v / count for k, v in totals.items()}


def provenance(device='cpu'):
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
    sources = [*sorted((root / 'src').rglob('*.py')), *sorted((root / 'scripts').glob('*.py'))]
    result = {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
            'source_hashes': {str(p.relative_to(root)): sha256_file(p) for p in sources},
            'versions': {p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'mujoco', 'h5py')},
            'python': platform.python_version(), 'platform': platform.platform(), 'device': str(device)}
    if torch.device(device).type == 'cuda':
        result.update(cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device),
                      cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                      gpu_properties=str(torch.cuda.get_device_properties(device)))
    return result


def _save(path, payload):
    temporary = Path(path).with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def train_physical(config, output_dir, resume=None):
    config = deepcopy(config)
    horizon, dim = config['horizon'], config['effect_dim']
    if horizon not in (1, 10) or dim not in (3, 5) or config['variant'] != 'direct_independent':
        raise ValueError('requires direct_independent H=1/10 D=3/5')
    device = torch.device(config.get('device', 'cpu'))
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; choose CPU explicitly')
        torch.cuda.set_device(device)
    if config['objective'] not in ('both', 'forward', 'inverse'):
        raise ValueError('unknown objective')
    if config['action_agnostic'] and config['objective'] != 'forward':
        raise ValueError('action-agnostic baseline trains forward only')
    if config['max_steps'] < 0 or min(config['batch_size'], config['validation_interval'], config['torch_threads']) <= 0:
        raise ValueError('invalid training budget')
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    saved = load_checkpoint(resume) if resume else None
    if saved:
        keys = set(config) | set(saved['config'])
        if any(config.get(k) != saved['config'].get(k) for k in keys - {'max_steps'}):
            raise ValueError('resume configuration differs; only max_steps can change')
        if config['max_steps'] < saved['step']:
            raise ValueError('resume budget precedes saved step')
        if config['max_steps'] > saved['step'] and saved['step'] % config['validation_interval']:
            raise ValueError('resume extension requires a scheduled validation boundary')
        if 'best_states' not in saved:
            raise ValueError('resume requires last.pt')
    torch.set_num_threads(config['torch_threads'])
    torch.use_deterministic_algorithms(True)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    data = LearningData(config['dataset'])
    data.verify_export(config['derived'])
    norms = json.loads((Path(config['derived']) / f'normalizers_h{horizon}_d{dim}.json').read_text())
    indices = data.indices('train', horizon)
    expected = hashlib.sha256(indices.tobytes()).hexdigest()
    if norms['fingerprint'] != data.fingerprint or norms['split'] != 'train' or norms['train_indices_sha256'] != expected:
        raise ValueError('normalizer provenance mismatch')
    train_np = data.batch(indices, horizon, dim)
    subset = np.arange(len(indices))
    if config['overfit_samples']:
        n = min(config['overfit_samples'], len(indices))
        rng = np.random.default_rng(config['seed'])
        contact = np.flatnonzero(train_np['interval_contact'])
        free = np.flatnonzero(~train_np['interval_contact'])
        selected = [*rng.permutation(contact)[:min(n // 2, len(contact))],
                    *rng.permutation(free)[:min(n - n // 2, len(free))]]
        remaining = np.setdiff1d(subset, selected)
        subset = np.asarray([*selected, *rng.permutation(remaining)[:n - len(selected)]], dtype=np.int64)
    train = tensors({k: v[subset] for k, v in train_np.items()}, device)
    val_indices = data.indices('val', horizon)
    validation = tensors(data.batch(val_indices, horizon, dim), device)
    if not len(train['state']) or not len(validation['state']):
        raise ValueError('training and validation must be nonempty')
    model = PhysicalModel(norms, config['width'], config['action_agnostic']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    sampler = torch.Generator().manual_seed(config['seed'] + 1000)
    start_step, best, best_states = 0, {}, {}
    if saved:
        if saved['normalizers'] != norms or saved['data_fingerprint'] != data.fingerprint:
            raise ValueError('resume data or normalizers changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        random.setstate(saved['rng']['python'])
        np.random.set_state(saved['rng']['numpy'])
        torch.set_rng_state(saved['rng']['torch'])
        sampler.set_state(saved['rng']['sampler'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['rng']['cuda'], device)
        start_step, best, best_states = saved['step'], saved['best'], saved['best_states']
    output.mkdir(parents=True, exist_ok=False)
    run_provenance = provenance(device)
    run_provenance.update(data_hashes=data.hashes, train_windows=len(train['state']), val_windows=len(val_indices),
                          parameters={k: sum(p.numel() for p in net.parameters())
                                      for k, net in [('forward', model.forward_net), ('inverse', model.inverse_net)]},
                          selection='separate minimum validation forward/inverse loss; earliest tie',
                          resume_from=str(resume) if resume else None)
    atomic_json(output / 'config.json', config)
    atomic_json(output / 'provenance.json', run_provenance)
    np.save(output / 'train_indices.npy', indices[subset], allow_pickle=False)
    np.save(output / 'val_indices.npy', val_indices, allow_pickle=False)
    began = time.perf_counter()
    objective = config['objective']

    def checkpoint(step):
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                'normalizers': norms, 'config': config, 'data_fingerprint': data.fingerprint,
                'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                        'torch': torch.get_rng_state(), 'sampler': sampler.get_state(),
                        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None},
                'best': best, 'best_states': best_states, 'provenance': run_provenance}

    def validate(step, train_losses=None):
        values = evaluate_losses(model, validation, objective)
        if not np.isfinite(list(values.values())).all():
            raise FloatingPointError('nonfinite validation loss')
        row = {'step': step, 'sampled_windows': step * config['batch_size'],
               'forward_transition_exposures': step * config['batch_size'] * horizon if objective != 'inverse' else 0,
               'seconds': time.perf_counter() - began, 'validation': values}
        if train_losses is not None:
            row['train_batch'] = train_losses
        if config['overfit_samples']:
            row['overfit_subset'] = evaluate_losses(model, train, objective)
        for key in ('forward', 'inverse'):
            if key in values and (key not in best or values[key] < best[key]['loss']):
                best[key] = {'loss': values[key], 'step': step}
                best_states[key] = deepcopy(model.state_dict())
        with (output / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
        _save(output / 'last.pt', checkpoint(step))
        print(json.dumps(row), flush=True)

    validate(start_step)
    for step in range(start_step + 1, config['max_steps'] + 1):
        model.train()
        chosen = torch.randint(len(train['state']), (config['batch_size'],), generator=sampler)
        chosen = chosen.to(device)
        batch = {k: v[chosen] for k, v in train.items()}
        optimizer.zero_grad(set_to_none=True)
        losses = physical_losses(model, batch, objective)
        if not torch.isfinite(losses['total']):
            raise FloatingPointError('nonfinite training loss')
        losses['total'].backward()
        # Separate clipping is important: a large forward gradient must not scale inverse updates.
        for net in (model.forward_net, model.inverse_net):
            torch.nn.utils.clip_grad_norm_(net.parameters(), config['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % config['validation_interval'] == 0 or step == config['max_steps']:
            validate(step, {k: float(v.detach()) for k, v in losses.items()})
    for key, state in best_states.items():
        payload = checkpoint(best[key]['step'])
        # Best files are inference artifacts; optimizer/RNG refer to last step and must not be misused.
        for field in ('optimizer', 'rng', 'best_states'):
            payload.pop(field)
        payload['model'] = state
        payload['selected_for'] = key
        _save(output / f'best_{key}.pt', payload)
    atomic_json(output / 'summary.json', {'best': best, 'steps': config['max_steps'],
                'seconds': time.perf_counter() - began, 'sampled_windows': config['max_steps'] * config['batch_size'],
                'train_windows': len(train['state']), 'validation_windows': len(val_indices),
                'forward_transition_exposures': config['max_steps'] * config['batch_size'] * horizon if objective != 'inverse' else 0,
                'phase': 'overfit' if config['overfit_samples'] else f'P{1 if horizon == 1 else 2}_validation_pilot'})
    return output / 'last.pt'
