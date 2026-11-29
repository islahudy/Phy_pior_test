"""Task training with paired simulator validation and immutable frozen controllers."""

from copy import deepcopy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from physical_prior.collection import atomic_json
from physical_prior.physical_training import load_checkpoint, model_from_checkpoint, provenance, _save
from physical_prior.task_data import TaskData
from physical_prior.task_evaluation import evaluate_task
from physical_prior.task_model import TaskPolicy, task_losses
from physical_prior.validation import sha256_file


def selection_key(report, action_loss):
    complete = report['finite_error_count'] == report['count'] and report['position_rmse_m'] is not None
    return (-report['success_rate'], report['position_rmse_m'] if complete else float('inf'), action_loss)


@torch.inference_mode()
def validation_losses(policy, batch):
    policy.eval()
    totals, count = {}, len(batch['state'])
    for start in range(0, count, 512):
        part = {k: v[start:start + 512] for k, v in batch.items()}
        values = task_losses(policy, part)
        # All variants share this deployed-action tie breaker (no teacher forcing).
        values['action'] = (policy(part['state'], part['goal']) - part['actions']).square().mean()
        if policy.method != 'B0-direct':
            effect = policy.effects(part['state'], part['goal'])
            width = (policy.effect_high - policy.effect_low).clamp_min(1e-8)
            edge = torch.minimum(effect - policy.effect_low, policy.effect_high - effect) / width
            values['effect_boundary_fraction'] = (edge < .001).float().mean()
        for key, value in values.items():
            totals[key] = totals.get(key, 0.) + float(value) * len(part['state'])
    return {key: value / count for key, value in totals.items()}


def train_task(config, output):
    config = deepcopy(config)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if min(config['batch_size'], config['validation_interval'], config['torch_threads']) < 1 or config['max_steps'] < 1:
        raise ValueError('positive training and validation budgets required')
    device = torch.device(config['device'])
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('explicit CPU or CUDA required')
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        torch.cuda.set_device(device)
    torch.set_num_threads(config['torch_threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    data = TaskData(config['data'])
    inverse, inverse_hash, support = None, None, None
    if config.get('support_normalizers'):
        support_path = Path(config['support_normalizers'])
        support_data = json.loads(support_path.read_text())
        if support_data['split'] != 'train' or support_data['fingerprint'] != data.manifest['source_fingerprint']:
            raise ValueError('support diagnostic requires matched P2 train-only normalizers')
        support = support_data['effect']
    if config['method'] == 'A-frozen-direct':
        if not config.get('inverse_checkpoint'):
            raise ValueError('frozen task policy requires inverse checkpoint')
        inverse, original = model_from_checkpoint(config['inverse_checkpoint'])
        if (original.get('selected_for') != 'inverse' or original['data_fingerprint'] != data.manifest['source_fingerprint']
                or original['config']['seed'] != config['seed']):
            raise ValueError('inverse checkpoint role/source/seed mismatch')
        inverse_hash = sha256_file(config['inverse_checkpoint'])
        support = original['normalizers']['effect'] if 'min' in original['normalizers']['effect'] else support
    # Reset after loading inverse so task heads share initialization across hierarchy arms.
    torch.manual_seed(config['seed'])
    policy = TaskPolicy(config['method'], data.normalizers, config['width'], inverse).to(device)
    frozen_initial = deepcopy(policy.inverse.state_dict()) if inverse is not None else None
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'])
    sampler = torch.Generator().manual_seed(config['seed'] + 1000)
    batches = {split: {k: torch.from_numpy(v).to(device) for k, v in data.batch(split).items() if k != 'indices'}
               for split in ('train', 'val')}
    train, val = batches['train'], batches['val']
    output.mkdir(parents=True)
    atomic_json(output / 'config.json', config)
    source = provenance(device)
    atomic_json(output / 'provenance.json', source)
    began, training_seconds, evaluation_seconds, sim_steps = time.perf_counter(), 0., 0., 0
    best_key, best_state, best_step = None, None, None
    history = []
    train_indices_hash, val_indices_hash = data.indices_hash('train'), data.indices_hash('val')
    support_hash = sha256_file(config['support_normalizers']) if config.get('support_normalizers') else None

    def checkpoint(step, complete=False):
        return {'config': config, 'normalizers': data.normalizers, 'data_fingerprint': data.fingerprint,
                'inverse_checkpoint_hash': inverse_hash, 'model': policy.state_dict(), 'step': step,
                'optimizer': optimizer.state_dict(), 'sampler_rng': sampler.get_state(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'provenance': source, 'best_step': best_step, 'best_state': best_state,
                'training_complete': complete, 'parameters': policy.parameter_counts(),
                'train_indices_hash': train_indices_hash, 'val_indices_hash': val_indices_hash,
                'support_diagnostic': support, 'support_normalizers_hash': support_hash}

    def validate(step):
        nonlocal best_key, best_state, best_step, evaluation_seconds, sim_steps
        started = time.perf_counter()
        values = validation_losses(policy, val)
        report = evaluate_task(policy, data, 'val', support=support)
        evaluation_seconds += time.perf_counter() - started
        sim_steps += report['simulator_steps']
        key = selection_key(report, values['action'])
        row = {'step': step, 'method': config['method'], 'training_seed': config['seed'],
               'training_seconds': training_seconds, 'evaluation_seconds': evaluation_seconds,
               'wall_seconds': time.perf_counter() - began, 'validation': values, 'rollout': report}
        history.append(row)
        with (output / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
        if best_key is None or key < best_key:
            best_key, best_step = key, step
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        _save(output / 'last.pt', checkpoint(step))
        print(json.dumps({k: v for k, v in row.items() if k != 'rollout'} | {
            'validation_success': report['success_rate'], 'position_rmse_m': report['position_rmse_m'], 'best_step': best_step}), flush=True)

    validate(0)
    for step in range(1, config['max_steps'] + 1):
        tick = time.perf_counter()
        policy.train()
        ids = torch.randint(len(train['state']), (config['batch_size'],), generator=sampler).to(device)
        batch = {k: v[ids] for k, v in train.items()}
        optimizer.zero_grad(set_to_none=True)
        losses = task_losses(policy, batch)
        if not torch.isfinite(losses['total']):
            raise FloatingPointError('nonfinite task training loss')
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],
                                      config['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        training_seconds += time.perf_counter() - tick
        if step % config['validation_interval'] == 0 or step == config['max_steps']:
            validate(step)
    if frozen_initial is not None:
        for key, value in frozen_initial.items():
            if not torch.equal(value, policy.inverse.state_dict()[key]):
                raise RuntimeError('frozen inverse changed during task training')
    _save(output / 'last.pt', checkpoint(config['max_steps'], True))
    payload = checkpoint(best_step, True)
    for key in ('optimizer', 'sampler_rng', 'torch_rng', 'cuda_rng', 'best_state'):
        payload.pop(key)
    payload.update(model=best_state, selected_for='task_validation')
    _save(output / 'best.pt', payload)
    atomic_json(output / 'summary.json', {'method': config['method'], 'seed': config['seed'], 'best_step': best_step,
        'steps': config['max_steps'], 'training_seconds': training_seconds, 'evaluation_seconds': evaluation_seconds,
        'wall_seconds': time.perf_counter() - began, 'validation_simulator_steps': sim_steps,
        'data_fingerprint': data.fingerprint, 'parameters': policy.parameter_counts(),
        'train_trajectories': len(data.bank('train')['episodes']), 'validation_trajectories': len(data.bank('val')['episodes']),
        'train_windows': len(train['state']), 'sampled_windows': config['batch_size'] * config['max_steps'],
        'inverse_checkpoint_hash': inverse_hash, 'training_complete': True,
        'checkpoint_hash': sha256_file(output / 'best.pt'), 'config_hash': sha256_file(output / 'config.json'),
        'metrics_hash': sha256_file(output / 'metrics.jsonl'),
        'validation_success_auc_updates': float(np.trapezoid([r['rollout']['success_rate'] for r in history],
                                                            x=[r['step'] for r in history]) / config['max_steps'])})
    return output / 'best.pt'


def load_task_policy(path):
    saved = load_checkpoint(path)
    config = saved['config']
    data = TaskData(config['data'])
    if saved['data_fingerprint'] != data.fingerprint or saved['normalizers'] != data.normalizers:
        raise ValueError('task checkpoint bank/normalizers mismatch')
    policy = TaskPolicy(config['method'], saved['normalizers'], config['width'])
    policy.load_state_dict(saved['model'])
    return policy.eval(), saved, data


def evaluate_checkpoint(path, output):
    policy, saved, data = load_task_policy(path)
    if not saved.get('training_complete') or saved.get('selected_for') != 'task_validation':
        raise ValueError('test requires completed validation-selected training')
    torch.set_num_threads(saved['config']['torch_threads'])
    report = evaluate_task(policy, data, 'test', output, support=saved.get('support_diagnostic'))
    report.update(checkpoint=str(path), checkpoint_hash=sha256_file(path), method=policy.method,
                  training_seed=saved['config']['seed'], selected_step=saved['step'], evaluation_provenance=provenance())
    atomic_json(Path(output) / 'summary.json', report)
    return report
