"""Matched joint training and reference training with supervised world-model updates."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import ROOT
from .data import sources, training_batch, tensors, indices_hash
from .diagnostics import checked_model
from .evaluation import evaluate, collect_online
from .models import JointPolicy, ReferencePolicy, policy_losses, rollout_forward
from physical_prior.collection import atomic_json
from physical_prior.learning_data import LearningData
from physical_prior.physical_training import load_checkpoint, provenance
from physical_prior.task_data import TaskData
from physical_prior.task_training import selection_key
from physical_prior.validation import sha256_file

ARMS = ('scratch_joint', 'pretrained_joint', 'reference_bc', 'reference_forward')


def snapshot(module):
    return {k: v.detach().to(device='cpu', copy=True) for k, v in module.state_dict().items()}


def fit_world(world, optimizer, offline, online, updates, batch_size, generator):
    world.requires_grad_(False)
    world.forward_net.requires_grad_(True)
    world.train()
    values = []
    for _ in range(updates):
        pieces = []
        for pool, n in ((offline, batch_size // 2), (online, batch_size - batch_size // 2)):
            ids = torch.randint(len(pool['state']), (n,), generator=generator)
            pieces.append({k: v[ids.to(v.device)] for k, v in pool.items()})
        batch = {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}
        predicted = rollout_forward(world, batch['state'], batch['actions'][:, :5])
        target = batch['future'][:, :5]
        loss = ((predicted[..., :17] - target[..., :17]) / world.delta_scale).square().mean()
        loss = loss + F.binary_cross_entropy(predicted[..., 17].clamp(1e-6, 1 - 1e-6), target[..., 17])
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite world fit')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(world.forward_net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        values.append(float(loss.detach()))
    optimizer.zero_grad(set_to_none=True)
    world.requires_grad_(False)
    world.eval()
    return float(np.mean(values))


def offline_pool(config, data, device):
    if config.get('offline_fixture'):
        if config.get('formal', True):
            raise ValueError('formal training forbids injected offline fixtures')
        with np.load(config['offline_fixture']) as f:
            return tensors({k: f[k] for k in ('state', 'future', 'actions')}, device), {'fixture': True}
    physical = LearningData(data.manifest['dataset'])
    physical.verify_export(config['derived'])
    if physical.fingerprint != data.manifest['source_fingerprint']:
        raise ValueError('task-free data identity mismatch')
    ids = physical.indices('train', 10)
    chosen = np.sort(np.random.default_rng(0).permutation(len(ids))[:4096])
    batch = physical.batch(ids[chosen], 10, 5)
    return tensors({k: batch[k] for k in ('state', 'future', 'actions')}, device), {
        'split': 'train', 'count': len(chosen), 'indices_hash': indices_hash(ids[chosen]), 'data_fingerprint': physical.fingerprint}


def validate_config(config, data):
    if config['arm'] not in ARMS:
        raise ValueError('unknown experiment arm')
    if config.get('formal', True):
        required = dict(width=256, max_steps=20000, validation_interval=500, batch_size=256,
                        learning_rate=.0003, weight_decay=.0001, gradient_clip=1.,
                        online_interval=1000, online_budget=1000, world_updates=100, world_batch=128)
        if any(config.get(k) != v for k, v in required.items()) or config['seed'] not in (0, 1, 2):
            raise ValueError('formal budget differs from protocol')
        if [len(data.bank(s)['episodes']) for s in ('train', 'val', 'test')] != [10, 20, 100]:
            raise ValueError('formal training requires 10/20/100 banks')
        if any(np.any(data.bank(s)['arrays']['lengths'] != 200) for s in ('train', 'val', 'test')):
            raise ValueError('formal protocol requires complete 200-step reference banks')


def train(config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(config['device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    data = TaskData(config['data'])
    validate_config(config, data)
    arm, seed = config['arm'], config['seed']
    reference = arm.startswith('reference')
    inverse = world = world_saved = None
    if arm != 'scratch_joint':
        inverse, _ = checked_model(config['inverse_checkpoint'], data, 'inverse', seed)
    if reference:
        world, world_saved = checked_model(config['forward_checkpoint'], data, 'forward', seed)
        world = world.to(device).requires_grad_(False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls = ReferencePolicy if reference else JointPolicy
    policy = cls(data.normalizers, config['width'], inverse).to(device)
    frozen = deepcopy(policy.inverse.state_dict()) if reference else None
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'])
    raw = {s: training_batch(data, s) for s in ('train', 'val')}
    batches = {s: tensors(v, device) for s, v in raw.items()}
    sampler = torch.Generator().manual_seed(seed + 1000)
    model_sampler = torch.Generator().manual_seed(seed + 2000)
    sampled = hashlib.sha256()
    offline, offline_info, online = None, None, None
    if reference:
        offline, offline_info = offline_pool(config, data, device)
        world_optimizer = torch.optim.AdamW(world.forward_net.parameters(), lr=.0003, weight_decay=.0001)
    output.mkdir(parents=True)
    (output / 'online').mkdir()
    atomic_json(output / 'config.json', config)
    source = {**provenance(device), 'source_hashes': sources()}
    atomic_json(output / 'provenance.json', source)
    began = time.perf_counter()
    best_key = best = None
    curves, collections = [], []
    training_seconds = model_seconds = 0.

    def payload(step, complete=False):
        return dict(config=config, normalizers=data.normalizers, model=snapshot(policy),
                    world_model=snapshot(world) if world is not None else None,
                    world_normalizers=world_saved['normalizers'] if world_saved else None,
                    step=step, training_complete=complete, selected_for='followup_validation',
                    data_fingerprint=data.fingerprint, provenance=source, sampler_digest=sampled.hexdigest(),
                    train_indices_hash=indices_hash(raw['train']['indices']), val_indices_hash=indices_hash(raw['val']['indices']))

    def validate(step):
        nonlocal best_key, best
        policy.eval()
        split_losses = {}
        with torch.no_grad():
            for split in ('train', 'val'):
                losses, count = {}, len(batches[split]['state'])
                for offset in range(0, count, 256):
                    part = {k: v[offset:offset + 256] for k, v in batches[split].items()}
                    values = policy_losses(policy, part, world, .1 if arm == 'reference_forward' else 0.)
                    for k, v in values.items():
                        losses[k] = losses.get(k, 0.) + float(v) * len(part['state']) / count
                split_losses[split] = losses
        losses = split_losses['val']
        report = evaluate(policy, data, 'val')
        key = selection_key(report, losses['action'])
        row = dict(step=step, training=split_losses['train'], validation=losses, rollout=report, sampler_digest=sampled.hexdigest(),
                   training_seconds=training_seconds, model_seconds=model_seconds, wall_seconds=time.perf_counter() - began)
        curves.append(row)
        with (output / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        if best_key is None or key < best_key:
            best_key, best = key, payload(step)
        print(json.dumps(dict(step=step, validation_success=report['success_rate'], validation=losses)), flush=True)

    validate(0)
    for step in range(1, config['max_steps'] + 1):
        if reference and (step - 1) % config['online_interval'] == 0:
            tick = time.perf_counter()
            path = output / 'online' / f'{step - 1:06d}.npz'
            collected = collect_online(policy, data, config['online_budget'], seed + 5000 + step, path)
            with np.load(path) as f:
                valid = f['valid']
                fresh = dict(state=f['states'][valid, 0], future=f['states'][valid, 1:], actions=f['actions'][valid])
            if not len(fresh['state']):
                raise ValueError('online collection produced no valid complete chunks')
            fresh = tensors(fresh, device)
            online = fresh if online is None else {k: torch.cat((online[k], fresh[k]))[-2000:] for k in fresh}
            collected['world_fit_loss'] = fit_world(world, world_optimizer, offline, online, config['world_updates'],
                                                    config['world_batch'], model_sampler)
            collections.append(dict(step=step - 1, path=str(path), **collected))
            model_seconds += time.perf_counter() - tick
            atomic_json(output / 'collections.json', collections)
        tick = time.perf_counter()
        policy.train()
        ids = torch.randint(len(batches['train']['state']), (config['batch_size'],), generator=sampler)
        sampled.update(ids.numpy().tobytes())
        part = {k: v[ids.to(device)] for k, v in batches['train'].items()}
        optimizer.zero_grad(set_to_none=True)
        loss = policy_losses(policy, part, world, .1 if arm == 'reference_forward' else 0.)['total']
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite policy loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], config['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        training_seconds += time.perf_counter() - tick
        if step % config['validation_interval'] == 0 or step == config['max_steps']:
            validate(step)
    if frozen is not None and any(not torch.equal(v.cpu(), policy.inverse.state_dict()[k].cpu()) for k, v in frozen.items()):
        raise RuntimeError('frozen inverse changed')
    if sources() != source['source_hashes']:
        raise ValueError('sources changed during training')
    final = payload(config['max_steps'], True)
    final['selected_for'] = 'terminal_training_state'
    final['optimizer'] = optimizer.state_dict()
    final['sampler_rng'] = sampler.get_state()
    torch.save(final, output / 'last.pt')
    best['training_complete'] = True
    torch.save(best, output / 'best.pt')
    selected, _, _ = load_policy(output / 'best.pt')
    test = evaluate(selected, data, 'test', output / 'test')
    test.update(checkpoint_hash=sha256_file(output / 'best.pt'), selected_step=best['step'], arm=arm, seed=seed)
    atomic_json(output / 'test/summary.json', test)
    summary = dict(arm=arm, seed=seed, training_complete=True, steps=config['max_steps'], best_step=best['step'],
                   data_fingerprint=data.fingerprint, parameters=policy.parameter_counts(),
                   inverse_hash=sha256_file(config['inverse_checkpoint']) if inverse is not None else None,
                   forward_hash=sha256_file(config['forward_checkpoint']) if reference else None,
                   source_hashes=source['source_hashes'], train_indices_hash=final['train_indices_hash'],
                   val_indices_hash=final['val_indices_hash'], sampler_digest=sampled.hexdigest(),
                   sampled_windows=config['max_steps'] * config['batch_size'], offline_pool=offline_info,
                   online_simulator_steps=sum(c['simulator_steps'] for c in collections),
                   validation_simulator_steps=sum(c['rollout']['simulator_steps'] for c in curves),
                   training_seconds=training_seconds, model_seconds=model_seconds, wall_seconds=time.perf_counter() - began)
    summary['artifacts'] = {str(p.relative_to(output)): sha256_file(p) for p in output.rglob('*') if p.is_file()}
    atomic_json(output / 'summary.json', summary)
    return summary


def load_policy(path):
    saved = load_checkpoint(path)
    if not saved['training_complete'] or saved['selected_for'] != 'followup_validation':
        raise ValueError('completed selected checkpoint required')
    data = TaskData(saved['config']['data'])
    if saved['data_fingerprint'] != data.fingerprint:
        raise ValueError('checkpoint data mismatch')
    cls = ReferencePolicy if saved['config']['arm'].startswith('reference') else JointPolicy
    policy = cls(saved['normalizers'], saved['config']['width'])
    policy.load_state_dict(saved['model'])
    return policy.cpu().eval(), saved, data
