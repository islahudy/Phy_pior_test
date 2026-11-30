"""Expert effect execution and predeclared simulator checks of model gradients."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from .data import sources, indices_hash
from .evaluation import evaluate
from .models import rollout_forward, tracking_loss
from physical_prior.collection import atomic_json
from physical_prior.physical_evaluation import effect_between
from physical_prior.physical_p2 import execute_chunk, execution_rows, summarize_execution, reference_strata
from physical_prior.physical_training import model_from_checkpoint
from physical_prior.task_data import TaskData
from physical_prior.task_evaluation import _environment, audit_expert_replay
from physical_prior.validation import sha256_file


def windows(data, split):
    bank = data.bank(split)
    a = bank['arrays']
    ids = np.asarray([(i, t) for i, n in enumerate(a['lengths']) for t in range(0, int(n) - 9, 10)], np.int64)
    state = np.asarray([a['states'][i, t] for i, t in ids], np.float32)
    future = np.asarray([a['states'][i, t + 1:t + 11] for i, t in ids], np.float32)
    actions = np.asarray([a['actions'][i, t:t + 10] for i, t in ids], np.float32)
    contact = np.asarray([a['contacts'][i, t:t + 10].any() for i, t in ids])
    return ids, dict(state=state, future=future, actions=actions, interval_contact=contact,
                     effect=effect_between(state, future[:, -1]).astype(np.float32))


def branch(data, split, ids, actions):
    bank = data.bank(split)
    env = _environment(data, bank)
    env.reset(seed=0)
    traces, invalid, lengths = [], [], []
    try:
        for (i, t), command in zip(ids, actions):
            snap = deepcopy(bank['episodes'][int(i)]['initial_snapshot'])
            snap.update(integration=bank['arrays']['integration'][i, t], steps=int(t),
                        contact_during_step=bool(bank['arrays']['contacts'][i, t - 1]) if t else False)
            env.restore_state(snap)
            trace, bad, length = execute_chunk(env, command)
            traces.append(trace)
            invalid.append(bad)
            lengths.append(length)
    finally:
        env.close()
    return np.asarray(traces), np.asarray(invalid), np.asarray(lengths)


def checked_model(path, data, role, seed):
    model, saved = model_from_checkpoint(path)
    if (saved['selected_for'] != role or saved['data_fingerprint'] != data.manifest['source_fingerprint']
            or saved['config']['seed'] != seed or model.horizon != 10 or model.effect_dim != 5):
        raise ValueError('physical checkpoint identity/role mismatch')
    return model.cpu().eval(), saved


def oracle_job(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    data = TaskData(config['data'])
    model, _ = checked_model(config['inverse_checkpoint'], data, 'inverse', config['seed'])
    audit = audit_expert_replay(data, 'test')
    if not audit['passed']:
        atomic_json(output / 'replay_failure.json', audit)
        raise ValueError('expert full replay failed')
    ids, batch = windows(data, 'test')
    with torch.inference_mode():
        actions = model.inverse_chunk(torch.from_numpy(batch['state']), torch.from_numpy(batch['effect'])).numpy()
    traces, bad, lengths = branch(data, 'test', ids, actions)
    rows = execution_rows(batch['state'], batch['future'][:, -1], traces[:, -1], actions, batch['actions'],
                          model.effect_scale.numpy(), 5, [int(i) for i, _ in ids], reference_strata(batch), bad, lengths)
    np.savez_compressed(output / 'local.npz', indices=ids, states=traces, actions=actions, invalid=bad, lengths=lengths)
    with (output / 'windows.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + '\n')
    report = dict(seed=config['seed'], data_fingerprint=data.fingerprint, source_hashes=sources(),
                  inverse_hash=sha256_file(config['inverse_checkpoint']), replay=audit,
                  indices_hash=indices_hash(ids), local=summarize_execution(rows), continuous={})
    for mode in ('replay', 'fixed', 'feedback'):
        report['continuous'][mode] = evaluate(model, data, 'test', output / mode, oracle=mode)
    report['artifacts'] = {str(p.relative_to(output)): sha256_file(p) for p in output.rglob('*') if p.is_file()}
    atomic_json(output / 'summary.json', report)
    return report


def gate_decision(report):
    return bool(report['count'] >= 20 and report['complete'] and report['improved_fraction'] > .5
                and report['median_loss_change'] < 0 and report['median_object_prediction_rmse_m'] <= .01
                and report['median_eef_prediction_rmse_m'] <= .02)


def gradient_gate(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    data = TaskData(config['data'])
    world, _ = checked_model(config['forward_checkpoint'], data, 'forward', config['seed'])
    inverse, _ = checked_model(config['inverse_checkpoint'], data, 'inverse', config['seed'])
    world.requires_grad_(False)
    ids, batch = windows(data, 'val')
    moving = batch['interval_contact'] & ((np.linalg.norm(batch['effect'][:, :2], axis=1) > .001)
                                         | (np.abs(batch['effect'][:, 2]) > np.deg2rad(1)))
    selected = np.sort(np.random.default_rng(0).permutation(np.flatnonzero(moving))[:100])
    if not len(selected):
        report = dict(seed=config['seed'], split='val', count=0, complete=False, passed=False,
                      reason='no moving-contact validation windows', improved_fraction=None, median_loss_change=None,
                      median_object_prediction_rmse_m=None, median_eef_prediction_rmse_m=None,
                      indices_hash=indices_hash(ids[selected]), data_fingerprint=data.fingerprint, source_hashes=sources(),
                      forward_hash=sha256_file(config['forward_checkpoint']), inverse_hash=sha256_file(config['inverse_checkpoint']))
        np.savez_compressed(output / 'trajectories.npz', indices=ids[selected], before_invalid=np.zeros(0, bool),
                            after_invalid=np.zeros(0, bool), before_lengths=np.zeros(0, int), after_lengths=np.zeros(0, int))
        report['artifacts'] = {'trajectories.npz': sha256_file(output / 'trajectories.npz')}
        atomic_json(output / 'summary.json', report)
        return report
    ids, batch = ids[selected], {k: v[selected] for k, v in batch.items()}
    replay, bad, lengths = branch(data, 'val', ids, batch['actions'])
    replay_error = float(np.max(np.abs(replay - np.concatenate((batch['state'][:, None], batch['future']), 1))))
    if replay_error >= 1e-6 or bad.any() or (lengths != 10).any():
        raise ValueError('gradient-gate recorded replay failed')
    state, future = torch.from_numpy(batch['state']), torch.from_numpy(batch['future'])
    with torch.no_grad():
        base = inverse.inverse_chunk(state, torch.from_numpy(batch['effect']))
    actions = base.clone().requires_grad_(True)
    predicted = rollout_forward(world, state, actions)
    gradient, = torch.autograd.grad(tracking_loss(predicted, future).sum(), actions)
    if not torch.isfinite(gradient).all() or not torch.isfinite(predicted).all():
        raise FloatingPointError('nonfinite world-model gradient')
    improved = (base - .02 * gradient / gradient.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-8)).clamp(-1, 1)
    before, bad0, n0 = branch(data, 'val', ids, base.numpy())
    after, bad1, n1 = branch(data, 'val', ids, improved.detach().numpy())
    loss0 = tracking_loss(torch.tensor(before[:, 1:], dtype=torch.float32), future).numpy()
    loss1 = tracking_loss(torch.tensor(after[:, 1:], dtype=torch.float32), future).numpy()
    pred = predicted.detach().numpy()
    obj = np.sqrt(np.mean(np.sum((pred[:, :, 10:12] - before[:, 1:, 10:12]) ** 2, -1), -1))
    eef = np.sqrt(np.mean(np.sum((pred[:, :, 6:8] - before[:, 1:, 6:8]) ** 2, -1), -1))
    report = dict(seed=config['seed'], split='val', count=len(ids), indices_hash=indices_hash(ids),
                  complete=bool(not (bad0 | bad1).any() and (n0 == 10).all() and (n1 == 10).all()),
                  improved_fraction=float(np.mean(loss1 < loss0)), median_loss_change=float(np.median(loss1 - loss0)),
                  median_object_prediction_rmse_m=float(np.median(obj)), median_eef_prediction_rmse_m=float(np.median(eef)),
                  replay_max_error=replay_error, data_fingerprint=data.fingerprint, source_hashes=sources(),
                  forward_hash=sha256_file(config['forward_checkpoint']), inverse_hash=sha256_file(config['inverse_checkpoint']))
    if not np.isfinite([*loss0, *loss1, *obj, *eef]).all():
        raise FloatingPointError('nonfinite simulator gate evidence')
    report['passed'] = gate_decision(report)
    np.savez_compressed(output / 'trajectories.npz', indices=ids, before=before, after=after, predicted=pred,
                        base_actions=base.numpy(), changed_actions=improved.detach().numpy(), loss_before=loss0, loss_after=loss1,
                        before_invalid=bad0, after_invalid=bad1, before_lengths=n0, after_lengths=n1)
    report['artifacts'] = {'trajectories.npz': sha256_file(output / 'trajectories.npz')}
    atomic_json(output / 'summary.json', report)
    return report
