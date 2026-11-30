"""Separate goal/reference comparisons with paired uncertainty and artifact checks."""
import json
from pathlib import Path

import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.physical_training import load_checkpoint
from physical_prior.task_reporting import verify_assets
from physical_prior.task_training import selection_key
from physical_prior.validation import sha256_file


def paired_statistics(reports):
    methods = list(reports)
    first = sorted(reports[methods[0]], key=lambda x: x['seed'])
    seeds = [r['seed'] for r in first]
    resets = [e['reset_seed'] for e in first[0]['episodes']]
    arrays = {}
    for method in methods:
        rows = sorted(reports[method], key=lambda x: x['seed'])
        if ([r['seed'] for r in rows] != seeds or len(set(seeds)) != len(seeds)
                or len(set(resets)) != len(resets)
                or any([e['reset_seed'] for e in r['episodes']] != resets for r in rows)):
            raise ValueError('paired seeds and reset IDs required')
        arrays[method] = np.asarray([[e['success'] for e in r['episodes']] for r in rows], float)
    rng = np.random.default_rng(0)
    si = rng.integers(len(seeds), size=(2000, len(seeds), 1))
    ei = rng.integers(len(resets), size=(2000, 1, len(resets)))
    result = {}
    for method, values in arrays.items():
        boot = values[si, ei].mean((1, 2))
        diff = (values - arrays[methods[0]])[si, ei].mean((1, 2))
        result[method] = dict(seeds=seeds, per_seed=values.mean(1).tolist(), mean=float(values.mean()),
                              seed_sd=float(values.mean(1).std(ddof=1)) if len(seeds) > 1 else None,
                              ci95=np.quantile(boot, [.025, .975]).tolist(),
                              difference_vs=methods[0], difference=float(values.mean() - arrays[methods[0]].mean()),
                              difference_ci95=np.quantile(diff, [.025, .975]).tolist())
    return result


def report_lines(result):
    lines = ['# Transfer follow-up results', '', 'Terminal-goal and reference-tracking inputs differ.', '']
    for label, stats in result['comparisons'].items():
        lines += [f'## {label}', '', '|Arm|Seeds|Success mean|Seed SD|Difference CI95|', '|---|---|---:|---:|---|']
        for arm, s in stats.items():
            lines.append(f"|{arm}|{s['seeds']}|{s['mean']:.3f}|{s['seed_sd']}|{s['difference_ci95']}|")
        lines.append('')
    lines += ['## Held-out episode metrics', '', '|Arm|Seed|Episodes|Success|Invalid|Timeout|Terminal RMSE (m)|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm, reports in result['heldout'].items():
        for r in reports:
            lines.append(f"|{arm}|{r['seed']}|{r['count']}|{r['success_rate']}|{r['invalid_rate']}|{r['timeout_rate']}|{r['position_rmse_m']}|")
    lines += ['', '## Oracle diagnostics', '',
              'Local success: object <=5 mm, yaw <=5 deg, EEF <=1 cm. Continuous success: P3 five-frame <=1 cm task criterion.', '',
              '|Seed job|Evaluation|Windows or episodes|Success|', '|---|---|---:|---:|']
    for name, r in result['oracles'].items():
        for mode, row in r['local'].items():
            lines.append(f"|{name}|local {mode}|{row['count']}|{row.get('success_rate')}|")
        for mode, row in r['continuous'].items():
            lines.append(f"|{name}|continuous {mode}|{row['count']}|{row['success_rate']}|")
    lines += ['', '## Scientific gates', '', *[f"- {n}: passed={v['passed']}; improvement={v['improved_fraction']}"
               for n, v in result['gates'].items()], '', f"Blocked reference jobs: {len(result['blocked'])}. No failed gate was omitted or retuned.",
              '', 'Full training/validation losses are evaluated on the complete fixed splits; objectives differ between arms.',
              '', '![Task curves](learning_curves.png)', '', '![Loss curves](loss_curves.png)']
    return lines


def validate_training(path, expected, sources):
    path = Path(path)
    s = json.loads((path / 'summary.json').read_text())
    if (json.loads((path / 'config.json').read_text()) != expected or s['source_hashes'] != sources
            or not s['training_complete'] or s['steps'] != 20000 or s['arm'] != expected['arm'] or s['seed'] != expected['seed']):
        raise ValueError('training identity/budget/source mismatch')
    required = {'config.json', 'provenance.json', 'best.pt', 'last.pt', 'metrics.jsonl', 'test/summary.json', 'test/trajectories.npz'}
    if not required <= set(s['artifacts']):
        raise ValueError('incomplete artifact manifest')
    verify_assets({str(path / k): v for k, v in s['artifacts'].items()})
    curve = [json.loads(x) for x in (path / 'metrics.jsonl').read_text().splitlines()]
    if [r['step'] for r in curve] != list(range(0, 20001, 500)) or any(r['rollout']['count'] != 20 for r in curve):
        raise ValueError('incomplete validation schedule')
    chosen = min(curve, key=lambda r: selection_key(r['rollout'], r['validation']['action']))
    best = load_checkpoint(path / 'best.pt')
    test = json.loads((path / 'test/summary.json').read_text())
    if (s['best_step'] != chosen['step'] or best['step'] != chosen['step'] or best['config'] != expected
            or not best['training_complete'] or best['selected_for'] != 'followup_validation'
            or best['sampler_digest'] != chosen['sampler_digest'] or best['provenance']['source_hashes'] != sources
            or test['split'] != 'test' or test['count'] != 100 or len(test['episodes']) != 100
            or test['checkpoint_hash'] != sha256_file(path / 'best.pt') or test['selected_step'] != chosen['step']
            or test['data_fingerprint'] != best['data_fingerprint'] or s['data_fingerprint'] != best['data_fingerprint']
            or s['sampler_digest'] != curve[-1]['sampler_digest']):
        raise ValueError('selected checkpoint/test evidence mismatch')
    online_steps = 0
    if expected['arm'].startswith('reference'):
        collections = json.loads((path / 'collections.json').read_text())
        if [c['step'] for c in collections] != list(range(0, 20000, 1000)):
            raise ValueError('incomplete online collection schedule')
        for c in collections:
            if c['simulator_steps'] != 1000 or sha256_file(c['path']) != c['artifact_hash']:
                raise ValueError('online collection mismatch')
            online_steps += c['simulator_steps']
    if s['online_simulator_steps'] != online_steps:
        raise ValueError('online budget mismatch')
    return s, test, curve


def aggregate(root, jobs, launch):
    root = Path(root)
    output = root / 'aggregate'
    if output.exists():
        raise FileExistsError(output)
    verify_assets(launch['assets'])
    reports, curves, hashes, summaries, gates, oracles = {}, {}, {}, {}, {}, {}
    for name, job in jobs.items():
        if job['state'] == 'blocked_gate':
            continue
        if job['state'] != 'complete':
            raise ValueError('unfinished follow-up job')
        path = root / name
        digest = sha256_file(path / 'summary.json')
        if digest != job['summary_hash']:
            raise ValueError('finished job summary changed')
        s = json.loads((path / 'summary.json').read_text())
        if s['source_hashes'] != launch['source_hashes']:
            raise ValueError('job source mismatch')
        verify_assets({str(path / k): v for k, v in s['artifacts'].items()})
        hashes[str(path / 'summary.json')] = digest
        if job['kind'] == 'train':
            expected = json.loads((root / 'configs' / f'{name}.json').read_text())
            summary, test, curve = validate_training(path, expected, launch['source_hashes'])
            reports.setdefault(job['arm'], []).append(test)
            curves.setdefault(job['arm'], []).append(curve)
            summaries[name] = summary
        elif job['kind'] == 'gate':
            gates[name] = s
        else:
            oracles[name] = s
    # Exact pairing of data and sampler streams within each experiment family.
    for arms in (('scratch_joint', 'pretrained_joint'), ('reference_bc', 'reference_forward')):
        for seed in (0, 1, 2):
            pair = [summaries.get(f'{a}_s{seed}') for a in arms]
            if all(v is None for v in pair):
                continue
            if any(v is None for v in pair) or any(pair[0][k] != pair[1][k] for k in
                    ('data_fingerprint', 'train_indices_hash', 'val_indices_hash', 'sampler_digest', 'sampled_windows', 'online_simulator_steps')):
                raise ValueError('unmatched training comparison')
    comparisons = {}
    for label, arms in [('terminal_goal', ('scratch_joint', 'pretrained_joint')),
                        ('reference_tracking', ('reference_bc', 'reference_forward'))]:
        if all(a in reports for a in arms):
            comparisons[label] = paired_statistics({a: reports[a] for a in arms})
    result = dict(scope='P3 narrow L1 follow-up; reference and terminal-goal interfaces are separate',
                  comparisons=comparisons, heldout=reports, gates=gates, oracles=oracles, training=summaries, source_hashes=hashes,
                  blocked={n: j for n, j in jobs.items() if j['state'] == 'blocked_gate'})
    output.mkdir()
    atomic_json(output / 'summary.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = dict(scratch_joint='tab:blue', pretrained_joint='tab:orange', reference_bc='tab:green', reference_forward='tab:red')
    for axis, (label, arms) in zip(axes, [('Terminal goal', ('scratch_joint', 'pretrained_joint')),
                                       ('Reference tracking', ('reference_bc', 'reference_forward'))]):
        for arm in arms:
            for i, curve in enumerate(curves.get(arm, [])):
                axis.plot([r['step'] for r in curve], [r['rollout']['success_rate'] for r in curve],
                          color=colors[arm], alpha=.5, label=arm if i == 0 else None)
        axis.set(title=label, xlabel='Updates', ylabel='Validation task success', ylim=(0, 1))
        if axis.lines:
            axis.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(output / f'learning_curves.{ext}', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, arm in zip(axes.flat, colors):
        for index, curve in enumerate(curves.get(arm, [])):
            for split, style in [('training', '--'), ('validation', '-')]:
                axis.plot([r['step'] for r in curve], [r[split]['total'] for r in curve], style,
                          color=colors[arm] if split == 'training' else 'black', alpha=.5,
                          label=split if index == 0 else None)
        axis.set(title=arm, xlabel='Updates', ylabel='Full-split objective', yscale='symlog', ylim=(0, None))
        if axis.lines:
            axis.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(output / f'loss_curves.{ext}', dpi=170)
    plt.close(fig)
    (output / 'report.md').write_text('\n'.join(report_lines(result)) + '\n')
    return result
