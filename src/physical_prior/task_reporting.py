"""Paired episode/seed aggregation; never interpret overlapping windows as trials."""

import json
from pathlib import Path

import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.task_model import METHODS
from physical_prior.validation import sha256_file
from physical_prior.physical_training import load_checkpoint


def verify_assets(manifest):
    for path, expected in manifest.items():
        if not Path(path).is_file() or sha256_file(path) != expected:
            raise ValueError(f'pinned asset changed: {path}')


def validate_run_artifacts(run, method, seed, expected_sources=None):
    run = Path(run)
    required = ('config.json', 'summary.json', 'best.pt', 'metrics.jsonl', 'test/summary.json', 'test/trajectories.npz')
    if any(not (run / name).is_file() for name in required):
        raise ValueError('missing required task artifact')
    config = json.loads((run / 'config.json').read_text())
    summary = json.loads((run / 'summary.json').read_text())
    report = json.loads((run / 'test/summary.json').read_text())
    saved = load_checkpoint(run / 'best.pt')
    curve = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    if (config['method'] != method or config['seed'] != seed or summary['method'] != method or summary['seed'] != seed
            or report['method'] != method or report['training_seed'] != seed or saved['config'] != config
            or any(r['method'] != method or r['training_seed'] != seed for r in curve)):
        raise ValueError('task run identity mismatch')
    if (not summary['training_complete'] or not saved['training_complete'] or saved['selected_for'] != 'task_validation'
            or config['max_steps'] != 20000 or config['validation_interval'] != 500 or summary['steps'] != 20000
            or summary['train_trajectories'] != 10 or summary['validation_trajectories'] != 20 or report['count'] != 100
            or [r['step'] for r in curve] != list(range(0, 20001, 500))
            or any(r['rollout']['count'] != 20 for r in curve)):
        raise ValueError('formal 10/20/100, 20k/500 complete experiment required')
    if (saved['step'] != summary['best_step'] or saved['step'] != report['selected_step']
            or saved['step'] not in [r['step'] for r in curve]
            or any(x != saved['data_fingerprint'] for x in [summary['data_fingerprint'], report['data_fingerprint'],
                   *[r['rollout']['data_fingerprint'] for r in curve]])):
        raise ValueError('task selected checkpoint or bank mismatch')
    for name, expected in [('best.pt', summary['checkpoint_hash']), ('best.pt', report['checkpoint_hash']),
                           ('config.json', summary['config_hash']), ('metrics.jsonl', summary['metrics_hash']),
                           ('test/trajectories.npz', report['trajectories_hash'])]:
        if sha256_file(run / name) != expected:
            raise ValueError('task artifact hash mismatch')
    sources = saved['provenance']['source_hashes']
    if (sources != report['evaluation_provenance']['source_hashes']
            or (expected_sources is not None and sources != expected_sources)):
        raise ValueError('task source versions differ')
    return config, summary, report, curve, saved


def paired_success_statistics(reports, seeds=(0, 1, 2), bootstrap_samples=2000):
    keyed = {(r['method'], r['training_seed']): r for r in reports}
    if len(keyed) != len(reports) or set(keyed) != {(m, s) for m in METHODS for s in seeds}:
        raise ValueError('complete unique method/seed grid required')
    first = reports[0]
    resets = [e['reset_seed'] for e in first['episodes']]
    for row in reports:
        if (row['split'] != 'test' or row['data_fingerprint'] != first['data_fingerprint']
                or row['protocol'] != first['protocol'] or row['count'] != len(resets)
                or [e['reset_seed'] for e in row['episodes']] != resets or len(set(resets)) != len(resets)):
            raise ValueError('paired protocol/bank/reset IDs required')
    arrays = {m: np.asarray([[e['success'] for e in keyed[m, s]['episodes']] for s in seeds], dtype=float) for m in METHODS}
    rng = np.random.default_rng(0)
    # The same sampled training seeds and episode IDs are used across methods.
    seed_ids = rng.integers(len(seeds), size=(bootstrap_samples, len(seeds), 1))
    episode_ids = rng.integers(len(resets), size=(bootstrap_samples, 1, len(resets)))
    base = arrays['B0-direct']
    results = {}
    for method, values in arrays.items():
        boot = values[seed_ids, episode_ids].mean((1, 2))
        difference = values - base
        boot_diff = difference[seed_ids, episode_ids].mean((1, 2))
        results[method] = {'mean': float(values.mean()), 'seed_sd': float(values.mean(1).std(ddof=1)) if len(seeds) > 1 else None,
                           'per_seed': values.mean(1).tolist(), 'ci95': np.quantile(boot, [.025, .975]).tolist(),
                           'difference_vs_B0_mean': float(difference.mean()),
                           'difference_vs_B0_ci95': np.quantile(boot_diff, [.025, .975]).tolist()}
    return results


def aggregate_tasks(root, output, seeds=(0, 1, 2)):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    reports, training, curves, hashes = [], {}, {}, {}
    launch = json.loads((root / 'launch.json').read_text())
    verify_assets(launch['assets'])
    shared = None
    matched_keys = ('data', 'width', 'max_steps', 'validation_interval', 'batch_size', 'learning_rate',
                    'weight_decay', 'gradient_clip', 'torch_threads')
    for method in METHODS:
        training[method], curves[method] = [], []
        for seed in seeds:
            run = root / f'{method}_seed{seed}'
            config, summary, report, curve, saved = validate_run_artifacts(run, method, seed, launch['source_hashes'])
            if method == 'A-frozen-direct' and saved['inverse_checkpoint_hash'] != launch['assets'][config['inverse_checkpoint']]:
                raise ValueError('pretrained inverse differs from launch')
            settings = {k: config[k] for k in matched_keys}
            if shared is not None and settings != shared:
                raise ValueError('task training budgets/configurations must match')
            shared = settings
            reports.append(report)
            training[method].append(summary)
            curves[method].append(curve)
            for name in ('best.pt', 'summary.json', 'test/summary.json', 'test/trajectories.npz', 'metrics.jsonl', 'config.json'):
                hashes[str(run / name)] = sha256_file(run / name)
    result = {'scope': 'P3 10-demo independent-concat narrow L1 pilot; no shared-encoder or objective-attribution claim',
              'data_fingerprint': reports[0]['data_fingerprint'], 'protocol': reports[0]['protocol'],
              'training_seeds': list(seeds), 'evaluation_resets': reports[0]['count'],
              'success': paired_success_statistics(reports, seeds), 'training': training,
              'uncertainty': 'sample SD across training seeds; paired crossed seed/episode percentile bootstrap, 2000 resamples; pilot only',
              'source_hashes': hashes, 'metrics': {}}
    for method in METHODS:
        selected = [r for r in reports if r['method'] == method]
        result['metrics'][method] = {metric: [r[metric] for r in selected] for metric in (
            'position_rmse_m', 'invalid_rate', 'nonfinite_rate', 'mean_steps', 'timeout_rate',
            'saturation_fraction', 'action_difference_mse', 'simulator_steps')}
    output.mkdir(parents=True)
    atomic_json(output / 'summary.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method in METHODS:
        for seed_index, curve in enumerate(curves[method]):
            values = [r['rollout']['success_rate'] for r in curve]
            axes[0].plot([r['step'] for r in curve], values, alpha=.5, label=method if seed_index == 0 else None)
            axes[1].plot([r['wall_seconds'] for r in curve], values, alpha=.5)
        position = list(METHODS).index(method)
        stats = result['success'][method]
        axes[2].bar(position, stats['mean'], alpha=.65)
        axes[2].scatter([position] * len(seeds), stats['per_seed'], c='black', s=18)
    axes[0].set(xlabel='Downstream updates', ylabel='Validation task success', ylim=(0, 1))
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Wall seconds (includes validation)', ylabel='Validation task success', ylim=(0, 1))
    axes[2].set(xticks=range(3), xticklabels=METHODS, ylabel='Held-out task success', ylim=(0, 1))
    axes[2].tick_params(axis='x', labelsize=8)
    fig.suptitle('P3: 10 demonstrations, H10 / stride10, 3 seeds')
    fig.tight_layout()
    fig.savefig(output / 'pilot.png', dpi=170)
    fig.savefig(output / 'pilot.svg')
    plt.close(fig)
    return result
