"""Small, explicit aggregation of paired P1 validation runs across training seeds."""
import json
import os
from pathlib import Path

import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.validation import sha256_file


def seed_summary(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('finite nonempty seed values required')
    return {'mean': float(values.mean()), 'std': float(values.std(ddof=1)) if len(values) > 1 else 0.,
            'n_seeds': len(values)}


def aggregate_results(root, output, seeds=(0, 1, 2)):
    root, output = Path(root), Path(output)
    sources, hashes = {}, {}
    for kind in ('dynamics', 'inverse'):
        sources[kind] = []
        for seed in seeds:
            path = root / f'{kind}_seed{seed}/summary.json'
            sources[kind].append(json.loads(path.read_text()))
            hashes[str(path)] = sha256_file(path)
    report = {'training_seeds': list(seeds), 'source_hashes': hashes,
              'scope': 'validation pilot; mean and sample std across training seeds, not confidence intervals',
              'dynamics': {}, 'inverse': {}}
    metric_names = ('object_position_rmse_m', 'object_angle_mae_deg', 'eef_position_rmse_m',
                    'object_standardized_rmse', 'effect_standardized_rmse', 'success_rate', 'contact_f1', 'action_mse')
    for kind, reports in sources.items():
        horizons = reports[0]['metrics'].keys() if kind == 'dynamics' else ['1']
        for horizon in horizons:
            metrics = [r['metrics'][horizon] if kind == 'dynamics' else r['metrics'] for r in reports]
            target = report[kind].setdefault(horizon, {})
            for method, strata in metrics[0].items():
                target[method] = {}
                for stratum in strata:
                    rows = [m[method][stratum] for m in metrics]
                    entry = {'counts_by_seed': [r['count'] for r in rows],
                             'episode_groups_by_seed': [r['episode_groups'] for r in rows]}
                    for key in metric_names:
                        if all(key in r for r in rows):
                            entry[key] = seed_summary([r[key] for r in rows])
                    target[method][stratum] = entry
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'summary.json', report)
    os.environ.setdefault('MPLCONFIGDIR', str(root / 'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for seed in seeds:
        rows = [json.loads(s) for s in (root / f'seed{seed}/metrics.jsonl').read_text().splitlines()]
        for axis, name in zip(axes[0], ('forward', 'inverse')):
            axis.plot([r['step'] for r in rows], [r['validation'][name] for r in rows], label=f'seed {seed}')
            axis.set(title=f'{name.capitalize()} validation loss', xlabel='Optimizer updates', ylabel='Loss')
            axis.set_yscale('log')
            axis.legend()
    methods = ['model', 'action_agnostic', 'persistence']
    values = [report['dynamics']['1'][m]['contact']['object_position_rmse_m'] for m in methods]
    axes[1, 0].bar(methods, [v['mean'] * 1000 for v in values], yerr=[v['std'] * 1000 for v in values], capsize=4)
    axes[1, 0].set(title='Forward: contact windows, H=1', ylabel='Object position RMSE (mm)')
    methods = ['inverse', 'zero', 'replay']
    values = [report['inverse']['1'][m]['contact']['effect_standardized_rmse'] for m in methods]
    axes[1, 1].bar(methods, [v['mean'] for v in values], yerr=[v['std'] for v in values], capsize=4)
    axes[1, 1].set(title='Inverse: oracle contact windows, H=1', ylabel='5D standardized effect RMSE')
    fig.suptitle('Independent direct-concat P1 — validation only; bars: seed mean ± sample std')
    fig.tight_layout()
    fig.savefig(output / 'pilot.png', dpi=160)
    fig.savefig(output / 'pilot.svg')
    plt.close(fig)
    # Preserve representative real simulator transitions, showing signed commanded effects.
    with np.load(root / 'inverse_seed0/transitions.npz', allow_pickle=False) as traces:
        effects = traces['desired_effect']
        state, target = traces['state'], traces['inverse_state']
        achieved = target[:, 10:12] - state[:, 10:12]
        chosen = np.argsort(np.linalg.norm(achieved - effects[:, :2], axis=1))[-6:]
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for axis, index in zip(axes.flat, chosen):
            for vector, color, label in ((effects[index, :2], 'black', 'requested'),
                                         (achieved[index], 'tab:red', 'inverse executed')):
                axis.quiver(0, 0, vector[0]*1000, vector[1]*1000, angles='xy', scale_units='xy', scale=1, color=color, label=label)
            limit = max(float(np.max(np.abs(np.r_[effects[index, :2], achieved[index]]))) * 1200, .5)
            axis.set(xlim=(-limit, limit), ylim=(-limit, limit), title=f'Window {int(index)}', xlabel='dx (mm)', ylabel='dy (mm)')
            axis.set_aspect('equal')
            axis.grid(alpha=.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle('Six largest inverse object-position errors — seed 0 paired simulator windows')
        fig.tight_layout()
        fig.savefig(output / 'failure_effects.png', dpi=160)
        plt.close(fig)
    return report
