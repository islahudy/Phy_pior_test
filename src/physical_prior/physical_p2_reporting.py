"""Explicit P2 pilot decisions and descriptive aggregates across training seeds."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.physical_reporting import seed_summary
from physical_prior.validation import sha256_file


def execution_gate(metrics, strata):
    failed, sparse = [], []
    if metrics.get('natural_all', metrics['all']).get('success_rate', 0) < .8:
        failed.append('overall success <80%')
    for name in strata:
        metric = metrics.get(name, {})
        if not metric.get('sufficient', False):
            sparse.append(name)
        elif metric.get('success_rate', 0) < .7:
            failed.append(f'{name} success <70%')
    return {'status': 'fail' if failed else 'incomplete' if sparse else 'pass',
            'failed': failed, 'insufficient_strata': sparse}


def validate_execution_pair(chunk, oracle, bank_hash, dim, seed):
    if oracle.get('bank_hash') != bank_hash:
        raise ValueError('expert bank hash mismatch')
    if (chunk.get('split') != 'val' or not oracle.get('oracle')
            or chunk['checkpoint_hash'] != oracle['checkpoint_hash']
            or chunk['data_fingerprint'] != oracle['data_fingerprint']
            or any(r.get('horizon') != 10 or r.get('effect_dim') != dim or r.get('training_seed') != seed
                   for r in (chunk, oracle))):
        raise ValueError('controller, seed, data or H10 interface mismatch')


def aggregate_p2(root, output_dir, seeds=(0, 1, 2)):
    root, output = Path(root), Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    def read(name):
        path = root / name / 'summary.json'
        source_hashes[str(path)] = sha256_file(path)
        return json.loads(path.read_text())
    source_hashes = {}
    report = {'seeds': list(seeds), 'aggregation': 'mean and sample std over training seeds; not confidence intervals',
              'variants': {}, 'g1': {}, 'scope': 'validation and independent L1 oracle diagnostics only'}
    report['expert'] = read('expert_bank')
    bank_hash = sha256_file(root / 'expert_bank/summary.json')
    for seed in seeds:
        dynamics = read(f'dynamics_seed{seed}')
        interventions = read(f'interventions_seed{seed}')
        if (dynamics['checkpoint_hash'] != interventions['checkpoint_hash']
                or dynamics['action_agnostic_hash'] != interventions['reference_hash']
                or dynamics['data_fingerprint'] != interventions['data_fingerprint']
                or dynamics['training_seed'] != seed or interventions['training_seed'] != seed):
            raise ValueError('G1 checkpoint/reference/data mismatch')
        tests = {}
        sparse = []
        for horizon in (1, 10):
            metrics = dynamics['metrics'][str(horizon)]
            if metrics['model']['contact']['count'] < 50 or metrics['model']['contact']['episode_groups'] < 10:
                sparse.append(f'h{horizon}_contact')
            error = metrics['model']['contact']['object_standardized_rmse']
            tests[f'h{horizon}_vs_agnostic'] = error <= .9 * metrics['action_agnostic']['contact']['object_standardized_rmse']
            tests[f'h{horizon}_vs_persistence'] = error <= .9 * metrics['persistence']['contact']['object_standardized_rmse']
            inter = interventions['metrics'][str(horizon)]
            tests[f'h{horizon}_intervention'] = inter['model']['pairwise_response_rmse'] < inter['action_agnostic']['pairwise_response_rmse']
            tests[f'h{horizon}_valid_interventions'] = inter['invalid_branches'] == inter['incomplete_branches'] == 0
            tests[f'h{horizon}_finite_predictions'] = metrics['model']['contact']['nonfinite_count'] == inter['model']['nonfinite_count'] == 0
        report['g1'][str(seed)] = {'status': 'fail' if not all(tests.values()) else 'incomplete' if sparse else 'pass',
                                  'insufficient_strata': sparse, 'checks': tests,
                                  'interventions': interventions['metrics']}
    for dim in (3, 5):
        chunks = [read(f'chunks_d{dim}_seed{s}') for s in seeds]
        expert = [read(f'expert_d{dim}_seed{s}') for s in seeds]
        gates = {}
        for seed, chunk, oracle in zip(seeds, chunks, expert):
            validate_execution_pair(chunk, oracle, bank_hash, dim, seed)
            replay = min(chunk['metrics']['replay']['all']['success_rate'], oracle['metrics']['replay']['all']['success_rate'])
            gates[str(seed)] = {'g0': {'status': 'pass' if replay >= .95 else 'fail', 'minimum_replay_success': replay},
                'g2': execution_gate(chunk['metrics']['inverse'], ('contact', 'approach', 'reposition')),
                'g3': execution_gate(oracle['metrics']['inverse'], ('contact_object_movement', 'reposition'))}
            if report['expert']['task_success_rate'] < .95:
                gates[str(seed)]['g3'] = {'status': 'incomplete', 'reason': 'independent expert success below95%'}
        aggregated = {'gates': gates, 'chunks': {}, 'expert': {}, 'continuous': {}}
        aggregated['natural_validation_success'] = seed_summary([r['metrics']['inverse']['natural_all']['success_rate'] for r in chunks])
        for suite, results in (('chunks', chunks), ('expert', expert)):
            for stratum in ('all', 'contact', 'approach', 'reposition', 'object_movement', 'contact_object_movement', 'eef_only_movement'):
                aggregated[suite][stratum] = {}
                for method in ('inverse', 'zero', 'replay'):
                    rows = [result['metrics'][method][stratum] for result in results]
                    values = {'count': rows[0]['count'], 'groups': rows[0]['groups']}
                    for metric in ('success_rate', 'object_position_rmse_m', 'object_angle_mae_deg', 'eef_position_rmse_m',
                                   'object_standardized_rmse', 'effect_standardized_rmse', 'invalid_rate', 'saturation_rate'):
                        if all(metric in row for row in rows):
                            values[metric] = seed_summary([row[metric] for row in rows])
                    aggregated[suite][stratum][method] = values
        for metric in ('task_success_rate', 'object_goal_rmse_m', 'invalid_rate'):
            aggregated['continuous'][metric] = seed_summary([result['continuous'][metric] for result in expert])
        report['variants'][str(dim)] = aggregated
    output.mkdir(parents=True, exist_ok=False)
    report['source_hashes'] = source_hashes
    atomic_json(output / 'summary.json', report)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, (suite, stratum, metric, title) in zip(axes, [
        ('chunks', 'contact', 'object_position_rmse_m', 'Task-free contact: object RMSE (mm)'),
        ('expert', 'contact_object_movement', 'object_position_rmse_m', 'Expert moving contact: object RMSE (mm)'),
        ('expert', 'reposition', 'eef_position_rmse_m', 'Expert reposition: EEF RMSE (mm)')]):
        for offset, dim in enumerate((3, 5)):
            for j, method in enumerate(('inverse', 'zero')):
                value = report['variants'][str(dim)][suite][stratum][method].get(metric)
                if value:
                    axis.bar(offset * 3 + j, value['mean'] * 1000, yerr=value['std'] * 1000,
                             color='#3178b8' if method == 'inverse' else '#b9bec5', capsize=4)
        axis.set_xticks([.5, 3.5], ['3D', '5D'])
        axis.set_title(title, fontsize=10)
        axis.grid(axis='y', alpha=.2)
    fig.suptitle('P2: blue inverse, grey zero action; error bars are training-seed SD')
    fig.tight_layout()
    fig.savefig(output / 'pilot.png', dpi=180)
    fig.savefig(output / 'pilot.svg')
    plt.close(fig)
    # Paired success/failure trajectories remain useful even when all controller gates fail.
    samples = np.load(root / 'expert_d5_seed0/trajectories.npz')
    reference = np.load(root / 'expert_bank/trajectories.npz')
    errors = np.linalg.norm(samples['continuous_states'][:, -1, 10:12] - samples['goals'], axis=1)
    order = np.argsort(errors)
    selected = [*order[:3], *order[-3:]]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, index in zip(axes.flat, selected):
        for trajectory, label, color in ((reference['states'][index], 'expert', 'black'),
                                         (samples['continuous_states'][index], 'inverse', '#cc3939')):
            axis.plot(trajectory[:, 10] * 1000, trajectory[:, 11] * 1000, color=color, label=label)
            axis.plot(trajectory[:, 6] * 1000, trajectory[:, 7] * 1000, '--', color=color, alpha=.5)
        axis.scatter(*samples['goals'][index] * 1000, marker='*', s=100, color='green')
        axis.set_title(f'Episode {index}: final error {errors[index] * 1000:.1f} mm')
        axis.set_aspect('equal', adjustable='datalim')
        axis.set_xlabel('world x (mm)')
        axis.set_ylabel('world y (mm)')
    axes[0, 0].legend()
    fig.suptitle('5D seed0 continuous oracle commands: best3 / worst3; solid object, dashed EEF')
    fig.tight_layout()
    fig.savefig(output / 'rollouts.png', dpi=180)
    plt.close(fig)
    return report
