from copy import deepcopy
import json

import torch

import pytest


def reports():
    result = []
    for method in ('B0-direct', 'A-frozen-direct', 'B6-direct'):
        for seed in (0, 1, 2):
            result.append({'method': method, 'training_seed': seed, 'split': 'test', 'data_fingerprint': 'same',
                           'protocol': 'same', 'count': 2, 'success_rate': .5,
                           'episodes': [{'reset_seed': 100, 'success': True}, {'reset_seed': 200, 'success': False}]})
    return result


def test_paired_bootstrap_keeps_identical_policy_difference_zero():
    from physical_prior.task_reporting import paired_success_statistics
    summary = paired_success_statistics(reports())
    assert summary['B0-direct']['mean'] == .5
    assert summary['A-frozen-direct']['difference_vs_B0_ci95'] == [0., 0.]
    assert summary['B6-direct']['difference_vs_B0_mean'] == 0


def test_aggregate_rejects_missing_mixed_or_unpaired_results():
    from physical_prior.task_reporting import paired_success_statistics
    rows = reports()
    with pytest.raises(ValueError, match='complete'):
        paired_success_statistics(rows[:-1])
    rows[0]['data_fingerprint'] = 'other'
    with pytest.raises(ValueError, match='paired'):
        paired_success_statistics(rows)
    rows = reports()
    rows[0]['episodes'][0]['reset_seed'] = 500
    with pytest.raises(ValueError, match='paired'):
        paired_success_statistics(rows)


def write_run(root):
    from physical_prior.collection import atomic_json
    from physical_prior.validation import sha256_file
    root.mkdir()
    (root / 'test').mkdir()
    config = {'method': 'B0-direct', 'seed': 0, 'max_steps': 20000, 'validation_interval': 500}
    source = {'source_hashes': {'module.py': 'fixed'}}
    saved = {'config': config, 'step': 500, 'selected_for': 'task_validation', 'training_complete': True,
             'data_fingerprint': 'data', 'provenance': source, 'inverse_checkpoint_hash': None}
    torch.save(saved, root / 'best.pt')
    atomic_json(root / 'config.json', config)
    curves = [{'method': 'B0-direct', 'training_seed': 0, 'step': step,
               'rollout': {'data_fingerprint': 'data', 'count': 20}} for step in range(0, 20001, 500)]
    (root / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in curves))
    (root / 'test/trajectories.npz').write_bytes(b'bound rollout artifact')
    report = {'method': 'B0-direct', 'training_seed': 0, 'selected_step': 500, 'count': 100,
              'checkpoint_hash': sha256_file(root / 'best.pt'), 'data_fingerprint': 'data',
              'trajectories_hash': sha256_file(root / 'test/trajectories.npz'), 'evaluation_provenance': source}
    atomic_json(root / 'test/summary.json', report)
    summary = {'method': 'B0-direct', 'seed': 0, 'best_step': 500, 'steps': 20000, 'training_complete': True,
               'data_fingerprint': 'data', 'checkpoint_hash': sha256_file(root / 'best.pt'),
               'config_hash': sha256_file(root / 'config.json'), 'metrics_hash': sha256_file(root / 'metrics.jsonl'),
               'train_trajectories': 10, 'validation_trajectories': 20}
    atomic_json(root / 'summary.json', summary)
    return root


def test_run_binding_rejects_swapped_incomplete_or_changed_assets(tmp_path):
    from physical_prior.task_reporting import validate_run_artifacts
    from physical_prior.collection import atomic_json
    run = write_run(tmp_path / 'valid')
    validate_run_artifacts(run, 'B0-direct', 0)
    with pytest.raises(ValueError, match='identity'):
        validate_run_artifacts(run, 'B6-direct', 0)
    with pytest.raises(ValueError, match='source'):
        validate_run_artifacts(run, 'B0-direct', 0, expected_sources={'module.py': 'changed'})
    summary = json.loads((run / 'summary.json').read_text())
    atomic_json(run / 'summary.json', {**summary, 'train_trajectories': 1})
    with pytest.raises(ValueError, match='formal'):
        validate_run_artifacts(run, 'B0-direct', 0)
    atomic_json(run / 'summary.json', summary)
    (run / 'test/trajectories.npz').unlink()
    with pytest.raises(ValueError, match='artifact'):
        validate_run_artifacts(run, 'B0-direct', 0)


def test_pinned_assets_detect_mutation(tmp_path):
    from physical_prior.task_reporting import verify_assets
    from physical_prior.validation import sha256_file
    path = tmp_path / 'config.json'
    path.write_text('initial')
    manifest = {str(path): sha256_file(path)}
    verify_assets(manifest)
    path.write_text('changed')
    with pytest.raises(ValueError, match='asset'):
        verify_assets(manifest)
