import json

import pytest


def test_stage_order_and_scientific_blocking():
    from experiments.transfer_followup.queue import job_grid, dispatchable
    jobs = {j['name']: {**j, 'state': 'queued'} for j in job_grid()}
    assert len(jobs) == 18
    assert all(jobs[n]['kind'] in ('oracle', 'gate') for n in dispatchable(jobs, False))
    for j in jobs.values():
        if j['kind'] in ('oracle', 'gate'):
            j['state'] = 'complete'
            j['passed'] = j['seed'] != 1
    assert dispatchable(jobs, False) == []
    assert len(dispatchable(jobs, True)) == 6
    for j in jobs.values():
        if j['kind'] == 'train' and j['arm'].endswith('joint'):
            j['state'] = 'complete'
    pending = dispatchable(jobs, True)
    assert len(pending) == 4
    assert jobs['reference_bc_s1']['state'] == 'blocked_gate'
    assert jobs['reference_forward_s1']['state'] == 'blocked_gate'
    jobs['oracle_s0']['state'] = 'failed'
    assert dispatchable(jobs, True) == []


def test_supervisor_guard_and_capacity_failure(tmp_path):
    from experiments.transfer_followup.queue import supervisor_guard, capacity_ready
    with supervisor_guard(tmp_path):
        with pytest.raises(BlockingIOError):
            with supervisor_guard(tmp_path):
                pass
    (tmp_path / 'status.json').write_text('{}')
    with pytest.raises(FileExistsError):
        with supervisor_guard(tmp_path):
            pass
    cap = tmp_path / 'capacity'
    cap.mkdir()
    (cap / 'status.json').write_text(json.dumps({'state': 'failed'}))
    with pytest.raises(ValueError, match='capacity'):
        capacity_ready(cap)


def test_paired_statistics_reject_different_test_resets():
    from experiments.transfer_followup.reporting import paired_statistics
    reports = {m: [dict(seed=s, episodes=[dict(reset_seed=i, success=(i + s) % 2 == 0) for i in range(4)])
                   for s in range(3)] for m in ('scratch_joint', 'pretrained_joint')}
    result = paired_statistics(reports)
    assert result['pretrained_joint']['difference_ci95'] == [0., 0.]
    reports['pretrained_joint'][0]['episodes'][0]['reset_seed'] = 999
    with pytest.raises(ValueError, match='paired'):
        paired_statistics(reports)


def test_prior_checkpoint_identity_cannot_be_reblessed(tmp_path):
    from experiments.transfer_followup.queue import validate_inputs
    from physical_prior.validation import sha256_file
    p3, p2 = tmp_path / 'p3', tmp_path / 'p2'
    (p3 / 'aggregate').mkdir(parents=True)
    (p3 / 'data').mkdir()
    (p3 / 'data/manifest.json').write_text('{}')
    fingerprint = sha256_file(p3 / 'data/manifest.json')
    assets = {str(p3 / 'data/manifest.json'): fingerprint}
    summaries = {}
    for seed in range(3):
        (p2 / f'd5_seed{seed}').mkdir(parents=True)
        for role, folder in [('inverse', 'chunks_d5'), ('forward', 'dynamics')]:
            cp = p2 / f'd5_seed{seed}/best_{role}.pt'
            cp.write_text('original')
            assets[str(cp)] = sha256_file(cp)
            path = p2 / f'{folder}_seed{seed}/summary.json'
            path.parent.mkdir()
            path.write_text(json.dumps({'checkpoint_hash': sha256_file(cp)}))
            summaries[str(path)] = sha256_file(path)
    (p3 / 'launch.json').write_text(json.dumps({'assets': assets, 'data_fingerprint': fingerprint}))
    (p3 / 'aggregate/summary.json').write_text(json.dumps({'source_hashes': {}, 'data_fingerprint': fingerprint}))
    (p2 / 'aggregate').mkdir()
    (p2 / 'aggregate/summary.json').write_text(json.dumps({'source_hashes': summaries}))
    validate_inputs(p3, p2)
    (p2 / 'd5_seed0/best_inverse.pt').write_text('substitution')
    with pytest.raises(ValueError, match='changed|mismatch'):
        validate_inputs(p3, p2)


def test_report_includes_oracle_and_failure_metrics():
    from experiments.transfer_followup.reporting import report_lines
    result = dict(comparisons={}, gates={'g': {'passed': False, 'improved_fraction': None}}, blocked={'r': {}},
                  heldout={'a': [{'seed': 0, 'success_rate': .5, 'invalid_rate': .2, 'timeout_rate': .3,
                                  'position_rmse_m': .01, 'count': 100}]},
                  oracles={'o': {'local': {'contact_object_movement': {'count': 3, 'success_rate': .4}},
                                  'continuous': {'feedback': {'count': 100, 'success_rate': .6}}}})
    text = '\n'.join(report_lines(result))
    assert 'Invalid' in text and 'Timeout' in text and 'RMSE' in text
    assert 'contact_object_movement' in text and 'feedback' in text and '|100|' in text


def test_complete_goal_aggregate_writes_bound_report_and_plots(tmp_path):
    import numpy as np
    import torch
    from experiments.transfer_followup.reporting import aggregate
    from physical_prior.validation import sha256_file
    jobs = {}
    (tmp_path / 'configs').mkdir()
    for seed in range(3):
        for arm in ('scratch_joint', 'pretrained_joint'):
            name = f'{arm}_s{seed}'
            p = tmp_path / name
            (p / 'test').mkdir(parents=True)
            config = dict(arm=arm, seed=seed)
            (tmp_path / 'configs' / f'{name}.json').write_text(json.dumps(config))
            (p / 'config.json').write_text(json.dumps(config))
            (p / 'provenance.json').write_text('{}')
            best = dict(config=config, step=0, training_complete=True, selected_for='followup_validation',
                        sampler_digest='same', provenance={'source_hashes': {}}, data_fingerprint='bank')
            torch.save(best, p / 'best.pt')
            torch.save({**best, 'selected_for': 'terminal_training_state'}, p / 'last.pt')
            episodes = [dict(reset_seed=i, success=(i % 2 == 0)) for i in range(100)]
            test = dict(seed=seed, split='test', count=100, episodes=episodes, selected_step=0,
                        checkpoint_hash=sha256_file(p / 'best.pt'), data_fingerprint='bank',
                        success_rate=.5, invalid_rate=0., timeout_rate=.5, position_rmse_m=.02)
            (p / 'test/summary.json').write_text(json.dumps(test))
            np.savez_compressed(p / 'test/trajectories.npz', lengths=np.full(100, 200))
            rows = [dict(step=step, training={'total': 1.}, validation={'total': 1., 'action': .1},
                         sampler_digest='same', rollout=dict(count=20, finite_error_count=20, position_rmse_m=.01, success_rate=.5))
                    for step in range(0, 20001, 500)]
            (p / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            summary = dict(arm=arm, seed=seed, training_complete=True, steps=20000, best_step=0,
                           source_hashes={}, data_fingerprint='bank', sampler_digest='same',
                           train_indices_hash='train', val_indices_hash='val', sampled_windows=5120000, online_simulator_steps=0,
                           artifacts={str(f.relative_to(p)): sha256_file(f) for f in p.rglob('*') if f.is_file()})
            (p / 'summary.json').write_text(json.dumps(summary))
            jobs[name] = dict(kind='train', state='complete', arm=arm, seed=seed, summary_hash=sha256_file(p / 'summary.json'))
    result = aggregate(tmp_path, jobs, {'assets': {}, 'source_hashes': {}})
    assert result['comparisons']['terminal_goal']['pretrained_joint']['difference'] == 0
    assert (tmp_path / 'aggregate/learning_curves.png').stat().st_size > 1000
    assert (tmp_path / 'aggregate/loss_curves.svg').stat().st_size > 1000
    assert 'Invalid' in (tmp_path / 'aggregate/report.md').read_text()
