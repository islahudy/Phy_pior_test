import json
from pathlib import Path

import pytest


def test_supervisor_exclusive_and_terminal_status_not_reset(tmp_path):
    from experiments.inverse_capacity.queue import supervisor_guard
    with supervisor_guard(tmp_path):
        with pytest.raises((BlockingIOError, FileExistsError)):
            with supervisor_guard(tmp_path):
                pytest.fail('duplicate supervisor acquired lock')
    (tmp_path/'status.json').write_text('{"state":"failed"}')
    with pytest.raises(FileExistsError):
        with supervisor_guard(tmp_path):
            pytest.fail('terminal state reset')
    assert json.loads((tmp_path/'status.json').read_text())['state']=='failed'


def test_queue_rejects_source_inventory_additions(monkeypatch):
    from experiments.inverse_capacity.queue import verify_queue_assets
    monkeypatch.setattr('experiments.inverse_capacity.queue.capacity_sources',lambda:{'extra.py':'new'})
    with pytest.raises(ValueError,match='inventory'):
        verify_queue_assets({'assets':{},'source_hashes':{}})


def test_gpu_selection_and_seed_zero_barrier():
    from experiments.inverse_capacity.queue import eligible_gpus, pending_jobs, record_exit
    from experiments.inverse_capacity.model import experiment_grid
    assert eligible_gpus('0, 8000, 0\n1, 2000, 0\n2, 10000, 50\n3, 16000, 5', {3}) == [0]
    jobs = {j['name']:{**j,'state':'queued'} for j in experiment_grid()}
    assert len(pending_jobs(jobs)) == 18
    first = next(iter(jobs))
    jobs[first]['state'] = 'running'
    record_exit(jobs,first,1)
    assert jobs[first]['state'] == 'failed'
    assert pending_jobs(jobs) == []
    for j in jobs.values():
        if j['seed'] == 0:
            j['state'] = 'complete'
    assert len(pending_jobs(jobs)) == 36


def test_prerequisite_waits_and_rejects_failed_or_dead_p3(tmp_path, monkeypatch):
    from experiments.inverse_capacity.queue import prerequisite
    from physical_prior.validation import sha256_file
    p3=tmp_path/'p3'
    p3.mkdir()
    (p3/'launch.json').write_text('{}')
    identity=sha256_file(p3/'launch.json')
    (p3/'status.json').write_text(json.dumps({'state':'running','pid':123}))
    monkeypatch.setattr('experiments.inverse_capacity.queue.process_alive',lambda pid:True)
    assert prerequisite(p3,identity)['state'] == 'waiting_p3'
    monkeypatch.setattr('experiments.inverse_capacity.queue.process_alive',lambda pid:False)
    assert prerequisite(p3,identity)['state'] == 'blocked'
    (p3/'status.json').write_text(json.dumps({'state':'failed','pid':123}))
    assert prerequisite(p3,identity)['state'] == 'blocked'
    (p3/'status.json').write_text(json.dumps({'state':'complete','jobs':{}}))
    assert prerequisite(p3,identity)['state'] == 'blocked'
    (p3/'launch.json').write_text('{"changed":true}')
    assert prerequisite(p3,identity)['state'] == 'blocked'


def test_report_rejects_missing_grid_and_changed_assets(tmp_path):
    from experiments.inverse_capacity.reporting import aggregate_capacity
    from physical_prior.task_reporting import verify_assets
    from physical_prior.validation import sha256_file
    path=tmp_path/'source.py'
    path.write_text('original')
    assets={str(path):sha256_file(path)}
    path.write_text('modified')
    with pytest.raises(ValueError,match='asset'):
        verify_assets(assets)
    with pytest.raises(ValueError,match='complete'):
        aggregate_capacity(tmp_path,tmp_path/'aggregate')


def test_prerequisite_accepts_complete_hash_bound_p3(tmp_path):
    import torch
    from test_task_reporting import write_run
    from experiments.inverse_capacity.queue import prerequisite
    from physical_prior.collection import atomic_json
    from physical_prior.validation import sha256_file
    p3=tmp_path/'p3'
    p3.mkdir()
    jobs={}
    artifacts={}
    for method in ('B0-direct','A-frozen-direct','B6-direct'):
        for seed in (0,1,2):
            name=f'{method}_seed{seed}'
            run=write_run(p3/name)
            config=json.loads((run/'config.json').read_text())|{'method':method,'seed':seed}
            atomic_json(run/'config.json',config)
            saved=torch.load(run/'best.pt',weights_only=False)
            saved['config']=config
            torch.save(saved,run/'best.pt')
            curves=[json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines()]
            for row in curves:
                row.update(method=method,training_seed=seed)
            (run/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in curves))
            summary=json.loads((run/'summary.json').read_text())
            summary.update(method=method,seed=seed,checkpoint_hash=sha256_file(run/'best.pt'),
                           config_hash=sha256_file(run/'config.json'),metrics_hash=sha256_file(run/'metrics.jsonl'))
            atomic_json(run/'summary.json',summary)
            report=json.loads((run/'test/summary.json').read_text())
            report.update(method=method,training_seed=seed,checkpoint_hash=sha256_file(run/'best.pt'))
            atomic_json(run/'test/summary.json',report)
            jobs[name]={'state':'complete'}
            for filename in ('best.pt','summary.json','test/summary.json','test/trajectories.npz','metrics.jsonl','config.json'):
                artifacts[str(run/filename)]=sha256_file(run/filename)
    atomic_json(p3/'launch.json',{'assets':{},'source_hashes':{'module.py':'fixed'},'data_fingerprint':'data'})
    atomic_json(p3/'status.json',{'state':'complete','jobs':jobs})
    (p3/'aggregate').mkdir()
    aggregate={'data_fingerprint':'data','source_hashes':artifacts,'training_seeds':[0,1,2],
               'evaluation_resets':100,'success':{m:{} for m in ('B0-direct','A-frozen-direct','B6-direct')}}
    atomic_json(p3/'aggregate/summary.json',aggregate)
    for name in ('pilot.png','pilot.svg'):
        (p3/'aggregate'/name).write_bytes(b'plot fixture')
    result=prerequisite(p3,sha256_file(p3/'launch.json'))
    assert result['state']=='ready'
    partial={**aggregate,'source_hashes':dict(list(artifacts.items())[:1])}
    atomic_json(p3/'aggregate/summary.json',partial)
    assert prerequisite(p3,sha256_file(p3/'launch.json'))['state']=='blocked'
    atomic_json(p3/'aggregate/summary.json',aggregate)
    (p3/'B0-direct_seed0/test/trajectories.npz').write_bytes(b'changed')
    assert prerequisite(p3,sha256_file(p3/'launch.json'))['state']=='blocked'


def test_full_capacity_report_produces_curves(tmp_path):
    import hashlib
    import os
    import numpy as np
    import torch
    from experiments.inverse_capacity.reporting import aggregate_capacity
    from experiments.inverse_capacity.model import experiment_grid, parameter_count
    from experiments.inverse_capacity.diagnostics import representative
    from physical_prior.collection import atomic_json
    from physical_prior.validation import sha256_file
    root=tmp_path/'capacity'
    root.mkdir()
    (root/'configs').mkdir()
    source={'test_source':'fixed'}
    atomic_json(root/'launch.json',{'assets':{},'source_hashes':source})
    metric={'mse':.1,'rmse':.1**.5,'mae':.2,'rmse_rad_s':1.5*.1**.5}
    indices_hashes={}
    for split,count in [('train',72149),('val',7925)]:
        indices=np.column_stack((np.zeros(count,dtype=np.int64),np.arange(count)))
        indices_hashes[split]=hashlib.sha256(indices.tobytes()).hexdigest()
        np.savez_compressed(root/f'{split}.npz',window_mse=np.full(count,.1),groups=np.full(count,'group'),indices=indices)
    for job in experiment_grid():
        run=root/job['name'];run.mkdir()
        config={**{k:v for k,v in job.items() if k!='name'},'max_steps':20000,'validation_interval':500}
        atomic_json(root/'configs'/f"{job['name']}.json",config)
        curves=[{'step':s,'validation_mse':.1,'train_curve_mse':.05,'wall_seconds':float(s),
                 'sampling_sha256':str(job['seed'])} for s in range(0,20001,500)]
        (run/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in curves))
        for role,step in [('best',0),('last',20000)]:
            torch.save({'config':config,'step':step,'selected_for':'inverse_validation',
                        'sampling_sha256':str(job['seed']),'data_fingerprint':'same','indices_hashes':indices_hashes},run/f'{role}.pt')
            for split in ('train','val'):
                os.link(root/f'{split}.npz',run/f'{role}_{split}_errors.npz')
        atomic_json(run/'config.json',config)
        atomic_json(run/'provenance.json',{'source_hashes':source})
        if representative(job):
            (run/'diagnostic').mkdir()
            (run/'diagnostic/trajectories.npz').write_bytes(b'paired traces fixture')
            atomic_json(run/'diagnostic/summary.json',{'checkpoint_hash':sha256_file(run/'best.pt'),
                'trajectories_hash':sha256_file(run/'diagnostic/trajectories.npz'),'data_fingerprint':'same',
                'indices_hash':'paired','replay_gate':{'passed':True},'source_hashes':source})
        result={'config':config,'complete':True,'steps':20000,'selected_step':0,
                'parameters':parameter_count(job['condition'],job['width'],job['depth']),
                'artifact_hashes':{p.name:sha256_file(p) for p in run.iterdir() if p.is_file()},
                'data_fingerprint':'same','source_hashes':source,'indices_hashes':indices_hashes,
                'train_windows':72149,'validation_windows':7925,'curve_train_indices_hash':'sample',
                'sampling_sha256':str(job['seed']),'training_seconds':1.,'wall_seconds':2.,'peak_cuda_bytes':100,
                **{r:{s:{'all':metric} for s in ('train','val')} for r in ('best','last')}}
        atomic_json(run/'summary.json',result)
    groups=aggregate_capacity(root,root/'aggregate')
    assert len(groups)==18
    for name in ('capacity_error.png','capacity_error.svg','learning_curves.png','runs.csv','report.md','summary.json'):
        assert (root/'aggregate'/name).stat().st_size>100
    first=root/experiment_grid()[0]['name']/'summary.json'
    changed=json.loads(first.read_text())
    changed['artifact_hashes']={}
    atomic_json(first,changed)
    with pytest.raises(ValueError,match='artifact'):
        aggregate_capacity(root,root/'should_reject')
