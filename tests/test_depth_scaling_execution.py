import importlib
import json

import pytest


def mod(name):
    try:return importlib.import_module('experiments.depth_scaling.'+name)
    except ModuleNotFoundError:pytest.fail('sealed evaluation/queue missing')


def test_grid_is_270_unique_configs_and_budgets_scale():
    q=mod('queue');jobs=q.job_grid()
    assert len(jobs)==len({j['name'] for j in jobs})==270
    assert {j['train_count'] for j in jobs}=={1024,8192,65536}
    from experiments.depth_scaling.training import resolve_config
    for n,budget,interval in [(1024,20000,100),(8192,20000,100),(65536,51200,256)]:
        c=resolve_config({'train_count':n,'dataset':'/tmp/pool','group':'S0','depth':1,'seed':0})
        assert (c['max_steps'],c['evaluation_interval'])==(budget,interval)


def test_register_rejects_duplicate_and_source_drift(tmp_path):
    q=mod('queue');root=tmp_path/'experiment';launch=q.register(root)
    assert len(launch['jobs'])==270
    q.verify_launch(launch)
    with pytest.raises(FileExistsError):q.register(root)
    key=next(iter(launch['assets']));launch['assets'][key]='bad'
    with pytest.raises(ValueError,match='hash'):q.verify_launch(launch)


def test_no_test_release_until_whole_grid_complete(tmp_path):
    q=mod('queue');e=mod('evaluation');root=tmp_path/'run';launch=q.register(root)
    jobs={j['name']:{**j,'state':'queued'} for j in launch['jobs']}
    with pytest.raises(ValueError,match='complete'):e.freeze_selection(root,jobs,launch)
    assert not (root/'selection_manifest.json').exists()
    with pytest.raises(ValueError,match='selection'):e.evaluate_selected(root,launch['jobs'][0]['name'],'cpu')


def test_failed_job_stops_dispatch_and_selection_tampering_is_detected(tmp_path):
    q=mod('queue');e=mod('evaluation')
    assert q.pending_jobs({'a':{'state':'failed'},'b':{'state':'queued'}})==[]
    root=tmp_path/'run';root.mkdir()
    selection=root/'selection_manifest.json';selection.write_text('{}')
    from experiments.depth_scaling.data import digest
    (root/'selection_release.json').write_text(json.dumps({'selection_hash':digest(selection)}))
    selection.write_text('{"tampered":true}')
    with pytest.raises(ValueError,match='hash'):e.verify_selection(root)


def test_aggregate_does_not_publish_partial_results(tmp_path):
    with pytest.raises(ValueError,match='incomplete'):mod('reporting').aggregate(tmp_path)


def test_gpu_reservation_skips_held_lock_and_keeps_physical_uuid(monkeypatch):
    q=mod('queue');held=object();attempts=[]
    def acquire(index):
        attempts.append(index)
        return None if index==0 else held
    monkeypatch.setattr(q,'acquire_gpu',acquire)
    rows='0, GPU-first, 48000, 0\n3, GPU-second, 47000, 0\n4, GPU-third, 46000, 0'
    reservations=list(q.reserve_gpu_jobs(['only_pending_job'],rows,'',set(),1))
    assert reservations==[('only_pending_job',3,'GPU-second',held)]
    assert attempts==[0,3]


def test_gpu_worker_uses_uuid_not_enumeration_index():
    q=mod('queue')
    env=q.worker_environment('GPU-selected-physical-card')
    assert env['CUDA_VISIBLE_DEVICES']=='GPU-selected-physical-card'
    with pytest.raises(ValueError,match='UUID'):q.worker_environment('3')
