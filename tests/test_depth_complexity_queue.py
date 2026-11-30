import importlib

import pytest


def queue():
    try:return importlib.import_module('experiments.depth_complexity.queue')
    except ModuleNotFoundError:pytest.fail('depth queue implementation is missing')


def test_grid_and_busy_gpu_exclusion():
    q=queue(); jobs=q.job_grid()
    assert len(jobs)==90
    assert len({x['name'] for x in jobs})==90
    assert {x['depth'] for x in jobs}=={1,2,3,4,6,8}
    rows='0, GPU-a, 30000, 0\n1, GPU-b, 47000, 0\n2, GPU-c, 47000, 20\n3, GPU-d, 2000, 0'
    assert q.eligible_gpus(rows,'GPU-b, 1234',set())==[0]
    assert q.eligible_gpus(rows,'GPU-b, 1234',{0})==[]


def test_failed_worker_prevents_new_dispatch():
    q=queue()
    jobs={'one':{'state':'failed'},'two':{'state':'queued'}}
    assert q.pending_jobs(jobs)==[]
    jobs['one']['state']='complete'
    assert q.pending_jobs(jobs)==['two']


def test_registration_exclusive_and_source_drift(tmp_path):
    q=queue(); root=tmp_path/'experiment'
    launch=q.register(root)
    assert len(launch['jobs'])==90
    q.verify_launch(launch)
    with pytest.raises(FileExistsError):q.register(root)
    key=next(iter(launch['assets']))
    launch['assets'][key]='wrong'
    with pytest.raises(ValueError,match='hash'):q.verify_launch(launch)


def test_known_legacy_queue_must_finish_before_gpu_dispatch(tmp_path):
    import json
    import os
    q=queue(); path=tmp_path/'legacy'; path.mkdir()
    status={'state':'running','pid':os.getpid(),'jobs':{'job':{'state':'running','pid':os.getpid()}}}
    (path/'status.json').write_text(json.dumps(status))
    assert not q.legacy_quiescent([str(path)])
    status.update(state='complete',jobs={'job':{'state':'complete'}})
    (path/'status.json').write_text(json.dumps(status))
    assert q.legacy_quiescent([str(path)])


def test_lightweight_cuda_context_does_not_starve_idle_gpu():
    q=queue()
    rows='0, GPU-a, 48000, 0\n1, GPU-b, 46000, 0'
    assert q.eligible_gpus(rows,'GPU-a, 1234, 184\nGPU-b, 5678, 560',set())==[0]


def test_gpu_lock_coordinates_independent_new_roots(tmp_path):
    q=queue()
    first=q.acquire_gpu(1,tmp_path)
    assert first is not None
    assert q.acquire_gpu(1,tmp_path) is None
    first.close()
    second=q.acquire_gpu(1,tmp_path)
    assert second is not None
    second.close()
