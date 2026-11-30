"""Collect controlled datasets, run idle-GPU fits, and automatically plot all 90 points."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import ROOT, GROUPS, DEPTHS, SEEDS
from .data import atomic_json, digest, load_dataset
from .training import DEFAULTS, source_assets, verify_assets
from .reporting import aggregate, validate_run

GPU_PYTHON='/data1/xxxiang/uv_envs/physical-prior-p2/bin/python'


def job_grid():
    return [{'name':f'{g}_d{d}_s{s}','group':g,'depth':d,'seed':s}
            for s in SEEDS for g in GROUPS for d in DEPTHS]


def eligible_gpus(rows,processes,occupied):
    busy=set()
    for row in processes.splitlines():
        parts=[p.strip() for p in row.split(',')]
        if len(parts)>=2:
            # Some simulator processes create a ~184MiB context on every card.
            # Unknown memory is conservatively considered busy.
            if len(parts)<3 or not parts[2].isdigit() or int(parts[2])>256:
                busy.add(parts[0])
    eligible=[]
    for row in rows.splitlines():
        index,uuid,free,util=[part.strip() for part in row.split(',')]
        index,free,util=int(index),int(free),int(util)
        if index not in occupied and uuid not in busy and free>=4096 and util<=10:
            eligible.append((index,free,util))
    return [v[0] for v in sorted(eligible,key=lambda x:(x[2],-x[1],x[0]))]


def acquire_gpu(index,lock_root=None):
    directory=Path(lock_root) if lock_root is not None else ROOT/'runs/physical_v2/depth_gpu_locks'
    directory.mkdir(parents=True,exist_ok=True)
    handle=(directory/f'gpu{index}.lock').open('a')
    try:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close(); return None
    return handle


def legacy_quiescent(roots):
    for root in roots:
        status=json.loads((Path(root)/'status.json').read_text())
        if status['state']!='complete' or any(j['state'] in ('queued','running','diagnostic') for j in status['jobs'].values()):
            return False
    return True


def pending_jobs(jobs):
    if any(job['state']=='failed' for job in jobs.values()):
        return []
    return [name for name,job in jobs.items() if job['state']=='queued']


def verify_launch(launch):
    verify_assets(launch['assets'])
    if source_assets()!=launch['source_hashes']:
        raise ValueError('source inventory hash changed')


def register(root):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=False)
    (root/'configs').mkdir(); (root/'data').mkdir()
    jobs=job_grid()
    for job in jobs:
        config={**DEFAULTS,**{k:v for k,v in job.items() if k!='name'},
                'device':'cuda:0','dataset':str(root/'data'/job['group'])}
        atomic_json(root/'configs'/f"{job['name']}.json",config)
    sources=source_assets()
    assets={**sources,**{str(p):digest(p) for p in (root/'configs').glob('*.json')}}
    launch={'root':str(root),'created_at':time.time(),'jobs':jobs,'source_hashes':sources,'assets':assets,
            'max_gpu_workers':2,'max_cpu_workers':2,
            'gpu_policy':'no compute process >256MiB, utilization<=10%, free>=4096MiB; GPU locks; wait legacy queue complete',
            'legacy_roots':[str(p) for p in (ROOT/'runs/physical_v2/p3_followup',) if (p/'status.json').exists()],
            'counts':{'train':1024,'validation':256,'test':512},'collection_seed':20261130}
    with (root/'launch.json').open('x') as stream:json.dump(launch,stream,indent=2)
    return launch


def supervise(root):
    root=Path(root).resolve()
    with (root/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'status.json').exists():
            raise FileExistsError('supervisor already ran; no implicit resume')
        return _supervise(root)


def _supervise(root):
    launch=json.loads((root/'launch.json').read_text())
    state={'pid':os.getpid(),'state':'collecting','started_at':time.time(),
           'data_jobs':{g:{'state':'queued','group':g} for g in GROUPS},
           'jobs':{j['name']:{**j,'state':'queued'} for j in launch['jobs']}}
    running={}
    def persist():
        state['updated_at']=time.time(); atomic_json(root/'status.json',state)
    def start(name,kind,command,gpu=None,gpu_lock=None):
        environment={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                     'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        if gpu is not None:environment['CUDA_VISIBLE_DEVICES']=str(gpu)
        log=(root/f'{name}.log').open('x')
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,cwd=ROOT,
                                 stdin=subprocess.DEVNULL)
        running[name]={'process':process,'log':log,'gpu':gpu,'kind':kind,'gpu_lock':gpu_lock}
        job=state['data_jobs' if kind=='data' else 'jobs'][name]
        job.update(state='running',pid=process.pid,gpu=gpu,command=command,started_at=time.time())
        if kind=='train':state.setdefault('started_training_at',time.time())
        print(json.dumps({'name':name,'state':'running','gpu':gpu,'pid':process.pid}),flush=True); persist()
    def finish(name,entry,code):
        entry['log'].close()
        if entry['gpu_lock'] is not None:entry['gpu_lock'].close()
        job=state['data_jobs' if entry['kind']=='data' else 'jobs'][name]
        job.update(state='complete' if code==0 else 'failed',exit_code=code,finished_at=time.time())
        if code==0:
            try:
                if entry['kind']=='data':
                    _,metadata=load_dataset(root/'data'/name)
                    if metadata['counts']!=launch['counts'] or metadata['replay_max_error']>1e-9:
                        raise ValueError('dataset acceptance failed')
                    job['manifest_hash']=digest(root/'data'/name/'manifest.json')
                else:
                    config=json.loads((root/'configs'/f'{name}.json').read_text())
                    validate_run(root/name,config,launch['source_hashes'])
                    job['summary_hash']=digest(root/name/'summary.json')
            except Exception as error:
                job.update(state='failed',reason=str(error))
        print(json.dumps({'name':name,'state':job['state'],'exit_code':code}),flush=True)
    try:
        persist()
        while True:
            verify_launch(launch)
            for name,entry in list(running.items()):
                code=entry['process'].poll()
                if code is not None:
                    finish(name,entry,code); del running[name]; persist()
            failed=any(j['state']=='failed' for j in [*state['data_jobs'].values(),*state['jobs'].values()])
            if failed:
                state.update(state='failed',reason='worker or artifact validation failed; no further dispatch')
                persist()
                if not running:return 1
                time.sleep(5); continue
            if not all(j['state']=='complete' for j in state['data_jobs'].values()):
                for group in pending_jobs(state['data_jobs'])[:2-len(running)]:
                    start(group,'data',[str(ROOT/'.venv/bin/python'),'-m','experiments.depth_complexity.data',
                                       '--group',group,'--root',str(root/'data'/group)])
            else:
                if state['state']=='collecting':
                    inputs={str(p):digest(p) for g in GROUPS for p in (root/'data'/g).iterdir() if p.is_file()}
                    with (root/'inputs.json').open('x') as stream:json.dump(inputs,stream,indent=2)
                    state.update(state='running',datasets_completed_at=time.time()); persist()
                verify_assets(json.loads((root/'inputs.json').read_text()))
                if not legacy_quiescent(launch['legacy_roots']):
                    state.update(state='waiting_legacy',reason='CPU collection complete; waiting for prior P3 follow-up queue to finish')
                    persist(); time.sleep(10); continue
                if state['state']=='waiting_legacy':
                    state.update(state='running',reason=None)
                pending=pending_jobs(state['jobs'])
                if not pending and not running:
                    state['state']='aggregating'; persist(); aggregate(root)
                    state.update(state='complete',finished_at=time.time()); persist()
                    return 0
                if pending and len(running)<2:
                    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                                                  '--format=csv,noheader,nounits'],text=True)
                    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                                       '--format=csv,noheader,nounits'],text=True)
                    devices=eligible_gpus(rows,processes,{e['gpu'] for e in running.values()})
                    state['waiting_for_idle_gpu']=not devices
                    for name,gpu in zip(pending[:2-len(running)],devices):
                        gpu_lock=acquire_gpu(gpu)
                        if gpu_lock is None:continue
                        start(name,'train',[GPU_PYTHON,'-m','experiments.depth_complexity.training',
                              '--config',str(root/'configs'/f'{name}.json'),'--output',str(root/name)],gpu,gpu_lock)
            persist(); time.sleep(5)
    except Exception as error:
        state.update(state='failed',reason=str(error)); persist()
        raise
    finally:
        for name,entry in running.items():
            finish(name,entry,entry['process'].wait())
        persist()


def enqueue(root):
    launch=register(root); root=Path(launch['root'])
    with (root/'supervisor.log').open('x') as log:
        process=subprocess.Popen([sys.executable,'-m','experiments.depth_complexity.queue','--root',str(root),'--supervise'],
                                 cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'supervisor.pid').write_text(str(process.pid)+'\n')
    return {'root':str(root),'pid':process.pid,'state':'registered'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'runs/physical_v2/depth_complexity')
    parser.add_argument('--supervise',action='store_true')
    args=parser.parse_args()
    if args.supervise:sys.exit(supervise(args.root))
    print(json.dumps(enqueue(args.root)))
