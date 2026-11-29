"""Durable capacity queue: P3 success dependency, idle GPUs and immutable job assets."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import ROOT
from .model import experiment_grid
from .training import capacity_sources
from .diagnostics import representative
from .reporting import aggregate_capacity
from physical_prior.collection import atomic_json
from physical_prior.task_reporting import verify_assets, validate_run_artifacts
from physical_prior.validation import sha256_file

GPU_PYTHON='/data1/xxxiang/uv_envs/physical-prior-p2/bin/python'


def process_alive(pid):
    try:
        os.kill(int(pid),0)
        return True
    except ProcessLookupError:
        return False


@contextmanager
def supervisor_guard(root):
    with (Path(root)/'supervisor.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (Path(root)/'status.json').exists():
            raise FileExistsError('capacity status already exists; implicit recovery is forbidden')
        yield


def verify_queue_assets(launch):
    verify_assets(launch['assets'])
    if capacity_sources()!=launch['source_hashes']:
        raise ValueError('capacity source inventory changed')


def prerequisite(p3, launch_hash):
    p3=Path(p3)
    try:
        if sha256_file(p3/'launch.json')!=launch_hash:
            raise ValueError('P3 launch identity changed')
        state=json.loads((p3/'status.json').read_text())
        if state['state']=='running':
            return {'state':'waiting_p3'} if process_alive(state['pid']) else {'state':'blocked','reason':'P3 supervisor no longer alive'}
        if state['state']!='complete':
            return {'state':'blocked','reason':f"P3 state is {state['state']}"}
        expected={f'{m}_seed{s}' for m in ('B0-direct','A-frozen-direct','B6-direct') for s in (0,1,2)}
        if set(state['jobs'])!=expected or any(j['state']!='complete' for j in state['jobs'].values()):
            raise ValueError('P3 has incomplete jobs')
        launch=json.loads((p3/'launch.json').read_text())
        verify_assets(launch['assets'])
        summary=json.loads((p3/'aggregate/summary.json').read_text())
        if summary['data_fingerprint']!=launch['data_fingerprint'] or not summary['source_hashes']:
            raise ValueError('P3 aggregate identity mismatch')
        verify_assets(summary['source_hashes'])
        expected_artifacts={(p3/name/filename).resolve() for name in expected for filename in
                            ('best.pt','summary.json','test/summary.json','test/trajectories.npz','metrics.jsonl','config.json')}
        if ({Path(path).resolve() for path in summary['source_hashes']}!=expected_artifacts
                or summary['training_seeds']!=[0,1,2] or summary['evaluation_resets']!=100
                or set(summary['success'])!={'B0-direct','A-frozen-direct','B6-direct'}
                or any(not (p3/'aggregate'/name).is_file() or (p3/'aggregate'/name).stat().st_size==0
                       for name in ('pilot.png','pilot.svg'))):
            raise ValueError('P3 aggregate lacks the complete paired experiment')
        for method in ('B0-direct','A-frozen-direct','B6-direct'):
            for seed in (0,1,2):
                validate_run_artifacts(p3/f'{method}_seed{seed}',method,seed,launch['source_hashes'])
        return {'state':'ready','aggregate_hash':sha256_file(p3/'aggregate/summary.json')}
    except (OSError,ValueError,KeyError) as error:
        return {'state':'blocked','reason':str(error)}


def eligible_gpus(output, occupied):
    rows=[]
    for line in output.strip().splitlines():
        index,free,util=(int(value.strip()) for value in line.split(','))
        if index not in occupied and free>=4096 and util<=10:
            rows.append((index,free,util))
    return [r[0] for r in sorted(rows,key=lambda r:(r[2],-r[1],r[0]))]


def pending_jobs(jobs):
    if any(j['state']=='failed' for j in jobs.values()):
        return []
    seed_zero_complete=all(j['state']=='complete' for j in jobs.values() if j['seed']==0)
    return [name for name,j in jobs.items() if j['state']=='queued' and (j['seed']==0 or seed_zero_complete)]


def record_exit(jobs,name,code):
    jobs[name].update(state='complete' if code==0 else 'failed',exit_code=code,finished_at=time.time())


def supervise(root):
    with supervisor_guard(root):
        _supervise(root)


def _supervise(root):
    root=Path(root)
    launch=json.loads((root/'launch.json').read_text())
    state={**launch,'pid':os.getpid(),'state':'waiting_p3','jobs':{j['name']:{**j,'state':'queued'} for j in experiment_grid()}}
    running={}

    def persist():
        state['updated_at']=time.time()
        atomic_json(root/'status.json',state)

    try:
        persist()
        print('Waiting for P3 training, final tests and aggregate verification.',flush=True)
        while True:
            verify_queue_assets(launch)
            gate=prerequisite(launch['p3_root'],launch['p3_launch_hash'])
            if gate['state']=='blocked':
                state.update(gate); persist(); return
            if gate['state']=='ready':
                state.update(state='running',p3_aggregate_hash=gate['aggregate_hash'],started_training_at=time.time())
                persist(); break
            persist()
            time.sleep(30)
        while True:
            verify_queue_assets(launch)
            for name,entry in list(running.items()):
                code=entry['process'].poll()
                if code is None:
                    continue
                job=state['jobs'][name]
                if code==0 and entry['phase']=='training' and representative(job):
                    command=[str(ROOT/'.venv/bin/python'),'-m','experiments.inverse_capacity.diagnostics',
                             '--checkpoint',str(root/name/'best.pt'),'--output',str(root/name/'diagnostic')]
                    process=subprocess.Popen(command,stdout=entry['log'],stderr=subprocess.STDOUT,env=entry['env'])
                    entry.update(process=process,phase='diagnostic')
                    job.update(state='diagnostic',pid=process.pid)
                    persist(); continue
                entry['log'].close()
                record_exit(state['jobs'],name,code)
                del running[name]
                print(json.dumps({'job':name,'state':job['state'],'exit_code':code}),flush=True)
                persist()
            if any(j['state']=='failed' for j in state['jobs'].values()):
                if running:
                    time.sleep(5); continue
                state.update(state='failed',reason='capacity job failed; no silent rerun or omitted point'); persist(); return
            pending=pending_jobs(state['jobs'])
            if not pending and not running:
                if not all(j['state']=='complete' for j in state['jobs'].values()):
                    raise RuntimeError('capacity queue stalled')
                break
            if pending and len(running)<2:
                output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                devices=eligible_gpus(output,{e['gpu'] for e in running.values()})
                for name,gpu in zip(pending[:2-len(running)],devices):
                    verify_queue_assets(launch)
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1'}
                    command=[GPU_PYTHON,'-m','experiments.inverse_capacity.training','--config',str(root/'configs'/f'{name}.json'),'--output',str(root/name)]
                    log=(root/f'{name}.log').open('x')
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
                    running[name]={'process':process,'log':log,'gpu':gpu,'env':env,'phase':'training'}
                    state['jobs'][name].update(state='running',gpu=gpu,pid=process.pid,started_at=time.time(),command=command)
                    print(json.dumps({'job':name,'state':'running','gpu':gpu,'pid':process.pid}),flush=True)
                    persist()
                state['resource_wait']=not devices
            persist()
            time.sleep(5)
        state['state']='aggregating'; persist()
        aggregate_capacity(root,root/'aggregate')
        state.update(state='complete',finished_at=time.time()); persist()
        print('Capacity grid and reports complete.',flush=True)
    except Exception as error:
        state.update(state='blocked',reason=str(error)); persist()
        raise
    finally:
        # Own children only: preserve already-running computations on a guard failure.
        for name,entry in running.items():
            code=entry['process'].wait()
            entry['log'].close()
            record_exit(state['jobs'],name,code)
        persist()


def enqueue(root,p3):
    root,p3=Path(root).resolve(),Path(p3).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if (root/'launch.json').exists() or (root/'supervisor.log').exists():
        raise FileExistsError('capacity queue already registered')
    identity=sha256_file(p3/'launch.json')
    if not (p3/'status.json').exists():
        raise ValueError('P3 status missing')
    configs=root/'configs'
    configs.mkdir(exist_ok=False)
    base={'dataset':'/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129',
          'derived':str(ROOT/'runs/physical_v2/p0'),'max_steps':20000,'validation_interval':500,'batch_size':256,
          'learning_rate':.0003,'weight_decay':.0001,'gradient_clip':1.,'device':'cuda:0'}
    for job in experiment_grid():
        if (root/job['name']).exists():
            raise FileExistsError(f"capacity output exists: {job['name']}")
        atomic_json(configs/f"{job['name']}.json",{**base,**{k:v for k,v in job.items() if k!='name'}})
    sources=capacity_sources()
    assets={str(ROOT/path):digest for path,digest in sources.items()}
    for path in [*configs.glob('*.json'),*Path(base['derived']).glob('*.json'),*Path(base['derived']).glob('*_h10.npy')]:
        assets[str(path)]=sha256_file(path)
    launch={'created_at':time.time(),'p3_root':str(p3),'p3_launch_hash':identity,
            'source_hashes':sources,'assets':assets,'jobs_count':54,'max_gpu_workers':2,
            'gpu_policy':'utilization<=10percent,free>=4096MiB; seed0 barrier; at most one job per GPU',
            'prerequisite':'all9P3jobs complete plus verified final aggregate'}
    # Exclusive claim, before spawning, prevents duplicate supervisors.
    with (root/'launch.json').open('x') as handle:
        json.dump(launch,handle,indent=2)
    with (root/'supervisor.log').open('x') as log:
        process=subprocess.Popen([sys.executable,'-m','experiments.inverse_capacity.queue','--root',str(root),'--supervise'],
                                 stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,cwd=ROOT)
    (root/'supervisor.pid').write_text(str(process.pid)+'\n')
    return {'pid':process.pid,'root':str(root),'state':'registered'}


if __name__=='__main__':
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'runs/physical_v2/inverse_capacity')
    parser.add_argument('--p3',type=Path,default=ROOT/'runs/physical_v2/p3')
    parser.add_argument('--supervise',action='store_true')
    args=parser.parse_args()
    if args.supervise:
        supervise(args.root)
    else:
        print(json.dumps(enqueue(args.root,args.p3)))
