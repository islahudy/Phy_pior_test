"""Persistent data collection, validation-selected fitting, then sealed test sweep."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import ROOT,GROUPS,SIZES,DEPTHS,SEEDS
from .data import atomic_json,digest,source_assets,verify_assets,data_config,manifest
from .training import resolve_config,validate_training
from .evaluation import freeze_selection,verify_selection,validate_test
from .reporting import aggregate
from experiments.depth_complexity.queue import eligible_gpus,acquire_gpu,legacy_quiescent,pending_jobs,GPU_PYTHON


def settings(profile):
    if profile=='formal':return {'groups':GROUPS,'sizes':SIZES,'depths':DEPTHS,'seeds':SEEDS,'device':'cuda:0'}
    if profile=='smoke':return {'groups':('S0',),'sizes':(8,16,32),'depths':(1,3),'seeds':(0,),'device':'cpu'}
    raise ValueError('unknown experiment profile')


def job_grid(profile='formal'):
    p=settings(profile)
    return [{'name':f'{g}_n{n}_d{d}_s{s}','group':g,'train_count':n,'depth':d,'seed':s}
            for n in p['sizes'] for s in p['seeds'] for g in p['groups'] for d in p['depths']]


def canonical_configs(root,profile):
    root=Path(root).resolve();p=settings(profile);result={}
    for job in job_grid(profile):
        c={k:v for k,v in job.items() if k!='name'}
        c.update(dataset=str(root/'data'/job['group']),device=p['device'])
        if profile=='smoke':c.update(max_steps=2,evaluation_interval=1,min_steps=0,batch_size=8,patience=10)
        result[job['name']]=resolve_config(c)
    return result


def collection_configs(profile):
    result={g:data_config(g) for g in settings(profile)['groups']}
    if profile=='smoke':
        for c in result.values():c.update(sizes=[8,16,32],validation_count=8,test_count=8,shard_size=8,namespace=20261202)
    return result


def register(root,profile='formal'):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    (root/'configs').mkdir();(root/'data_configs').mkdir();(root/'data').mkdir()
    for name,config in canonical_configs(root,profile).items():atomic_json(root/'configs'/f'{name}.json',config)
    for group,config in collection_configs(profile).items():atomic_json(root/'data_configs'/f'{group}.json',config)
    sources=source_assets();assets={**sources}
    for directory in ('configs','data_configs'):
        assets.update({str(p):digest(p) for p in (root/directory).glob('*.json')})
    legacy=[str(p) for p in (ROOT/'runs/physical_v2/p3_followup',ROOT/'runs/physical_v2/depth_complexity') if (p/'status.json').exists()]
    launch={'root':str(root),'profile':profile,'created_at':time.time(),'jobs':job_grid(profile),
            'source_hashes':sources,'assets':assets,'max_cpu_workers':4,'max_gpu_workers':2,'legacy_roots':legacy}
    with (root/'launch.json').open('x') as stream:json.dump(launch,stream,indent=2)
    return launch


def verify_launch(launch):
    verify_assets(launch['assets'])
    if source_assets()!=launch['source_hashes'] or launch['jobs']!=job_grid(launch['profile']):
        raise ValueError('source inventory or experiment grid changed')
    root=Path(launch['root'])
    for name,expected in canonical_configs(root,launch['profile']).items():
        if json.loads((root/'configs'/f'{name}.json').read_text())!=expected:
            raise ValueError('canonical config mismatch')


def bind_data(root,launch):
    root=Path(root);assets={}
    for group,expected in collection_configs(launch['profile']).items():
        path=root/'data'/group;meta=manifest(path)
        if meta['config']!=expected or meta['source_hashes']!=launch['source_hashes'] or meta['replay_max_error']>1e-9:
            raise ValueError('collection provenance/quality mismatch')
        for split in meta['splits'].values():
            verify_assets({str(path/shard['path']):shard['sha256'] for shard in split['shards']})
        assets.update({str(path/name):digest(path/name) for name in ('manifest.json','normalizers.json','model.xml')})
    with (root/'inputs.json').open('x') as stream:json.dump(assets,stream,indent=2)
    return assets


def worker_environment(gpu_uuid=None):
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
         'CUBLAS_WORKSPACE_CONFIG':':4096:8','MPLCONFIGDIR':str(ROOT/'.cache/matplotlib')}
    if gpu_uuid is not None:
        if not gpu_uuid.startswith('GPU-'):raise ValueError('physical GPU UUID required')
        env['CUDA_VISIBLE_DEVICES']=gpu_uuid
    return env


def reserve_gpu_jobs(names,rows,processes,occupied,slots):
    uuids={int(parts[0]):parts[1].strip() for parts in (row.split(',') for row in rows.splitlines())}
    reserved=0
    for gpu in eligible_gpus(rows,processes,occupied):
        if reserved>=min(slots,len(names)):break
        lock=acquire_gpu(gpu)
        if lock is None:continue
        yield names[reserved],gpu,uuids[gpu],lock
        reserved+=1


def supervise(root):
    root=Path(root).resolve()
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'status.json').exists():raise FileExistsError('supervisor already registered; no implicit resume')
        return _supervise(root)


def _supervise(root):
    launch=json.loads((root/'launch.json').read_text());p=settings(launch['profile'])
    state={'state':'collecting','pid':os.getpid(),'started_at':time.time(),
           'data_jobs':{g:{'state':'queued'} for g in p['groups']},
           'jobs':{j['name']:{**j,'state':'queued'} for j in launch['jobs']},'tests':{}}
    running={}
    def persist():state['updated_at']=time.time();atomic_json(root/'status.json',state)
    def start(name,phase,command,gpu=None,gpu_lock=None,gpu_uuid=None):
        if gpu is not None and gpu_uuid is None:raise ValueError('physical GPU UUID required')
        env=worker_environment(gpu_uuid)
        log=(root/f'{phase}_{name}.log').open('x')
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=ROOT)
        running[name]={'process':process,'phase':phase,'log':log,'gpu':gpu,'gpu_lock':gpu_lock}
        collection=state[{'data':'data_jobs','train':'jobs','test':'tests'}[phase]]
        collection[name].update(state='running',pid=process.pid,gpu=gpu,gpu_uuid=gpu_uuid,started_at=time.time(),command=command)
        print(json.dumps({'name':name,'phase':phase,'pid':process.pid,'gpu':gpu}),flush=True);persist()
    def finish(name,entry,code):
        entry['log'].close()
        if entry['gpu_lock'] is not None:entry['gpu_lock'].close()
        phase=entry['phase'];job=state[{'data':'data_jobs','train':'jobs','test':'tests'}[phase]][name]
        job.update(state='complete' if code==0 else 'failed',exit_code=code,finished_at=time.time())
        if code==0:
            try:
                if phase=='data':
                    meta=manifest(root/'data'/name)
                    if meta['config']!=collection_configs(launch['profile'])[name] or meta['source_hashes']!=launch['source_hashes']:
                        raise ValueError('collection identity mismatch')
                    job['manifest_hash']=digest(root/'data'/name/'manifest.json')
                elif phase=='train':
                    validate_training(root/name,canonical_configs(root,launch['profile'])[name],launch['source_hashes'])
                    job['training_summary_hash']=digest(root/name/'training_summary.json')
                else:
                    selected=verify_selection(root);validate_test(root,name,selected['models'][name])
                    job['summary_hash']=digest(root/name/'test/summary.json')
            except Exception as error:job.update(state='failed',reason=str(error))
        print(json.dumps({'name':name,'phase':phase,'state':job['state'],'exit_code':code}),flush=True)
    try:
        persist()
        while True:
            verify_launch(launch)
            for name,entry in list(running.items()):
                code=entry['process'].poll()
                if code is not None:finish(name,entry,code);del running[name];persist()
            if any(j['state']=='failed' for collection in ('data_jobs','jobs','tests') for j in state[collection].values()):
                state.update(state='failed',reason='worker/artifact failed; no silent retry or further dispatch');persist()
                if not running:return 1
                time.sleep(3);continue
            if not all(j['state']=='complete' for j in state['data_jobs'].values()):
                for group in pending_jobs(state['data_jobs'])[:4-len(running)]:
                    start(group,'data',[str(ROOT/'.venv/bin/python'),'-m','experiments.depth_scaling.data',
                          '--config',str(root/'data_configs'/f'{group}.json'),'--output',str(root/'data'/group)])
            else:
                if state['state']=='collecting':
                    bind_data(root,launch);state.update(state='training',data_completed_at=time.time());persist()
                verify_assets(json.loads((root/'inputs.json').read_text()))
                if not legacy_quiescent(launch['legacy_roots']):
                    state.update(state='waiting_legacy',reason='waiting for previous experiment queues');persist();time.sleep(10);continue
                if state['state']=='waiting_legacy':state.update(state='training',reason=None)
                phase='train'
                if all(j['state']=='complete' for j in state['jobs'].values()):
                    if not state['tests']:
                        freeze_selection(root,state['jobs'],launch)
                        state['tests']={name:{'state':'queued'} for name in state['jobs']}
                        state.update(state='testing',selection_hash=digest(root/'selection_manifest.json'));persist()
                    phase='test'
                collection=state['jobs' if phase=='train' else 'tests'];pending=pending_jobs(collection)
                if phase=='test' and not pending and not running:
                    state.update(state='aggregating');persist();aggregate(root)
                    state.update(state='complete',finished_at=time.time());persist();return 0
                available=2-len(running)
                if pending and available>0:
                    if p['device']=='cpu':reservations=((name,None,None,None) for name in pending[:available])
                    else:
                        rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
                        reservations=reserve_gpu_jobs(pending,rows,processes,{e['gpu'] for e in running.values()},available)
                    dispatched=False
                    for name,gpu,gpu_uuid,gpu_lock in reservations:
                        python=GPU_PYTHON if gpu is not None else str(ROOT/'.venv/bin/python')
                        if phase=='train':
                            command=[python,'-m','experiments.depth_scaling.training','--config',str(root/'configs'/f'{name}.json'),'--output',str(root/name)]
                        else:
                            command=[python,'-m','experiments.depth_scaling.evaluation','--root',str(root),'--name',name,'--device',p['device']]
                        start(name,phase,command,gpu,gpu_lock,gpu_uuid);dispatched=True
                    state['waiting_for_idle_gpu']=not dispatched
            persist();time.sleep(3)
    except Exception as error:
        state.update(state='failed',reason=str(error));persist();raise
    finally:
        for name,entry in running.items():finish(name,entry,entry['process'].wait())
        persist()


def enqueue(root,profile='formal'):
    launch=register(root,profile);root=Path(launch['root'])
    with (root/'supervisor.log').open('x') as log:
        process=subprocess.Popen([sys.executable,'-m','experiments.depth_scaling.queue','--root',str(root),'--supervise'],
                                 cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'supervisor.pid').write_text(str(process.pid)+'\n')
    return {'state':'registered','root':str(root),'pid':process.pid,'profile':profile,'fits':len(launch['jobs'])}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'runs/physical_v2/depth_scaling')
    parser.add_argument('--supervise',action='store_true');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.supervise:sys.exit(supervise(args.root))
    print(json.dumps(enqueue(args.root,'smoke' if args.smoke else 'formal')))
