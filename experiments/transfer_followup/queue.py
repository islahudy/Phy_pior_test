"""Persistent CPU diagnostics then capacity-dependent GPU comparison queue."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import ROOT
from .data import sources
from .diagnostics import oracle_job, gradient_gate
from .training import train
from .reporting import aggregate
from physical_prior.collection import atomic_json
from physical_prior.task_reporting import verify_assets
from physical_prior.validation import sha256_file

GPU_PYTHON = '/data1/xxxiang/uv_envs/physical-prior-p2/bin/python'


def job_grid():
    jobs = [dict(name=f'{kind}_s{s}', kind=kind, seed=s) for s in (0, 1, 2) for kind in ('oracle', 'gate')]
    jobs += [dict(name=f'{arm}_s{s}', kind='train', seed=s, arm=arm)
             for s in (0, 1, 2) for arm in ('scratch_joint', 'pretrained_joint', 'reference_bc', 'reference_forward')]
    return jobs


def dispatchable(jobs, capacity_done):
    if any(j['state'] == 'failed' for j in jobs.values()):
        return []
    cpu = [n for n, j in jobs.items() if j['kind'] in ('oracle', 'gate') and j['state'] == 'queued']
    if cpu:
        return cpu
    if not capacity_done or any(j['state'] != 'complete' for j in jobs.values() if j['kind'] in ('oracle', 'gate')):
        return []
    goals = {n: j for n, j in jobs.items() if j['kind'] == 'train' and j['arm'].endswith('joint')}
    if not all(j['state'] == 'complete' for j in goals.values()):
        return [n for n, j in goals.items() if j['state'] == 'queued']
    pending = []
    for n, j in jobs.items():
        if j['kind'] == 'train' and j['arm'].startswith('reference') and j['state'] == 'queued':
            if jobs[f"gate_s{j['seed']}"]['passed']:
                pending.append(n)
            else:
                j.update(state='blocked_gate', reason='predeclared forward-gradient validation gate failed')
    return pending


@contextmanager
def supervisor_guard(root):
    with (Path(root) / 'supervisor.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (Path(root) / 'status.json').exists():
            raise FileExistsError('follow-up supervisor already registered; no implicit resume')
        yield


def capacity_ready(root):
    root = Path(root)
    state = json.loads((root / 'status.json').read_text())
    if state['state'] in ('running', 'aggregating', 'waiting_p3'):
        try:
            os.kill(int(state['pid']), 0)
        except ProcessLookupError as e:
            raise ValueError('capacity supervisor died') from e
        return False
    if state['state'] != 'complete':
        raise ValueError(f"capacity prerequisite is {state['state']}")
    launch = json.loads((root / 'launch.json').read_text())
    summary = json.loads((root / 'aggregate/summary.json').read_text())
    if (len(state['jobs']) != 54 or any(j['state'] != 'complete' for j in state['jobs'].values())
            or set(summary['runs']) != set(state['jobs']) or len(summary['groups']) != 18):
        raise ValueError('capacity aggregate incomplete')
    verify_assets(launch['assets'])
    verify_assets(summary['source_hashes'])
    for name, run in summary['runs'].items():
        verify_assets({str(root / name / k): v for k, v in run['artifact_hashes'].items()})
    for name in ('report.md', 'runs.csv', 'capacity_error.png', 'learning_curves.png'):
        if not (root / 'aggregate' / name).is_file():
            raise ValueError('capacity report missing')
    return True


def verify_launch(launch):
    verify_assets(launch['assets'])
    if sources() != launch['source_hashes']:
        raise ValueError('follow-up source inventory changed')


def validate_inputs(p3, p2):
    """Bind current inputs to previously completed experiments, before blessing a new run."""
    p3, p2 = Path(p3), Path(p2)
    previous = json.loads((p3 / 'launch.json').read_text())
    old = json.loads((p3 / 'aggregate/summary.json').read_text())
    verify_assets(previous['assets'])
    verify_assets(old['source_hashes'])
    if previous['data_fingerprint'] != old['data_fingerprint'] or sha256_file(p3 / 'data/manifest.json') != old['data_fingerprint']:
        raise ValueError('P3 data fingerprint mismatch')
    physical = json.loads((p2 / 'aggregate/summary.json').read_text())
    pinned = {Path(p).resolve(): h for p, h in physical['source_hashes'].items()}
    for seed in (0, 1, 2):
        for role, folder in [('inverse', 'chunks_d5'), ('forward', 'dynamics')]:
            report = p2 / f'{folder}_seed{seed}/summary.json'
            if report.resolve() not in pinned or sha256_file(report) != pinned[report.resolve()]:
                raise ValueError('P2 checkpoint evidence changed')
            expected = json.loads(report.read_text())['checkpoint_hash']
            if sha256_file(p2 / f'd5_seed{seed}/best_{role}.pt') != expected:
                raise ValueError('P2 pretrained checkpoint changed')


def available_gpus(occupied):
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                      '--format=csv,noheader,nounits'], text=True)
    rows = [tuple(int(x.strip()) for x in line.split(',')) for line in output.strip().splitlines()]
    return [i for i, free, util in sorted(rows, key=lambda r: (r[2], -r[1], r[0]))
            if i not in occupied and free >= 4096 and util <= 10]


def supervise(root):
    root = Path(root)
    with supervisor_guard(root):
        launch = json.loads((root / 'launch.json').read_text())
        state = dict(pid=os.getpid(), state='diagnostics', started_at=time.time(),
                     jobs={j['name']: {**j, 'state': 'queued'} for j in job_grid()})
        running, cap_done = {}, False

        def persist():
            state['updated_at'] = time.time()
            atomic_json(root / 'status.json', state)

        def finish(name, entry, code):
            entry['log'].close()
            job = state['jobs'][name]
            job.update(state='complete' if code == 0 else 'failed', exit_code=code, finished_at=time.time())
            if code == 0:
                path = root / name / 'summary.json'
                job['summary_hash'] = sha256_file(path)
                if job['kind'] == 'gate':
                    job['passed'] = json.loads(path.read_text())['passed']
            print(json.dumps(dict(job=name, state=job['state'], exit_code=code, passed=job.get('passed'))), flush=True)

        try:
            persist()
            while True:
                verify_launch(launch)
                for name, entry in list(running.items()):
                    code = entry['process'].poll()
                    if code is not None:
                        finish(name, entry, code)
                        del running[name]
                if any(j['state'] == 'failed' for j in state['jobs'].values()):
                    if running:
                        persist(); time.sleep(5); continue
                    state.update(state='failed', reason='worker failed; dispatch stopped'); persist(); return
                cpu_done = all(j['state'] == 'complete' for j in state['jobs'].values() if j['kind'] in ('oracle', 'gate'))
                if cpu_done and not cap_done:
                    cap_done = capacity_ready(launch['capacity_root'])
                    state['state'] = 'running' if cap_done else 'waiting_capacity'
                    if cap_done:
                        state['capacity_aggregate_hash'] = sha256_file(Path(launch['capacity_root']) / 'aggregate/summary.json')
                pending = dispatchable(state['jobs'], cap_done)
                if all(j['state'] in ('complete', 'blocked_gate') for j in state['jobs'].values()):
                    break
                if pending and len(running) < 2:
                    cpu = state['jobs'][pending[0]]['kind'] != 'train'
                    devices = [None] * 2 if cpu else available_gpus({e['gpu'] for e in running.values()})
                    for name, gpu in zip(pending[:2 - len(running)], devices):
                        verify_launch(launch)
                        env = {**os.environ, 'OMP_NUM_THREADS': '1'}
                        if gpu is not None:
                            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
                        interpreter = str(ROOT / '.venv/bin/python') if cpu else GPU_PYTHON
                        command = [interpreter, '-m', 'experiments.transfer_followup.queue', '--worker',
                                   str(root / 'configs' / f'{name}.json'), '--output', str(root / name)]
                        log = (root / f'{name}.log').open('x')
                        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
                        running[name] = dict(process=process, log=log, gpu=gpu)
                        state['jobs'][name].update(state='running', pid=process.pid, gpu=gpu,
                                                  started_at=time.time(), command=command)
                        print(json.dumps(dict(job=name, pid=process.pid, gpu=gpu)), flush=True)
                persist()
                time.sleep(10 if not running else 5)
            state['state'] = 'aggregating'; persist()
            aggregate(root, state['jobs'], launch)
            state.update(state='complete_with_gate_blocks' if any(j['state'] == 'blocked_gate' for j in state['jobs'].values())
                         else 'complete', finished_at=time.time())
            persist()
        except Exception as error:
            state.update(state='blocked', reason=str(error)); persist()
            raise
        finally:
            for name, entry in running.items():
                finish(name, entry, entry['process'].wait())
            persist()


def enqueue(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'launch.json').exists() or (root / 'supervisor.log').exists():
        raise FileExistsError('follow-up queue already registered')
    p3 = ROOT / 'runs/physical_v2/p3'
    p2 = ROOT / 'runs/physical_v2/p2'
    capacity = ROOT / 'runs/physical_v2/inverse_capacity'
    if json.loads((p3 / 'status.json').read_text())['state'] != 'complete':
        raise ValueError('P3 must be complete')
    validate_inputs(p3, p2)
    base = dict(data=str(p3 / 'data'), derived=str(ROOT / 'runs/physical_v2/p0'), formal=True,
                width=256, max_steps=20000, validation_interval=500, batch_size=256,
                learning_rate=.0003, weight_decay=.0001, gradient_clip=1., device='cuda:0',
                online_interval=1000, online_budget=1000, world_updates=100, world_batch=128)
    configs = root / 'configs'
    configs.mkdir(exist_ok=False)
    for job in job_grid():
        if (root / job['name']).exists():
            raise FileExistsError('existing worker output')
        seed = job['seed']
        config = {**base, **job, 'inverse_checkpoint': str(p2 / f'd5_seed{seed}/best_inverse.pt'),
                  'forward_checkpoint': str(p2 / f'd5_seed{seed}/best_forward.pt')}
        atomic_json(configs / f"{job['name']}.json", config)
    source = sources()
    assets = {str(ROOT / p): h for p, h in source.items()}
    paths = [*configs.glob('*.json'), *p3.glob('data/**/*'), p3 / 'data/manifest.json', p3 / 'data/normalizers.json',
             p3 / 'aggregate/summary.json', capacity / 'launch.json',
             *p2.glob('d5_seed*/best_inverse.pt'), *p2.glob('d5_seed*/best_forward.pt'),
             *Path(base['derived']).glob('*.json'), *Path(base['derived']).glob('*_h10.npy')]
    paths += [p3 / 'launch.json', p2 / 'aggregate/summary.json', ROOT / 'docs/transfer-followup-protocol.md',
              *p2.glob('dynamics_seed*/summary.json'), *p2.glob('chunks_d5_seed*/summary.json')]
    for p in paths:
        if p.is_file():
            assets[str(p)] = sha256_file(p)
    launch = dict(created_at=time.time(), capacity_root=str(capacity), source_hashes=source, assets=assets,
                  jobs_count=18, max_workers=2, protocol=str(ROOT / 'docs/transfer-followup-protocol.md'))
    with (root / 'launch.json').open('x') as f:
        json.dump(launch, f, indent=2)
    with (root / 'supervisor.log').open('x') as log:
        p = subprocess.Popen([sys.executable, '-m', 'experiments.transfer_followup.queue', '--root', str(root), '--supervise'],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                             start_new_session=True)
    (root / 'supervisor.pid').write_text(str(p.pid) + '\n')
    return dict(pid=p.pid, root=str(root), state='registered')


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'runs/physical_v2/p3_followup')
    parser.add_argument('--supervise', action='store_true')
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        config = json.loads(args.worker.read_text())
        function = {'oracle': oracle_job, 'gate': gradient_gate, 'train': train}[config['kind']]
        function(config, args.output)
    elif args.supervise:
        supervise(args.root)
    else:
        print(json.dumps(enqueue(args.root)))
