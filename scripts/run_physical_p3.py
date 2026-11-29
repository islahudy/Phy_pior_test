"""Run the frozen P3 grid with one worker per explicitly selected GPU, then aggregate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.collection import atomic_json
from physical_prior.task_data import TaskData
from physical_prior.task_model import METHODS
from physical_prior.task_reporting import aggregate_tasks, verify_assets
from physical_prior.physical_training import provenance
from physical_prior.validation import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/physical_v2/p3'))
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--python', default='/data1/xxxiang/uv_envs/physical-prior-p2/bin/python')
    p.add_argument('--cpu-python', default='.venv/bin/python')
    p.add_argument('--detach', action='store_true', help='start a durable background supervisor and record its PID')
    args = p.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        p.error('unique nonnegative GPU IDs required')
    root = args.root
    lockfile = root / 'launch.json'
    data = TaskData(root / 'data')
    if lockfile.exists():
        raise FileExistsError(lockfile)
    jobs = [(method, seed) for seed in (0, 1, 2) for method in METHODS]
    if any((root / f'{method}_seed{seed}').exists() for method, seed in jobs):
        raise FileExistsError('formal output already exists; do not silently overwrite or resume')
    audit = json.loads((root / 'expert_audit_v2.json').read_text())
    if any(not row['passed'] or row['success_rate'] < .95 for row in audit.values()):
        raise ValueError('expert replay and success audit must pass before launch')
    if args.detach:
        command = [sys.executable, str(Path(__file__).resolve()), *[x for x in sys.argv[1:] if x != '--detach']]
        with (root / 'supervisor.log').open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        (root / 'supervisor.pid').write_text(str(child.pid) + '\n')
        print(json.dumps({'supervisor_pid': child.pid, 'log': str(root / 'supervisor.log')}))
        return
    sources = provenance()['source_hashes']
    assets = {**sources, 'configs/physical_p3.yaml': sha256_file('configs/physical_p3.yaml')}
    for path in [*sorted((root / 'data').rglob('*')), root / 'expert_audit_v2.json',
                 Path('runs/physical_v2/p0/normalizers_h10_d5.json'),
                 *[Path(f'runs/physical_v2/p2/d5_seed{seed}/best_inverse.pt') for seed in (0, 1, 2)]]:
        if path.is_file():
            assets[str(path)] = sha256_file(path)
    status = {'pid': os.getpid(), 'started_at': time.time(), 'gpus': args.gpus, 'state': 'running',
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'data_fingerprint': data.fingerprint, 'config_hash': sha256_file('configs/physical_p3.yaml'),
              'source_hashes': sources, 'assets': assets,
              'jobs': {f'{m}_seed{s}': {'state': 'queued'} for m, s in jobs}}
    # Exclusive creation prevents two launchers racing before their first status update.
    with lockfile.open('x') as handle:
        json.dump(status, handle)
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    guard, stop = threading.Lock(), threading.Event()

    def update(name, **values):
        with guard:
            status['jobs'][name].update(values)
            atomic_json(root / 'status.json', status)
        print(json.dumps({'job': name, **values}), flush=True)

    def worker(gpu):
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1'}
        while not stop.is_set():
            try:
                method, seed = pending.get_nowait()
            except queue.Empty:
                return
            name = f'{method}_seed{seed}'
            output = root / name
            cmd = [args.python, 'scripts/physical_task.py', 'train', '--method', method, '--seed', str(seed),
                   '--data', str(root / 'data'), '--output', str(output)]
            if method == 'A-frozen-direct':
                cmd += ['--inverse-checkpoint', f'runs/physical_v2/p2/d5_seed{seed}/best_inverse.pt']
            try:
                verify_assets(assets)
                with (root / f'{name}.log').open('x') as log:
                    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                    update(name, state='training', gpu=gpu, pid=child.pid, command=cmd, started_at=time.time())
                    code = child.wait()
                    if code:
                        raise RuntimeError(f'training exited {code}')
                    verify_assets(assets)
                    evaluation = [args.cpu_python, 'scripts/physical_task.py', 'evaluate', '--checkpoint',
                                  str(output / 'best.pt'), '--output', str(output / 'test')]
                    child = subprocess.Popen(evaluation, stdout=log, stderr=subprocess.STDOUT, env=env)
                    update(name, state='evaluating', pid=child.pid)
                    if child.wait():
                        raise RuntimeError('test evaluation failed')
                    verify_assets(assets)
                update(name, state='complete', finished_at=time.time())
            except Exception as error:
                stop.set()
                update(name, state='failed', error=str(error))
                raise

    try:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in args.gpus]
            for future in futures:
                future.result()
        aggregate_tasks(root, root / 'aggregate')
        status['state'] = 'complete'
    except Exception:
        status['state'] = 'failed'
        raise
    finally:
        status['finished_at'] = time.time()
        atomic_json(root / 'status.json', status)


if __name__ == '__main__':
    main()
