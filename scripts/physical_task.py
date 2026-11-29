"""Prepare P3 task banks, train one paired method, audit experts or evaluate a selected policy."""
import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.collection import atomic_json
from physical_prior.task_data import TaskData, prepare_task_data
from physical_prior.task_evaluation import audit_expert_replay
from physical_prior.task_model import METHODS
from physical_prior.task_training import train_task, evaluate_checkpoint

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'audit', 'train', 'evaluate'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('runs/physical_v2/p3/data'))
    p.add_argument('--dataset', type=Path)
    p.add_argument('--exclude-bank', type=Path, action='append', default=[])
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--config', type=Path, default=Path('configs/physical_p3.yaml'))
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--seed', type=int)
    p.add_argument('--inverse-checkpoint', type=Path)
    p.add_argument('--device')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--validation-interval', type=int)
    args = p.parse_args()
    if args.mode == 'prepare':
        if args.dataset is None:
            p.error('--dataset required')
        prepare_task_data(args.dataset, args.output, excluded_banks=args.exclude_bank)
    elif args.mode == 'audit':
        if args.output.exists():
            raise FileExistsError(args.output)
        data = TaskData(args.data)
        result = {split: audit_expert_replay(data, split) for split in ('train', 'val', 'test')}
        atomic_json(args.output, result)
        print(json.dumps({k: {f: v for f, v in row.items() if f != 'episodes'} for k, row in result.items()}))
    elif args.mode == 'train':
        config = yaml.safe_load(args.config.read_text())
        for field in ('method', 'seed', 'inverse_checkpoint', 'device', 'max_steps', 'validation_interval'):
            value = getattr(args, field)
            if value is not None:
                config[field] = str(value) if isinstance(value, Path) else value
        config['data'] = str(args.data)
        print(train_task(config, args.output))
    else:
        if args.checkpoint is None:
            p.error('--checkpoint required')
        evaluate_checkpoint(args.checkpoint, args.output)
