"""Train P1 independent direct-concat models on existing physical interactions."""
import argparse
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_training import train_physical


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/physical_p1.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', help='cpu or cuda:N; no silent fallback')
    parser.add_argument('--horizon', type=int, choices=(1, 10))
    parser.add_argument('--effect-dim', type=int, choices=(3, 5))
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--validation-interval', type=int)
    parser.add_argument('--overfit-samples', type=int)
    parser.add_argument('--action-agnostic', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key in ('seed', 'max_steps', 'validation_interval', 'overfit_samples', 'device', 'horizon', 'effect_dim'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.action_agnostic:
        config.update(action_agnostic=True, objective='forward')
    print(train_physical(config, args.output, args.resume))
