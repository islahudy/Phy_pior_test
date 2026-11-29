"""Run validation-only P2 simulator diagnostics."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_p2 import evaluate_chunks, evaluate_interventions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('chunks', 'interventions'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-agnostic', type=Path)
    parser.add_argument('--count', type=int, default=100, help='per stratum for chunks; total starts for interventions')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.mode == 'interventions':
        if args.action_agnostic is None:
            parser.error('--action-agnostic required for intervention comparison')
        result = evaluate_interventions(args.checkpoint, args.output, args.action_agnostic, args.count, seed=args.seed)
    else:
        result = evaluate_chunks(args.checkpoint, args.output, args.count, args.seed)
    print(args.output / 'summary.json')
