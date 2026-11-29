"""Evaluate privileged H=1 achieved-effect commands in the simulator."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_evaluation import evaluate_inverse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    evaluate_inverse(args.checkpoint, args.output, args.count, args.seed)
    print(args.output / 'summary.json')
