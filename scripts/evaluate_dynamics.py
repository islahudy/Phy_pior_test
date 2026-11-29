"""Evaluate P1 dynamics on validation rollouts without teacher forcing."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_evaluation import evaluate_dynamics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-agnostic', type=Path)
    args = parser.parse_args()
    evaluate_dynamics(args.checkpoint, args.output, action_agnostic=args.action_agnostic)
    print(args.output / 'summary.json')
