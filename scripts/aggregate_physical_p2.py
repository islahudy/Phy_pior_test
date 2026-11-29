"""Aggregate completed P2 runs and emit explicit gate decisions and rollout plots."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_p2_reporting import aggregate_p2

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate_p2(args.root, args.output)
    print(args.output / 'summary.json')
