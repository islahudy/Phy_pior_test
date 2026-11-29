"""Aggregate the three P1 validation seeds and generate standalone plots."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_reporting import aggregate_results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/physical_v2'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate_results(args.root, args.output)
    print(args.output / 'summary.json')
