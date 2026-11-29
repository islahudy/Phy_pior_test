import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.validation import replay_episode

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Restore a recorded snapshot and replay its actions')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    report = replay_episode(args.dataset, args.episode, start=args.start)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 2)
