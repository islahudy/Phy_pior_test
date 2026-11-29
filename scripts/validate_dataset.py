import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.validation import validate_dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate schema, contacts, lineage and physical replay')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--replay-count', type=int, default=12)
    args = parser.parse_args()
    report = validate_dataset(args.dataset, replay_count=args.replay_count)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 2)
