"""Collect a new immutable episode dataset, then compute gates and validate."""

import argparse
import json
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from physical_prior.collection import collect_dataset
from physical_prior.statistics import dataset_statistics
from physical_prior.validation import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/collection.yaml'))
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-dataset', type=Path, help='Required for budgets above 1000; revalidated before scaling')
    args = parser.parse_args()
    manifest = collect_dataset(args.config, args.output, args.budget, smoke_dataset=args.smoke_dataset)
    stats = dataset_statistics(args.output)
    config = yaml.safe_load(args.config.read_text())
    report = validate_dataset(args.output, replay_count=config['validation']['replay_count'])
    print(json.dumps({'output': str(args.output), 'executed_transitions': manifest['executed_transitions'],
                      'mode_counts': manifest['mode_counts'], 'collection_seconds': manifest['collection_seconds'],
                      'coverage_gates': stats['coverage_gates'],
                      'validation_passed': report['passed'], 'validation_errors': report['errors'],
                      'episodes_checked': report['episodes_checked'],
                      'contact_events_checked': report['contact_events_checked'],
                      'replay_segments_checked': len(report['replays']),
                      'validation_report': str(args.output / 'validation_report.json')}, indent=2))
    if not stats['coverage_pass'] or not report['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
