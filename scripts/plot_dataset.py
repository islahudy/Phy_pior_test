import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.statistics import dataset_statistics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute descriptive coverage and train-only normalization')
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    result = dataset_statistics(args.dataset)
    print(json.dumps(result['coverage_gates'], indent=2))
