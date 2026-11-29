"""Build independent L1 expert bank or evaluate frozen chunk controllers against it."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from physical_prior.physical_expert import build_expert_bank, evaluate_expert, evaluate_goal_feedback

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'evaluate', 'feedback'))
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=900000)
    args = parser.parse_args()
    if args.mode == 'build':
        if args.dataset is None:
            parser.error('--dataset required')
        result = build_expert_bank(args.dataset, args.output, args.count, args.seed)
    else:
        if args.bank is None or args.checkpoint is None:
            parser.error('--bank and --checkpoint required')
        function = evaluate_goal_feedback if args.mode == 'feedback' else evaluate_expert
        result = function(args.checkpoint, args.bank, args.output)
    print(args.output / 'summary.json')
