# Reproduce the independent-concat P0/P1 pilot

Run from the repository root with the existing locked `.venv`; no new dependencies are required. All output directories below must be new. Raw dataset files are read-only.

```bash
.venv/bin/python scripts/build_split_indices.py --dataset /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129 --output runs/physical_v2/p0
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/train_physical.py --output runs/physical_v2/overfit_seed0 --overfit-samples 256 --max-steps 2000 --validation-interval 100
.venv/bin/python scripts/train_physical.py --output runs/physical_v2/seed0 --seed 0
.venv/bin/python scripts/train_physical.py --output runs/physical_v2/agnostic_seed0 --seed 0 --action-agnostic
.venv/bin/python scripts/evaluate_dynamics.py --checkpoint runs/physical_v2/seed0/best_forward.pt --action-agnostic runs/physical_v2/agnostic_seed0/best_forward.pt --output runs/physical_v2/dynamics_seed0
.venv/bin/python scripts/evaluate_inverse.py --checkpoint runs/physical_v2/seed0/best_inverse.pt --output runs/physical_v2/inverse_seed0 --count 200 --seed 0
```

Repeat the four main training/evaluation commands with training seeds1/2 and corresponding output names; retain inverse evaluation seed0 to share evaluation windows. Config defaults are in `configs/physical_p1.yaml`. The overfit run uses seed0 by default.

Resume a trusted local `last.pt` into a fresh directory using the exact original config and command-line overrides, plus `--resume <path> --max-steps <new-budget>`. Extending a run requires a saved step on the scheduled validation boundary, so extra off-grid final validation cannot change checkpoint selection. No optimizer/RNG is attached to inference-only best checkpoints. `torch.load` uses trusted pickle checkpoints; do not load untrusted external files.

Artifacts: P0 audit.json, split_horizon.npy, normalizers_horizon_dim.json; each training run has resolved config.json, provenance.json, sampled pool indices, metrics.jsonl, last.pt, independently selected best checkpoints and summary.json. Evaluation emits summary.json and per-window windows.jsonl; inverse also emits transitions.npz. Every result records dataset fingerprint and checkpoint hash. Test evaluation is intentionally absent from the pilot CLI.

Aggregate after all three evaluation pairs exist:

```bash
.venv/bin/python scripts/aggregate_physical.py --output runs/physical_v2/aggregate
```
