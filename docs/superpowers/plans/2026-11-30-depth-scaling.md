# Depth Data Scaling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run nested1K/8K/64K data scaling with validation early stopping and sealed final-test evaluation.
**Architecture:** New independent package reuses frozen simulator/model helpers; sharded balanced datasets; split-specific loaders; validation-selected training; all-run selection freeze before test; persistent queue and plots.
**Tech Stack:** Existing MuJoCo, NumPy, PyTorch, matplotlib, pytest; no dependency changes.
**Spec:** `docs/superpowers/specs/2026-11-30-depth-scaling.md`

## Global Constraints

- Preserve all old experiments and report files; work in current feature checkout via isolated new package.
- Five scenes, widths256, depths1/2/3/4/6/8, seeds0/1/2, sizes1024/8192/65536:270 fits.
- Fixed new validation4096/test8192; no test arrays in training; all model selections frozen before test.
- Core1024 train-only fixed normalization; independent reset namespace and nested balanced prefixes.
- Max4CPU and2GPU workers; no overwrites, hidden retries or silent failed points.

## Review Focus

- Leakage through episode IDs, nested prefixes, normalization or test-based early stopping.
- Patience/min_delta behavior, actual best checkpoint, budget-ended vs early-stopped status.
- Large-pool evaluation batching and finite metrics; variable stopping must not break sampling comparisons.
- Final-test release before all270 valid immutable selections, or changed models after release.
- Duplicate queues, occupied GPUs, missing artifacts, worker failures and complete-grid aggregation.

### Task 1: Sharded nested datasets

**Files:** new `experiments/depth_scaling/{__init__,data}.py`, `tests/test_depth_scaling_data.py`.
**Interfaces:** `collect_group(config,output)`; `load_split(root,split,n=None)` train/validation only; `load_test(root)` evaluation-only; `normalizers(root)`.
- [x] RED: split-independent IDs, balanced nested prefixes, exact shard replay, fixed core normalization, corrupt shard and overwrite rejection.
- [x] Implement collection/manifests/split loaders using frozen environment and sampler.
- [x] Run `.venv/bin/python -m pytest tests/test_depth_scaling_data.py -q`; all pass; small real simulations across five scenes.

### Task 2: Early stopping and validation selection

**Files:** new `experiments/depth_scaling/training.py`, `tests/test_depth_scaling_training.py`.
**Interfaces:** `EarlyStopping.update(value,step)`; `train(config,output)`; `validate_training(path,expected,sources)`.
- [x] RED: improving/plateau/tiny-improvement patience, nonfinite metrics, true validation minimum, test absent during training, batched metrics, common sampling prefix.
- [x] Implement fixed core normalization, chunked evaluation, validation-best checkpoints and explicit stopping metadata.
- [x] Run new training tests; CPU and GPU smoke with meaningful loss improvement.

### Task 3: Frozen test release and persistent execution

**Files:** new `experiments/depth_scaling/{evaluation,reporting,queue}.py`, `tests/test_depth_scaling_execution.py`, `docs/depth-scaling-reproduce.md`.
**Interfaces:** `register`, `freeze_selection`, `evaluate_selected`, `aggregate`; module queue CLI.
- [x] RED:270-grid identity, no test before all fits, hash tampering, complete-grid statistics, failed dispatch and duplicate registration.
- [x] Implement CPU collection/GPU fitting/test phases, input binding, automatic PNG/SVG/CSV/report.
- [x] Full project pytest; independent final read-only review and RED→GREEN fixes.
- [x] Start formal persistent queue; verify actual CPU collection progress and preservation of old source hashes.

User selected the scale plan; implementation and execution continue without repeated confirmation. Runtime ledger: `runs/physical_v2/depth_scaling_development/progress.md`.
