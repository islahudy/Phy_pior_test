# Depth Complexity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Collect five controlled physical datasets and execute 90 depth-only inverse fits with reproducible curves.
**Architecture:** Independent experimental package; generated MuJoCo XML, immutable small datasets, standardized action regression, persistent GPU queue and audited aggregation.
**Tech Stack:** Existing MuJoCo 3.3.7, NumPy, PyTorch, matplotlib, pytest; no new dependencies.
**Spec:** `docs/superpowers/specs/2026-11-30-depth-complexity.md`

## Global Constraints

- Do not change existing src/scripts/transfer_followup assets while queues run.
- S0/S1/S2/S3/S4; width256; hidden depth1/2/3/4/6/8; seeds0/1/2; H10.
- Train1024/val256/test512 independent reset windows; matched contact quotas.
- NMSE action variance fitted only on train; 20k updates; no test selection.
- Maximum2 idle GPU workers; failures explicit; never overwrite experiment roots.

## Review Focus

- True 3D motion and stable finite integration, not padded planar features.
- Two-object samples must actually include object-object interaction.
- Replay and split isolation, including full integration state and train-only statistics.
- Changed input/source artifacts and incomplete/duplicate runs must invalidate aggregation.
- Failed workers, duplicate launch and occupied GPUs must not silently yield a successful run.

### Task 1: Simulation and controlled datasets

**Files:** Create `experiments/depth_complexity/{__init__,environment,data}.py`; test `tests/test_depth_complexity_data.py`.
**Interfaces:** `ComplexityEnv(group)` exposes reset(seed,mode), observation(), world(), effect(start,end), step(action), save()/restore(); `collect_dataset(group,root,counts)` writes NPZ+manifest; `load_dataset(root)` validates hashes and returns arrays/metadata.
- [x] Write and observe failing tests for all group DOFs/features, replay, real spatial motion, contact quotas and disjoint split IDs.
- [x] Implement generated environments, sampling, exact replay and immutable dataset metadata.
- [x] Run `.venv/bin/python -m pytest tests/test_depth_complexity_data.py -q`; expected all pass.
- [x] Run collection pilots, inspect acceptance and spatial/object-object motion; document any protocol clarification.

### Task 2: Fitting and metrics

**Files:** Create `experiments/depth_complexity/{training,reporting}.py`; test `tests/test_depth_complexity_training.py`.
**Interfaces:** `train(config,output)` consumes checked dataset, writes config/metrics/checkpoints/summary; `aggregate(root)` accepts complete validated grid and writes plots/CSV/report.
- [x] Write RED tests for NMSE, constant dimensions, exact sampling sequence, finite tiny-fit completion and rejection of corrupt/incomplete inputs.
- [x] Implement fixed-width depth model, training-only checkpoint selection, full metrics and aggregation.
- [x] Run `.venv/bin/python -m pytest tests/test_depth_complexity_training.py -q`; expected all pass.

### Task 3: Queue and execution

**Files:** Create `experiments/depth_complexity/queue.py`, `docs/depth-complexity-reproduce.md`; test `tests/test_depth_complexity_queue.py`.
**Interfaces:** `python -m experiments.depth_complexity.queue --root ROOT` exclusively registers source/config manifests, collects datasets then schedules90 fits, validates outputs and aggregates.
- [x] Write RED tests for 90 unique points, GPU exclusion, failed-worker dispatch stop, source drift and duplicate registration.
- [x] Implement persistent detached supervision, locks, failure state and progress logs.
- [x] Run new tests and whole project pytest; expected no regressions beyond known warnings/skipped GPU test.
- [x] Fresh independent final review; fix important findings with RED→GREEN.
- [x] CUDA smoke all five interfaces, launch formal queue on idle GPUs, verify actual progress and link output locations.

User has authorized implementation and execution; no further confirmation gate. Work in existing experimental feature branch with an isolated package, preserving running jobs' paths. Commit only scoped new files when verification succeeds.
