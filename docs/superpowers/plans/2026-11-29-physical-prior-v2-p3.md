# P3 transfer pilot implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax for tracking.

**Goal:** Implement, validate and launch the approved three-arm, ten-demonstration L1 transfer pilot.
**Architecture:** Reuse independent expert, simulator snapshots, P2 inverse and training utilities. Add separate task data, task policy, rollout evaluator, trainer and aggregation modules. Keep P2 behavior unchanged by default.
**Tech Stack:** Existing Python 3.12 / NumPy / MuJoCo 3.3.7 / PyTorch CPU and CUDA environments.
**Spec:** [P3 protocol](../../p3-protocol.md), recording the user's approved preceding design and concrete implementation choices.

**User addition:** [inverse capacity curves](../../inverse-capacity-plan.md) are planned separately: world-effect-only -> H10 actions, with current state+effect as an information-control comparison; sweep width and depth and report reconstruction errors. This does not change or expand the running P3 grid.

## Global constraints

H10, execution stride10; 10/20/100 disjoint train/validation/test episodes; seeds0/1/2; 20k updates; validation500; width256; task input25; effect5; action30. Test is excluded from all fitting/selection. Preserve P2 G3 failure and original artifacts. No shared encoder or learned-forward teacher. Work in the existing checkout on feat/physical-v2-p3, using valid P2 baseline tests per user instructions. User already authorized implementation; no repeated design approval.

## Review focus

1. Episode/reset/hash separation, train-only normalizers and no padded windows.
2. Frozen inverse parameters/buffers immutable; correct standardized effect units and teacher/deployment separation.
3. Success requires five successive control observations, nonfinite/termination counted, expert replay reproduces actual states.
4. Checkpoint selection uses only validation and equal budget; checkpoint/bank mismatches rejected.
5. Paired aggregation and bootstrap use episodes/seeds rather than overlapping windows; incomplete runs cannot look complete.

### Task 1: task demonstration banks and data
Files: `physical_expert.py` (optional episode length, default unchanged), new `src/physical_prior/task_data.py`, `tests/test_task_data.py`.
Interfaces: `prepare_task_data(dataset, output, counts=(10,20,100), seeds=(2000000,3000000,4000000), excluded_banks=())`; `TaskData(root)` exposes `bank(split)`, `batch(split)`, `normalizers`, `fingerprint`, `manifest`.
- [ ] Write and run failing tests for disjoint actual reset seeds, unchanged default expert length, windows respecting length, and train-only normalizers/hash guard.
- [ ] Implement independent banks with hashes; test mutations to validation cannot alter fitted normalization; reject overlapping banks before training.
- [ ] Run `pytest tests/test_task_data.py tests/test_physical_p2_expert.py -q`; commit.

### Task 2: task networks and losses
Files: new `src/physical_prior/task_model.py`, `tests/test_task_model.py`.
Interfaces: `TaskPolicy(method, normalizers, width=256, inverse=None)`, `forward(state,goal) -> actions[B,10,3]`, `effects(state,goal) -> [B,5]`; `task_losses(policy,batch)`; immutable frozen inverse copied without unused forward net.
- [ ] Write and run failing tests for output bounds, gradient flow, teacher/deployment separation and frozen buffers/weights.
- [ ] Implement B0-direct / A-frozen-direct / B6-direct with specified losses and parameter accounting.
- [ ] Run `pytest tests/test_task_model.py -q`; commit.

### Task 3: paired simulator evaluation and training
Files: new `task_evaluation.py`, `task_training.py`, `scripts/physical_task.py`, `configs/physical_p3.yaml`, `tests/test_task_training.py`.
Interfaces: `evaluate_task(policy,data,split,output=None)`; `train_task(config,output)` writes last/best checkpoint, immutable config/provenance and validation learning curves; `evaluate_checkpoint(checkpoint,output)` runs held-out test only.
- [ ] Write and run failing tests for five-frame success, invalid/nonfinite failure, full expert replay, no expert input, frozen updates, validation selection and exclusive outputs.
- [ ] Implement GPU training with CPU simulator validation copy, explicit CUDA availability, reproducible RNG, train-only stats, role/hash-bound checkpoints. Last checkpoint retains optimizer/RNG for audit; no untested resume promise.
- [ ] Run focused tests, full CPU suite, CUDA smoke for all three methods; commit.

### Task 4: aggregate, review and launch
Files: new `task_reporting.py`, `scripts/run_physical_p3.py`, `tests/test_task_reporting.py`, `docs/p3-reproduce.md`, `docs/progress.md`.
- [ ] Test missing/mixed runs rejected and paired episode bootstrap, then implement summary/learning curves and bounded two-GPU job queues.
- [ ] Independent whole-branch review per executing-plans skill; fix substantive findings and verify affected checks.
- [ ] Freeze source/config/data, inspect current GPU availability, launch nine formal jobs (one worker per selected GPU), each followed by final test. Preserve logs/PIDs/status and aggregate only after all succeed.
- [ ] Verify actual training progress and process health; report launch or completed results accurately, with reproducible commands and limitations.
