# Transfer Follow-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Launch audited oracle diagnostics, matched joint-training comparisons, and gated forward-gradient reference comparisons.

**Architecture:** An independent experiment package imports the unchanged physical/task utilities. Separate models, rollout diagnostics, training, reporting and durable queue modules preserve existing running sweeps.

**Tech Stack:** Existing Python 3.12, PyTorch, NumPy, MuJoCo, pytest and matplotlib environments.

**Spec:** `docs/transfer-followup-protocol.md` (user-approved conversation plan, concretized without a new permission gate).

## Global Constraints

- Never change `src/**/*.py`, `scripts/*.py`, `experiments/inverse_capacity/*.py` or existing run assets while capacity runs.
- Reuse P3 10/20/100 disjoint banks, H10 and seeds 0/1/2; test data never trains or selects models.
- Exact counts, losses, normalization conversion, gradient gate and simulator budgets are in the protocol.
- Exclusive run roots, detached supervisor, source/data hashes, failures visible; no automatic retry/resume.

## Review Focus

- Transferred inverse must preserve its mapping under new normalization, including unnormalized contact.
- Reference correction must use actual state, wrap yaw, and not cross episode ends.
- Forward loss must reach policy parameters while frozen model/inverse parameters remain unchanged.
- Online replay must exclude invalid/partial chunks and contain no held-out resets.
- Scheduler must reject duplicate ownership, changed assets and failed prerequisites; failed scientific gates must never silently vanish from reports.

### Task 1: Models and data interfaces

**Files:** `experiments/transfer_followup/{__init__,models,data}.py`, `tests/test_transfer_models.py`.
**Interfaces:** `JointPolicy(normalizers, width, inverse=None)`; `ReferencePolicy(...)`; `effect_tensor(a,b)`; `rollout_forward(model,state,actions)`; `training_batch(data,split)`.

- [ ] Write tests for normalization equivalence, matched initialization, frozen gradient paths, relative yaw/reference and full H10 windows. Observe RED.
- [ ] Implement independent goal/reference heads, inverse conversion and differentiable rollout. Observe GREEN.

### Task 2: Simulator diagnostics and replay

**Files:** `experiments/transfer_followup/{evaluation,diagnostics}.py`, `tests/test_transfer_diagnostics.py`.
**Interfaces:** `evaluate(policy,data,split,output=None,mode=...)`; `oracle_job(...)`; `gradient_gate(...)`; `collect_online(...)`.

- [ ] Write tests for actual-state feedback, complete replay, invalid/partial accounting, exact online budgets and train-only resets. Observe RED.
- [ ] Implement shared evaluation, local oracle, continuous oracle and paired simulator gradient gate. Observe GREEN.

### Task 3: Matched training and online correction

**Files:** `experiments/transfer_followup/training.py`, `tests/test_transfer_training.py`.
**Interfaces:** `train(config,output)`; `load_policy(checkpoint)`; saved selected checkpoints and full curves.

- [ ] Test tiny CPU goal/reference runs, gradient updates, checkpoint binding, forward-only updates and online artifact counts. Observe RED.
- [ ] Implement paired sampling, validation selection, reference replay/model alternation, immutable provenance and one final test. Observe GREEN.

### Task 4: Queue, report and launch

**Files:** `experiments/transfer_followup/{queue,reporting}.py`, `tests/test_transfer_queue.py`, `docs/transfer-followup-reproduce.md`.
**Interfaces:** exclusive `enqueue(root)`; asset verification; CPU/GPU dependencies; separate goal/reference aggregate tables and curves.

- [ ] Test scientific-gate blocking vs process failure, capacity dependency, duplicate ownership, asset changes and aggregation completeness. Observe RED.
- [ ] Implement detached queue and evidence-bound reports; run targeted suite and full project suite.
- [ ] Obtain one fresh whole-change review, fix substantive findings with regression tests, commit, then launch and verify live progress.
