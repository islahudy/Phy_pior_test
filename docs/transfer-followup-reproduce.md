# Transfer follow-up reproduction

**Status as of 2026-12-01:** all 18 jobs are complete (12 policy training jobs, 3 oracle jobs and 3 gradient gates). Pretrained joint adaptation averaged 71.3% task success versus 76.3% from scratch; forward-assisted reference training averaged 51.0% versus 50.3% for reference BC. Neither matched comparison supports a stable positive benefit. See the [current summary](physical-prior-summary-2026-12-01.md) for uncertainty, interfaces and limitations. Queue/dependency descriptions below record the execution protocol, not pending work.

Protocol: [transfer-followup-protocol.md](transfer-followup-protocol.md). The user approved implementation and launch on 2026-11-30. The new package is outside every existing capacity-pinned source glob; existing runs are preserved.

Register the durable queue once, from the project root, in the host environment with GPU-driver access:

```bash
.venv/bin/python -m experiments.transfer_followup.queue
```

Default root: `runs/physical_v2/p3_followup`. Never re-register it. Registration refuses an existing launch manifest; supervision has a lifetime lock and refuses an existing status file. There is no automatic resume/retry. An interrupted run needs a separately named root and explicit investigation.

The 18 jobs comprise three oracle jobs, three gradient-gate jobs, six terminal-goal training jobs and six conditional reference-policy jobs. Each oracle job includes full expert replay, local inverse execution, continuous fixed-effect execution and continuous actual-state feedback. Local and task success use different criteria; the reports label both. Diagnostics run on CPU immediately. GPU jobs wait for successful completion and integrity verification of the existing 54-run capacity experiment. The supervisor then chooses idle GPUs (<=10% utilization, >=4 GiB free), at most two jobs, one per GPU. The goal comparison completes before reference training. A failed gradient gate blocks both reference arms for that seed and is retained in the aggregate; process failures stop further dispatch.

```bash
cat runs/physical_v2/p3_followup/status.json
tail -n 10 runs/physical_v2/p3_followup/supervisor.log
tail -n 3 runs/physical_v2/p3_followup/pretrained_joint_s0.log
```

Outputs:

- `launch.json`, `configs/*.json`: frozen sources, data, pretrained checkpoints and budgets.
- `oracle_s*/`: local full traces/window rows, replay audit and continuous three-mode task results.
- `gate_s*/`: paired before/after simulator traces, world-model predictions and preregistered gate decision.
- Training directories: config/provenance, full validation curves, last/best checkpoints, full held-out test traces and hash-bound summary.
- Reference training: all online partial/valid chunks under `online/`, collection budgets and seeds under `collections.json`, and selected forward state in `best.pt`.
- `aggregate/summary.json`, `report.md`, `learning_curves.png/svg`, `loss_curves.png/svg`: separate terminal-goal/reference results, held-out failure/error metrics, oracle local/continuous results, paired uncertainty, explicit blocked jobs and source artifacts.

The new queue pins `src/**/*.py`, `scripts/*.py`, `experiments/transfer_followup/*.py` and the protocol document. Do not modify those paths or its input/config assets while it is active. Capacity source files are never modified by this experiment. Other docs/tests and the ignored progress ledger may be updated. Registration verifies inputs against historical P3 launch assets and P2 checkpoint evidence before recording new hashes. `best.pt` is validation-selected; `last.pt` is explicitly terminal training state and is rejected by the selected-policy loader.

Known minor limitation: a worker failure is recorded in `status.json` and stops dispatch, but that particular supervisor return currently has exit code zero. Monitor the durable state, not only the supervisor exit code.

CPU interpreter: `.venv/bin/python`. CUDA interpreter: `/data1/xxxiang/uv_envs/physical-prior-p2/bin/python` (existing P2 overlay; same portability limitations). No dependencies installed. Verification:

```bash
.venv/bin/python -m pytest tests/test_transfer_models.py tests/test_transfer_diagnostics.py tests/test_transfer_training.py tests/test_transfer_queue.py -q
.venv/bin/python -m pytest -q
```
