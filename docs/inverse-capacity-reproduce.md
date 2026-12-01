# Capacity queue after P3

**Status as of 2026-12-01:** all 54 formal training runs and the prescribed diagnostics are complete. Adding current state reduced validation action MSE from 0.02233 to 0.01347 at width 256 / depth 3; additional width gave limited improvement. See the [results summary](physical-prior-summary-2026-12-01.md). The P3 wait described below is historical; do not register the completed formal root again.

The user authorized automatic execution after P3. The [experiment plan](inverse-capacity-plan.md) defines54runs and reconstruction/simulator metrics. The implementation lives entirely under `experiments/inverse_capacity/`; P3's pinned `src/` and `scripts/` remain unchanged.

## Register and monitor

From `/home/xxxiang/Project/phy_pior`, with host GPU driver visibility:

```bash
.venv/bin/python -m experiments.inverse_capacity.queue
cat runs/physical_v2/inverse_capacity/status.json
tail -n 10 runs/physical_v2/inverse_capacity/supervisor.log
```

Registration creates54immutableconfigs, `launch.json`, `supervisor.pid` and a durable detached supervisor. Repeated registration or a second `--supervise` cannot overwrite an existing supervisor/status. It persists beyond the interactive turn; machine shutdown would interrupt it. No automatic retry or recovery is claimed.

The initial state is `waiting_p3`. The supervisor checks every30seconds that the recorded P3 supervisor is alive, or that P3 has completed all9jobs and produced a fully bound aggregate (all54inputartifacts, seeds0/1/2,100evaluationresets, all3methods, plots). After successful verification it starts capacity training. Failed/missing P3, changed assets or incomplete artifacts produce `blocked` with a reason, not an automatic bypass.

GPU selection checks current `nvidia-smi` memory/utilization: at least4096MiB free and <=10% utilization; at most2activejobs and1job/GPU. Seed0's18architectures must all succeed before seeds1/2start. Failed jobs remain in status and logs; queued jobs are not silently continued or omitted from plots. CPU simulator diagnostics follow the18predeclared representative runs. No capacity CUDA run is started before P3 succeeds.

Do not change pinned Python sources, job configs or P0 artifacts while this queue is waiting/running. Both file hashes and file inventory are checked at dispatch; a new Python source file in a pinned directory is detected as well. Original datasets are read-only and checked again by LearningData for each run. Raw task-free data are not augmented by this experiment; task experts are not used.

## Reproducibility

Same CUDA interpreter as P2/P3: `/data1/xxxiang/uv_envs/physical-prior-p2/bin/python` (Torch2.7.1+cu128); CPU simulator/evaluation uses `.venv/bin/python` (Torch2.9.1+cpu). See [P2 environment limitations](p2-reproduce.md); no dependency installation was required. All models are inverse-only SiLU MLPs with tanh output and independent CPU-generator minibatch sampling. The final sampler digest must match across all architectures for the same seed. Early-selected checkpoints retain the sampler digest at their actual selected update, rather than the final update.

An individual generated job command is:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python -m experiments.inverse_capacity.training --config runs/physical_v2/inverse_capacity/configs/effect_only_w256_d3_s0.json --output runs/physical_v2/inverse_capacity/effect_only_w256_d3_s0
```

Use exclusive new output directories. `last.pt` retains optimizer/sampler state for audit, but this experiment does not yet promise exact interrupted-run resume. Fulltrain/val metrics for best and last checkpoints are distinct from the fixed4096-window training curve diagnostic. All final tables preserve zeros/train-mean references, timestep errors, strata counts and episode-group bootstrap intervals. Time and peak CUDA memory are measured; equal20k updates are not equal compute.

## Outputs

- `status.json`: waiting/running/aggregating/complete/failed/blocked and each job's state, PID/GPU/timestamps.
- Each job: config/provenance, metrics.jsonl, best.pt/last.pt, fullsplit per-window error artifacts and summary.json.
- Representative width64/256/1024,depth3: diagnostic summary and fullpairedtrajectories, fixed validation window digest, all-step recorded-action replay tolerance1e-6; failed replay prevents completion.
- `aggregate/runs.csv`, `summary.json`, `report.md`: all54runs, seed means/SD, provenance and simulator evidence.
- `aggregate/capacity_error.png/svg`: width/depth/parametercount vs reconstruction error.
- `aggregate/learning_curves.png/svg`: update/time learning curves and train-validation gap.

Tests:

```bash
.venv/bin/python -m pytest tests/test_inverse_capacity.py tests/test_capacity_queue.py -q
.venv/bin/python -m pytest -q
```

The implementation includes a real tiny CPU training/replay check, exact early-selection sampling audit, a complete synthetic54-run report/plot check, a successful hash-bound9-run P3 dependency check, and regressions for duplicate supervisors, partial aggregates, source additions, invalid replay and missing artifacts. Formal CUDA training subsequently completed after the P3 dependency passed.
