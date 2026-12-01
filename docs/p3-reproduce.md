# P3 reproduction and monitoring

**Status as of 2026-12-01:** all 9 formal runs are complete. The subsequent 18-job matched comparison is also complete; see the [current results summary](physical-prior-summary-2026-12-01.md) and [follow-up guide](transfer-followup-reproduce.md). Commands below document the original execution. Existing formal output directories must not be relaunched or overwritten.

Run from `/home/xxxiang/Project/phy_pior`. The protocol is [p3-protocol.md](p3-protocol.md). P3 is the approved three-arm independent-concat pilot, not the original shared-encoder B4/B5 experiment. All output directories are exclusive. Preserve old outputs; do not overwrite a failed/smoke run.

CPU/simulator interpreter: `.venv/bin/python`; CUDA interpreter: `/data1/xxxiang/uv_envs/physical-prior-p2/bin/python`. The same P2 overlay environment is reused; package source/dependency limitations remain as documented in [p2-reproduce.md](p2-reproduce.md). GPU commands require the host's driver access outside the filesystem sandbox.

## Banks and audit

```bash
.venv/bin/python scripts/physical_task.py prepare --dataset /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129 --output runs/physical_v2/p3/data --exclude-bank runs/physical_v2/p2/expert_bank --exclude-bank runs/physical_v2/p2/expert_bank_v1_failed --exclude-bank runs/physical_v2/p2/expert_bank_v2_development
.venv/bin/python scripts/physical_task.py audit --data runs/physical_v2/p3/data --output runs/physical_v2/p3/expert_audit_v2.json
```

Banks have10/20/100 full episodes,200steps each,seedbases2000000/3000000/4000000. Actual reset seeds, source/model hashes, complete raw expert traces and train-only normalizers are preserved. The audit replays all200actions, verifies initial and subsequent states and length, reports the P3 five-frame1cm criterion, final5mm criterion, and historical P2 step160 final5mm criterion. Expert trajectories in test are only an audit/reset reservoir, never policy training labels.

## Formal grid

Check `nvidia-smi` immediately before selecting GPU IDs. The launcher uses at most one worker per chosen GPU and runs all nine method/seed pairs. Each worker trains, selects on20validationepisodes every500updates, then evaluates the selected checkpoint once on100held-outinitialstates. Completed results aggregate automatically. The background supervisor persists after the interactive turn ends.

```bash
.venv/bin/python scripts/run_physical_p3.py --gpus 0 1 --detach
cat runs/physical_v2/p3/status.json
tail -n 5 runs/physical_v2/p3/supervisor.log
tail -n 2 runs/physical_v2/p3/B0-direct_seed0.log
```

Source files, base config, input banks, normalization files and pretrained inverse checkpoints are hash-pinned at launch and checked before/after queued jobs. Do not edit `src/`, Python scripts, config, data or P2 checkpoints while this queue runs. Changes to these assets cause an explicit failed state instead of silently mixing versions. Status and per-job logs distinguish queued/training/evaluating/complete/failed. Checkpoints are saved every500updates; this trainer does not yet promise exact resume. An interrupted run requires a separately named rerun and an explicit revised launch manifest.

Equivalent individual command:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python scripts/physical_task.py train --method A-frozen-direct --seed 0 --inverse-checkpoint runs/physical_v2/p2/d5_seed0/best_inverse.pt --output runs/physical_v2/p3/A-frozen-direct_seed0
.venv/bin/python scripts/physical_task.py evaluate --checkpoint runs/physical_v2/p3/A-frozen-direct_seed0/best.pt --output runs/physical_v2/p3/A-frozen-direct_seed0/test
```

Use `B0-direct` or `B6-direct` without `--inverse-checkpoint` for scratch variants. Every method consumes the same10trainingepisodes and task normalization. P0 support ranges are used only for evaluation diagnostics of predicted effects, never to normalize or train scratch networks. Scratch hierarchy has more trainable parameters; report counts rather than claiming capacity matching. The frozen group consumes additional task-free pretraining and retains P2's failed G3 history.

## Outputs and checks

- `data/manifest.json`: immutable split/data identity; `normalizers.json` fit only on task training windows.
- Each run: `config.json`, `provenance.json`, `metrics.jsonl`, `last.pt`, `best.pt`, `summary.json`.
- Each `test/`: `summary.json` and full `trajectories.npz`, with actual executed lengths; padding is not evaluated.
- `aggregate/summary.json`, `pilot.png/svg`: paired final success, seed SD and episode/seed bootstrap, validation learning curves. Aggregator refuses missing/mixed runs, incomplete validation schedules, wrong episode counts, changed sources and missing/tampered trajectories.
- `runs/physical_v2/p3/progress.md`: implementation and review ledger. Smoke outputs are explicitly separate and use only validation, never final test.

```bash
.venv/bin/python -m pytest -q
```

User-requested width/depth reconstruction-error curves are separately specified in [inverse-capacity-plan.md](inverse-capacity-plan.md); they do not modify this P3 grid and are not launched as part of it.
