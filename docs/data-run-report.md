# 2026-11-29 collection report

Completed dataset:
`/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129`

Generation commit: `4ca905eee897c7de1557ee60e284be84675a4b71`.
Post-collection outcome audit commit: `ac81870146d3eef53067ce45fda16543fa919ae9`.
Dataset seed: 20261129. Config hash:
`34e3564accd2f906ebda708b4d8957cc8912d13b4a650146ef636a8ec28efa5d`.
Source hashes, model hash, frozen configuration and smoke provenance are in the manifest.

## Actual collection

| Quantity | Result |
|---|---:|
| Executed control transitions | 100,000 |
| D1 / D2 transitions | 20,000 / 80,000 |
| Episodes / completed HDF5 shards | 1,183 / 12 |
| State snapshots | 101,183 |
| Physics-substep robot–object contact events | 988,210 |
| Collection wall time | 529.72 s |
| Measured collection throughput | 188.78 transitions/s |
| Directory size including final audit | 233,255,171 bytes (~222.45 MiB) |
| Within-episode K=10 sliding windows | 89,353 |

Windows overlap; they are not 89,353 independent trajectories. Train/val/test
windows number 72,149 / 7,925 / 9,279. No raw RGB or task labels were collected.
Wall time is actual collection time on this shared CPU host, not an isolated
performance benchmark; validation/plot/audit overhead is outside that timer.

## Coverage gates (all passed)

| Collector | Contact interval fraction | Nontrivial 10-step motion | Translation bins |
|---|---:|---:|---:|
| D1 random motor | 6.565% | 6.165% | 8/8 |
| D2 contact-centric | 51.351% | 38.063% | 8/8 |

Nontrivial means >5 mm translation or >3° wrapped yaw. D2 exceeds the predeclared
20% thresholds and D1 on both contact and nontrivial motion. Both yaw signs occur;
D2 has 20,663 positive and 21,612 negative 10-step yaw changes exceeding 0.001 rad.
See `plots/coverage.png` and `plots/representative_rollouts.png` for actual data.

## Integrity and replay

Every episode passed shape/dtype, T+1/T alignment, CSR/contact accounting, action
scaling, timestamps, geometry classification, masks, metadata/hash and split checks.
24 initial/intermediate replay segments from 12 sampled episodes passed, including
recorded velocities, snapshot contacts and substep forces/wrenches/impulses.

| Maximum replay error | Value |
|---|---:|
| Fingertip/object position | 1.486e-8 m |
| Object yaw | 1.184e-7 rad |
| Robot joints | 1.185e-7 rad |
| Recorded velocities (mixed corresponding SI units) | 2.979e-8 |
| Contact world force | 4.767e-7 N |
| Interval impulse | 2.961e-8 N·s |

State tolerances are 1e-5 in corresponding SI units; force comparisons use
1e-5 absolute plus 1e-5 relative tolerance. These are sampled dynamic replays,
not a claim that every transition was rerun. Whole-dataset checks scanned
34,501,073 raw floating values: NaN=0, +Inf=0, -Inf=0; invalid force records=0.
Known-push, real swapped-geom-order and mutation tests cover force interpretation.
The final project test suite passed 69 tests; only Gym's infinite Box-bound notices remain.

## Splits and preserved outcomes

| Split | Episodes | D1 transitions | D2 transitions | Total |
|---|---:|---:|---:|---:|
| train | 959 | 16,400 | 64,380 | 80,780 |
| val | 95 | 1,700 | 7,080 | 8,780 |
| test | 129 | 1,900 | 8,540 | 10,440 |

Source roots and branches share splits; train-only raw normalization is saved
separately. This is random holdout, not held-out-physics OOD evaluation.
No invalid-state/numerical failures occurred in this run. Nevertheless 141
episodes with no contact and 393 with near-zero endpoint effect were retained.
These categories may overlap; they are not automatically invalid or successful
expert trajectories. `outcomes.jsonl` and `audit_summary.json` contain the full
split × collector counts, termination reasons and contact establishment/loss.

There are 76 counterfactual groups, each with three distinct action sequences
from an identical intermediate source snapshot and randomized model. 70/76 show
at least one response difference above 1e-5 m or rad; 205 pairs show a difference,
130 exceed the nontrivial-motion thresholds. Equal responses in six groups are
retained. These are observed simulation differences and basic finite/valid checks,
not a claim of learned causality or real-world physical feasibility.

## Smoke history and scope

The initial 1k smoke (`smoke_v1_20261129`, commit `d2b7336`) failed direction
coverage and was preserved. World approach directions were then stratified and
exploration speed calibrated, without relaxing any gate. The second 1k smoke
(`smoke_v1_20261129_calibrated`, commit `4ca905e`) passed all gates and 24 replay
segments; the 100k command recomputed/revalidated it before creating its output.
Formal collection therefore executed 102,000 transitions including both smoke
runs. Small development/unit-test trajectories are separate and not counted as
training data; a 400-step integration artifact remains under `/tmp` as recorded
in `progress.md`. Data directories were not overwritten.

The object uses a strict planar, separable MuJoCo dry-friction approximation as
documented in `environment.md`; it is not exact 3D tabletop friction. No PPO,
Flow Matching, downstream expert or model training was started.
