# Inverse capacity automatic queue implementation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. User authorized implementation and automatic execution after P3; do not ask again.

**Goal:** Execute the approved54-run capacity plan automatically after successful P3 completion, with reproducible reconstruction curves and representative simulator diagnostics.
**Architecture:** New `experiments/inverse_capacity/` package, outside P3's frozen `src/` and `scripts/` hashes. Reuse LearningData, replay, normalization and artifact helpers without editing them. Independent detached supervisor checks P3 success, pins all capacity assets and schedules at most two idle GPUs.
**Tech Stack:** Existing Python3.12, CUDA Torch2.7.1 and CPU Torch2.9.1/MuJoCo environment.
**Spec:** [capacity plan](../../inverse-capacity-plan.md).

## Global constraints

effect-only5 vs state+effect23 -> H10x3; widths64/128/256/512/1024 atdepth3; depths1/2/3/4/6 atwidth256;9distinctarchitectures x2inputs x3seeds. Inverse-only MSE,20kupdates,batch256,AdamW3e-4/1e-4,clip1,validation500. No test evaluation; train72149/val7925 frozen windows and train-only normalization. Seed0all18complete beforeseed1/2. At most2GPUjobs, selectutil<=10% andfree>=4GiB, onejob/GPU. Failed prerequisite or changed assets block dependent jobs; no overwrite or automatic silent reruns.

## Review focus

1. New code must not change P3 frozen asset set or source provenance.
2. Same-window sampling sequence must be independent of network initialization/size; exact train-only normalizers and split hashes.
3. Metrics must include all windows, physical units, qualified strata and episode-based uncertainty; references use training-only action mean.
4. Queue starts only after all9P3jobs plus valid final aggregation, and records failures/idle waiting without duplicate launches.
5. Final plots require all54matchingruns; CPU simulation uses exact paired restores and fixed representative configurations.

### Task1: model, grid and metric tests
- [ ] Tests for exact parameter counts, effect-only independence of state, 54uniquejobs, paired sampler digest, per-step/window/episode metrics.
- [ ] Implement model.py and metrics.py, shared immutable grid/protocol helpers; run focused tests.

### Task2: trainer, replay diagnostics and report
- [ ] Tests for tiny CPU training, immutable outputs, train/validation identity and best-checkpoint selection; two-update CUDA smoke at most after P3 or on an otherwise idle separate GPU.
- [ ] Implement training.py using independent sampler; fulltrain/val final reconstruction, trainmean/zero refs, selected and last errors. Every500update train-curve uses fixed4096trainingwindows (or all ifsmaller), finaltrain metrics useallwindows.
- [ ] Representative replay configs perinput/seed: width64depth3,256depth3,1024depth3; reuse fixed seed0 stratified validationwindows. Record achieved effect and allactions/states.
- [ ] Aggregate all54runs to JSON/CSV/PNG/SVG/Markdown with seedSD and episode-group bootstrap; validate complete grid and source/budget consistency.

### Task3: dependency queue and launch
- [ ] Tests for running/failed/dead/successfulP3 gates, insufficientGPUresources, pinmutation, seed0barrier, subprocessjobfailure and no duplicate queue.
- [ ] Pin current P3 launch identity and capacity code/config/P0artifacts; detached supervisor polls30s whilewaiting, boundedGPUscheduler thereafter; aggregateonlyoncomplete54.
- [ ] Fresh independent review, fix substantive findings with regressions, fullCPU suite, preserve existing valid P3 test evidence.
- [ ] Commit, launch durable waiting supervisor outside sandbox (GPUaccess), verify status and healthy P3; report actual queued state and paths.
