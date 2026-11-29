# P2 execution pilot

Approved scope: independent direct-concat networks; existing V2 P2 and its execution gates.
Base: `40b77e8`. Work on `feat/physical-v2-p2` in the current checkout.

1. Extend inverse to H=10, D=3/5; forward remains one-step, supervised on every underlying window transition. Add explicit CPU/CUDA device support with reproducible resume and CPU-loadable checkpoints. Preserve P1 APIs and results.
2. Add validation-only paired simulator intervention (100 starts × five alternatives, H=1/10) and H=10 achieved-effect execution (contact/approach/reposition/idle strata). Record complete trajectories, failures, source groups, and all action bounds. No evaluation data enter training.
3. Establish an independent scripted L1 expert bank with held-out new resets, measured task success, and complete approach/push/retreat trajectories. Evaluate expert-effect windows and continuous replay of reference commands without state resets, explicitly privileged diagnostics. Do not claim a learned task policy or L2/L3 evidence.
4. Run three training seeds and matched D=3/5 budgets; reuse the already validated P1 forward checkpoints for the initial intervention test. Run matched H=10 forward/action-agnostic models for final G1. Prefer a lightly occupied GPU if a short benchmark supports it.
5. Aggregate G0–G3, coverage, continuous errors, success/failure rollout plots; write actual results and reproduction commands. Full tests and one independent final review.

## Fixed protocol

- H=10 means 0.5 s, 30 bounded actions, open-loop stride10; no shrinking-horizon reinterpretation.
- Architecture: state18+effectD → 256×3 SiLU → 30 tanh; no encoder sharing.
- AdamW 3e-4, weight decay1e-4, batch256,20k steps, validation every500, separate clipping1; seeds0/1/2.
- Uniform eligible training windows. Each joint update processes 2560 underlying transitions and256 inverse windows. Normalizers remain train-only.
- Effect tolerances remain object5mm/yaw5deg/EEF10mm; D3 ignores unspecified EEF in success. Report object-motion and EEF-motion subsets separately.
- Reference categories: contact if any interval contact; otherwise approach if EEF-object distance decreases by>2mm; otherwise reposition if EEF moves>2mm; remaining idle. Gate categories need≥50 windows and≥10 source groups.
- All gate iteration uses validation. Test split remains sealed. Task expert diagnostics are independent of physical training and explicitly oracle.
- GPU work must not stop or alter other users' processes. Record selected GPU, CUDA/Torch versions and actual training time.

## Review focus

H-step supervision coverage, CPU/CUDA resume state, paired restoration and physics, early termination, 3D success semantics, evaluation/training separation, source-group counts, and honest incomplete/failed gate reporting.

## Recorded pilot decisions before formal expert evaluation

- Formal bank seed block900000 is disjoint from expert-development block700000 and physical-data actual reset seeds. Freeze centered world-x leftward6cm PI expert before opening this new bank; retain all100 resets and failures.
- Expert and continuous oracle task diagnostic: final object position within5mm at160controlsteps. This is an explicitly narrower P2 diagnostic, not V2's later200-step/five-consecutive-frame1cm task protocol. H10 achieved-effect tolerances remain unchanged.
- G2 overall success uses post-stratification to natural validation regime frequencies; raw balanced sample means remain descriptive. Sufficient-stratum rules unchanged.
- All P2 training uses the same CUDA PyTorch2.7.1 environment; CPU evaluation retains P1 Torch2.9.1 and exact MuJoCo3.3.7/numpy2.2.6. P1/P2 comparisons do not claim backend-controlled numerical equivalence.

## Exploratory goal-feedback diagnostic

After observing failure of the fixed reference-effect schedule, evaluate one fixed D5 goal policy on the same validation-only L1 bank: current state plus numeric goal; geometric approach then push; each newly requested H10 displacement capped at10mm; explicit ten-step zero-action hold when within4mm. Re-evaluate after each chunk. Keep the same160-step/final5mm metric. This uses no expert future effects, is not a variable-time endpoint controller, and is not a learned downstream task policy. Preserve G1–G3 decisions unchanged; this diagnostic separates failure of the fixed command schedule from failure under state feedback. Freeze this configuration before its first100-reset runs, report all three training seeds, and do not tune it on those outcomes.
