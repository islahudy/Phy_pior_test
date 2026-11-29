# V2 P0/P1 protocol

The H10 execution pilot is documented separately in [P2 protocol](p2-protocol.md); this file retains the P1 protocol.

This pilot implements the approved independent direct-concat amendment; it is not V2 B4 and does not implement downstream B0–B6 yet.

P0 preserves the dataset and IID lineage splits, builds H=1/10 indices and horizon-specific 3D/5D effect statistics. It hashes all source shards, splits and environment assets. Existing raw validation is reused; new adapter checks cover observations, boundaries, scaling and split identity. Derived caches are versioned and never overwrite originals.

P1: H=1, D=5, widths256×3; AdamW lr3e-4, weight_decay1e-4; batch256; 20k updates; validation every500; separate gradient clipping at norm1; CPU one Torch thread; seeds0/1/2. Full validation forward/inverse losses independently choose the earliest minimum checkpoint. `last.pt` is resumable; `best_forward.pt` and `best_inverse.pt` are inference checkpoints, possibly from different steps. Exact resume requires matching config except a nondecreasing max_steps. Resume writes a new output directory.

An initial fixed256-sample contact/noncontact overfit diagnostic runs at most2k steps and is not a generalization result. Main training uniformly samples eligible train windows with replacement. Each20k run processes5.12M sampled windows; unique train windows are reported separately. The independent action-agnostic forward reference uses the same seeds, data and optimizer schedule. Forward and inverse initialization/sampling are reproducible; gradient clipping does not couple them.

Prediction evaluation: validation-only; teacher-forced one-step and autoregressive horizons1/5/10/20 with the recorded action sequence. Compare persistence, independent action-agnostic model and action-shuffled input. Report object translation RMSE, angle MAE, standardized object-effect RMSE using train horizon-specific scales, per-dimension robot RMSE and contact P/R/F1. Autoregressive contact probability is a soft-input approximation. Nonfinite predictions are counted as failures; finite-subset errors are explicitly accompanied by their count.

Inverse evaluation: fixed seed0, up to200 validation windows balanced between contact/noncontact, with missing-stratum remainder filled without replacement. Restore full simulator state and model parameters separately for original-action replay, zero action and learned inverse. Supplied effects come from future endpoints: this is an oracle diagnostic. Save each executed action and achieved effect, paired source IDs and snapshot references, plus transitions.npz.

Default joint success tolerances are object5mm, yaw5deg, EEF10mm. Movement-qualified means object translation>1mm OR |yaw|>1deg OR EEF translation>2mm; set before pilot evaluation. Report movement/contact strata and continuous errors because zero action can pass the absolute one-step tolerances. Sparse strata do not pass gates. Aggregates are window-weighted descriptive statistics, not independent-trial significance estimates. Evaluation windows overlap; report episode-group counts.

P1 does not declare G1–G3 passed: full intervention, long-horizon inverse and independent expert-effect suites belong to P2. No task labels, expert trajectories or test metrics enter P1 model selection. OOD suites, task transfer, shared encoders and online refinement are later phases.

Review hardening: evaluation requires the correct validation-selected checkpoint role and a matched seed/budget/architecture reference. Standardized inverse effect RMSE includes all five commanded dimensions; object-only RMSE remains separate. Prediction-only metrics omit simulator invalid_rate because validity was not measured. P0 verification compares frozen index files and cached statistics with the current adapter, and checks recorded seed/reset/trajectory identities as well as lineage. Off-grid run extensions are rejected to preserve exact checkpoint-selection equivalence.
