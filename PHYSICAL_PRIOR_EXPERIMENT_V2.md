# Physical Prior Experiment Design — V2

Version: 2.0 · Updated: 2026-11-29

Status: implementation specification; experiments and numerical outcomes are not yet verified.

## 1. Decision and objective

The task-free interaction data have already been collected. Use those data to pretrain a shared physical encoder with forward and inverse dynamics objectives, then test whether the learned knowledge transfers to downstream tasks through either a frozen controller or frozen physical features.

This document supersedes the **PPO-first training plan** in `PHYSICAL_PRIOR_EXPERIMENT.md`. It does not supersede or invalidate `DATA_COLLECTION_SPEC.md`, existing episodes, manifests, simulator assets, or collection code. Do not recollect the dataset, rewrite raw episodes, or replace a working simulator as part of implementing V2.

The experiments answer three questions:

1. Can offline task-free interactions teach action-dependent physical prediction and executable local control?
2. Does that knowledge reduce downstream demonstration requirements or adaptation time, beyond the effect of architecture alone?
3. Does it transfer more effectively as a frozen effect-conditioned controller or as a frozen encoder?

The main sequence is **data audit → offline physical learning → simulator execution gates → downstream transfer**. Model-based controller improvement is optional and follows an offline result. PPO remains permitted for an independent downstream expert and later budget-matched online comparisons; it is not the initial physical pretraining method.

The design consolidates the latest discussion in `[xxx] Flow学习`, conversation `6b050ea2-bdec-83ea-aa0e-779b98a0a3e5`, especially the final offline-first proposal and earlier data schema discussion. The actual collected files and the previously linked Markdown attachments were not available for inspection when preparing this document. Validate repository-specific names, fields, and physical ranges against the existing implementation. Defaults introduced below make the pilot executable; they are not measured properties of the collected data.

## 2. Environment, observability, and interfaces

### 2.1 Current observation and action

The reference environment is a three-joint planar arm interacting with a rectangular rigid body in MuJoCo. Use the existing environment and action semantics. The reference control interval is `control_dt = 0.05 s` (20 Hz); read the actual interval from dataset metadata and do not silently resample.

The baseline observation is the following 18-dimensional state:

| Field | Dimension | Unit / representation |
|---|---:|---|
| Joint position `q` | 3 | rad |
| Joint velocity `qd` | 3 | rad/s |
| End-effector position `p_e` | 2 | m |
| End-effector velocity `v_e` | 2 | m/s |
| Object position `p_o` | 2 | m |
| Object orientation | 2 | `sin(theta), cos(theta)` |
| Object linear velocity `v_o` | 2 | m/s |
| Object angular velocity `omega_o` | 1 | rad/s |
| Current robot–object contact `c` | 1 | 0 or 1 |
| **Total `C_t`** | **18** | |

Use one documented, fixed world/base frame for all positions, velocities, and effects. Define the base-to-world transform if they differ. The physical state is simulator ground truth in this phase; no image encoder is required.

The reference action is `a_t ∈ [-1,1]^3`, mapped to joint-velocity targets by the existing actuator wrapper. Learn from the command actually applied after clipping, not from an unclipped proposal. Retain both normalized action and physical command. Do not substitute measured joint velocity or actuator force for the commanded action.

`C_t` is the observation **before** applying `a_t`; `C_(t+1)` is the state after one control interval. A contact flag computed over `[t,t+1]` is a transition label, not a valid input at time `t`. If only interval contact is available, use a documented causal previous-interval flag or remove that input consistently from all models. Never shift future contact into current observations.

### 2.2 Hidden physical parameters

Mass, friction, object dimensions, and simulator configuration remain stored in metadata. The primary model does not receive hidden mass or friction. Equal visible states can therefore have different responses; a memoryless prediction need not identify the underlying physics uniquely.

Report these settings separately:

| Setting | Model inputs | Interpretation |
|---|---|---|
| Observable, primary | Current `C_t` and allowed command/action | Prediction and robustness under hidden physics |
| Privileged, diagnostic | Above plus declared physical parameters | Upper-bound diagnostic under known parameters |
| History-conditioned, optional | Causal states through `t`, actions through `t-1` | Adaptation from observed interaction history |

Hidden-physics robustness is not evidence of exact system identification. Histories must end at the current time, with reset masks; give the same history access to matched baselines.

### 2.3 Interaction effects

Define the effect function in this argument order everywhere:

`z_t^(H) = Phi_H(C_t, C_(t+H))`.

The primary **5D interaction effect** is

```text
z5 = [p_o(t+H).x - p_o(t).x,
      p_o(t+H).y - p_o(t).y,
      wrap(theta_o(t+H) - theta_o(t)),
      p_e(t+H).x - p_e(t).x,
      p_e(t+H).y - p_e(t).y]
```

The **3D object-effect ablation** uses the first three entries. Translation is in meters, rotation in radians; `wrap` maps to `[-pi, pi)`. Use shortest-angle differences only while windows do not contain ambiguous full rotations; detect larger rotations from the stored trajectory and exclude or version their representation explicitly.

5D distinguishes many approach/repositioning behaviors that all have zero object displacement in 3D. It still does not uniquely specify the action sequence, intermediate path, contact side, or joint posture. Treat multimodal inverse mappings as an experimental issue, not as proof that one deterministic action is correct.

For each horizon and representation, fit separate effect normalization on the **task-free training split**. Store means, per-dimension scales, scale floors, and physical-unit bounds. Use standardized losses and report errors in physical units. Restrict downstream predicted effects to documented training-supported bounds; report saturation rates. A componentwise bound does not guarantee that a combined effect is reachable.

### 2.4 Required model API

Tensor shapes below use batch size `B`, action dimension `A=3`, effect dimension `D=5` or `3`.

```python
encode(C: [B, 18]) -> h: [B, 128]
forward_step(C: [B, 18], action: [B, 3]) -> {
    delta_continuous: [B, 17], contact_logit: [B, 1]
}
reconstruct_state(C, prediction) -> next_C: [B, 18]
inverse_1(C: [B, 18], effect: [B, D]) -> action: [B, 3]
inverse_H(C: [B, 18], effect: [B, D]) -> actions: [B, 10, 3]
task_effect(C: [B, 18], task, obstacles=None) -> effect: [B, D]
task_action(C: [B, 18], task, features=None, obstacles=None) -> [B, H, 3]
```

The 17 continuous entries are all observation dimensions except contact. Predict their deltas, then add them to the current state. Renormalize the reconstructed orientation pair; define an epsilon-safe fallback to the current orientation for a near-zero pair. Contact is a classification output, never an additive residual. During differentiable model rollouts use its probability as the next contact input; disclose this soft-input approximation and validate rollouts in the simulator.

The encoder is shared between forward and inverse heads **within a model**. IDM-1 and IDM-H are separate initial experiments with separately versioned checkpoints; do not silently train one head against both horizons. `H=1` effects supervise one-step actions; `H=10` effects supervise ten-step chunks.

## 3. Preserve, audit, and split existing data

### 3.1 Raw episode contract

Retain episode-based storage: `T+1` states and `T` actions for `T` transitions. Preserve existing HDF5 shards, JSON manifests, units, coordinate frames, collection modes, contact records, termination flags, timestamps, simulator snapshots, and metadata. Support alternate existing formats through an adapter rather than a destructive conversion.

The adapter should expose:

```python
Episode = {
    "episode_id": str,
    "state": float[T + 1, 18],
    "action": float[T, 3],
    "terminated": bool[T],
    "truncated": bool[T],
    "metadata": dict,
    "restore_refs": optional_snapshot_references,
    "transition_contact": optional_contact_records,
}
```

Keep metadata and restoration references outside model input assembly. Preserve original-precision simulator integration state, model parameters, RNG state where available, and controller internal state for replay. Position and velocity alone may not be sufficient to reproduce contact trajectories.

Preserve physics-substep contact information if already collected. Document whether contact labels mean instantaneous contact, any contact in a control interval, or an impulse aggregate. Do not invent missing substep records or label missing commands as zero desired effects: use validity masks.

Validate lengths, finite values, action scaling, timestamps, frame conventions, terminal boundaries, duplicate episodes, and state–action alignment. Compare replayed trajectories with recorded trajectories using predeclared position, orientation, and velocity tolerances. Record replay deviations and their causes. If snapshots are incomplete, preserve the dataset and mark replay-dependent tests blocked for those episodes; supplement only the missing evaluation capability.

Produce counts and distributions for collection mode, action, object/EEF effect, contact duration, contact location/normal, no-contact fraction, zero-effect fraction, physical parameter combinations, and termination reasons. Keep valid failures for forward learning. Exclude corrupt transitions from all learning; use a documented inverse/BC quality mask for invalid or unsafe execution, never an undisclosed success-only subset. Apply the same eligible-action subset to B1 and inverse pretraining comparisons; report any additional forward-only data separately.

### 3.2 Split before window extraction

Create a versioned split manifest before fitting normalizers or constructing windows. Group related episodes from the same seed, reset state, branched rollout, or duplicated source trajectory. No group may cross train/validation/test boundaries.

For the in-distribution pool, default to an episode-group split of **80% / 10% / 10%**, stratified where feasible by collection mode, contact regime, and physical bins. Assign OOD groups first, then split the remaining ID pool. Existing clean splits may be reused and documented instead of replaced.

Maintain separate evaluation suites:

| Suite | Held-out variable | Required separation |
|---|---|---|
| ID | Episode/reset groups | No overlapping windows or replay branches |
| Geometry | Robot poses, object poses, contact regions | Predeclared held-out spatial bins |
| Physics interpolation | Mass–friction combinations inside training support | Entire parameter combinations held out |
| Physics extrapolation | Parameters outside training range | No training or validation exposure to those values |
| Task transfer | New downstream objectives/compositions | No task demonstrations in physical pretraining |

Specify actual ranges from the collected manifest. Do not invent OOD coverage where none exists. Missing OOD cases require a separately tagged evaluation set, not relabeling random ID episodes. Evaluation interactions never enter the offline training pool.

The task demonstration pool is independent of task-free pretraining, with its own train/validation/test episode groups and an independently generated online evaluation seed list. Pretraining may contain similar physical motions; it must not contain downstream task labels or expert episodes used in downstream tests.

### 3.3 Window sampling

For each start index `t`, require states `t...t+H` and actions `t...t+H-1` from one uninterrupted episode. Do not cross resets or terminal transitions. A valid final transition may be included; never fabricate post-terminal states. Drop incomplete chunks in the main experiment. If padding is later added, provide masks to every loss and baseline.

Use `H ∈ {1,10}` for inverse training and `h ∈ {1,5,10,20}` for forward evaluation where episodes are long enough. Record eligible window counts per split. Cache only derived indices/labels/normalizers, with a raw-manifest hash and schema version.

Start with uniform eligible-window sampling. If no-contact data dominate, use a fixed, documented contact/non-contact sampling mixture for all relevant methods and retain natural-frequency validation metrics. Preserve enough zero-object-motion windows to test the 5D approach/repositioning hypothesis.

## 4. Offline physical model training

### 4.1 Architecture and pilot budget

Use MLPs initially; do not introduce transformers, Flow Matching, CFG, or a VLA integration in the pilot.

| Component / setting | Pilot default |
|---|---|
| Encoder | Hidden widths `[128,128,128]`, output 128, SiLU |
| Forward head | Input `[h,a]`, hidden `[256,256,256]`, 17 deltas + 1 contact logit |
| Inverse head | Input `[h,z]`, hidden `[256,256,256]`, `3H` outputs reshaped to `[H,3]` |
| Action output | `tanh`, then existing environment scaling |
| Task effect head | Input `[C,task,optional obstacles]`, hidden `[128,128,128]`, D outputs |
| Optimizer | AdamW, learning rate `3e-4`, weight decay `1e-4` |
| Batch size / maximum steps | 256 / 20,000 optimizer steps |
| Validation interval | 500 steps |
| Gradient clipping | Global norm 1.0 |
| Pilot random seeds | 0, 1, 2 |
| Confirmatory seeds | At least 5 independent training seeds |

Select checkpoints on validation data only. Log both optimizer steps and total sampled windows: 20k steps at batch 256 revisits a 100k-transition pool many times. Report wall time and hardware. These settings are starting configurations, not a guarantee of convergence.

### 4.2 Forward loss

Let `s_j` be training-only scales for continuous delta dimension `j`. Compute losses by physical groups so that easy robot predictions cannot dominate object interaction errors:

```text
L_robot  = mean_j∈robot ((pred_delta_j - target_delta_j) / s_j)^2
L_object = mean_j∈object ((pred_delta_j - target_delta_j) / s_j)^2
L_contact = BCEWithLogits(pred_contact_logit, next_contact_label)
L_F = lambda_r L_robot + lambda_o L_object + lambda_c L_contact
```

Use initial weights `(lambda_r, lambda_o, lambda_c) = (1,1,1)`. Report each component separately and contact-conditioned object errors. Orientation is trained through sin/cos residuals and evaluated through wrapped angular error after reconstruction. If class weighting is needed for contact, estimate it from training data and use it consistently across methods.

The forward model predicts a residual, not a full next state. Autoregressive rollout is:

```text
C_hat[0] = C_t
C_hat[k+1] = reconstruct_state(C_hat[k], forward_step(C_hat[k], a[t+k]))
```

Replay the recorded action sequence without replacing predicted states with true future states. Report teacher-forced one-step and autoregressive multi-step scores separately. Start with one-step training; a multi-step training loss is a later named ablation with equalized training budgets.

### 4.3 Inverse and joint losses

For each valid window, derive `z* = Phi_H(C_t,C_(t+H))` and `A* = a[t:t+H]`. Train:

```text
A_hat = I_H(E(C_t), normalize_effect(z*))
L_I = mean_(k,j) (A_hat[k,j] - A*[k,j])^2
L_joint = L_F + lambda_I L_I       # lambda_I = 1 initially
```

For H=10, compute forward supervision on the ten underlying transitions, averaged across time, and inverse supervision once per window. B2, B3, B4, and B5 must receive matched eligible windows/data exposure for their relevant objectives. Report how many individual transitions each method processes.

Inverse action MSE measures agreement with exploration actions, not executable effect quality. A deterministic MLP can average incompatible action modes. If action MSE is low but execution fails, inspect ambiguous effects, out-of-support commands, contact errors, and hidden physics before increasing model size. A mixture or stochastic inverse model is an optional later ablation, not a silent change to B4.

### 4.4 Optional forward–inverse consistency

Do not include consistency loss in the initial B4 definition. First establish a forward model that passes the action-intervention validation test. Copy its encoder and forward head into a **fully frozen dynamics teacher**; freezing only the head while continuing to update its shared encoder does not keep the forward model fixed.

With `A_hat = I_H(C,z)`, roll the frozen teacher through all H actions and use

```text
L_cycle = mean_j ((Phi_H(C, C_hat_H)[j] - z[j]) / effect_scale[j])^2
L_inverse_refine = L_I + lambda_cycle L_cycle
```

Retain gradients through the frozen teacher's inputs and actions. Start `lambda_cycle=0.1` as a validation-tuned optional configuration. Keep the supervised inverse anchor and bounded actions; do not optimize only imagined effect error. Call this variant `B4+cycle`, and re-run simulator execution gates. Learned-model improvement without simulator improvement is not a successful controller result.

## 5. Execution semantics: one step, chunk, and feedback

**IDM-1:** produces one action for an effect defined over one control interval. Recompute a one-step effect with the high-level policy at every control step. This is feedback at the policy level because it uses the latest observation each time. It is not trained to achieve a ten-step displacement in a single step.

**IDM-H, open loop:** produces ten actions from `C_t` and a ten-step effect. Execute all ten actions before observing and replanning. At 20 Hz this yields a 0.5 s chunk and a 2 Hz high-level decision rate. The chunk has no within-chunk feedback. It does not reproduce the old PPO controller's ten feedback corrections per high-level command.

**IDM-H, receding horizon:** predict ten actions, execute the first `r` actions, observe the new state, and predict a new chunk. Compare `r ∈ {1,5,10}`; the primary H=10 comparison uses `r=10`, followed by a matched `r=1` feedback ablation. Use the same `r`, observation timing, and action horizon for direct-action baselines.

For receding-horizon imitation, train the high-level effect predictor at eligible starts with sliding H-step labels. At deployment recompute a new H-step effect from the current state and task. Do not feed a fixed endpoint's shrinking residual to a fixed-H model and claim it is a validated variable-time controller. Maintaining one endpoint with remaining time requires a separately trained time-conditioned controller and labels for the supported horizons.

No deployment call may consume `C_(t+1)`, `C_(t+H)`, future contact, expert future actions, or hidden simulator parameters in the primary setting. Future states are permitted only as **offline training labels and explicitly marked oracle diagnostics**. The inference observation builder should use an allowlist; test that inference functions receive only current/causal observations and task specifications.

## 6. Exp 1 — Physical prediction and execution gates

### 6.1 Prediction and intervention

Evaluate object displacement RMSE, wrapped orientation MAE, robot state errors, and contact precision/recall/F1 for 1/5/10/20 steps, with counts and contact/non-contact strata. Compare against zero-change/persistence prediction and an action-agnostic forward model with the same state encoder. Action shuffling at evaluation is an additional diagnostic.

For intervention tests, restore the same full simulator state and model parameters, apply multiple bounded actions or action sequences, and compare predicted versus achieved effects. Branches from the same restoration state stay in the same split. Include approximately 100 distinct held-out restoration states and five action alternatives per state in the pilot, subject to available replay support. Report whether the model predicts changes between interventions, not just their shared near-zero response.

### 6.2 Three execution diagnostics

1. **Held-out achieved-effect execution:** restore the start of a held-out task-free window, supply its actual 3D/5D endpoint effect, execute the predicted action/chunk in the simulator, and measure achieved effect. Replay the recorded actions from the same start as the restoration/control reference.
2. **Expert-effect oracle:** restore starts from independent downstream expert trajectories, supply their actual H-step effects to the frozen controller, and compare against expert action replay. This tests whether the interface and controller can express relevant downstream behavior before training a high-level policy.
3. **Continuous task execution:** run a hand-coded goal/waypoint policy, where applicable, and later the learned high-level policy without resetting to expert states. This exposes accumulated error and distribution shift. Report a simple goal oracle only for tasks where it is valid; a straight-line pose-error command is not an obstacle-planning oracle.

The first two tests use future endpoints as privileged commands for diagnosis. They are not deployable policies and are not downstream task success results. Reset-per-window reconstruction does not imply continuous rollout success. A sequential replay of reference commands without state resets is a separate diagnostic and should be labeled accordingly.

### 6.3 Metrics, coverage, and pilot gates

Report object translation error, object angular error, EEF translation error for 5D, standardized effect RMSE, success rate, invalid-state/collision rate, and action-bound saturation. EEF error remains a diagnostic for 3D but cannot be counted as failure against an unspecified EEF target.

Pilot effect-success tolerances are **5 mm object position, 5 degrees orientation, and 10 mm EEF position for 5D**, all satisfied jointly. These are engineering defaults. Check object scale, control resolution, effect magnitudes, and replay precision on training/validation data; freeze final tolerances before opening test results. Report continuous error and movement-qualified subsets so near-zero windows cannot dominate success.

Evaluate coverage by translation direction/magnitude, rotation sign/magnitude, EEF motion, approach/reposition/contact regimes, and physical bins. Distinguish achieved-effect targets known to occur from sampled candidate effects that may be unreachable. Show success by bin rather than implying the whole bounding box is executable.

Use these explicit pilot decisions:

| Gate | Criterion | If not met |
|---|---|---|
| G0: data/replay | Alignment/schema checks pass; expert/recorded replay succeeds on at least 95% of diagnostic windows within the same effect tolerances | Repair adapter/restoration; mark unsupported tests, preserve raw data |
| G1: forward | At least 10% lower standardized object-effect RMSE than persistence and action-agnostic prediction on contact-containing validation windows at H=1 and H=10; intervention response also improves over action-agnostic prediction | Inspect action use, contact timing, coverage, and hidden physics; do not enable cycle optimization |
| G2: task-free inverse | At least 80% effect success overall and 70% on each sufficiently populated approach/contact/reposition stratum | Diagnose 3D/5D ambiguity, inverse multimodality, and support before broad frozen-controller transfer |
| G3: expert oracle | At least 80% effect success overall and 70% in movement-qualified contact and reposition strata | Diagnose downstream support/interface mismatch; feature-transfer experiments may proceed |

A sufficiently populated pilot stratum has at least 50 windows from at least 10 episode groups. Report smaller strata without declaring a pass. Thresholds are go/no-go engineering choices, not results or scientific significance criteria. G1 is a prerequisite for using learned dynamics as an optimization teacher; G2/G3 govern claims and scaling of frozen-controller transfer. Feature transfer can still be evaluated if controller gates fail.

Use validation gates for iteration; lock protocol and checkpoints before final test evaluation. If a gate fails, preserve the failure result and record the exact change before rerunning. Do not tune on the test suite.

## 7. Exp 2 — Downstream transfer

### 7.1 Tasks and demonstrations

Use numeric task goals initially. A stable encoding is

`Y = [x_goal, y_goal, sin(theta_goal), cos(theta_goal), m_x, m_y, m_theta]`.

The primary task head input is therefore 25D before obstacle or waypoint features. Goal masks specify which dimensions matter. Any alternate existing encoding must be shared across baselines and documented.

| Level | Task | What it tests |
|---|---|---|
| L1 | Long-distance object translation | Repeated composition of local interactions |
| L2 | Joint object position and orientation | Repositioning and contact-effect composition |
| L3 | Obstacle-constrained motion or ordered waypoints | New task structure beyond local goal tracking |

L1/L2 establish the pipeline. L3 supplies stronger task-composition evidence. Separate few-shot adaptation to a new task from zero-shot task generalization; the former uses demonstrations for that task. Hold out goals/layouts within each adapted task, and report task, geometry, and physics shifts separately before combining them.

Use an independent high-success expert, such as an existing planner or separately trained PPO policy. Do not generate expert demonstrations with the evaluated pretrained controller. Verify expert success, record its version and generation cost, and freeze a common trajectory bank. Use the same complete expert trajectories for all methods, including approach and reposition segments.

For obstacle tasks, provide identical obstacle geometry and current task information to all high-level and direct-action policies. A frozen low-level controller without obstacle inputs cannot be assumed to avoid obstacles along a chunk. Evaluate actual swept-path collisions. Prefer waypoint composition for the first L3 pilot if obstacle-aware low-level behavior is outside existing support.

### 7.2 Transfer routes and losses

**Route A — frozen controller:** freeze both pretrained encoder and inverse head, including normalization statistics. Train only `g_phi(C,Y) -> z`. Construct `z*` from the same expert window used by direct-action baselines:

```text
L_task_effect = mean_j ((g_phi(C,Y)[j] - z*[j]) / effect_scale[j])^2
actions = frozen_inverse(C, g_phi(C,Y))
```

Use effect bounds and units consistently. Record how many expert effects are outside pretrained support. Do not discard those windows only for Route A. The main Route A has no action residual, controller fine-tuning, or task-specific low-level optimizer. If added later, name it separately and report trainable parameters.

**Route B — frozen features:** freeze the pretrained encoder and train a task action head:

```text
h = frozen_encoder(C)
actions = action_head(h, C, Y)
L_task_action = mean_(k,j) (actions[k,j] - expert_actions[k,j])^2
```

The raw-state skip connection is allowed but must appear in matched feature controls. Main B5 uses a frozen encoder. Report encoder fine-tuning only as `B5-FT`; it answers a different question.

### 7.3 Baselines B0–B6

Run each main comparison with the same H, execution stride, expert trajectory subset, task observation, seeds, and evaluation resets.

| ID | Task-free objective | Downstream training | Frozen components |
|---|---|---|---|
| B0 | None | Direct action/chunk BC from scratch | None |
| B1 | State-conditioned action/chunk BC on task-free data, `C -> A` | Add goal conditioning and fully fine-tune on task BC | None |
| B2 | Forward dynamics only | Train action head on `[E(C),C,Y]` | Encoder |
| B3 | Inverse dynamics only | Train task effect head, then execute inverse controller | Encoder + inverse head |
| B4 | Shared-encoder forward + inverse dynamics | Same task effect training as B3 | Encoder + inverse head |
| B5 | Same joint pretraining as B4 | Train action head on `[E(C),C,Y]` | Encoder |
| B6 | None | Same hierarchical architecture as B4, trained from scratch on task demonstrations | None in primary B6 |

B1 is an action-prior control, not an effect-conditioned inverse model. Its pretraining inputs must not include future states or effects. Use the same observation encoder/direct-policy family as B0. Goal conditioning can be implemented with neutral goal inputs during pretraining and actual goals during fine-tuning; document the initialization and normalization of those slots.

For B6, use the same expert windows and derived effects, with an explicit objective:

```text
L_B6 = L_effect(g(C,Y), z*)
     + L_action(I(C,z*), A*)
     + L_action(I(C,g(C,Y)), A*)
```

Use unit initial weights after normalization and train all hierarchical modules jointly. Future-derived `z*` is a training label/teacher-forcing input only; deployment uses `g(C,Y)`. This is a strong architecture control with more trainable parameters than frozen B4. Do not use an untrained frozen random inverse as the sole B6 baseline. A supplementary `B6-stage` may train the inverse on task demonstrations, freeze it, and then train the effect head, with the same total update budget.

### 7.4 Matched comparisons and interpretation

Match backbone/head families where possible, and report total and trainable parameter counts. Within a route, use the same downstream head widths. Across routes, include a parameter-matched direct-action control if counts differ materially; record the discrepancy instead of claiming exact capacity matching.

Use the same task-free train split, eligible window IDs, exposure budget, and optimizer schedule for pretrained methods. No-pretraining baselines intentionally receive no task-free training; report that additional data/compute instead of hiding it. Run a common downstream training budget, plus learning curves against both updates and wall time. Equal updates are not necessarily equal compute.

The comparisons have these meanings:

- B4 vs B3 isolates adding forward supervision within the frozen-controller route.
- B5 vs B2 isolates adding inverse supervision within the frozen-feature route.
- B4 vs B6 and B0 tests whether pretrained control improves on both architecture and direct-action baselines.
- B4 vs B5 compares transfer mechanisms; it is not an isolated one-variable architectural ablation.
- B1 vs B0 tests action-prior pretraining under full fine-tuning.
- B2 vs B1 changes both objective and freezing policy, so it cannot alone isolate the benefit of dynamics supervision.

For objective attribution, add `B1-frozen-feature` with the same frozen-encoder/action-head protocol as B2/B5, and `B0-random-feature` with a frozen random encoder and identical raw-state skip. If comparing full fine-tuning, add `B2-FT` and `B5-FT`. Keep B0–B6 names stable; attach suffixes for added variants.

### 7.5 Training budget and evaluation

Use nested, seeded demonstration subsets of **5 / 10 / 20 / 50 trajectories per task**, where available; all methods receive identical IDs. Do not silently substitute windows for trajectory counts. Start the pilot with 10 trajectories on one L1 task, then add L2 and the remaining budgets. Keep validation demonstrations separate and account for their number.

Use AdamW and the same initial `3e-4` learning rate, batch 256, and maximum 20k downstream updates. Validate every 500 steps. Select checkpoints using the same validation criterion and evaluation budget, preferably task success with effect/action loss as a documented tie-breaker. Cap hyperparameter search equally across methods and record all attempted runs.

Pilot evaluation uses at least 100 shared environment seeds per task/condition per training seed. Confirmatory evaluation uses at least five training seeds; expand environment trials if confidence intervals remain too wide. Report mean and uncertainty across independent training seeds and episode-group bootstrap intervals for rollout metrics. Overlapping windows are not independent trials.

The primary metric is downstream success versus demonstration count. Also report success versus optimizer steps and wall time, area under the adaptation curve over a fixed budget, final position/orientation error, task duration, collision/constraint violations, action smoothness, and saturation. Specify how failed/time-limited rollouts enter every metric. If a target success level is never reached, report it as not reached rather than extrapolating sample efficiency.

Default L1/L2 task success is object position error ≤1 cm and, where required by the mask, angle error ≤5 degrees for five consecutive control observations, without a disqualifying constraint violation. Use a fixed 200-control-step task timeout initially. Freeze any environment-specific changes before test evaluation. Report errors beyond the binary thresholds. For L3, additionally require waypoint order or collision-free path completion as defined by the task; check collisions at simulator substeps.

No evaluation-time access to expert endpoints, planner lookahead, or hidden parameters is allowed unless the entire result is labeled oracle/privileged and kept outside the primary table.

## 8. Scaling and ablations

After the pilot passes, vary task-free transitions over `{0, 10k, 25k, 50k, 100k}` up to the amount actually available, with 10 fixed task demonstrations. Select nested episode-group subsets and report actual transition counts; preserve full episodes rather than truncating to an exact nominal count. Zero pretraining is a scratch reference such as B0/B6, not a claim that a random frozen controller is usable.

Run fixed-update scaling first, reporting reuse per sample. A separate fixed-epoch or compute-matched analysis may follow; do not conflate increasing data with increasing training compute. Keep test sets and normalizers' fitting rules fixed; each subset's normalizer is fit only to that subset.

Prioritize these ablations in order:

1. 5D vs 3D at the same H, data, and execution stride, with approach/repositioning metrics.
2. IDM-1 vs IDM-H, comparing matched direct-action policies at each horizon.
3. H=10 execution strides `r=10` vs `r=1`, then `r=5` if useful.
4. Forward-only vs inverse-only vs shared forward+inverse supervision.
5. Frozen controller vs frozen features; optional fine-tuning variants separately.
6. Hidden physics vs privileged parameters vs causal history.
7. Cycle refinement only after forward validation.

Do not launch the full Cartesian product. Preserve the paired settings needed to answer each question.

### 8.1 Added inverse-capacity diagnostic (2026-11-29)

User-requested follow-up: reconstruct an H10 action sequence from the ten-step world-state change, and plot reconstruction error against MLP width, depth and exact parameter count. The primary input is the existing5D world effect; retain current-state+effect inverse inputs as an information-control comparison. Sweep width at fixed depth and depth at fixed width, using identical task-free splits, samples and update budgets; report train/validation action errors separately from simulator achieved-effect errors. See [the concrete capacity plan](docs/inverse-capacity-plan.md). This is planned separately from the current P3 three-arm transfer pilot and does not change its frozen grid or claim shared-encoder objective attribution.

## 9. Exp 3 — Optional SuperMimic-style improvement loop

This is an optional model-based alternating-training experiment inspired by the previously discussed loop, not a claim to reproduce a specific published implementation. It does not replace the offline results.

Trigger it when offline execution is weak despite useful forward predictions, or when controller rollouts expose a clear support mismatch. First rule out timing, scaling, replay, and horizon bugs.

1. Freeze the original offline dataset version and archive its baseline checkpoints.
2. Train/refit a forward ensemble, initially three independent models, on the allowed training pool.
3. Freeze all teacher weights, including their encoders. Refine the controller through short differentiable rollouts, with supervised action anchoring and effect tracking.
4. Validate refined actions in the simulator under task-free local commands. Select uncertain or failed regions using training/validation criteria, not final test outcomes.
5. Append separately versioned D3 controller rollouts with policy version, command, achieved effect, uncertainty, and termination metadata.
6. Refit dynamics, repeat for a prespecified interaction budget, and rerun execution and transfer evaluations with the same locked test suites.

Use ensemble disagreement to restrict or penalize unreliable imagined rollouts; it is a heuristic, not a calibrated guarantee. Report when an optimized controller exploits model error. Keep downstream expert data out of task-free loop training unless declaring a separate task-conditioned experiment.

Compare against direct task-free PPO controller learning and continued random/contact exploration under the **same additional simulator-transition budget**, initial available offline pool, evaluation budget, and declared compute accounting. Report both total interactions and added interactions. A sample-efficiency claim requires success versus counted simulator transitions; include real simulator queries used by planning or optimization. Keep evaluation rollouts separate and report their cost.

## 10. Phased implementation and deliverables

| Phase | Work | Exit / artifact |
|---|---|---|
| P0: audit | Read existing repository/docs; adapt collected episodes; validate replay, units, contact timing; freeze splits | Dataset report, split IDs/hashes, replay report, `docs/data.md` |
| P1: model smoke test | Small-data overfit check; train shared F+I with H=1, 5D; compare simple prediction references | Correct tensor/loss behavior, checkpoint and one-step metrics |
| P2: execution pilot | Train H=10 5D and matched 3D; run intervention, achieved-effect, and expert-effect oracles | G1–G3 report with simulator videos/rollouts and error strata |
| P3: transfer pilot | L1, 10 demos, B0/B4/B5/B6; add B2/B3/B1 before objective claims | Paired success/learning curves and an honest mechanism comparison |
| P4: confirmation | Full B0–B6 plus necessary matched controls; L2/L3; demo/data scaling; geometry/physics tests | Reproducible aggregate tables, uncertainty, and ablations |
| P5: optional loop | Run only after recording offline results and identifying the failure mode | Added-data manifests and budget-matched online comparison |

P1 uses existing training data; it is not a new collection stage. A small overfit check validates implementation, not generalization. If P2 controller gates fail, pause broad Route A sweeps, inspect the cause, and continue Route B where appropriate. Do not spend a full downstream sweep trying to repair a low-level bottleneck with more high-level demonstrations.

## 11. Engineering, documentation, and reproducibility

Inspect and reuse compatible environments, wrappers, IK/Jacobian controllers, loaders, replay utilities, training infrastructure, and evaluation code. Use established numerical and ML libraries. Avoid parallel replacements for working repository components. Add small adapters and explicit configuration where interfaces differ.

Maintain concise documentation:

| Document | Required content |
|---|---|
| `docs/data.md` | Raw schema mapping, timing/frame definitions, contact semantics, exclusions, split and normalization rules |
| `docs/models.md` | Exact input/output order, dimensions, horizons, reconstruction, losses, frozen modules |
| `docs/experiments.md` | B0–B6 definitions, configs, budgets, gates, task tolerances, execution strides |
| `docs/reproduce.md` | Environment setup and exact audit/train/evaluate/aggregate commands |
| `docs/results.md` | Measured results, run IDs, failed gates, and links to output artifacts |

Every run must record code commit and dirty status, config, dataset/shard/asset hashes, split IDs, dependency and simulator versions, device, all seeds, action mapping, state/effect normalizers, training/validation sample counts, parameter counts, checkpoint-selection rule, and wall time. Save optimizer/scheduler/RNG state for resumable runs. Use separate output directories; never overwrite a baseline checkpoint with a refined model.

Provide commands implementing these operations, adapting names to the existing repository:

```text
audit_dataset       --manifest ... --config ...
build_split_indices --manifest ... --split-config ...
train_physical      --config ... --seed ...
evaluate_dynamics   --checkpoint ... --suite ...
evaluate_inverse    --checkpoint ... --oracle-suite ...
train_downstream    --baseline B0|B1|B2|B3|B4|B5|B6 --config ... --seed ...
evaluate_task       --checkpoint ... --eval-seeds ...
aggregate_results   --run-manifest ...
```

These are required operation names, not claims that executable scripts already exist. Final repository documentation must replace them with working commands. Do not claim a test, run, or artifact exists until it has been produced.

Implement focused checks for state/action alignment, no cross-episode windows, angle wrapping, effect sign/frame/order, normalization round trips, restoration, H/output shape consistency, frozen parameters remaining unchanged, and causal deployment input construction. Use a short simulator rollout to verify command scaling and execution stride. Check that test IDs cannot enter normalizer fitting, training, or checkpoint selection.

Required result artifacts are machine-readable per-run metrics, episode-level evaluation records, resolved configs, checkpoints with normalizers, aggregate tables/plots, and representative success/failure rollouts. Keep primary offline, oracle, privileged, fine-tuned, and online-refined results distinguishable in filenames and tables.

## 12. Reading the outcomes

| Observation | Supported interpretation / next step |
|---|---|
| Forward prediction improves; inverse execution fails | Prediction has not yet yielded executable control; inspect ambiguity and support |
| Expert-effect oracle fails | Current controller/interface cannot reliably express relevant expert behavior |
| 5D helps approach/repositioning over 3D | EEF motion resolves part of the object-only command ambiguity |
| B4 beats B0 but not B6 | Hierarchical architecture may explain the advantage |
| B4 beats both B0 and B6 under matched evaluation | Supports reusable pretrained control, subject to reported data/compute differences |
| B5 beats B4 | Frozen feature transfer is more effective in this setting; no need to force a low-dimensional control interface |
| Only fine-tuning works | Pretraining transfers, but a fully frozen decomposition is not established |
| Success improves with task-free data under fixed adaptation settings | Supports a useful task-free pretraining scaling relationship |
| Imagined loss improves but simulator execution worsens | Model exploitation or rollout mismatch; reject refinement |

The first deliverable from the implementation agent should be P0's audit and the concrete P1 configuration, followed by actual pilot results. Preserve the collected physical interaction data throughout. Advance to broader task generalization and optional online improvement only after the corresponding interfaces and execution tests are established.
