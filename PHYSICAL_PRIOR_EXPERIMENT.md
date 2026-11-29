# Task-Free Physical Interaction Pretraining — Pilot Experiment

## 1. Agent goal

Build a minimal, reproducible experiment testing whether a frozen, embodiment-specific physical interaction controller reduces the amount of task-specific supervision required to learn new manipulation tasks, compared with directly learning robot actions.

The scientific hypothesis is that **physical interaction knowledge and task-specific action selection can be learned separately**. Do not assume this hypothesis is true. A negative result is acceptable.

This is a new experiment, not an extension of the previous LIBERO / state-transition VLA plan. Do not implement a VLM, WAM, image generator, point-cloud encoder, CFG, or Flow Matching in the initial pilot. First establish whether the decomposition itself works.

## 2. Environment

Use MuJoCo with Gymnasium, NumPy and PyTorch. Reuse existing implementations wherever practical. Use the official MuJoCo Python API and an established PPO implementation (Stable-Baselines3 or equivalent). Start from a small existing planar pushing environment if compatible; otherwise build a minimal MJCF scene. Do not assume Gymnasium Pusher already supports the required object rotation and contact observations.

References:
- MuJoCo: https://github.com/google-deepmind/mujoco
- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Pusher environment: https://gymnasium.farama.org/environments/mujoco/pusher/
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- DADS (related skill discovery): https://arxiv.org/abs/1907.01657

### Minimal scene

| Component | Default |
|---|---|
| Embodiment | Fixed planar 2–3 joint arm, rigid circular fingertip |
| Object | One rectangular rigid block on a horizontal table |
| Control | Joint velocity targets, bounded; identical low-level actuator for all methods |
| Control frequency | 20 Hz; physics timestep 0.002 s |
| Primitive horizon K | 10 control steps (0.5 s) |
| Downstream horizon | 200 control steps (10 s) |
| Observations | Simulator ground-truth state, no RGB |
| Randomization | Initial arm configuration, block pose, mass, friction |

A rectangular object is necessary for meaningful orientation control. Start with one geometry. Add new geometry only after the pilot works. Use realistic joint and workspace limits, reset invalid states, and reject interpenetrating initial configurations. Record all simulation settings and actuator units.

### State and action interfaces

At control step k:
- `state`: joint positions and velocities, fingertip position and velocity, object planar pose and velocity, contact flag; encode yaw as sine/cosine for network inputs.
- `action`: bounded normalized joint velocity command, shape `[action_dim]`.
- `effect`: achieved block displacement `(dx, dy, dyaw)` over K steps, expressed in the fixed world frame; use wrapped angular differences.
- `command`: desired local block displacement `(dx, dy, dyaw)` over K steps, normalized per dimension.

Physical parameters are randomized but not supplied to the policy in the main experiment. A privileged-parameter oracle is optional. If partial observability causes failure, test a short history consistently across all methods.

## 3. Knowledge decomposition

Use the notation:

$$
C_{k+1} \sim P(\cdot\mid C_k,a_k),\qquad a_k=\pi_{\theta}(C_k,z_k).
$$

The physical transition law is independent of semantic task labels given a sufficient physical state and the action. This does not imply that a controller trained on arbitrary behavior learns physics automatically.

The low-level controller accepts a local interaction command z, not a future frame or a full scene prediction. It receives fresh observations every control step. During a primitive, keep an internal target pose computed from the initial pose and command; provide remaining pose error and remaining time to the controller. The high-level policy issues a new command every K steps.

Downstream:

$$
z_j=g_\phi(C_{jK},Y),\qquad a_k=\pi_{\theta_0}(C_k,z_j,\text{remaining time/error}).
$$

Freeze the low-level controller in the main transfer experiment. The high-level policy never reads future observations at deployment. This is a goal-conditioned hierarchical controller, not a claim of a novel skill-learning architecture.

## 4. Stage A — Task-free controller pretraining

Task-free means no downstream semantic task, target layout, task expert trajectory or downstream reward is used. Generic local effect commands and physical feasibility constraints are allowed. They are deliberately designed supervision, not completely unsupervised learning.

### A1. Data and command sampling

- Randomize feasible initial physical states, including near-contact states and free-space approaches.
- Sample local displacement/rotation commands independently of downstream tasks. Initial bounds: translations up to 3 cm per axis and rotation up to 15 degrees per primitive; calibrate with exploratory rollouts before freezing the protocol.
- Include zero commands and varied contact directions; do not require every rollout to succeed.
- Use a mixture of random temporally correlated actions, contact-seeking scripted exploration and current-policy rollouts. The script may approach the object but must not solve downstream tasks.
- Record reset state, physical parameters, command, observations, actions, contact and achieved effects. Keep episodes separate across splits.
- For a fixed subset of initial states, restore the same simulator state and apply different actions. Use these paired interventions to test action-dependent physical responses.

### A2. First implementation: direct simulator PPO

Train a small closed-loop controller on local command tracking. Use an established PPO library; do not write a new PPO implementation.

Suggested reward: reduction in normalized object pose error, minus small action magnitude/smoothness penalties and invalid-state penalties; add terminal tracking reward. Keep reward scales and command ranges configurable. Include the current target and remaining horizon in observations.

Use MLPs with two or three hidden layers of width 128, tanh or ReLU. Start with 100k simulator control transitions, then extend to 500k or 1M only if learning curves justify it. Log simulator interactions including all exploration and resets separately from gradient steps.

Evaluate on held-out commands, initial states and randomized physics. Measure translation error, wrapped rotation error, success rate, contact coverage, and no-op command success. Suggested tolerances: 1 cm and 5 degrees, fixed before method comparison. Check that active commands do not merely exploit the no-op solution.

**Gate A:** demonstrate reliable tracking on nontrivial, reachable commands before downstream experiments. Initial target: at least 70% joint translation/rotation success over 200 held-out primitive rollouts, with results stratified by command magnitude and direction. If this is not met, diagnose controllability, contact coverage, reward and horizon rather than launching larger models. Report unreachable commands separately using an independent feasibility check where practical.

## 5. Stage B — Downstream few-shot imitation learning

### B1. Tasks

Use continuous numerical goals rather than language. All tasks share the same robot, state interface and action bounds.

| Task | Goal |
|---|---|
| T1 | Move block to a distant target position |
| T2 | Rotate block to a target yaw |
| T3 | Reach a combined target position and orientation |
| T4 (extension) | Push around an obstacle or execute ordered intermediate goals |

T1–T3 test reuse of local control over longer horizons, not wholly novel physical skills. T4 is a stronger composition test. Use downstream target distances larger than the local primitive command range, e.g. 8–15 cm, subject to feasibility.

Success: goal error within the fixed tolerance at episode end or held for 5 consecutive steps. For T1/T2 ignore the unconstrained coordinate. Track time to success and invalid-state rate as well.

### B2. Expert demonstrations

Generate a common expert dataset independently of the proposed frozen controller, using a strong simulator planner or separately trained task policy. Reuse an existing planning/control library where possible. Do not generate all expert data using the proposed controller: this would favor its command representation. Verify expert success (target >=90% on the evaluation distribution) and retain trajectories, not just successful final poses. Document expert generation cost separately.

Use identical nested trajectory subsets of 5, 10, 20, 50 demos per task, with held-out validation demonstrations. Pilot: 10 demos per task, 3 tasks, one seed. Final: at least 3 seeds. No test trajectories used for training or tuning.

For each demonstration segment of K steps, infer a command label from the achieved object displacement. This is hindsight labeling, not a known optimal latent. Quantify label mismatch: replay the frozen controller with the inferred command from the expert's initial state and measure achieved effect and trajectory errors. If the command does not reproduce the relevant effect reliably, report the representation bottleneck. Do not silently discard difficult segments. No-contact approach segments may produce zero displacement and require an additional approach command or shorter horizon; diagnose before modifying the interface, and rerun affected baselines after any change.

### B3. Required comparisons

| ID | Method | Downstream supervision |
|---|---|---|
| B0 | Direct action policy, scratch | Expert actions |
| B1 | Direct action policy, task-free action BC pretraining then fine-tune | Same expert actions |
| B2 | Same hierarchical interface, low-level controller trained jointly from scratch | Same expert segments and hindsight command labels |
| B3 | Frozen pretrained controller + learned command selector (proposed) | Same expert segments and hindsight command labels |
| B4 | Pretrained hierarchical controller, both modules fine-tuned | Same expert segments and hindsight command labels |

B2 controls for the hierarchy/command representation itself. B1 uses exactly the same task-free rollout data as B3 where possible, isolating mere exposure to actions. B4 tests whether freezing is actually beneficial. For B2/B4 use a common supervised objective on expert actions with hindsight commands and selector supervision; do not backpropagate through a nonexistent real-simulator gradient. The direct action policy can use a 3-layer MLP and a horizon-K action-chunk output for a matched planning-frequency comparison; also report a direct feedback policy as a sensitivity check. Match available current-state information, expert demos, actuator and control frequency. Report parameter counts; do not claim exact architecture matching across different interfaces.

A scripted high-level selector using the true goal error plus the frozen controller is an **oracle diagnostic**, not a learned baseline. It estimates whether the controller/interface can solve the downstream tasks at all. If it fails, increasing selector capacity is unlikely to resolve the underlying control bottleneck.

Optional later baseline: conventional multi-task expert pretraining on separate source tasks, matched source data budget. Do not delay the minimal experiment for this baseline; without it, conclusions are limited to scratch and task-free baselines, not superiority to standard VLA pretraining.

### B4. Training

Use deterministic MLP policies initially. All trainable downstream methods use AdamW, default LR 3e-4, batch size 64, maximum 5k optimizer steps, checkpoints at 100/500/1k/2k/5k steps. Run an equal-budget small learning-rate sweep on validation only for final comparisons. Match expert trajectory subsets and report processed expert transitions as well as optimizer steps. For hierarchy, selector inputs include state and numerical task goal; selector predicts bounded normalized local commands. Frozen controller receives no task ID or global target.

## 6. Stage C — SuperMimic-inspired iterative model-based pretraining (optional, after Gates A/B)

This stage tests a separate hypothesis: can a learned dynamics model make the acquisition of task-free physical control more interaction-efficient than direct simulator PPO? It is inspired by iterative model/controller learning, not a reproduction of SuperMimic.

Train an action-conditioned dynamics model on replay:

$$
\hat C_{k+1}=F_\omega(C_k,a_k).
$$

Predict continuous state deltas and optional contact probability; use normalized multi-step rollout loss, with wrapped angle handling. Begin with a small ensemble of MLPs (3 members, width 128–256). For controller optimization freeze dynamics weights but retain gradients through its inputs. Use short imagined rollouts (initially 3–5 steps), optimize the same local tracking objective, clip actions and avoid uncertain regions. Evaluate in the actual simulator after each update. Recollect trajectories in regions with poor tracking and high model disagreement, maintaining a mix of old and new data.

Compare direct PPO, a fixed pretrained dynamics model, and an alternating model/controller loop under matched total real simulator transitions. Also report total wall time/GPU time. Imagined rollouts are not free and are not counted as real simulator interactions. Monitor model exploitation: improved imagined reward with declining real-simulator reward is a failure signal. Avoid claiming differentiable contact physics is accurate simply because the neural surrogate is differentiable.

Reference pseudocode (illustrative; implement using library APIs):

```python
replay = collect_initial_contact_exploration(env)
for iteration in range(num_iterations):
    train_dynamics(dynamics, replay, multistep_horizon=5)
    dynamics.requires_grad_(False)
    for batch in sample_initial_states_and_commands(replay):
        state = batch.state
        for k in range(imagination_horizon):
            action = controller(state, batch.command, k)
            state = dynamics(state, action)  # gradients through input retained
        loss = tracking_loss(state, batch.target) + constraint_loss(...)
        controller_optimizer.zero_grad()
        loss.backward()
        controller_optimizer.step()
    replay.extend(collect_real_rollouts(env, controller))
    evaluate_in_simulator(controller)
    dynamics.requires_grad_(True)
```

## 7. Evaluation and expected results

The desired result is a leftward shift of the downstream learning curve, not an artificially inflated final score. Report actual results only.

Required plots:
1. Closed-loop success versus number of expert demonstrations (5/10/20/50).
2. Closed-loop success versus optimizer steps and downstream wall time.
3. Primitive tracking error versus task-free pretraining transitions.
4. Per-task success and failure breakdown (no contact, wrong rotation, workspace limit, timeout).

Pilot: 30 paired evaluation initial states per task per checkpoint. Final: 100 where feasible, at least 3 training seeds. Use identical evaluation initial states across methods; hold out evaluation seeds. Report uncertainty across training seeds and per-task results. Record total pretraining cost, downstream cost, trainable parameters, real simulator interactions, inference latency and expert data generation cost.

Primary summary: learning-curve AUC at fixed demo budget and demos/steps required to reach 70% success (not reached if absent). Freeze threshold before observing comparative results. Suggested go/no-go criterion: B3 improves mean success by >=10 percentage points at 10 demos or reaches 70% with <=half the expert demos of B0, while also beating B2 at comparable budgets. This is a pilot decision rule, not statistical proof. Confirm across seeds before making a research claim.

Interpretation:
- B3 > B0 but not B2: hierarchy may explain the gain, not physical pretraining.
- B3 > B2 but not B1: task-free exposure helps, explicit control decomposition not yet justified.
- B4 > B3: frozen interface is restrictive; physical knowledge may still transfer through fine-tuning.
- Oracle selector fails: improve primitive coverage/interface before increasing downstream model size.
- Strong primitive tracking but no downstream gain: inspect command ambiguity, contact acquisition, distribution shift and expert relabeling.

## 8. Engineering constraints

- Inspect the existing repository and dependencies first; reuse compatible code and avoid unrelated refactors.
- Use one environment, one dataset format, one evaluator and config-driven variants. Keep code simple; avoid large framework abstractions.
- Pin dependencies and record reference repository commit hashes and licenses. Do not copy incompatible licensed code.
- Save every experimental run with config, code commit, seed, dataset manifest, raw metrics and checkpoints. Commit code before reported runs; retain failed experiments.
- Do not launch expensive sweeps before smoke tests and pilot gates pass. Report measured resource needs rather than inventing estimates.
- Use local CSV/JSONL logs; W&B optional. Keep large data/checkpoints out of Git.

Suggested layout:

```text
configs/
src/{envs,data,models,training,evaluation}/
scripts/
tests/
docs/
runs/                  # ignored by git
README.md
```

Maintain concise documentation in `docs/`:
- `experiment.md`: current hypotheses, exact protocol and changes.
- `environment.md`: state/action definitions, physics settings, dependencies and replay instructions.
- `progress.md`: completed steps, current blockers, next experiment.
- `results.md`: actual tables, plots, negative results and interpretation.
- `references.md`: reused code, commits and implementation provenance.

Update docs after every milestone; prefer a short factual record to lengthy generated prose.

## 9. Acceptance tests and execution order

1. Environment: reset/step deterministic under fixed seeds; verify contact, action bounds, yaw wrapping and state restoration. Save a short rollout video or trajectory plot.
2. Expert: demonstrate reliable downstream task execution, validate replay and split manifests.
3. Controller: smoke-test training, verify command conditioning by applying distinct commands to the same initial state. Pass Gate A or document failure.
4. Transfer pilot: run B0–B4 with 10 demos per task and one seed; produce success-versus-step curves, report wall time. No future observations or task labels in the frozen controller. Check frozen weights do not change.
5. Gate B: inspect oracle selector and hindsight relabeling quality, then decide whether to run the full data/seed matrix. Do not silently change the hypothesis if results are negative.
6. Optional Stage C: compare iterative model-based pretraining only after the direct PPO baseline and transfer experiment are functional.

Deliver runnable commands for environment smoke test, pretraining, expert collection, adaptation, evaluation and plotting; configs; documentation; and actual results. If any dependency or environment is unavailable, report the blocker and preserve reproducible partial progress.

## 10. Scope and limitations

This pilot demonstrates or falsifies transfer of local physical interaction control in a simplified fixed-embodiment setting. It does not establish general VLA superiority, cross-embodiment transfer, real-world contact robustness, or novelty relative to hierarchical RL/skill discovery. The manually designed command interface is itself a physical prior. Only after the pilot supports the hypothesis should we investigate learned interaction latents, vision, Flow Matching in command space, DAgger, or larger contact-rich tasks.
