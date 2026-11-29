# Task-Free Physical Interaction Dataset — Collection Specification

## 1. Agent goal and scope

Implement a reproducible MuJoCo data collection pipeline for a fixed robot interacting with rigid objects. The scientific purpose is to learn the relationship between robot actions and physical state changes without downstream task demonstrations or language labels. Preserve raw physical observations so future forward dynamics, inverse dynamics, interaction control and model-based iterative training can reuse the same dataset.

This assignment is **data collection only**. Do not implement PPO training, Flow Matching, VLA, WAM, visual encoders, or downstream task experts. Provide a working collector, validator, replay utility, documentation and pilot dataset. Reuse existing repository components and mature libraries where possible.

## 2. Environment

Use MuJoCo Python API, Gymnasium, NumPy and h5py. Inspect existing environment code first; reuse it if compatible. Otherwise create a minimal MJCF scene. Gymnasium Pusher may serve as a reference but do not assume it already provides the required planar orientation or contact interfaces.

| Component | Initial configuration |
|---|---|
| Robot | Fixed planar 3-revolute-joint arm, circular rigid fingertip |
| Object | One rectangular rigid block, constrained to planar x/y/yaw motion on a table |
| Action | Three bounded normalized joint velocity commands |
| Control period | 0.05 s (20 Hz) |
| Physics timestep | 0.002 s (25 physics steps per control interval) |
| Observation | Ground-truth physical state; no RGB/depth/point cloud |
| Episode length | Up to 100 control steps; earlier termination for invalid states |
| Geometry | One rectangle initially, e.g. 0.08 × 0.05 × 0.04 m full dimensions |
| Randomization | Feasible initial robot configuration, object pose, mass, inertia consistent with mass/geometry, friction |

Initial proposed mass range: 0.1–0.3 kg; sliding friction range: 0.3–0.9. Calibrate ranges, workspace, joint limits, actuator velocity limits and servo gains during smoke tests, then freeze the configuration before formal collection. Record actual values. Do not silently use different physics for different collectors. Reject interpenetrating reset configurations. Distinguish robot–object contacts from object–table contacts and other collisions. Use explicit geom names/groups. Keep the robot embodiment fixed.

References (implementation starting points, not required dependencies beyond the selected libraries):
- https://github.com/google-deepmind/mujoco
- https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html
- https://github.com/Farama-Foundation/Gymnasium
- https://gymnasium.farama.org/environments/mujoco/pusher/

## 3. Time and coordinate conventions

The atomic storage unit is an episode, not an action chunk. For T executed actions, record T+1 state observations and T transition records:

$$
(C_0,a_0,C_1,a_1,\ldots,a_{T-1},C_T).
$$

At control index k: record C_k immediately before applying a_k, hold the actuator command across the physics substeps, then record C_{k+1}. Never cross episode boundaries when constructing windows. State-indexed fields have length T+1; transition-indexed fields have length T. Save timestamps in seconds. All spatial quantities use the fixed robot base/world frame (define the transform if these frames differ). Use SI units, radians, and positive counterclockwise yaw about +z. Preserve raw yaw; encode sin/cos or wrap differences only when deriving training examples.

Record the action actually applied, including clipping. The actual joint velocity is an observed response, not the velocity command. Contact forces are physical responses, not commanded actions.

## 4. HDF5 storage schema (v1)

Directory layout:

```text
datasets/physical_interaction_v1/
  manifest.json
  schema.json
  environment/scene.xml
  environment/config.yaml
  shards/shard_00000.hdf5
  splits/{train,val,test}.json
  statistics.json
  validation_report.json
```

Each shard contains episode groups `/episodes/<episode_id>/`. Use h5py, chunked arrays and LZF (or gzip if needed). Write to temporary files and rename completed shards atomically. Use unique IDs and one writer per shard. Suggested shard size: 100–500 episodes; configurable. State/action floating arrays are float32; integration snapshots and timestamps retain float64; IDs int32/int64, flags bool. No normalization or feature extraction in raw files.

### 4.1 State-indexed arrays

| Path | Shape | Meaning |
|---|---|---|
| robot/joint_pos | [T+1,3] | Joint angles, rad |
| robot/joint_vel | [T+1,3] | Joint velocities, rad/s |
| robot/eef_pos | [T+1,2] | Fingertip xy, m |
| robot/eef_vel | [T+1,2] | Fingertip xy velocity, m/s |
| world/object_pos | [T+1,2] | Block center xy, m |
| world/object_yaw | [T+1,1] | Block yaw, rad |
| world/object_linvel | [T+1,2] | Block xy velocity, m/s |
| world/object_angvel | [T+1,1] | Block yaw rate, rad/s |
| contact/flag | [T+1] | Robot–object contact at state snapshot |
| contact/count | [T+1] | Robot–object contact count at snapshot |
| simulator/integration_state | [T+1,N] | Full MuJoCo integration state, native precision |
| timestamp | [T+1] | Simulation time, s |

The derived policy observation has 18 dimensions when yaw is encoded as sin/cos and contact flag as one scalar. Do not hardcode simulator qpos/qvel indices: resolve named joints/bodies/sites and verify coordinate transforms.

### 4.2 Transition-indexed arrays

| Path | Shape | Meaning |
|---|---|---|
| action/normalized | [T,3] | Applied normalized action after clipping |
| action/command | [T,3] | Actual actuator velocity target in rad/s |
| action/requested | [T,3] | Optional unclipped requested action |
| action/actuator_force | [T,3] | Optional actuator force/torque summary; document aggregation |
| command/desired_effect | [T,3] | Desired local object dx, dy, dyaw, if provided |
| command/valid_mask | [T] | Whether a desired effect exists |
| command/primitive_id | [T] | Primitive identifier, -1 if absent |
| reward | [T] | Collection reward, if defined |
| reward_valid | [T] | Whether reward exists |
| terminated | [T] | Environment termination |
| truncated | [T] | Time-limit truncation |
| contact/interval_any | [T] | Any robot–object contact during control interval |
| contact/interval_impulse_world | [T,3] | Integrated force on object from robot, N·s |

For exploration without a command or reward, store zero placeholders with valid masks false. Zero displacement is a legitimate command, not a missing-value sentinel. No task ID or language is required. Preserve failure and no-contact intervals; never relabel them as successful expert actions.

### 4.3 Contact events

Contact may occur between control observations. Capture events at physics-substep resolution, or explicitly mark a reduced-resolution pilot as such. Use ragged flattened arrays, avoiding silent truncation or a fixed maximum contact count:

| Path | Shape | Meaning |
|---|---|---|
| contact/events/offsets | [T+1] | CSR-style offsets for events belonging to each control interval |
| contact/events/substep | [M] | Physics substep index within interval |
| contact/events/time | [M] | Contact sample time in seconds |
| contact/events/geom_ids | [M,2] | MuJoCo geom1/geom2 IDs |
| contact/events/position_world | [M,3] | Contact point, m |
| contact/events/frame | [M,3,3] | MuJoCo contact frame, rows as returned by API |
| contact/events/wrench_local | [M,6] | Raw mj_contactForce output (force then torque) |
| contact/events/force_on_object_world | [M,3] | Force on object, world coordinates |
| contact/events/pair_type | [M] | Enum: robot_object, object_table, other |

Store geometry ID-to-name mapping in the environment manifest. Use MuJoCo `mj_contactForce`; verify frame rotation and force sign against a simple known push, including swapped geom order. Read contacts and forces from the same valid physics evaluation; document exact sampling point in the MuJoCo step sequence. Do not combine stale solver forces with newly evaluated contact geometry. Interval impulse is the sum of consistently signed robot–object force samples times physics_dt (numerical approximation). Contact torque is about the contact point unless otherwise documented; net object torque requires the moment arm. If a force cannot be obtained reliably, flag it invalid and explain the limitation rather than fabricate zeros. Store all robot–object events; optionally store other pairs separately if data volume is excessive, but document exclusions.

## 5. Simulator replay and metadata

Use `mj_stateSize`, `mj_getState` and `mj_setState` with `mjtState.mjSTATE_INTEGRATION`; store the state spec value, MuJoCo version, model hash, and state length. Restore model parameters before restoring data, use the appropriate forward/update calls, and verify replay empirically. Save model assets/config, actuator mapping, randomized parameters, controller internal state and RNG state where needed. A snapshot alone is not a guarantee of exact replay across versions or solver configurations.

Store episode metadata as UTF-8 JSON or HDF5 attribute, including:

```json
{
  "episode_id": "ep_000001",
  "schema_version": "1.0",
  "environment_id": "planar_push_v1",
  "collection_mode": "contact_exploration",
  "seed": 42,
  "num_steps": 100,
  "control_dt": 0.05,
  "physics_dt": 0.002,
  "robot": {"type": "planar_3dof", "action_dim": 3},
  "object": {"geometry": "box", "size_m": [0.08, 0.05, 0.04], "mass_kg": 0.15, "friction": [0.6, 0.005, 0.0001]},
  "task": null,
  "controller_checkpoint": null,
  "counterfactual_group_id": null,
  "termination_reason": "time_limit"
}
```

The numbers above are examples. Also record actual inertia, relevant friction values for both interacting surfaces, initial state, environment/config hash, collection code Git commit, library versions, action units/limits, geometry map, and RNG seed lineage. If using external disturbances, record their timing and applied forces. Store enough information to restore each randomized model, not just a nominal XML.

## 6. Collection policies

### D1 — Random motor exploration

Generate bounded, temporally correlated joint velocity commands (e.g. piecewise constant commands held for randomly sampled 2–10 control steps, with optional smoothing). Randomize legal initial robot and object states. Include free-space movement, near-contact configurations and zero actions. Avoid unsafe joint limits and invalid simulation states. This data alone does not establish physical interaction learning.

### D2 — Contact-centric exploration (primary)

1. Sample valid initial state and object physical parameters.
2. Sample a surface point on the block and an approach direction. Sample all accessible faces and off-center contacts, not just the center.
3. Use a simple Jacobian damped least-squares controller or existing IK to approach the sampled point. Record approach actions as part of the episode.
4. Sample an interaction direction, speed and duration independently of downstream tasks. Include inward normal, oblique/tangential and retreat movements; off-center pushing is important for rotation.
5. Execute the motion with bounded commands, recording contact establishment, sliding, contact loss and actual object response.
6. Keep failures and zero-motion trials with outcome metadata. Do not filter based on a semantic task or desired final object pose.

Use a scripted exploration policy only to access diverse interaction regions, not a downstream task solver. Preserve unsuccessful approaches. Tune reset distribution and approach speed on pilot data to avoid spending most of the dataset waving in free space.

### D3 — Controller rollouts (later, optional interface)

Support a plug-in collector for a future pretrained controller. It may sample local object displacement commands (initial suggested ranges ±0.03 m per axis and ±15° yaw over 10 control steps) and record desired effect, achieved effect, reward and checkpoint. Do not train this controller in this assignment. D3 is not required for the initial dataset.

### Counterfactual branches

For a small subset of D2 states, restore the exact same simulator snapshot and randomized model, then apply distinct bounded actions or action sequences. Assign a common counterfactual_group_id. Record branch start and action sequence. Keep all branches in the same split. Check that direction changes produce varied physically plausible responses. Count branch transitions in the total budget.

### Initial budget

- Smoke test: approximately 1,000 transitions, both D1 and D2, plus several replay/branch tests.
- Pilot dataset: 100,000 executed control transitions, approximately 20% D1 and 80% D2 (count transitions, not episodes). Counterfactual branches count toward D2. D3 excluded.
- Stop and report if coverage or replay validation fails. Do not scale up automatically. Measure collection throughput and disk use before committing to larger budgets.

## 7. Reference pseudocode

The following is an interface sketch, not a drop-in implementation; reuse actual environment and MuJoCo APIs.

```python
for episode_id, seed in episode_schedule:
    obs, info = env.reset(seed=seed)
    recorder = EpisodeRecorder(metadata=env.metadata_for_episode())
    recorder.append_state(env.read_physical_state(), env.snapshot())
    policy.reset(env, seed)
    for k in range(max_steps):
        requested = policy.act(obs)
        applied = env.clip_action(requested)
        # step must capture contact events inside the physics substep loop
        obs, reward, terminated, truncated, info = env.step(applied)
        recorder.append_transition(applied, info["actuator_command"],
                                   info["contact_events"], reward,
                                   terminated, truncated)
        recorder.append_state(env.read_physical_state(), env.snapshot())
        if terminated or truncated:
            break
    recorder.validate_lengths()
    writer.write_episode(recorder)
```

For downstream loading, derive windows lazily:

```python
# state[k] and action[k] are aligned; endpoint is state[k+H]
state0 = state[k]
actions = action[k:k+H]
future = state[k+1:k+H+1]
effect = object_pose[k+H] - object_pose[k]
effect[2] = wrap_angle(effect[2])
```

No future frame, learned embedding or precomputed training chunk is required for collection. Only form windows within an episode. Distinguish hindsight achieved effect from desired command.

## 8. Splits and dataset statistics

Create deterministic episode-level train/val/test manifests (suggested 80/10/10). Group counterfactual branches and duplicate/replayed trajectories by source reset or lineage before splitting. Stratify by collection mode and physics ranges where feasible. A separate held-out physics test (e.g. disjoint friction or mass range) can be added, but do not call random held-out episodes out-of-distribution. Compute normalization statistics from train only and save separately; never overwrite raw records.

Generate statistics for:
- Counts of episodes, transitions, failures and termination reasons by collector and split.
- Applied action ranges and distributions, object displacement and wrapped yaw change over 1/10 control steps.
- Contact fraction, contact duration, contact location on object, force/impulse distribution, establishment and loss.
- Near-zero object motion fraction, positive/negative rotation, translation direction bins, coverage by mass/friction.
- Replay errors, missing/invalid contact force records, NaN/Inf counts, dataset size and collection throughput.

Use plots from actual data. Inspect whether D2 provides substantially more robot–object contacts and meaningful object motion than D1; if not, diagnose before generating more data. Do not invent coverage thresholds post hoc; record pilot thresholds before scaling. Suggested initial coverage gate: D2 contact-interval fraction at least 20%, nontrivial 10-step object motion in at least 20% of valid D2 windows, with both yaw signs and multiple translation directions represented. Define nontrivial as >5 mm translation or >3° yaw; adjust only during smoke tests with documented rationale. These are engineering pilot targets, not research results.

## 9. Required validation and acceptance

- All state arrays length T+1, transition arrays length T, contact offsets monotonic and ending at M; no unexpected NaN/Inf or invalid IDs.
- Verify timestamps, action bounds, units and actual actuator command mapping.
- Confirm robot–object contact labels and world force direction using a known push; distinguish table contacts.
- Restore several randomized episodes and replay recorded actions; compare state trajectories with declared tolerances under the same model/version. Report max and RMS position/yaw/joint errors. Diagnose divergence rather than assume exact determinism.
- Restore intermediate snapshots and verify branches start at identical states and model parameters.
- No split leakage by episode/branch lineage; reproducible manifests from fixed seeds.
- Render several representative rollout videos or trajectory plots for manual inspection; raw RGB storage remains out of scope.
- Validate coverage gate and report failed cases. Report actual transition counts and cost.

## 10. Engineering constraints and deliverables

Reuse existing code before adding modules; keep a single environment, collector interface and schema. Pin dependencies and record references/commits/licenses. Avoid unrelated refactoring, large new frameworks or duplicated simulation wrappers. Do not overwrite prior datasets; version changes to schemas/configurations. Store large datasets and artifacts outside Git. Preserve raw results and failed runs.

Provide runnable commands (names may follow existing repository conventions) for environment smoke test, collection, replay, validation and plotting, for example:

```bash
python -m scripts.smoke_env --config configs/collection.yaml
python -m scripts.collect --config configs/collection.yaml --budget 1000 --output datasets/smoke
python -m scripts.validate_dataset --dataset datasets/smoke
python -m scripts.replay_episode --dataset datasets/smoke --episode ep_000001
python -m scripts.collect --config configs/collection.yaml --budget 100000 --output datasets/physical_interaction_v1
python -m scripts.validate_dataset --dataset datasets/physical_interaction_v1
```

Maintain concise `docs/data.md` (schema, units, alignment, collection and replay instructions), `docs/environment.md` (physics and actuators), `docs/progress.md` (milestones/blockers), and `docs/references.md` (reused code and versions). Deliver dataset manifest, schema, splits, actual validation report and coverage plots alongside the collector. Each reported run must identify code commit, config, seeds and output path.

**Execution order:** inspect repository → environment smoke test → 1k collection → replay/contact validation → coverage inspection → freeze config → 100k pilot → final report. If blocked, preserve reproducible partial results and explain the blocker. Do not begin model training.

## 11. Scientific limitation

The dataset is task-free with respect to downstream semantic tasks, not devoid of engineered exploration biases. Contact-seeking scripts and reset distributions are deliberate priors. The pilot does not prove transfer, sim-to-real generalization, or superiority to VLA; it supplies data for later controlled tests. All proposed ranges and budgets must be verified in the actual environment.
