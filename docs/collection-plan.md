# Data collection v1 implementation plan

Specification: `DATA_COLLECTION_SPEC.md` (user approved full adoption and execution).
Scope: three-revolute-joint robot, strictly planar rectangular object, episode HDF5,
D1/D2/paired interventions, replay/force/schema/coverage validation, 1k smoke then
100k pilot only if gates pass. No model training. Preserve all old run artifacts.

## Shared interfaces / ownership

Environment task owns `src/physical_prior/env.py`, `planar_push.xml`, environment tests.
Storage task owns `src/physical_prior/dataset.py`, `validation.py`, dataset tests.
Coordinator owns policies, collection CLI, plots/replay CLI, configuration, docs and integration.

`PlanarPushEnv(config: dict | None = None, model_path: str | None = None)`:
- Config keys: `mass_range`, `friction_range`, `max_episode_steps`, `max_joint_speed`.
- Three named robot joints shoulder/elbow/wrist; two sliders object_x/object_y
  and hinge object_yaw. Expose `robot_qpos_ids`, `robot_dof_ids`, `robot_actuator_ids`.
- `reset(seed=None, options=None)`: options object_pose, fingertip_xy, mass_kg,
  friction, optional joint_position. Reject invalid reset. Returns obs (18,), info.
- `step(action)` clips finite shape (3,) action to [-1,1], returns Gym tuple;
  info keys: state (structured legacy style), physics, invalid_state,
  termination_reason, contact_during_step, contact_events, interval_impulse_world,
  applied_action, requested_action, actuator_command.
- contact_events: list of dicts with substep, time, geom_ids, position_world,
  frame, wrench_local, force_on_object_world, pair_type (0 robot_object,
  1 object_table, 2 other), force_valid (bool). Capture all robot-object events;
  excluding other events is allowed if declared. Snapshot contact count separate.
- `read_physical_state()` returns dict keyed by schema paths in section 4.1;
  includes integration_state, time and contact count. Numpy arrays native numeric.
- `save_state()` contains integration, physics, steps, rng, contact_during_step;
  `restore_state(saved)` restores model first then integration and RNG.
- `metadata_for_episode()` JSON-serializable environment metadata (includes physics,
  inertia, friction, geometry map, named actuator map, state spec, model hash,
  simulator version, reset/RNG snapshot, dimensions, dt and frame transform).
- `fingertip_jacobian()` shape (2,3); `state()` retains structured fields with 3 joint entries.
- `clip_action(action)` finite, shape checked; `max_joint_speed` rad/s scalar.

`EpisodeRecorder(metadata)`:
- `append_state(env.read_physical_state())`
- `append_transition(action, info, terminated, truncated)` uses info action/events;
  no command/reward: zero placeholders, false masks, primitive_id=-1.
- `finish()` -> `(metadata, arrays)` dictionaries, lengths validated.
`ShardWriter(output, episodes_per_shard=100)`:
- `write_episode(metadata, arrays)`; `close()`; context-manager optional.
- atomically rename complete shards, LZF chunking, no overwrite.
`validate_dataset(path, replay_count=6)` -> report dict AND writes validation_report.json;
  reads manifest: episodes list entries {episode_id, shard, num_steps, lineage_id,
  collection_mode, split}; environment/config.yaml with environment config;
  environment/scene.xml; splits files JSON lists of episode IDs.
- `replay_episode(path, episode_id, start=0)` -> errors report (max/rms position,
  yaw/joint), uses metadata initial_snapshot and per-state integration snapshots;
  actual stored actuator commands in double precision may be reconstructed from
  float32 normalized actions (collector applies float32 action consistently).
- validator checks state/transition/event alignment, dtypes, finiteness, IDs,
  masks, timestamps, force transform/sign, impulse recomputation, splits/lineage,
  replay and declared tolerances; collector coordinator computes statistics/gates.

## Physics decision to verify

Strict x/y/yaw joints remove vertical gravity loading at the table. Use native
MuJoCo generalized dry-friction constraints (`frictionloss`) for the planar
support resistance, explicitly parameterized by mu*mass*g (x/y) and a documented
rectangle effective radius (yaw), with zero object joint damping/armature.
This is a separable planar Coulomb-friction approximation, not a claim of exact
3D tabletop contact. Do not induce interpenetration to fake support forces.
Finger/block contact wrenches are measured from the MuJoCo contact solver.
Record actual resistance values and distinguish geometric table touch from load.

## Execution / acceptance

- [x] Environment/contact tests incl swapped geom order, planarity, random reset,
  clipping, known push force sign, friction dissipation, intermediate restore.
- [x] Atomic HDF5 writer, schema validator and replay; negative corruption tests.
- [x] D1 correlated actions, D2 sampled faces/offsets/directions, branch lineage.
- [x] Initialize/commit code; lock h5py; run 1k smoke in a new NAS directory.
- [x] Validate shape/time/force/replay/splits; inspect real coverage plots.
- [ ] Freeze config/gates; commit; collect exactly 100k transitions (20/80 D1/D2).
- [ ] Final validation, statistics, train-only normalization and representative plots.

Coverage gates fixed before smoke: D2 interval contact >=0.20; D2 10-step
nontrivial motion >=0.20 (>0.005 m or >3 degrees); both yaw signs and >=3
translation bins (8 bins, nontrivial translations). D2 contact and motion must
exceed D1. Calibration changes only with recorded smoke evidence.
