# Planar pushing scene

Implement the environment portion of `PHYSICAL_PRIOR_EXPERIMENT.md` and a state-synchronized demonstration.
The existing document and user request authorize implementation without another design approval.

Use an original small MJCF scene rather than Pusher-v5: two revolute joints,
elevated rigid links, a circular fingertip, and a free rectangular block resting
on a table. A free joint preserves gravity-driven normal forces and Coulomb
friction; monitor height/tilt and terminate if the block leaves the planar regime.
Normalized actions map to bounded joint velocity targets. No task goal/reward
or learned policy is introduced in this scene-only step.

Physics: 0.002 s timestep, 25 substeps, 20 Hz control, 200-step episodes.
State: arm q/dq, fingertip world xy/vxy, object world xy/yaw/vxy/yaw-rate,
fingertip-object contact. Policy observation encodes yaw as sin/cos and excludes
mass/friction. Randomize valid initial poses, mass, and table/object friction.
Save simulator integration state, randomized model parameters, episode counter,
and RNG state for paired intervention replay.

Visualization uses actual MuJoCo states, rendered top-down with Matplotlib and
a standalone HTML replay with a time slider and matching state/action values.
EGL is unavailable on this host, so avoid requiring an OpenGL viewer. No synthetic
image generation. A scripted Cartesian approach/push is only a scene diagnostic.

## Implementation plan

- [x] Add real simulator tests for reset/step determinism, valid resets,
  normalization and invalid actions, contact-induced motion, yaw wrapping,
  observation layout, full restoration across randomized resets, and horizon.
- [x] Add `src/physical_prior/planar_push.xml` and `env.py`, and run tests.
- [x] Add `scripts/demo_scene.py` producing JSON/NPZ, PNG/GIF and self-contained HTML.
- [x] Inspect rendered frames, verify sample state alignment, and document results.

Review focus: physical parameters must survive state restoration; table contact
must not count as finger contact; reported velocities must be in the world frame;
observation positions/velocities must refer to the same post-step state; invalid
resets/actions must fail clearly. No formal training or comparison runs are in scope.
