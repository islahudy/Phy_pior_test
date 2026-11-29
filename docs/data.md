# Physical interaction dataset v1

Specification: `DATA_COLLECTION_SPEC.md`. This implementation collects only
task-free physical episodes; it does not train a policy or generate task experts.
One fixed 3R planar arm and one planar rectangular body are shared by all modes.

## Run

From the project root (Python environment already installed). The paths below identify
the recorded runs; choose a new output directory when repeating collection:

```bash
UV_CACHE_DIR=.cache/uv uv sync --locked
.venv/bin/python -m pytest -q
.venv/bin/python scripts/smoke_env.py --config configs/collection.yaml
# Commit source/config first. Every collection refuses dirty source and existing outputs.
.venv/bin/python scripts/collect.py --config configs/collection.yaml --budget 1000 \
  --output /nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129_calibrated
.venv/bin/python scripts/validate_dataset.py \
  --dataset /nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129_calibrated
.venv/bin/python scripts/replay_episode.py \
  --dataset /nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129_calibrated \
  --episode ep_000001 --start 20
```

Only after the smoke report and real coverage plots pass, freeze the config and run:

```bash
.venv/bin/python scripts/collect.py --config configs/collection.yaml --budget 100000 \
  --smoke-dataset /nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129_calibrated \
  --output /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129
.venv/bin/python scripts/plot_dataset.py \
  --dataset /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129
.venv/bin/python tools/audit_dataset.py \
  --dataset /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129
```

`collect.py` produces data, statistics/plots and a validation report, and returns
nonzero if validation or coverage fails. It does not automatically launch another
larger run. It refuses to overwrite an output directory. Interrupted/failed runs
remain on disk; completed shards are published atomically, incomplete shards stay
temporary. A failed run is not automatically resumed or treated as complete.
Budgets above 1000 require a passing `--smoke-dataset`: current source/config hashes
must match, coverage is recomputed from its raw records, and replay is revalidated
before the larger output directory is created.

## Raw alignment and files

Each `/episodes/ep_xxxxxx` HDF5 group stores `T+1` states and `T` transitions.
`state[k]` precedes `action[k]`; `state[k+1]` follows it. Timestamp is float64,
MuJoCo integration state is float64, other physical arrays are float32, flags bool,
and indices int32/int64. All angles are radians; raw object yaw is the unwrapped
planar joint coordinate. HDF5 datasets are chunked and LZF compressed.

The dataset's `schema.json` is the authoritative path/shape/dtype map. It includes
all required fields from sections 4.1–4.3 of the specification, `action/requested`,
and two event extensions: `force_valid` and exact `position_object` (object frame).
Actuator force summaries are optional and are not stored. Exploration command and
reward arrays use zeros with validity false; primitive ID is -1. A zero action is
valid exploration, and zero achieved object motion is retained.

Per-episode UTF-8 JSON metadata records model/config hashes, code commit, versions,
seed lineage, named actuator/geometry mappings, mass/inertia/friction, support
friction model, current initial snapshot, policy parameters and RNG state.
Raw files never contain policy normalization or encoded yaw features.

Dataset layout:

```text
manifest.json                 # status, exact budgets, episode/shard/split mapping, cost
schema.json                   # schema paths, dtypes, shapes, enum, SI units
environment/scene.xml          # frozen nominal model
environment/config.yaml        # frozen environment, exploration and gate config
shards/shard_*.hdf5            # 100 episodes per shard by default
splits/{train,val,test}.json   # lists of episode IDs
statistics.json               # real coverage, force/motion/parameter histograms
train_normalization.json      # raw-field moments from train episodes only
validation_report.json        # all schema checks and sampled initial/intermediate replay
plots/coverage.png
plots/representative_rollouts.png
outcomes.jsonl                 # derived contact/motion/failure outcome per episode
audit_summary.json             # split × collector failures, raw NaN/Inf, branch effects
```

All source-root/branch episodes share a lineage. Splits are a deterministic seeded
hash of lineage with 80/10/10 probabilities, so counts are approximate, especially
in the small smoke set. Sampling parameters are independently randomized; this
is a random holdout, not an out-of-distribution physics test. Split statistics
report actual mode counts. No per-physics-bin stratification is claimed.

## Contact time and force convention

For each physics substep, call `mj_step` and immediately read `data.contact` plus
`mj_contactForce` before any additional forward/step call. With this configured
integrator, these geometry/solver fields describe the same **pre-integration**
evaluation; record the substep start time. Only after all 25 substeps, call
`mj_forward` to prepare the endpoint state. Do not mix those endpoint contacts
with the interval force samples.

Contact frame rows are the API frame; `frame.T @ wrench_local[:3]` is the force on
geom2. Negate it when the object is geom1. Tests exercise an actual reversed MuJoCo
geom ordering, not only a sign helper. Force and torque are N and N·m; torque is
about the contact point. Interval robot impulse is the sum of these signed world
forces times 0.002 s. CSR offsets are length `T+1`, ending at the total event count.

All robot–object contacts are stored at every substep, with no fixed contact cap.
Object–table and other pair events are excluded to control storage; this exclusion
is declared in metadata. Snapshot contact flag/count mean robot–object contact
only. Geometric table touch is not robot contact and, under the strict planar
support model, does not represent a gravity-support force measurement.

## Collectors and budgets

D1 uses joint velocity commands held for 2–10 control steps, amplitude ≤0.6,
including zero actions and stopping commands into joint limits. D2 samples all
four rectangle faces, off-center points, object orientations and physical
parameters; it uses damped-Jacobian approach then inward/oblique, tangential or
retreat motion. No downstream target pose or semantic task is supplied.
After the first smoke failed direction coverage, world approach normals are
stratified into eight angular bins (jitter within bins), independently of any
downstream goal. Calibrated interaction speed is 0.04–0.07 m/s with a 0.09 m/s
Cartesian cap. No coverage threshold was relaxed; failed smoke data is retained.

Every tenth D2 root (including the first) saves state after 30 steps, then makes
three 20-step branches with distinct Cartesian motion directions. The root and
all branches share lineage. Recorded actions, snapshots and source step identify
the interventions. Failed approaches, invalid-state terminations and zero-motion
trials are retained. Branch transitions count toward D2's budget.

The exact requested control-transition budget is split 20% D1 / 80% D2. A final
episode may end early with `budget_exhausted`; paired runs use `branch_horizon`.
These are explicit collection truncations, not simulator invalidity. All approach
actions count; only feasible pose-rejection sampling (no physics steps) is outside
the transition count. No hidden unrecorded physics warmup is used.

## Gates and replay

Configured before smoke: D2 contact interval fraction ≥20%; nontrivial 10-step
windows ≥20% (>5 mm translation or >3° wrapped yaw); both yaw signs (threshold
0.001 rad) and at least 3 of 8 translation direction bins (>5 mm). D2 contact and
nontrivial-motion fractions must exceed D1. Coverage does not prove learning.

Validation checks every episode's schema, action mapping, valid masks, timestamps,
contact classification/rotation/sign, CSR and impulse accounting, hashes and
split/branch lineage. Initial and intermediate snapshots of several sampled
episodes are replayed under the saved XML/config and MuJoCo version. Report max
and RMS fingertip/object position, raw yaw and joint errors; tolerance is 1e-5
in the corresponding SI units. This tolerates float32 storage rounding; snapshots
retain float64. Restore model parameters before state, refresh derived fields,
then preserve the recorded integration warmstart for the next solver call.
Replay also compares all recorded velocities, snapshot contact, sampled contact
geometry/wrenches/world forces and interval impulses; force comparisons use
1e-5 absolute plus 1e-5 relative tolerance. Declared manifest totals/status must
agree with raw episodes. Validation reports never treat coverage as checked when
statistics are absent; scaling recomputes coverage from raw records.

Lazy windows for later training (never crosses episode boundaries):

```python
from physical_prior.dataset import iter_windows
for window in iter_windows(dataset_path, horizon=10, split='train'):
    state0, actions, future = window['state0'], window['actions'], window['future']
    achieved_effect = window['effect']  # dx, dy, wrapped dyaw; not desired command
```

## Physics limitation

The object is strictly constrained to x/y/yaw. Gravity cannot supply table-normal
loading through a missing z DOF. Accordingly table resistance is represented by
native MuJoCo `frictionloss`: mu*m*g independently along x and y, and mu*m*g*r
about yaw, with r=sqrt((width²+height²)/12). Object joint damping/armature are zero.
This is an explicitly recorded separable planar dry-friction approximation with
directional bias, not exact 3D tabletop Coulomb friction. It is identical in D1,
D2 and branches. Actual finger–object contact forces come from MuJoCo's solver.
# V2 learning adapter

`scripts/build_split_indices.py` provides a read-only adapter in `learning_data.py`.
It assembles the existing18D observation from named fields, reads applied normalized actions,
and derives3D/5D actual effects inside uninterrupted episodes. Snapshot contact is the
current input; interval contact is used only for diagnostic strata. Invalid-state endings
are excluded from the common learning pool; all valid no-contact/zero-motion data remain.
H=1/10, dimension3/5 normalizers are fit separately on eligible training windows only.
State rows and underlying transitions are deduplicated when fitting state/delta statistics.
Current data require no additional H=1 exclusions. Derived artifacts and hashes live in
`runs/physical_v2/p0/`; existing raw normalizers and episodes are not changed.
See [reproduction commands](reproduce.md) and [model interfaces](models.md).
