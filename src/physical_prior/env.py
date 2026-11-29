"""Three-revolute-joint planar pushing with substep physical contact records."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


ENV_DEFAULTS = {
    "mass_range": [0.1, 0.3],
    "friction_range": [0.3, 0.9],
    "max_episode_steps": 100,
    "max_joint_speed": 1.5,
}


def wrap_angle(angle: float) -> float:
    """Wrap a derived angular displacement to [-pi, pi); raw yaw stays unwrapped."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class PlanarPushEnv(gym.Env):
    """One fixed robot embodiment and physical model for all exploration modes.

    Actions are normalized joint velocity targets, not measured velocities.
    The block has exactly x/y/yaw DOFs; native generalized frictionloss supplies
    separable planar Coulomb resistance because constrained z bears no gravity.
    """

    metadata = {"render_modes": [], "render_fps": 20}
    observation_names = (
        "q_shoulder", "q_elbow", "q_wrist", "dq_shoulder", "dq_elbow", "dq_wrist",
        "tip_x", "tip_y", "tip_vx", "tip_vy", "object_x", "object_y",
        "object_sin_yaw", "object_cos_yaw", "object_vx", "object_vy",
        "object_yaw_rate", "finger_object_contact",
    )
    frame_skip = 25
    max_episode_steps = 100
    max_joint_speed = 1.5
    base_xy = np.array([-0.32, 0.0])
    link_lengths = np.array([0.28, 0.16, 0.08])
    object_size = np.array([0.08, 0.05, 0.04])
    robot_joint_names = ("shoulder", "elbow", "wrist")
    object_joint_names = ("object_x", "object_y", "object_yaw")

    def __init__(self, config=None, model_path=None):
        self.config = deepcopy(ENV_DEFAULTS)
        if config is not None:
            unknown = config.keys() - self.config.keys()
            if unknown:
                raise ValueError(f"Unknown environment configuration: {sorted(unknown)}")
            self.config.update(deepcopy(config))
        for name in ("mass_range", "friction_range"):
            limits = np.asarray(self.config[name], dtype=float)
            if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] <= limits[1]:
                raise ValueError(f"{name} must be positive finite [minimum, maximum]")
        self.max_episode_steps = int(self.config["max_episode_steps"])
        self.max_joint_speed = float(self.config["max_joint_speed"])
        if self.max_episode_steps <= 0 or not np.isfinite(self.max_joint_speed) or self.max_joint_speed <= 0:
            raise ValueError("Episode length and joint speed must be positive")
        self.model_path = Path(model_path) if model_path else Path(__file__).with_name("planar_push.xml")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.model_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.data = mujoco.MjData(self.model)
        self.robot_joint_ids = np.array([self.model.joint(n).id for n in self.robot_joint_names])
        self.robot_qpos_ids = self.model.jnt_qposadr[self.robot_joint_ids].copy()
        self.robot_dof_ids = self.model.jnt_dofadr[self.robot_joint_ids].copy()
        self.robot_actuator_ids = np.array([self.model.actuator(f"{n}_velocity").id for n in self.robot_joint_names])
        self.object_joint_ids = np.array([self.model.joint(n).id for n in self.object_joint_names])
        self.object_qpos_ids = self.model.jnt_qposadr[self.object_joint_ids].copy()
        self.object_dof_ids = self.model.jnt_dofadr[self.object_joint_ids].copy()
        self.model.actuator_ctrlrange[self.robot_actuator_ids] = [-self.max_joint_speed, self.max_joint_speed]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(18,), dtype=np.float32)
        self.render_mode = None
        self._object = self.model.body("object").id
        self._block = self.model.geom("block").id
        self._finger = self.model.geom("finger").id
        self._table = self.model.geom("table").id
        self._tip = self.model.site("tip").id
        self._inertia_per_kg = self.model.body_inertia[self._object].copy() / self.model.body_mass[self._object]
        # RMS radius of a uniform rectangular support patch (documented approximation).
        self._support_radius = float(np.sqrt(np.sum(self.object_size[:2] ** 2) / 12))
        self._steps = 0
        self._contact_during_step = False
        self._initial_snapshot = None
        self._reset_seed = None
        self.physics_dt = float(self.model.opt.timestep)
        self.control_dt = self.frame_skip * self.physics_dt
        self.integration_state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.integration_state_size = mujoco.mj_stateSize(self.model, self.integration_state_spec)
        self._position_jacobian = np.zeros((3, self.model.nv))

    def _set_physics(self, mass, friction):
        if not np.isfinite([mass, friction]).all() or mass <= 0 or friction <= 0:
            raise ValueError("Mass and friction must be positive finite values")
        self.model.body_mass[self._object] = mass
        self.model.body_inertia[self._object] = self._inertia_per_kg * mass
        # Equal-priority MuJoCo geom contacts use max friction from the two surfaces.
        self.model.geom_friction[[self._table, self._block, self._finger], 0] = friction
        resistance = friction * mass * abs(self.model.opt.gravity[2])
        self.model.dof_frictionloss[self.object_dof_ids] = [resistance, resistance, resistance * self._support_radius]
        mujoco.mj_setConst(self.model, self.data)

    def _inverse_kinematics(self, xy, wrist=0.0):
        """Analytic 3R IK with a chosen wrist angle and the elbow-down branch."""
        x, y = np.asarray(xy, dtype=float) - self.base_xy
        first, second, third = self.link_lengths
        effective = second + third * np.exp(1j * wrist)
        length = abs(effective)
        cosine = (x * x + y * y - first**2 - length**2) / (2 * first * length)
        if not np.isfinite(cosine) or abs(cosine) > 1:
            raise ValueError("Fingertip position is unreachable")
        bend = -np.arccos(cosine)
        shoulder = np.arctan2(y, x) - np.arctan2(length * np.sin(bend), first + length * np.cos(bend))
        q = np.array([shoulder, bend - np.angle(effective), wrist])
        limits = self.model.jnt_range[self.robot_joint_ids]
        if np.any(q < limits[:, 0] + .05) or np.any(q > limits[:, 1] - .05):
            raise ValueError("Fingertip position exceeds joint limits")
        return q

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        unknown = options.keys() - {"object_pose", "fingertip_xy", "mass_kg", "friction", "joint_position"}
        if unknown:
            raise ValueError(f"Unknown reset options: {sorted(unknown)}")
        if "joint_position" in options and "fingertip_xy" in options:
            raise ValueError("Specify either joint_position or fingertip_xy, not both")
        mass = float(options.get("mass_kg", self.np_random.uniform(*self.config["mass_range"])))
        friction = float(options.get("friction", self.np_random.uniform(*self.config["friction_range"])))
        self._set_physics(mass, friction)
        for _ in range(1000):
            pose = np.asarray(options.get("object_pose", [self.np_random.uniform(-0.01, 0.14),
                              self.np_random.uniform(-0.12, 0.12), self.np_random.uniform(-np.pi, np.pi)]), dtype=float)
            if pose.shape != (3,) or not np.isfinite(pose).all():
                raise ValueError("object_pose must be finite [x, y, yaw]")
            direction = self.np_random.uniform(-np.pi, np.pi)
            distance = self.np_random.uniform(0.065, 0.15)
            xy = np.asarray(options.get("fingertip_xy", pose[:2] + distance * np.array([np.cos(direction), np.sin(direction)])), dtype=float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError("fingertip_xy must be finite [x, y]")
            if "joint_position" in options:
                q = np.asarray(options["joint_position"], dtype=float)
                limits = self.model.jnt_range[self.robot_joint_ids]
                if q.shape != (3,) or not np.isfinite(q).all() or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                    raise ValueError("joint_position must be three finite angles within joint limits")
            else:
                try:
                    q = self._inverse_kinematics(xy, wrist=self.np_random.uniform(-.7, .7))
                except ValueError:
                    # At the outer reach boundary some wrist angles are infeasible.
                    if "fingertip_xy" in options:
                        q = self._inverse_kinematics(xy)
                    else:
                        continue
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.robot_qpos_ids] = q
            self.data.qpos[self.object_qpos_ids] = pose
            mujoco.mj_forward(self.model, self.data)
            legal = not self._invalid() and not self._contact() and all(c.dist >= -1e-6 for c in self.data.contact)
            if legal:
                break
            if "object_pose" in options and ("fingertip_xy" in options or "joint_position" in options):
                raise ValueError("Reset is outside workspace or interpenetrating")
        else:
            raise ValueError("Unable to sample a valid initial state")
        self._steps = 0
        self._contact_during_step = False
        self._reset_seed = seed
        self._initial_snapshot = self.save_state()
        return self._observation(), self._info()

    def _is_robot_object(self, contact):
        return (contact.geom1 == self._block and contact.geom2 == self._finger or
                contact.geom1 == self._finger and contact.geom2 == self._block)

    def _contact_count(self):
        return sum(self._is_robot_object(c) and c.dist <= 0 for c in self.data.contact)

    def _contact(self):
        return bool(self._contact_count())

    def _invalid(self):
        xy = self.data.qpos[self.object_qpos_ids[:2]]
        q = self.data.qpos[self.robot_qpos_ids]
        limits = self.model.jnt_range[self.robot_joint_ids]
        return bool(not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                    or np.any(q < limits[:, 0] - .02) or np.any(q > limits[:, 1] + .02)
                    or not (-0.14 <= xy[0] <= 0.34 and abs(xy[1]) <= 0.28))

    def state(self):
        tip_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self._tip, tip_velocity, 0)
        return {"time_s": float(self.data.time), "joint_position": self.data.qpos[self.robot_qpos_ids].tolist(),
                "joint_velocity": self.data.qvel[self.robot_dof_ids].tolist(),
                "fingertip_position": self.data.site_xpos[self._tip, :2].tolist(),
                "fingertip_velocity": tip_velocity[3:5].tolist(),
                "object_pose": self.data.qpos[self.object_qpos_ids].tolist(),
                "object_velocity": self.data.qvel[self.object_dof_ids].tolist(),
                "contact": self._contact()}

    def _observation(self):
        s = self.state()
        return np.asarray([*s["joint_position"], *s["joint_velocity"],
                           *s["fingertip_position"], *s["fingertip_velocity"],
                           *s["object_pose"][:2], np.sin(s["object_pose"][2]), np.cos(s["object_pose"][2]),
                           *s["object_velocity"], float(s["contact"])], dtype=np.float32)

    def _physics(self):
        return {"mass_kg": float(self.model.body_mass[self._object]),
                "friction": float(self.model.geom_friction[self._block, 0]),
                "inertia_kg_m2": self.model.body_inertia[self._object].tolist(),
                "planar_frictionloss": self.model.dof_frictionloss[self.object_dof_ids].tolist()}

    def _info(self):
        invalid = self._invalid()
        reason = "invalid_state" if invalid else "time_limit" if self._steps >= self.max_episode_steps else None
        return {"state": self.state(), "physics": self._physics(), "invalid_state": invalid,
                "termination_reason": reason, "contact_during_step": self._contact_during_step}

    def clip_action(self, action):
        requested = np.asarray(action, dtype=float)
        if requested.shape != (3,) or not np.isfinite(requested).all():
            raise ValueError("action must have shape (3,) and finite values")
        return np.clip(requested, -1, 1).astype(np.float32)

    def _contact_events(self, substep, time):
        events = []
        for index, contact in enumerate(self.data.contact):
            if not self._is_robot_object(contact):
                continue
            wrench = np.empty(6)
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            frame = contact.frame.reshape(3, 3).copy()
            # API wrench is force on geom2 from geom1, in the row-wise contact frame.
            sign = 1 if contact.geom2 == self._block else -1
            world_force = sign * (frame.T @ wrench[:3])
            valid = bool(np.isfinite(wrench).all() and np.isfinite(world_force).all())
            events.append({"substep": substep, "time": time,
                           "geom_ids": [int(contact.geom1), int(contact.geom2)],
                           "position_world": contact.pos.copy(), "frame": frame,
                           "position_object": self.data.xmat[self._object].reshape(3, 3).T @
                                              (contact.pos - self.data.xpos[self._object]),
                           "wrench_local": wrench, "force_on_object_world": world_force,
                           "pair_type": 0, "force_valid": valid})
        return events

    def step(self, action):
        applied = self.clip_action(action)
        command = applied.astype(np.float64) * self.max_joint_speed
        self.data.ctrl[self.robot_actuator_ids] = command
        self._contact_during_step = False
        events = []
        impulse = np.zeros(3)
        for substep in range(self.frame_skip):
            sample_time = float(self.data.time)
            mujoco.mj_step(self.model, self.data)
            # mj_step integrates qpos/qvel but leaves contact geometry and solver
            # forces from the SAME pre-integration evaluation. Capture both here,
            # before any forward or next step overwrites that evaluation.
            subevents = self._contact_events(substep, sample_time)
            events.extend(subevents)
            self._contact_during_step |= bool(subevents)
            for event in subevents:
                impulse += event["force_on_object_world"] * self.physics_dt
        # Refresh endpoint kinematics/contact separately from the interval samples.
        mujoco.mj_forward(self.model, self.data)
        self._steps += 1
        info = self._info()
        info.update({"contact_events": events, "interval_impulse_world": impulse,
                     "applied_action": applied.copy(), "requested_action": np.asarray(action, dtype=float).copy(),
                     "actuator_command": command})
        return self._observation(), 0.0, info["invalid_state"], self._steps >= self.max_episode_steps, info

    def fingertip_jacobian(self):
        mujoco.mj_jacSite(self.model, self.data, self._position_jacobian, None, self._tip)
        return self._position_jacobian[:2, self.robot_dof_ids].copy()

    def _integration_state(self):
        integration = np.empty(self.integration_state_size, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, integration, self.integration_state_spec)
        return integration

    def read_physical_state(self):
        state = self.state()
        return {
            "robot/joint_pos": np.asarray(state["joint_position"]),
            "robot/joint_vel": np.asarray(state["joint_velocity"]),
            "robot/eef_pos": np.asarray(state["fingertip_position"]),
            "robot/eef_vel": np.asarray(state["fingertip_velocity"]),
            "world/object_pos": np.asarray(state["object_pose"][:2]),
            "world/object_yaw": np.asarray(state["object_pose"][2:]),
            "world/object_linvel": np.asarray(state["object_velocity"][:2]),
            "world/object_angvel": np.asarray(state["object_velocity"][2:]),
            "contact/flag": state["contact"], "contact/count": self._contact_count(),
            "simulator/integration_state": self._integration_state(), "timestamp": float(self.data.time),
        }

    def save_state(self):
        return {"integration": self._integration_state(), "physics": self._physics(),
                "steps": self._steps, "rng": deepcopy(self.np_random.bit_generator.state),
                "reset_seed": self._reset_seed,
                "contact_during_step": self._contact_during_step}

    def restore_state(self, saved):
        self._set_physics(saved["physics"]["mass_kg"], saved["physics"]["friction"])
        integration = np.asarray(saved["integration"], dtype=np.float64)
        if integration.shape != (self.integration_state_size,) or not np.isfinite(integration).all():
            raise ValueError("Invalid integration state")
        mujoco.mj_setState(self.model, self.data, integration, self.integration_state_spec)
        mujoco.mj_forward(self.model, self.data)
        # Forward refreshes derived fields but also replaces warmstart. Preserve
        # the saved integration fields so the next solver sees the exact snapshot.
        mujoco.mj_setState(self.model, self.data, integration, self.integration_state_spec)
        self._steps = int(saved["steps"])
        self.np_random.bit_generator.state = deepcopy(saved["rng"])
        self._contact_during_step = bool(saved["contact_during_step"])
        self._reset_seed = saved.get("reset_seed")
        self._initial_snapshot = self.save_state()

    def metadata_for_episode(self):
        if self._initial_snapshot is None:
            raise RuntimeError("reset must precede episode metadata")
        geom_names = {str(i): mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(self.model.ngeom)}
        result = {
            "schema_version": "1.0", "environment_id": "planar_push_v1", "seed": self._reset_seed,
            "control_dt": self.control_dt, "physics_dt": self.physics_dt, "frame_skip": self.frame_skip,
            "max_episode_steps": self.max_episode_steps, "max_joint_speed": self.max_joint_speed,
            "robot": {"type": "planar_3dof", "action_dim": 3, "base_xy": self.base_xy,
                      "link_lengths_m": self.link_lengths, "joint_names": self.robot_joint_names},
            "object": {"geometry": "box", "size_m": self.object_size,
                       "mass_kg": float(self.model.body_mass[self._object]),
                       "inertia_kg_m2": self.model.body_inertia[self._object],
                       "friction": self.model.geom_friction[self._block]},
            "physics": self._physics(), "initial_snapshot": self.save_state(),
            "model_hash": self.model_hash, "model_hash_algorithm": "sha256_xml_bytes",
            "environment_config": self.config,
            "config_hash": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "mujoco_version": mujoco.__version__, "integration_state_spec": int(self.integration_state_spec),
            "integration_state_size": self.integration_state_size,
            "integrator": mujoco.mjtIntegrator(self.model.opt.integrator).name,
            "geom_id_to_name": geom_names, "robot_geom_ids": [self._finger],
            "object_geom_ids": [self._block], "table_geom_ids": [self._table],
            "geom_friction": {geom_names[str(i)]: self.model.geom_friction[i] for i in (self._finger, self._block, self._table)},
            "actuator_map": [{"id": int(a), "name": self.model.actuator(int(a)).name,
                              "joint": name, "velocity_limit_rad_s": self.max_joint_speed,
                              "force_range_Nm": self.model.actuator_forcerange[a],
                              "velocity_gain": float(self.model.actuator_gainprm[a, 0])}
                             for a, name in zip(self.robot_actuator_ids, self.robot_joint_names)],
            "frame": {"name": "world", "robot_base_to_world_translation_m": [-.32, 0, .10],
                      "robot_base_to_world_rotation": np.eye(3), "yaw_positive": "counterclockwise_about_+z"},
            "support_friction": {"model": "separable_planar_coulomb_frictionloss",
                "translation_resistance_N": "mu * mass * abs(gravity_z) per x/y axis",
                "yaw_resistance_Nm": "mu * mass * abs(gravity_z) * sqrt((width^2+height^2)/12)",
                "effective_radius_m": self._support_radius,
                "limitation": "Separable generalized resistance, not exact 3D tabletop contact; constrained z removes gravity loading. Geometric table touch does not measure support load.",
                "object_joint_damping": self.model.dof_damping[self.object_dof_ids],
                "object_joint_armature": self.model.dof_armature[self.object_dof_ids]},
            "contact_recording": {"resolution": "every_physics_substep", "stored_pair_types": ["robot_object"],
                "excluded_pair_types": ["object_table", "other"],
                "snapshot_flag": "robot_object_only", "force_valid": "finite mj_contactForce result",
                "sampling": "Immediately after mj_step, before forward: contact geometry and constraint wrench are both from pre-integration evaluation; event time is substep start.",
                "force_convention": "frame.T @ wrench_local[:3] is force on geom2; negate when object is geom1",
                "torque_origin": "contact_point", "impulse": "sum(force_on_object_world * physics_dt)"},
            "action_units": "normalized [-1,1], actuator target in rad/s", "state_units": "SI, radians",
            "task": None, "controller_checkpoint": None, "counterfactual_group_id": None,
        }
        return _jsonable(result)
