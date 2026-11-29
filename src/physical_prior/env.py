"""Two-joint, velocity-controlled pushing scene using the official MuJoCo API."""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap a world-frame angular displacement to [-pi, pi)."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class PlanarPushEnv(gym.Env):
    """Physical scene only: zero reward, no downstream goal in the observation.

    Actions are velocity targets / 1.5 rad/s. Velocity actuators produce bounded
    torques, so actual velocity can differ from the target during contact.
    """

    metadata = {"render_modes": [], "render_fps": 20}
    observation_names = (
        "q_shoulder", "q_elbow", "dq_shoulder", "dq_elbow",
        "tip_x", "tip_y", "tip_vx", "tip_vy", "object_x", "object_y",
        "object_sin_yaw", "object_cos_yaw", "object_vx", "object_vy",
        "object_yaw_rate", "finger_object_contact",
    )
    frame_skip = 25
    max_episode_steps = 200
    max_joint_speed = 1.5

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("planar_push.xml")))
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32)
        self.render_mode = None
        self._object = self.model.body("object").id
        self._block = self.model.geom("block").id
        self._finger = self.model.geom("finger").id
        self._table = self.model.geom("table").id
        self._tip = self.model.site("tip").id
        self._inertia_per_kg = self.model.body_inertia[self._object].copy() / 0.2
        self._steps = 0
        self._contact_during_step = False

    def _set_physics(self, mass, friction):
        if not np.isfinite([mass, friction]).all() or mass <= 0 or friction <= 0:
            raise ValueError("Mass and friction must be positive finite values")
        self.model.body_mass[self._object] = mass
        self.model.body_inertia[self._object] = self._inertia_per_kg * mass
        # MuJoCo combines equal-priority geoms using the maximum friction.
        self.model.geom_friction[[self._table, self._block, self._finger], 0] = friction
        mujoco.mj_setConst(self.model, self.data)

    def _inverse_kinematics(self, xy):
        x, y = np.asarray(xy, dtype=float) - [-0.32, 0.0]
        cosine = (x * x + y * y - 0.28**2 - 0.24**2) / (2 * 0.28 * 0.24)
        if not np.isfinite(cosine) or abs(cosine) > 1:
            raise ValueError("Fingertip position is unreachable")
        q2 = -np.arccos(cosine)
        q1 = np.arctan2(y, x) - np.arctan2(0.24 * np.sin(q2), 0.28 + 0.24 * np.cos(q2))
        q = np.array([q1, q2])
        if np.any(np.abs(q) > 2.75):
            raise ValueError("Fingertip position exceeds joint limits")
        return q

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        unknown = options.keys() - {"object_pose", "fingertip_xy", "mass_kg", "friction"}
        if unknown:
            raise ValueError(f"Unknown reset options: {sorted(unknown)}")
        mass = float(options.get("mass_kg", self.np_random.uniform(0.12, 0.28)))
        friction = float(options.get("friction", self.np_random.uniform(0.25, 0.6)))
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
            try:
                q = self._inverse_kinematics(xy)
            except ValueError:
                if "fingertip_xy" in options:
                    raise
                continue
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:2] = q
            self.data.qpos[2:5] = [pose[0], pose[1], 0.02]
            self.data.qpos[5:9] = [np.cos(pose[2] / 2), 0, 0, np.sin(pose[2] / 2)]
            mujoco.mj_forward(self.model, self.data)
            legal = not self._invalid() and not self._contact() and all(c.dist >= -1e-6 for c in self.data.contact)
            if legal:
                break
            if "object_pose" in options and "fingertip_xy" in options:
                raise ValueError("Reset is outside workspace or interpenetrating")
        else:
            raise ValueError("Unable to sample a valid initial state")
        self._steps = 0
        self._contact_during_step = False
        return self._observation(), self._info()

    def _contact(self):
        pair = {self._block, self._finger}
        return any({int(c.geom1), int(c.geom2)} == pair and c.dist <= 0 for c in self.data.contact)

    def _invalid(self):
        xyz = self.data.xpos[self._object]
        upright = self.data.xmat[self._object].reshape(3, 3)[2, 2]
        return bool(not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                    or np.any(np.abs(self.data.qpos[:2]) > 2.82)
                    or not (-0.14 <= xyz[0] <= 0.34 and abs(xyz[1]) <= 0.28)
                    or not (0.012 <= xyz[2] <= 0.04) or upright < 0.9)

    def state(self):
        tip_velocity, object_velocity = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self._tip, tip_velocity, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._object, object_velocity, 0)
        rotation = self.data.xmat[self._object].reshape(3, 3)
        yaw = wrap_angle(np.arctan2(rotation[1, 0], rotation[0, 0]))
        # Euler yaw derivative; equals world angular-z for a perfectly upright block.
        axis_derivative = np.cross(object_velocity[:3], rotation[:, 0])
        yaw_rate = (rotation[0, 0] * axis_derivative[1] - rotation[1, 0] * axis_derivative[0]) / max(1e-12, rotation[0, 0]**2 + rotation[1, 0]**2)
        return {"time_s": float(self.data.time), "joint_position": self.data.qpos[:2].tolist(),
                "joint_velocity": self.data.qvel[:2].tolist(),
                "fingertip_position": self.data.site_xpos[self._tip, :2].tolist(),
                "fingertip_velocity": tip_velocity[3:5].tolist(),
                "object_pose": [*self.data.xpos[self._object, :2].tolist(), yaw],
                "object_velocity": [*object_velocity[3:5].tolist(), float(yaw_rate)],
                "contact": self._contact()}

    def _observation(self):
        s = self.state()
        return np.asarray([*s["joint_position"], *s["joint_velocity"],
                           *s["fingertip_position"], *s["fingertip_velocity"],
                           *s["object_pose"][:2], np.sin(s["object_pose"][2]), np.cos(s["object_pose"][2]),
                           *s["object_velocity"], float(s["contact"])], dtype=np.float32)

    def _info(self):
        return {"state": self.state(), "physics": {"mass_kg": float(self.model.body_mass[self._object]),
                "friction": float(self.model.geom_friction[self._block, 0])},
                "invalid_state": self._invalid(), "contact_during_step": self._contact_during_step}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("action must have shape (2,), finite values in [-1, 1]")
        self.data.ctrl[:] = action * self.max_joint_speed
        self._contact_during_step = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._contact_during_step |= self._contact()
        # mj_step leaves some derived quantities at the pre-integration state.
        mujoco.mj_forward(self.model, self.data)
        self._contact_during_step |= self._contact()
        self._steps += 1
        return self._observation(), 0.0, self._invalid(), self._steps >= self.max_episode_steps, self._info()

    def fingertip_jacobian(self):
        position_jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, position_jacobian, None, self._tip)
        return position_jacobian[:2, :2]

    def save_state(self):
        kind = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(mujoco.mj_stateSize(self.model, kind))
        mujoco.mj_getState(self.model, self.data, integration, kind)
        return {"integration": integration.copy(), "physics": self._info()["physics"],
                "steps": self._steps, "rng": deepcopy(self.np_random.bit_generator.state),
                "contact_during_step": self._contact_during_step}

    def restore_state(self, saved):
        self._set_physics(saved["physics"]["mass_kg"], saved["physics"]["friction"])
        mujoco.mj_setState(self.model, self.data, saved["integration"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self._steps = saved["steps"]
        self.np_random.bit_generator.state = deepcopy(saved["rng"])
        self._contact_during_step = saved["contact_during_step"]
