"""Task-free motor and contact exploration. No object target pose is solved."""

import numpy as np


def cartesian_action(env, velocity):
    jac = env.fingertip_jacobian()
    dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(2), velocity)
    q = np.asarray(env.state()['joint_position'])
    # Slow only commands toward the joint limits; allow retreat away from them.
    outward = dq * q > 0
    dq[outward] *= np.clip((2.7 - abs(q[outward])) / .2, 0, 1)
    return np.clip(dq / env.max_joint_speed, -1, 1).astype(np.float32)


class RandomMotor:
    def __init__(self, config, seed):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.remaining = 0
        self.action = np.zeros(3, dtype=np.float32)
        self.metadata = {'type': 'random_motor', 'seed': int(seed)}

    def act(self, env, step):
        if self.remaining == 0:
            low, high = self.config['d1_hold_steps']
            self.remaining = int(self.rng.integers(low, high + 1))
            self.action = self.rng.uniform(-self.config['d1_amplitude'],
                                          self.config['d1_amplitude'], 3).astype(np.float32)
            if self.rng.random() < self.config['d1_zero_probability']:
                self.action[:] = 0
        self.remaining -= 1
        q = np.asarray(env.state()['joint_position'])
        action = self.action.copy()
        action[(abs(q) > 2.6) & (q * action > 0)] = 0
        return action


class ContactExploration:
    def __init__(self, config, seed, direction_index=None):
        self.config = config
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.direction_index = direction_index
        self.metadata = {'type': 'contact_exploration', 'seed': self.seed}

    def reset_environment(self, env):
        # Face choice independent of downstream goals. Keep sampled face while
        # retrying only geometrically invalid/unreachable initial configurations.
        face = int(self.rng.integers(4))
        normals = np.array([[1., 0], [-1., 0], [0., 1.], [0., -1.]])
        local_normal = normals[face]
        local_tangent = np.array([-local_normal[1], local_normal[0]])
        half_normal = .04 if face < 2 else .025
        half_tangent = .025 if face < 2 else .04
        strata = self.config['direction_strata']
        direction_bin = int(self.rng.integers(strata)) if self.direction_index is None else self.direction_index % strata
        inward_angle = (direction_bin + .5) * 2 * np.pi / strata + self.rng.uniform(-.25, .25) * 2 * np.pi / strata
        yaw = inward_angle + np.pi - np.arctan2(local_normal[1], local_normal[0])
        yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
        for attempt in range(100):
            pose = np.array([self.rng.uniform(-.06, .10), self.rng.uniform(-.12, .12),
                             yaw])
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, -s], [s, c]])
            self.normal = rotation @ local_normal
            self.tangent = rotation @ local_tangent
            offset = self.rng.uniform(-.85, .85) * half_tangent
            surface = pose[:2] + rotation @ (local_normal * half_normal + local_tangent * offset)
            gap = self.rng.uniform(*self.config['initial_gap'])
            fingertip = surface + self.normal * (.015 + gap)
            try:
                observation, info = env.reset(seed=self.seed + attempt,
                                             options={'object_pose': pose, 'fingertip_xy': fingertip})
                break
            except ValueError:
                continue
        else:
            raise RuntimeError('No reachable contact-exploration reset after 100 attempts')
        self.approach_target = surface + self.normal * .013
        self.reference = self.approach_target.copy()
        speed = self.rng.uniform(*self.config['interaction_speed'])
        tangent_ratio = self.rng.uniform(*self.config['tangent_ratio'])
        kind = self.rng.random()
        if kind < self.config['retreat_probability']:
            direction, interaction = self.normal, 'retreat'
        elif kind < self.config['retreat_probability'] + self.config['tangential_probability']:
            direction, interaction = self.tangent * self.rng.choice([-1, 1]), 'tangential'
        else:
            direction, interaction = -self.normal + self.tangent * tangent_ratio, 'inward_oblique'
        self.velocity = speed * direction / np.linalg.norm(direction)
        self.interaction_steps = int(self.rng.integers(self.config['interaction_steps'][0],
                                                      self.config['interaction_steps'][1] + 1))
        self.metadata.update(face=face, surface_offset_m=float(offset), initial_gap_m=float(gap),
                             direction_stratum=direction_bin, num_direction_strata=strata,
                             sampled_pose=pose.tolist(), surface_world=surface.tolist(),
                             normal_world=self.normal.tolist(), interaction=interaction,
                             velocity_world=self.velocity.tolist(), interaction_steps=self.interaction_steps,
                             reset_attempts=attempt + 1, reset_seed=self.seed + attempt)
        return observation, info

    def act(self, env, step):
        tip = np.array(env.state()['fingertip_position'])
        approach_steps = self.config['approach_steps']
        if step < approach_steps:
            velocity = (self.approach_target - tip) * 5
        elif step < approach_steps + self.interaction_steps:
            self.reference += .05 * self.velocity
            velocity = self.velocity + (self.reference - tip) * 3
        else:
            velocity = self.normal * .04
        speed = np.linalg.norm(velocity)
        if speed > self.config['approach_speed']:
            velocity *= self.config['approach_speed'] / speed
        return cartesian_action(env, velocity)


class BranchMotor:
    def __init__(self, normal, tangent, branch):
        velocities = [-np.asarray(normal) * .04,
                      (-np.asarray(normal) + np.asarray(tangent)) * .03,
                      np.asarray(normal) * .04]
        self.velocity = velocities[branch % len(velocities)]
        self.metadata = {'type': 'counterfactual_velocity', 'branch': branch,
                         'velocity_world': self.velocity.tolist()}

    def act(self, env, step):
        return cartesian_action(env, self.velocity)
