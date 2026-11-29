import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from physical_prior.env import PlanarPushEnv, wrap_angle


@pytest.fixture
def env():
    instance = PlanarPushEnv()
    yield instance
    instance.close()


def test_gym_interface_and_determinism(env):
    check_env(env, skip_render_check=True)
    actions = np.random.default_rng(3).uniform(-0.4, 0.4, (20, 3))
    first, _ = env.reset(seed=11)
    rollout = [env.step(action)[0] for action in actions]
    second, _ = env.reset(seed=11)
    np.testing.assert_array_equal(first, second)
    for action, expected in zip(actions, rollout):
        np.testing.assert_array_equal(env.step(action)[0], expected)


def test_observation_world_units_and_yaw_encoding(env):
    obs, info = env.reset(seed=1, options={"object_pose": [0.16, 0.0, np.pi / 2],
                                         "fingertip_xy": [0.06, 0.0]})
    assert obs.shape == (18,)
    np.testing.assert_allclose(obs[10:14], [0.16, 0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(obs[6:8], [0.06, 0.0], atol=1e-6)
    assert info["state"]["contact"] is False
    assert "mass" not in info["state"]
    assert info["physics"]["mass_kg"] > 0
    _, _, _, _, info = env.step([0.1, -0.1, 0.0])
    assert info["state"]["time_s"] == pytest.approx(0.05)
    jacobian_velocity = env.fingertip_jacobian() @ env.data.qvel[env.robot_dof_ids]
    np.testing.assert_allclose(info["state"]["fingertip_velocity"], jacobian_velocity, atol=1e-10)


def test_random_resets_are_legal_and_randomized(env):
    physics = []
    for seed in range(50):
        obs, info = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        assert not info["invalid_state"]
        assert not info["state"]["contact"]
        assert all(c.dist >= -1e-6 for c in env.data.contact)
        physics.append((info["physics"]["mass_kg"], info["physics"]["friction"]))
    assert np.ptp(np.array(physics), axis=0).min() > 0.05


@pytest.mark.parametrize("action", [[np.nan, 0, 0], [np.inf, 0, 0], [0], [[0, 0, 0]]])
def test_invalid_actions_rejected_before_advancing(env, action):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.data.time == 0


def test_velocity_action_scale_and_horizon(env):
    env.reset(seed=2)
    env.step([1.0, -1.0, 0.5])
    np.testing.assert_allclose(env.data.ctrl, [1.5, -1.5, 0.75])
    env.reset(seed=2)
    for step in range(100):
        _, reward, terminated, truncated, _ = env.step([0.0, 0.0, 0.0])
        assert reward == 0.0
        assert not terminated
        assert truncated == (step == 99)


def test_state_restore_includes_physics_rng_and_step_counter(env):
    env.reset(seed=4)
    for _ in range(8):
        env.step([0.1, -0.1, 0.0])
    saved = env.save_state()
    expected = [env.step([0.2, -0.1, 0.05]) for _ in range(10)]
    next_reset, next_info = env.reset()
    env.reset(seed=90)
    env.restore_state(saved)
    for want in expected:
        actual = env.step([0.2, -0.1, 0.05])
        np.testing.assert_allclose(actual[0], want[0], atol=1e-10, rtol=0)
        assert actual[2:4] == want[2:4]
        assert actual[4]["physics"] == want[4]["physics"]
    actual_reset, actual_info = env.reset()
    np.testing.assert_array_equal(actual_reset, next_reset)
    assert actual_info["physics"] == next_info["physics"]


def test_off_center_contact_translates_and_rotates_block(env):
    _, info = env.reset(seed=1, options={"object_pose": [0.15, 0.0, 0.0],
                                         "fingertip_xy": [0.075, 0.012],
                                         "mass_kg": 0.15, "friction": 0.35})
    initial = np.array(info["state"]["object_pose"])
    contact_seen = False
    for _ in range(80):
        velocity = np.array([0.025, 0.0])
        action = np.linalg.pinv(env.fingertip_jacobian()) @ velocity / 1.5
        _, _, terminated, _, info = env.step(np.clip(action, -1, 1))
        assert not terminated
        contact_seen |= info["contact_during_step"]
    final = np.array(info["state"]["object_pose"])
    assert contact_seen
    assert final[0] - initial[0] > 0.015
    assert abs(wrap_angle(final[2] - initial[2])) > 0.03


@pytest.mark.parametrize("angle, expected", [(np.pi + 0.1, -np.pi + 0.1),
                                             (-np.pi - 0.1, np.pi - 0.1), (2 * np.pi, 0.0)])
def test_yaw_wrap_crosses_boundary(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


def test_reject_interpenetrating_or_unreachable_reset(env):
    with pytest.raises(ValueError):
        env.reset(options={"object_pose": [0.15, 0.0, 0.0], "fingertip_xy": [0.15, 0.0]})
    with pytest.raises(ValueError):
        env.reset(options={"fingertip_xy": [2.0, 0.0]})
