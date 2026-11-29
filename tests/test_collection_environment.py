"""Physical behavior and raw recorder contracts for the data-only environment."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import xml.etree.ElementTree as ET

from physical_prior.env import PlanarPushEnv


def push(env, n=55):
    events = []
    impulse = np.zeros(3)
    for _ in range(n):
        velocity = np.array([0.035, 0.0])
        action = np.linalg.pinv(env.fingertip_jacobian()) @ velocity / env.max_joint_speed
        _, _, terminated, _, info = env.step(action)
        assert not terminated
        events.extend(info['contact_events'])
        np.testing.assert_allclose(info['interval_impulse_world'],
            np.sum([e['force_on_object_world'] for e in info['contact_events']], axis=0) * 0.002
            if info['contact_events'] else np.zeros(3), atol=1e-10)
        impulse += info['interval_impulse_world']
    return events, impulse


def fixed_reset(env):
    return env.reset(seed=3, options={'object_pose': [0.10, 0, 0],
        'fingertip_xy': [0.025, 0.012], 'mass_kg': 0.15, 'friction': 0.4})


def test_schema_state_metadata_and_clipping():
    env = PlanarPushEnv({'max_episode_steps': 7})
    fixed_reset(env)
    meta = env.metadata_for_episode()
    json.dumps(meta)
    assert meta['initial_snapshot']['steps'] == 0
    assert meta['object']['size_m'] == [0.08, 0.05, 0.04]
    before = env.read_physical_state()
    assert before['robot/joint_pos'].shape == (3,)
    assert before['simulator/integration_state'].dtype == np.float64
    np.testing.assert_allclose(before['world/object_pos'], [0.1, 0])
    _, _, _, _, info = env.step([2, -3, 0.25])
    np.testing.assert_array_equal(info['applied_action'], [1, -1, .25])
    np.testing.assert_array_equal(info['requested_action'], [2, -3, .25])
    np.testing.assert_array_equal(info['actuator_command'], [1.5, -1.5, .375])
    assert before['timestamp'] == 0
    assert env.read_physical_state()['timestamp'] == pytest.approx(.05)


def test_known_push_force_geometry_time_and_replay():
    env = PlanarPushEnv()
    fixed_reset(env)
    events, impulse = push(env)
    assert len(events) > 20
    assert impulse[0] > 0.01
    assert env.state()['object_pose'][0] > .11
    assert abs(env.state()['object_pose'][2]) > .02
    assert all(e['force_valid'] and e['pair_type'] == 0 for e in events)
    for e in events:
        sign = 1 if e['geom_ids'][1] == env.model.geom('block').id else -1
        np.testing.assert_allclose(e['force_on_object_world'],
            sign * np.asarray(e['frame']).T @ e['wrench_local'][:3], atol=1e-10)
        assert 0 <= e['substep'] < 25
        assert abs(e['time'] / .002 - round(e['time'] / .002)) < 1e-7
    saved = env.save_state()
    wanted = [env.step([-.1, .07, .2]) for _ in range(5)]
    env.reset(seed=900)
    # Metadata snapshots travel through JSON before replay.
    saved_json = json.loads(json.dumps(saved, default=lambda x: x.tolist()))
    env.restore_state(saved_json)
    for expected in wanted:
        actual = env.step([-.1, .07, .2])
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[4]['interval_impulse_world'],
                                   expected[4]['interval_impulse_world'], atol=1e-12)


def test_raw_yaw_and_strict_planarity_with_dissipating_support_friction():
    env = PlanarPushEnv()
    env.reset(seed=5, options={'object_pose': [.15, 0, 8.0], 'fingertip_xy': [-.05, .12]})
    assert env.read_physical_state()['world/object_yaw'][0] == 8.0
    object_dofs = [env.model.joint(n).dofadr[0] for n in ('object_x', 'object_y', 'object_yaw')]
    np.testing.assert_array_equal(env.model.dof_damping[object_dofs], 0)
    np.testing.assert_array_equal(env.model.dof_armature[object_dofs], 0)
    env.data.qvel[object_dofs] = [.1, -.1, .5]
    mujoco.mj_forward(env.model, env.data)
    env.step([0, 0, 0])
    assert np.linalg.norm(env.data.qvel[object_dofs]) < .2
    for _ in range(10):
        env.step([0, 0, 0])
    assert np.linalg.norm(env.data.qvel[object_dofs]) < 1e-5
    np.testing.assert_allclose(env.data.xpos[env.model.body('object').id, 2], .02, atol=1e-15)
    np.testing.assert_allclose(env.data.xmat[env.model.body('object').id].reshape(3, 3)[2], [0, 0, 1], atol=1e-15)
    assert not env.read_physical_state()['contact/flag']


def test_actual_swapped_geom_order_changes_wrench_sign_not_push_direction(tmp_path):
    original = Path(__file__).parents[1] / 'src/physical_prior/planar_push.xml'
    # A 48-sided cylinder mesh preserves the circular pusher silhouette while
    # moving its native collision type after box, reversing real MuJoCo geom order.
    root = ET.fromstring(original.read_text())
    angles = np.arange(48) * 2 * np.pi / 48
    vertices = [[.015 * np.cos(a), .015 * np.sin(a), z]
                for z in [-.021, .021] for a in angles]
    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'mesh', name='finger_mesh',
                  vertex=' '.join(str(x) for v in vertices for x in v))
    geom = root.find(".//geom[@name='finger']")
    geom.set('type', 'mesh')
    geom.set('mesh', 'finger_mesh')
    geom.attrib.pop('size')
    changed = ET.tostring(root).decode()
    scene = tmp_path / 'swapped.xml'
    scene.write_text(changed)
    orders = []
    for path in (original, scene):
        env = PlanarPushEnv(model_path=str(path))
        fixed_reset(env)
        events, impulse = push(env)
        assert events and impulse[0] > .01
        block = env.model.geom('block').id
        orders.append(events[0]['geom_ids'].index(block))
        assert env.state()['object_pose'][0] > .11
    assert orders[0] != orders[1]


def test_contact_geometry_and_wrench_match_one_physics_evaluation():
    env, reference = PlanarPushEnv(), PlanarPushEnv()
    fixed_reset(env)
    push(env, 25)
    reference.reset(seed=999)
    reference.restore_state(env.save_state())
    action = [.08, -.02, .01]
    _, _, _, _, info = env.step(action)
    reference.data.ctrl[reference.robot_actuator_ids] = info['actuator_command']
    expected_count = 0
    for substep in range(25):
        time = float(reference.data.time)
        mujoco.mj_step(reference.model, reference.data)
        contacts = [(i, c) for i, c in enumerate(reference.data.contact)
                    if reference.model.geom('finger').id in [c.geom1, c.geom2]
                    and reference.model.geom('block').id in [c.geom1, c.geom2]]
        recorded = [e for e in info['contact_events'] if e['substep'] == substep]
        assert len(recorded) == len(contacts)
        for (index, contact), event in zip(contacts, recorded):
            wrench = np.zeros(6)
            mujoco.mj_contactForce(reference.model, reference.data, index, wrench)
            np.testing.assert_allclose(event['wrench_local'], wrench, atol=1e-10)
            np.testing.assert_allclose(event['position_world'], contact.pos, atol=1e-12)
            body = reference.model.body('object').id
            local = reference.data.xmat[body].reshape(3, 3).T @ (contact.pos - reference.data.xpos[body])
            np.testing.assert_allclose(event['position_object'], local, atol=1e-12)
            assert event['time'] == pytest.approx(time)
        expected_count += len(contacts)
    assert expected_count > 0


def test_named_coordinates_survive_body_reordering_and_wrist_varies(tmp_path):
    source = Path(__file__).parents[1] / 'src/physical_prior/planar_push.xml'
    root = ET.fromstring(source.read_text())
    world = root.find('worldbody')
    obj = world.find("body[@name='object']")
    world.remove(obj)
    world.insert(0, obj)
    scene = tmp_path / 'object_first.xml'
    scene.write_text(ET.tostring(root).decode())
    env = PlanarPushEnv(model_path=scene)
    wrists = []
    for seed in range(20):
        _, info = env.reset(seed=seed, options={'object_pose': [.1, .02, .4], 'fingertip_xy': [.02, .08]})
        wrists.append(info['state']['joint_position'][2])
        np.testing.assert_allclose(info['state']['object_pose'], [.1, .02, .4])
        np.testing.assert_allclose(info['state']['fingertip_position'], [.02, .08], atol=1e-10)
        assert env.robot_qpos_ids[0] != 0
        env.step([.1, -.1, .2])
        np.testing.assert_allclose(env.state()['fingertip_velocity'],
            env.fingertip_jacobian() @ env.data.qvel[env.robot_dof_ids], atol=1e-10)
    assert np.ptp(wrists) > .8


def test_branch_metadata_captures_current_snapshot_and_seed_lineage():
    env = PlanarPushEnv()
    env.reset(seed=42)
    for _ in range(3):
        env.step([.1, -.1, .1])
    saved = env.save_state()
    metadata = env.metadata_for_episode()
    np.testing.assert_array_equal(metadata['initial_snapshot']['integration'], saved['integration'])
    assert metadata['initial_snapshot']['steps'] == 3
    env.reset(seed=900)
    env.restore_state(saved)
    assert env.metadata_for_episode()['seed'] == 42
