"""Storage corruption and simulator replay checks."""

import json

import h5py
import numpy as np
import pytest

from physical_prior.dataset import EpisodeRecorder, ShardWriter, iter_windows, read_episode, schema_definition
from physical_prior.validation import replay_episode, sha256_file, validate_dataset, validate_episode


def tiny_episode():
    metadata = {"episode_id": "ep_000001", "integration_state_size": 4}
    recorder = EpisodeRecorder(metadata)
    state = {}
    for name, spec in schema_definition()["arrays"].items():
        if spec["index"] == "state":
            shape = tuple(4 if x == "N" else x for x in spec["shape"][1:])
            state[name] = np.zeros(shape, dtype=spec["dtype"])
    recorder.append_state(state)
    recorder.append_transition(np.zeros(3), {"applied_action": np.zeros(3),
        "actuator_command": np.zeros(3), "contact_events": [],
        "contact_during_step": False, "interval_impulse_world": np.zeros(3)}, False, True)
    state["timestamp"] = 0.05
    recorder.append_state(state)
    return recorder.finish()


def test_recorder_alignment_and_missing_masks():
    metadata, arrays = tiny_episode()
    assert metadata["num_steps"] == 1
    assert arrays["robot/joint_pos"].shape == (2, 3)
    assert arrays["simulator/integration_state"].dtype == np.float64
    assert arrays["contact/events/geom_ids"].shape == (0, 2)
    assert arrays["contact/events/offsets"].tolist() == [0, 0]
    assert not arrays["reward_valid"].any()
    assert not arrays["command/valid_mask"].any()
    assert arrays["command/primitive_id"].tolist() == [-1]


def test_recorder_rejects_incomplete_episode():
    with pytest.raises(ValueError, match="state"):
        EpisodeRecorder({"episode_id": "bad"}).finish()


def test_writer_atomic_chunked_and_no_overwrite(tmp_path):
    metadata, arrays = tiny_episode()
    writer = ShardWriter(tmp_path, episodes_per_shard=2)
    shard = writer.write_episode(metadata, arrays)
    assert not (tmp_path / shard).exists()
    with pytest.raises(ValueError, match="duplicate"):
        writer.write_episode(metadata, arrays)
    writer.close()
    with h5py.File(tmp_path / shard) as handle:
        group = handle["episodes/ep_000001"]
        assert json.loads(group.attrs["metadata"])["num_steps"] == 1
        for name in arrays:
            assert group[name].compression == "lzf"
            np.testing.assert_array_equal(group[name][:], arrays[name])
    with pytest.raises(FileExistsError):
        ShardWriter(tmp_path)


def valid_contact_episode():
    import mujoco

    metadata, arrays = tiny_episode()
    metadata.update(schema_version="1.0", control_dt=0.05, physics_dt=0.002,
                    max_joint_speed=1.5, collection_mode="contact_exploration",
                    integration_state_spec=int(mujoco.mjtState.mjSTATE_INTEGRATION),
                    initial_snapshot={"integration": [0.0] * 4},
                    geom_id_to_name={"0": "table", "1": "finger", "2": "block"},
                    robot_geom_ids=[1], object_geom_ids=[2], table_geom_ids=[0])
    for name, spec in schema_definition()["arrays"].items():
        if spec["index"] == "event":
            arrays[name] = np.zeros((1, *spec["shape"][1:]), dtype=spec["dtype"])
    arrays["contact/events/offsets"][:] = [0, 1]
    arrays["contact/events/geom_ids"][0] = [1, 2]
    arrays["contact/events/frame"][0] = np.eye(3)
    arrays["contact/events/wrench_local"][0, 0] = 10
    arrays["contact/events/force_on_object_world"][0, 0] = 10
    arrays["contact/events/force_valid"][:] = True
    arrays["contact/interval_any"][:] = True
    arrays["contact/interval_impulse_world"][0, 0] = 0.02
    return metadata, arrays


def test_valid_contact_accounting():
    assert validate_episode(*valid_contact_episode()) == []


@pytest.mark.parametrize(("field", "value", "message"), [
    ("robot/joint_pos", np.zeros((2, 2), np.float32), "shape"),
    ("robot/joint_pos", np.zeros((2, 3), np.float64), "dtype"),
    ("world/object_yaw", np.full((2, 1), np.nan, np.float32), "nonfinite"),
    ("timestamp", np.array([0.0, 0.06]), "timestamp spacing"),
    ("action/normalized", np.full((1, 3), 2, np.float32), "outside"),
    ("action/command", np.ones((1, 3), np.float32), "scaling"),
    ("command/desired_effect", np.ones((1, 3), np.float32), "placeholder"),
    ("reward", np.ones(1, np.float32), "placeholder"),
    ("contact/events/offsets", np.array([0, 2], np.int64), "CSR"),
    ("contact/events/geom_ids", np.array([[1, 99]], np.int32), "geometry ID"),
    ("contact/events/pair_type", np.ones(1, np.int32), "pair label"),
    ("contact/events/force_valid", np.zeros(1, bool), "invalid contact force"),
    ("contact/events/substep", np.array([25], np.int32), "substep"),
    ("contact/events/force_on_object_world", np.array([[-10, 0, 0]], np.float32), "sign/frame"),
    ("contact/interval_impulse_world", np.zeros((1, 3), np.float32), "impulse"),
    ("contact/interval_any", np.zeros(1, bool), "interval flag"),
])
def test_validator_detects_corruption(field, value, message):
    metadata, arrays = valid_contact_episode()
    arrays[field] = value
    assert any(message in error for error in validate_episode(metadata, arrays))


def test_swapped_contact_geom_force_sign():
    metadata, arrays = valid_contact_episode()
    arrays["contact/events/geom_ids"][0] = [2, 1]
    arrays["contact/events/force_on_object_world"] *= -1
    arrays["contact/interval_impulse_world"] *= -1
    assert validate_episode(metadata, arrays) == []


def test_valid_zero_command_is_not_missing():
    metadata, arrays = valid_contact_episode()
    metadata["collection_mode"] = "controller_rollout"
    arrays["command/valid_mask"][:] = True
    arrays["command/primitive_id"][:] = 0
    arrays["reward_valid"][:] = True
    assert validate_episode(metadata, arrays) == []


@pytest.fixture
def real_dataset(tmp_path):
    import shutil
    from pathlib import Path

    import yaml

    from physical_prior.env import PlanarPushEnv

    environment = tmp_path / "environment"
    environment.mkdir()
    shutil.copyfile(Path(__file__).parents[1] / "src/physical_prior/planar_push.xml", environment / "scene.xml")
    (environment / "config.yaml").write_text(yaml.safe_dump({"environment": {"max_episode_steps": 45},
                                                          "validation": {"replay_atol": 1e-5}}))
    model_hash = sha256_file(environment / "scene.xml")
    config_hash = sha256_file(environment / "config.yaml")
    entries = []
    with ShardWriter(tmp_path, episodes_per_shard=2) as writer:
        for index, split in enumerate(("train", "val")):
            env = PlanarPushEnv(config={"max_episode_steps": 45})
            env.reset(seed=index, options={"object_pose": [0.15, 0, 0], "fingertip_xy": [0.075, 0.012],
                                          "mass_kg": 0.13 + index * 0.1, "friction": 0.35 + index * 0.2})
            episode_id = f"ep_{index:06d}"
            metadata = env.metadata_for_episode()
            metadata.update(episode_id=episode_id, config_hash=config_hash, collection_mode="contact_exploration",
                            lineage_id=episode_id, split=split, code_commit="test-fixture",
                            seed_lineage={"dataset": 0, "episode": index, "root": episode_id})
            recorder = EpisodeRecorder(metadata)
            recorder.append_state(env.read_physical_state())
            for _ in range(45):
                action = np.asarray(np.linalg.pinv(env.fingertip_jacobian()) @ [0.025, 0] / env.max_joint_speed,
                                    dtype=np.float32)
                _, _, terminated, truncated, info = env.step(action)
                recorder.append_transition(action, info, terminated, truncated)
                recorder.append_state(env.read_physical_state())
                if terminated or truncated:
                    break
            metadata, arrays = recorder.finish()
            shard = writer.write_episode(metadata, arrays)
            entries.append({key: metadata[key] for key in ("episode_id", "num_steps", "lineage_id", "collection_mode", "split")})
            entries[-1]["shard"] = shard
            env.close()
    (tmp_path / "manifest.json").write_text(json.dumps({"episodes": entries, "model_hash": model_hash, "config_hash": config_hash,
        "status": "collected", "requested_transitions": 90, "executed_transitions": 90,
        "mode_counts": {"contact_exploration": 90}, "mode_targets": {"contact_exploration": 90}}))
    (tmp_path / "schema.json").write_text(json.dumps(schema_definition()))
    (tmp_path / "splits").mkdir()
    for split in ("train", "val", "test"):
        (tmp_path / f"splits/{split}.json").write_text(json.dumps([e["episode_id"] for e in entries if e["split"] == split]))
    return tmp_path


def test_real_dataset_contact_and_intermediate_replay(real_dataset):
    report = validate_dataset(real_dataset, replay_count=2)
    assert report["passed"], report["errors"]
    assert report["episodes_checked"] == 2
    assert report["transitions_checked"] == 90
    assert report["contact_events_checked"] > 0
    assert len(report["replays"]) == 4
    assert all(replay["passed"] for replay in report["replays"])
    assert (real_dataset / "validation_report.json").exists()


def test_validator_detects_split_and_lineage_leakage(real_dataset):
    manifest_path = real_dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["episodes"][1]["lineage_id"] = "ep_000000"
    manifest_path.write_text(json.dumps(manifest))
    with h5py.File(real_dataset / manifest["episodes"][1]["shard"], "r+") as handle:
        group = handle["episodes/ep_000001"]
        metadata = json.loads(group.attrs["metadata"])
        metadata["lineage_id"] = "ep_000000"
        group.attrs["metadata"] = json.dumps(metadata)
    report = validate_dataset(real_dataset, replay_count=0)
    assert not report["passed"]
    assert any("lineage leakage" in error for error in report["errors"])


def test_replay_rejects_config_hash_corruption(real_dataset):
    with (real_dataset / "environment/config.yaml").open("a") as config:
        config.write("\n# changed since collection\n")
    with pytest.raises(ValueError, match="config hash"):
        replay_episode(real_dataset, "ep_000000")
    report = validate_dataset(real_dataset, replay_count=0)
    assert not report["passed"]
    assert any("config_hash" in error for error in report["errors"])


def test_report_does_not_hide_coverage_failure(real_dataset):
    (real_dataset / "statistics.json").write_text(json.dumps({"coverage_pass": False, "coverage_gates": {"contact": False}}))
    report = validate_dataset(real_dataset, replay_count=0)
    assert not report["passed"]
    assert report["coverage_checked"]
    assert any("coverage" in error for error in report["errors"])


def test_windows_are_lazy_split_filtered_and_episode_bounded(real_dataset):
    windows = iter_windows(real_dataset, horizon=10, split="train")
    assert iter(windows) is windows
    windows = list(windows)
    assert len(windows) == 36
    assert {window["episode_id"] for window in windows} == {"ep_000000"}
    assert [window["start"] for window in windows] == list(range(36))
    assert all(window["actions"].shape == (10, 3) for window in windows)
    assert all(window["future"]["robot/joint_pos"].shape == (10, 3) for window in windows)
    assert all(abs(window["effect"][2]) <= np.pi for window in windows)
    assert list(iter_windows(real_dataset, horizon=46)) == []


@pytest.mark.parametrize("corruption", ["velocity", "forces", "contact_snapshot", "object_contact_position"])
def test_replay_detects_self_consistent_corruption(real_dataset, corruption):
    with h5py.File(real_dataset / "shards/shard_00000.hdf5", "r+") as handle:
        group = handle["episodes/ep_000000"]
        if corruption == "velocity":
            for key in ("robot/joint_vel", "robot/eef_vel", "world/object_linvel", "world/object_angvel"):
                group[key][:] = 123
        elif corruption == "forces":
            for key in ("contact/events/wrench_local", "contact/events/force_on_object_world", "contact/interval_impulse_world"):
                group[key][:] = 0
        elif corruption == "contact_snapshot":
            group["contact/count"][:] = 0
            group["contact/flag"][:] = False
        else:
            group["contact/events/position_object"][:] = 123
    report = replay_episode(real_dataset, "ep_000000")
    assert not report["passed"]
    if corruption == "velocity":
        assert report["max_velocity_error"] > 100
    elif corruption == "contact_snapshot":
        assert report["state_replay_errors"]
    else:
        assert report["contact_replay_errors"]


@pytest.mark.parametrize(("key", "value"), [
    ("status", "failed"), ("requested_transitions", 100), ("executed_transitions", 100),
    ("mode_counts", {"contact_exploration": 100}), ("mode_targets", {"random_motor": 90}),
])
def test_validator_reconciles_manifest_budget(real_dataset, key, value):
    path = real_dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    report = validate_dataset(real_dataset, replay_count=0)
    assert not report["passed"]
    assert any(key in error for error in report["errors"])


def make_intermediate_branch(root):
    from copy import deepcopy

    source_meta, source_arrays = read_episode(root, "ep_000000")
    source_meta["counterfactual_group_id"] = "paired"
    branch_meta = deepcopy(source_meta)
    branch_meta.update(episode_id="ep_000001", num_steps=25,
                       branch={"source_episode": "ep_000000", "source_step": 20, "branch_index": 0})
    branch_meta["initial_snapshot"]["integration"] = source_arrays["simulator/integration_state"][20].tolist()
    branch_meta["initial_snapshot"]["steps"] = 20
    branch_arrays = {}
    first_event = source_arrays["contact/events/offsets"][20]
    for name, spec in schema_definition()["arrays"].items():
        if spec["index"] == "event":
            branch_arrays[name] = source_arrays[name][first_event:]
        elif spec["index"] == "offset":
            branch_arrays[name] = source_arrays[name][20:] - first_event
        else:
            branch_arrays[name] = source_arrays[name][20:]
    with h5py.File(root / "shards/shard_00000.hdf5", "r+") as handle:
        handle["episodes/ep_000000"].attrs["metadata"] = json.dumps(source_meta)
        del handle["episodes/ep_000001"]
        group = handle.create_group("episodes/ep_000001")
        group.attrs["metadata"] = json.dumps(branch_meta)
        for name, array in branch_arrays.items():
            group.create_dataset(name, data=array, compression="lzf", chunks=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["episodes"][1].update(lineage_id="ep_000000", num_steps=25, split="train")
    manifest.update(requested_transitions=70, executed_transitions=70,
                    mode_counts={"contact_exploration": 70}, mode_targets={"contact_exploration": 70})
    manifest_path.write_text(json.dumps(manifest))
    (root / "splits/train.json").write_text(json.dumps(["ep_000000", "ep_000001"]))
    (root / "splits/val.json").write_text("[]")


def test_intermediate_branch_restores_same_source_state_and_physics(real_dataset):
    make_intermediate_branch(real_dataset)
    report = validate_dataset(real_dataset, replay_count=2)
    assert report["passed"], report["errors"]
    assert len(report["replays"]) == 4


def test_counterfactual_source_state_corruption_is_detected(real_dataset):
    make_intermediate_branch(real_dataset)
    with h5py.File(real_dataset / "shards/shard_00000.hdf5", "r+") as handle:
        branch = handle["episodes/ep_000001"]
        initial = branch["simulator/integration_state"][0]
        initial[1] += 0.01
        branch["simulator/integration_state"][0] = initial
        metadata = json.loads(branch.attrs["metadata"])
        metadata["initial_snapshot"]["integration"] = initial.tolist()
        branch.attrs["metadata"] = json.dumps(metadata)
    report = validate_dataset(real_dataset, replay_count=0)
    assert not report["passed"]
    assert any("branch initial state differs from source snapshot" in error for error in report["errors"])
