"""Independent schema, contact accounting, split integrity and physics replay."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import mujoco
import numpy as np
import yaml

from physical_prior.dataset import SCHEMA_VERSION, json_default, read_episode, schema_definition


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _close(actual, expected, atol=2e-6, rtol=2e-5):
    return np.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


def _validate_metadata(metadata, model, config):
    """Cross-check recorded model parameters and conventions against saved assets."""
    errors = []
    required = ("physics", "initial_snapshot", "robot", "object", "frame", "actuator_map",
                "contact_recording", "geom_friction", "support_friction", "code_commit",
                "seed", "seed_lineage", "termination_reason", "action_units", "state_units")
    missing = [key for key in required if key not in metadata]
    if missing:
        return [f"missing metadata: {', '.join(missing)}"]
    if not metadata["code_commit"] or not metadata["termination_reason"]:
        errors.append("code commit and termination reason must be nonempty")
    if metadata.get("mujoco_version") != mujoco.__version__:
        errors.append("recorded MuJoCo version differs from validator")
    if metadata.get("integration_state_size") != mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION):
        errors.append("integration_state_size differs from saved model")
    if not np.isclose(metadata.get("physics_dt", 0), model.opt.timestep, atol=1e-12):
        errors.append("physics_dt differs from saved model")
    if metadata.get("max_joint_speed") != config.get("environment", config).get("max_joint_speed", 1.5):
        errors.append("action scaling differs from saved environment config")
    physics, obj = metadata["physics"], metadata["object"]
    if physics != metadata["initial_snapshot"].get("physics"):
        errors.append("snapshot and episode randomized physics differ")
    mass, friction = physics["mass_kg"], physics["friction"]
    if not np.isfinite([mass, friction]).all() or mass <= 0 or friction <= 0:
        errors.append("invalid mass/friction metadata")
    size = np.asarray(obj["size_m"], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        return [*errors, "invalid object dimensions"]
    expected_inertia = mass * (np.sum(size ** 2) - size ** 2) / 12
    if not _close(physics["inertia_kg_m2"], expected_inertia, atol=1e-12, rtol=1e-9):
        errors.append("inertia inconsistent with box dimensions and mass")
    if obj["mass_kg"] != mass or not _close(obj["inertia_kg_m2"], expected_inertia, atol=1e-12):
        errors.append("object and physics mass/inertia metadata disagree")
    if not np.isclose(obj["friction"][0], friction):
        errors.append("object and physics friction metadata disagree")
    geom_map = {str(i): mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)}
    if metadata["geom_id_to_name"] != geom_map:
        errors.append("geometry ID/name map differs from saved model")
    for key, name in (("robot_geom_ids", "finger"), ("object_geom_ids", "block"), ("table_geom_ids", "table")):
        if metadata[key] != [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)]:
            errors.append(f"{key} differs from named scene geometry")
    for geom_id in metadata["object_geom_ids"]:
        if not _close(model.geom_size[geom_id] * 2, size):
            errors.append("object dimensions differ from saved model")
    for geom_id in metadata["robot_geom_ids"] + metadata["object_geom_ids"] + metadata["table_geom_ids"]:
        name = geom_map[str(geom_id)]
        recorded_friction = np.asarray(metadata["geom_friction"].get(name, []))
        if recorded_friction.shape != (3,) or not np.isfinite(recorded_friction).all() or not np.isclose(recorded_friction[0], friction):
            errors.append(f"surface friction metadata invalid for {name}")
    support = metadata["support_friction"]
    radius = float(np.sqrt(np.sum(size[:2] ** 2) / 12))
    resistance = friction * mass * abs(model.opt.gravity[2])
    if not _close(physics["planar_frictionloss"], resistance * np.array([1, 1, radius]), atol=1e-10):
        errors.append("planar support friction parameters inconsistent with declared model")
    if not np.isclose(support["effective_radius_m"], radius) or np.any(support["object_joint_damping"]) or np.any(support["object_joint_armature"]):
        errors.append("unsupported planar support metadata")
    frame = metadata["frame"]
    rotation = np.asarray(frame.get("robot_base_to_world_rotation"))
    translation = np.asarray(frame.get("robot_base_to_world_translation_m"))
    if frame.get("name") != "world" or frame.get("yaw_positive") != "counterclockwise_about_+z":
        errors.append("invalid world/yaw coordinate convention")
    if rotation.shape != (3, 3) or not _close(rotation @ rotation.T, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        errors.append("invalid base-to-world rotation")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        errors.append("invalid base-to-world translation")
    robot = metadata["robot"]
    if robot.get("action_dim") != 3 or len(robot.get("joint_names", [])) != 3:
        errors.append("robot action/joint dimension differs from schema")
    else:
        base_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, robot["joint_names"][0])
        if base_joint_id >= 0:
            base_body = model.jnt_bodyid[base_joint_id]
            expected_rotation = np.empty(9)
            mujoco.mju_quat2Mat(expected_rotation, model.body_quat[base_body])
            if model.body_parentid[base_body] != 0 or not _close(translation, model.body_pos[base_body]) or not _close(rotation, expected_rotation.reshape(3, 3)):
                errors.append("base/world transform differs from saved scene")
    actuators = metadata["actuator_map"]
    if len(actuators) != 3 or len({a["id"] for a in actuators}) != 3:
        errors.append("invalid actuator mapping")
    else:
        for actuator, joint in zip(actuators, robot["joint_names"]):
            aid = actuator["id"]
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if not 0 <= aid < model.nu or jid < 0:
                errors.append("invalid named actuator/joint ID")
                continue
            if model.actuator(aid).name != actuator["name"] or actuator["joint"] != joint or model.actuator_trnid[aid, 0] != jid:
                errors.append("named actuator mapping differs from saved model")
            if actuator["velocity_limit_rad_s"] != metadata["max_joint_speed"]:
                errors.append("actuator velocity limit differs from action scaling")
            if not _close(actuator["force_range_Nm"], model.actuator_forcerange[aid]) or not np.isclose(actuator["velocity_gain"], model.actuator_gainprm[aid, 0]):
                errors.append("actuator force/gain metadata differs from saved model")
    if metadata["contact_recording"].get("resolution") != "every_physics_substep":
        errors.append("contact recording does not declare required substep resolution")
    return errors


def validate_episode(metadata, arrays):
    """Return errors without repairing, dropping, or relabeling raw observations."""
    errors = []
    steps = metadata.get("num_steps")
    state_size = metadata.get("integration_state_size")
    if not isinstance(steps, int) or steps < 1:
        return ["num_steps must be a positive integer"]
    if not isinstance(state_size, int) or state_size < 1:
        return ["integration_state_size must be a positive integer"]
    if metadata.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    event_count = len(arrays.get("contact/events/substep", []))
    dimensions = {"T": steps, "T+1": steps + 1, "N": state_size, "M": event_count}
    structural_errors = []
    for name, spec in schema_definition()["arrays"].items():
        if name not in arrays:
            structural_errors.append(f"missing array {name}")
            continue
        value = np.asarray(arrays[name])
        expected = tuple(dimensions.get(size, size) for size in spec["shape"])
        if value.shape != expected:
            structural_errors.append(f"{name}: shape {value.shape}, expected {expected}")
        if value.dtype != np.dtype(spec["dtype"]):
            structural_errors.append(f"{name}: dtype {value.dtype}, expected {spec['dtype']}")
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            errors.append(f"{name}: nonfinite values")
    errors.extend(structural_errors)
    if structural_errors:
        return errors
    state_time = arrays["timestamp"]
    dt = metadata.get("control_dt", 0)
    physics_dt = metadata.get("physics_dt", 0)
    if not np.isfinite([dt, physics_dt]).all() or dt <= 0 or physics_dt <= 0:
        return [*errors, "positive finite control_dt and physics_dt required"]
    frame_skip = round(dt / physics_dt)
    if frame_skip < 1 or not np.isclose(frame_skip * physics_dt, dt, atol=1e-12):
        errors.append("control_dt must contain an integer number of physics steps")
    if not _close(np.diff(state_time), dt, atol=1e-10, rtol=1e-9):
        errors.append("timestamp spacing disagrees with control_dt")
    speed = metadata.get("max_joint_speed")
    if speed is None or not np.isfinite(speed) or speed <= 0:
        errors.append("missing/invalid max_joint_speed action scaling")
    elif not _close(arrays["action/command"], arrays["action/normalized"] * speed):
        errors.append("action command scaling mismatch")
    if np.any(np.abs(arrays["action/normalized"]) > 1):
        errors.append("normalized action outside [-1,1]")
    if not _close(arrays["action/normalized"], np.clip(arrays["action/requested"], -1, 1)):
        errors.append("applied action differs from clipped requested action")
    if np.any(arrays["terminated"][:-1] | arrays["truncated"][:-1]):
        errors.append("transition occurs after terminal/truncated step")
    if not (arrays["terminated"][-1] or arrays["truncated"][-1]):
        errors.append("final transition has no termination or truncation flag")
    invalid_command = ~arrays["command/valid_mask"]
    if np.any(arrays["command/desired_effect"][invalid_command] != 0):
        errors.append("missing command must have zero placeholder")
    if np.any(arrays["command/primitive_id"][invalid_command] != -1):
        errors.append("missing command must have primitive_id -1")
    if np.any(arrays["command/primitive_id"] < -1):
        errors.append("invalid primitive_id")
    if np.any(arrays["reward"][~arrays["reward_valid"]] != 0):
        errors.append("missing reward must have zero placeholder")
    if metadata.get("collection_mode") in {"random_motor", "contact_exploration", "D1", "D2"}:
        if arrays["command/valid_mask"].any() or arrays["reward_valid"].any():
            errors.append("task-free D1/D2 collection cannot claim command/reward supervision")
    if np.any(arrays["contact/count"] < 0) or not np.array_equal(arrays["contact/flag"], arrays["contact/count"] > 0):
        errors.append("contact snapshot flag/count mismatch")
    offsets = arrays["contact/events/offsets"]
    if offsets[0] != 0 or offsets[-1] != event_count or np.any(np.diff(offsets) < 0):
        return [*errors, "contact event CSR offsets invalid"]
    prefix = "contact/events/"
    substeps = arrays[prefix + "substep"]
    if np.any((substeps < 0) | (substeps >= frame_skip)):
        errors.append("contact substep outside control interval")
    pair_type = arrays[prefix + "pair_type"]
    if np.any((pair_type < 0) | (pair_type > 2)):
        errors.append("invalid contact pair_type")
    force_valid = arrays[prefix + "force_valid"]
    if np.any(~force_valid):
        errors.append(f"invalid contact force records: {int((~force_valid).sum())}")
    geom_map = metadata.get("geom_id_to_name", {})
    try:
        valid_ids = {int(key) for key in geom_map}
        robot_ids = set(metadata["robot_geom_ids"])
        object_ids = set(metadata["object_geom_ids"])
        table_ids = set(metadata["table_geom_ids"])
    except (KeyError, TypeError, ValueError):
        return [*errors, "missing or invalid geometry map/classification"]
    if not robot_ids or not object_ids or not table_ids or not (robot_ids | object_ids | table_ids) <= valid_ids:
        errors.append("invalid geometry classification IDs")
    if robot_ids & object_ids or robot_ids & table_ids or object_ids & table_ids:
        errors.append("geometry classes must be disjoint")
    geom_ids = arrays[prefix + "geom_ids"]
    if not set(geom_ids.ravel().tolist()) <= valid_ids:
        errors.append("contact geometry ID absent from geometry map")
    expected_types = []
    signs = []
    for geom1, geom2 in geom_ids:
        robot_object = (geom1 in robot_ids and geom2 in object_ids) or (geom2 in robot_ids and geom1 in object_ids)
        object_table = (geom1 in table_ids and geom2 in object_ids) or (geom2 in table_ids and geom1 in object_ids)
        expected_types.append(0 if robot_object else 1 if object_table else 2)
        signs.append(1 if geom2 in object_ids else -1 if geom1 in object_ids else 0)
    if not np.array_equal(pair_type, np.asarray(expected_types, dtype=np.int32)):
        errors.append("contact pair label disagrees with geometry IDs")
    frames = arrays[prefix + "frame"].astype(np.float64)
    if event_count:
        if not _close(frames @ frames.transpose(0, 2, 1), np.eye(3)) or not _close(np.linalg.det(frames), 1):
            errors.append("contact frames are not right-handed orthonormal matrices")
        local_force = arrays[prefix + "wrench_local"][:, :3].astype(np.float64)
        expected_force = np.einsum("mji,mj->mi", frames, local_force) * np.asarray(signs)[:, None]
        involving_object = np.asarray(signs) != 0
        if not _close(arrays[prefix + "force_on_object_world"][involving_object & force_valid],
                      expected_force[involving_object & force_valid], atol=2e-5):
            errors.append("contact world force sign/frame transform mismatch")
        if np.any(local_force[force_valid, 0] < -1e-6):
            errors.append("contact normal force is tensile")
    for index in range(steps):
        begin, end = offsets[index:index + 2]
        times = arrays[prefix + "time"][begin:end]
        interval_substeps = substeps[begin:end]
        if np.any(np.diff(interval_substeps) < 0):
            errors.append(f"interval {index}: contact substeps not ordered")
        if np.any(times < state_time[index] - 1e-10) or np.any(times > state_time[index + 1] + 1e-10):
            errors.append(f"interval {index}: contact timestamp outside interval")
        # MuJoCo solver events are sampled at the pre-integration state of each
        # mj_step; event time remains the corresponding force-evaluation time.
        expected_time = state_time[index] + interval_substeps * physics_dt
        if not _close(times, expected_time, atol=1e-10, rtol=1e-9):
            errors.append(f"interval {index}: contact time/substep mismatch")
        is_robot = pair_type[begin:end] == 0
        if bool(arrays["contact/interval_any"][index]) != bool(is_robot.any()):
            errors.append(f"interval {index}: contact interval flag disagrees with events")
        impulses = arrays[prefix + "force_on_object_world"][begin:end][is_robot].astype(np.float64).sum(axis=0) * physics_dt
        if not _close(arrays["contact/interval_impulse_world"][index], impulses, atol=2e-6):
            errors.append(f"interval {index}: impulse reconstruction mismatch")
    snapshot = metadata.get("initial_snapshot", {})
    if "integration" not in snapshot or not _close(snapshot["integration"], arrays["simulator/integration_state"][0], atol=0, rtol=0):
        errors.append("initial snapshot differs from first integration state")
    if metadata.get("integration_state_spec") != int(mujoco.mjtState.mjSTATE_INTEGRATION):
        errors.append("integration state spec differs from mjSTATE_INTEGRATION")
    return errors


def replay_episode(path, episode_id, start=0, atol=None):
    """Restore randomized model and a stored state, then replay applied actions."""
    from physical_prior.env import PlanarPushEnv

    root = Path(path)
    metadata, arrays = read_episode(root, episode_id)
    config = yaml.safe_load((root / "environment/config.yaml").read_text())
    tolerance = float(atol if atol is not None else config.get("validation", {}).get("replay_atol", 1e-5))
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("replay tolerance must be positive finite")
    steps = metadata["num_steps"]
    if not 0 <= start < steps:
        raise ValueError("start must select an executed control interval")
    if metadata["model_hash"] != sha256_file(root / "environment/scene.xml"):
        raise ValueError("model hash mismatch")
    if metadata.get("config_hash") != sha256_file(root / "environment/config.yaml"):
        raise ValueError("config hash mismatch")
    saved_version = metadata.get("mujoco_version", metadata.get("library_versions", {}).get("mujoco"))
    if saved_version != mujoco.__version__:
        raise ValueError("replay requires the recorded MuJoCo version")
    env = PlanarPushEnv(config=config.get("environment", config), model_path=str(root / "environment/scene.xml"))
    try:
        env.reset(seed=metadata.get("seed", 0))
        saved = deepcopy(metadata["initial_snapshot"])
        saved["integration"] = arrays["simulator/integration_state"][start].copy()
        saved["steps"] = int(saved.get("steps", 0)) + start
        saved["contact_during_step"] = bool(arrays["contact/interval_any"][start - 1]) if start else bool(saved.get("contact_during_step", False))
        env.restore_state(saved)
        residuals = {"position": [], "yaw": [], "joint": [], "velocity": []}
        event_errors = []
        state_errors = []
        max_force_error = 0.0
        max_wrench_error = 0.0
        max_impulse_error = 0.0

        def compare(index):
            state = env.read_physical_state()
            # Both block and fingertip position are checked; angular differences
            # use raw planar joint coordinates so full-turn drift cannot vanish.
            residuals["position"].extend((state["world/object_pos"] - arrays["world/object_pos"][index]).ravel())
            residuals["position"].extend((state["robot/eef_pos"] - arrays["robot/eef_pos"][index]).ravel())
            residuals["yaw"].extend((state["world/object_yaw"] - arrays["world/object_yaw"][index]).ravel())
            residuals["joint"].extend((state["robot/joint_pos"] - arrays["robot/joint_pos"][index]).ravel())
            for name in ("robot/joint_vel", "robot/eef_vel", "world/object_linvel", "world/object_angvel"):
                residuals["velocity"].extend((state[name] - arrays[name][index]).ravel())
            for name in ("contact/flag", "contact/count"):
                if not np.array_equal(state[name], arrays[name][index]):
                    state_errors.append(f"state {index}: replay {name} differs")
            if not np.isclose(state["timestamp"], arrays["timestamp"][index], atol=1e-10, rtol=1e-9):
                state_errors.append(f"state {index}: replay timestamp differs")

        compare(start)
        for index in range(start, steps):
            *_, info = env.step(arrays["action/normalized"][index])
            compare(index + 1)
            if bool(info["contact_during_step"]) != bool(arrays["contact/interval_any"][index]):
                event_errors.append(f"interval {index}: replay contact flag differs")
            impulse_error = np.asarray(info["interval_impulse_world"]) - arrays["contact/interval_impulse_world"][index]
            max_impulse_error = max(max_impulse_error, float(np.max(np.abs(impulse_error))))
            if not _close(info["interval_impulse_world"], arrays["contact/interval_impulse_world"][index], atol=1e-5, rtol=1e-5):
                event_errors.append(f"interval {index}: replay impulse differs")
            begin, end = arrays["contact/events/offsets"][index:index + 2]
            events = info["contact_events"]
            if len(events) != end - begin:
                event_errors.append(f"interval {index}: replay contact count differs")
                continue
            for offset, event in enumerate(events, int(begin)):
                for key in ("geom_ids", "substep", "pair_type", "force_valid"):
                    if not np.array_equal(event[key], arrays[f"contact/events/{key}"][offset]):
                        event_errors.append(f"event {offset}: replay {key} differs")
                for key in ("position_world", "position_object", "frame", "wrench_local", "force_on_object_world", "time"):
                    recorded = arrays[f"contact/events/{key}"][offset]
                    if not _close(event[key], recorded, atol=1e-5 if "force" in key or key == "wrench_local" else 2e-6, rtol=1e-5):
                        event_errors.append(f"event {offset}: replay {key} differs")
                max_force_error = max(max_force_error, float(np.max(np.abs(np.asarray(event["force_on_object_world"]) - arrays["contact/events/force_on_object_world"][offset]))))
                max_wrench_error = max(max_wrench_error, float(np.max(np.abs(np.asarray(event["wrench_local"]) - arrays["contact/events/wrench_local"][offset]))))
        report = {"episode_id": episode_id, "start": start, "num_steps": steps - start,
                  "tolerance": tolerance, "mujoco_version": mujoco.__version__,
                  "contact_replay_checked": True, "contact_replay_errors": event_errors,
                  "state_replay_errors": state_errors, "max_contact_force_error": max_force_error,
                  "max_contact_wrench_error": max_wrench_error, "max_interval_impulse_error": max_impulse_error,
                  "force_absolute_tolerance": 1e-5, "force_relative_tolerance": 1e-5}
        for label, values in residuals.items():
            values = np.asarray(values, dtype=np.float64)
            report[f"max_{label}_error"] = float(np.max(np.abs(values)))
            report[f"rms_{label}_error"] = float(np.sqrt(np.mean(values ** 2)))
        report["passed"] = bool(not event_errors and not state_errors and all(np.isfinite(report[f"max_{label}_error"]) and report[f"max_{label}_error"] <= tolerance for label in residuals))
        return report
    finally:
        env.close()


def _write_report(root, report):
    fd, temporary = tempfile.mkstemp(prefix=".validation-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as target:
            json.dump(report, target, indent=2, default=json_default, allow_nan=False)
            target.write("\n")
        os.replace(temporary, root / "validation_report.json")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_dataset(path, replay_count=6):
    """Validate all episodes and randomly replay initial/intermediate snapshots.

    Coverage is reported by the collector separately; this function never calls a
    coverage check successful merely because structural or replay checks pass.
    """
    root = Path(path)
    report = {"passed": False, "errors": [], "episodes_checked": 0, "transitions_checked": 0,
              "contact_events_checked": 0, "invalid_contact_forces": 0, "replays": [],
              "coverage_checked": False}
    errors = report["errors"]
    try:
        manifest = json.loads((root / "manifest.json").read_text())
        schema = json.loads((root / "schema.json").read_text())
        if schema != schema_definition():
            errors.append("schema.json does not match implemented schema")
        model_hash = sha256_file(root / "environment/scene.xml")
        config_hash = sha256_file(root / "environment/config.yaml")
        config = yaml.safe_load((root / "environment/config.yaml").read_text())
        model = mujoco.MjModel.from_xml_path(str(root / "environment/scene.xml"))
        if manifest.get("model_hash") != model_hash:
            errors.append("manifest model_hash mismatch")
        if manifest.get("config_hash") != config_hash:
            errors.append("manifest config_hash mismatch")
        entries = manifest["episodes"]
        if manifest.get("status") != "collected":
            errors.append("manifest status is not collected")
        ids = [entry["episode_id"] for entry in entries]
        if len(ids) != len(set(ids)):
            errors.append("duplicate episode IDs in manifest")
        if not entries:
            errors.append("dataset contains no episodes")
        split_by_id = {}
        for split in ("train", "val", "test"):
            split_ids = json.loads((root / f"splits/{split}.json").read_text())
            if not isinstance(split_ids, list):
                raise ValueError(f"splits/{split}.json must contain an episode ID list")
            for episode_id in split_ids:
                if episode_id in split_by_id:
                    errors.append(f"episode {episode_id} repeated in splits")
                split_by_id[episode_id] = split
        if set(split_by_id) != set(ids):
            errors.append("split manifests do not exactly partition episode IDs")
        lineage_splits = {}
        snapshot_splits = {}
        branch_starts = {}
        referenced = {}
        replayable = []
        actual_mode_counts = {}
        for entry in entries:
            episode_id = entry["episode_id"]
            shard = Path(entry["shard"])
            if shard.is_absolute() or ".." in shard.parts or shard.parent != Path("shards"):
                errors.append(f"{episode_id}: invalid shard path")
                continue
            referenced.setdefault(str(shard), set()).add(episode_id)
            try:
                metadata, arrays = read_episode(root, episode_id)
                episode_errors = validate_episode(metadata, arrays)
                episode_errors.extend(_validate_metadata(metadata, model, config))
                if metadata.get("episode_id") != episode_id:
                    episode_errors.append("episode ID differs from HDF5 group")
                if metadata.get("model_hash") != model_hash:
                    episode_errors.append("model_hash mismatch")
                if metadata.get("config_hash") != config_hash:
                    episode_errors.append("config_hash mismatch")
                for key in ("num_steps", "lineage_id", "collection_mode", "split"):
                    if key not in entry or metadata.get(key) != entry[key]:
                        episode_errors.append(f"metadata/manifest {key} mismatch")
                split = split_by_id.get(episode_id)
                if entry.get("split") != split:
                    episode_errors.append("manifest split differs from split file")
                lineage = metadata.get("lineage_id")
                if not lineage:
                    episode_errors.append("missing lineage_id")
                for kind, identifier in (("lineage", lineage), ("counterfactual", metadata.get("counterfactual_group_id"))):
                    if identifier:
                        key = (kind, identifier)
                        if key in lineage_splits and lineage_splits[key] != split:
                            episode_errors.append(f"{kind} leakage across splits")
                        lineage_splits[key] = split
                initial = arrays["simulator/integration_state"][0]
                digest = hashlib.sha256(initial.tobytes()).hexdigest()
                if digest in snapshot_splits and snapshot_splits[digest] != split:
                    episode_errors.append("identical initial snapshot appears across splits")
                snapshot_splits[digest] = split
                group_id = metadata.get("counterfactual_group_id")
                branch = metadata.get("branch")
                if group_id and branch:
                    source_episode, source_step = branch["source_episode"], branch["source_step"]
                    source_metadata, source_arrays = read_episode(root, source_episode)
                    if not isinstance(source_step, int) or not 0 <= source_step < len(source_arrays["timestamp"]):
                        raise ValueError("invalid counterfactual source step")
                    if source_metadata.get("counterfactual_group_id") != group_id or source_metadata.get("lineage_id") != lineage:
                        episode_errors.append("counterfactual source lineage/group mismatch")
                    if not np.array_equal(initial, source_arrays["simulator/integration_state"][source_step]):
                        episode_errors.append("branch initial state differs from source snapshot")
                    if metadata["initial_snapshot"]["physics"] != source_metadata["initial_snapshot"]["physics"]:
                        episode_errors.append("branch physics differs from source model")
                    start_key = (group_id, source_episode, source_step)
                    physics = metadata["initial_snapshot"]["physics"]
                    if start_key in branch_starts:
                        old_initial, old_physics = branch_starts[start_key]
                        if not np.array_equal(initial, old_initial) or physics != old_physics:
                            episode_errors.append("counterfactual branches do not share exact state and physics")
                    else:
                        branch_starts[start_key] = (initial, physics)
                report["episodes_checked"] += 1
                report["transitions_checked"] += metadata["num_steps"]
                actual_mode_counts[metadata["collection_mode"]] = actual_mode_counts.get(metadata["collection_mode"], 0) + metadata["num_steps"]
                report["contact_events_checked"] += len(arrays["contact/events/time"])
                report["invalid_contact_forces"] += int((~arrays["contact/events/force_valid"]).sum())
                errors.extend(f"{episode_id}: {error}" for error in episode_errors)
                if not episode_errors:
                    replayable.append(entry)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                errors.append(f"{episode_id}: {type(exc).__name__}: {exc}")
        for count_key in ("executed_transitions", "requested_transitions"):
            if manifest.get(count_key) != report["transitions_checked"]:
                errors.append(f"manifest {count_key} differs from actual transition count")
        for count_key in ("mode_counts", "mode_targets"):
            declared = manifest.get(count_key)
            if not isinstance(declared, dict) or {k: v for k, v in declared.items() if v != 0} != actual_mode_counts:
                errors.append(f"manifest {count_key} differs from actual per-mode transition counts")
        report["actual_mode_counts"] = actual_mode_counts
        actual_shards = {str(shard.relative_to(root)) for shard in (root / "shards").glob("*.hdf5")}
        if actual_shards != set(referenced):
            errors.append("shard files differ from manifest")
        for shard, expected_ids in referenced.items():
            with h5py.File(root / shard, "r") as handle:
                if set(handle["episodes"].keys()) != expected_ids:
                    errors.append(f"{shard}: HDF5 episode groups differ from manifest")
                def check_storage(name, item):
                    if isinstance(item, h5py.Dataset) and (item.chunks is None or item.compression not in {"lzf", "gzip"}):
                        errors.append(f"{shard}/{name}: array is not chunked/compressed")
                handle.visititems(check_storage)
        if replay_count < 0:
            raise ValueError("replay_count must be nonnegative")
        rng = np.random.default_rng(20261129)
        selected = rng.permutation(len(replayable))[:replay_count]
        for index in selected:
            entry = replayable[index]
            starts = [0]
            if entry["num_steps"] > 1:
                starts.append(int(rng.integers(1, entry["num_steps"])))
            for start in starts:
                try:
                    replay = replay_episode(root, entry["episode_id"], start=start)
                    report["replays"].append(replay)
                    if not replay["passed"]:
                        errors.append(f"{entry['episode_id']}: replay diverged from state {start}")
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    errors.append(f"{entry['episode_id']}: replay failed: {exc}")
        report["replay_requested_episodes"] = replay_count
        report["replay_checked_episodes"] = len(selected)
        report["replay_checked"] = bool(len(selected))
        statistics_path = root / "statistics.json"
        if statistics_path.exists():
            statistics = json.loads(statistics_path.read_text())
            report["coverage_checked"] = True
            report["coverage_pass"] = statistics.get("coverage_pass") is True
            report["coverage_gates"] = statistics.get("coverage_gates", {})
            if not report["coverage_pass"]:
                errors.append("coverage gates failed in statistics.json")
        report["passed"] = not errors
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(f"dataset validation aborted: {type(exc).__name__}: {exc}")
    _write_report(root, report)
    return report
