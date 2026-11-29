"""Lossless episode alignment and atomic, compressed HDF5 shards (schema v1)."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import uuid

import h5py
import numpy as np


SCHEMA_VERSION = "1.0"

# Shapes omit the leading state, transition, or event dimension.
STATE_FIELDS = {
    "robot/joint_pos": ((3,), "float32"),
    "robot/joint_vel": ((3,), "float32"),
    "robot/eef_pos": ((2,), "float32"),
    "robot/eef_vel": ((2,), "float32"),
    "world/object_pos": ((2,), "float32"),
    "world/object_yaw": ((1,), "float32"),
    "world/object_linvel": ((2,), "float32"),
    "world/object_angvel": ((1,), "float32"),
    "contact/flag": ((), "bool"),
    "contact/count": ((), "int32"),
    "simulator/integration_state": (("N",), "float64"),
    "timestamp": ((), "float64"),
}
TRANSITION_FIELDS = {
    "action/normalized": ((3,), "float32"),
    "action/command": ((3,), "float32"),
    "action/requested": ((3,), "float32"),
    "command/desired_effect": ((3,), "float32"),
    "command/valid_mask": ((), "bool"),
    "command/primitive_id": ((), "int32"),
    "reward": ((), "float32"),
    "reward_valid": ((), "bool"),
    "terminated": ((), "bool"),
    "truncated": ((), "bool"),
    "contact/interval_any": ((), "bool"),
    "contact/interval_impulse_world": ((3,), "float32"),
}
EVENT_FIELDS = {
    "substep": ((), "int32"),
    "time": ((), "float64"),
    "geom_ids": ((2,), "int32"),
    "position_world": ((3,), "float32"),
    "position_object": ((3,), "float32"),
    "frame": ((3, 3), "float32"),
    "wrench_local": ((6,), "float32"),
    "force_on_object_world": ((3,), "float32"),
    "pair_type": ((), "int32"),
    "force_valid": ((), "bool"),
}


def schema_definition():
    arrays = {}
    for index, lead, fields in (
        ("state", "T+1", STATE_FIELDS),
        ("transition", "T", TRANSITION_FIELDS),
        ("event", "M", {f"contact/events/{k}": v for k, v in EVENT_FIELDS.items()}),
    ):
        for name, (shape, dtype) in fields.items():
            arrays[name] = {"shape": [lead, *shape], "dtype": dtype, "index": index}
    arrays["contact/events/offsets"] = {
        "shape": ["T+1"], "dtype": "int64", "index": "offset"}
    return {"schema_version": SCHEMA_VERSION, "arrays": arrays,
            "units": {"length": "m", "time": "s", "angle": "rad", "force": "N", "impulse": "N s"},
            "frame": "world; base transform recorded per episode",
            "pair_type": {"robot_object": 0, "object_table": 1, "other": 2},
            "contact_sampling": "physics substeps; see episode contact_sampling metadata",
            "missing_values": "command and reward use zero placeholders with false validity masks"}


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


class EpisodeRecorder:
    """Record every executed transition, including failures and empty contacts."""

    def __init__(self, metadata):
        self.metadata = deepcopy(metadata)
        self._states = []
        self._transitions = []
        self._events = []
        self._offsets = [0]

    def append_state(self, state):
        if len(self._states) != len(self._transitions):
            raise ValueError("append_state must alternate with append_transition")
        self._states.append({name: np.array(state[name], copy=True) for name in STATE_FIELDS})

    def append_transition(self, action, info, terminated, truncated):
        if len(self._states) != len(self._transitions) + 1:
            raise ValueError("a transition requires its preceding state")
        # Exploration has no command/reward. Optional future collectors can supply
        # explicit validity, so a legitimate zero command is never a missing sentinel.
        command_valid = bool(info.get("command_valid", False))
        reward_valid = bool(info.get("reward_valid", False))
        transition = {
            "action/normalized": info["applied_action"],
            "action/command": info["actuator_command"],
            "action/requested": info.get("requested_action", action),
            "command/desired_effect": info["desired_effect"] if command_valid else np.zeros(3),
            "command/valid_mask": command_valid,
            "command/primitive_id": info.get("primitive_id", -1) if command_valid else -1,
            "reward": info["reward"] if reward_valid else 0.0,
            "reward_valid": reward_valid,
            "terminated": terminated,
            "truncated": truncated,
            "contact/interval_any": info["contact_during_step"],
            "contact/interval_impulse_world": info["interval_impulse_world"],
        }
        self._transitions.append(deepcopy(transition))
        self._events.extend(deepcopy(info["contact_events"]))
        self._offsets.append(len(self._events))
        if info.get("termination_reason"):
            self.metadata["termination_reason"] = info["termination_reason"]

    def finish(self):
        steps = len(self._transitions)
        if not self._states or len(self._states) != steps + 1:
            raise ValueError("episode must contain T+1 states and T transitions")
        arrays = {}
        for records, fields, prefix in (
            (self._states, STATE_FIELDS, ""),
            (self._transitions, TRANSITION_FIELDS, ""),
            (self._events, EVENT_FIELDS, "contact/events/"),
        ):
            for name, (shape, dtype) in fields.items():
                resolved = tuple(self._states[0]["simulator/integration_state"].size if n == "N" else n for n in shape)
                values = np.asarray([r[name] for r in records], dtype=dtype)
                expected = (len(records), *resolved)
                if not records:
                    values = np.empty(expected, dtype=dtype)
                if values.shape != expected:
                    raise ValueError(f"{prefix}{name}: shape {values.shape}, expected {expected}")
                arrays[prefix + name] = values
        arrays["contact/events/offsets"] = np.asarray(self._offsets, dtype=np.int64)
        metadata = deepcopy(self.metadata)
        metadata.update(schema_version=SCHEMA_VERSION, num_steps=steps)
        return metadata, arrays


class ShardWriter:
    """One exclusive writer, private temporary shards, atomic no-clobber publish.

    A hard link publishes the completed same-filesystem file atomically without
    replacing an existing shard, followed by removal of the temporary name.
    This has rename-style visibility with stronger no-overwrite guarantees.
    """

    def __init__(self, output, episodes_per_shard=100):
        if episodes_per_shard < 1:
            raise ValueError("episodes_per_shard must be positive")
        self.output = Path(output)
        self.shards = self.output / "shards"
        self.shards.mkdir(parents=True, exist_ok=True)
        if any(self.shards.glob("shard_*.hdf5")):
            raise FileExistsError(f"dataset already has shards: {self.shards}")
        self._lock = self.shards / ".writer.lock"
        self._lock_fd = os.open(self._lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        self.episodes_per_shard = episodes_per_shard
        self._file = None
        self._temp = None
        self._index = 0
        self._count = 0
        self._ids = set()
        self._closed = False

    def write_episode(self, metadata, arrays):
        if self._closed:
            raise ValueError("writer is closed")
        episode_id = metadata["episode_id"]
        if not isinstance(episode_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", episode_id):
            raise ValueError("episode_id must be a safe HDF5 group name")
        if episode_id in self._ids:
            raise ValueError(f"duplicate episode_id: {episode_id}")
        if self._file is None:
            self._temp = self.shards / f".shard_{self._index:05d}.{uuid.uuid4().hex}.tmp"
            self._file = h5py.File(self._temp, "x")
            self._file.attrs["schema_version"] = SCHEMA_VERSION
        group = self._file.require_group("episodes").create_group(episode_id)
        group.attrs["metadata"] = json.dumps(metadata, default=json_default, ensure_ascii=False, allow_nan=False)
        for name, value in arrays.items():
            group.create_dataset(name, data=value, chunks=True, compression="lzf")
        self._ids.add(episode_id)
        self._count += 1
        relative = f"shards/shard_{self._index:05d}.hdf5"
        if self._count == self.episodes_per_shard:
            self._publish()
        return relative

    def _publish(self):
        if self._file is None:
            return
        self._file.flush()
        self._file.close()
        self._file = None
        with self._temp.open("rb") as source:
            os.fsync(source.fileno())
        destination = self.shards / f"shard_{self._index:05d}.hdf5"
        os.link(self._temp, destination)
        self._temp.unlink()
        directory_fd = os.open(self.shards, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self._index += 1
        self._count = 0

    def close(self):
        if not self._closed:
            try:
                self._publish()
            finally:
                os.close(self._lock_fd)
                self._lock.unlink()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def read_episode(path, episode_id):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    entries = [entry for entry in manifest["episodes"] if entry["episode_id"] == episode_id]
    if len(entries) != 1:
        raise ValueError(f"expected one manifest record for {episode_id}, got {len(entries)}")
    with h5py.File(root / entries[0]["shard"], "r") as handle:
        group = handle[f"episodes/{episode_id}"]
        arrays = {}
        group.visititems(lambda name, item: arrays.update({name: item[:]}) if isinstance(item, h5py.Dataset) else None)
        return json.loads(group.attrs["metadata"]), arrays


def iter_windows(path, horizon=10, split="train"):
    """Lazily derive unnormalized windows; raw yaw remains intact in all states.

    Only the derived achieved-effect yaw difference is wrapped to [-pi, pi).
    Windows are bounded by individual episodes, and never imply desired effects.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    root = Path(path)
    episode_ids = json.loads((root / f"splits/{split}.json").read_text())
    for episode_id in episode_ids:
        metadata, arrays = read_episode(root, episode_id)
        if metadata.get("split") != split:
            raise ValueError(f"{episode_id}: split metadata mismatch")
        for start in range(metadata["num_steps"] - horizon + 1):
            stop = start + horizon
            delta = arrays["world/object_pos"][stop].astype(np.float64) - arrays["world/object_pos"][start]
            yaw_delta = float(arrays["world/object_yaw"][stop, 0]) - float(arrays["world/object_yaw"][start, 0])
            effect = np.array([*delta, (yaw_delta + np.pi) % (2 * np.pi) - np.pi])
            yield {"episode_id": episode_id, "start": start,
                   "state0": {name: arrays[name][start].copy() for name in STATE_FIELDS},
                   "actions": arrays["action/normalized"][start:stop].copy(),
                   "future": {name: arrays[name][start + 1:stop + 1].copy() for name in STATE_FIELDS},
                   "effect": effect}
