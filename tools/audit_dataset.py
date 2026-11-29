"""Post-collection outcome audit; reads frozen HDF5 and writes derived JSON only.

Run: python tools/audit_dataset.py --dataset /path/to/completed/dataset
This descriptive audit neither replaces validation nor imposes new coverage gates.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np
import yaml


NORMAL_ENDINGS = {"time_limit", "branch_horizon", "budget_exhausted"}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_provenance():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", str(Path(__file__).resolve())],
                                check=True, capture_output=True, text=True).stdout.strip()
        return {"analysis_git_commit": commit, "analysis_tool_uncommitted": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"analysis_git_commit": None, "analysis_tool_uncommitted": None}


def _read_group(group):
    arrays = {}
    group.visititems(lambda name, item: arrays.update({name: item[:]}) if isinstance(item, h5py.Dataset) else None)
    return json.loads(group.attrs["metadata"]), arrays


def _read_episode(root, entry):
    shard = Path(entry["shard"])
    if shard.is_absolute() or ".." in shard.parts or shard.parent != Path("shards"):
        raise ValueError(f"Invalid shard path: {shard}")
    with h5py.File(root / shard, "r") as handle:
        return _read_group(handle[f"episodes/{entry['episode_id']}"])


def _float_counts(value):
    return {"scalar_count": int(value.size), "nan": int(np.isnan(value).sum()),
            "positive_infinity": int(np.isposinf(value).sum()),
            "negative_infinity": int(np.isneginf(value).sum())}


def _nonfinite(counts):
    return sum(counts.get(key, 0) for key in ("nan", "positive_infinity", "negative_infinity"))


def _effect(position, yaw, start=0, stop=-1):
    with np.errstate(invalid="ignore"):
        delta = position[stop].astype(np.float64) - position[start]
        angle = (float(yaw[stop]) - float(yaw[start]) + np.pi) % (2 * np.pi) - np.pi
    return np.array([*delta, angle])


def _json_effect(effect):
    return [float(value) if np.isfinite(value) else None for value in effect]


def _episode_outcome(entry, metadata, arrays, limits):
    counts = Counter()
    by_array = {}
    for name, array in arrays.items():
        if array.dtype.kind == "f":
            by_array[name] = _float_counts(array)
            counts.update(by_array[name])
    flags = arrays["contact/interval_any"].astype(bool)
    steps = len(flags)
    changes = np.diff(np.r_[bool(arrays["contact/flag"][0]), flags].astype(np.int8))
    position, yaw = arrays["world/object_pos"], arrays["world/object_yaw"][:, 0]
    effect = _effect(position, yaw)
    effect_finite = bool(np.isfinite(effect).all())
    near_zero = bool(np.linalg.norm(effect[:2]) <= limits["nontrivial_translation_m"]
                     and abs(effect[2]) <= limits["nontrivial_rotation_rad"]) if effect_finite else None
    with np.errstate(invalid="ignore"):
        delta = position[10:].astype(np.float64) - position[:-10]
        angle = (yaw[10:].astype(np.float64) - yaw[:-10] + np.pi) % (2 * np.pi) - np.pi
    window_finite = np.isfinite(delta).all(axis=1) & np.isfinite(angle)
    window_near_zero = window_finite & (np.linalg.norm(delta, axis=1) <= limits["nontrivial_translation_m"]) & (abs(angle) <= limits["nontrivial_rotation_rad"])
    finite_windows = int(window_finite.sum())
    reason = metadata.get("termination_reason")
    terminated = bool(arrays["terminated"].any())
    invalid_state = reason == "invalid_state" or terminated
    invalid_forces = int((~arrays["contact/events/force_valid"].astype(bool)).sum())
    invalid = invalid_state or bool(_nonfinite(counts)) or invalid_forces > 0
    failure = invalid or reason not in NORMAL_ENDINGS
    state_arrays = [value for name, value in arrays.items()
                    if name.startswith(("robot/", "world/", "simulator/")) or name == "timestamp"]
    endpoints_finite = bool(all(np.isfinite(value[[0, -1]]).all() for value in state_arrays))
    outcome = {
        "episode_id": entry["episode_id"], "split": entry["split"], "collector": entry["collection_mode"],
        "lineage_id": metadata.get("lineage_id"), "transitions": steps,
        "termination_reason": reason, "terminated": terminated, "truncated": bool(arrays["truncated"].any()),
        "failure": failure, "invalid": invalid, "invalid_state": invalid_state,
        "invalid_force_records": invalid_forces, "raw_float_values": dict(counts),
        "endpoints_finite": endpoints_finite, "no_contact": not bool(flags.any()),
        "contact_intervals": int(flags.sum()), "contact_interval_fraction": float(flags.mean()) if steps else None,
        "contact_establishments": int((changes == 1).sum()), "contact_losses": int((changes == -1).sum()),
        "total_effect_dx_dy_dyaw": _json_effect(effect), "near_zero_motion_total": near_zero,
        "window_10": {"count": len(angle), "finite_count": finite_windows,
                      "nonfinite_count": int((~window_finite).sum()),
                      "near_zero_count": int(window_near_zero.sum()),
                      "nontrivial_count": finite_windows - int(window_near_zero.sum()),
                      "near_zero_fraction_of_finite": float(window_near_zero.sum() / finite_windows) if finite_windows else None},
    }
    return outcome, by_array


def _branch_summary(root, entries_by_id, branches, limits):
    groups = []
    eligible_groups = responsive_groups = changed_pairs = meaningful_pairs = 0
    tolerance = float(limits["replay_atol"])
    for (source_episode, source_step), records in sorted(branches.items()):
        source_metadata, source_arrays = _read_episode(root, entries_by_id[source_episode])
        if not isinstance(source_step, int) or not 0 <= source_step < len(source_arrays["timestamp"]):
            raise ValueError(f"Invalid source step for {source_episode}: {source_step}")
        source_state = source_arrays["simulator/integration_state"][source_step]
        source_physics = source_metadata["initial_snapshot"]["physics"]
        branch_rows = []
        for record in records:
            metadata, arrays, outcome = record
            initial = arrays["simulator/integration_state"][0]
            same_state = (np.array_equal(initial, source_state)
                          and np.array_equal(metadata["initial_snapshot"]["integration"], source_state))
            same_physics = (metadata["initial_snapshot"]["physics"] == source_physics
                            and metadata.get("physics") == source_physics)
            actions = arrays["action/normalized"]
            action_hash = hashlib.sha256(str(actions.shape).encode() + actions.dtype.str.encode() + actions.tobytes()).hexdigest()
            branch_rows.append({"episode_id": metadata["episode_id"], "branch_index": metadata["branch"]["branch_index"],
                "transitions": outcome["transitions"], "effect_dx_dy_dyaw": outcome["total_effect_dx_dy_dyaw"],
                "action_sequence_sha256": action_hash, "initial_state_matches_source": same_state,
                "physics_matches_source": same_physics, "invalid": outcome["invalid"],
                "endpoints_finite": outcome["endpoints_finite"], "no_contact": outcome["no_contact"],
                "basic_plausibility_pass": not outcome["invalid"] and outcome["endpoints_finite"]})
        pairs = []
        for first, second in combinations(branch_rows, 2):
            first_effect = np.array([np.nan if value is None else value for value in first["effect_dx_dy_dyaw"]])
            second_effect = np.array([np.nan if value is None else value for value in second["effect_dx_dy_dyaw"]])
            finite = bool(np.isfinite(first_effect).all() and np.isfinite(second_effect).all())
            translation = float(np.linalg.norm(first_effect[:2] - second_effect[:2])) if finite else None
            yaw = float(abs((first_effect[2] - second_effect[2] + np.pi) % (2 * np.pi) - np.pi)) if finite else None
            distinct_actions = first["action_sequence_sha256"] != second["action_sequence_sha256"]
            equal_horizon = first["transitions"] == second["transitions"]
            comparable = (finite and equal_horizon and distinct_actions
                          and all(row["initial_state_matches_source"] and row["physics_matches_source"]
                                  and row["basic_plausibility_pass"] for row in (first, second)))
            changed = bool(translation > tolerance or yaw > tolerance) if comparable else None
            meaningful = bool(translation > limits["nontrivial_translation_m"] or yaw > limits["nontrivial_rotation_rad"]) if comparable else None
            pairs.append({"episodes": [first["episode_id"], second["episode_id"]],
                          "actions_distinct": distinct_actions, "equal_horizon": equal_horizon,
                          "comparable": comparable, "translation_effect_distance_m": translation,
                          "wrapped_yaw_effect_distance_rad": yaw,
                          "observed_changed_response": changed, "nontrivial_response_difference": meaningful})
        eligible = any(pair["comparable"] for pair in pairs)
        responsive = any(pair["observed_changed_response"] is True for pair in pairs)
        eligible_groups += int(eligible)
        responsive_groups += int(responsive)
        changed_pairs += sum(pair["observed_changed_response"] is True for pair in pairs)
        meaningful_pairs += sum(pair["nontrivial_response_difference"] is True for pair in pairs)
        groups.append({"source_episode": source_episode, "source_step": source_step,
                       "counterfactual_group_id": source_metadata.get("counterfactual_group_id"),
                       "branches": branch_rows, "pairs": pairs,
                       "initial_states_exact": all(row["initial_state_matches_source"] for row in branch_rows),
                       "physics_exact": all(row["physics_matches_source"] for row in branch_rows),
                       "distinct_action_sequence_count": len({row["action_sequence_sha256"] for row in branch_rows}),
                       "eligible_for_response_comparison": eligible, "responsive": responsive})
    return {"group_count": len(groups), "eligible_group_count": eligible_groups,
            "responsive_group_count": responsive_groups,
            "responsive_group_fraction_of_eligible": responsive_groups / eligible_groups if eligible_groups else None,
            "observed_changed_response_pairs": changed_pairs, "nontrivial_response_difference_pairs": meaningful_pairs,
            "change_tolerance_translation_m": tolerance, "change_tolerance_yaw_rad": tolerance,
            "groups": groups,
            "interpretation": "Pairs compare equal-length branches with distinct applied action sequences and exact source state/physics. Equal effects, including no-contact branches, are legitimate; there is no all-branches-distinct gate.",
            "plausibility_scope": "Basic checks only: finite endpoints and no recorded invalid state, nonfinite raw values, or invalid forces. This does not establish scientific feasibility, causal generalization, or real-world plausibility."}


def audit_dataset(path):
    root = Path(path).resolve()
    manifest_path = root / "manifest.json"
    manifest_hash = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "collected":
        raise ValueError("Audit requires a completed dataset with manifest status collected")
    config = yaml.safe_load((root / "environment/config.yaml").read_text())
    limits = config["validation"]
    for key in ("nontrivial_translation_m", "nontrivial_rotation_rad", "replay_atol"):
        if not np.isfinite(limits[key]) or limits[key] <= 0:
            raise ValueError(f"Invalid frozen threshold: {key}")
    entries = manifest["episodes"]
    entries_by_id = {entry["episode_id"]: entry for entry in entries}
    if len(entries_by_id) != len(entries):
        raise ValueError("Duplicate manifest episode IDs")
    totals, raw_counts = Counter(), Counter()
    by_split_collector = {}
    raw_by_array = defaultdict(Counter)
    branches = defaultdict(list)
    outcomes = []
    shards = defaultdict(list)
    for entry in entries:
        shards[entry["shard"]].append(entry)
    for shard, shard_entries in sorted(shards.items()):
        shard_path = Path(shard)
        if shard_path.is_absolute() or ".." in shard_path.parts or shard_path.parent != Path("shards"):
            raise ValueError(f"Invalid shard path: {shard}")
        with h5py.File(root / shard, "r") as handle:
            for entry in shard_entries:
                metadata, arrays = _read_group(handle[f"episodes/{entry['episode_id']}"])
                outcome, per_array = _episode_outcome(entry, metadata, arrays, limits)
                outcomes.append(outcome)
                key = (entry["split"], entry["collection_mode"])
                if key not in by_split_collector:
                    by_split_collector[key] = {"split": key[0], "collector": key[1], "termination_reasons": Counter()}
                row = by_split_collector[key]
                counts = {"episodes": 1, "transitions": outcome["transitions"],
                          "failures": int(outcome["failure"]), "invalid_episodes": int(outcome["invalid"]),
                          "invalid_state_episodes": int(outcome["invalid_state"]),
                          "invalid_force_records": outcome["invalid_force_records"],
                          "no_contact_episodes": int(outcome["no_contact"]),
                          "near_zero_motion_total_episodes": int(outcome["near_zero_motion_total"] is True),
                          "unknown_total_motion_episodes": int(outcome["near_zero_motion_total"] is None),
                          "contact_establishments": outcome["contact_establishments"],
                          "contact_losses": outcome["contact_losses"],
                          "window_10_count": outcome["window_10"]["count"],
                          "window_10_near_zero_count": outcome["window_10"]["near_zero_count"],
                          "window_10_nonfinite_count": outcome["window_10"]["nonfinite_count"]}
                totals.update(counts)
                for name, count in counts.items():
                    row[name] = row.get(name, 0) + count
                row["termination_reasons"][str(outcome["termination_reason"])] += 1
                raw_counts.update(outcome["raw_float_values"])
                for name, counts in per_array.items():
                    raw_by_array[name].update(counts)
                branch = metadata.get("branch")
                if branch:
                    branches[(branch["source_episode"], branch["source_step"])].append((metadata, arrays, outcome))
    summary = {
        "audit_schema_version": "1.0", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {"raw_collection_code_commit": manifest.get("code_commit"),
                       "raw_manifest_sha256": manifest_hash, "frozen_config_sha256": _sha256(root / "environment/config.yaml"),
                       "analysis_tool_sha256": _sha256(__file__), **_git_provenance()},
        "thresholds": {key: limits[key] for key in ("nontrivial_translation_m", "nontrivial_rotation_rad", "replay_atol")},
        "definitions": {
            "near_zero": "translation <= frozen nontrivial_translation_m AND absolute wrapped yaw <= frozen nontrivial_rotation_rad; total means endpoint effect, not path length",
            "window_10": "All within-episode 10-control-step windows; fractions exclude nonfinite windows, counted separately",
            "failure": "Recorded termination/invalid_state, invalid forces, nonfinite raw values, or a termination reason outside time_limit/branch_horizon/budget_exhausted; no-contact and near-zero motion alone are not failures",
            "contact_changes": "Changes from initial snapshot flag through interval_any; no artificial loss is appended at episode end",
            "invalid": "Recorded termination/invalid_state OR at least one nonfinite raw floating value OR invalid contact-force flag",
        },
        "totals": dict(totals), "by_split_collector": [by_split_collector[key] for key in sorted(by_split_collector)],
        "raw_float_values": dict(raw_counts), "raw_float_values_by_array": dict(raw_by_array),
        "counterfactuals": _branch_summary(root, entries_by_id, branches, limits),
        "scope": "Post-collection descriptive audit. Raw shards, manifest, statistics, and validation_report are not modified. No new acceptance gate is introduced.",
    }
    # Publish each file atomically; the summary hashes its associated outcomes so
    # an interrupted two-file update is detectable without a non-atomic pointer.
    temporary = []
    try:
        fd, outcomes_temp = tempfile.mkstemp(prefix=".outcomes-", suffix=".jsonl", dir=root)
        temporary.append(outcomes_temp)
        with os.fdopen(fd, "w") as target:
            for outcome in outcomes:
                target.write(json.dumps(outcome, allow_nan=False, sort_keys=True) + "\n")
            target.flush()
            os.fsync(target.fileno())
        summary["outcomes_sha256"] = _sha256(outcomes_temp)
        fd, summary_temp = tempfile.mkstemp(prefix=".audit-summary-", suffix=".json", dir=root)
        temporary.append(summary_temp)
        with os.fdopen(fd, "w") as target:
            json.dump(summary, target, indent=2, allow_nan=False, sort_keys=True)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        if _sha256(manifest_path) != manifest_hash:
            raise RuntimeError("Manifest changed during audit; refusing to publish")
        os.replace(outcomes_temp, root / "outcomes.jsonl")
        os.replace(summary_temp, root / "audit_summary.json")
        directory_fd = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        for temporary_path in temporary:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    summary = audit_dataset(args.dataset)
    print(json.dumps({"totals": summary["totals"],
                      "responsive_groups": summary["counterfactuals"]["responsive_group_count"],
                      "eligible_branch_groups": summary["counterfactuals"]["eligible_group_count"],
                      "outputs": [str(args.dataset / "outcomes.jsonl"), str(args.dataset / "audit_summary.json")]}, indent=2))


if __name__ == "__main__":
    main()
