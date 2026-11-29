"""Independent post-collection reports preserve all frozen/raw artifacts."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import h5py
import pytest

from physical_prior.collection import collect_dataset


TOOL_PATH = Path(__file__).parents[1] / "tools/audit_dataset.py"


def audit(path):
    spec = importlib.util.spec_from_file_location("audit_dataset", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.audit_dataset(path)


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    output = tmp_path_factory.mktemp("audit-source") / "dataset"
    collect_dataset("configs/collection.yaml", output, 400, require_clean=False)
    return output


@pytest.fixture
def dataset(collected, tmp_path):
    output = tmp_path / "dataset"
    shutil.copytree(collected, output)
    return output


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_audit_counts_branches_and_preserves_raw(dataset):
    for name in ("statistics.json", "validation_report.json"):
        (dataset / name).write_text('{"unchanged": true}\n')
    before = {str(path.relative_to(dataset)): digest(path) for path in dataset.rglob("*") if path.is_file()}
    summary = audit(dataset)
    assert summary["totals"]["transitions"] == 400
    assert sum(row["transitions"] for row in summary["by_split_collector"]) == 400
    assert summary["raw_float_values"]["nan"] == 0
    assert summary["raw_float_values"]["positive_infinity"] == 0
    assert summary["raw_float_values"]["negative_infinity"] == 0
    outcomes = [json.loads(line) for line in (dataset / "outcomes.jsonl").read_text().splitlines()]
    assert len(outcomes) == summary["totals"]["episodes"]
    assert all("near_zero_motion_total" in row and "window_10" in row for row in outcomes)
    branch_report = summary["counterfactuals"]
    assert branch_report["group_count"] == 1
    assert len(branch_report["groups"][0]["branches"]) == 3
    assert branch_report["groups"][0]["initial_states_exact"]
    assert branch_report["groups"][0]["physics_exact"]
    assert len(branch_report["groups"][0]["pairs"]) == 3
    assert branch_report["groups"][0]["distinct_action_sequence_count"] >= 2
    assert summary["provenance"]["raw_collection_code_commit"] == "development-uncommitted"
    assert summary["provenance"]["analysis_tool_sha256"] == digest(TOOL_PATH)
    assert summary["outcomes_sha256"] == digest(dataset / "outcomes.jsonl")
    for name, original in before.items():
        assert digest(dataset / name) == original


def test_nonfinite_arrays_are_counted_without_nonstandard_json(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    entry = manifest["episodes"][0]
    with h5py.File(dataset / entry["shard"], "r+") as handle:
        group = handle[f"episodes/{entry['episode_id']}"]
        group["world/object_pos"][0, 0] = float("nan")
        group["robot/joint_vel"][1, 0] = float("inf")
        group["simulator/integration_state"][1, 0] = -float("inf")
    summary = audit(dataset)
    assert summary["raw_float_values"]["nan"] == 1
    assert summary["raw_float_values"]["positive_infinity"] == 1
    assert summary["raw_float_values"]["negative_infinity"] == 1
    assert summary["totals"]["invalid_episodes"] == 1
    row = next(json.loads(line) for line in (dataset / "outcomes.jsonl").read_text().splitlines()
               if json.loads(line)["episode_id"] == entry["episode_id"])
    assert row["invalid"]
    assert row["near_zero_motion_total"] is None
    json.loads((dataset / "audit_summary.json").read_text(), parse_constant=lambda token: pytest.fail(token))


def test_branch_snapshot_corruption_is_reported(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    for entry in manifest["episodes"]:
        with h5py.File(dataset / entry["shard"], "r+") as handle:
            group = handle[f"episodes/{entry['episode_id']}"]
            metadata = json.loads(group.attrs["metadata"])
            if metadata.get("branch"):
                group["simulator/integration_state"][0, 1] += 0.01
                break
    summary = audit(dataset)
    group = summary["counterfactuals"]["groups"][0]
    assert not group["initial_states_exact"]
    assert any(not branch["initial_state_matches_source"] for branch in group["branches"])


def test_equal_observed_branch_effects_are_descriptive_not_a_failure_gate(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    for entry in manifest["episodes"]:
        with h5py.File(dataset / entry["shard"], "r+") as handle:
            group = handle[f"episodes/{entry['episode_id']}"]
            if json.loads(group.attrs["metadata"]).get("branch"):
                # Deliberately equalize only the audited endpoint effects. This
                # tests the descriptive statistic, not simulation plausibility.
                for key in ("world/object_pos", "world/object_yaw"):
                    group[key][-1] = group[key][0]
    summary = audit(dataset)
    pairs = summary["counterfactuals"]
    assert pairs["eligible_group_count"] == 1
    assert pairs["responsive_group_count"] == 0
    assert pairs["responsive_group_fraction_of_eligible"] == 0
    assert pairs["observed_changed_response_pairs"] == 0
    assert "passed" not in summary


def test_audit_rejects_in_progress_collection_without_outputs(dataset):
    path = dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["status"] = "collecting"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="completed dataset"):
        audit(dataset)
    assert not (dataset / "outcomes.jsonl").exists()
    assert not (dataset / "audit_summary.json").exists()
