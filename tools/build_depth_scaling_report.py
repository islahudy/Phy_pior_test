"""Build the standalone depth/data-scale presentation from frozen run artifacts."""

import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/phy-prior-report-mpl")

import mujoco
import numpy as np

from experiments.depth_complexity.environment import ComplexityEnv
from experiments.depth_scaling.evaluation import validate_test, verify_selection


SCENES = {
    "S0": ("平面 2R · 圆盘", "2 个可控关节，保留原机械链几何；固定腕关节。", "#3276b8"),
    "S1": ("平面 3R · 圆盘", "增加一个可控腕关节；物体仍在平面内运动。", "#c77a2d"),
    "S2": ("平面 3R · 方块", "圆盘改为长方体，考察形状和接触几何变化。", "#4d9165"),
    "S3": ("平面 3R · 双方块", "增加第二个物体，包含物体之间的接触与联动。", "#c05a62"),
    "S4": ("空间 3R · 方块", "yaw / pitch / pitch 机械臂，自由物体仍主要在桌面运动。", "#8565ad"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schema(group, action_dim, state_dim, input_dim):
    """Source-order field definitions, with half-open indices for the final input."""
    spatial = group == "S4"
    dim = 3 if spatial else 2
    fields = []
    offset = 0

    def add(part, name, size, unit, definition):
        nonlocal offset
        fields.append(dict(part=part, name=name, dim=size, unit=unit, definition=definition,
                           start=offset, end=offset + size))
        offset += size

    joints = "shoulder, elbow" + (", wrist" if action_dim == 3 else "")
    add("state", "q · 关节位置", action_dim, "rad", f"顺序：{joints}；不对角度做 sin/cos 编码。")
    add("state", "q̇ · 关节速度", action_dim, "rad/s", f"实际关节速度，顺序同 q：{joints}。")
    axes = "x, y, z" if spatial else "x, y"
    add("state", "pᵉ · 末端位置", dim, "m", f"tip site 在世界坐标系中的 {axes}。")
    add("state", "vᵉ · 末端线速度", dim, "m/s", f"tip site 的世界坐标线速度 {axes}。")
    for obj in range(2 if group == "S3" else 1):
        label = f"物体 {obj + 1}"
        add("state", f"{label} · 位置", dim, "m", f"物体 body 原点在世界坐标系中的 {axes}。")
        if spatial:
            add("state", f"{label} · 姿态", 6, "无量纲", "旋转矩阵前两列，按行展平：[R00, R01, R10, R11, R20, R21]；不是欧拉角。")
        else:
            add("state", f"{label} · 姿态", 2, "无量纲", "[sin(yaw), cos(yaw)] = [R10, R00]，避免角度边界跳变。")
        add("state", f"{label} · 线速度", dim, "m/s", f"MuJoCo body 的世界坐标线速度 {axes}。")
        add("state", f"{label} · 角速度", 3 if spatial else 1, "rad/s", "世界坐标 [ωx, ωy, ωz]。" if spatial else "世界坐标 z 轴角速度 ωz。")
        add("state", f"{label} · 指尖接触", 1, "0 / 1", "当前快照指尖是否接触该物体；不是整个十步窗口的接触统计。")
    if group == "S3":
        add("state", "物体之间接触", 1, "0 / 1", "当前快照两个物体之间是否存在接触。")
    assert offset == state_dim
    for obj in range(2 if group == "S3" else 1):
        add("effect", f"物体 {obj + 1} · Δp", dim, "m", f"p(t+10) − p(t)，世界坐标 {axes}。")
        add("effect", f"物体 {obj + 1} · Δ旋转", 3 if spatial else 1, "rad",
            "相对旋转 R(t+10) R(t)ᵀ 的最短轴角旋转向量，世界坐标表达。" if spatial else "相对旋转的 atan2 角度，包裹到 [−π, π]。")
    add("effect", "末端 · Δpᵉ", dim, "m", f"pᵉ(t+10) − pᵉ(t)，世界坐标 {axes}；不含末端旋转目标。")
    assert offset == input_dim
    return fields


def scene_payload(root, group):
    path = root / "data" / group
    meta = json.loads((path / "manifest.json").read_text())
    shard = meta["splits"]["train"]["shards"][0]
    assert digest(path / shard["path"]) == shard["sha256"]
    with np.load(path / shard["path"], allow_pickle=False) as archive:
        stratum = 2 if group == "S3" else 1
        candidates = np.flatnonzero(archive["strata"] == stratum)
        motion = archive["motion"][candidates].max(axis=1)
        index = int(candidates[np.argsort(motion, kind="stable")[len(candidates) // 2]])
        sample = {key: archive[key][index].copy() for key in archive.files}
    env = ComplexityEnv(group)
    assert env.xml == (path / "model.xml").read_text()
    env.restore(sample["initial"])
    start_world = env.world()
    names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(env.model.ngeom)]
    ids = [i for i, name in enumerate(names) if name != "table"]
    geometry = [dict(name=names[i], kind=int(env.model.geom_type[i]),
                     size=env.model.geom_size[i].tolist(), color=env.model.geom_rgba[i].tolist()) for i in ids]
    frames = []
    replay = []
    for step in range(11):
        obs = env.observation()
        replay.append(obs)
        frames.append(dict(
            positions=env.data.geom_xpos[ids].tolist(),
            rotations=env.data.geom_xmat[ids].tolist(),
            objects=env.data.xpos[env.bodies].tolist(),
            eef=env.data.site_xpos[env.tip].tolist(),
            q=env.data.qpos[env.qids].tolist(),
            dq=env.data.qvel[env.dids].tolist(),
            contacts=env.contacts()[0].tolist(),
            action=sample["actions"][step].tolist() if step < 10 else None,
        ))
        if step < 10:
            outcome = env.step(sample["actions"][step])
            assert outcome["valid"], (group, step)
    error = float(np.max(np.abs(np.stack(replay) - sample["states"])))
    effect_error = float(np.max(np.abs(env.effect(start_world, env.world()) - sample["effect"])))
    assert error <= 1e-9 and effect_error <= 1e-9, (group, error, effect_error)
    assert np.array_equal(sample["inputs"], np.r_[sample["states"][0], sample["effect"]])
    title, description, color = SCENES[group]
    return dict(
        id=group, title=title, description=description, color=color,
        stateDim=meta["state_dim"], inputDim=meta["input_dim"], actionDim=meta["action_dim"],
        effectDim=meta["input_dim"] - meta["state_dim"],
        fields=schema(group, meta["action_dim"], meta["state_dim"], meta["input_dim"]),
        geometry=geometry, frames=frames, inputs=sample["inputs"].tolist(), effect=sample["effect"].tolist(),
        motionMm=(sample["motion"] * 1000).tolist(), episodeId=str(sample["episode_ids"]),
        shard=shard["path"], windowIndex=index, stratum=stratum, replayMaxError=error,
        effectReplayMaxError=effect_error, sourceHash=shard["sha256"],
    )


def build(root, output):
    root = root.resolve()
    status = json.loads((root / "status.json").read_text())
    summary = json.loads((root / "aggregate" / "summary.json").read_text())
    selected = verify_selection(root)
    assert status["state"] == "complete" and summary["complete"] and selected["profile"] == "formal"
    assert len(status["jobs"]) == len(status["tests"]) == len(summary["runs"]) == 270
    assert len(summary["groups"]) == 90
    assert summary["selection_hash"] == digest(root / "selection_manifest.json")
    assert all(j["state"] == "complete" for k in ("jobs", "tests") for j in status[k].values())
    assert max(j["finished_at"] for j in status["jobs"].values()) <= selected["created_at"]
    assert selected["created_at"] <= min(j["started_at"] for j in status["tests"].values())
    rows = {(r["group"], r["train_count"], r["depth"], r["seed"]): r for r in summary["runs"]}
    strata = []
    for name, entry in selected["models"].items():
        test = validate_test(root, name, entry)
        assert digest(root / name / "test" / "summary.json") == status["tests"][name]["summary_hash"]
        config = test["config"]
        row = rows[tuple(config[k] for k in ("group", "train_count", "depth", "seed"))]
        assert row["test_nmse"] == test["test"]["nmse"] and test["test"]["count"] == 8192
        train = json.loads((root / name / "training_summary.json").read_text())
        assert row["train_nmse"] == train["best"]["train"]["nmse"]
        assert row["validation_nmse"] == train["best"]["validation"]["nmse"]
        if config["train_count"] == 65536 and config["depth"] == 4:
            strata.append(dict(scene=config["group"], seed=config["seed"], strata=test["test"]["strata"]))
    for group in summary["groups"]:
        members = [rows[(group["group"], group["train_count"], group["depth"], k)] for k in range(3)]
        for metric in ("train_nmse", "validation_nmse", "test_nmse"):
            values = [r[metric] for r in members]
            assert np.isclose(np.mean(values), group[metric]["mean"], rtol=1e-12)
            assert np.isclose(np.std(values, ddof=1), group[metric]["sd"], rtol=1e-12)
    scenes = [scene_payload(root, name) for name in SCENES]
    payload = dict(scenes=scenes, summary=summary["groups"], runs=summary["runs"], strata=strata,
                   csv=(root / "aggregate" / "runs.csv").read_bytes().decode("utf-8"),
                   source=dict(root="runs/physical_v2/depth_scaling", selectionHash=summary["selection_hash"],
                               summaryHash=digest(root / "aggregate" / "summary.json"),
                               completed=datetime.fromtimestamp(status["finished_at"], ZoneInfo("Asia/Shanghai")).isoformat(),
                               sourceHashes=selected["source_hashes"]))
    template = Path(__file__).with_name("depth_scaling_report.html").read_text()
    document = template.replace("__REPORT_DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"))
    for token, filename in [("__DEPTH_FIGURE__", "depth_test_nmse.png"), ("__SCALE_FIGURE__", "data_scale_test.png")]:
        uri = "data:image/png;base64," + base64.b64encode((root / "aggregate" / filename).read_bytes()).decode()
        document = document.replace(token, uri)
    assert "__REPORT_DATA__" not in document and "__DEPTH_FIGURE__" not in document
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document)
    audit = dict(output=str(output), htmlHash=digest(output), bytes=output.stat().st_size,
                 runs=270, groups=90, selectionHash=summary["selection_hash"],
                 scenes=[{k:s[k] for k in ("id", "inputDim", "stateDim", "effectDim", "actionDim", "episodeId", "windowIndex", "replayMaxError", "effectReplayMaxError")} for s in scenes])
    audit_root = ROOT / "runs" / "physical_v2" / "depth_scaling_report"
    audit_root.mkdir(parents=True, exist_ok=True)
    (audit_root / "build_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/physical_v2/depth_scaling")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/depth-scaling-report.html")
    args = parser.parse_args()
    build(args.root, args.output)
