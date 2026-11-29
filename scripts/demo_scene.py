"""Generate a synchronized visual/state replay of a scripted physical push."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from physical_prior.env import PlanarPushEnv, wrap_angle


def collect():
    env = PlanarPushEnv()
    obs, info = env.reset(seed=7, options={"object_pose": [0.15, 0.0, 0.0],
                         "fingertip_xy": [0.075, 0.012], "mass_kg": 0.15, "friction": 0.35})
    frames, integration = [], []

    def record(action, phase):
        frames.append({"index": len(frames), "phase": phase, "state": info["state"],
                       "observation": obs.tolist(), "action_previous": action,
                       "contact_during_step": info["contact_during_step"],
                       "arm_xy": [env.data.body("upper_arm").xpos[:2].tolist(),
                                  env.data.body("forearm").xpos[:2].tolist(),
                                  env.data.body("wrist_link").xpos[:2].tolist(),
                                  info["state"]["fingertip_position"]]})
        integration.append(env.save_state()["integration"])

    record(None, "Initial state")
    for step in range(100):
        if step < 60:
            velocity, phase = np.array([0.025, 0.0]), "Approach / off-center push"
        elif step < 90:
            velocity, phase = np.array([-0.035, -0.02]), "Withdraw fingertip"
        else:
            velocity, phase = np.zeros(2), "Hold / settle"
        jac = env.fingertip_jacobian()
        joint_velocity = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(2), velocity)
        action = np.clip(joint_velocity / env.max_joint_speed, -1, 1)
        obs, _, terminated, truncated, info = env.step(action)
        record(action.tolist(), phase)
        if terminated or (truncated and step != 99):
            raise RuntimeError(f"Demo ended unexpectedly at step {step}: {info}")
    env.close()
    return frames, np.asarray(integration), info["physics"]


def block_corners(pose):
    x, y, yaw = pose
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.array([[-0.04, -0.025], [0.04, -0.025], [0.04, 0.025], [-0.04, 0.025]]) @ rotation.T + [x, y]


def draw_scene(ax, frame, trail):
    ax.clear()
    ax.set_facecolor("#f1f5f9")
    ax.set(xlim=(-0.37, 0.30), ylim=(-0.23, 0.30), xlabel="World x (m)", ylabel="World y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)
    arm = np.array(frame["arm_xy"])
    ax.plot(*arm[:2].T, color="#2563a6", lw=11, solid_capstyle="round")
    ax.plot(*arm[1:3].T, color="#36a3c9", lw=9, solid_capstyle="round")
    ax.plot(*arm[2:].T, color="#4ab7bf", lw=7, solid_capstyle="round")
    ax.scatter(*arm[:3].T, color="#17334e", s=[180, 65, 45], zorder=4)
    if len(trail):
        ax.plot(trail[:, 0], trail[:, 1], color="#c3871d", lw=1.5, alpha=0.6)
    s = frame["state"]
    ax.add_patch(Polygon(block_corners(s["object_pose"]), facecolor="#f4b942", edgecolor="#9c6416", lw=1.5, zorder=4))
    x, y, yaw = s["object_pose"]
    ax.arrow(x, y, 0.025 * np.cos(yaw), 0.025 * np.sin(yaw), width=0.0015, head_width=0.009, color="#77471a", zorder=5)
    ax.add_patch(Circle(s["fingertip_position"], 0.015, facecolor="#e35448", edgecolor="#8c2a25", zorder=6))
    if s["contact"]:
        ax.add_patch(Circle(s["fingertip_position"], 0.021, fill=False, edgecolor="#0aa77f", lw=2.5, zorder=7))
    ax.set_title(f't = {s["time_s"]:.2f} s  |  {frame["phase"]}', loc="left", fontsize=11)


def state_text(frame):
    s = frame["state"]
    return "\n".join([
        "SIMULATOR STATE  /  world frame", "",
        f'time            {s["time_s"]:8.3f} s',
        'q (rad)     ' + ' '.join(f'{v:8.4f}' for v in s['joint_position']),
        'dq (rad/s)  ' + ' '.join(f'{v:8.4f}' for v in s['joint_velocity']), "",
        f'tip xy (m)      {s["fingertip_position"][0]:8.4f}  {s["fingertip_position"][1]:8.4f}',
        f'tip v (m/s)     {s["fingertip_velocity"][0]:8.4f}  {s["fingertip_velocity"][1]:8.4f}', "",
        f'object xy (m)   {s["object_pose"][0]:8.4f}  {s["object_pose"][1]:8.4f}',
        f'yaw (rad / deg) {s["object_pose"][2]:8.4f}  {np.degrees(s["object_pose"][2]):8.2f}',
        f'object v (m/s)  {s["object_velocity"][0]:8.4f}  {s["object_velocity"][1]:8.4f}',
        f'yaw rate        {s["object_velocity"][2]:8.4f} rad/s', "",
        f'contact         {str(s["contact"]):>8}',
        f'action prev     {np.round(frame["action_previous"], 4) if frame["action_previous"] is not None else "none"}',
        "", "CPU MuJoCo physics / 20 Hz control",
        "Scripted diagnostic; no trained policy",
    ])


def make_visuals(frames, output):
    poses = np.array([f["state"]["object_pose"] for f in frames])
    fig, (scene, state_ax) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.patch.set_facecolor("#fbfcfe")
    state_ax.axis("off")
    text = state_ax.text(0.02, 0.94, "", va="top", family="monospace", fontsize=10)
    fig.suptitle("PHYSICAL PRIOR  /  Planar pushing scene", x=0.06, ha="left", weight="bold", fontsize=16)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.84, wspace=0.18)

    def update(index):
        draw_scene(scene, frames[index], poses[:index + 1, :2])
        text.set_text(state_text(frames[index]))
        return text,

    contact_indices = [i for i, f in enumerate(frames) if f["state"]["contact"]]
    selected = contact_indices[len(contact_indices) // 2]
    update(selected)
    fig.savefig(output / "scene_state.png", dpi=150)
    animation = FuncAnimation(fig, update, frames=range(0, len(frames), 2), interval=100, blit=False)
    animation.save(output / "scene.gif", writer=PillowWriter(fps=10), dpi=90)
    plt.close(fig)

    times = np.array([f["state"]["time_s"] for f in frames])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(times, (poses[:, 0] - poses[0, 0]) * 100, label="dx")
    axes[0].plot(times, (poses[:, 1] - poses[0, 1]) * 100, label="dy")
    axes[0].set(ylabel="Displacement (cm)")
    axes[0].legend()
    axes[1].plot(times, np.degrees(poses[:, 2]), color="#bf7c17")
    axes[1].set(ylabel="Yaw (deg)")
    axes[2].step(times, [int(f["state"]["contact"]) for f in frames], where="post", color="#099b77")
    axes[2].set(xlabel="Time (s)", ylabel="Finger contact", yticks=[0, 1])
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "state_traces.png", dpi=150)
    plt.close(fig)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "scene_demo_3r")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames, integration, physics = collect()
    poses = np.array([f["state"]["object_pose"] for f in frames])
    displacement = poses[-1, :2] - poses[0, :2]
    assert any(f["state"]["contact"] for f in frames)
    assert np.linalg.norm(displacement) > 0.015
    assert abs(wrap_angle(poses[-1, 2] - poses[0, 2])) > 0.03
    selected = make_visuals(frames, args.output)
    sources = [ROOT / "src/physical_prior/env.py", ROOT / "src/physical_prior/planar_push.xml", Path(__file__)]
    payload = {"description": "Actual MuJoCo simulation; scripted diagnostic, not learned control",
               "physics": physics, "timestep_s": 0.002, "control_dt_s": 0.05,
               "observation_names": PlanarPushEnv.observation_names,
               "state_units": {"position": "m", "velocity": "m/s", "angle": "rad", "angular_velocity": "rad/s"},
               "seed": 7, "selected_frame": selected, "frames": frames,
               "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    serialized = json.dumps(payload, indent=2)
    (args.output / "states.json").write_text(serialized + "\n")
    (args.output / "sample_state.json").write_text(json.dumps(frames[selected], indent=2) + "\n")
    np.savez_compressed(args.output / "trajectory.npz", integration_state=integration,
                        observations=np.array([f["observation"] for f in frames]),
                        actions=np.array([f["action_previous"] for f in frames[1:]]))
    template = (ROOT / "scripts/replay_template.html").read_text()
    (args.output / "replay.html").write_text(template.replace("__REPLAY_DATA__", serialized))
    summary = {"frames": len(frames), "duration_s": frames[-1]["state"]["time_s"],
               "displacement_m": displacement.tolist(), "yaw_change_deg": float(np.degrees(wrap_angle(poses[-1, 2] - poses[0, 2]))),
               "contact_frames": sum(f["state"]["contact"] for f in frames), "selected_frame": selected,
               "physics": physics}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Replay: {args.output / 'replay.html'}")


if __name__ == "__main__":
    main()
