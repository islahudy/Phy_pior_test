"""Validate the dependency stack, not the proposed planar pushing task."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import gymnasium as gym
import matplotlib
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/environment_smoke"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.set_num_threads(1)
    env = gym.make("Pusher-v5")
    check_env(env.unwrapped, warn=True)
    rng = np.random.default_rng(42)
    actions = rng.uniform(env.action_space.low, env.action_space.high, (64, 7)).astype(np.float32)

    def rollout():
        initial, _ = env.reset(seed=42)
        observations = [initial.copy()]
        positions, contacts = [], []
        for action in actions:
            assert env.action_space.contains(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            assert not terminated and not truncated
            observations.append(obs.copy())
            positions.append(env.unwrapped.data.body("object").xpos.copy())
            contacts.append(int(env.unwrapped.data.ncon))
        return np.array(observations), np.array(positions), contacts

    observations, positions, contacts = rollout()
    repeated, _, _ = rollout()
    np.testing.assert_array_equal(observations, repeated)

    base = env.unwrapped
    state_kind = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(base.model, state_kind))
    mujoco.mj_getState(base.model, base.data, state, state_kind)
    expected = base.step(actions[0])[0].copy()
    mujoco.mj_setState(base.model, base.data, state, state_kind)
    mujoco.mj_forward(base.model, base.data)
    actual = base.step(actions[0])[0]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    model = PPO(
        "MlpPolicy", env, seed=42, device="cpu", n_steps=64,
        batch_size=32, n_epochs=2, policy_kwargs={"net_arch": [128, 128]},
        verbose=0,
    )
    before = [parameter.detach().clone() for parameter in model.policy.parameters()]
    model.learn(total_timesteps=256)
    assert model.num_timesteps == 256
    assert any(not torch.equal(old, new) for old, new in zip(before, model.policy.parameters()))
    assert all(torch.isfinite(parameter).all() for parameter in model.policy.parameters())
    loss = float(model.logger.name_to_value["train/loss"])
    assert np.isfinite(loss)
    model.save(args.output / "ppo_smoke")
    restored = PPO.load(args.output / "ppo_smoke", device="cpu")
    observation, _ = env.reset(seed=43)
    action, _ = model.predict(observation, deterministic=True)
    loaded_action, _ = restored.predict(observation, deterministic=True)
    np.testing.assert_array_equal(action, loaded_action)
    assert env.action_space.contains(action)
    env.close()

    np.savez_compressed(args.output / "rollout.npz", observations=observations,
                        actions=actions, object_positions=positions, contacts=contacts)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(positions[:, 0], positions[:, 1], ".-")
    axes[0].set(xlabel="Object x (m)", ylabel="Object y (m)", title="Random rollout: Pusher-v5")
    axes[1].plot(observations[:, :7])
    axes[1].set(xlabel="Control step", ylabel="Joint angle (rad)", title="Arm trajectory")
    fig.tight_layout()
    fig.savefig(args.output / "trajectory.png", dpi=150)
    plt.close(fig)
    report = {
        "scope": "dependency smoke only; not the experimental scene or Gate A",
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ["mujoco", "gymnasium", "torch", "stable-baselines3", "numpy"]},
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu", "seed": 42, "environment": "Pusher-v5",
        "deterministic_rollout": True, "state_restoration": True,
        "ppo_transitions": model.num_timesteps, "ppo_final_loss": loss,
        "checkpoint_roundtrip": True, "maximum_contacts": max(contacts),
        "seconds": time.perf_counter() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
