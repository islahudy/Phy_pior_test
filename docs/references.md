# Dependency provenance

Installed from package distributions; no upstream source was copied.
Release tag commits were resolved using the GitHub commits API during setup.

The planar pushing MJCF, Gymnasium wrapper, and state replay visualization are
original project code. MuJoCo supplies all simulated dynamics/contact responses.
The demonstration's Cartesian velocity-to-joint-velocity conversion uses a
small damped Jacobian solve, not a copied expert/planner or learned controller.

| Package | Release tag | Upstream commit | License |
|---|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 3.3.7 | `f1d45bd5422c74beddfb0d1deb590a02583d21de` | Apache-2.0 |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | v1.2.2 | `a923da5d4415a1aa5195d99341069da5e16deed7` | MIT |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | v2.7.1 | `8da3e5eadeda14c63f42c62dbbe7dbb00c2fd458` | MIT |
| [PyTorch](https://github.com/pytorch/pytorch) | v2.9.1 | `d38164a545b4a4e4e0cf73ce67173f70574890b6` | BSD-3-Clause; bundled components have their own notices |
| [h5py](https://github.com/h5py/h5py) | 3.15.1 | `fad034c16f595cb24f4393bbd0dcd23c53bc9a33` | BSD-3-Clause |

Exact installed distributions and hashes are recorded in `uv.lock`.
Upstream release commits identify references; wheel contents are identified by the lockfile hashes.

Official documentation consulted:

- [MuJoCo Python installation](https://mujoco.readthedocs.io/en/stable/python.html)
- [MuJoCo contact/constraint computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- [MuJoCo contactForce and state API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html)
- [Stable-Baselines3 installation](https://stable-baselines3.readthedocs.io/en/master/guide/install.html)
- [Gymnasium Pusher](https://gymnasium.farama.org/environments/mujoco/pusher/)

Dependency compatibility was checked against the pinned releases' PyPI metadata;
moving documentation may describe newer releases.
