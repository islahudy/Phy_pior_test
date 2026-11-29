# Reproduce P2

Run from `/home/xxxiang/Project/phy_pior`. The original dataset and P0 artifacts are reused and verified on every run; no new training interactions or task labels are introduced. Use a fresh output directory for each command.

## Environment

CPU simulation/evaluation: existing `.venv/bin/python` (Torch2.9.1+cpu,MuJoCo3.3.7,numpy2.2.6,h5py3.15.1).

Actual GPU training interpreter: `/data1/xxxiang/uv_envs/physical-prior-p2/bin/python`, Torch2.7.1+cu128. Its site-packages contains read-only links to existing CUDA packages and a `.pth` reference to unchanged CPU dependencies. The complete package-source map is `runs/physical_v2/p2/gpu_environment.json`; parent environments were not modified. This overlay depends on those local environments remaining present. A portable fresh environment can install the same numerical dependencies and CUDA Torch version:

```bash
uv venv --python 3.12 /data1/xxxiang/uv_envs/physical-prior-p2-portable
uv pip install --python /data1/xxxiang/uv_envs/physical-prior-p2-portable/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python /data1/xxxiang/uv_envs/physical-prior-p2-portable/bin/python numpy==2.2.6 mujoco==3.3.7 gymnasium==1.2.2 h5py==3.15.1 pyyaml==6.0.3 matplotlib==3.10.7 pytest==8.4.2
```

Validate hardware with `nvidia-smi`; explicitly bind an idle physical GPU with `CUDA_VISIBLE_DEVICES`. Inside that process the bound GPU is `cuda:0`. No silent CPU fallback. GPU access requires execution outside this host's sandbox.

## Training

For each seed0/1/2, run all three commands with the same GPU interpreter:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python scripts/train_physical.py --config configs/physical_p2.yaml --seed 0 --effect-dim 5 --output runs/physical_v2/p2/d5_seed0
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python scripts/train_physical.py --config configs/physical_p2.yaml --seed 0 --effect-dim 3 --output runs/physical_v2/p2/d3_seed0
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python scripts/train_physical.py --config configs/physical_p2.yaml --seed 0 --action-agnostic --output runs/physical_v2/p2/agnostic_seed0
```

Configuration fixes20ksteps,batch256,H10,D5(default). D3/D5 both train independentF+I; agnostic trains onlyF. `--device cpu` explicitly selects CPU when desired. Resume with `--resume path/to/last.pt --output NEW_DIRECTORY`; config must match apart from a nondecreasing `--max-steps`, and extensions must start at a scheduled validation boundary. Exact resume assumes same software/hardware setup.

## Expert bank and simulator evaluation

Freeze the scripted expert before building the independent bank. Seed700000 is development-only; seed900000 is the formal bank. Keep all100 episodes including failures.

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/physical_expert.py build --dataset /nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129 --output runs/physical_v2/p2/expert_bank --count 100 --seed 900000
OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate_dynamics.py --checkpoint runs/physical_v2/p2/d5_seed0/best_forward.pt --action-agnostic runs/physical_v2/p2/agnostic_seed0/best_forward.pt --output runs/physical_v2/p2/dynamics_seed0
OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate_physical_p2.py interventions --checkpoint runs/physical_v2/p2/d5_seed0/best_forward.pt --action-agnostic runs/physical_v2/p2/agnostic_seed0/best_forward.pt --output runs/physical_v2/p2/interventions_seed0
OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate_physical_p2.py chunks --checkpoint runs/physical_v2/p2/d5_seed0/best_inverse.pt --output runs/physical_v2/p2/chunks_d5_seed0
OMP_NUM_THREADS=1 .venv/bin/python scripts/physical_expert.py evaluate --checkpoint runs/physical_v2/p2/d5_seed0/best_inverse.pt --bank runs/physical_v2/p2/expert_bank --output runs/physical_v2/p2/expert_d5_seed0
```

Repeat chunk/expert evaluation forD3 and allthree seeds; dynamics/intervention use the matchedD5forward references. Evaluation seed0 and identical indices across variants make simulator trials paired. All evaluations retain complete action/state traces, source groups, and JSON metrics. Hashes prevent mixing banks or controllers.

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/aggregate_physical_p2.py --root runs/physical_v2/p2 --output runs/physical_v2/p2/aggregate
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 /data1/xxxiang/uv_envs/physical-prior-p2/bin/python -m pytest tests/test_physical_training.py tests/test_physical_p2_model.py -q
```

`aggregate/summary.json` is the gate record; `pilot.png` compares physical execution errors; `rollouts.png` shows continuous reference-command diagnostics. Three training seeds report sample standard deviation, not confidence intervals or independent-window significance. Test split remains untouched.

## Exploratory current-state goal feedback

This separate diagnostic uses the frozen D5 controller, current state and numeric goal only. The scripted high-level policy includes an explicit zero-action stop. It does not change G1–G3 or claim learned task transfer. Run once per training seed without tuning the scripted configuration on its outcomes:

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/physical_expert.py feedback --checkpoint runs/physical_v2/p2/d5_seed0/best_inverse.pt --bank runs/physical_v2/p2/expert_bank --output runs/physical_v2/p2/feedback_seed0
```

Repeat for seeds1/2. Each directory contains `summary.json` and complete `trajectories.npz`. The additional plotting recipe used for this run is retained as `runs/physical_v2/p2/plot_feedback.py`; invoking it after all three feedback evaluations creates `aggregate/feedback_summary.json`, `feedback.png` and `feedback_rollouts.png`. It is a run artifact alongside the checkpoints, not part of the primary gate aggregator.
