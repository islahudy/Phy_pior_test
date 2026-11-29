# Physical Prior Pilot

实验设计见 [PHYSICAL_PRIOR_EXPERIMENT.md](PHYSICAL_PRIOR_EXPERIMENT.md)。
已完成基础软件环境和两关节平面推物场景，可回放实际仿真轨迹和逐帧 state。

```bash
.venv/bin/python scripts/demo_scene.py
.venv/bin/python -m pytest -q
```

打开 `runs/scene_demo/replay.html` 可播放、暂停、拖动时间轴查看同步状态。
动画见 `runs/scene_demo/scene.gif`，完整数据见 `runs/scene_demo/states.json`。
接口、单位与 observation 索引见 [docs/scene.md](docs/scene.md)。

```bash
cd /home/xxxiang/Project/phy_pior
UV_CACHE_DIR=.cache/uv uv sync --locked
.venv/bin/python scripts/smoke_environment.py
```

已有 Python 3.12.9；若 uv 未找到，可在同步命令后指定
`--python /data1/xxxiang/miniconda3/bin/python3`。
交互使用：`source .venv/bin/activate`。

基础验证结果默认写入 `runs/environment_smoke/`，包含 JSON 报告、NPZ 轨迹、
PNG 轨迹图和 PPO 检查点。这只是 256 步依赖验证，不是预训练结果。

实验数据路径配置见 [configs/paths.yaml](configs/paths.yaml)，根目录为
`/nas/users/xxxiang/data/physical_prior`。首阶段数据通过仿真生成，无需外部数据集。
冒烟脚本可通过 `--output` 指定其他输出目录。

更多说明见 [docs/environment.md](docs/environment.md)、
[docs/progress.md](docs/progress.md) 和 [docs/references.md](docs/references.md)。
