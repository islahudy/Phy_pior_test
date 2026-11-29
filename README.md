# Physical Prior — Task-Free Interaction Data

当前按 [DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md) 收集物理交互数据：
三关节平面臂、圆形指尖、严格 x/y/yaw 矩形物体，20 Hz 控制、2 ms 物理步长。
本阶段只收集数据，不训练模型。

```bash
UV_CACHE_DIR=.cache/uv uv sync --locked
.venv/bin/python -m pytest -q
.venv/bin/python scripts/smoke_env.py --config configs/collection.yaml
.venv/bin/python scripts/demo_scene.py
```

三关节场景回放：`runs/scene_demo_3r/replay.html`；动画：`runs/scene_demo_3r/scene.gif`。
历史两关节演示保留在 `runs/scene_demo/`，不与新数据混用。

采集、校验、回放、绘图命令及 HDF5 字段见 [docs/data.md](docs/data.md)。
先约 1k transitions 烟测，通过接触、覆盖和回放门槛后，使用同源码/配置收集 100k。
大于 1k 的采集命令必须提供通过验证的 `--smoke-dataset`；输出目录不得已经存在。

数据根目录：`/nas/users/xxxiang/data/physical_prior/datasets/`。
已完成并验证的 100k 数据集：`physical_interaction_v1_20261129/`。
实测数据规模、覆盖、回放与失败样本统计见 [运行报告](docs/data-run-report.md)。
进展与实际运行记录见 [docs/progress.md](docs/progress.md)。
物理模型与近似见 [docs/environment.md](docs/environment.md)。
实验背景见 [PHYSICAL_PRIOR_EXPERIMENT.md](PHYSICAL_PRIOR_EXPERIMENT.md)。
