# Physical Prior — Task-Free Interaction Data

当前按 [DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md) 收集物理交互数据：
三关节平面臂、圆形指尖、严格 x/y/yaw 矩形物体，20 Hz 控制、2 ms 物理步长。
数据采集及 V2 的 P0＋P1＋P2 独立 direct-concat pilot 已完成。
P2 三种子均通过 G1/G2，G3 的专家运动接触效果未通过；简单脚本目标反馈成功率89%，尚未训练下游任务头。
见 [P2结果](docs/p2-results.md)、[P2协议](docs/p2-protocol.md)、[P2复现](docs/p2-reproduce.md) 和 [模型说明](docs/models.md)。
历史 [P1结果](docs/results.md) 与 [P1复现](docs/reproduce.md) 保留。
P3 三组少示范迁移实现与运行方案见 [P3协议](docs/p3-protocol.md) 和 [复现/监控](docs/p3-reproduce.md)。
新增后续 [inverse宽度/深度与动作重建误差实验计划](docs/inverse-capacity-plan.md)，独立于P3队列。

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
介绍数据和逐条检查请看 [数据说明与可视化指南](docs/dataset-guide.md)：包含 state 字段、随机化、动作/状态/接触的时间对齐及数据局限。

```bash
# 默认读取已完成的 100k 数据集；浏览器打开 http://127.0.0.1:8765
.venv/bin/python tools/view_dataset.py serve --port 8765
# 导出真实轨迹；若有同源分支也会打包，可离线打开或分享
.venv/bin/python tools/view_dataset.py export --episode ep_000200 --output runs/dataset_preview/ep_000200.html
```

工具只读原始数据。远程服务器需转发 8765 端口；也可下载导出的 HTML 在本机打开。
进展与实际运行记录见 [docs/progress.md](docs/progress.md)。
物理模型与近似见 [docs/environment.md](docs/environment.md)。
实验背景见 [PHYSICAL_PRIOR_EXPERIMENT.md](PHYSICAL_PRIOR_EXPERIMENT.md)。
