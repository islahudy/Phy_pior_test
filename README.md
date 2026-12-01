# Physical Prior — Task-Free Interaction and Transfer

研究目标：先通过无 task 仿真交互学习物理先验，再检验它能否改善少示范下游任务。当前采用独立 forward / inverse MLP，状态和动作／目标变化直接 concat；尚未完成共享 encoder 的对照实验。

## 当前实验状态（2026-12-01）

已完成数据采集、P0–P3、迁移后续对照和两轮深度实验。**当前结果支持扩大数据量能改善分布内动作重建的泛化，但尚未支持无 task 预训练带来稳定的下游任务收益。**

- 汇报：[深度 × 数据规模 HTML 报告](docs/depth-scaling-report.html)，单文件离线打开，包含五场景真实数据回放、完整网络输入输出、交互曲线及 CSV／SVG 导出；在 GitHub 中可下载后用浏览器打开。
- 分析：[最新综合报告](docs/physical-prior-summary-2026-12-01.md)，覆盖全部已完成实验的结论与局限。
- 证据：[270 组结果 CSV](docs/tables/depth_scaling_20261201.csv)、[逐次进展](docs/progress.md)、[模型与接口说明](docs/models.md)。

| 实验 | 完成情况 | 主要结果与复现入口 |
|---|---|---|
| P0/P1 | 独立 concat pilot 与参照完成 | forward 利用动作信息，单步 inverse 效果误差优于零动作；[结果](docs/results.md)／[复现](docs/reproduce.md) |
| P2 H10 | 9 次训练及接口评估完成 | D5 分布内效果成功率 94.23% ± 0.71%，专家运动接触 35.52% ± 1.39%；[结果](docs/p2-results.md)／[复现](docs/p2-reproduce.md) |
| 原 P3 | 9/9 训练完成 | 直接 BC、冻结 inverse、从零联合训练的历史参照；[复现](docs/p3-reproduce.md) |
| P3 匹配后续对照 | 18/18 作业完成 | 预训练联合微调 71.3% vs 从零 76.3%；forward 辅助未显示稳定收益；[复现](docs/transfer-followup-reproduce.md) |
| 原 inverse 容量实验 | 54/54 训练完成 | 加入当前状态明显降低动作误差，继续加宽收益有限；[复现](docs/inverse-capacity-reproduce.md) |
| 旧深度 × 场景实验 | 5/5 数据集、90/90 训练完成 | 3 层能充分拟合 1K 数据，按训练误差选模存在明显过拟合；[历史分析](docs/physical-prior-summary-2026-11-30.md)／[复现](docs/depth-complexity-reproduce.md) |
| 新深度 × 数据规模实验 | 5/5 数据集、270/270 训练及 test 完成 | 1K→8K→64K 稳定改善泛化，64K 下继续加深收益趋缓；[报告](docs/depth-scaling-report.html)／[复现](docs/depth-scaling-reproduce.md) |

最新实验在五个场景分别训练 inverse：`[当前状态, 十步世界端点变化] → MLP → 十步动作`。宽度固定 256，隐藏层数 1/2/3/4/6/8，三个种子；训练规模为嵌套的 1,024／8,192／65,536，每场景固定 validation 4,096、test 8,192。按 validation 早停、恢复最佳模型，全部模型冻结后统一评估 test。90/90 个固定场景／深度／种子比较均随数据扩量降低 test NMSE；固定 4 层时，1K→64K 误差下降 7.85%–28.01%，64K 下 4→8 层最多改善约 0.57%。

NMSE 衡量记录动作的重建误差，不是任务成功率。五场景独立训练，当前评估是同分布新 episode 泛化；S4 的物体仍主要在桌面运动，不能据此声称跨机器人迁移或充分的空间操作能力。旧 1K 实验按训练误差选模，须与新实验分开解释。

下一步建议先对照“端点变化”和“完整十步状态变化轨迹”的输入信息，并把预测动作送入 simulator 评估实际效果；再以匹配任务数据、交互预算和可训练模块的对照检验迁移。当前 test 已查看，后续模型调整需新的确认评估集。以上为建议，尚未启动新实验。

## 环境与原始交互数据

基础数据按 [DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md) 采集：三关节平面臂、圆形指尖、严格 x/y/yaw 矩形物体，20 Hz 控制、2 ms 物理步长。该 100k 数据与后续五场景深度实验的新数据分别保存，不能混用。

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

## 代码与结果位置

- `src/physical_prior/`、`scripts/`：基础环境、采集和 P0–P3 模型／训练／评估。
- `experiments/{inverse_capacity,transfer_followup,depth_complexity,depth_scaling}/`：对应后续独立实验及队列。
- `tools/build_depth_scaling_report.py`、`tools/depth_scaling_report.html`：汇报构建器和模板；重建命令见[说明](docs/depth-scaling-reproduce.md#重新构建汇报-html)。
- `docs/`：已保存的报告、图表、CSV 与复现说明，阅读主要结果不依赖本地运行目录。
- `runs/physical_v2/`：本地原始数据、检查点、完整日志与审计证据，不纳入 Git。现有正式 root 已完成；复现实验需新的输出目录，不能覆盖或重新注册已有队列。

进展与实际运行记录见 [docs/progress.md](docs/progress.md)。
物理模型与近似见 [docs/environment.md](docs/environment.md)。
实验背景见 [PHYSICAL_PRIOR_EXPERIMENT.md](PHYSICAL_PRIOR_EXPERIMENT.md) 和 [V2 原始计划](PHYSICAL_PRIOR_EXPERIMENT_V2.md)；实际执行变体及当前结果以各实验协议和最新综合报告为准。
