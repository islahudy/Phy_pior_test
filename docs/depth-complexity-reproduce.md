# 深度与物理场景复杂度：运行说明

**当前状态（2026-12-01）：** 5/5 数据集和 90/90 次训练已完成，结果见[历史汇总](physical-prior-summary-2026-11-30.md)。本轮是固定 1K 数据、按最低训练误差选模的小样本拟合实验；后续采用 validation 早停、1K/8K/64K 嵌套数据和独立 test 的 270 组实验也已完成，见[最新报告](physical-prior-summary-2026-12-01.md)及[复现说明](depth-scaling-reproduce.md)。两轮选模协议不同，不能混为一谈。下述启动命令为原运行记录，复现需新的 root。

[实验协议](superpowers/specs/2026-11-30-depth-complexity.md)；[实现计划](superpowers/plans/2026-11-30-depth-complexity.md)。

独立实验代码在 `experiments/depth_complexity`；无需更改原始P0–P3数据或代码。
CPU采集使用项目 `.venv`；GPU拟合使用已有 `/data1/xxxiang/uv_envs/physical-prior-p2/bin/python`。

## 启动（每个root仅一次）

```sh
.venv/bin/python -m experiments.depth_complexity.queue --root runs/physical_v2/depth_complexity
```

需要宿主机GPU可见的运行环境。命令注册后派生独立监督进程，返回PID。
先最多2个CPU采集作业，完成全部五组数据及回放检查、等待现有P3后续队列完成后，再最多2个GPU拟合作业。
显卡必须无占用超过256MiB的其他compute进程、利用率<=10%、空闲显存>=4GiB；允许现有仿真服务的184MiB轻量上下文。
同类新队列共享GPU锁；无空闲卡自动等待。旧P3后续队列失败时保持等待并在状态中保留原因，不修改旧队列。
失败停止分发，保留日志，不覆盖输出或隐式恢复。运行期间不要修改该包、原始环境XML或实验协议。

## 观察进度

- `runs/physical_v2/depth_complexity/status.json`：五个数据集和90个拟合的状态、PID、GPU、退出码。
- `supervisor.log`：启动/结束事件；`S0.log` 等：采集计数；`S0_d1_s0.log` 等：训练进度。
- `data/S*/manifest.json`：样本数、接受率、接触配额、空间运动、回放误差、文件hash。
- 数据包含逐子步最小连杆净空诊断；3D使用肘部在桌面上方的构型，reset与控制采用独立随机子流。
- `S*_d*_s*/metrics.jsonl`：完整训练和验证误差；`summary.json`：选中及末步模型三split结果。
- `best_fit.pt`：最低完整训练NMSE模型；`last.pt`：最后一步，不能当验证选优模型解读。

## 最终产物

全部90个配置成功并通过身份检查后，自动生成 `aggregate/`：

- `depth_train.png/svg`：主图，训练归一化预测误差对隐藏层数，颜色对应五个场景。
- `depth_validation.png/svg`、`depth_test.png/svg`：相同选模规则的泛化曲线。
- `learning_curves.png/svg`：seed0各场景/深度的完整训练轨迹。
- `runs.csv`、`summary.json`、`report.md`：原始数值、三种子均值/标准差、参数量及收敛提示。

固定宽度256；隐藏层1/2/3/4/6/8；每组1024训练、256验证、512测试独立episode窗口。
动作方差归一化只用训练集；不同深度共用同一数据与同种子采样序列。
这是小样本拟合实验，不是任务成功率或可迁移性验证。S4是真实空间运动，但同时改变了平面约束与支撑接触物理。

## 验证

```sh
.venv/bin/python -m pytest tests/test_depth_complexity_data.py tests/test_depth_complexity_training.py tests/test_depth_complexity_queue.py -q
.venv/bin/python -m pytest -q
```
