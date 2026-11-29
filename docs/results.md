# P0/P1 direct-independent pilot — measured results

这是P1阶段的历史报告；后续H10、GPU训练和任务接口诊断见 [P2结果](p2-results.md)。

运行日期：2026-11-29。训练源码 `67f5018`（六个正式run均为clean）；评估源码 `fc2f7c6`。结果仅来自validation，未做test模型评估、下游任务训练或在线改进。

用户批准的变体为两个独立direct-concat MLP，无共享encoder：Forward 21→256×3→18（141,842参数），Inverse 23→256×3→3（138,499参数）。不输入动作的参照仅训练同容量Forward，分配但不使用Inverse。

## 数据与实现验证

- 原始100k数据未修改；H=1 train/val/test为80,780/8,780/10,440；H=10为72,149/7,925/9,279。没有新增H=1排除。
- P0复用已有原始验证与24段回放记录，新增状态装配、动作尺度、terminal边界、lineage/seed/reset/trajectory划分检查。冻结索引及normalizer与重算完全一致，记录在 `runs/physical_v2/p0_review_verification.json`。
- 完整测试97 passed；2条既有Gym observation无界警告。独立审查发现的checkpoint用途/基线匹配、off-grid续训、来源身份和派生产物校验问题均经失败回归测试后修复。
- 256样本、2k步开发overfit：Forward训练子集loss 2.753801→0.004882；Inverse MSE 0.033185→0.00002845。这是dirty开发源码的工程诊断，不计入正式泛化结果。

## 训练与checkpoint

每个正式run最多20k更新、batch256，处理5.12M采样窗口（含重复），CPU单Torch线程。seed0/1/2；Forward和Inverse分别按完整validation loss选择checkpoint。下表时间是训练循环实测wall time，排除启动/数据准备；并行执行，不能简单相加当作端到端等待时间。

| Run | Forward选中step | Inverse选中step | 循环秒数 |
|---|---:|---:|---:|
| seed0 | 17000 | 17000 | 148.63 |
| seed1 | 14000 | 18500 | 147.73 |
| seed2 | 19500 | 14000 | 165.33 |
| agnostic_seed0 | 10000 | — | 96.99 |
| agnostic_seed1 | 9500 | — | 87.27 |
| agnostic_seed2 | 12500 | — | 87.65 |

## Forward：接触窗口的自回归预测

以下为三个训练seed的均值±样本标准差，不是置信区间。多步预测输入记录的动作序列，递推预测状态，不注入未来真实状态；窗口重叠，不能当作独立试验。H=1接触窗口3,809个，H=10为4,351个，H=20为4,321个。

| Horizon | 方法 | 物体位置RMSE（mm） | yaw MAE（度） | 标准化物体效果RMSE |
|---|---|---:|---:|---:|
| 1 | model | 0.262 ± 0.002 | 0.136 ± 0.001 | 0.585 ± 0.004 |
| 1 | action_agnostic | 0.307 ± 0.002 | 0.153 ± 0.001 | 0.672 ± 0.005 |
| 1 | persistence | 0.783 ± 0.000 | 0.385 ± 0.000 | 1.583 ± 0.000 |
| 1 | action_shuffled | 0.633 ± 0.007 | 0.243 ± 0.007 | 1.202 ± 0.014 |
| 5 | model | 1.081 ± 0.010 | 0.700 ± 0.027 | 0.541 ± 0.014 |
| 5 | action_agnostic | 1.569 ± 0.049 | 0.994 ± 0.017 | 0.724 ± 0.012 |
| 5 | persistence | 3.603 ± 0.000 | 1.772 ± 0.000 | 1.479 ± 0.000 |
| 5 | action_shuffled | 3.276 ± 0.005 | 1.610 ± 0.042 | 1.345 ± 0.017 |
| 10 | model | 2.321 ± 0.040 | 1.699 ± 0.078 | 0.607 ± 0.011 |
| 10 | action_agnostic | 3.732 ± 0.192 | 2.696 ± 0.049 | 0.883 ± 0.022 |
| 10 | persistence | 6.823 ± 0.000 | 3.336 ± 0.000 | 1.394 ± 0.000 |
| 10 | action_shuffled | 6.332 ± 0.017 | 3.399 ± 0.020 | 1.331 ± 0.009 |
| 20 | model | 5.283 ± 0.072 | 4.042 ± 0.076 | 0.688 ± 0.001 |
| 20 | action_agnostic | 9.116 ± 0.492 | 6.720 ± 0.259 | 1.070 ± 0.027 |
| 20 | persistence | 12.991 ± 0.000 | 6.494 ± 0.000 | 1.310 ± 0.000 |
| 20 | action_shuffled | 12.224 ± 0.025 | 6.969 ± 0.129 | 1.293 ± 0.015 |

模型在这些验证指标上优于不输入动作参照；打乱动作后误差上升，支持模型利用动作信息。尚未完成P2的同初态多动作仿真干预，不能据此宣布完整G1通过。

## Inverse：单步效果oracle仿真执行

三seed使用完全相同的200个验证窗口：100接触＋100非接触，来自79个来源组；接触子集53组。每种方法单独恢复相同snapshot和物理参数。目标来自未来实际效果，属于oracle诊断，不是部署或任务成功率。

| 接触子集方法 | 物体位置RMSE（mm） | yaw MAE（度） | EEF位置RMSE（mm） | 5D标准化效果RMSE |
|---|---:|---:|---:|---:|
| inverse | 0.289 ± 0.042 | 0.149 ± 0.020 | 0.398 ± 0.017 | 0.532 ± 0.102 |
| zero | 0.667 ± 0.000 | 0.364 ± 0.000 | 1.619 ± 0.000 | 1.089 ± 0.000 |
| replay | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

物体5mm/yaw5度/EEF10mm联合容差下：Inverse总体成功率100%，零动作95%；仅接触子集二者均100%。因此不能用该成功率宣称学会控制，连续误差才显示差异。movement-qualified子集78窗口/49来源组（物体>1mm或yaw>1度或EEF>2mm），Inverse成功率100%、零动作87.18%；该子集仍包含以末端运动为主的样本。

原动作回放位置/EEF误差在当前float32 observation记录精度下为零，yaw MAE约0.000002度。所有仿真窗口仍需按原始精度理解，不能宣称数值完全无误差。实际预测动作、状态、效果及失败样本保存在逐窗口JSONL和transitions.npz中。

## 结论与边界

P0/P1实现和pilot完成。结果支持：当前数据足以训练利用动作信息的前向预测器，以及优于零动作的单步效果条件逆模型。未验证H=10逆控制、长时程组合、完整G1–G3、task迁移、OOD或真实世界泛化。下一阶段应按P2检验动作块和接口，而非直接扩展下游扫参。

## 产物

- [聚合指标JSON](../runs/physical_v2/aggregate/summary.json)
- [训练与对照图PNG](../runs/physical_v2/aggregate/pilot.png) / [SVG](../runs/physical_v2/aggregate/pilot.svg)
- [seed0最大位置误差样本](../runs/physical_v2/aggregate/failure_effects.png)
- [复现命令](reproduce.md)、[网络接口](models.md)、[评估协议](experiments.md)

全部模型、优化器状态、配置和原始逐窗口指标保存在 `runs/physical_v2/`（git忽略）；文档和代码已纳入版本控制。
