# 深度 × 数据规模：验证集早停与独立测试

用户已选择1K/8K/64K嵌套训练规模。参见[协议](superpowers/specs/2026-11-30-depth-scaling.md)与[计划](superpowers/plans/2026-11-30-depth-scaling.md)。

正式实验已于北京时间 **2026-11-30 21:51:36** 完成，5/5数据集、270/270训练及270/270最终test全部完成。结果分析见[2026-12-01综合报告](physical-prior-summary-2026-12-01.md)，逐组数值见[CSV快照](tables/depth_scaling_20261201.csv)。下述正式root已存在，不能再次注册；复现实验须指定新的输出root。

用于汇报的[离线 HTML 报告](depth-scaling-report.html)已内嵌五场景回放、网络字段定义、270组结果和图表。可直接用浏览器打开，支持打印／保存PDF、CSV和当前曲线SVG下载。只需分发这个HTML文件，无需附带`runs/`或运行服务器。

新包 `experiments/depth_scaling` 复用冻结的物理环境和MLP，不修改原小数据实验。
每场景新采集65,536训练、4,096validation、8,192test窗口；五组共389,120个独立窗口。
数据按每1,024窗口分片，训练前缀严格嵌套且接触配额相同。三档共用前1K的归一化统计量，NMSE分母不随N改变。

## 执行

```sh
MPLCONFIGDIR=/tmp/phy-prior-mpl .venv/bin/python -m experiments.depth_scaling.queue --root runs/physical_v2/depth_scaling
```

每个root仅注册一次，返回后台监督PID。最多4个单线程CPU采集worker、2个空闲GPU worker。
GPU绑定使用查询到的物理UUID，共享锁沿用显卡index；某张卡锁被占用时继续检查其他空闲卡。
采集后运行270次训练（5场景×3数据量×6深度×3种子）；每次按完整validation NMSE保存最优模型。
连续10次评估未达到1e-4的有效改善且训练至少1,000步则早停；1K/8K最多20k更新，64K最多51,200更新。
早停后恢复validation最优模型；只有全部270次训练通过审计后，才冻结 `selection_manifest.json` 并统一开启test。
不在训练中读取test数组或按test误差停止，也不根据test选择深度/数据规模。

## 进度与产物

- `status.json`：data_jobs、jobs、tests三个阶段的PID、GPU、状态、退出码。
- `data/S*/collection_progress.json`：分片采集计数、接受率；`manifest.json`：新seed、完整回放、配额和hash。
- `train_S*_n*_d*_s*.log`：train/validation误差和patience；`training_summary.json`：实际更新数、停止原因、best_step。
- `selection_manifest.json` / `selection_release.json`：全部选定模型冻结证据。
- `S*_n*_d*_s*/test/summary.json`：最终test指标；`per_window.npz`：每个独立窗口的误差和episode ID。
- `aggregate/depth_test_nmse.png/svg`：主图，按数据规模分面、场景分色的test误差—层数曲线。
- `aggregate/data_scale_test.png/svg`：test误差—数据量曲线；另有train/validation曲线、runs.csv、summary.json、report.md。

运行期间不要修改新包、其冻结依赖或协议。失败停止新分发，保留日志，不覆盖root或自动重试。
现有GPU锁与旧队列完成检查保持有效；无空闲GPU时自动等待。
需要从可访问NVIDIA驱动且允许后台进程持续运行的主机环境启动；受限命令沙箱不保证后台进程存活。

## 验证用短流程

```sh
.venv/bin/python -m experiments.depth_scaling.queue --smoke --root /tmp/depth-scaling-smoke-unique
.venv/bin/python -m pytest tests/test_depth_scaling_data.py tests/test_depth_scaling_training.py tests/test_depth_scaling_execution.py -q
```

smoke仅S0、8/16/32样本、两种深度、一个seed、2次更新、CPU，共6次训练，完整经过冻结→test→汇总。
产物显式标注smoke，不能混入正式曲线。正式实验独立使用新root、270个配置与足量数据。

三seed误差带仅表示固定数据上的训练波动。更大N的实际训练量不同，报告会保留更新数、曝光和耗时，不宣称等计算预算。
S4的物体仍主要是桌面运动；增加样本数不等同于新增空间抬升、翻转或跨任务覆盖。

## 重新构建汇报 HTML

在正式运行产物仍存在、冻结源码未变的工作区执行：

```sh
.venv/bin/python tools/build_depth_scaling_report.py
```

构建器读取正式结果和每场景第一个训练分片，选择接触层位移中位数窗口（S3为双物体层），恢复实际MuJoCo快照并核对全部11帧和端点变化。页面展示真实几何的三维投影，回放的是记录动作，不是模型预测或新策略评估。它不修改冻结实验源码，也不重新训练。

模板位于`tools/depth_scaling_report.html`；输出为`docs/depth-scaling-report.html`。可用`--root`和`--output`指定输入／输出；输入必须是完整正式实验。构建审计和浏览器验证产物位于`runs/physical_v2/depth_scaling_report/`。

## 本次实施与启动记录

2026-11-30已启动正式root `runs/physical_v2/depth_scaling`，后台监督PID882040。
启动83秒时S0/S1/S2各已写入1,024个训练窗口，S3采集中、S4排队；270次正式训练随后自动进行。
实时状态以 `status.json` 为准，此处为启动快照。

全项目测试201通过、1跳过；完整短流程6次训练及test全部完成；实际CUDA验证覆盖S0/S4与1/8层网络。
已修复审查发现的预算上限标记、显卡锁调度、物理GPU UUID绑定和min_delta相等边界问题。
小待办：开发完整性测试对S0/S3/S4沿用了正式namespace中的前8个test窗口，仅检查ID／完整性，不计算模型误差或用于选模；以后可改独立fixture namespace。
实施及审查细节保存在 `runs/physical_v2/depth_scaling_development/progress.md`。
