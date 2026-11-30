# Depth × data scale with validation early stopping

用户选择：每场景训练样本量1,024 / 8,192 / 65,536；保留五个场景，改为validation早停和全新test最终评价。
原depth_complexity源码、数据和结果全部保留，新实现位于experiments/depth_scaling。

## 目标

比较同一物理场景下，训练数据规模和MLP隐藏层数怎样影响独立test动作NMSE。
S0–S4、输入[s_t,Δw_H10]、输出10×动作维、宽256、SiLU/tanh保持原样。
隐藏层1/2/3/4/6/8，训练种子0/1/2，共5×3×6×3=270次训练。
只改变数据规模与选模／停止协议，不同时改学习率、正则化、网络结构和探索分布。

## 数据

每组新采集65,536个训练窗口、4,096个validation窗口、8,192个test窗口，总计389,120窗口。
每窗口独立reset，3步warmup后保存10步动作与11帧状态；采样复用已经校验的物理环境及控制方式。
使用全新namespace 20261201，并编码group/split/attempt；与上一轮episode ID及seed空间分离。
reset与control仍使用独立SeedSequence子流。按4窗口块交错stratum，使1K⊂8K⊂64K严格嵌套且各档配额一致。
各split50%非接触、50%物体移动接触；S3其中25%总窗口为双物体同时移动并接触。
每1,024窗口一个不可覆盖NPZ shard；保留完整积分状态、实际动作、物理轨迹、有效性、接触和最小净空诊断。
每shard抽首尾两个窗口做完整精确回放，阈值1e-9；采集失败显式记录，不静默丢失分层。
每组固定validation/test，三档数据量、全部深度、种子共用；同种子同N的网络使用相同抽样随机流。
同一场景所有N的输入和动作归一化均仅用共同的前1,024个训练样本计算并固定。
这样小数据模型不借用额外样本的标签统计，所有规模的NMSE分母保持相同；另报动作MSE与rad/s RMSE。
不将已查看的旧test并入新的训练／确认测试集。S4仍是空间机器人桌面操作，数据规模本身不扩展物理覆盖类型。

## 训练、停止、测试

AdamW lr3e-4、weight_decay0、batch256、gradient_clip1；每N的评估间隔max(100,ceil(N/256))更新。
最多max(20,000,200×ceil(N/256))更新，即1K/8K最多20k、64K最多51,200；记录实际曝光／时间／停止原因。
完整validation NMSE每次评估；连续10次未比最近有效改善基准至少降低1e-4且已训练>=1,000更新，则停止。
始终保存实际最低validation NMSE的best_validation.pt；微小新低可保存，但不无限重置patience。
停止后恢复best_validation；保存末步模型及完整train/validation曲线。达到预算上限时明确标记，不声称收敛。
训练过程不读取test数组、不计算test误差，不用test决定停止／深度／数据量。
全部270次训练完成并审核后，先写不可覆盖的selection_manifest.json冻结每个已选模型和训练摘要的hash。
此后统一评估固定8,192 test窗口；每run仅评估其validation选出的模型，保存逐窗口/分层误差。
主图为test NMSE vs隐藏层数，按数据量分3个面板、颜色区分场景；另画test NMSE vs数据量以及train/val曲线。
误差带为三训练seed的SD，同一固定数据集上的波动，不冒充多次数据采集置信区间。

## 执行与审计

源文件／配置／数据manifest／shard／normalizer／选中检查点／最终结果均有hash。
最多4个单线程CPU采集worker、2个GPU训练或评估worker。沿用空闲GPU策略与共享文件锁：util<=10%、free>=4GiB、无>256MiB其他compute进程。
既有depth_complexity与P3后续队列完成后才分发GPU；本轮CPU采集不依赖它们。当前两者均complete。
队列失败停止新分发，保留已运行任务，不覆盖root、不隐式resume或改动旧实验。
最终test使用前冻结整个实验；看完test后的新调参须另立确认评估，不反复追逐这一test。

## 解释边界

增大数据不保证自动解决端点效果到十步动作的多解；小训练误差不是物理效果成功率。
不同N允许不同的实际更新量，主比较是同一早停规则下的泛化，不是等计算量比赛；报告实际成本。
只评估当前探索分布内的新episode；跨机器人、跨几何或新任务迁移仍需单独实验。
