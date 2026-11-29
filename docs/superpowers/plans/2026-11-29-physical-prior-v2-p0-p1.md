# Physical Prior V2：P0＋P1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Approved amendment (2026-11-29):** 用户确认先实现两个独立direct-concat MLP，不使用共享encoder。Forward为21→256→256→256→18，Inverse为23→256→256→256→3。两网络参数不共享，分别按forward / inverse validation loss选checkpoint；旧文下方共享结构仅为原方案记录，不是本轮实现要求。第一轮命名`direct_independent`，不改写V2的B4定义。数据和验收边界不变。

**Goal:** 复用已有交互数据，实现可信的数据适配与 H=1、5D 共享前向／逆向模型，交付可恢复训练、验证集预测指标和单步仿真执行诊断。

**Architecture:** 18维当前观测经过共享128维 MLP encoder。前向头接收 encoder 特征与3维动作，预测17维连续状态增量及下一快照接触；逆向头接收特征与5维实际交互效果，预测3维动作。P0不训练模型，P1不输入下游目标、不训练 PPO、不启动下游迁移。

**Tech Stack:** 现有 Python 3.12、PyTorch 2.9.1 CPU、NumPy、h5py、MuJoCo 3.3.7、pytest；沿用项目锁定依赖。

**Spec:** [PHYSICAL_PRIOR_EXPERIMENT_V2.md](../../../PHYSICAL_PRIOR_EXPERIMENT_V2.md)。本文只具体化 P0/P1；P2–P5 保留阶段目标，届时依据 pilot 证据细化实施。

## Global Constraints

- 不重采、不改写原始 HDF5、split、采集代码或 simulator assets；派生产物写到独立的 `runs/physical_v2/` 目录。
- 主实验 `C_t` 为18维，action为实际执行的 `action/normalized`，动作范围 `[-1,1]^3`，控制间隔从 metadata 核实为0.05秒。
- 保留同源分支划分；已有干净 split 直接复用；test 不参与拟合、调参、checkpoint selection。
- 不将 integration state、质量、摩擦、future contact、奖励、task标签输入网络。未来状态只作为训练标签或明确标记的 oracle。
- 物体与末端效果均为世界坐标位移；yaw差包装到 `[-pi,pi)`；不跨 episode、reset 或中途 terminal。
- 每个run保存版本、dirty状态、配置、数据/资产/split哈希、归一化、seed、训练与验证样本数、参数量、硬件、耗时及checkpoint选择规则。
- 所有表中的训练设置和门槛是计划值；不能写成实测结果。原有有效验证只在对应数据/代码/环境变化后重跑。

## Review Focus

- 角度在 ±pi 附近跨界时，效果符号及 sin/cos 重建正确（Task 1/3）。
- 只有控制区间中发生接触时，不将 interval_any 错当作动作前 contact flag（Task 1）。
- 同源分支、末帧和异常 terminal 不产生泄漏或虚构未来状态（Task 1/2）。
- 某维训练方差接近零、重建朝向向量接近零时保持有限数值（Task 2/3）。
- 低动作误差或高宽容差成功率不被误判为有用控制；以零动作、原动作回放及分层连续误差校验（Task 5）。

## 实验路线与阶段边界

| 阶段 | 工作 | 输出与推进条件 |
|---|---|---|
| P0 | 复用验证证据；适配18维状态、1/10步窗口、5D/3D效果；冻结索引与训练归一化 | 数据审计差异报告、无泄漏索引和normalizer；适配器复现既有状态/动作 |
| P1 | H=1、5D共享F+I；小样本过拟合；单seed冒烟后0/1/2三个pilot seeds | 损失/张量/断点恢复正确；验证预测及单步oracle执行报告 |
| P2 | H=10、5D/3D；动作干预与效果执行；生成独立L1专家小库后做G3 | G1–G3及连续执行诊断；失败则限制控制器路线扩量 |
| P3 | L1、10条演示、B0/B4/B5/B6；目标归因前补B1/B2/B3 | 相同初态、演示和执行步幅下的迁移曲线 |
| P4 | 完整基线、必要匹配控制、L2/L3、数据/演示规模、至少5个确认seed | 不确定性及可复现实验结论 |
| P5 | 需要时启用D3、model-based改进与等新增交互预算PPO比较 | 单独记录在线改进，不覆盖离线结果 |

L3先采用顺序waypoint。P2前明确approach/contact/reposition的可计算定义、movement-qualified门槛和各分层样本量。3D/5D同时报告共同的物体指标，5D另报EEF及联合成功率。

## 固定的 P1 输入输出与配置

`C=[q(3),qd(3),eef_xy(2),eef_vxy(2),object_xy(2),sin_yaw,cos_yaw,object_vxy(2),object_w(1),contact(1)]`。

`z5=[dx_object,dy_object,wrapped_dyaw_object,dx_eef,dy_eef]`。

| 模块 | 网络 |
|---|---|
| Encoder | Linear(18,128) → SiLU → Linear(128,128) → SiLU → Linear(128,128) → SiLU |
| Forward | concat(h,a)=131 → 256/SiLU → 256/SiLU → 256/SiLU → Linear(256,18) |
| Inverse | concat(h,normalized_z)=133 → 256/SiLU → 256/SiLU → 256/SiLU → Linear(256,3) → tanh |

Forward最后18个数拆成17个标准化连续增量与1个contact logit。公共 `forward_step` API 返回反归一化后的17维增量以及原始logit；`reconstruct_state`在物理量空间加增量并安全归一化sin/cos对。朝向对范数小于1e-6时回退到当前朝向。推演时下一contact使用sigmoid概率，指标中的二值contact阈值为0.5。公共接口接收原始物理量，归一化封装在模型中。

状态前17维按训练状态统计标准化，contact保持0/1；动作使用已归一化的原始指令，不再拟合action scaler。连续增量和5D效果分别拟合统计量。各类scale使用 `max(train_std, configured_floor)`，初始floor为对应坐标原单位下1e-6，输出退化维度和缩放后极值供P0检查；配置与checkpoint保存全部floor、均值、scale和实际范围。

Forward loss为robot10维和object7维各自的标准化增量MSE平均，加next snapshot contact BCE；inverse loss为3维动作MSE。`L=L_robot+L_object+L_contact+L_inverse`，各项初始系数1。不得把inverse MSE解释为物理效果正确率。

AdamW(lr=3e-4, weight_decay=1e-4)，batch=256，clip_grad_norm=1.0，最多20,000 updates，每500步验证。无scheduler。自然频率、均匀eligible窗口采样。主模型以全validation的联合损失最小选择checkpoint，同值选更早步；各分项及物理单位指标同时保存，测试集不参与选择。

## 数据来源与样本

原始目录：`/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129`。

既有记录：train/val/test分别80,780 / 8,780 / 10,440 transitions；H=10窗口72,149 / 7,925 / 9,279。P0核实过滤前后数字，不把重叠窗口当独立episode。H=1若无新增排除，样本数等于transition数。

一条P1样本：`(C_t[18],a_t[3],C_next[18],z5[5],episode_id,start)`。`delta_target=C_next[:17]-C_t[:17]`；`contact_target=C_next[17]`。效果来自实际起终点，不能读缺失的desired_effect占位零值作为标签。

完整episode、元数据及高精度快照留在原数据中。训练adapter只加载训练需要的数组，快照只在独立评估时按引用读取。统计量仅从train拟合；状态统计按唯一的episode状态行，delta按eligible transition，effect按对应H的窗口计算，不因滑动窗口重叠额外重复统计状态。

## Task 1: 因果数据适配和窗口索引（P0）

**Files:** Create `src/physical_prior/learning_data.py`, `scripts/build_split_indices.py`, `tests/test_learning_data.py`; update `docs/data.md`.

**Interfaces:** `build_observations(arrays: dict) -> np.ndarray[T+1,18]`; `interaction_effect(arrays: dict,start:int,horizon:int,effect_dim:int=5) -> np.ndarray[D]`; `build_indices(dataset_root:Path,split:str,horizon:int) -> list[tuple[str,int]]`。索引记录episode_id/start；额外清单记录排除原因、raw manifest及split哈希。

- [ ] 写测试：18维顺序与env观测一致；snapshot-contact和interval-contact相反时只使用前者；±pi跨界返回短角差；H=1/10索引不跨episode/terminal；合法最后transition可用；同源分支跨split时报错。
- [ ] 运行 `.venv/bin/python -m pytest tests/test_learning_data.py -q`，先确认新增接口缺失导致失败。
- [ ] 复用现有HDF5和manifest读取方式实现adapter/index；不把所有接触事件或integration state复制到训练样本；发现大角度歧义或损坏记录时显式记录排除，不静默裁剪标签。
- [ ] 重跑上述测试；对现有dataset核实索引数量，抽样比对已有observation builder和replay证据。只对适配器/新恢复路径新增必要回放。
- [ ] 更新数据文档并提交此单元；原始数据保持只读。

## Task 2: 训练统计量与可复用数据缓存（P0）

**Files:** Extend `src/physical_prior/learning_data.py`, `scripts/build_split_indices.py`, `tests/test_learning_data.py`; create `configs/physical_p1.yaml`.

**Interfaces:** `fit_normalizers(dataset_root:Path,indices:list[tuple[str,int]],horizon:int,effect_dim:int) -> dict`（严格只接收train ID）；`PhysicalWindowDataset(root:Path,index_path:Path)`返回上一节样本及来源ID。stats字典必须含state/delta/effect的mean/scale/floor、H、D及来源哈希。

- [ ] 写测试：往val/test加入极值不会改变normalizer；非train索引输入拟合时报错；常数维有限；normalize/inverse round-trip一致；缓存raw/split/H/D哈希不符时拒绝复用。
- [ ] 运行 `.venv/bin/python -m pytest tests/test_learning_data.py -q`，确认新断言先失败。
- [ ] 实现train-only统计和训练字段缓存，保存派生产物到新run目录；H=1与H=10、3D与5D统计分别版本化。config采用上面的固定P1设置。
- [ ] 重跑测试，输出P0报告：实际数量、排除、退化维度、现有验证复用范围、待补OOD能力。当前已有划分只声明IID。
- [ ] 提交此单元。

## Task 3: 共享前向／逆向模型与损失（P1）

**Files:** Create `src/physical_prior/physical_model.py`, `tests/test_physical_model.py`, `docs/models.md`.

**Interfaces:** `PhysicalModel(normalizers:dict,horizon:int=1,effect_dim:int=5)`提供V2定义的 `encode(C)`, `forward_step(C,action)`, `reconstruct_state(C,prediction)`, `inverse_1(C,effect)`；内部损失函数 `physical_losses(model,batch)->dict[str,Tensor]` 返回robot/object/contact/inverse/total。P1配置拒绝H!=1，H=10模型留给P2。

- [ ] 写测试：batch=1/256形状；inverse输出[-1,1]；目标真值预测的连续损失为零；contact用logit BCE而非残差；安全朝向重建；两头损失都给共享encoder提供梯度；API无future/task/metadata输入。
- [ ] 运行 `.venv/bin/python -m pytest tests/test_physical_model.py -q`，确认缺失实现失败。
- [ ] 按固定架构实现模型，分别在输入/输出边界处理归一化；不加入cycle、多步训练或历史。
- [ ] 重跑测试，记录准确参数量及各模块形状；写模型文档并提交。

## Task 4: 可恢复训练与小样本检查（P1）

**Files:** Create `src/physical_prior/physical_training.py`, `scripts/train_physical.py`, `tests/test_physical_training.py`; update `configs/physical_p1.yaml`, create `docs/reproduce.md`.

**Interfaces:** `train_physical(config:dict,output_dir:Path,resume:Path|None=None)->Path`；checkpoint保存model/optimizer、全部normalizer、Python/NumPy/Torch及采样器RNG、step、config、provenance及best-val状态。返回best checkpoint路径。

- [ ] 写测试：短训练损失/梯度有限、两头和encoder权重变化；保存恢复后下一批ID和CPU单步更新一致；val不更新权重；输出目录冲突拒绝覆盖；test ID无法传入训练/选择路径。
- [ ] 运行 `.venv/bin/python -m pytest tests/test_physical_training.py -q`，确认新增功能缺失失败。
- [ ] 实现固定预算训练、独立验证、JSONL分项日志和checkpoint选择；保存实际处理window/transition数和耗时。版本化所有配置覆盖项。
- [ ] 对固定256个、包含接触与非接触的train样本做seed=0、最多2,000步overfit检查，每100步记录同批损失；这是工程诊断，不能作为泛化成绩。各项应下降且输出对输入有响应；没有显著下降则检查实现/条件歧义，不直接扩量，不承诺所有项降到零。
- [ ] 针对训练和模型运行聚焦测试，随后运行项目完整 `.venv/bin/python -m pytest -q`；记录结果，提交可复现训练代码后再跑正式pilot。
- [ ] 跑seed=0全量train pilot，检查有限数值和验证曲线后再跑1/2；不因失败直接增加模型或超出20k预算。所有结果独立保存。

## Task 5: 预测与单步执行诊断（P1交付）

**Files:** Create `src/physical_prior/physical_evaluation.py`, `scripts/evaluate_dynamics.py`, `scripts/evaluate_inverse.py`, `tests/test_physical_evaluation.py`, `docs/experiments.md`, `docs/results.md`.

**Interfaces:** `evaluate_dynamics(checkpoint:Path,suite:Path,output_dir:Path)->dict`; `evaluate_inverse(checkpoint:Path,suite:Path,output_dir:Path)->dict`。suite包含split、episode/start引用、horizon、可用分层；P1 suite固定为validation，并保存全部逐窗口记录。

- [ ] 写测试：H=1/5/10/20 forward rollout只递推预测状态和记录动作；无teacher forcing；inverse只接收当前state和oracle effect；恢复原动作结果匹配；从相同snapshot执行零动作和inverse时相互独立；snapshot与参数恢复同一物理模型。
- [ ] 运行 `.venv/bin/python -m pytest tests/test_physical_evaluation.py -q`，确认新增接口失败。
- [ ] 实现persistence及匹配encoder/head的action-agnostic forward参照；action-agnostic以零动作输入槽替代真实动作，重新训练，用相同采样预算并以自身forward验证损失选checkpoint。另报已训练模型动作打乱的敏感性，不能用它代替独立参照。
- [ ] 对所有eligible validation窗口报告一步预测；多步按V2记录动作递推，报告接触/非接触分层。inverse先固定最多200个分层validation窗口，报告实际episode组数量与稀疏分层，不声称达到完整G2。
- [ ] 单步inverse比较原动作回放、零动作、预测动作；报告object/EEF位置、yaw连续误差、动作MSE、饱和率及默认容差成功率。未来endpoint oracle明确标记。若大多数效果小于容差，禁止以总体成功率宣布控制成立。
- [ ] 回归相关测试和必要全套检查；保存聚合指标、逐窗口结果、代表性失败回放。完善复现命令和实测结果文档并提交。

## P0/P1 的预期结果和解释边界

- P0预期：当前数据能无损导出18维state与5维效果，复用现有split、回放能力；具体排除数和normalizer必须实测。
- P1工程验收：小样本可学习、两头梯度到encoder、恢复训练一致、状态重建和仿真动作尺度正确。
- P1科学预期：在有接触/运动的验证数据上，动作条件模型比persistence和action-agnostic更好；逆模型在非平凡效果上优于零动作。结果可能不成立，必须保留失败。
- V2 G1 的10%改善是预设目标，完整判断需H=1/H=10及动作干预；P1不能凭单步结果提前声明G1–G3通过。
- P1不证明下游迁移、冻结低层可组合、质量/摩擦识别或真实世界泛化。inverse失败而forward有效时，仍可推进特征迁移诊断。

## 计划自查

- P0/P1的模型、数据、损失、预算、因果边界、恢复与验证均落实到Task 1–5。
- G3所依赖的独立专家明确移到P2内；OOD集、H=10训练、所有下游基线和在线循环不属于本批实现。
- 新增配置/训练/evaluation是计划中的文件；当前文档不表示这些脚本或实验结果已经存在。
