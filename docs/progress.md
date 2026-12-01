# Progress

## 2026-12-01 — 项目现状与文档入口同步

- 核对正式 `status.json`：P3 9/9、P3 后续 18/18、原容量 54/54、旧深度 90/90、新深度 270/270 训练及 test 均为 complete；两轮深度实验各 5/5 数据集完成。
- README 更新为当前实验总览，补齐最新综合报告、离线 HTML、逐组 CSV 和复现入口；修正 P3／容量等说明中仍显示待启动或排队的状态，模型说明补充新深度实验接口。
- 主要结论：扩充独立训练数据稳定降低动作重建 test NMSE；64K 下继续加深收益有限。P3 匹配对照尚未支持无 task 预训练或 forward 辅助带来稳定下游收益。
- 后续建议是输入信息对照、预测动作的仿真效果评估和匹配条件的迁移验证；本次仅更新说明并整理报告代码，不启动新实验。
- 本文件为历史流水，旧条目的“尚未启动／排队”等状态仅代表当时。当前状态及解释以[最新综合报告](physical-prior-summary-2026-12-01.md)为准。

## 2026-12-01 — 深度 × 数据规模 HTML 汇报

- 新增[离线 HTML 报告](depth-scaling-report.html)，仅覆盖本轮五场景、270组训练／test；包含实际训练窗口回放、逐组网络架构、完整输入输出字段和单位、数据／训练协议、交互误差曲线与结论。
- 五场景各11帧记录动作回放与原始状态、端点效果完全一致；几何投影来自真实MuJoCo位姿。明确区分数据回放与模型执行，不将NMSE当成任务成功率。
- 数据、图表和脚本内嵌在一个HTML中，可直接分发、离线打开、打印，并下载完整CSV和当前曲线SVG。生成命令见[复现说明](depth-scaling-reproduce.md)。
- Chromium离线验证通过：30种场景／深度组合、90个曲线点、播放和终帧、CSV／SVG导出、五组打印字段、桌面与窄屏布局。独立审查发现的标准化常量字段说明、SVG图例和打印层数问题均已修正并回归验证。

## 2026-12-01 — 深度 × 数据规模实验完成并汇总

- 正式运行于北京时间 2026-11-30 21:51:36 完成；5 个场景共 389,120 个独立窗口，270/270 次训练和 270/270 次最终 test 完成，无失败任务。
- 1K/8K/64K 严格嵌套训练前缀，固定 validation 4,096、test 8,192；按 validation 早停选模，全部模型冻结后才评估 test。269 次早停、1 次达到预算上限。
- 90/90 个固定场景／深度／种子比较均随扩量降低 test NMSE。固定 4 层时，1K→64K 误差下降 7.85%–28.01%；64K 下 4→8 层最多改善约 0.57%。
- 64K、4 层的 train/test 差距降至约 0.0005–0.0025。输入多解、探索分布及实际效果执行仍需区分，不能把重建误差改善等同于下游迁移成功。
- 已核验全部训练／测试产物、模型冻结时序、数据划分、分片哈希及聚合数值；新汇总同时保留 P0–P3 的证据，预训练和 forward 辅助的下游正向收益仍未得到支持。
- [当前综合报告](physical-prior-summary-2026-12-01.md)、[逐组 CSV](tables/depth_scaling_20261201.csv)、[复现说明](depth-scaling-reproduce.md)。主图已复制到 `docs/figures`。

## 2026-11-29 — P3三组迁移试验与inverse容量曲线计划

- 用户批准B0-direct、A-frozen-direct、B6-direct三组小规模迁移；独立concat结构，无共享encoder，不冒称原版B4/B5。
- 新建10训练/20验证/100最终评估专家轨迹，与P0/P2及相互之间的actual reset seeds隔离；每回合200步。完整初态和动作回放最大state误差0，三个集合在P3五帧1cm、P2第160步5mm和最终5mm标准均100%成功。
- 三组共用10条示范的1910个H10窗口和20条验证示范；按200步内连续五个控制观测<=1cm选模/评估。没有采用P2脚本高层或停止规则。
- 实现GPU训练、每500更新20初态验证、九运行队列、独立100初态测试、配对汇总和完整轨迹保存。正式来源与配置在启动时固定，未完成结果不会被汇总成正式报告。
- 独立审查修复来源混合、输出绑定、非有限终态选模、完整回放检查和效果范围诊断。三种方法CUDA短训练成功，CPU完整最终检查130 passed、1 CUDA skip；正式运行状态见运行日志。
- 用户补充的“世界状态变化->十步action”宽度/深度扫描已加入[容量实验计划](inverse-capacity-plan.md)；本轮不启动其54次正式运行，也不修改P3网格。
- [P3协议](p3-protocol.md)、[复现与监控](p3-reproduce.md)、[运行状态](../runs/physical_v2/p3/status.json)。

## 2026-11-29 — P2 H10 GPU训练、执行门槛与目标反馈

- 完成D3/D5各三种子及三个不输入动作参照，共9次20k步训练；使用启动时较空闲的GPU0/5。独立CUDA环境复用已有Torch2.7.1，保留P1环境。
- H10逆模型输出10×3动作，前向监督全部10个转移。CPU/CUDA定期边界断点恢复一致性通过；全部训练核心代码哈希一致。
- 三种子均通过G0/G1/G2；5D自然比例加权效果成功率94.23%±0.71%，接触物体RMSE1.626±0.085mm。D3的EEF不属于目标，不能用其较高总成功率推断控制全面优于D5。
- 独立正式L1专家使用新seed900000初态，成功率98%。两种接口均未通过G3运动接触门槛，5D为35.52%±1.39%；原失败和开发专家库均保留。
- 固定专家效果序列连续执行成功率0%；探索性当前状态目标反馈（10mm效果上限、显式停止）为90%/91%/86%，平均89%。尚未训练任务头，无学习型迁移结论。
- 独立审查修复总体加权、数据来源、哈希匹配及失败处理；完整CPU测试112 passed、1 CUDA skip，CUDA相关8项通过。原始100k数据未修改，test未评估。
- [P2实测结果](p2-results.md)、[协议](p2-protocol.md)、[复现命令](p2-reproduce.md)。

## 2026-11-29 — V2 P0/P1 独立 concat 实现与三种子 pilot

- 按用户修订采用两个独立MLP：Forward输入21维、Inverse输入23维；共享encoder留作后续实验。
- 原始数据只读复用，80,780训练transitions；增加同源/seed/reset/轨迹划分、冻结索引与训练归一化校验。
- 实现可恢复训练、分网络checkpoint选择、前向1/5/10/20步评估、单步oracle仿真执行、三seed汇总与绘图。
- 正式训练 `67f5018`，评估 `fc2f7c6`；3个独立网络run及3个action-agnostic参照各20k更新完成。
- 接触验证窗口：Forward单步物体位置RMSE 0.262±0.002mm，action-agnostic 0.307±0.002mm；Inverse仿真位置RMSE 0.289±0.042mm，零动作0.667mm。
- 单步默认容差成功率偏宽（零动作总体95%），未据此宣称G1–G3或下游迁移通过。
- 97项测试通过，2条既有Gym提示；独立代码审查发现均已回归修正。
- 详细证据见 [results.md](results.md)；原始数据无修改，P2及下游尚未启动。

## 2026-11-29 — 数据说明与逐条可视化

- 新增 [dataset-guide.md](dataset-guide.md)，核对正式数据的 17 个语义状态标量、18 维 observation、64 维 integration snapshot，说明字段、时间对齐、随机化、分支相关性与物理近似。
- `tools/view_dataset.py` 只读浏览全部 1,183 条 episode；支持筛选、逐帧场景/state/action/接触事件、1/10 步效果、时序曲线、源轨迹与分支对齐叠加，以及自包含 HTML 导出。
- 示例：`runs/dataset_preview/ep_000200.html`；同源根轨迹和三分支包：`runs/dataset_preview/branches.html`；截图：`runs/dataset_preview/viewer.png`。
- 完整 Python 测试 74 passed，仅原有 Gymnasium 无界 observation 提示。Chromium 159 实测筛选计数、state/action/事件对齐、终帧、播放、18 维切换、分支叠加、下载、移动端宽度、非有限值提示与离线四条轨迹；无 JavaScript 异常，离线无网络请求。结果见 `runs/dataset_preview/browser-checks.json`。
- 对正式数据所有关节角做 FK 核对，绘图末端与保存 eef 的最大坐标差为 7.15e-8 m 以下。冻结采集源码哈希保持一致；查看器放在 `tools/`，原始 HDF5 不变。

## 2026-11-29 — 100k 数据集完成并通过验证

- 数据位置：`/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129`。
- 100,000 transitions（D1 20k、D2 80k），1,183 episodes，12 HDF5 shards，988,210 子步接触事件。
- 采集 529.72 s，188.78 transitions/s；最终约 233.26 MB（222.45 MiB）。
- 全部预设覆盖门槛通过：D2 contact=51.351%、nontrivial 10-step=38.063%、方向 8/8。
- 全部 episode 的 schema/时序/力变换/冲量/metadata/split 验证通过；24 段随机初始/中间快照回放通过。
- 逐 episode 审计完成；NaN/Inf/无效力记录均为 0，141 个无接触 episode 和 393 个近零位移 episode 被保留。
- 76 个反事实组起点和物理参数完全一致；70 组观察到不同动作引起不同响应。
- 最新完整测试 69 passed。生成代码为 `4ca905e`，派生审计代码为 `ac81870`，均已提交。
- 完整数字、局限和证据见 [data-run-report.md](data-run-report.md)。本任务结束于数据采集，不启动训练。

## 2026-11-29 — 校准烟测通过，100k 正式采集启动

- 冻结源码 `4ca905eee897c7de1557ee60e284be84675a4b71`。
- 通过的烟测：`/nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129_calibrated`。
- 1,000 transitions，13 episodes，9,639 个子步接触事件，采集约 7.04 s。
- D2 contact fraction=0.48625，nontrivial 10-step fraction=0.46362，方向覆盖 7/8。
- 全部门槛、schema、分支/split、模型元数据和 24 段回放通过。
  最大位置误差 7.45e-9 m，yaw/joint 误差不超过 1.19e-7 rad。
- 已启动精确 100,000 transitions（20,000 D1 + 80,000 D2）：
  `/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129`。
- 当前范围仅数据采集和验证；PPO、Flow Matching、任务专家和训练均未启动。

## 2026-11-29 — 首轮正式 1k 烟测，覆盖未通过，停止扩量

- Commit `d2b7336`；路径 `/nas/users/xxxiang/data/physical_prior/datasets/smoke_v1_20261129`。
- 精确 1,000 transitions（D1=200，D2=800），13 episodes，10,445 个子步接触事件。
- 采集耗时 6.687 s，约 149.54 transitions/s；约 2.51 MB（验证报告之前）。
- 24 个初始/中间快照回放片段通过；无 schema、力方向/冲量、分支或 split 错误。
- D2 contact=0.52375、nontrivial 10-step motion=0.23395，均高于 0.20 和 D1。
- 平移方向仅覆盖 2/8 bins，要求至少 3，故退出码 2，未启动 100k。
- 校准决定：按 8 个世界接近方向分层，姿态在相应区间随机；不改变覆盖门槛。
  采样较高质量/摩擦下的移动在 0.5 s 内偏小，因此探索速度由 [0.025,0.055]
  调到 [0.04,0.07] m/s，笛卡尔速度上限从 0.07 调到 0.09 m/s。
  质量/摩擦、伺服、几何、时间步保持同一模型。旧数据完整保留，新输出另建目录。

## 2026-11-29 — 新数据规范实现，准备正式烟测

- 用户已授权全文采用 `DATA_COLLECTION_SPEC.md` 并启动采集。
- 已升级三关节/严格平面物体，增加子步接触力、原始 state 和模型参数元数据。
- HDF5 episode/shard、D1/D2/分支、独立验证与回放、统计和门槛已接通。
- 400 步开发集成样本在 `/tmp/physical-prior-integration-8x6n8pfy/dataset` 保留：
  D2 contact fraction=0.646875、10-step nontrivial fraction≈0.3233；方向覆盖未过门槛。
  此为未提交代码的开发检查，不是正式 smoke/pilot；未据此扩量。
- 独立审查发现的 replay 速度/接触力与 manifest 总数缺口已修复；损坏数据负例验证通过。
- 大于 1k 的采集需要经过原始数据重新统计和回放验证的 smoke，且 source/config 哈希必须一致。
- Git 已初始化，基础版本为 `c6b91af`；后续报告分别记录各自实际源码提交。

## 2026-11-28 — 平面推物场景和同步可视化完成

- 实现原创 MJCF 场景：两关节速度伺服、圆形指尖、桌面上的矩形自由刚体。
- 实现 20 Hz Gymnasium 场景、16 维 observation、结构化 state、随机质量/摩擦/位姿、合法重置与完整内存快照恢复。
- `.venv/bin/python -m pytest -q`：16 项通过；Gymnasium 对无界 Box observation 的 2 条提示不影响结果。
- `.venv/bin/python scripts/demo_scene.py`：7 秒场景诊断完成，140 个控制步、141 帧 state。
- 实测 dx=+6.15 cm、dy=-0.88 cm、yaw=-24.99°，56 个采样时刻指尖接触。
- 已检查 PNG 和 GIF 首/末帧；state 与图像选帧一致；HTML 内嵌 JavaScript 通过 `node --check`。
- 离线 HTML 未在真实浏览器中自动化测试，本机没有可用 Chromium/Playwright。
- 独立代码审查无关键/重要问题；额外实测接触状态恢复后 20 步轨迹完全相同，指尖/物体世界速度与 MuJoCo Jacobian 一致。
- 文件与接口说明见 `docs/scene.md`；演示输出在 `runs/scene_demo/`。
- 本机 EGL 初始化失败；使用真实 MuJoCo 状态的俯视绘图，不依赖 OpenGL。
- 当前场景 reward=0；下一步才是 K=10 局部 command/error/time 包装层与 PPO 跟踪训练，尚未运行 Gate A。

## 2026-11-28 — 基础环境准备完成

- 阅读实验规范；本轮仅完成依赖、存储目录和软件栈验证。
- 创建 `.venv`，安装 38 个包，使用 `pyproject.toml` 与 `uv.lock` 固定版本。
- 创建 NAS 路径 `/nas/users/xxxiang/data/physical_prior/{datasets,runs,checkpoints}`。
- 无需下载外部数据集；后续在仿真中生成 task-free rollout 和专家轨迹。
- `uv pip check --python .venv/bin/python`：全部包兼容。
- `uv lock --check`：通过。
- `.venv/bin/python scripts/smoke_environment.py`：退出码 0。
- 固定种子 64 步轨迹一致；MuJoCo integration state 恢复检查通过。
- SB3 PPO 完成 256 个控制步，权重更新、损失有限、检查点动作一致。
- 脚本内部计时约 4.37 秒（不含模块导入），环境约 971 MB，缓存约 25 MB。
- 输出见 `runs/environment_smoke/report.json`、`trajectory.png`、`rollout.npz`、`ppo_smoke.zip`。

## 基础准备阶段历史限制（后续状态见顶部）

- 当前机器不可访问 NVIDIA 驱动，安装 CPU 版 PyTorch；基础准备已通过 CPU 验证。
- 视频/EGL 未验证；已通过 Agg 生成轨迹图。
- Matplotlib 默认配置目录只读，自动使用 `/tmp` 缓存；可设置
  `MPLCONFIGDIR=.cache/matplotlib` 避免该警告。
- SB3 对官方 Pusher 的 [-2, 2] 动作范围给出归一化建议；实验专用环境应按规范使用 [-1, 1]。
- 当时目录不是有效 Git 仓库；2026-11-29 已初始化并记录正式采集源码提交。

## 基础准备时计划的下一步（现已完成场景）

实现 2–3 关节平面臂、可旋转矩形物体、速度目标控制及 Gymnasium 接口；
验证接触、动作界限、yaw 包装、随机化重置与状态恢复，并保存示例轨迹。
完成后才进行短 PPO 训练和 Gate A 评估。

尚未运行 100k 预训练、专家生成、下游 B0–B4 或 Stage C。
本次 Pusher 依赖验证不代表实验场景验收或 Gate A 通过。
