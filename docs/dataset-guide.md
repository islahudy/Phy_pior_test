# 当前物理交互数据：state、随机化与检查方法

当前数据记录的是三关节平面机械臂与一个矩形刚体之间的真实 MuJoCo 仿真交互。每条 episode 保存初始状态、连续动作、后续状态以及物理子步上的接触事件；没有 RGB、语言、下游任务标签或训练好的策略。

正式数据目录：

```text
/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129
```

采集代码提交为 `4ca905eee897c7de1557ee60e284be84675a4b71`，数据集 seed 为 `20261129`。下面的数量已核对正式 manifest、12 个 HDF5 分片及审计报告；配置以数据目录内的 `environment/config.yaml` 为准。完整结果见 [data-run-report.md](data-run-report.md)，存储约定见 [data.md](data.md) 与数据目录内的 `schema.json`。

## 1. 先分清三种 state

| 表示 | 当前维数 | 用途与内容 |
|---|---:|---|
| 原始语义状态 | 17 个标量 | 关节 q/dq、指尖 xy/vxy、物体 xy/yaw/vxy/yaw-rate、接触 flag；分别存为有名称的 HDF5 数组，并不存在一个名为 `state[17]` 的原始数组 |
| Gym observation | 18 | 将上述一个原始 yaw 替换为 `sin(yaw), cos(yaw)`，其余相同；由环境生成，不单独写入当前 HDF5 |
| MuJoCo integration state | 64 | 当前模型与 MuJoCo 版本下 `mjSTATE_INTEGRATION` 的完整数值快照，用于恢复仿真；不是 64 个供策略使用的语义特征 |

17 的计算是 `3+3+2+2+2+1+2+1+1`。额外记录的 contact count、timestamp、模型参数和 integration state 不算在这 17 个标量内。质量、摩擦等物理参数在 metadata 中，也不进入当前 18 维 observation。

integration state 使用 float64，当前长度 64、state spec 数值 8191；长度由模型和 MuJoCo API 决定，不能把 64 当作所有未来场景的固定接口。快照包含积分所需的 qpos/qvel、时间、控制输入及求解相关状态等，具体布局交给 `mj_getState/mj_setState`。它不包含随机化后的模型参数或 Python RNG，完整恢复还需要 episode metadata 中的 physics、initial_snapshot 和版本/模型信息。

### 原始语义字段

设一个 episode 执行了 T 个动作，下表每个字段有 T+1 个采样时刻。

| HDF5 路径 | 形状 | 单位与含义 |
|---|---|---|
| `robot/joint_pos` | `[T+1,3]` | rad；按 shoulder、elbow、wrist 排列 |
| `robot/joint_vel` | `[T+1,3]` | rad/s；实际关节速度 |
| `robot/eef_pos` | `[T+1,2]` | m；指尖中心的世界 x、y |
| `robot/eef_vel` | `[T+1,2]` | m/s；指尖中心的世界 vx、vy |
| `world/object_pos` | `[T+1,2]` | m；物体中心的世界 x、y |
| `world/object_yaw` | `[T+1,1]` | rad；原始平面 yaw 关节坐标，保留未包装角度 |
| `world/object_linvel` | `[T+1,2]` | m/s；物体中心的世界 vx、vy |
| `world/object_angvel` | `[T+1,1]` | rad/s；绕世界 +z 的 yaw 角速度 |
| `contact/flag` | `[T+1]` | bool；该状态时刻是否有指尖–物体接触 |

上述连续物理字段为 float32。另有 `contact/count [T+1]`（int32）、`timestamp [T+1]`（float64，秒）和 `simulator/integration_state [T+1,64]`（float64）。

位置和线速度都使用固定世界坐标：俯视图 x 向右、y 向上，yaw 绕 +z 逆时针为正。机器人基座到世界的旋转是单位矩阵，平移为 `[-0.32, 0, 0.10] m`；因此这里的世界 xy 不能直接当作相对基座的 xy。指尖世界速度由 MuJoCo 计算，物体只有 x/y/yaw 三个自由度，z 固定为 0.02 m。

若需要重建 observation，排列为：

```text
[q(3), dq(3), eef_xy(2), eef_vxy(2), object_xy(2),
 sin(object_yaw), cos(object_yaw), object_vxy(2), object_yaw_rate(1), contact(1)]
```

只有计算角度差时才将差值包装到 `[-π, π)`。不能先把原始 yaw 当成角度制，也不能把跨越 ±π 时的数值跳变直接当成大幅旋转。

## 2. state、action 与接触事件如何对齐

一个 episode 的结构是：

```text
C0 --a0--> C1 --a1--> C2 ... --a(T-1)--> CT
```

`state[k]` 是动作前状态，`action[k]` 作用于从 `state[k]` 到 `state[k+1]` 的 0.05 s 区间。一个控制区间包含 25 个 0.002 s 物理子步。根 episode 通常 T=100；分支通常 T=20；预算尾部可更短。分支继承源快照时间，因此其第一个 timestamp 可以是 1.5 s，而不是 0。

查看第 k 帧时，需要明确正在看的是产生该帧的 `action[k-1]`，还是从该帧出发的 `action[k]`。最后一个状态 `C_T` 没有下一条 action。

### 动作和 transition 字段

| 路径 | 形状 | 含义 |
|---|---|---|
| `action/requested` | `[T,3]` | 输入给环境的归一化速度请求 |
| `action/normalized` | `[T,3]` | 裁剪到 [-1,1] 后实际使用的归一化动作 |
| `action/command` | `[T,3]` | 速度伺服目标，等于 normalized × 1.5 rad/s |
| `terminated` / `truncated` | 各 `[T]` | bool；环境无效终止 / 时间或采集预算截断 |
| `contact/interval_any` | `[T]` | bool；本控制区间内的物理子步是否记录过指尖–物体接触 |
| `contact/interval_impulse_world` | `[T,3]` | N·s；该区间机器人施加于物体的世界坐标接触冲量 |
| `command/desired_effect` | `[T,3]` | 可选的期望 dx、dy、dyaw；当前全部为零占位 |
| `command/valid_mask` | `[T]` | 当前全部 false，表示没有期望效果监督 |
| `command/primitive_id` | `[T]` | 当前全部 -1，表示缺失 |
| `reward` / `reward_valid` | 各 `[T]` | 当前为零 / false，表示未定义采集奖励 |

`action/command` 是目标速度，不是 `robot/joint_vel`。接触、阻力、惯量和 ±3 N·m 扭矩上限都会使实际速度偏离目标。接触力也是仿真响应，不是 action 的一个分量。连续 transition 字段为 float32，primitive ID 为 int32。

零动作是真实有效动作；零位移也是真实可能结果。缺失的期望效果/奖励由 validity mask 表达，不能从数值是否为零推断。本数据没有人工标成成功的专家动作。

### CSR 接触事件

状态快照之间可能短暂接触：即使 `contact/flag[k]` 和 `[k+1]` 都为 false，`contact/interval_any[k]` 仍可能为 true。

事件保存在 `contact/events/` 下。`offsets` 为长度 T+1 的 int64 数组；第 k 个区间的事件切片是：

```python
begin, end = offsets[k], offsets[k + 1]
interval_events = event_array[begin:end]
```

offsets 单调不减，起点为 0，终点为该 episode 的事件总数 M；空切片表示没有事件。不同接触、不同子步各占一行，没有固定最大接触数。

| 事件字段 | 形状 | 含义 |
|---|---|---|
| `substep` / `time` | `[M]` / `[M]` | 子步 0–24（int32）；采样时刻 s（float64） |
| `geom_ids` / `pair_type` | `[M,2]` / `[M]` | geom1/geom2 的 int32 ID；类别 0=robot_object、1=object_table、2=other |
| `position_world` / `position_object` | 各 `[M,3]` | m；世界 / 物体局部坐标下的接触点 |
| `frame` | `[M,3,3]` | MuJoCo 返回的行向量接触坐标轴 |
| `wrench_local` | `[M,6]` | 接触坐标系下的力 N 与力矩 N·m；力矩原点为接触点 |
| `force_on_object_world` | `[M,3]` | N；机器人对物体的世界坐标作用力 |
| `force_valid` | `[M]` | bool；该力记录是否有效 |

事件连续数值除 time 外为 float32。当前只记录 robot_object 事件，排除了桌面/其他碰撞事件；几何 ID 名称映射及排除规则在 metadata。flag/count 同样只指机器人–物体接触。

接触几何和力在每个 `mj_step` 后、下次 forward/step 前一起读取；在当前积分器下，它们对应同一次子步积分前的求解，事件 time 是子步开始时间。控制区间结束后才更新 endpoint state。

`frame.T @ wrench_local[:3]` 是作用于 geom2 的世界力；若物体是 geom1，则取反。`interval_impulse_world[k]` 是该区间一致符号的作用力求和乘以 0.002 s。不要用接触点处的原始力矩直接代替物体中心合力矩，后者还需要力臂项。

## 3. 哪些固定，哪些随机，哪些是结果

### 固定模型与派生参数

机器人固定为三转动关节，连杆长度 0.28、0.16、0.08 m，关节限位 ±2.8 rad；指尖圆柱半径 0.015 m。矩形物体尺寸固定为 0.08×0.05×0.04 m。机器人刚体参数、速度伺服增益 kv=5、动作范围、物理步长和重力固定；没有逐步随机外力或传感器噪声。

每个源 episode 随机质量 `U(0.1,0.3) kg` 和滑动摩擦 `U(0.3,0.9)`。同一个采样摩擦系数应用于指尖、物体、桌面，三者不是独立采样。物体惯量根据固定 box 尺寸和采样质量重算，不是另一个独立随机数；平面支撑阻力也由质量、摩擦、重力派生。参数在一个 episode 内保持不变，分支继承源状态的参数。

正式数据实际质量范围约为 `[0.100008,0.299642] kg`，摩擦范围约为 `[0.300472,0.899999]`。精确参数读取每个 episode 的 `physics`、`object`、`geom_friction` 和 `support_friction` metadata。

### 初始状态随机化

| 项目 | D1：random_motor | D2：contact_exploration 根 episode |
|---|---|---|
| 物体中心候选 xy | x∈[-0.01,0.14] m，y∈[-0.12,0.12] m | x∈[-0.06,0.10] m，y∈[-0.12,0.12] m |
| 物体 yaw | 候选均匀采样于 [-π,π) | 由采样的局部接触面和分层世界接近方向联合决定 |
| 指尖候选位置 | 物体中心周围随机方向，中心距离 0.065–0.15 m | 从所选表面点向外偏移“指尖半径 0.015 m + 间隙 0.008–0.020 m” |
| 机器人初始关节角 | 随机腕角 [-0.7,0.7] rad 后由 IK 求 shoulder/elbow | 同一 IK 规则；指定指尖在外侧可达边界时可回退到 wrist=0 |
| 初始速度 | 重置为零 | 重置为零；反事实分支则继承源快照速度 |

这些是**候选分布**。不可达、越界、穿透或初始指尖接触的状态会被拒绝，所以实际保留的状态分布不一定均匀。关节角由几何约束与 IK 联合产生，并非三个角各自独立均匀采样。机器人连杆高于桌面，连杆/基座碰撞关闭，接触交互来自圆形指尖。

### 动作随机化与后续物理响应

D1 每次采样三个 [-0.6,0.6] 的速度动作分量，保持随机 2–10 个控制步；每个动作块有 15% 概率改为全零。接近关节限位时会抑制继续向外的分量。因此 action 序列有明显时间相关性，实际生效动作也可能因限位保护变化。

D2 随机选矩形四个面之一，接触偏心量为该面切向半长的 ±85%，并随机初始间隙。正式采集让 D2 根 episode 的世界向内方向依次覆盖 8 个角度层，每层中心有抖动；这不是每条独立均匀选方向。姿态由该方向与所选面共同决定。

D2 先用 12 个控制步接近表面，再执行随机 45–65 步交互：采样速度 0.04–0.07 m/s，约 85% 为向内/斜向推、10% 为切向、5% 为后退；斜向的切向比例在 [-0.6,0.6] 内采样。之后沿原表面外法线撤离。实际笛卡尔命令含跟踪误差反馈并限速到 0.09 m/s，再通过阻尼 Jacobian 求关节目标；这些是探索脚本，不是下游任务专家。

后续 q/dq、指尖轨迹、物体位移/旋转、接触建立/丢失和接触力都由仿真产生。它们既不是逐帧独立随机数，也不是人为指定的目标结果。

### 分支与数据相关性

每第十个 D2 根 episode（包含第一个）在第 30 步保存快照，从相同快照执行三个通常为 20 步的动作分支：向内、向内加切向、向外。分支不重新随机质量、摩擦、位置或速度；初始 integration state 和模型参数完全相同。

当前有 200 条 D1 根 episode、755 条 D2 根 episode，以及 76 组共 228 条分支；分支 transition 计入 D2。源 episode 和分支通过 `lineage_id`、`counterfactual_group_id` 与 `branch.source_episode/source_step` 关联，并保持在同一 split。

因此不要将帧、滑动窗口或分支当作独立同分布样本，也不要随机拆帧划分训练/测试。`splits/*.json` 是按源 lineage 的确定性哈希划分，属于随机留出，不代表未知质量/摩擦范围的 OOD 测试。

## 4. 当前数量与质量检查结果

| split | episodes | D1 transitions | D2 transitions | transitions 合计 |
|---|---:|---:|---:|---:|
| train | 959 | 16,400 | 64,380 | 80,780 |
| val | 95 | 1,700 | 7,080 | 8,780 |
| test | 129 | 1,900 | 8,540 | 10,440 |
| 总计 | 1,183 | 20,000 | 80,000 | 100,000 |

全数据共有 101,183 个状态快照、988,210 个子步接触事件，保存在 12 个 HDF5 shard。K=10 的 episode 内滑动窗口有 89,353 个，窗口彼此重叠。训练归一化单独存为 `train_normalization.json`，仅使用 train，原始数组未被覆盖。

当前全量 schema/对齐/元数据/划分检查通过；扫描 34,501,073 个浮点值，NaN 和正负 Inf 均为零，无 invalid force。12 条抽样 episode 的 24 个初始/中间快照回放片段通过；这不表示 100,000 个 transition 全部重跑过。

D2 接触区间占比为 51.351%，非平凡 10 步窗口占比为 38.063%，均高于预先规定的 20% 门槛和 D1；平移覆盖 8/8 方向层，正负 yaw 都存在。非平凡指 >5 mm 平移或 >3° 包装 yaw 差。

原始数据保留了 141 条无接触 episode 和 393 条近零终点效果 episode，两类可以重叠；它们不是自动标记的专家失败/成功。本轮没有无效状态终止，但代码仍保留这类终止记录。`outcomes.jsonl` 是逐 episode 的派生结果，`audit_summary.json` 给出 split×collector 统计与反事实检查。76 组分支中 70 组存在超过 1e-5 m 或 rad 的响应差异，其余 6 组同样保留。

## 5. 怎样查看和 check

以下命令均在项目根目录运行。先设置数据路径：

```bash
DATASET=/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129
```

### 交互式查看存储数据

```bash
.venv/bin/python tools/view_dataset.py serve --dataset "$DATASET" --port 8765
```

在运行工具的机器上打开 `http://127.0.0.1:8765`。可以在 episode 索引中筛选，进入单条记录后逐帧查看俯视场景、state、对应动作、接触事件和曲线，并检查相关 source/branch。建议先看 D2 `ep_000200`；再切换到另一个源 episode `ep_000001`，查看从它第 30 步分出的 `ep_000002`、`ep_000003`、`ep_000004`；最后查看 D1 或无接触记录。

若工具运行在远程服务器，需要转发 8765 端口，或下载导出的 HTML 在本机打开。

建议按以下顺序检查一条记录：

1. 在 C0 看初始姿态和 metadata 中的质量、摩擦、采集脚本参数。
2. 拖到接触区间，比较 requested / normalized / 速度目标 / 实际关节速度，并核对状态接触 flag 与区间事件。
3. 看“1 步 / 10 步实际效果”：显示从当前 Ck 到 Ck+K 的物体 `[dx,dy,wrapped_dyaw]`，单位为 m、m、rad；剩余步数不足时不跨 episode 补齐。它是动作后的实际结果，不能当作采集时输入的 desired command。
4. 到终帧查看最终位置；终帧没有 outgoing action。选择同源分支的“叠加”，按 source_step 对齐源轨迹，观察相同初态下的响应差别。
5. 用无接触、近零运动筛选查看负例。近零判断基于首末状态差，不等于全程静止或累计路程为零。

导出单条离线 HTML：

```bash
.venv/bin/python tools/view_dataset.py export --dataset "$DATASET" \
  --episode ep_000200 --output runs/dataset_preview/ep_000200.html
```

**查看器与导出的 HTML 展示的是已存储 state、action 和事件，不重新运行物理仿真。** 它们用于观察时间对齐、行为和异常；物理可重现性要用下面的 replay 命令验证。

导出会自动包含该 episode 的同源根轨迹与分支；离线页面只列出已打包的记录，全量数据规模仍在概览中注明。输出必须放在原始数据目录外，且不能覆盖已有文件。页面中的 18 维 observation 由保存的 float32 状态重建，可能与仿真在线计算值存在舍入差异。

### 结构检查与真正的仿真回放

```bash
.venv/bin/python scripts/validate_dataset.py --dataset "$DATASET" --replay-count 12
.venv/bin/python scripts/replay_episode.py --dataset "$DATASET" \
  --episode ep_000200 --start 20
```

validator 检查全量字段形状/类型、T+1/T 对齐、时间、动作裁剪与缩放、mask、CSR、几何类别、力坐标变换/冲量、模型与配置哈希、实际预算、split/branch 一致性，并对所抽 episode 做回放。它会更新 `validation_report.json`。

`replay_episode.py` 使用保存的模型/配置和随机化参数，恢复第 20 个控制状态，再执行剩余记录动作；比较位置、yaw、关节角、速度、接触以及子步力/冲量。位置/角度/速度容差为对应 SI 单位下 1e-5，力比较为 1e-5 绝对加 1e-5 相对容差；跨 MuJoCo 版本或更换模型不应直接宣称精确可重放。

查看已有整体结果，可先读 `validation_report.json`、`statistics.json`、`audit_summary.json` 和 `plots/coverage.png`。需要从 raw 重新生成覆盖图和 train normalization 时运行：

```bash
.venv/bin/python scripts/plot_dataset.py --dataset "$DATASET"
```

该命令更新派生统计和图，不改原始 HDF5。查看是否接触时同时核对快照 flag 和 interval_any；看动作时区分 requested、normalized、command、实际 dq；看物体效果时使用同一 episode 内的起止位置与包装 yaw 差。

### 最小 Python 读取示例

从项目根目录以 `PYTHONPATH=src .venv/bin/python` 启动 Python：

```python
import numpy as np
from physical_prior.dataset import read_episode

path = "/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129"
metadata, arrays = read_episode(path, "ep_000200")
T = metadata["num_steps"]
assert arrays["robot/joint_pos"].shape == (T + 1, 3)
assert arrays["action/normalized"].shape == (T, 3)
assert arrays["simulator/integration_state"].shape == (T + 1, 64)

k = 20
raw17 = np.r_[arrays["robot/joint_pos"][k], arrays["robot/joint_vel"][k],
              arrays["robot/eef_pos"][k], arrays["robot/eef_vel"][k],
              arrays["world/object_pos"][k], arrays["world/object_yaw"][k],
              arrays["world/object_linvel"][k], arrays["world/object_angvel"][k],
              float(arrays["contact/flag"][k])]
yaw = arrays["world/object_yaw"][k, 0]
obs18 = np.r_[raw17[:12], np.sin(yaw), np.cos(yaw), raw17[13:]]
assert raw17.shape == (17,) and obs18.shape == (18,)

begin, end = arrays["contact/events/offsets"][k:k + 2]
forces = arrays["contact/events/force_on_object_world"][begin:end]
print("state time:", arrays["timestamp"][k])
print("outgoing action:", arrays["action/normalized"][k])
print("events in interval:", len(forces))
print("episode physics:", metadata["physics"])
```

以 `ep_000200` 为例，实际 T=100、integration shape=(101,64)，质量约 0.251051 kg、摩擦约 0.496090；整条轨迹物体效果约为 `[0.03825, -0.00491, 0.75830]`（m、m、rad）。可用这些值确认读到了当前正式数据。

## 6. 使用边界

物体严格约束在 x/y/yaw，缺失 z 自由度后不能靠重力产生真实的桌面法向承载。当前采用 MuJoCo 原生 `frictionloss` 近似支撑阻力：x/y 分别为 `μmg`，yaw 为 `μmg·sqrt((0.08²+0.05²)/12)`；物体关节 damping/armature 为零。它具有方向偏差，是可分离的平面干摩擦近似；指尖–物体接触力仍由真实接触求解器产生。

数据适用于这个固定机器人、固定矩形和明确近似模型下的动作—状态研究。通过检查说明保存、对齐和指定环境下回放可靠，覆盖门槛说明存在足够的局部交互；这些结果本身不证明策略学会物理、不保证真实世界迁移，也不代表下游专家演示。
