# 平面推物场景与 state

## 查看结果

在项目根目录执行：

```bash
.venv/bin/python scripts/demo_scene.py
.venv/bin/python -m pytest -q
```

`runs/scene_demo/` 输出：

| 文件 | 内容 |
|---|---|
| `replay.html` | 自包含离线回放，无服务或网络依赖；播放、暂停、速度和时间轴；同步 state/observation/action |
| `scene.gif` | 10 fps 俯视动画和同步数值，覆盖实际 7 秒仿真 |
| `scene_state.png` | t=2.45 s 的接触快照和对应 state |
| `state_traces.png` | 物体位移、yaw 和接触曲线 |
| `states.json` | 141 个 20 Hz 采样状态、动作、物理参数、seed、源码哈希 |
| `sample_state.json` | 与快照一致的一帧原始数据 |
| `trajectory.npz` | 141 帧完整 MuJoCo integration state、141 个 observation、140 个 action |
| `summary.json` | 实测位移、转角和接触帧数 |

这是 MuJoCo 计算的实际轨迹的二维俯视绘图；不是 OpenGL 场景截图。
本机 EGL 初始化失败，故可视化不依赖显卡和显示服务。
演示使用雅可比控制脚本，先沿 +x 偏心推碰，再撤离、静止，不是训练后的策略。

## 场景与物理约定

- 固定基座 `(-0.32, 0)` m；两连杆长 0.28、0.24 m，位于桌面上方 z=0.10 m。
- 两个 z 轴转动关节，范围 ±2.8 rad。连杆高于物体，连杆/基座碰撞关闭；只有指尖参与推碰。
- 圆形指尖：圆柱半径 0.015 m，中心高度 0.022 m，半高 0.021 m。
- 矩形物体：0.07 × 0.05 × 0.04 m；自由刚体置于水平桌面，接触摩擦由 MuJoCo 求解。
- 物理积分 `implicitfast`，dt=0.002 s，每个控制步 25 次积分；控制 20 Hz。
- `action` 为 2 维 [-1,1]，映射到目标关节速度 ±1.5 rad/s。速度伺服 kv=5 N·m/(rad/s)，最大扭矩 ±3 N·m；实际 dq 不保证等于目标。
- episode 上限 200 步；物体中心 workspace 为 x∈[-0.14,0.34]、y∈[-0.28,0.28] m。
- 超出 workspace、明显倾倒/离桌、超过关节容差或非有限状态会 `terminated=True`；200 步时 `truncated=True`。
- 物体是三维自由刚体，不人工锁死 z/roll/pitch；当 z 不在 [0.012,0.04] m 或物体局部 z 与世界 z 的点积小于 0.9 时判无效。
- 随机重置：质量 [0.12,0.28] kg，摩擦 [0.25,0.6]，物体 xy/yaw 和机械臂配置；拒绝不可达、越界和初始穿透状态。
- 初始物体 x∈[-0.01,0.14]、y∈[-0.12,0.12] m，yaw∈[-π,π]；指尖中心相对物体中心随机方向、距离 [0.065,0.15] m，经 IK 和有效性拒绝采样。
- 滑动摩擦同时赋给桌面、物体、指尖，避免 MuJoCo 的最大摩擦合并规则掩盖随机化；扭转/滚动摩擦固定为 0.005/0.0001。

这一步仅实现物理场景，`reward=0`；尚无 local command、remaining error/time 或 PPO 跟踪奖励。
后续 Stage A 应在这一物理接口上加入命令跟踪包装层。

## state 与网络 observation

`info['state']` 是便于阅读的结构化状态；位置/速度均为世界坐标。
原始 `object_pose=[x,y,yaw]`，yaw 为弧度，逆时针正，包装到 [-π,π)。
`object_velocity=[vx,vy,yaw_rate]`，单位分别为 m/s、m/s、rad/s。
`contact` 只表示指尖与物体在采样时刻接触，桌面接触不计入。
另有 `info['contact_during_step']` 表示过去 25 个物理子步中是否发生过指尖接触。

网络使用 16 维 float32 observation：

| 索引 | 字段 | 单位 |
|---|---|---|
| 0–1 | 两关节 q | rad |
| 2–3 | 两关节 dq | rad/s |
| 4–5 | 指尖 x,y | m |
| 6–7 | 指尖 vx,vy | m/s |
| 8–9 | 物体 x,y | m |
| 10–11 | sin(yaw), cos(yaw) | 无量纲 |
| 12–13 | 物体 vx,vy | m/s |
| 14 | 物体 yaw-rate | rad/s |
| 15 | 指尖-物体接触标志 | 0/1 |

质量和摩擦仅记录在 `info['physics']`，不进入 observation。
`states.json` 每帧的 `action_previous` 是**产生当前状态的上一控制步动作**；初始帧为 null。
物体存在微小离平面运动时，yaw-rate 由世界角速度和当前旋转矩阵计算，不直接把自由关节角速度当成 yaw-rate。

## Python 接口

```python
# 启动时设置 PYTHONPATH=src，或使用项目 scripts 中的入口。
from physical_prior.env import PlanarPushEnv

env = PlanarPushEnv()
obs, info = env.reset(seed=7)
snapshot = env.save_state()
obs, reward, terminated, truncated, info = env.step([0.1, -0.1])
env.restore_state(snapshot)
```

`save_state()` / `restore_state()` 同时覆盖 MuJoCo integration state、质量/惯量/摩擦、
随机数生成器状态、控制步计数和步内接触标志，可用于同初态的不同动作干预。
这是内存快照接口；离线 NPZ 保存了 integration state，完整实验级持久化 manifest/replay 尚未实现。

`reset(options=...)` 可指定 `object_pose`、`fingertip_xy`、`mass_kg`、`friction`。
不合法动作会在推进物理之前抛出 ValueError，不静默裁剪。

## 本次实测

7 秒、140 个控制步：物体 dx=+0.06150 m、dy=-0.00877 m，yaw 变化 -24.99°，
141 个状态中有 56 帧指尖接触。演示质量 0.15 kg、摩擦系数 0.35、seed=7。
该结果证明这个场景可以产生接触、平移与旋转，不代表 Gate A 命令跟踪能力。
目录尚非有效 Git 仓库，因此本次为场景诊断，使用源码 SHA256 记录来源，未作为正式实验成绩。
