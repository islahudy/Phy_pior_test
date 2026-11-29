# Environment v1

Python 3.12.9；MuJoCo 3.3.7；Gymnasium 1.2.2；NumPy 2.2.6；h5py 3.15.1。
直接依赖在 `pyproject.toml`，全部依赖与哈希在 `uv.lock`。本地 `.venv` 使用 CPU；
NVIDIA/EGL 当前不可用，可视化由真实仿真状态生成俯视 PNG/GIF/HTML。
现有 PyTorch/SB3 仅用于先前的依赖验证，本次数据采集不调用它们训练。

## 场景

- 三个 z 轴 revolute joints：shoulder、elbow、wrist，范围 ±2.8 rad。
- 基座世界位置 (-0.32,0,0.10) m，方向与世界坐标轴一致。
- 连杆长 0.28、0.16、0.08 m；高于桌面，连杆/基座碰撞关闭。
- 指尖圆柱半径 0.015 m，中心 z=0.022 m，半高 0.021 m。
- 物体 full size 0.08×0.05×0.04 m；命名关节 object_x/object_y/object_yaw，z 固定 0.02 m，无 roll/pitch DOF。
- 物理 dt=0.002 s，implicitfast，25 substeps/control，100 控制步上限。
- 归一化 action 三维 [-1,1]，乘 1.5 得 rad/s 速度目标；实际 dq 单独记录。
- 速度伺服 kv=5 N·m/(rad/s)，每关节扭矩限幅 ±3 N·m。
- 质量 [0.1,0.3] kg；滑动摩擦 [0.3,0.9]；惯量按 box 几何和实际质量重算。
- 指尖、物体、桌面 friction 数组全部记录。扭转/滚动分量为 0.005/0.0001。
- 物体 workspace：x∈[-0.14,0.34]、y∈[-0.28,0.28] m。
- 初始化拒绝穿透、不可达、越界；腕角也随机化，所有 qpos/qvel 通过命名关节索引。

严格平面约束消除了 z 方向的重力加载，所以桌面阻力采用原生 MuJoCo generalized
`frictionloss`：x/y 各为 mu*m*g，yaw 为 mu*m*g*sqrt((width²+height²)/12)。
这是一种有方向偏差的可分离平面干摩擦近似，不能当作完整三维桌面摩擦。
物体 joint damping/armature 为零；没有用人为穿透伪造法向载荷。
指尖–物体的法向/切向接触仍由 MuJoCo 求解，实际力通过 `mj_contactForce` 读取。
D1、D2 和反事实分支使用完全相同的模型。

## 状态

结构化 state 保留关节 q/dq、指尖世界 xy/vxy、物体世界 xy/yaw/vxy/yaw-rate、
robot–object contact。原始 yaw 是未包装的 hinge 坐标。18 维 observation 仅在
Gym 接口中编码 yaw 为 sin/cos；质量/摩擦不进入 observation。

| 索引 | observation |
|---|---|
| 0–2 | q shoulder/elbow/wrist (rad) |
| 3–5 | dq (rad/s) |
| 6–7 | eef xy (m) |
| 8–9 | eef vxy (m/s) |
| 10–11 | object xy (m) |
| 12–13 | sin(yaw), cos(yaw) |
| 14–15 | object vxy (m/s) |
| 16 | yaw-rate (rad/s) |
| 17 | robot–object contact |

raw HDF5 不保存派生 observation，而保存独立物理字段。state/transition/contact
采样时序、完整恢复、摩擦限制和数据命令详见 [data.md](data.md)。
