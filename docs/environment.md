# 软件环境

更新：实验专用场景已实现，接口和可视化说明见 [scene.md](scene.md)。
本文下方的 Pusher 验证记录属于最初依赖准备阶段。

- Python 3.12.9，项目独立虚拟环境 `.venv/`。
- MuJoCo 3.3.7，Gymnasium 1.2.2，Stable-Baselines3 2.7.1。
- PyTorch 2.9.1+cpu，NumPy 2.2.6，Matplotlib 3.10.7。
- 直接依赖固定在 `pyproject.toml`；全部传递依赖与包哈希在 `uv.lock`。
- 使用官方 MuJoCo Python API 和 SB3 PPO，没有复制第三方源代码。

## 安装与复现

在项目根目录执行：

```bash
UV_CACHE_DIR=.cache/uv uv sync --locked
UV_CACHE_DIR=.cache/uv uv pip check --python .venv/bin/python
.venv/bin/python scripts/smoke_environment.py
```

缓存也放在本项目下，避免默认 `/data1/xxxiang/uv_cache` 的只读限制。
选择项目本地虚拟环境是因为准备时 `/data1` 剩余约 8 GB，而项目所在盘约有 354 GB。
当前进程看不到 `/dev/nvidia*`，`nvidia-smi` 无法连接驱动，故明确使用 CPU 构建。
后续需要 CUDA 时应重新选择 PyTorch 构建并更新锁文件、验证 GPU，不能直接假定当前环境支持 CUDA。

## 验证范围

`scripts/smoke_environment.py` 使用官方 `Pusher-v5` 检查：

1. Gymnasium/SB3 接口与有限数值。
2. 同一种子和动作下 64 步轨迹完全一致。
3. 用 `mjSTATE_INTEGRATION` 保存/恢复后下一步观测一致。
4. 128×128 MLP 的 CPU PPO 运行 256 步，参数发生更新、损失有限。
5. 检查点加载后确定性动作相同，保存 NPZ 和非交互 PNG 轨迹图。

采用 Matplotlib Agg 输出图像，不需要显示服务或 OpenGL 渲染。MuJoCo 视频/EGL 渲染尚未验证。
Pusher 的动作是 7 维力矩，物体是圆柱，并非计划中的 2–3 关节速度控制加可旋转矩形物体。
因此这些检查不等价于实验文档第 9 节的专用场景验收，也不验证目标场景的接触覆盖或 yaw 接口。

## 实验场景接口

以原始实验文档为准：物理步长 0.002 s，20 Hz 控制（每步 25 次物理积分），
K=10，速度目标动作，矩形物体平面位姿、接触标志及 yaw 正余弦编码。
接触、动作边界、yaw 包装、随机物理参数、合法重置及完整状态恢复已添加专用场景测试。
K=10 的命令跟踪包装层属于后续预训练阶段，尚未实现。

## 数据位置

已为后续生成的数据建立：

```text
/nas/users/xxxiang/data/physical_prior/
  datasets/
  runs/
  checkpoints/
```

`configs/paths.yaml` 记录这些路径；未来的数据生成/训练代码需要显式读取它。
当前冒烟脚本使用 `--output` 参数，默认输出到项目本地 `runs/environment_smoke/`。
无外部数据集下载，无正式预训练或下游专家数据生成。
