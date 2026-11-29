# 场景可视化

当前场景已按 `DATA_COLLECTION_SPEC.md` 升级为三关节、严格平面矩形物体。
当前物理参数和 18 维 observation 索引见 [environment.md](environment.md)。

```bash
.venv/bin/python scripts/demo_scene.py
```

输出 `runs/scene_demo_3r/`：真实 MuJoCo 状态的 5 秒俯视 GIF、PNG 状态快照、
HTML 时间轴回放，以及逐帧 JSON/NPZ。这是脚本诊断，不是训练后的策略。
新正式数据采用 episode HDF5，说明见 [data.md](data.md)。

旧的两关节自由刚体演示在 `runs/scene_demo/` 保留，作为历史探索结果，不属于 v1 数据集。
