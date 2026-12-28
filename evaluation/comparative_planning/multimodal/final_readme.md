# TRACE 定稿场景与回放数据

`final.pdf` 的四行按 `final_cases.csv` 排列。每个子目录可单独复制使用。图册中的 Sample 对应工况内的 archive_index，Truck 从 1 开始，vehicle_index 和 mode_index 从 0 开始。scene.json 中的 pdf、album 和源档案路径仅用于追溯，当前目录的图为 scene.pdf。

在解压后的 final 目录运行 `python load_scene.py` 可逐一核验文件摘要、时间轴、初始位姿、规划轨迹和可行性标签。仅需 Python 3 和 NumPy。也可在单个场景目录下运行同名脚本。

## 在 CARLA 中复现前选择回放来源

- 复现论文中的规划时，读 replay_trajectories.csv。按 step、actor_index 排序，每 0.1 s 一组，共 41 组，包含初始帧与 4 s 末帧。前三辆车使用 TRACE 最终规划，后八辆使用同一时刻的背景车记录。车辆尺寸及观测初态见 vehicles.csv。该序列为开环规划，不含闭环重规划。
- 复现完整专家回合时，读 actor_truth.npz 的 time_s 和 states，维度依次为时间、11 辆车、9 个状态量。scene.json 的 truth_columns 给出字段，frame_index 对应论文起点，replay_start_s 是回合内时间。expert_episode.npz 为原始专家样本。专家卡车后续运动与规划可能不同。
- 所有位置使用源场景的平面世界坐标，单位为 m。yaw_rad 从 +X 朝 +Y 增大，前向向量为 (cos θ, sin θ)，yaw_deg 为角度值。vx、vy 为车体速度，单位为 m/s。原始记录器对缺少车体速度的车辆使用 (speed, 0)，缺少加速度或角速度时填零。回放建议直接使用逐帧位姿。
- road_network.json 保存原始路网，lane_geometry.csv 按起点、终点、车道序号和 point 记录中心线与两侧边界，相邻点距离不超过 0.5 m。left 和 right 对应源车道的正、负半宽偏移。reference_path.csv 是横向偏移共用的参考路径。导入目标地图前需确定平移、旋转、轴向、路面高度、车辆蓝图与车体原点偏置，航向随坐标变换一起转换。包内未指定 CARLA Town。

## 核对规划

```python
from load_scene import load_scene
info, plans, replay, expert = load_scene("01_straight_L0_T1_S214")
print(info["frame_index"], replay.shape, plans["task_feasible"], expert["states"].shape)
```

- planning_data.npz 保留该帧三辆卡车的全部原始规划字段，包括历史、锚点、候选、控制、编队参考、目标车道与最终轨迹，并附加 time_s、reference_xy、task_feasible。
- candidate_trajectories.csv 每车 10 条候选。selected_trajectories.csv 为三车最终规划，可能经联合修正。控制量从当前时刻作用到下一时刻，末帧留空。同一编号的三车候选不能当作联合编队方案。background_trajectories.csv 为记录的背景车状态。
- candidate_metrics.csv 与 sample_metrics.csv 保留 V2 的逐候选及逐车判定。图中采用 task_feasible，要求候选有效、离线环境安全、稳定、控制合规且终端符合目标车道要求。focus_offsets.csv 为图中指定卡车的 10 条候选和最终规划的横向偏移，单位为 m。
