# Jerk & Control Smoothness Audit V1

## 目的与边界

定位 K2-Fuel/VT-CPFM 开环 jerk 高的具体环节。不修改任何原工程文件、权重、训练 Loss、Frenet 预测、JTP 或正式评价程序；新增目录可独立删除。依赖已经安装并成功运行的 Comparative Evaluation V4 (`evaluation/comparative_planning/open_loop.py`, `open_loop_data.py`, `background_prediction.py`)。复用 V4 专家测试集及 YAML、原 runtime、实际 A1、DDIM、前后车顺序选择和 JTP。默认 4 s/40 步/0.1 s，原 inference seed。每个同步样本独立推理，无未来信息输入规划器。无需 TruckSim 执行或重新采集、重新训练。仍需要本地 Python 环境、V4 源码、相应 checkpoint 和原 JTP 依赖。

## Windows CMD

从 `D:\KONG_Files\AllMerge\all_merge` 执行。仅解压新增的 `evaluation/jerk_control_audit/` 目录。默认沿用 V4 YAML 的模型/专家数据路径；若正式实验使用其他路径，请通过参数或配置指定一致路径。

### 1. 检查

```bat
python -m evaluation.jerk_control_audit.run --check-only
```

### 2. Smoke Test（中载四场景，每专家回合最多1个样本，使用已采集正式测试集）

```bat
python -m evaluation.jerk_control_audit.run ^
  --physical-cases L4_MU08-Fuel ^
  --samples-per-episode 1 ^
  --fuel-gradient ^
  --output-dir G:/all_merge/outputs/compare/jerk_control_audit_v1_smoke

python -m evaluation.jerk_control_audit.plot ^
  --input-dir G:/all_merge/outputs/compare/jerk_control_audit_v1_smoke
```

### 3. 正式诊断（默认与 V4 全量样本选择一致）

```bat
python -m evaluation.jerk_control_audit.run --fuel-gradient
python -m evaluation.jerk_control_audit.plot
```

若 V4 开环实验使用不同的样本选择参数，需要使用同样的 `--dataset-root`、`--stride`、`--samples-per-episode`、`--physical-cases`、`--scenarios`、`--inference-seed`。若需只做控制与轨迹诊断而不计算梯度，省略 `--fuel-gradient`。输出目录须不存在，防止覆盖。

## 分阶段记录

| stage | 含义 |
|---|---|
| expert_truth | 真实专家 41 节点位姿及记录的车体速度/横摆角速度 |
| expert_truth_matched_prefix | 与可恢复专家控制回放严格相同长度的专家真值 |
| expert_control_replay | 从后续已记录历史窗口恢复的真实专家请求控制，经相同 Koopman 递推 |
| constant_hold | 固定最后一个历史控制指令 |
| constant_zero | 固定零加速度、零前轮转角命令 |
| anchor_all | 所有有效 A1 锚点控制、Koopman 响应 |
| diffusion_all | 相同锚点对应的全部有效扩散输出及 Koopman 响应 |
| anchor_selected_mode | 最终实际选中模态所对应的 A1 锚点 |
| diffusion_selected | 实际选中扩散候选，JTP 前 |
| fuel_zero_local_rescore | 固定原候选、原通信意图与安全规则，将在线 fuel_weight 暂设为 0 所选择的候选，JTP 前 |
| jtp_final | 实际 JTP 后最终规划输出 |

通过局部作用域观测原 runtime 的 generate_candidates 和 _select_candidate_mode，实际推理只生成一次候选；重评分恢复原权重，不修改实际选择或后车所接收的意图。由于重评分固定了原通信轨迹，其结果不是完整取消燃油评分的编队反事实，也没有进行反事实 JTP。附加前向和梯度计算均不用于实时性评价。

## 指标

- `position_jerk_*_rms`：V4 相同位置三阶差分，41 个位置节点产生38个 jerk 节点，投影至结束节点车体轴，单位 m/s³。旋转平移不改变理论结果。
- `velocity_jerk_aligned_*_rms`：将车体速度转到固定坐标系，计算二阶时间差分，并对相邻两个节点的结果取均值，使梯形积分下的时间模板与位置三阶差分严格一致。
- `position_velocity_jerk_error_*_rms`：上述两种 jerk 的差值，诊断积分、时间对齐或数值问题；`integration_error_*_rms` 为每间隔位移与梯形积分位移的差（固定局部坐标轴，m，不是车体轴）。
- `body_acceleration_rate_*_rms`：先计算车体加速度 dv_body/dt + omega×v，再计算其车体分量变化率，单位 m/s³。与惯性 jerk 投影定义不同，作为物理诊断补充。
- `command_rate_lon_*`：加速度指令相邻节点差分 (m/s³)，`command_rate_lat_*`：前轮转角指令变化率 (rad/s)，不能将后者当作横向 jerk。
- `initial_accel_rate_mps3`、`initial_steer_rate_radps`：上一真实控制到首个规划控制的衔接变化率，独立于预测内部变化率。`initial_vx_error_mps` 等记录解码初始状态与真实记录的差。
- 专家命令恢复：历史窗口在 k 时刻记录 k-4 至 k-1 的请求控制。严格核对重叠命令，不估计缺失值，取全车共同连续前缀。原 V4 数据不保证完整保存未来40步命令，可能只能恢复部分甚至无法恢复。回放与 `expert_truth_matched_prefix` 比较，不能直接与完整4 s指标比较。请求控制不同于真实底盘加速度；V4 truth 中背景或缺失车体状态字段可能使用记录器定义的替代值，专家状态指标仅作为辅助。
- `--fuel-gradient`：固定所选名义候选、配对锚点、冻结模型，计算 horizon fuel 对 a/δ 的局部梯度、相邻时刻梯度变化率，以及乘上训练 relative weight / anchor fuel（含 epsilon 下界）后的敏感性。不是全部模态的训练 Loss 梯度，不足以单独证明训练中燃油梯度占主导。无 optimizer，无参数更新。
- `stage_summary.csv` 为按实际有效节点加权的全车 RMS，`record_p95` 为单个车-模态记录 RMS 的 P95，不是逐节点 P95。`anchor_all/diffusion_all` 包含所有有效模态，与选中模态统计的权重不同；因果阶段比较使用同一样本、同一车辆、同一模态的 paired 表。

## 输出

`stage_summary.csv`、`stage_by_case_scenario.csv`、`paired_stage_changes.csv`、两个模型独立的 `*_stage_records.csv` / `*_paired.csv`、`time_profiles.csv`、`sample_inventory.csv`、`manifest.json`、可选 `fuel_gradient_probe.csv`、`raw/<method>/sample_*.npz`。raw 保存同一场景的所有候选、选中模态、局部重评分模态、JTP 后控制和响应、恒定命令响应、专家真值与可恢复专家命令。`plot` 读取现有结果，输出阶段柱状图及每个模型最异常的3个不同样本的控制、变化率和位置 jerk 曲线。不需要再次推理。

建议返回 manifest、stage_summary、stage_by_case_scenario、paired_stage_changes、time_profiles、fuel_gradient_probe（如启用）、figures 及对应异常样本 raw 文件。无需返回整个专家数据集。

## 判读

1. 先检查 position/velocity jerk 是否一致；若位置高而对齐速度低，检查积分/时间戳/坐标精度。
2. 恒定命令和专家命令回放均出现高 jerk 时，优先定位 Koopman 初始化及预测动态；若专家实际状态正常而回放高，提供模型误差直接证据（以共同前缀比较）。恒定零转角在弯道并不意味着符合驾驶任务，仅作为动力学激励对照。
3. 同模态 anchor -> diffusion 的指令变化率及执行 jerk 明显提高时，优先排查扩散生成。
4. 候选评分中选中模态在有效候选 jerk 排名偏高、零 fuel 重评分明显下降，提示在线燃油排序作用。若该局部反事实无明显改善，不能据此排除训练燃油监督的影响。
5. 同模态 diffusion_selected -> jtp_final 突增，且与投影控制修正对应时，优先排查 JTP。若两者均高而差异小，则 JTP 主要未消除既有波动。

## 当前验证限制

在上传的12月22日完整源码上核对实际 TRACE 接口，并依据此前 V4 已实现的接口（`samples`、测试集 truth schema）接入。当前容器没有最新 V4 补丁实体、用户训练 checkpoint、正式专家测试集、Gymnasium、OSQP，因此没有执行真实模型/样本端到端诊断，也没有宣称阶段根因已确认。6 项独立测试通过，包括数学差分、专家历史窗口恢复、统计加权、局部捕获及端到端阶段数据组装（模拟 runtime）。先运行本地 Smoke Test。此包不替换 V4 任何源码。
