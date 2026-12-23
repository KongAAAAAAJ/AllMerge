# 实验命令手册

本文按论文手稿的 Koopman 执行预测与燃油预测验证、Adaptive Anchor Ablation、Joint Trajectory Projection Ablation 和规划对比实验，整理相关数据准备、训练、续训、评估与绘图命令。所有保留命令沿用原参数、路径、参数顺序与续行方式；原始 README 保持不变。

除源文档另有说明外，在 `all_merge` 项目根目录运行。使用 `^` 续行的命令适用于 Windows CMD。

这里整理的是原始记录，不代表每条命令均已通过当前版本验证，也不表示参数、单位和指标实现已与手稿完全一致。输出目录及 checkpoint 名称保留原样，执行前请核对所选实验和已有文件。

## 目录

- [公共数据准备](#data-preparation)
- [Koopman 执行预测与燃油预测验证](#koopman)
- [Adaptive Anchor Ablation](#anchor-ablation)
- [Joint Trajectory Projection Ablation](#jtp-ablation)
- [Comparative Evaluation of Platoon Motion Planning](#compare)

<a id="data-preparation"></a>

## 1. 公共数据准备

来源：[数据准备笔记](scripts/data/README.md)。

#### 仿真专家数据采集

```bat
python scripts\data\collect_expert_dataset.py ^
  --config configs\data\expert_collection.yaml ^
  --dataset-name expert_trucksim_dual_100k_largeCons ^
  --scenario all ^
  --target-samples 100000 ^
  --duration 12 ^
  --max-episodes 10000 ^
  --resume
```

<a id="koopman"></a>

## 2. Koopman 执行预测与燃油预测验证

来源：[Koopman 命令笔记](highway_env/vehicle/koopman/README.md)。

### 2.1 数据采集

#### 采集 Koopman 动力学数据集

```bat
python highway_env/vehicle/koopman/scripts/run_dataset.py collect
```

### 2.2 训练

现有命令记录尚未覆盖全部六种 Koopman 模型的训练；下列仅保留已记录的 K2 与 K2-Fuel 训练命令，不补写其他模型的训练命令。

#### K2-Fuel Direct V2

在 `configs/koopman/experiment.yaml` 中启用 `model.fuel.enabled`，并设置估计柴油密度 `fuel_density_kg_per_l`。Fuel Rate 标签由采集阶段的 kg/s 转换为 L/s，模型直接预测 L/s，推理阶段不再查询 Fuel Rate Map。

```bat
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda
```

#### 普通 K2：关闭燃油预测

在 `configs/koopman/experiment.yaml` 中修改：

```yaml
model:
  fuel:
    enabled: false
```

#### 训练不包含燃油预测的 K2

以下命令沿用源笔记中的 `--outputs` 参数，未在本次文档整理中改写。

```bat
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda --outputs G:/all_merge/outputs/koopman/checkpoints/v0
```

### 2.3 评估

#### 单独评估 K2

```bat
python highway_env/vehicle/koopman/scripts/run_evaluation.py evaluate --model K2 --split test
```

#### 对比全部六个模型

```bat
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test
```

#### 只对比指定模型

```bat
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test --models EDMDc K0 K1-P K1-F K2
```

#### 评估燃油预测

```bat
python highway_env/vehicle/koopman/scripts/run_fuel_validation.py --split test --device cuda ^
  --standard-k2 "G:/all_merge/outputs/koopman/checkpoints/v0/k2/best.pt" ^
  --k2-fuel "G:/all_merge/outputs/koopman/checkpoints/v2_direct_fuel/k2/best.pt" ^
  --output "G:/all_merge/outputs/koopman/evaluation/v2"
```

<a id="anchor-ablation"></a>

## 3. Adaptive Anchor Ablation

来源：[数据准备笔记](scripts/data/README.md)、[训练笔记](scripts/training/README.md)、[锚点评分器说明](highway_env/planner/anchor_scoring/README.md)、[消融评估笔记](evaluation/ablation/README.md)。

### 3.1 锚点与共享缓存准备

#### 构建 A0 锚点库

```bat
python scripts/data/build_a0_fixed_anchors.py --max-accel-mps2 2.5 --max-steer-rad 0.08 ^
--dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
--output G:/all_merge/outputs/anchor_ablation/ckpt/dual/A0_anchors/A0_control_anchors.npz
```

#### A1 在线锚点

A1 在 Diffusion 训练、开环/闭环推理及消融评估时根据 raw 场景在线生成，无需单独构建或保存锚点库。数量读取 `diffusion.yaml` 的 `control.model.num_modes`，生成参数位于 `configs/anchors/a1.yaml`。

#### 构建 A1/A2 共享候选池缓存

```bat
python scripts/data/build_anchor_candidate_cache.py ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --workers 4
```

### 3.2 锚点评分器训练

#### A2 训练

```bat
python scripts/data/train_a2_anchors.py ^
  --config configs/train/a2_scorer.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 30 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/dual/cache_A2 ^
  --precompute-workers 4
```

#### A2 续训

```bat
python scripts/data/train_a2_anchors.py ^
  --config configs/train/a2_scorer.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 30 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/dual/cache_A2 ^
  --precompute-workers 4 ^
  --resume G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors/last.pt
```

#### A2 预计算缓存

```bat
python scripts/data/train_a2_anchors.py --config configs/train/a2_scorer.yaml --prepare-cache-only
```

#### A2 路面定义更新后的重新训练

源文档要求在路面定义更新后重建缓存并重新训练，不从旧 scorer checkpoint 续训。

```bat
python scripts/data/train_a2_anchors.py --config configs/train/a2_scorer.yaml --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/A2_road_union
```

### 3.3 Diffusion 训练

训练前选择 YAML 中的 Loss：旧 Loss 使用 `training_scheme: goal_endpoint`，Anchor Loss 使用 `training_scheme: anchor_consistent`。修改后同步确认 checkpoint 保存路径，避免不同实验共用输出目录。

#### A0 训练

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a0_fixed.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_new_no_fuel
```

#### A1 训练

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/diffusion.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_new
```

#### A2 训练

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a2_adaptive.yaml ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new
```

### 3.4 Diffusion 续训

`--resume` 恢复模型、优化器、轮次、历史最佳验证损失和早停计数。`--max-epochs` 是总轮次上限；例如第 8 轮 checkpoint 会从第 9 轮继续。

#### A0 续训

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a0_fixed.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment/last.pt ^
  --auto-resume ^
  --max-epochs 60 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment
```

#### A1 续训

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/diffusion.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_anchor_assignment_new/last.pt ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_anchor_assignment_new
```

#### A2 续训

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a2_adaptive.yaml ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new/last.pt ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new
```

### 3.5 评估

`--stage anchors` 对应前四项指标；`--stage feasibility` 对应 Planning minADE 和 Pre-proj. Feas.；`--stage all` 对应六项指标，不执行迭代投影，Proj. Corr. 为 `--`。

#### A0/A1/A2：anchors 阶段

```bat
python evaluation/ablation/run_anchor.py --stage anchors --methods A0 A1 A2
```

#### A0/A1/A2：all 阶段

```bat
python evaluation/ablation/run_anchor.py ^
  --stage all ^
  --methods A0 A1 A2 ^
  --split test ^
  --checkpoint-a0 outputs/anchor_ablation/diffusion_ckpt/dual/A0_new/best_through_epoch_0045.pt ^
  --checkpoint-a1 outputs/anchor_ablation/diffusion_ckpt/dual/A1_new/best_through_epoch_0045.pt ^
  --checkpoint-a2 outputs/anchor_ablation/diffusion_ckpt/dual/A2_new/best_through_epoch_0045.pt ^
  --jtp-config configs/projection/jtp.yaml ^
  --num-workers 0
```

源笔记中的可选参数保持为注释，不加入有效命令：

```text
  <!-- --allow-trajectory-source-mismatch -->
```

#### 手动选择场景并绘图

```bat
python -m evaluation.ablation.anchor_ablation.manual_visualization ^
  --config configs/evaluation/anchor_manual_visualization.yaml
```

<a id="jtp-ablation"></a>

## 4. Joint Trajectory Projection Ablation

来源：[消融评估笔记](evaluation/ablation/README.md)。

### 4.1 训练准备

JTP 消融复用 [Anchor Ablation 的 Diffusion checkpoint](#anchor-ablation)。现有笔记没有独立的 JTP 训练命令，本节不新增训练过程。

### 4.2 评估

#### A0：3000 帧及约束分布

来源：`evaluation/ablation/README.md`。

```bat
python evaluation/ablation/run_jtp.py ^
  --config configs/evaluation/jtp_ablation.yaml ^
  --diffusion-config configs/train/ablation/diffusion_a0_fixed.yaml ^
  --jtp-config configs/projection/jtp.yaml ^
  --checkpoint outputs/anchor_ablation/diffusion_ckpt/dual/A0_new/best.pt ^
  --split test ^
  --num-frames 3000 ^
  --seeds "2" ^
  --workers 1 ^
  --worker-threads 1 ^
  --output-dir outputs/jtp_ablation/A0_frame_3000 ^
  --constraint-distributions
```

### 4.3 从已有评估结果重绘

#### 重绘 JTP 稳定性图

无需加载模型或重新评估，读取指定目录中的已有结果。

```bat
python evaluation/ablation/replot_jtp_stability.py ^
  --input-dir outputs/jtp_ablation/final_A0_frame_1000
```

<a id="compare"></a>

## 5. Comparative Evaluation of Platoon Motion Planning

来源：[训练笔记](scripts/training/README.md)、[Comparative Planning 模块说明](evaluation/comparative_planning/README.md)。

<a id="compare-training"></a>

### 5.1 训练

以下配置路径虽包含 `fuel_ablation`，这两条命令用于论文中的 TRACE 变体对比，保留原配置路径及 `outputs/compare/` 输出目录。

#### TRACE（K2-Fuel）

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/fuel_ablation/k2_fuel.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_steer061 ^
  --max-epochs 60 ^
  --device cuda ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/compare/k2_fuel_a1
```

续训：
python scripts/training/run_diffusion.py ^
  --config configs/train/fuel_ablation/k2_fuel.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_steer061 ^
  --max-epochs 60 ^
  --device cuda ^
  --auto-resume ^
  --resume G:/all_merge/outputs/compare/k2_fuel_a1/last.pt ^
  --output-dir G:/all_merge/outputs/compare/k2_fuel_a1

#### TRACE（K2+VT-CPFM）

```bat
python scripts/training/run_diffusion.py ^
  --config configs/train/fuel_ablation/k2_vt_cpfm.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_steer061 ^
  --max-epochs 60 ^
  --device cuda ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/compare/k2_vt_cpfm_a1
```

续训：
python scripts/training/run_diffusion.py ^
  --config configs/train/fuel_ablation/k2_vt_cpfm.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_steer061 ^
  --max-epochs 60 ^
  --device cuda ^
  --auto-resume ^
  --resume G:/all_merge/outputs/compare/k2_vt_cpfm_a1/last.pt ^
  --output-dir G:/all_merge/outputs/compare/k2_vt_cpfm_a1


#### Transfuser
自动续训：
python scripts\training\train_transfuser_ar.py ^
  --config configs\train\transfuser_ar.yaml ^
  --max-epochs 60 ^
  --auto-resume

续训：
python scripts/training/train_transfuser_ar.py ^
  --max-epochs 60 ^
  --auto-resume ^
  --resume G:/all_merge/outputs/compare/transfuser_ar/last.pt


### 5.2 评估

总 episode 数 = 方法数 × 载荷工况数 × 场景数 × `--episodes`。
默认四方法、三载荷、四场景、每组合十个种子，共 480 回合；仅选择两个 TRACE 方法时共 240 回合。
`--episodes 1` 表示每个组合运行一次。

可在评估命令后加 `--save-video`，保存每个回合的 highway 原生俯视视频。
首次使用在项目目录安装可选依赖：`python -m pip install -e ".[video]"`。
视频跟随整个车队，自动缩放，采用 1280×720、10 FPS、H.264 MP4，路径为
`<output-dir>/episodes/<method>/<physical_case>/<scenario>/seed_000.mp4`。
录制包含初始帧、warmup 和终止帧，因此视频比仿真时长约多 0.1 秒。
JSON 记录 `video_path`、`video_fps` 和 `video_frame_count`，运行清单记录录制设置。
录制增加运行总耗时；精确延迟基准建议关闭录制。
`--check-only --save-video` 检查依赖；`--aggregate-only` 不能与 `--save-video` 同用，历史结果需重新运行才能录制原生视频。

仅录制主工况弯道、两个方法各一个回合：

```bat
python -m evaluation.comparative_planning.runner ^
  --methods trace_k2_fuel,trace_k2_vt_cpfm ^
  --checkpoint-k2-fuel G:/all_merge/outputs/compare/k2_fuel/best.pt ^
  --checkpoint-k2-vt-cpfm G:/all_merge/outputs/compare/k2_vt_cpfm/best.pt ^
  --scenarios curved ^
  --figure-scenarios curved ^
  --physical-cases L4_MU08-Fuel ^
  --episodes 1 ^
  --save-video ^
  --output-dir G:/all_merge/outputs/compare/video_smoke
```

模块说明：[Comparative Planning README](evaluation/comparative_planning/README.md)。

#### 直接评估4个对比模型
```bat
python -m evaluation.comparative_planning.runner ^
  --eval-config evaluation/comparative_planning/config.yaml ^
  --checkpoint-k2-fuel G:/all_merge/outputs/compare/k2_fuel_a1/best.pt ^
  --checkpoint-k2-vt-cpfm G:/all_merge/outputs/compare/k2_vt_cpfm_a1/best.pt ^
  --checkpoint-transfuser-ar G:/all_merge/outputs/compare/transfuser_ar/best.pt ^
  --output-dir G:/all_merge/outputs/compare/evaluation_pure_pursuit
```

#### 4模型smoke评估
python -m evaluation.comparative_planning.runner ^
  --eval-config evaluation/comparative_planning/config.yaml ^
  --checkpoint-k2-fuel G:/all_merge/outputs/compare/k2_fuel/best.pt ^
  --checkpoint-k2-vt-cpfm G:/all_merge/outputs/compare/k2_vt_cpfm/best.pt ^
  --checkpoint-transfuser-ar G:/all_merge/outputs/compare/transfuser_ar/best.pt ^
  --scenarios straight,curved,merge_in,merge_out ^
  --physical-cases L4_MU08-Fuel ^
  --episodes 1 ^
  --seed-start 0 ^
  --figure-seed 0 ^
  --duration 5 ^
  --output-dir G:/all_merge/outputs/compare/evaluation_smoke

#### 只评估两个模型
python -m evaluation.comparative_planning.runner ^
  --eval-config evaluation/comparative_planning/config.yaml ^
  --methods trace_k2_fuel,trace_k2_vt_cpfm ^
  --checkpoint-k2-fuel G:/all_merge/outputs/compare/k2_fuel/best.pt ^
  --checkpoint-k2-vt-cpfm G:/all_merge/outputs/compare/k2_vt_cpfm/best.pt ^
  --no-jtp ^
  --output-dir G:/all_merge/outputs/compare/evaluation_no_jtp

#### baseline 2: Transfuser训练命令
python scripts\training\train_transfuser_ar.py ^
  --config configs/train/transfuser_ar.yaml




#### TransFuser-AR auto-resume

Run from `all_merge`:

```powershell
# Start from scratch; requires a clean output directory.
python scripts/training/train_transfuser_ar.py --config configs/train/transfuser_ar.yaml --auto-resume

# Resume an existing run with automatic restart.
python scripts/training/train_transfuser_ar.py --config configs/train/transfuser_ar.yaml --auto-resume --resume G:/all_merge/outputs/compare/transfuser_ar/last.pt
```

Retries use fixed YAML/CLI parameters from this invocation's `auto_resume_run.json`. Failed workers restart after 10 seconds from the latest saved epoch; three consecutive failures without epoch progress stop the run. Normal completion, patience early stopping, and Ctrl+C do not restart. Manual `--resume` still uses current YAML/CLI settings.

#### 同条件 Polynomial 专家对照

`evaluation.comparative_planning.runner` 自动追加与所选方法相同场景、种子、载荷、预热和时域的 Polynomial 专家回合。专家沿用数据采集时的原始规划器与控制器，无需模型 checkpoint。

原四方法结果仍写入 `paper_results/`，不改变其油耗共同样本集合。包含专家的同样本对照写入 `expert_reference/`（JSON、CSV、LaTeX）；`expert_only_summary.json` 另给出专家自身有效回合统计，其油耗样本可能不同。原始专家回合位于 `episodes/expert_polynomial/`。

仅检查专家时可运行：

```cmd
python -m evaluation.comparative_planning.runner --methods expert_polynomial --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/expert_reference_smoke
```

`--aggregate-only` 现在也要求同条件专家回合已存在。专家对照用于检查场景下的教师策略质量，不能替代对历史训练标签与筛选记录的审查。
