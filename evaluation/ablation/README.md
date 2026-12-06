## Anchor Ablation，评估A0 A1 A2命令：
开环指标：
python evaluation/ablation/run_anchor.py --stage anchors --methods A0 A1 A2
开环 + 闭环指标：
python evaluation/ablation/run_anchor.py ^
  --stage all ^
  --methods A0 A1 A2 ^
  --split test ^
  --checkpoint-a0 outputs/anchor_ablation/diffusion_ckpt/dual/A0_new/best_through_epoch_0045.pt ^
  --checkpoint-a1 outputs/anchor_ablation/diffusion_ckpt/dual/A1_new/best_through_epoch_0045.pt ^
  --checkpoint-a2 outputs/anchor_ablation/diffusion_ckpt/dual/A2_new/best_through_epoch_0045.pt ^
  --jtp-config configs/projection/jtp.yaml ^
  --num-workers 0
  <!-- --allow-trajectory-source-mismatch -->

  --stage anchors 前四项指标      --stage feasibility Planning minADE 和 Pre-proj. Feas.      --stage all 六项指标；不执行迭代投影，Proj. Corr. 为 --

## 手动选场景绘制场景图
python -m evaluation.ablation.anchor_ablation.manual_visualization ^
  --config configs/evaluation/anchor_manual_visualization.yaml


## JTP Ablation，评估投影前后模型命令：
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


## Fuel Ablation：K2-Fuel / K2 + VT-CPFM / K2

三组方法使用同一 Anchor-Consistent 规划训练架构：

- `K2_FUEL`：主实验，使用带原生燃油 Readout 的冻结 K2-Fuel 执行模型。
- `K2_VT_CPFM`：独立燃油模型消融，使用普通冻结 K2 和 VT-CPFM 相对燃油目标。
- `K2`：无燃油优化基线，使用与 `K2_VT_CPFM` 完全相同的普通 K2 Checkpoint。

训练配置：

```bat
python -m highway_env.planner.diffusion.training.control --config configs/train/fuel_ablation/k2.yaml
python -m highway_env.planner.diffusion.training.control --config configs/train/fuel_ablation/k2_vt_cpfm.yaml
python -m highway_env.planner.diffusion.training.control --config configs/train/fuel_ablation/k2_fuel.yaml
```

`K2_FUEL` 训练前需准备 Stage 2 v2 训练得到的 fuel-enabled K2 Checkpoint：
`G:/all_merge/outputs/koopman/checkpoints/v1_fuel/k2/best.pt`。生成该模型时，Stage 2 配置中的
`model.fuel.enabled` 必须为 `true`。普通 K2 Checkpoint 为
`G:/all_merge/outputs/koopman/checkpoints/v0/k2/best.pt`。K2-Fuel 与普通 K2 应使用相同的数据划分和归一化统计；
评估器会检查模型结构与归一化签名。三个规划模型使用相同数据、随机种子和 Anchor 配置。

统一评估命令：

```bat
python evaluation/ablation/run_fuel_aware.py ^
  --config configs/train/fuel_ablation/base.yaml ^
  --checkpoint K2=G:/all_merge/outputs/fuel_ablation/k2/best.pt ^
  --checkpoint K2_VT_CPFM=G:/all_merge/outputs/fuel_ablation/k2_vt_cpfm/best.pt ^
  --checkpoint K2_FUEL=G:/all_merge/outputs/fuel_ablation/k2_fuel/best.pt ^
  --split test ^
  --num-samples 0 ^
  --payloads "0,3500,7000" ^
  --seeds "0,1,2,3,4" ^
  --batch-size 16 ^
  --num-workers 0 ^
  --device cuda ^
  --output-dir G:/all_merge/outputs/fuel_ablation/evaluation
```

`K2` 与 `K2_VT_CPFM` 的执行 Checkpoint 必须相同。候选选择阶段统一关闭燃油偏好，三组结果均使用相同 VT-CPFM 计算 L/100 km 和 L/4 s；`K2_FUEL` 额外在逐样本 CSV 中记录原生燃油预测 kg。

输出包括三方法、三载荷的 LaTeX 表格，速度与轨迹对比图，以及统一 VT-CPFM 累计燃油曲线。


## 从评估数据重绘 JTP 稳定性图

无需模型或重新评估，在 `all_merge` 目录运行：

python evaluation/ablation/replot_jtp_stability.py ^
  --input-dir outputs/jtp_ablation/final_A0_frame_1000

