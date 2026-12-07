# Ablation 1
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



# Ablation 2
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

## 从评估数据重绘 JTP 稳定性图

无需模型或重新评估，在 `all_merge` 目录运行：

python evaluation/ablation/replot_jtp_stability.py ^
  --input-dir outputs/jtp_ablation/final_A0_frame_1000


# Ablation 3
## Fuel Ablation：K2-Fuel  /  K2 + VT-CPFM  /  K2
三模型统一评估命令：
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

  
python evaluation/ablation/run_fuel_aware.py ^
  --config configs/train/fuel_ablation/base.yaml ^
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




