## Anchor Ablation，评估A0 A1 A2命令：
开环指标：
python evaluation/ablation/run_anchor.py --stage anchors --methods A0 A1 A2
开环 + 闭环指标：
python evaluation/ablation/run_anchor.py ^
  --stage all ^
  --methods A0 A1 A2 ^
  --split test ^
  --checkpoint-a0 outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment_new/best_through_epoch_0045.pt ^
  --checkpoint-a1 outputs/anchor_ablation/diffusion_ckpt/dual/A1_anchor_assignment_new/best_through_epoch_0045.pt ^
  --checkpoint-a2 outputs/anchor_ablation/diffusion_ckpt/dual/A2_anchor_assignment_new/best_through_epoch_0045.pt ^
  --jtp-config configs/projection/jtp.yaml ^
  --num-workers 0
  <!-- --allow-trajectory-source-mismatch -->

  --stage anchors 前四项指标      --stage feasibility Planning minADE 和 Pre-proj. Feas.      --stage all 六项指标；不执行迭代投影，Proj. Corr. 为 --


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


## Fuel Ablation，评估燃油loss消融：
python evaluation/ablation/run_fuel_aware.py ^
  --config configs/train/diffusion.yaml ^
  --checkpoint F0=outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment/best.pt ^
  --checkpoint F3=outputs/anchor_ablation/diffusion_ckpt/dual/A0_new/best.pt ^
  --paper-ours F3 ^
  --split test ^
  --num-samples 0 ^
  --payloads "0,3500,7000" ^
  --seeds "0,1,2,3,4" ^
  --batch-size 16 ^
  --num-workers 0 ^
  --device cuda ^
  --output-dir outputs/fuel_ablation/test_A0

Fuel evaluation: F0/F1/F2/F3 are comparison labels and do not constrain fuel/progress training weights. Each checkpoint uses the inference selection policy resolved by the existing loader (candidate_score or goal_endpoint); legacy policies may be migrated by that loader. The evaluator retains trajectory/LTR, model/K2 compatibility, fuel calibration, and non-F0 progress-threshold checks. checkpoint_info in evaluation_manifest.json records training_loss_config and the resolved mode_selection. The command above compares A0_anchor_assignment with A0_new; this is a comparison of training schemes rather than an isolated fuel-loss ablation. For a smoke run, use --num-samples 3 --seeds 0 and a separate --output-dir.
