## 采集专家数据命令（新）：
python scripts\data\collect_expert_dataset.py ^
  --config configs\data\expert_collection.yaml ^
  --dataset-name expert_trucksim_dual_100k_largeCons ^
  --scenario all ^
  --target-samples 100000 ^
  --duration 12 ^
  --max-episodes 10000 ^
  --resume

## 构建 A0 anchor 命令：
python scripts/data/build_a0_fixed_anchors.py --max-accel-mps2 2.5 --max-steer-rad 0.08 ^
--dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
--output G:/all_merge/outputs/anchor_ablation/ckpt/dual/A0_anchors/A0_control_anchors.npz

## 构建 A1 anchoor：
A1 在 diffusion 训练、开环/闭环推理及消融评估时根据 raw 场景在线生成，无需单独构建或保存锚点库。数量读取 diffusion.yaml 的 control.model.num_modes，生成参数位于 configs/anchors/a1.yaml。

## 训练 A2 anchor 命令：
python scripts/data/train_a2_anchors.py ^
  --config configs/train/a2_scorer.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 30 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/dual/cache_A2 ^
  --precompute-workers 4

## A2 续训：
python scripts/data/train_a2_anchors.py ^
  --config configs/train/a2_scorer.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 30 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/dual/cache_A2 ^
  --precompute-workers 4 ^
  --resume G:/all_merge/outputs/anchor_ablation/ckpt/dual/A2_anchors/last.pt


## 构建A3 anchor 命令：
python scripts/data/train_a2_anchors.py ^
  --config configs/train/a3_scorer.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 30 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/ckpt/dual/A3_anchors ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/dual/cache_A3 ^
  --precompute-workers 4
  <!-- --resume G:/all_merge/outputs/anchor_ablation/ckpt/dual/A3_anchors/last.pt -->
