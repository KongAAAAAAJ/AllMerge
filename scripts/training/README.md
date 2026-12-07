# Anchor Ablation训练：
## A1/A2 共享候选池缓存
python scripts/data/build_anchor_candidate_cache.py ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --workers 4

## 修改yaml配置：
旧Loss: training_scheme: goal_endpoint
or
新的Anchor Loss: training_scheme: anchor_consistent
## 改yaml后记得改ckpt保存路径

## Diffusion 训练命令 A0：
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a0_fixed.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_new_no_fuel

## Diffusion 训练命令 A1：
python scripts/training/run_diffusion.py ^
  --config configs/train/diffusion.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_new

## Diffusion 训练命令 A2：
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a2_adaptive.yaml ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new

## Diffusion 训练命令 A3：
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a3_dynamic.yaml ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A3_assignment_new

## 从已保存的 A0 checkpoint 续训：
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a0_fixed.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment/last.pt ^
  --auto-resume ^
  --max-epochs 60 ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A0_anchor_assignment

## 从已保存的 A1 checkpoint 续训：
python scripts/training/run_diffusion.py ^
  --config configs/train/diffusion.yaml ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_anchor_assignment_new/last.pt ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A1_anchor_assignment_new

## 从已保存的 A2 checkpoint 续训：
python scripts/training/run_diffusion.py ^
  --config configs/train/ablation/diffusion_a2_adaptive.yaml ^
  --anchor-cache-dir G:/all_merge/outputs/anchor_ablation/cache_candidates_parallel ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --resume G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new/last.pt ^
  --max-epochs 60 ^
  --auto-resume ^
  --output-dir G:/all_merge/outputs/anchor_ablation/diffusion_ckpt/dual/A2_new

--resume 恢复模型、优化器、轮次、历史最佳验证损失和早停计数。
--max-epochs 是总轮次上限；第 8 轮 checkpoint 会从第 9 轮继续。




# Fuel Ablation训练：
## 训练K2：无燃油优化
python scripts/training/run_diffusion.py --config configs/train/fuel_ablation/k2.yaml --device cuda ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume


## K2 + VT-CPFM：独立燃油模型
python scripts/training/run_diffusion.py --config configs/train/fuel_ablation/k2_vt_cpfm.yaml --device cuda ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume


## K2-Fuel：主实验
python scripts/training/run_diffusion.py --config configs/train/fuel_ablation/k2_fuel.yaml --device cuda ^
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k ^
  --max-epochs 60 ^
  --auto-resume

