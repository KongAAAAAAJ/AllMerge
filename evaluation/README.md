Fuel Ablation评估命令：
python evaluation/ablation/run_fuel_aware.py ^
  --config configs/train/diffusion.yaml ^
  --checkpoint F0=G:/all_merge/outputs/fuel_ablation/F0/best.pt ^
  --checkpoint F3=G:/all_merge/outputs/fuel_ablation/F3/best.pt ^
  --split test


JTP Ablation评估命令：
python evaluation/ablation/run_jtp.py ^
  --checkpoint G:/all_merge/outputs/fuel_ablation/F0/best.pt ^
  --split test ^
  --num-frames 100 ^
  --seeds 0,1,2,3,4 ^
  --output-dir G:/all_merge/outputs/jtp_ablation/formal_100x5_v2