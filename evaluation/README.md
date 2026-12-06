Fuel Ablation评估命令：
python evaluation/ablation/run_fuel_aware.py ^
  --config configs/train/fuel_ablation/base.yaml ^
  --checkpoint K2=outputs\fuel_ablation\k2\best.pt ^
  --checkpoint K2_VT_CPFM=outputs\fuel_ablation\k2_vt_cpfm\best.pt ^
  --checkpoint K2_FUEL=outputs\fuel_ablation\k2_fuel\best.pt ^
  --split test ^
  --payloads "0,3500,7000" ^
  --seeds "0,1,2,3,4" ^
  --output-dir outputs\fuel_ablation\evaluation


JTP Ablation评估命令：
python evaluation/ablation/run_jtp.py ^
  --checkpoint outputs\fuel_ablation\F0\best.pt ^
  --split test ^
  --num-frames 100 ^
  --seeds 0,1,2,3,4 ^
  --output-dir outputs\jtp_ablation\formal_100x5_v2