# koopman训练
## 单独评估 K2
python highway_env/vehicle/koopman/scripts/run_evaluation.py evaluate --model K2 --split test

## 对比全部六个模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test

## 只对比指定模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test --models EDMDc K0 K1-P K1-F K2

## koopman fuel 评估
```bat
python highway_env/vehicle/koopman/scripts/run_fuel_validation.py --split test --device cuda ^
  --standard-k2 "G:/all_merge/outputs/koopman/checkpoints/v0/k2/best.pt" ^
  --k2-fuel "G:/all_merge/outputs/koopman/checkpoints/v2_direct_fuel/k2/best.pt" ^
  --output "G:/all_merge/outputs/koopman/evaluation/v2"
```



# koopman数据采集
## Koopman动力学数据集采集
python highway_env/vehicle/koopman/scripts/run_dataset.py collect



# koopman评估
## 训练 K2-Fuel Direct V2
configs/koopman/experiment.yaml 中启用 `model.fuel.enabled`，并设置估计柴油密度 `fuel_density_kg_per_l`。Fuel Rate 标签由采集阶段的 kg/s 转换为 L/s，模型直接预测 L/s，不再在推理阶段查询 Fuel Rate Map。

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda


## 训练koopman k2模型，不包含fuel标签
experiment.yaml 中修改为：

model:
  fuel:
    enabled: false

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda --outputs G:/all_merge/outputs/koopman/checkpoints/v0
