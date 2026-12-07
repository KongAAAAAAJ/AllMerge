# 单独评估 K2
python highway_env/vehicle/koopman/scripts/run_evaluation.py evaluate --model K2 --split test

# 对比全部六个模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test

# 只对比指定模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test --models EDMDc K0 K1-P K1-F K2

# Koopman动力学数据集采集
python highway_env/vehicle/koopman/scripts/run_dataset.py collect

# 训练 K2-Fuel Direct V2
configs/koopman/experiment.yaml 中启用 `model.fuel.enabled`，并设置估计柴油密度 `fuel_density_kg_per_l`。Fuel Rate 标签由采集阶段的 kg/s 转换为 L/s，模型直接预测 L/s，不再在推理阶段查询 Fuel Rate Map。

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda


# 训练koopman k2模型，不包含fuel标签
experiment.yaml 中修改为：

model:
  fuel:
    enabled: false

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda --outputs G:/all_merge/outputs/koopman/checkpoints/v0

## K2-Fuel Direct Prediction V2

K2-Fuel retains the K2 Koopman dynamics and predicts fuel rate with a trainable direct head. The TruckSim Fuel Rate Map is used only to generate offline supervision during dataset collection; it is not loaded by the trained model at inference. Fuel labels stored in the dataset remain in kg/s and kg, and the training objective converts them to L/s and L using the estimated density configured in `model.fuel.fuel_density_kg_per_l` (0.84 kg/L by default). Model outputs are `fuel_rate_lps`, `fuel_volume_l`, and `cumulative_fuel_l`.
