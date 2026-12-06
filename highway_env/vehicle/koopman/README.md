# 单独评估 K2
python highway_env/vehicle/koopman/scripts/run_evaluation.py evaluate --model K2 --split test

# 对比全部六个模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test

# 只对比指定模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test --models EDMDc K0 K1-P K1-F K2

# Koopman动力学数据集采集
python highway_env/vehicle/koopman/scripts/run_dataset.py collect

# 训练koopman k2-fuel模型
experiment.yaml 中修改为：

model:
  fuel:
    enabled: true

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda --outputs G:/all_merge/outputs/koopman/checkpoints/v1_fuel


# 训练koopman k2模型，不包含fuel标签
experiment.yaml 中修改为：

model:
  fuel:
    enabled: false

执行：
python highway_env/vehicle/koopman/scripts/run_training.py train --model K2 --device cuda --outputs G:/all_merge/outputs/koopman/checkpoints/v0
