# 单独评估 K2
python highway_env/vehicle/koopman/scripts/run_evaluation.py evaluate --model K2 --split test

# 对比全部六个模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test

# 只对比指定模型
python highway_env/vehicle/koopman/scripts/run_evaluation.py compare --split test --models EDMDc K0 K1-P K1-F K2

# Koopman动力学数据集采集
python highway_env/vehicle/koopman/scripts/run_dataset.py collect
