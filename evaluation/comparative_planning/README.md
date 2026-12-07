# TRACE Comparative Evaluation

## 配置与模型检查
python -m evaluation.comparative_planning.runner --check-only

## 冒烟测试
python -m evaluation.comparative_planning.runner ^
  --scenarios straight ^
  --physical-cases L4_MU08-Fuel ^
  --episodes 1 ^
  --seed-start 0 ^
  --figure-scenarios straight ^
  --output-dir outputs/evaluation/comparative_planning_smoke

## 正式评估
python -m evaluation.comparative_planning.runner ^
  --episodes 10 ^
  --seed-start 0


## 从已有结果重新生成表格与图
python -m evaluation.comparative_planning.runner ^
  --aggregate-only ^
  --episodes 10 ^
  --seed-start 0