# 四模型统一评价 V4：开环规划 + 闭环物理验证

在已应用 20261222 V2 和 20261223 V3 的工程根目录覆盖本包。保持模型权重、训练损失权重、候选排序、JTP、TruckSim 与原终止条件不变。默认使用上一轮 A1 checkpoints 和 Pure Pursuit（12 m / 0.2 s）。请在 config.yaml 中核对源训练数据目录、checkpoint、输出目录。

## 正式指标

- 开环：同一独立专家测试集中同步的三车初始状态，每种方法独立规划未来 40 个 0.1 s 节点。辅助 ADE/FDE 对比真实专家执行轨迹；CFR 使用规划车 OBB 对共同真实背景车未来 OBB 及其他受控车规划 OBB，逐节点统计；RDFR 使用车辆中心与完整道路区域并集；Footprint RDFR 仅作为辅助几何诊断。碰撞/越界不截断预测节点。Average Velocity 统一由位置差计算，Progress Speed 使用固定目标道路弧长，Travel Distance 为每个样本单车平均 4 s 累计距离。
- 开环耗时按头车单独调用计量，每种方法预热 10 次后，每个样本计时一次。总耗时等于同步后的规划调用时间减去风险评价与诊断、候选轨迹评分时间。两项后处理仍执行。TRACE 的 JTP 耗时包含投影和结果应用，扩散生成包含场景编码和 DDIM，Koopman 推理排除 JTP 内部调用。总耗时还包含其他规划开销。Apollo EM 和 TransFuser-AR 只报告总耗时。
- 每种方法的 `manifest.json` 中，`latency_means` 保存本次全部样本的平均耗时（ms）。`samples.csv` 保留逐样本计时，含核对总耗时所需的 `runtime_ms`、`risk_ms` 和 `selection_ms`。旧版三车计时无法换算成单车指标，重绘时相应列留空。
- 闭环：主表取实际横摆角速度、质心侧偏角、侧倾角、LTR、CSVFR、累计燃油与 FC；共同执行时间窗口及实际覆盖率保留，原车身越界终止不变。FuelRate Map + 实测 RPM + 实际施加油门保持不变。闭环 CFR/RDFR/效率及场景图作为诊断保留。
- 原始专家数据不保存背景车完整未来真值，故新增独立测试集采集，不重写训练集。测试采集核对 config 中 source_training_dataset 的实际 seed；如实际训练数据源不同，必须先修改路径。默认每个场景/载荷尝试 10 个独立专家 episode，时长 12 s，按完整未来窗口选择，每个 episode 间隔 5 帧、至多 8 个同步规划样本；保留采集失败覆盖记录。所有方法完全共享相同测试样本。真实未来只供评价，不供推理。冻结背景真值并不模拟其他车辆对被评估方法的反应。
- TRACE 原 Cartesian CV 已替换为共享 Frenet CV：当前观测匹配道路中心线，保持横向偏置，沿弧长推进，更新航向；连接车道按道路拓扑与几何连续性确定；预览范围以外使用端点切线延伸。无未来真值泄漏，受控车协同意图接口不变。训练 Background Collision/TTC 也使用该预测，Loss 权重及公式未改变。现有权重未重新训练。Apollo、AR 原算法保持不变。

## Windows CMD 小规模验证

```bat
cd /d D:\KONG_Files\AllMerge\all_merge
python -m evaluation.comparative_planning.runner --check-only
python -m evaluation.comparative_planning.open_loop_data --episodes 3 --physical-cases L4_MU08-Fuel --output-dir G:/all_merge/outputs/compare/expert_test_v4_smoke
python -m evaluation.comparative_planning.open_loop --dataset-root G:/all_merge/outputs/compare/expert_test_v4_smoke --physical-cases L4_MU08-Fuel --samples-per-episode 1 --output-dir G:/all_merge/outputs/compare/open_loop_v4_smoke
python -m evaluation.comparative_planning.runner --physical-cases L4_MU08-Fuel --episodes 1 --open-loop-root G:/all_merge/outputs/compare/open_loop_v4_smoke --output-dir G:/all_merge/outputs/compare/evaluation_v4_smoke
```

如果某个场景未获得完整 4 s 专家未来窗口，采集会明确报错；检查专家运行质量并增加独立尝试次数。不要用 CV 代替真实未来。测试集与开环输出使用新目录，不覆盖已有结果。

## 正式评估

```bat
python -m evaluation.comparative_planning.open_loop_data
python -m evaluation.comparative_planning.open_loop
python -m evaluation.comparative_planning.runner
```

配置默认路径：expert_test_v4、open_loop_v4、evaluation_v4，均位于 G:/all_merge/outputs/compare。已有同版本闭环结果可用 `runner --aggregate-only --output-dir ... --open-loop-root ...` 汇总。仅需先运行物理验证时显式使用 `--closed-loop-only`，规划主表字段留空，不以闭环值代替。V4 主表只接受完整配对、同模型哈希、同专家未来与 40 节点结果。

## 输出

测试集 episodes/ + truth/ + manifest.json；开环每方法 manifest.json、samples.csv、frames.csv、predictions.npz；闭环 episodes/、frames.csv、run_manifest.json；paper_results 下 paper_metrics.csv、open_loop_metrics.csv、closed_loop_metrics.csv、scenario/payload 表、comparison_summary.json、LaTeX、报告和图。开环统计图使用预测节点/样本；代表性场景图仍是闭环执行诊断。

## 验证限制

32 项选定单元/统计测试通过。完整 Apollo QP 和 Gymnasium 场景测试受环境依赖缺失限制；本环境没有真实训练 checkpoint 和 Windows TruckSim，未执行真实测试集采集及四模型端到端推理。先在本地运行小规模验证。Frenet 道路匹配及预览末端外推仍需在本地实测。

## 主表调整（V4 reporting update）

主表包含 CFR、Non-curved CFR、Intertruck CFR、Center RDFR、纵/横向 jerk RMS、Average Velocity、Yaw Rate、Sideslip、Roll、LTR、CSVFR、Total Fuel、Per-truck FC、Total Latency、Anchor Generation、JTP、Diffusion 和 Koopman，共 19 项。稳定性响应取每帧三车最大绝对值后对共同有效闭环帧取均值，CSVFR 保留原分场景宏平均。仅稳定性与燃油指标来自闭环，五项耗时均取主工况下所选场景的开环单车调用均值。Footprint RDFR、Progress Speed、Travel Distance 仍作为辅助诊断；jerk 为开环离散位置三阶差分的 RMS，排除前两个不完整节点。ADE/FDE 不再出现在主表，保留在 expert_accuracy_metrics.csv、原始开环/分工况统计、comparison_summary.json 与辅助图中。paper_metrics.csv 仅含主表列，完整主工况统计转存 paper_diagnostics.csv。Non-curved CFR 仅汇总 straight、merge_in、merge_out 的开环预测节点，Intertruck CFR 在所有场景中按任意编队内部矩形重叠逐帧计数。两者均以对应有效预测节点数为分母，不按场景等权平均；没有有效节点则留空。背景碰撞率、LTR、执行覆盖率等诊断保留。safety_metrics_by_payload.csv 输出各载荷的三项 CFR 及非弯道分母和碰撞帧数。

仅更新已有 V4 结果的表格，不重新采集、推理或运行 TruckSim（使用新目录避免覆盖旧报告）：

```bat
python -m evaluation.comparative_planning.replot --tables-only ^
  --summary G:/all_merge/outputs/compare/evaluation_v4/paper_results/comparison_summary.json ^
  --output-dir G:/all_merge/outputs/compare/evaluation_v4/paper_tables_updated
```

完整报告仍可通过原 runner --aggregate-only 生成。原评价协议、数据和模型不变。
