# TRACE 多模态规划评价与可视化

## V6 指定四个场景单独定稿

在 `all_merge` 运行 `python -m evaluation.comparative_planning.multimodal --v6 --final-only`。默认读取 [final_cases.json](final_cases.json)，也可以用 `--case-list` 提供同格式的四行清单。每行用场景、工况、archive_index 和从 0 开始的 vehicle_index 唯一匹配已有主图或备选图。顺序为直道、弯道、汇入、驶出。该命令复用已完成的 V6、对应的预测和指标档案及原始测试集，校验来源后单独生成定稿，保留原 V6 主图和图册。

输出包括 `figures/final.pdf`、独立目录 `final/` 与便于转移的 `final.zip`。在解压后的 final 目录执行 `python load_scene.py`，仅需 NumPy。各场景的 `scene.pdf` 带有工况、卡车和 Sample 标识，`scene.json` 可追溯原回合、起始帧和模型信息。详见[回放说明](final_readme.md)。

## V6 全测试工况选图

在 `all_merge` 根目录、`offpolicyEnv` 环境运行。第一条命令复用已完成的工况，按需补充缺失的预测与离线评估，第二条仅从完整缓存重新筛选绘图。

```bat
python -m evaluation.comparative_planning.multimodal --v6
python -m evaluation.comparative_planning.multimodal --v6 --replot
```

默认读取 `multimodal_v2` 及其所指向的 L4 全帧档案。L0、L8 的预测和评价分别保存在 `G:/all_merge/outputs/compare/multimodal_v6/archives/<工况>/v1` 和 `v2`。各工况的帧步长为 1，遍历固定测试集全部已接受回合。程序核对测试集、模型、推理种子、JTP、评价协议及每个回合的单车样本数。若中断，重新运行第一条命令即可复用已完成的工况。可通过 `--source-dir` 指定参考 V2 结果，`--output-dir` 指定 V6 目录。切换输出目录时未缓存的新工况需要补算。

### 评分及数量

同类场景合并所选载荷后，按 V5 的基础池规则计算横向和速度百分位。调和平均、分级和总分公式沿用 V5。相同分级优先总分高者，再比较可行条数，最后用工况、档案索引、车辆编号稳定排序。汇入允许已在目标车道，保留换道状态供回查。每类单独保留一组主图，默认另选 32 组备选，最低 30 组。不同载荷不设配额。V6 图示为定性展示，V4 统计表仍为 L4 全量结果。

参数在 `multimodal_v6`。评分和常规去重继承 `multimodal_v5.selection`，可在 `multimodal_v6.selection` 覆盖同名字段。数量由 `target_alternatives` 和 `minimum_alternatives` 控制。每组在索引中标出实际入选阶段 `selection_stage`。

1. 对每个工况和回合优先选取一例，排名第一例作为主图。
2. 补充满足 V5 运动差异和帧间隔要求的样本，每回合最多三例。
3. 将每回合上限调至五例，同车最小间隔调至两帧，保留运动差异要求。
4. 取消百分位下限，仍要求至少五条可行候选。
5. 前四轮仍少于最低备选数时，才允许四条可行候选的 D 级案例。

同一工况同一回合的同一帧最多一辆车。各阶段均保留编队安全、最终任务可行、统一参考及 DAR 条件。若仍有缺额，报告注明缺额，命令返回失败状态。

### 图册和更换主图

打开 V6 的 `report.md` 可访问主图、四本备选图册和各案例独立 PDF。每页至多四行，主图不重复进入图册。`selection/selection_summary.csv` 按工况和场景统计入选阶段和可行数量分布。`case_ranking.csv` 含全部单车样本，`case_index.csv` 含入选案例的工况、页码、行号与路径。索引中的 `archive_index` 是本工况原始 Sample 编号，`vehicle_index` 从 0 开始，图中的 Truck 从 1 开始。

可从 `selection/alternative_cases.json` 中挑选条目，另存为 JSON 数组 `my_v6_cases.json`。保留 `scenario`、`physical_case`、`archive_index`、`vehicle_index` 四个字段即可。每类最多指定一例，未指定的场景保持自动首选。

```bat
python -m evaluation.comparative_planning.multimodal --v6 --replot --case-list my_v6_cases.json
```

指定案例与原首选互换，备选数保持不变。去掉 `--case-list` 重新生成可恢复自动主图。

## V5 论文场景图与备选图册

从 `all_merge` 根目录使用 `offpolicyEnv`。V5 校验 V2 manifest 所指向的 V1 预测档案与样本索引，按帧、车辆、模式编号核对 V2 可行性记录，仅为入选案例重建 Frenet 横向偏移并复核两项分散度。无需推理。图中展示全部十条名义候选及最终轨迹。论文统计表仍使用 V4 全量数据。

```bat
python -m evaluation.comparative_planning.multimodal --v5
python -m evaluation.comparative_planning.multimodal --v5 --replot
```

默认读取 `G:/all_merge/outputs/compare/multimodal_v2`，输出至同级 `multimodal_v5`。支持 `--source-dir` 和 `--output-dir`。修改筛选配置重新选图时建议指定新的输出目录，以便比较不同图册。仅切换主图用 `--replot` 即可。

### 评分与去重

1. 每个工况和场景独立筛选。要求编队最终环境安全、代表车最终任务可行、统一 Frenet 参考有效、10 条有效候选且至少有一对符合 DAR。直道、弯道和驶出还要求存在换道请求且最终进入时间大于零。汇入场景允许已位于目标车道，图中沿用场景名，索引保留 `change_required` 和 `final_entry_s`。
2. 在上述基础池中，按任务可行候选对在 40 个未来时刻的平均横向偏移绝对差和平均纵向速度绝对差，分别计算升序百分位 $L,V$。并列取平均名次，除以池内样本数。两者均须达到 0.15。使用调和平均 $B=2LV/(L+V)$，总分 $S=0.55 M_f/10+0.45 B$，$M_f$ 是任务可行候选条数。该分数只用于选图。
3. 依次优先 A 级（8–10 条）、B 级（6–7 条）、C 级（5 条），其余不入选。级内按分数、可行条数从高到低，再按 `archive_index`、`vehicle_index` 从低到高。默认各组第一名进入主图。所有阈值、权重和上限见 `multimodal_v5.selection`。
4. 图册先覆盖不同回合，再按排名补充。每类最多 20 例（含主图），每回合最多 3 例，同一帧仅选一辆车。同车同回合与每个既有案例须相隔至少 4 帧，且满足横向分散度相差至少 0.1 m、速度分散度相差至少 0.3 m/s、可行条数相差至少 2 条中的任一项。合格数量不足时不补齐。

### 选用备选案例

从 `report.md` 进入主图、各类图册或单例 PDF。图册每页至多 4 例。`selection/case_index.csv` 给出页码、行号、单例路径和评分。`case_ranking.csv` 记录所有样本及排除原因。`selected_cases.json` 和 `alternative_cases.json` 分别记录主图、其余图册案例。图中的 Sample 对应 `archive_index`，Truck 对应从零起算的 `vehicle_index` 加一。

可复制 `selected_cases.json` 并替换为同组图册案例，或仅指定要变更的场景。清单采用 JSON 数组，例如将弯道替换为 Sample 552、Truck 3。

```json
[{"physical_case":"L4_MU08-Fuel","scenario":"curved","archive_index":552,"vehicle_index":2}]
```

```bat
python -m evaluation.comparative_planning.multimodal --v5 --replot --case-list my_cases.json
```

清单只覆盖主图，未列出的组仍取第一名。重复的组和不在图册中的案例会报错。去掉 `--case-list` 重新运行即可恢复自动主图。

## V4 论文表格：按可行候选数量统计覆盖率

在 `all_merge` 根目录使用 `offpolicyEnv`。首次运行第一条，更新已有 V4 表格时运行第二条。

```bat
python -m evaluation.comparative_planning.multimodal --v4
python -m evaluation.comparative_planning.multimodal --v4 --replot
```

从 `G:/all_merge/outputs/compare/multimodal_v2` 读取 manifest 和 metrics 下的 candidate_metrics、sample_metrics、scenario_metrics 三份 CSV，输出到同级 `multimodal_v4`。可用 `--source-dir`、`--output-dir` 指定独立目录。无需 V3 结果或模型推理。论文场景图使用 V5。

### 指标定义

每个同步帧有三个单车规划样本。以 $C_i$ 表示样本 $i$ 的十条名义候选中同时满足 `valid` 和 `task_feasible` 的条数。对 $K\in\{1,3,5,10\}$，

$$
\mathrm{FR@K}=\frac{100\%}{N}\sum_{i=1}^N\mathbf{1}[C_i\ge K].
$$

只统计数量，不读取评分、排序或选中索引。例如 4 条可行的样本计入 FR@1 和 FR@3，恰好 4 条的分布只计入第 4 档。FR@10 要求十条全部可行。无效候选贡献为零，所有单车样本均保留在分母中。Overall 合并同一工况全部样本计算。相邻窗口存在重叠。

V4 按帧号和车辆号核对候选记录、有效条数、可行条数和 V2 共享统计。DAR 要求可行候选中存在具有实际差异的一对，FFR 取最终轨迹的 `final_task_feasible` 比例。平均可行条数为 $\sum_i C_i/N$，全候选可行率为可行总条数除以有效总条数。Frame DAR 统计至少一辆车满足 DAR 条件的帧比例。

### 输出与复核

- `tables/multimodal_quality_table` 包含三个连续指标、四个 FR@K、DAR 和 FFR。`tables/supplementary_metrics` 列出恰好 0–10 条的样本数和百分比、平均可行条数、全候选可行率和 Frame DAR。各有 CSV 和 LaTeX 版本。论文中用 V4 表替换旧版同名表，使用 `booktabs`。
- `metrics/sample_metrics.csv` 逐车记录可行条数和四个阈值标记。`metrics/scenario_summary.csv` 保留全精度结果，`metrics/feasible_count_distribution.csv` 每个数量档一行。分布中从 K 到 10 的样本数之和应等于 FR@K 的命中数。
- `report.md` 汇总定义和结果，`manifest.json` 记录来源、输入哈希及版本。V3 与 V4 的 FR@K 含义不同，引用时请注明版本。

## V3 历史口径：按候选排名统计命中率

在 `all_merge` 根目录使用 `offpolicyEnv`。首次运行第一条，重新统计已有 V3 目录时使用第二条。

```bat
python -m evaluation.comparative_planning.multimodal --v3
python -m evaluation.comparative_planning.multimodal --v3 --replot
```

默认从 `G:/all_merge/outputs/compare/multimodal_v2` 读取 `manifest.json` 及 metrics 下的 candidate_metrics、sample_metrics、scenario_metrics 三份 CSV。结果写入同级 `multimodal_v3` 目录。可用 `--source-dir` 和 `--output-dir` 指定独立目录。无需模型推理，图和典型场景仍用 V2。V3 manifest 记录输入文件哈希、容差、样本量和首选匹配数。

### 在线选择与离线扩展

V2 的 `candidate_scores` 在存在安全候选时会将池外候选统一赋值为 -1000。V3 仅使用有效候选的在线信息，逐次复用选择规则。若存在违反类别数为零的候选，仅在其中选择。否则取违反类别最少的候选，保留违反程度不超过池内最小值加 `severity_tie_tolerance`（本次为 1e-6）的候选。每轮选原始效率评分最高者，同分取原始模式索引最小者。移除胜者后重新构建候选池，固定原有燃油和进度效用。离线任务标签与场景筛选排名均不参与排序。

第一名必须与 `selected_mode` 和候选 `selected` 一致。第 2 至 10 名是上述规则的离线扩展。缺少必要评分字段、帧或车辆不完整、首选不一致、V2 共享指标不符时停止出表。每车须有 10 个候选记录且至少一个有效候选。无效候选保留记录，排名留空。

### 统计口径与文件

- 令 $N$ 为单车规划样本数，$m_i$ 为有效候选数，$F_{ij}$ 为第 $i$ 个样本排名第 $j$ 的名义候选的 V2 任务可行标记。$h_i(K)=\sum_{j=1}^{\min(K,m_i)} F_{ij}$。各比例乘 100 后以百分数报告。
- $\mathrm{FR@K}=\sum_i \mathbf{1}[h_i(K)>0]/N$。主表取 K 为 1、3、10，补充表另列 5。FR@10 覆盖全部有效候选。Gap 是 FR@10 减 FR@1，单位为百分点。
- 补充表 Top-3 和 Top-5 为 $\frac{1}{N}\sum_i h_i(K)/\min(K,m_i)$。All 为 $\sum_i h_i(10)/\sum_i m_i$。无可行解样本仍进入分母。Overall 合并同一工况全部样本计算。相邻预测窗口有重叠。
- 多样性、Anchor–Gen. W₁、DAR 和 Frame DAR 沿用 V2。FFR 为 `final_task_feasible` 成立的单车样本比例。Gains 和 Losses 分别统计名义首选不可行而最终可行及反向变化的样本数。名义判定使用当时的编队参考，最终判定使用其他车辆的实际最终轨迹，变化不能单独归因于 JTP。
- `metrics/candidate_rankings.csv` 记录原始零基索引、在线评分分项和从 1 开始的排名。`metrics/sample_metrics.csv` 记录每车命中标记和首个可行名次，无解时名次为空。`metrics/scenario_summary.csv` 提供全精度、分母和名次分布。
- `tables/multimodal_quality_table` 与 `tables/supplementary_metrics` 各有 CSV、LaTeX 两个版本。论文使用 `booktabs` 和双栏通栏表。主表沿用 V2 的 LaTeX 标签，在论文中替换旧表即可。复核说明见 `report.md`。

## V2 任务可行性与多样性

在 all_merge 根目录执行以下命令。第一条从现有 V1 档案生成独立的 V2 结果，第二条重新计算并更新 V2。

```bat
python -m evaluation.comparative_planning.multimodal --v2
python -m evaluation.comparative_planning.multimodal --v2 --replot
```

可通过 --source-dir、--output-dir 指定两个独立目录。V2 校验 V1 候选档案和索引哈希，全程不加载模型。结果目录默认是 G:/all_merge/outputs/compare/multimodal_v2。

任务可行要求有效、条件性离线环境安全、四项稳定性与控制合规、导航完成。导航使用真实目标车道与指定后继，汇入延续至 c→d 的第 2 号车道，驶出延续至 c→e 的第 0 号车道。重叠时优先较近中心线，末 5 个节点必须连续在目标车道，换道时要求末段平均横向距离较初始减小。未满足时，曾进入或末点更接近记为 incomplete，其他记为 off_target，误入驶出场景主路后继单列 wrong_branch。geometry 缺失记为 unavailable。navigation_audit.csv 的 final 行单列投影后结果。

全量表前三列按全部有效名义候选计算。任务可行率的分母为有效候选数。DAR 的分母为单车规划实例数，要求至少一对任务可行名义候选在 40 个未来节点上的平均空间距离达到 0.5 m 或平均纵向速度绝对差达到 0.5 m/s。敏感性表另列 0.25 和 1.0。同步帧 DAR 表示至少一辆车满足条件，不能解释为联合编队方案比例。

V2 仅按任务可行候选的多样性、进入时间差和可行比例排序。统一 Frenet 只用于横向分析与绘图资格。主图若全为领车，优先采用首要指标达到第一名 95% 的最佳跟车。补充图每类按回合去重再取 4 例。图中浅蓝实线为任务可行候选，红虚线为其他有效候选，深蓝为实际最终结果。灰带表示目标中心线两侧的车道半宽。表格使用 LaTeX booktabs。

## V1 原始推理和离线分析

从 `all_merge` 项目根目录使用 `offpolicyEnv`。先确认 `evaluation/comparative_planning/config.yaml` 中的固定测试集与 Smoothness V1 权重可读。

```bat
python -m evaluation.comparative_planning.multimodal --smoke --output-dir G:/all_merge/outputs/compare/multimodal_v1_smoke
python -m evaluation.comparative_planning.multimodal
python -m evaluation.comparative_planning.multimodal --replot
```

第一条命令每工况每类最多 5 帧，优先取有换道需求的帧。逐样本用相同种子比较诊断关闭与开启时的结果，仅保存开启诊断的那一次。若推理结果不同则报错。正式分析对每帧只调用一次规划器。固定测试集无需重新采集。

第二条命令默认使用 L4 的全部完整帧。修改 `evaluation.multimodal.physical_cases` 可扩展工况，每个工况分开排名和分页。推理输出需要空目录。使用 `--eval-config` 指定其他评估配置，使用 `--output-dir` 指定结果目录。

第三条命令校验 `manifest.json` 中的档案哈希，仅依赖配置与结果目录的 `predictions/`，无需 checkpoint 或原测试集。重新计算指标、筛选和绘图，可调整差异阈值和每场景入选数。重绘 Smoke 结果时指定第一条命令的输出目录。已有主表、时延图与四模型定量结果独立维护。

## 采集和对齐

- 复用开环独立状态重置、固定推理种子、A1、截断扩散、K2、逐车选择及 JTP。背景未来真值只在推理返回后用于离线评价。
- `predictions/sample_index.csv` 将档案行 `archive_index` 映射到原回合、样本号、帧号、随机种子与参考哈希。数组和 CSV 的车辆、模态均从 0 编号，图中从 1 编号。
- `candidate_predictions.npz` 使用普通数值、布尔和 Unicode 数组，可用 `np.load(path, allow_pickle=False)` 打开。第一维是同步帧。候选控制为每车 10×40×2，单位 m/s²、rad。位姿为世界坐标 x、y、航向，单位 m、m、rad。状态最后一维为车身纵向速度、横向速度、横摆角速度、侧倾角和侧倾角速度。
- 41 个节点含零时刻实测值，原始 K2 零时刻重构值另存于 `decoded_*0`。评价只用 0.1 到 4.0 s 的 40 个未来节点。未选中候选保持名义执行结果。图中深蓝线为 JTP 最终结果，最大位置变化超过 0.2 m 时补画名义虚线。
- `platoon_reference_poses` 的每车两条轨迹按 `reference_ids` 排列。已规划车辆使用当前投影后意图，后车使用当前控制延拓得到的初始意图。来源和时间见 `platoon_diagnostics`。不能把各车相同模式编号拼接为联合方案。

## 指标和筛选

- `metrics/candidate_metrics.csv` 每个模态一行，含在线评分和违规分项。在线安全读取 `candidate_safe_mask`。图中颜色和 Safe modes 使用离线环境安全，要求与真实背景未来及选择时伙伴参考轨迹的矩形 SAT 间隙均大于零，且车身中心始终在可行驶道路并集内。15 点轮廓越界单列。最终轨迹改用实际投影后的其他车辆作为碰撞对象。
- 复用正式稳定性硬约束计算横摆角速度、侧偏角、侧倾角和 LTR，另检查加速度和前轮转角上下限。综合可行要求离线安全、稳定且控制合规。在线判定含其自身裕量与容差，两个口径分开统计。
- `sample_metrics.csv` 每同步帧每辆车一行。有效候选两两计算平均空间距离、车身纵向速度绝对差、统一任务中心线下的 Frenet 横向距离。若中心线断裂、端部外推、偏移超过 8 m 或投影单步跳变超过 6 m，横向多样性留空并记录原因。有效候选不足两个时不计算多样性。W1 用同次 A1 控制经冻结 K2 执行后与生成候选按平均空间距离做等质量最优匹配。
- `scenario_metrics.csv` 按工况与场景对单车样本取均值，列出有效分母。时间相邻的 4 s 窗口有重叠。安全候选对平均空间距离至少 0.5 m 或平均速度差至少 0.5 m/s 即算有实际差异。分别报告单车比例和至少一辆车满足条件的同步帧比例。分布与阈值见 `multimodal_summary.json`。
- `selection/case_ranking.csv` 保留所有样本和车辆。要求有换道请求、实际目标车道进入时间大于零、最后 5 个节点连续位于目标车道且较初始更接近目标中心、最终编队离线安全、代表车最终可行并另有可行且导航一致的候选。重叠车道按更近的中心线归属。
- 直道优先存在不同进入时间的样本，再按横向多样性、进入时间差和安全比例排序。弯道按这三项排序。汇入优先速度多样性，驶出优先进入时间差。完全并列时按样本号和车辆号升序。保留缺失，不降低要求。入选信息与排除计数见 `selection/selected_cases.json`。
- `figures/multimodal_planning.pdf` 是场景图的唯一导出格式。道路和车辆等比例显示，交通车辆为当前时刻位置。各曲线对应同一候选和安全状态。报告见 `report.md`，其中保留 JTP 的真实求解状态。

## 复核

```bat
python -m pytest -q evaluation/comparative_planning/tests evaluation/comparative_planning/multimodal/v2_test.py
```

真实推理一致性测试在有本地测试集和 checkpoint 时运行。正式耗时统计不启用候选诊断。
