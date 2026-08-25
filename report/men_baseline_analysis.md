# 男子 NCAA 29 特征相关性与 Baseline 逻辑回归分析

## 1. 时间切分与分析口径

- **Train：2017–2024**，共 468 场、7 个实际赛季。2020 年 NCAA 锦标赛取消，因此没有 2020 年淘汰赛 Outcome。
- **Validation：2025**，共 67 场，用于比较 Baseline 和 Full Model 的样本外表现。
- **Test：2026**，没有已知 Outcome。脚本在模型确定后用 2017–2025 的 535 场重新拟合，并为 68 支男子种子队的全部 2,278 个可能对阵输出概率。

所有历史比赛均固定 `Team1 = 较小 TeamID`、`Team2 = 较大 TeamID`；`Outcome=1` 表示 Team1 获胜，`Outcome=0` 表示 Team2 获胜。全部预测变量均定义为 `FeatureDiff = Team1 特征 - Team2 特征`。

特征与 Outcome 的相关性、特征之间的耦合度和 Baseline 2 的构造只使用 Train 数据。2025 Validation 没有参与系数估计；2026 Test 不含 Outcome，也没有参与特征选择或模型比较。

## 2. Train 中 29 个特征的相关性

综合指标定义为：

`CorrValue = (|Pearson| + |Spearman|) / 2`

下表列出 Train 的前 12 名；完整 29 项保存在 `result/men_feature_correlation_train_2017_2024.csv`，低相关特征没有因此被删除。

| 排名 | FeatureDiff | Pearson | Spearman | CorrValue |
|---:|---|---:|---:|---:|
| 1 | SeedDiff | -0.4428 | -0.4404 | 0.4416 |
| 2 | MasseyStdDiff | -0.4356 | -0.4395 | 0.4376 |
| 3 | MasseyMeanDiff | -0.4120 | -0.4407 | 0.4263 |
| 4 | MasseyMedianDiff | -0.4111 | -0.4388 | 0.4249 |
| 5 | MasseyMinDiff | -0.3589 | -0.4050 | 0.3820 |
| 6 | PointDiffDiff | 0.3436 | 0.3221 | 0.3328 |
| 7 | NetEffDiff | 0.3414 | 0.3201 | 0.3307 |
| 8 | SOSDiff | 0.3161 | 0.2950 | 0.3056 |
| 9 | ConferenceStrengthDiff | 0.3113 | 0.2886 | 0.3000 |
| 10 | OffEffDiff | 0.3043 | 0.2904 | 0.2973 |
| 11 | EloDiff | 0.2735 | 0.2457 | 0.2596 |
| 12 | WinPctDiff | 0.2649 | 0.2354 | 0.2501 |

`SeedDiff` 和 Massey 差值为负是合理方向：Seed 或排名数值越小通常代表球队越强。因此负相关、负逻辑回归系数不等于“对预测有负面影响”。

## 3. Baseline 2 的选择理由

Baseline 2 使用：

`SeedDiff + NetEffDiff + SOSDiff + EloDiff`

选择理由如下：

- `SeedDiff`：Train 中 CorrValue 排名第一，也是最易解释的 NCAA 先验。
- `NetEffDiff`：代表攻防净效率。它与 `PointDiffDiff` 的 Coupling 为 0.9955，信息几乎重复；这里保留按回合标准化、跨比赛节奏更可比的 `NetEffDiff`。
- `SOSDiff`：补充赛程难度，避免把弱赛程下的高胜率与强赛程下的同等表现视为相同。
- `EloDiff`：代表动态综合实力。它与 `WinPctDiff` 的 Coupling 为 0.9696；Elo 纳入对手强弱，且 Train CorrValue 略高，因此保留 Elo。

这四项覆盖种子、比赛效率、赛程质量和动态实力四个不同维度，同时避开两组接近重复的特征。

## 4. Baseline 与 Full Model 表现

逻辑回归中的连续变量均按 Train 均值和标准差标准化。比较时以 **Validation LogLoss 为主要指标**；LogLoss、Brier 越低越好，AUC、Accuracy 越高越好。

| 模型 | Validation LogLoss | Brier | AUC | Accuracy |
|---|---:|---:|---:|---:|
| Baseline 0：固定 p=0.5 | 0.6931 | 0.2500 | 0.5000 | 0.5821 |
| Baseline 1：SeedDiff | 0.5060 | 0.1665 | 0.8736 | **0.7910** |
| Baseline 2：4 个特征 | **0.4859** | **0.1594** | **0.8837** | 0.7612 |
| Full Model：29 个候选、27 个可估计 | 0.4906 | 0.1636 | 0.8434 | 0.7463 |

结论：Baseline 2 的 Validation LogLoss、Brier 和 AUC 最好，因此是当前首选 baseline。Baseline 1 的 Accuracy 最高，但固定 0.5 阈值的 Accuracy 没有衡量概率校准，不能替代 LogLoss。Full Model 的 Train LogLoss 更低、Validation 表现反而略差，显示小样本下的冗余和过拟合风险；“变量更多”没有自动带来更好的样本外概率。

## 5. 最高耦合特征的逻辑回归分析

Train 中最高耦合的一对是 `MasseyMeanDiff` 与 `MasseyMedianDiff`：

- Pearson = 0.9995
- Spearman = 0.9988
- Coupling = 0.9991

单因素模型结果：

| 特征 | 每 1 个 Train SD 的系数 | OR | p 值 | Validation LogLoss | AUC |
|---|---:|---:|---:|---:|---:|
| MasseyMeanDiff | -1.2353 | 0.2908 | 2.4e-14 | **0.5152** | **0.8919** |
| MasseyMedianDiff | -1.2272 | 0.2931 | 2.5e-14 | 0.5163 | 0.8883 |

两项单独使用时都显著、方向合理，不能把任何一个解释为“有害变量”。但二者同时进入模型后，`MasseyMeanDiff` 系数变为 -3.5788、`MasseyMedianDiff` 变为 +2.3406，标准误大幅上升且均不显著。这是近乎完全共线导致的系数不稳定，而不是篮球关系反转。

因此，在精简的无惩罚逻辑回归中建议保留 Validation LogLoss 和 AUC 略优的 `MasseyMeanDiff`，移除 `MasseyMedianDiff`。原始 29 特征相关性表仍保留两项；这里只给出建模筛选建议。

Full Model 的 QR 秩检查还发现 `AvgOppPtsDiff` 和 `DefEffDiff` 存在精确线性依赖，故无惩罚 `glm` 实际估计 27 项。这同样是可估计性处理，不表示这两个变量单独具有负面作用。

## 6. 数据泄漏检查

未发现明显的结果泄漏：

- 特征仅由对应赛季 NCAA 淘汰赛开始前的常规赛、赛前种子和赛前 Massey 排名构造。
- 历史比赛先按 TeamID 大小固定方向，再生成 Outcome，没有使用 winner/loser 方向直接构造预测变量。
- 特征差值不包含 NCAA 比赛比分、胜负标签或赛后统计。
- 训练期相关性、耦合度、标准化参数和逻辑回归系数均不读取 2025 Outcome；2025 只用于模型比较。
- 2026 Test 只有 ID、球队及预测概率，没有 Outcome；因此目前无法报告 2026 LogLoss 或 AUC。

仍需注意：2025 已被用于选择模型和代表性特征，因此它是 Validation，不是第二个完全独立的最终测试集。真正的 2026 样本外表现只能在 2026 NCAA 结果公布后计算。

## 7. 复现环境说明

脚本默认检查用户指定的 R 4.6.0 和包版本。当前提交结果在本机 R 4.6.1 兼容审计模式下生成，其中 `data.table` 为 1.18.4；本机未安装 `pROC` 时，AUC 使用与 Mann–Whitney 统计量等价的秩计算。正式课程复现应在项目指定环境中运行，安装 `pROC 1.19.0.1` 后会自动调用 `pROC::auc()`。

