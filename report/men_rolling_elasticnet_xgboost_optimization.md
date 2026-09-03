# 男子 NCAA：Rolling Validation 与 ElasticNet/XGBoost 优化

## 简短结论

这一轮没有增加任何特征或模型。现有 CV 折本来就与指定的 expanding-window 完全一致，因此实际变化是把主选择指标从 pooled OOF Brier 改为五个 held-out 赛季 Brier 的等权平均。

最终，现有 50/50 模型的 Mean Rolling Brier 为 **0.195972**；权重局部优化得到 **ElasticNet 0.52 / XGBoost 0.48**，Mean Rolling Brier 为 **0.195968**，绝对改善只有 **0.00000455**。这个变化远小于此前采用的 `0.001` 实用改善门槛，结论是：**改变汇总口径并继续优化现有两类模型，暂时没有带来有意义的真实提升。**

## 固定设置

- 固定特征：`MasseyStdDiff`、`OffEffDiff`、`ConferenceStrengthDiff`
- 模型范围：ElasticNetLinear、XGBoost，以及两者概率融合
- Train / tuning：2017–2024，2020 无淘汰赛结果所以跳过
- Frozen validation：2025，只在所有参数和权重冻结后评估一次
- 主选择指标：五个 held-out 赛季 Brier 的等权平均 Mean Rolling Brier
- 未进行：新特征、新模型、校准、复杂特征选择

## Rolling / Expanding folds

| Fold | 训练赛季 | 验证赛季 | Train N | Validation N |
|---:|---|---:|---:|---:|
| 1 | 2017–2018 | 2019 | 134 | 67 |
| 2 | 2017–2019 | 2021 | 201 | 66 |
| 3 | 2017–2021 | 2022 | 267 | 67 |
| 4 | 2017–2022 | 2023 | 334 | 67 |
| 5 | 2017–2023 | 2024 | 401 | 67 |

旧结果中的 folds 已经是这五折。旧主指标 `Pooled OOF Brier = 0.195980` 按 334 场比赛整体平均；新主指标 `Mean Rolling Brier = 0.195972` 先分别计算五个赛季，再对五个赛季等权平均。因为每年比赛数几乎相同，两者差异极小。

## 调优范围与最优参数

- ElasticNet：搜索 7 个 alpha × 13 个 lambda，共 **91** 个配置。
- XGBoost：宽范围确定性抽样粗搜索 **241** 个配置，再围绕粗搜索最优区域局部搜索 **121** 个配置，共 **362** 个结果。
- 融合权重：ElasticNet 权重先按 `0, 0.05, ..., 1.00` 搜索，再在最佳粗搜索点附近按 `0.01` 搜索；XGBoost 权重始终为 `1 - ElasticNet weight`。
- 随机数种子固定，XGBoost 单线程运行；候选配置在相同 fold 上比较。

最优 ElasticNet 参数：

```text
alpha = 0
lambda = 0.0316227766016838
```

这与现有 ElasticNet 参数相同。

最优 XGBoost 单模型参数：

```text
nrounds = 300
max_depth = 2
learning_rate = 0.045
min_child_weight = 3
subsample = 1
colsample_bytree = 0.70
reg_lambda = 40
reg_alpha = 0.10
```

## 总体结果

| 结果 | Mean Rolling Brier | Rolling SD | Pooled OOF Brier | ElasticNet / XGBoost 权重 | 相对当前 50/50 改善 |
|---|---:|---:|---:|---|---:|
| 当前 50/50 baseline | 0.195972 | 0.015299 | 0.195980 | 0.50 / 0.50，当前参数 | 0 |
| 最佳 overall ensemble | **0.195968** | 0.015327 | 0.195975 | **0.52 / 0.48，当前参数** | **0.00000455** |
| 重新调参组件的最佳融合 | 0.196843 | 0.015847 | 0.196852 | 0.50 / 0.50，新参数 | -0.000870 |
| 最佳 ElasticNet 单模型 | 0.199232 | 0.016433 | 0.199231 | 1.00 / 0.00 | -0.003259 |
| 最佳 XGBoost 单模型 | 0.199255 | 0.016579 | 0.199275 | 0.00 / 1.00 | -0.003283 |

这里“最佳 overall ensemble”同时比较了当前参数组合与重新调参后的参数组合。重新调参确实改善了 XGBoost 单模型，但破坏了原组合的误差互补，因此融合后不如当前组合。

## 各年份 Brier

| Held-out season | 当前 50/50 | 最佳 ElasticNet | 最佳 XGBoost | 新参数 50/50 | 最佳 overall 0.52/0.48 |
|---:|---:|---:|---:|---:|---:|
| 2019 | 0.171582 | 0.172602 | 0.181730 | 0.174813 | **0.171509** |
| 2021 | **0.193520** | 0.199512 | 0.192729 | 0.193711 | 0.193621 |
| 2022 | 0.201892 | 0.202030 | 0.193032 | 0.195061 | **0.201760** |
| 2023 | **0.212816** | 0.217554 | 0.225632 | 0.218776 | 0.212861 |
| 2024 | **0.200052** | 0.204462 | 0.203155 | 0.201852 | 0.200089 |

粗体只用于比较当前 50/50 与最佳 overall 两列。0.52/0.48 在 2019 和 2022 略好，但在 2021、2023 和 2024 略差，因此五年平均只改善约 0.000005。

## 2025 frozen validation

所有超参数、模型选择和融合权重都在 2017–2024 rolling validation 上冻结后，才使用完整 2017–2024 拟合并评估 2025：

| 冻结模型 | 2025 Brier |
|---|---:|
| 当前 50/50 baseline | 0.179359 |
| 最佳 ElasticNet 单模型 | 0.169324 |
| 最佳 XGBoost 单模型 | 0.190784 |
| 新参数 50/50 | 0.178243 |
| OOF 选择的最佳 overall 0.52/0.48 | 0.178835 |

2025 上最佳 ElasticNet 和新参数 50/50 看起来更好，但 2025 只作一次性外部诊断，不能据此反向改变参数或模型。正式判断仍依据 Mean Rolling Brier。

## 决策建议

暂时保留现有参数和接近 50/50 的融合。0.52/0.48 的 OOF 改善太小，不足以证明值得替换当前模型；它也没有改变“当前模型已经处在稳定区域”的结论。若进入下一阶段，真正可能产生明显提升的方向应是增加严格赛前的新特征，而不是继续微调这三个特征下的权重。

## 输出文件

- `code/men_rolling_elasticnet_xgboost_tuning.R`：本轮完整可复现脚本。
- `result/men_rolling_tuning_summary.csv`：主结果。
- `result/men_rolling_tuning_yearly_brier.csv`：各模型逐赛季 Brier。
- `result/men_rolling_tuning_elasticnet_grid.csv`：91 个 ElasticNet 配置。
- `result/men_rolling_tuning_xgboost_grid.csv`：362 个 XGBoost 搜索结果。
- `result/men_rolling_tuning_ensemble_weights.csv`：0.05 粗搜索和 0.01 局部权重结果。
- `result/men_rolling_tuning_folds.csv`：时间顺序折定义。
- `result/men_rolling_tuning_frozen_2025.csv`：一次性 2025 结果。
- `result/men_rolling_tuning_frozen_2025_predictions.csv`：2025 逐场概率。
- `result/men_rolling_tuning_environment.csv`：精确版本审计。
