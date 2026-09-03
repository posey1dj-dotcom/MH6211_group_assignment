# 男子 NCAA 多模型调优与比较

## 结论

按照预先约定的时间顺序验证协议，最终选择 **SFFS 阈值 0.001 的 Blend 模型**：

- 特征：`MasseyStdDiff`、`OffEffDiff`、`ConferenceStrengthDiff`
- 模型：`0.50 × ElasticNetLinear + 0.50 × XGBoost`
- 2017–2024 expanding-window 合并 OOF Brier：**0.195980**
- 各 held-out 赛季 Brier 标准差：**0.015299**
- OOF AUC：**0.769886**
- 相对同特征普通 Logistic 的 Brier 改善：**0.004613**
- 改善超过预设的 `0.001` 实用改善门槛：**是**
- 冻结的 2025 Validation Brier：**0.179359**

最终模型的所有选择在查看 2025 结果前已经冻结；随后用 2017–2025 全部有标签数据重新拟合，并为 2026 的 2,278 个候选对阵生成概率。

## 数据与特征方案

两个方案分别使用前一步 Beam-SFFS 已冻结的结果：

| 方案 | 模型输入特征 |
|---|---|
| 阈值 0.001 | `MasseyStdDiff`、`OffEffDiff`、`ConferenceStrengthDiff` |
| 阈值 0.0005 | 上述 3 项，加 `AvgBlkDiff` |

每个 `Diff` 都定义为 Team1 特征减 Team2 特征；Team1 固定为较小 TeamID。历史比赛中 `Outcome=1` 表示 Team1 获胜，`Outcome=0` 表示 Team2 获胜。2026 没有真实 Outcome，仅用于预测。

## 模型与调优范围

| 模型 | 每套方案候选数 | 作用 |
|---|---:|---|
| Intercept | 1 | 只学习训练折胜率的最弱参照 |
| Logistic | 1 | 不加惩罚的线性概率基准 |
| ElasticNetLinear | 45 | 线性特征的 Ridge/Lasso/Elastic Net 正则化 |
| ElasticNetQuadratic | 45 | 在线性项之外加入平方项和两两交互项，再做正则化 |
| RandomForest | 27 / 36 | 非线性树集成；候选数随 3/4 个特征的 `mtry` 范围变化 |
| XGBoost | 40 | 梯度提升树随机候选网格 |
| LightGBM | 40 | 叶子生长式梯度提升树随机候选网格 |
| CatBoost | 30 | 对称树梯度提升随机候选网格 |
| Pairwise Blend | 基础模型优胜者两两混合 | 在每套方案最强的 3 个基础模型之间搜索权重 |

两套特征方案共享相同的 XGBoost、LightGBM 和 CatBoost 随机候选网格；模型随机种子也不含方案名称，保证方案比较不会被不同随机网格干扰。Random Forest 因输入特征数不同，完整枚举的 `mtry` 数量不同。共评估 **467 个基础配置**，无失败配置；Blend 在基础模型完成后单独搜索。

## 时间顺序评估协议

- 搜索数据：2017–2024；2020 无 NCAA 淘汰赛，自动跳过。
- Expanding-window held-out 赛季：2019、2021、2022、2023、2024。
- 每一折只使用早于 held-out 赛季的数据拟合；标准化参数也只由该折训练数据计算。
- 将五个 held-out 赛季的 334 条预测合并，计算总体 OOF Brier，作为唯一主排名指标。
- 同时保留逐赛季 Brier、Brier 标准差、LogLoss、AUC、校准截距和校准斜率作为诊断。
- 2025 完全不参与模型排序、超参数选择或 Blend 权重选择，只做冻结验证。
- 冻结最终方案后，用 2017–2025 重拟合并预测 2026。

## OOF 最优模型排名

下表每行是对应“特征方案 × 模型家族”的最优配置；Brier 越低越好。

| 排名 | 特征方案 | 模型 | OOF Brier | 赛季 Brier SD | OOF AUC | 相对本方案 Logistic 改善 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 0.001 | Blend | 0.195980 | 0.015299 | 0.769886 | 0.004613 |
| 2 | 0.0005 | Blend | 0.198824 | 0.018410 | 0.765499 | 0.001205 |
| 3 | 0.0005 | ElasticNetLinear | 0.198924 | 0.018650 | 0.764600 | 0.001104 |
| 4 | 0.001 | ElasticNetLinear | 0.199231 | 0.016433 | 0.761364 | 0.001362 |
| 5 | 0.001 | XGBoost | 0.199755 | 0.015067 | 0.760231 | 0.000837 |
| 6 | 0.0005 | Logistic | 0.200029 | 0.019060 | 0.761651 | 0.000000 |
| 7 | 0.001 | Logistic | 0.200593 | 0.017445 | 0.758307 | 0.000000 |
| 8 | 0.001 | ElasticNetQuadratic | 0.200930 | 0.015365 | 0.764708 | -0.000337 |
| 9 | 0.0005 | ElasticNetQuadratic | 0.201041 | 0.016931 | 0.763234 | -0.001013 |
| 10 | 0.001 | LightGBM | 0.201437 | 0.014615 | 0.754387 | -0.000845 |
| 11 | 0.001 | CatBoost | 0.201483 | 0.016702 | 0.751690 | -0.000890 |
| 12 | 0.0005 | XGBoost | 0.201644 | 0.016556 | 0.756887 | -0.001616 |
| 13 | 0.0005 | CatBoost | 0.202014 | 0.018402 | 0.758703 | -0.001985 |
| 14 | 0.0005 | LightGBM | 0.203256 | 0.018680 | 0.753938 | -0.003228 |
| 15 | 0.0005 | RandomForest | 0.212855 | 0.031202 | 0.746961 | -0.012826 |
| 16 | 0.001 | RandomForest | 0.213068 | 0.031219 | 0.744390 | -0.012475 |
| 17–18 | 两套方案 | Intercept | 0.251323 | 0.003510 | 0.543189 | 约 -0.051 |

## 最终模型的逐赛季 OOF 表现

| Held-out 赛季 | Brier | LogLoss | AUC | 比赛数 |
|---:|---:|---:|---:|---:|
| 2019 | 0.171582 | 0.523646 | 0.843920 | 67 |
| 2021 | 0.193520 | 0.571021 | 0.778493 | 66 |
| 2022 | 0.201892 | 0.589751 | 0.752679 | 67 |
| 2023 | 0.212816 | 0.611350 | 0.759259 | 67 |
| 2024 | 0.200052 | 0.585684 | 0.749031 | 67 |

## 2025 冻结验证的解释

冻结的 2025 数据上，最低 Brier 是阈值 0.0005 的 Logistic（0.163346），而 OOF 冠军 Blend 的 Brier 为 0.179359。这里没有根据 2025 结果改选模型，因为那会把 Validation 变成新的调参集。正式选择仍以预先规定的 2017–2024 OOF Brier 为准；2025 的差异作为年度漂移和有限样本波动的诊断结果保留。

## 最优配置

- ElasticNetLinear：`alpha=0`、`lambda=0.0316227766`，即 Ridge 型逻辑回归。
- XGBoost：`nrounds=600`、`max_depth=1`、`learning_rate=0.05`、`min_child_weight=10`、`subsample=0.8`、`colsample_bytree=0.75`、`reg_lambda=1`、`reg_alpha=0.1`。
- 最终 Blend：两者预测概率各占 50%。

## 数据泄漏检查

未发现明显的结果泄漏：

1. Team1/Team2 按 TeamID 排序，不按赢家/输家排序，Outcome 独立编码。
2. 输入只包含赛前可获得的 Team-Season 特征差；没有比赛比分、胜方/负方字段或 2025/2026 Outcome 进入输入。
3. Massey 指标沿用前序特征工程规则，只取球队 NCAA 首场淘汰赛前可获得的最后排名。
4. Expanding-window 每折只使用过去赛季；标准化、模型拟合和预测均在折内完成。
5. 2025 不参与特征搜索、模型调参、基础模型排名或 Blend 权重选择。
6. 2026 表没有 Outcome；最终只输出 Team1 获胜概率。

需要注意：因为超参数和 Blend 权重是从同一组 2017–2024 OOF 结果中挑选，最优 OOF Brier 对模型搜索过程仍可能略偏乐观。2025 冻结验证提供了更接近真正外部检验的诊断，但只有一个赛季，不能完全代表未来稳定性。

## 主要输出

- `men_model_tuning_all_configurations.csv`：全部 467 个基础配置及 OOF 指标。
- `men_model_tuning_best_by_model.csv`：每个方案、每个模型家族的最优配置及总排名。
- `men_model_tuning_selected_oof_predictions.csv`：所有已选模型的 334 条 OOF 预测。
- `men_model_tuning_selected_oof_season_metrics.csv`：逐赛季诊断。
- `men_model_tuning_validation_2025_performance.csv`：冻结 2025 模型表现。
- `men_model_tuning_validation_2025_predictions.csv`：冻结 2025 逐场预测。
- `men_model_tuning_test_2026_predictions.csv`：两套方案所有已选模型的 2026 概率。
- `men_model_tuning_final_selection.csv`：最终模型及选择规则。
- `men_model_tuning_submission_2026.csv`：最终 2,278 行 `ID, Pred` 结果。
- `men_model_tuning_environment.csv`：R 和包版本审计。
- `MH6211_men_multi_model_tuning_results.zip`：可直接转发的一层目录结果包。

GitHub 同时保存三份逐场预测的 `.csv.gz` 压缩版；解压后与对应 CSV 内容一致，便于在仓库中下载和传递。

## 复现环境

本次运行使用 R 4.6.0，且以下实际版本全部通过严格检查：tidyverse 2.0.0、data.table 1.18.4、tidymodels 1.5.0、glmnet 5.0、xgboost 3.2.1.1、lightgbm 4.7.0、randomForest 4.7-1.2、pROC 1.19.0.1、ggplot2 4.0.3、renv 1.2.4、CatBoost 1.2.10。主随机种子为 `20260903`，每个模型使用单线程。
