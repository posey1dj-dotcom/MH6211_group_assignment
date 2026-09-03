# MH6211 NCAA Feature Correlation Analysis

本项目基于 Kaggle `March Machine Learning Mania 2026` 数据，构造男子与女子 NCAA 篮球队的 Team-Season 特征，并分析历史淘汰赛中各特征差值与比赛结果的相关性。

## ⭐ 后续建模请直接下载这四张表

> **这是两套 Beam-SFFS 阈值方案最终选中特征的独立建模数据。** 请选择其中一个方案，并同时下载该方案的 Train + Validation 表和 2026 Test 表。

### 📦 [一键下载全部建模数据（ZIP）](result/MH6211_men_SFFS_model_ready_data.zip)

该压缩包已包含四张 CSV、两套方案说明、变量字典、Excel 汇总和 `README_FIRST.md` 使用说明，适合直接转发给后续建模同学。

### 🏆 [一键下载男子多模型调优结果包（ZIP）](result/MH6211_men_multi_model_tuning_results.zip)

该压缩包包含两套 SFFS 输入表、完整 R 脚本、467 个配置结果、Excel 汇总、冻结验证指标及最终 2026 概率，全部为一层目录。

| 方案 | 入选特征 | Train + Validation | 2026 Test |
|---|---|---|---|
| **阈值 0.001（3 个特征）** | `MasseyStdDiff`、`OffEffDiff`、`ConferenceStrengthDiff` | **[下载训练与验证数据](result/men_sffs_threshold_001_train_validation.csv)** | **[下载 2026 测试数据](result/men_sffs_threshold_001_test_2026.csv)** |
| **阈值 0.0005（4 个特征）** | `MasseyStdDiff`、`OffEffDiff`、`ConferenceStrengthDiff`、`AvgBlkDiff` | **[下载训练与验证数据](result/men_sffs_threshold_0005_train_validation.csv)** | **[下载 2026 测试数据](result/men_sffs_threshold_0005_test_2026.csv)** |

辅助文件：**[方案对照表](result/men_sffs_scheme_guide.csv)**、**[入选变量含义](result/men_sffs_selected_feature_dictionary.csv)**、**[Excel 汇总工作簿](result/men_sffs_selected_feature_datasets.xlsx)**。

**建模规则：**只把名称以 `Diff` 结尾的列作为预测变量。`Outcome` 是历史比赛标签（1 = Team1 获胜，0 = Team1 失败）；2026 Test 表没有 `Outcome`。`Scheme`、阈值、赛季、Split、ID 和 TeamID 均为标识或元数据，不作为预测变量。

## 仓库结构

```text
MH6211_group_assignment/
├── code/
│   ├── ncaa_feature_correlation_analysis.R
│   ├── descriptive_statistics_analysis.R
│   ├── men_baseline_logistic_analysis.R
│   ├── men_sffs_feature_selection.R
│   ├── prepare_men_sffs_selected_datasets.R
│   ├── men_multi_model_tuning.R
│   └── men_rolling_elasticnet_xgboost_tuning.R
├── report/
│   ├── descriptive_analysis_summary.md
│   ├── men_baseline_analysis.md
│   ├── men_sffs_feature_selection.md
│   ├── men_sffs_threshold_0005.md
│   ├── men_multi_model_tuning.md
│   ├── men_rolling_elasticnet_xgboost_optimization.md
│   └── methodology_summary_for_feishu.md
├── result/
│   ├── correlation_men.csv
│   ├── correlation_women.csv
│   ├── correlation_overall_shared_features.csv
│   ├── model_data_men.csv
│   ├── model_data_women.csv
│   ├── model_data_overall_shared_features.csv
│   ├── model_variable_meanings.csv
│   ├── descriptive_dataset_overview.csv
│   ├── descriptive_statistics_men.csv
│   ├── descriptive_statistics_women.csv
│   ├── descriptive_statistics_overall_shared_features.csv
│   ├── descriptive_statistics.xlsx
│   ├── men_feature_correlation_train_2017_2024.csv
│   ├── men_feature_pair_coupling_train_2017_2024.csv
│   ├── men_high_coupling_logistic_analysis.csv
│   ├── men_baseline_performance.csv
│   ├── men_baseline_validation_2025_predictions.csv
│   ├── men_baseline_test_2026_predictions.csv
│   ├── men_baseline_analysis.xlsx
│   ├── men_sffs_search_path.csv
│   ├── men_sffs_selected_features.csv
│   ├── men_sffs_validation_2025_performance.csv
│   ├── men_sffs_test_2026_predictions.csv
│   ├── men_sffs_analysis.xlsx
│   ├── men_sffs_threshold_0005_*.csv
│   ├── men_sffs_threshold_0005_analysis.xlsx
│   ├── men_sffs_scheme_guide.csv
│   ├── men_sffs_selected_feature_dictionary.csv
│   ├── men_sffs_threshold_001_train_validation.csv
│   ├── men_sffs_threshold_001_test_2026.csv
│   ├── men_sffs_threshold_0005_train_validation.csv
│   ├── men_sffs_threshold_0005_test_2026.csv
│   ├── men_sffs_selected_feature_datasets.xlsx
│   ├── men_model_tuning_*.csv
│   ├── men_rolling_tuning_*.csv
│   └── men_multi_model_tuning.xlsx
├── data/                         # 原始 Kaggle 数据，不提交到 GitHub
└── MH6211_group_assignment.Rproj
```

## 主要定义

- `Team1` 固定为较小的 TeamID，`Team2` 固定为较大的 TeamID。
- `Outcome = 1` 表示 Team1 获胜，`Outcome = 0` 表示 Team2 获胜。
- 所有预测变量均为 `FeatureDiff = Team1 特征 - Team2 特征`。
- Team-Season 特征仅使用 NCAA 淘汰赛前的常规赛信息。
- 男子 Massey 排名仅使用各排名系统在 NCAA 首场比赛之前的最后一次排名。
- 相关性排序不会删除低相关特征。

## 输出文件

### 相关性结果

- `correlation_men.csv`：男子 29 个特征的 Pearson、Spearman 和 CorrValue。
- `correlation_women.csv`：女子 24 个共有特征的相关性结果。
- `correlation_overall_shared_features.csv`：合并男女比赛后的 24 个共有特征相关性结果。

### 可直接建模的数据

- `model_data_men.csv`：1,449 场男子比赛，29 个预测变量。
- `model_data_women.csv`：961 场女子比赛，24 个预测变量。
- `model_data_overall_shared_features.csv`：2,410 场男女合并比赛，24 个共有预测变量。

模型数据第一列为 `Outcome`，后续预测变量严格按照 CorrValue 从高到低排列。数据中不包含 TeamID、比赛比分等可能被模型误用的字段，也不含缺失值。

`model_variable_meanings.csv` 提供三个模型数据表中全部变量的中文含义。

### 描述性统计

- `descriptive_dataset_overview.csv`：三份建模数据的比赛数、预测变量数、缺失单元格、重复行以及 `Outcome=0/1` 的数量和比例。
- `descriptive_statistics_men.csv`：男子预测变量的描述性统计。
- `descriptive_statistics_women.csv`：女子预测变量的描述性统计。
- `descriptive_statistics_overall_shared_features.csv`：男女合并共有预测变量的描述性统计。
- `descriptive_statistics.xlsx`：上述结果的格式化 Excel 汇总，另含统计口径说明。

每个变量表包含 `N`、`Missing`、`MissingPct`、`Mean`、`SD`、`Min`、`Q1`、`Median`、`Q3` 和 `Max`，并报告 `Outcome=0/1` 组内均值以及两组均值差。`ValueOrder` 保留可直接建模数据中按 `CorrValue` 排列的变量顺序。组间均值只作描述，不代表因果关系，也不用于删除低相关变量。

### 描述性分析文字结论

三个数据集均无缺失值和完全重复行，Outcome 两类比例接近 1:1。男子比赛中 Seed 和 Massey 排名差异最突出；女子比赛中 SOS、净胜分和净效率差异最突出；男女共有特征中，PointDiff、NetEff、SOS、Elo 和 WinPct 的方向最稳定。完整的分组均值、指标解释、建模含义和数据泄漏检查见 [`report/descriptive_analysis_summary.md`](report/descriptive_analysis_summary.md)。

### 男子 Baseline 逻辑回归

时间切分固定为：

- Train：2017–2024（2020 年 NCAA 锦标赛取消，因此无该年比赛）
- Validation：2025
- Test：2026（无 Outcome，只输出概率）

Baseline 2 使用 `SeedDiff + NetEffDiff + SOSDiff + EloDiff`。在 2025 Validation 上，其 LogLoss 为 0.4859、AUC 为 0.8837，是当前四个候选模型中主要指标最优的模型。Full Model 从 29 个候选特征开始，经精确线性依赖检查后估计 27 项。

相关性、特征间耦合、单因素/联合逻辑回归、模型表现、系数、筛选建议、2025 验证概率和 2026 测试概率分别输出到 `result/men_*.csv`，汇总工作簿为 `result/men_baseline_analysis.xlsx`。完整解释及泄漏检查见 [`report/men_baseline_analysis.md`](report/men_baseline_analysis.md)。

### 男子 Beam-SFFS 特征选择

改进特征选择流程首先移除两项 exact redundancy，将候选池从 29 项降至 27 项，然后从 intercept-only logistic regression 开始搜索：

- 2017–2024 内部使用 expanding-window season CV；held-out 赛季依次为 2019、2021、2022、2023 和 2024。
- 主指标为所有 held-out prediction 合并后的总体 OOF Brier Score。
- SFFS 使用 `beam width = 5`；单特征改善 `<0.001` 时触发 Pairwise rescue，成对改善仍 `<0.001` 时停止。
- 2025 在搜索、Beam 排名、早停、rescue 和调参阶段完全冻结。

最终选择 `MasseyStdDiff + OffEffDiff + ConferenceStrengthDiff`，总体 OOF Brier 为 0.200593，各赛季 Brier 标准差为 0.017445。冻结的 2025 Brier 为 0.166241；原 Baseline 2 在 2025 上仍以 0.159408 排名第一，因此报告分别陈述“OOF 搜索胜者”和“2025 Validation 胜者”。

完整搜索路径、Beam 历史、1,625 个已评估子集、逐赛季 Brier、冻结验证结果和 2026 预测保存在 `result/men_sffs_*.csv`，Excel 汇总为 `result/men_sffs_analysis.xlsx`。方法与结果解释见 [`report/men_sffs_feature_selection.md`](report/men_sffs_feature_selection.md)。

#### 早停阈值 0.0005 的敏感性复跑

在其余设置完全不变的情况下，将最小改善阈值从 `0.001` 降为 `0.0005` 后，SFFS 接纳了第四项 `AvgBlkDiff`，最终特征为 `MasseyStdDiff + OffEffDiff + ConferenceStrengthDiff + AvgBlkDiff`。总体 OOF Brier 为 0.200029，各赛季 Brier SD 为 0.019060；冻结 2025 Brier 为 0.163346。与 0.001 版本相比，OOF 和 2025 Brier 略有改善，但跨赛季稳定性略弱；2025 上仍由 Baseline 2 以 0.159408 排名第一。

这次复跑的 14 份 CSV 使用 `result/men_sffs_threshold_0005_*.csv` 前缀，汇总工作簿为 `result/men_sffs_threshold_0005_analysis.xlsx`，完整说明见 [`report/men_sffs_threshold_0005.md`](report/men_sffs_threshold_0005.md)。原 0.001 文件均保留且未覆盖。

#### 两套阈值方案的可直接建模数据

为方便后续同学直接使用，两套 SFFS 方案分别提供独立数据表：

- `men_sffs_threshold_001_train_validation.csv`：阈值 0.001，535 行，3 个入选特征；
- `men_sffs_threshold_001_test_2026.csv`：阈值 0.001，2,278 行 2026 Test 输入；
- `men_sffs_threshold_0005_train_validation.csv`：阈值 0.0005，535 行，4 个入选特征；
- `men_sffs_threshold_0005_test_2026.csv`：阈值 0.0005，2,278 行 2026 Test 输入。

每张表均含 `Scheme`、`ThresholdLabel` 和数值型 `Threshold` 标记。历史表另含 `Season`、`Split` 和 `Outcome`；Test 表另含 `ID`、`Team1` 和 `Team2`，不含 Outcome。**只有名称以 `Diff` 结尾的列是模型预测变量，其余均为元数据。** `men_sffs_scheme_guide.csv` 汇总两套方案，`men_sffs_selected_feature_dictionary.csv` 解释全部入选变量，格式化工作簿为 `men_sffs_selected_feature_datasets.xlsx`。

### 男子多模型调优

对两套冻结的 SFFS 特征方案分别比较 Intercept、Logistic、线性 Elastic Net、含平方项/交互项的 Elastic Net、Random Forest、XGBoost、LightGBM、CatBoost，并在每套方案最强的三个基础模型之间搜索两两概率 Blend。模型和超参数均按 2017–2024 expanding-window pooled OOF Brier 排名；2025 只做冻结诊断，不参与选择。

最终 OOF 冠军为阈值 0.001 的 `0.50 × ElasticNetLinear + 0.50 × XGBoost`，使用 `MasseyStdDiff + OffEffDiff + ConferenceStrengthDiff`。其总体 OOF Brier 为 **0.195980**，相对同特征 Logistic 改善 **0.004613**，超过 `0.001` 实用改善门槛；冻结 2025 Brier 为 **0.179359**。最终用 2017–2025 重拟合后生成 2,278 条 2026 候选对阵概率。

核心输出为 `result/men_model_tuning_best_by_model.csv`、`result/men_model_tuning_validation_2025_performance.csv`、`result/men_model_tuning_final_selection.csv` 和可直接提交的 `result/men_model_tuning_submission_2026.csv`；全部结果汇总在 `result/men_multi_model_tuning.xlsx`。三份较大的逐场预测另提供 `.csv.gz` 压缩版，便于 GitHub 下载；可转发的完整结果包为 `result/MH6211_men_multi_model_tuning_results.zip`。完整方法、参数、排名与泄漏检查见 [`report/men_multi_model_tuning.md`](report/men_multi_model_tuning.md)。

#### 固定三特征的 Rolling 优化

在不增加任何特征或模型的前提下，进一步将选择指标改为五个 held-out 赛季 Brier 的等权平均，并重新搜索 ElasticNet、XGBoost 和融合权重。现有 folds 本来已经是 2017–2018→2019、2017–2019→2021，依次扩展到 2024。

当前 50/50 的 Mean Rolling Brier 为 **0.195972**；最佳权重为当前参数下 `0.52 ElasticNet + 0.48 XGBoost`，Mean Rolling Brier 为 **0.195968**，改善仅 **0.00000455**，不具有实际意义。重新调参后的两个单模型以 50/50 融合时为 0.196843，未超过当前模型。因此本轮建议保留当前模型，不根据 2025 结果反向调参。完整结果见 [`report/men_rolling_elasticnet_xgboost_optimization.md`](report/men_rolling_elasticnet_xgboost_optimization.md) 和 `result/men_rolling_tuning_*.csv`。

## R 环境

目标环境：

- R 4.6.0
- tidyverse 2.0.0
- data.table 1.18.4
- tidymodels 1.5.0
- glmnet 5.0
- xgboost 3.2.1.1
- lightgbm 4.7.0
- randomForest 4.7-1.2
- pROC 1.19.0.1
- ggplot2 4.0.3
- renv 1.2.4
- CatBoost 1.2.10

`men_multi_model_tuning.R` 会在运行前严格核对 R 和全部软件包版本。本次多模型结果已在上述精确版本环境中实际运行完成，环境审计见 `result/men_model_tuning_environment.csv`。

## 运行方法

1. 从 Kaggle 下载 `march-machine-learning-mania-2026.zip`。
2. 将 ZIP 文件放入 `data/`，无需提交或手动解压。
3. 在 RStudio 中打开 `MH6211_group_assignment.Rproj`。
4. 在项目根目录运行：

```r
Sys.setenv(NCAA_OUTPUT_DIR = "result")
source("code/ncaa_feature_correlation_analysis.R")
```

脚本会先检查原始 CSV 字段，再重新生成全部相关性结果与模型数据。

5. 在模型数据生成后，运行描述性统计脚本：

```r
Sys.setenv(NCAA_MODEL_DATA_DIR = "result", NCAA_OUTPUT_DIR = "result")
source("code/descriptive_statistics_analysis.R")
```

该脚本检查 `Outcome` 编码和预测变量类型，并重新生成四份描述性统计 CSV。仓库中的 `descriptive_statistics.xlsx` 是这些 CSV 的格式化汇总。

6. 运行男子 Baseline 分析：

```r
Sys.setenv(NCAA_BASELINE_OUTPUT_DIR = "result")
source("code/men_baseline_logistic_analysis.R")
```

该脚本会先重建基础特征，再用 2017–2024 Train 完成相关性和耦合分析，用 2025 Validation 比较模型，最后用 2017–2025 重新拟合并生成 2026 男子种子队的 2,278 个潜在对阵概率。CSV 是脚本直接输出；格式化 Excel 汇总随仓库提供。

7. 运行男子 Beam-SFFS 特征选择：

```r
Sys.setenv(NCAA_SFFS_OUTPUT_DIR = "result")
source("code/men_sffs_feature_selection.R")
```

脚本先核验并删除 exact redundancy，再执行 expanding-window OOF Brier 搜索。特征集确定后才读取 2025 Outcome 进行冻结验证，最后使用 2017–2025 重新拟合选定模型并生成 2026 的 2,278 个预测概率。CSV 是脚本直接输出；格式化 Excel 汇总随仓库提供。

8. 用独立文件名复跑 `0.0005` 阈值：

```r
Sys.setenv(
  NCAA_SFFS_OUTPUT_DIR = "result",
  NCAA_SFFS_RUN_TAG = "threshold_0005",
  NCAA_SFFS_MIN_IMPROVEMENT = "0.0005"
)
source("code/men_sffs_feature_selection.R")
```

`NCAA_SFFS_RUN_TAG` 只允许字母、数字和下划线。省略该变量和阈值变量时，脚本仍使用默认 `0.001` 并输出原 `men_sffs_*` 文件名。

9. 生成两套阈值方案的可直接建模数据：

```r
Sys.setenv(NCAA_SELECTED_DATA_OUTPUT_DIR = "result")
source("code/prepare_men_sffs_selected_datasets.R")
```

该脚本会核对两次 SFFS 选择结果，分别输出 2017–2025 Train/Validation 和 2026 Test 表，并检查行数、缺失值、Outcome、赛季切分、ID 唯一性及 Team1 < Team2。

10. 在指定的精确 R 环境中运行多模型调优：

```r
Sys.setenv(NCAA_MODEL_TUNING_OUTPUT_DIR = "result")
source("code/men_multi_model_tuning.R")
```

该脚本会同时分析两套 SFFS 方案，执行时间顺序 OOF 调优、冻结 2025 诊断和 2026 重拟合预测，并严格检查输入行数、特征、Outcome、预测概率、配置成功状态及包版本。格式化 Excel 汇总随仓库提供。

11. 固定三项特征，仅优化 Rolling 验证、ElasticNet/XGBoost 参数和融合权重：

```r
Sys.setenv(NCAA_ROLLING_TUNING_OUTPUT_DIR = "result")
source("code/men_rolling_elasticnet_xgboost_tuning.R")
```

该脚本以五个赛季 Brier 的等权平均作为唯一选择指标；先完成全部参数和权重选择，再使用完整 2017–2024 训练并一次性评估冻结的 2025。

## 数据说明

原始 Kaggle ZIP 与解压 CSV 未包含在仓库中。仓库仅提交本项目生成的处理后数据、相关性结果和可复现代码。
