# MH6211 NCAA Feature Correlation Analysis

本项目基于 Kaggle `March Machine Learning Mania 2026` 数据，构造男子与女子 NCAA 篮球队的 Team-Season 特征，并分析历史淘汰赛中各特征差值与比赛结果的相关性。

## 仓库结构

```text
MH6211_group_assignment/
├── code/
│   └── ncaa_feature_correlation_analysis.R
├── result/
│   ├── correlation_men.csv
│   ├── correlation_women.csv
│   ├── correlation_overall_shared_features.csv
│   ├── model_data_men.csv
│   ├── model_data_women.csv
│   ├── model_data_overall_shared_features.csv
│   └── model_variable_meanings.csv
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

脚本默认执行严格版本检查。当前提交的结果文件通过 R 4.6.1 兼容审计运行生成，其中实际分析使用精确版本 `data.table 1.18.4`；正式课程复现建议在上述 R 4.6.0 环境重新运行。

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

## 数据说明

原始 Kaggle ZIP 与解压 CSV 未包含在仓库中。仓库仅提交本项目生成的处理后数据、相关性结果和可复现代码。
