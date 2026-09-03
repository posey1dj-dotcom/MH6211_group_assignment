# 男子 NCAA 多模型调优结果包

## 最终结论

- 特征方案：SFFS 阈值 0.001
- 输入特征：MasseyStdDiff、OffEffDiff、ConferenceStrengthDiff
- 最终模型：0.50 × ElasticNetLinear + 0.50 × XGBoost
- 2017–2024 expanding-window pooled OOF Brier：0.195980
- 相对同方案 Logistic 改善：0.004613
- 冻结 2025 Validation Brier：0.179359

## 最先看哪些文件

1. `men_multi_model_tuning.xlsx`：格式化汇总和全部核心结果。
2. `men_multi_model_tuning.md`：完整方法、参数、排名、验证和泄漏检查。
3. `men_model_tuning_submission_2026.csv`：最终 2,278 条 2026 概率，可直接交给后续同学。
4. `men_multi_model_tuning.R`：可复现脚本。

## 输入与输出定义

- Team1 固定为较小 TeamID，Team2 固定为较大 TeamID。
- Outcome=1 表示 Team1 获胜；Outcome=0 表示 Team2 获胜。
- 所有预测变量均为 Team1 特征减 Team2 特征。
- 2026 数据没有 Outcome；`Pred` 是 Team1 获胜概率。

## 运行环境

R 4.6.0；tidyverse 2.0.0；data.table 1.18.4；tidymodels 1.5.0；glmnet 5.0；xgboost 3.2.1.1；lightgbm 4.7.0；randomForest 4.7-1.2；pROC 1.19.0.1；ggplot2 4.0.3；renv 1.2.4；CatBoost 1.2.10。
