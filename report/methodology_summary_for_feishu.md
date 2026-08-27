# NCAA 比赛预测：方法与结果（精简完整版）

## 1. 数据处理与预测目标

项目使用 Kaggle `March Machine Learning Mania 2026` 的原始 CSV。代码先检查实际字段，再从常规赛详细数据聚合 Team-Season 特征。相关性分析覆盖男子、女子和男女共有特征；后续 Baseline 与特征选择只针对男子比赛。

为避免 Winner/Loser 方向造成结果泄漏，每场 NCAA 历史淘汰赛统一规定：

- `Team1 = 较小 TeamID`，`Team2 = 较大 TeamID`；
- `Outcome=1` 表示 Team1 获胜；
- `Outcome=0` 表示 Team2 获胜；
- 所有预测变量均为 `FeatureDiff = Team1 特征 − Team2 特征`。

因此，模型中不包含 Winner/Loser 身份、NCAA 比分或赛后统计。

## 2. Team-Season 特征

男女共有 24 个特征：WinPct、PointDiff、AvgPts、AvgOppPts、OffEff、DefEff、NetEff、eFG%、FG%、3P%、FT%、TO Rate、OR%、DR%、FT Rate、场均助攻、抢断、盖帽、篮板、Tempo、Elo、SOS、Conference Strength 和 Recent Form。男子额外加入 Massey Mean、Median、Min、Std 和 Seed，共 29 个特征。

主要构造口径如下：

- OffEff、DefEff 和 NetEff 按每 100 回合计算；
- eFG% 同时考虑两分球与三分球价值；
- Tempo 为场均估算回合数；
- Elo 每赛季从 1500 开始，`K=20`，考虑 100 Elo 的主场优势；
- SOS 为全部常规赛对手赛季末 Elo 的平均值；
- Conference Strength 为同赛季同联盟其他球队的平均 NetEff，不包含球队自身；
- Recent Form 为最后 10 场常规赛胜率；
- Massey 只使用 NCAA 首场比赛之前各排名系统的最后一次排名，再计算 Mean、Median、Min 和 Std；
- Seed 提取男子 NCAA 数字种子，数字越小通常代表球队越强。

## 3. 相关性与描述性统计

总体相关性分析使用全部可用历史完整样本：男子 2003–2025 共 1,449 场，女子 2010–2025 共 961 场；2020 年没有 NCAA 淘汰赛，因此跳过。男女合并共有特征共 2,410 场。

每个 FeatureDiff 与 Outcome 分别计算 Pearson 和 Spearman，并定义：

`CorrValue = (|Pearson| + |Spearman|) / 2`

三个结果表均按 CorrValue 从高到低排列：

- `correlation_men.csv`：男子 29 个变量；
- `correlation_women.csv`：女子 24 个变量；
- `correlation_overall_shared_features.csv`：男女共有的 24 个变量。

低相关变量不会在这一步被删除；相关性仅用于分析、排序和后续候选顺序。三份可直接建模的数据以 Outcome 为第一列，其余变量按 CorrValue 排序，不包含 Season、TeamID 和比分。

描述性统计包括 N、缺失值、均值、标准差、四分位数、最小值、最大值以及 Outcome=0/1 的组内均值。三份模型数据均无缺失值和完全重复行，Outcome 两类接近 1:1，因此不进行缺失值填补或类别重采样。

## 4. 男子建模切分与 Baseline

最终男子模型采用固定时间切分：

- 2017–2024：Train 与特征搜索，共 468 场，2020 自动跳过；
- 2025：Validation，共 67 场；
- 2026：Test，无 Outcome，只输出概率。

首先比较四组逻辑回归参照：

| 模型 | 特征 |
|---|---|
| Baseline 0 | 固定预测 `p=0.5` |
| Baseline 1 | SeedDiff |
| Baseline 2 | SeedDiff + NetEffDiff + SOSDiff + EloDiff |
| Full Model | 29 个候选变量，去除精确冗余后实际估计 27 个 |

Baseline 2 并非机械选取相关性最高的四项，而是结合 Train 相关性、特征耦合和篮球含义得到：Seed 代表赛前种子，NetEff 代表按回合调整的攻防净效率，SOS 代表赛程强度，Elo 代表考虑对手质量的动态实力。NetEff 与 PointDiff 高度重复，因此保留更能控制比赛节奏的 NetEff；Elo 与 WinPct 高度重复，因此保留信息更完整的 Elo。

所有连续变量只使用训练数据的均值和标准差进行标准化。当前统一主指标为 Brier Score；LogLoss、AUC 和 Accuracy 作为辅助指标。2025 Validation 中 Baseline 2 的 Brier 为 0.159408，是四组 Baseline/Full Model 中最低的。

## 5. 高耦合与 exact redundancy 处理

在 2017–2024 Train 内，对每一对男子特征计算：

`Coupling = (|Pairwise Pearson| + |Pairwise Spearman|) / 2`

`Coupling ≥ 0.90` 标记为高耦合。最高的一对是 MasseyMeanDiff 与 MasseyMedianDiff，Coupling 为 0.9991。两者分别做单因素逻辑回归时都显著且方向合理；同时进入模型后系数方向和标准误不稳定，说明问题来自严重共线，而不是某个变量真正产生“负面影响”。在需要精简的无惩罚逻辑回归中，保留单独验证表现略优的 MasseyMeanDiff。

负系数本身不作为删除依据。例如 Seed 和 Massey 数字越小越好，所以它们与 Outcome 呈负相关完全合理。变量只因精确线性依赖或样本外表现问题处理，而不会因为系数为负被删除。

代数审计发现：

- `AvgOppPtsDiff = AvgPtsDiff − PointDiffDiff`；
- `DefEffDiff = OffEffDiff − NetEffDiff`。

因此在 Full Model 和 SFFS 搜索前移除 AvgOppPtsDiff 与 DefEffDiff，将候选池由 29 个降为 27 个。原始 29 特征相关性表仍完整保留。

## 6. Expanding-window OOF Brier

特征搜索不使用随机 CV，而使用按时间顺序扩展的 season CV：

| Fold | 训练赛季 | 留出赛季 |
|---:|---|---:|
| 1 | 2017–2018 | 2019 |
| 2 | 2017–2019 | 2021 |
| 3 | 2017–2021 | 2022 |
| 4 | 2017–2022 | 2023 |
| 5 | 2017–2023 | 2024 |

每个 fold 的标准化参数和逻辑回归系数只由更早赛季估计。五个 held-out 赛季共 334 条预测合并后计算总体 OOF Brier，作为唯一搜索指标；各赛季 Brier 及其标准差只用于稳定性诊断。

2025 在特征搜索、Beam 排名、早停、Pairwise rescue 和调参阶段完全冻结。

## 7. Beam-SFFS、早停与 Pairwise rescue

搜索从 intercept-only logistic regression 开始，而不是预先放入任何特征。算法设置为：

- `beam width = 5`；
- 每轮从当前 Beam 的每个子集加入一个剩余特征；
- 所有唯一子集按 pooled OOF Brier 排序，保留前 5 个；
- SFFS 浮动步骤允许删除已选变量，只要删除能降低 OOF Brier；
- 当前最小改善阈值为 `0.0005`；
- 若最佳单特征改善 `<0.0005`，测试所有剩余特征对；
- Pairwise rescue 改善仍 `<0.0005` 时停止。

本轮共评估 1,563 个唯一子集，搜索路径为：

| 步骤 | 新增变量 | OOF Brier | 改善 | 决策 |
|---|---|---:|---:|---|
| 起点 | Intercept only | 0.251323 | — | 起点 |
| 1 | MasseyStdDiff | 0.206004 | 0.045320 | 接受 |
| 2 | OffEffDiff | 0.202784 | 0.003220 | 接受 |
| 3 | ConferenceStrengthDiff | 0.200593 | 0.002191 | 接受 |
| 4 | AvgBlkDiff | 0.200029 | 0.000564 | 接受 |
| 5 | TempoDiff | 0.199768 | 0.000260 | 拒绝，触发 rescue |
| Rescue | ORPctDiff + AvgRebDiff | 0.199596 | 0.000433 | 未达阈值，停止 |

最终选择四个特征：

`MasseyStdDiff + OffEffDiff + ConferenceStrengthDiff + AvgBlkDiff`

原 `0.001` 阈值只选择前三项，OOF Brier 为 0.200593；改为 `0.0005` 后加入 AvgBlkDiff，OOF Brier 降至 0.200029，但逐赛季 Brier SD 从 0.017445 增至 0.019060。因此新阈值略微改善总体概率误差，同时跨赛季稳定性略弱。

## 8. 最终比较、验证与预测

2017–2024 expanding-window OOF 结果：

| 模型 | 特征数 | OOF Brier |
|---|---:|---:|
| 四特征 Beam-SFFS | 4 | **0.200029** |
| Baseline 1 | 1 | 0.207827 |
| Baseline 2 | 4 | 0.207925 |
| Intercept only | 0 | 0.251323 |
| Full 27 | 27 | 0.265124 |

冻结的 2025 Validation 中，四特征 SFFS 的 Brier 为 0.163346，Baseline 2 为 0.159408。因此结论需要分开表述：Beam-SFFS 是 expanding-window OOF 的搜索胜者；Baseline 2 是 2025 单赛季 Validation 的胜者。不能利用 2025 结果回头修改本轮特征，否则会破坏冻结验证。

生成 2026 预测时，使用 2017–2025 重新拟合模型。68 支男子种子队产生 `C(68,2)=2,278` 个潜在对阵，输出 Team1 获胜概率；2026 没有 Outcome，因此目前不能计算 Test Brier。

## 9. 数据泄漏检查与限制

未发现明显代码层面的结果泄漏：常规赛特征和 Massey 排名均早于 NCAA 淘汰赛；Team1 由 TeamID 大小决定；每个 CV fold 只使用过去赛季；2025 不进入当前 SFFS 搜索；2026 文件不含 Outcome。

需要说明的是，0.001 与 0.0005 两个版本的 2025 表现都已经被查看，因此 2025 应定位为 Validation，而不是最终独立 Test。后续不应继续根据 2025 反复调阈值；真正独立的最终检验需要等待 2026 比赛结果。

## 10. 复现环境

目标环境为 R 4.6.0，以及项目指定的 tidyverse 2.0.0、data.table 1.18.4、tidymodels 1.5.0、glmnet 5.0、xgboost 3.2.1.1、lightgbm 4.7.0、randomForest 4.7-1.2、pROC 1.19.0.1、ggplot2 4.0.3、renv 1.2.4 和 CatBoost 1.2.10。脚本使用相对路径，可直接在 RStudio 项目根目录运行。
