# 男子 NCAA Beam-SFFS 特征选择分析

## 1. 分析目标

本轮分析将主要评价指标改为 **Brier Score**，并从零特征的截距逻辑回归开始，通过 Beam-SFFS、浮动删除和 Pairwise rescue 筛选男子 NCAA 特征。

时间边界严格固定为：

- 搜索数据：2017–2024；2020 年没有 NCAA 淘汰赛 Outcome，自动跳过。
- 冻结 Validation：2025，不参与特征搜索、Beam 排名、早停、Pairwise rescue 或其他调参。
- Test：2026，没有 Outcome，只生成比赛概率。

## 2. Exact redundancy 处理

29 个候选特征中存在两组精确线性关系：

- `AvgOppPtsDiff = AvgPtsDiff - PointDiffDiff`，Train 最大绝对残差为 2.13e-14。
- `DefEffDiff = OffEffDiff - NetEffDiff`，Train 最大绝对残差为 4.44e-14。

因此在搜索开始前移除 `AvgOppPtsDiff` 和 `DefEffDiff`，保留 27 个候选特征。这是代数冗余处理，不是因为两个特征与 Outcome 的关系为负。

## 3. Expanding-window season CV

搜索阶段使用按时间顺序扩展的 5 个 fold：

| Fold | 训练赛季 | 留出赛季 | Train N | Held-out N |
|---:|---|---:|---:|---:|
| 1 | 2017–2018 | 2019 | 134 | 67 |
| 2 | 2017–2019 | 2021 | 201 | 66 |
| 3 | 2017–2021 | 2022 | 267 | 67 |
| 4 | 2017–2022 | 2023 | 334 | 67 |
| 5 | 2017–2023 | 2024 | 401 | 67 |

每个 fold 的标准化均值、标准差和逻辑回归系数只由该 fold 的历史训练赛季估计。五个 held-out 赛季的 334 条预测合并后计算总体 OOF Brier；各赛季 Brier 和标准差只作为稳定性诊断，不参与 Beam 排名。

## 4. Beam-SFFS 算法

算法设置如下：

1. 从 intercept-only logistic regression 开始。
2. 每轮从当前 Beam 中的每个子集加入一个剩余特征。
3. 所有唯一子集仅按总体 OOF Brier 从低到高排序，保留前 5 个，`beam width = 5`。
4. 对保留状态执行浮动删除：如果移除某个已选特征能降低 OOF Brier，则允许删除并重新排列 Beam。
5. 若最佳单特征扩展的 Brier 改善 `<0.001`，触发 Pairwise rescue，从当前 Beam 尝试所有剩余特征对。
6. 只有当最佳特征对改善 `>=0.001` 时才同时加入；否则停止。

全部过程共评估 1,625 个唯一特征子集。

## 5. 搜索路径与早停

| 阶段 | 新增特征 | 特征数 | 总体 OOF Brier | 相对改善 | 决策 |
|---|---|---:|---:|---:|---|
| Intercept only | 无 | 0 | 0.251323 | — | 起点 |
| Forward 1 | MasseyStdDiff | 1 | 0.206004 | 0.045320 | 接受 |
| Forward 2 | OffEffDiff | 2 | 0.202784 | 0.003220 | 接受 |
| Forward 3 | ConferenceStrengthDiff | 3 | 0.200593 | 0.002191 | 接受 |
| Forward 4 | AvgBlkDiff | 4 | 0.200029 | 0.000564 | 未达到 0.001，触发 rescue |
| Pairwise rescue | AvgBlkDiff + TempoDiff | 5 | 0.199768 | 0.000824 | 未达到 0.001，停止 |

Pairwise rescue 找到了数值上更低的 Brier，但改善只有 0.000824。按照预先确定的早停规则，该特征对必须拒绝，不能在看到结果后降低阈值。

最终选择：

`MasseyStdDiff + OffEffDiff + ConferenceStrengthDiff`

## 6. OOF 表现与稳定性

| 模型 | 特征数 | 总体 OOF Brier | 各赛季均值 | 各赛季 SD |
|---|---:|---:|---:|---:|
| Beam-SFFS Selected | 3 | **0.200593** | 0.200604 | 0.017445 |
| Baseline 1：SeedDiff | 1 | 0.207827 | 0.207873 | 0.018026 |
| Baseline 2 | 4 | 0.207925 | 0.207950 | 0.021590 |
| Intercept Only | 0 | 0.251323 | 0.251320 | **0.003510** |
| Full 27 | 27 | 0.265124 | 0.265028 | 0.051530 |

Intercept Only 的跨赛季波动最小，但预测力明显不足。Beam-SFFS 同时取得最低总体 OOF Brier，并比 Baseline 1、Baseline 2 和 Full 27 更稳定。Full 27 的 OOF Brier 和赛季间波动均最差，说明小样本 expanding CV 下存在明显过拟合。

Beam-SFFS 每个 held-out 赛季的 Brier：

| 留出赛季 | Brier |
|---:|---:|
| 2019 | 0.171346 |
| 2021 | 0.204391 |
| 2022 | 0.204101 |
| 2023 | 0.218420 |
| 2024 | 0.204762 |

2023 是该模型表现最弱的 OOF 赛季，但没有出现单一赛季极端失效。

## 7. 冻结的 2025 Validation

特征搜索完全结束后，才首次计算 2025 结果：

| 模型 | 特征数 | 2025 Brier | LogLoss | AUC | Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline 2 | 4 | **0.159408** | **0.485894** | **0.883700** | 0.761194 |
| Full 27 | 27 | 0.163599 | 0.490634 | 0.843407 | 0.746269 |
| Beam-SFFS Selected | 3 | 0.166241 | 0.501205 | 0.854396 | 0.776119 |
| Baseline 1 | 1 | 0.166450 | 0.505970 | 0.873626 | **0.791045** |
| Intercept Only | 0 | 0.248060 | 0.689265 | 0.500000 | 0.582090 |

这里必须区分两个结论：

- **搜索阶段胜者**是 Beam-SFFS 三特征模型，因为其 expanding-window OOF Brier 最低。
- **冻结 2025 胜者**是原 Baseline 2，因为其 2025 Brier 最低。

为了保持 2025 的冻结性质，本轮没有根据 2025 结果重新搜索、修改阈值或替换 SFFS 选择结果。2025 的差异说明单个赛季存在分布变化，也说明最终模型选择仍有不确定性。

## 8. 最终特征解释

- `MasseyStdDiff`：两队在多个 Massey 排名系统之间排名分歧程度的差值。更低通常意味着不同系统对球队实力判断更一致。
- `OffEffDiff`：两队每 100 回合得分能力之差，正值表示 Team1 的进攻效率更高。
- `ConferenceStrengthDiff`：两队所属联盟整体实力之差，正值表示 Team1 来自更强的联盟。

在 2017–2024 全部 Train 上拟合时，`MasseyStdDiff` 和 `OffEffDiff` 的逻辑回归系数显著；`ConferenceStrengthDiff` 的 p 值为 0.1143。SFFS 的选择依据是跨赛季 OOF Brier，而不是单个系数的 p 值，因此不应仅凭 p 值删除该项。

## 9. 数据泄漏检查

未发现明显的数据泄漏：

- Team-Season 特征只使用 NCAA 淘汰赛开始前的信息。
- Team1 始终为较小 TeamID，Outcome 不通过 winner/loser 方向进入预测变量。
- 每个 expanding fold 只用更早赛季拟合标准化参数和模型。
- 2025 在搜索完成前没有参与评分、排序、早停、rescue 或调参。
- 2026 输出不含 Outcome，因此无法计算 Test Brier。

## 10. 环境说明

脚本默认严格检查指定的 R 4.6.0 和包版本。当前结果在本机 R 4.6.1 兼容审计模式下生成，其中 `data.table` 为 1.18.4；本机未安装 `pROC` 时，AUC 使用等价的秩统计量计算。正式课程复现应在指定环境中重新运行。

