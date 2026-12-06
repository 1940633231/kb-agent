# Held-out 40 题证据评测

这份报告只回答一个问题：拿到检索证据后，答案是否真的把公司、年份、指标和
数值绑定在同一份被引证据里。

## 数据集

- 文件：`evals/heldout_40.jsonl`
- 版本：`v1-frozen`
- 规模：40 题，8 个场景各 5 题
- dataset SHA256：`e530a98b7d97df2fa58d71d8ad735cc20c8dab8032c09cac2f83848514e1f574`
- 人工确认：`40/40`
- 开发集：`evals/golden_set_scaled_120.jsonl`，SHA256 `9b91a245...`

40 题覆盖已知/未知实体混问、同公司多年份、多口径、正文概数与表格值、
公司别名、应拒答和跨页表格。它是小样本诊断集，不用来宣称泛化正确率。

## 评分口径

每题按五类记录：

- `fully_correct`
- `partially_correct`
- `incorrect`
- `correctly_refused`
- `wrongly_refused`

数值出现在答案里只算诊断信息，不能单独算正确。`evidence_binding_rate` 要求
公司、年份、指标和数值能从被引 chunk 中得到支持；引用页匹配使用
`chunk_start_page`，chunk 绑定仍使用 `chunk_id`。

对于 mixed/partial 题，另一半未知义务必须明确拒答。静默遗漏算
`not_addressed`，编造数字算 `leaked_value`，不能因为一半答对就判为完整正确。

## 前后对比

基线、上一轮修复和最新报告使用同一套最终评分器：

| 指标 | 基线 | 上一轮修复 | 最新 |
|---|---:|---:|---:|
| `fully_correct` | 3/40 | 6/40 | 15/40 |
| `partially_correct` | 16/40 | 15/40 | 14/40 |
| `incorrect` | 6/40 | 5/40 | 4/40 |
| `correctly_refused` | 5/40 | 5/40 | 5/40 |
| `wrongly_refused` | 10/40 | 9/40 | 2/40 |
| `wrong_refusal_rate` | 0.2857 | 0.2571 | 0.0571 |
| `evidence_binding_rate` | 0.3714 | 0.4571 | 0.8286 |
| `expected_value_presence_rate` | 0.6200 | 0.6400 | 0.8600 |
| `citation_chunk_coverage_rate` | 0.1429 | 0.1714 | 0.3143 |

最新分组结果：

| 场景 | 结果 |
|---|---|
| 别名 | `5 full` |
| 同公司多年份 | `4 full + 1 incorrect` |
| 正文/表格交叉核对 | `2 full + 2 partial + 1 wrongly_refused` |
| 跨页表格 | `2 full + 2 partial + 1 incorrect` |
| 多口径 | `2 full + 2 incorrect + 1 wrongly_refused` |
| mixed / partial / 纯拒答 | 分别为 `5 partial / 5 partial / 5 correctly_refused` |

这些是场景级诊断，不是稳定的泛化估计。

## 发现

1. 原先把“期望数值字符串出现”当作答案正确率会把错绑掩盖掉。加入
   公司/年份/指标/数值联合校验后，`0.6603` 只能解释为开发集上的自动代理
   命中率，不能解释为真实业务正确率。
2. 别名归一化是有效的边界改造：`茅台/美的/顺丰/海康/平安` 被路由到正式
   公司名，并补充 `研发费用/研发投入`、扣非利润等长指标别名后，最新别名组
   达到 `5/5` 完整正确。
3. mixed/partial 题的关键不是“答得更多”，而是把未知部分明确标为语料边界。
   当前纯未知题 5/5 正确拒答，但不支持部分仍可能在运行时 Claim 门禁中留下
   `missing_obligation` 提示；评测已经按“明确拒答”而不是按“答满”计分。
4. 跨页和多口径仍有失败，主要来自精确表格 chunk 未召回、规则把邻近表格
   误判为已覆盖，以及同一指标的正文概数/表格精确值共存。不能把这几个问题
   包装成已解决。

## 面试表述

> 120 题用于开发和路由消融，最新 `0.7587` 是期望数值字符串命中的自动代理指标。
> 为避免把错绑算成答对，我另建了 40 题人工确认的 held-out，要求公司、年份、
> 指标、数值和被引 chunk 联合成立；同口径重评后，完整正确从 3 题提升到
> 15 题，绑定率从 0.3714 提升到 0.8286。剩余问题集中在跨页表格、口径选择和
> 不支持义务的显式拒答，不再继续扩题或堆功能。

## 复现

```powershell
.\.venv\Scripts\python.exe evals\run_heldout_eval.py
.\.venv\Scripts\python.exe evals\run_heldout_eval.py --rescore-existing `
  --output evals\reports\heldout_40_baseline.json
```

最新正式产物：

- `evals/reports/heldout_40_latest_v3.json`
- `evals/reports/heldout_40_latest_v3_rescored2.json`
