# kb-agent 阶段最终交付说明

> 初始收尾：2026-11-10
> 当前最终评测：2026-12-06
> 分支：`master`（由 `codex/stage0-corpus-expansion` 合并）
> 当前正式报告：`evals/reports/scaled_generation_final_2026-12-06.json`
> 数据集：`evals/golden_set_scaled_120.jsonl` v2
> manifest SHA256：`9b91a2457f47afab5de9968f9dfebef72e72598abdf4e8a58ef95c4e1417d29f`

## 1. 阶段状态

本阶段可以收尾。

已完成范围：

- 30 家公司、90 份年报、37,958 chunk 的语料扩展与审计。
- P0 证据义务契约、P1 Claim 门禁、P2 上下文预算。
- P3 120 题扩展评测集和 v2 营业总收入口径修正。
- 多公司、多年份和完整公司 × 年份矩阵的检索前实体路由。
- L2 / L3a / L3b 三档正式消融。
- 三轮 hybrid L3b 生成评测。
- 评测适配器、runner、报告契约测试和逐题失败归因。

## 2. 数据与评测

120 题源文审计：

```text
records = 120
normal = 120
review = 0
high_risk = 0
fail = 0
```

v2 修正内容：

- 美的集团 2023-2025 年三道题由错误的“营业收入”口径改为“营业总收入”。
- 数值改为利润表精确千元值，而不是正文四舍五入的亿元概数。
- 数据构建器同步修正，后续重建不会再次把营业总收入误标为营业收入。

## 3. 路由消融

| 档位 | Recall@5 | Route 覆盖 | 缺失义务率 | 重试率 | 平均秒/题 | 污染率 |
|---|---:|---:|---:|---:|---:|---:|
| L2 | 0.9762 | 0.9476 | 0.0762 | 0.0000 | 44.6214 | 0.0095 |
| L3a | 1.0000 | 0.9905 | 0.0000 | 0.0000 | 37.2332 | 0.0000 |
| L3b | 1.0000 | 0.9905 | 0.0000 | 0.0917 | 55.4650 | 0.0000 |

正式 summary：

```text
acceptance.all_passed = true
L3a single-company single-year latency ratio = 0.769317
all reports evaluated = 120
all reports use the same v2 manifest SHA
```

## 4. 三轮 hybrid L3b 生成

| 指标 | 均值 | 标准差 |
|---|---:|---:|
| 答案正确率 | 0.7587 | 0.0118 |
| Claim 支持率 | 0.8107 | 0.0176 |
| 不支持 Claim 率 | 0.1893 | 0.0176 |
| Grounding 通过率 | 0.9866 | 0.0048 |
| 引用完整覆盖率 | 0.9866 | 0.0048 |
| 拒答正确率 | 1.0000 | 0.0000 |
| 上下文溢出率 | 0.0000 | 0.0000 |
| 重试率 | 0.0167 | 0.0000 |
| 平均秒/题 | 9.6643 | 0.1808 |

分题型答案正确率：

```text
fact = 0.7685
table = 0.7778
cross_document = 0.6889
```

## 5. 验证结果

```text
全量业务测试：241 passed
环境：Postgres 容器已启动，外部 `rag-eval` v0.1.1 已安装
```

所有正式报告都包含 120 条逐题明细，三轮生成合计 360 条逐题记录。

## 6. 主要产物

- `evals/reports/routing_ablation_summary.json`
- `evals/reports/scaled_generation_final_2026-12-06.json`
- `evals/reports/heldout_40_latest_v3_rescored2.json`
- `evals/reports/context_budget.json`
- `evals/reports/scaled_golden_set_audit.json`
- `evals/reports/layer_matrix.json`
- `docs/routing-ablation-results.md`
- `docs/generation-eval-v2.md`

## 7. 已知短板

1. 跨文档题答案正确率提升到 `0.6889`，仍是生成阶段首要问题。
2. Claim 支持率 `0.810733`，已超过 `0.8`，但余量仍小。
3. 表格抽取后仍是扁平文本，行列语义需要模型重新推断。
4. held-out 中多口径和跨页表格仍有错误与部分正确。
5. hybrid L3b 平均约 9.66 秒/题，主要耗时仍在 CPU rerank。

## 8. 收尾结论

检索、路由、生成优化、上下文预算和完整评测已经闭环。最新三轮生成与
held-out 均通过正式门槛，可以结束当前交付阶段。
