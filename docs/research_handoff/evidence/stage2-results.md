# Stage 2 配对结果

代码评分从原始轨迹提取最后一个完整 Python 围栏，缺少围栏时使用原文。HumanEval 使用 EvalPlus 0.3.1 和 HumanEval+ v0.1.10。LiveCodeBench v6 使用评测提交 `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`。生成代码经 Bubblewrap 隔离执行。

Win/Tie/Loss 以当前方法为主语。E4 通信效用采用后续 Anchor 生成 tokens 除以任务预算作为成本代理，λ 取 0 和 1。实际延迟另行记录。

## humaneval

| 方法 | 正确 / 总数 |
|---|---|
| standard | 6/8 / 6/8 |
| continue | 6/8 / 6/8 |
| F1 | 5/6 / 5/6 |
| F2 | 5/6 / 5/6 |
| F3 | 5/6 / 5/6 |
| advance | 5/6 / 5/6 |
| verify | 5/6 / 5/6 |
| native_intent | 5/6 / 5/6 |
| matched_abort | 5/6 / 5/6 |
| self_repair | 5/6 / 5/6 |
| expand | 5/6 / 5/6 |
| internal_restart | 3/6 / 3/6 |

| 比较 | Win / Tie / Loss |
|---|---|
| F3 vs continue | 0 / 6 / 0 |
| F3 vs self_repair | 0 / 6 / 0 |
| F3 vs internal_restart | 2 / 4 / 0 |
| F3 vs matched_abort | 0 / 6 / 0 |
| expand vs F3 | 0 / 6 / 0 |

Submit 对 Abort，收益 / 持平 / 伤害为 0 / 6 / 0。
平均 ΔQ（λ=0 / 1）为 0.000 / -0.045。
Expand 平均多用 44.2 个生成 tokens。

## math500

| 方法 | 正确 / 总数 |
|---|---|
| standard | 5/8 |
| continue | 5/8 |
| F1 | 4/7 |
| F2 | 3/7 |
| F3 | 5/7 |
| advance | 4/7 |
| verify | 5/7 |
| native_intent | 5/7 |
| matched_abort | 4/7 |
| self_repair | 3/7 |
| expand | 4/7 |
| internal_restart | 4/7 |

| 比较 | Win / Tie / Loss |
|---|---|
| F3 vs continue | 1 / 6 / 0 |
| F3 vs self_repair | 2 / 5 / 0 |
| F3 vs internal_restart | 1 / 6 / 0 |
| F3 vs matched_abort | 1 / 6 / 0 |
| expand vs F3 | 0 / 6 / 1 |

Submit 对 Abort，收益 / 持平 / 伤害为 1 / 6 / 0。
平均 ΔQ（λ=0 / 1）为 0.143 / -0.156。
Expand 平均多用 42.9 个生成 tokens。

## livecodebench

| 方法 | 正确 / 总数 |
|---|---|
| standard | 0/8 |
| continue | 0/8 |
| F1 | 0/8 |
| F2 | 0/8 |
| F3 | 1/8 |
| advance | 0/8 |
| verify | 0/8 |
| native_intent | 1/8 |
| matched_abort | 0/8 |
| self_repair | 1/8 |
| expand | 0/8 |
| internal_restart | 1/8 |

| 比较 | Win / Tie / Loss |
|---|---|
| F3 vs continue | 1 / 7 / 0 |
| F3 vs self_repair | 0 / 8 / 0 |
| F3 vs internal_restart | 0 / 8 / 0 |
| F3 vs matched_abort | 1 / 7 / 0 |
| expand vs F3 | 0 / 7 / 1 |

Submit 对 Abort，收益 / 持平 / 伤害为 1 / 7 / 0。
平均 ΔQ（λ=0 / 1）为 0.125 / 0.077。
Expand 平均多用 133.8 个生成 tokens。
