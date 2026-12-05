# 方法演变

| 阶段 | 演变与决策 | 原始资料 |
|---|---|---|
| Phase 1 | 固定 Check/Recompute 改为动态 HelpRequest。SelfRepair 由 Anchor 自己做，Help 有独立多阶段会话。加入严格引用、候选撤销、Submit/Expand/Abort、合法 Draft 回退及反事实分支 | [工程报告](../../experiments/phase1/phase1_report.md) |
| Phase 2A | 以固定策略比较协作开销和同前缀收益。Refinement 增加等前缀内部修正和细分反事实，保留旧运行产物 | [Phase 2A](../../experiments/phase2a/phase2a_report.md) · [Refinement](../../experiments/phase2a_refinement/report.md) |
| Phase 2B | 只修复可确定的 JSON 语法，保留原文本/token 与隐状态。以 10 家族构造监督训练 LoRA，T0 缩短输出但 Draft 命中下降，T1 无 SFT 独有改善 | [Phase 2B](../../experiments/phase2b/report.md) |
| Phase 3A | 分别校准 A/S 成本，收集合法动作的奖励/成本反事实。Full/Numeric 双头与固定、随机及 Oracle 比较，闭环 Learned 退化成只选 Continue | [Phase 3A](../../experiments/phase3a/report.md) |
| Phase 3B 历史 | 局部方向、独立上下文和不同整合方式没有稳定优势。旧 HumanEval+ Standard 25/30 对 Anchor-only 6/30 暴露对照偏差 | [历史协作报告](../../experiments/phase3b_collaboration/report.md) |
| Native 重构与 Stage 2 | Native Continue 保留 IDs、位置和缓存。Checkpoint 无模型额外 Forward，Abort 保留解码状态，Submit 仅注入 Draft。E0 后运行 F1–F3、方向、同预算内部对照与通信消融 | [Native 报告](evidence/phase-report.md) |
| Phase 3D | 选择情况 B，暂停模糊 Frontier 自选任务的性能扩跑。形式边界与有效任务分离，13/21 Draft 含重复信息 | [原审计决策](evidence/audit/final_decision.md) |
| Phase 3E 讨论 | Target、Objective、Premises、Deliverable、Verification Criterion。TC-A Rule-grounded 用规则构造，TC-B Intent-grounded 取已有意图，TC-C Allocator-grounded 由分配器选择。字段结构本身不能决定目标。用户倾向动态分配，未接受 Complete/Verify/Challenge/Repair 四类作为固定 Objective Space | [当前研究状态](OPEN_RESEARCH_QUESTIONS.md) |

Phase 3D 的契约建议是历史决策。Phase 3E 进一步质疑规则式目标和人工类别，具体机制未定。
