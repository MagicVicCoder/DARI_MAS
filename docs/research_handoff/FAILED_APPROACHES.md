# 失败、暂停及未获支持的路线

| 路线与原始动机 | 实现、对照和失败位置 | 决策与保留 |
|---|---|---|
| Fixed JSON Step，便于审计和控制 | 每步新 prompt 与 JSON，使原生推理中断。旧 HumanEval+ Standard 25/30，Anchor-only 6/30，干预相对受削弱基线的收益难解释 | Native 替代默认路径。保留协议资产和旧报告 |
| 模糊 Frontier 自主发现任务，减少预定义工种 | 局部文本交给 Specialist 自选目标。21 例仅 9 个对象明确，13 个 Draft 重复。HumanEval/79 重复现成实现 | 暂停。保留 Frontier 作为候选证据 |
| Full/Local/Selective，试图平衡信息与开销 | 主要改变输入，Full 有全题重解风险，Local 会遗漏远距前提，Selective 转移问题至检索。现有样本未证明这些风险的普遍频率 | 可作为信息条件，暂停作为任务分配创新 |
| Native-intent，从既有文本取得目标 | 启发式匹配未决提示。21/21 回退 F3，无有效直接对照 | 当前实现覆盖不足，保留原生意图作为候选来源 |
| Advance/Verify/Explore，引入可控方向 | 固定前缀上 Advance 与 Verify 的正确题数未超过 F3，Explore 缺有效状态 | 保留控制接口，类别空间开放 |
| Expand，额外本地检查和推理 | 历史记录重建，同 Draft 起跑。对直接 Submit 0/19/2，平均生成增加，预填需另计 | 保留动作，暂停作为主要路径 |
| Specialist SFT，改善真实接口行为 | 200/40 构造训练/验证，T0 Draft 32→20/40，T1 Base/SFT 均 13/18。构造家族共享，复制输入或只给建议 | 暂停继续训练，保留数据和适配流程 |
| Learned Controller，优化奖励/成本 | 旧双头闭环 0.833 与 78.98 秒/题，84 次动作均 Continue。离线标签续推与部署不同，Native 不兼容 | 暂缓训练，保留反事实方法 |
| Rule-based Task Contract，明确交付结构 | 五字段本身不产生任务，人工规则可能仅重写 Frontier | 提案，未实装/验证 |
| Complete/Verify/Challenge/Repair，有限目标便于分配 | 用户认为预定义目标空间依据不足。早期 Advance/Verify 数据仅适用于旧条件 | 未获接受的理论提案，无直接实测 |

[完整数字](EXPERIMENT_LEDGER.md) · [逐题证据](CASE_STUDIES.md) · [Phase 3D 审计](evidence/audit/collaboration_failure_analysis.md)
