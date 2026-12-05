# 实现及档案审计

现有档案位于 `MAS_v1/outputs/native_collaboration_validation/`。21/21 个案例按 HumanEval 6、LiveCodeBench 8、MATH-500 7 分配。分支目录核对得到 F1/F2/F3 63 项、Advance/Verify 42 项、Native-intent 21 项回退记录、SelfRepair/等预算 Abort 42 项、Internal Restart/Expand 42 项。Explore 无结果文件。另有旧提示词试跑 8 项和早期 Followup 失败版本 3 项，均保留在原位置。Continue 的完整轨迹在 `e1_frontier/*-anchor_only.jsonl`，案例包内链接到其终点评分。E0 六个配对和六个专项均在项目原输出目录。 [运行报告](../report.md) · [原评分汇总](../stage2-results.md) · [E0](../e0-comparison.json)

轨迹来自当前 Native Runtime。Anchor-only 记录原生 `prompt_ids`、`generated_ids`、Checkpoint 和 Forward 事件。Phase 3D 审阅的是同一原生前缀上的 F3 Specialist 路径。输入是分节文本，输出有 JSON 包装，Anchor 生成仍是原生 token 流。评分、预算与模型版本继承该轮冻结 Qwen3-8B BF16 设置。

## 真实提示和任务定义

`NativeRuntime.assistance` 选择 `current_frontier`，附紧邻文本。F3 执行脚本从存档快照选预先登记的 F3 span。输入由 Original task、可选 Task sources、Selected local reasoning、可选 Supporting context 和本会话 Private stage 组成。现有代码使用聊天模板构建单个 user 消息，专项部署关闭 Thinking Mode，未记录另设 Specialist system 消息。 [任务构建](../../../../dari/native.py#L199) · [请求渲染](../../../../dari/native.py#L221) · [聊天模板](../../../../dari/hf_backend.py#L31) · [实际输入](../../CASE_STUDIES.md)

> Choose the most useful local goal. Identify one concrete local problem and work it out independently. If a premise is missing, say which one. Write a concise actionable note for the Anchor. Avoid copying the input.

实际输入紧接着限定 512 总 tokens、256 Draft tokens，要求两个字符串字段 `work` 和 `draft`。默认 Auto 把未决目标、检查方向和交付内容留给 Specialist 自行选择。要求避免复制原文，仍允许改写已有结论，也未限定全题重解。Advance 与 Verify 有明确动词，实际动作仍只指向选中对象。Explore 候选和原生意图由 `objects` / `actions` 基于有限规则决定，历史数据无 Explore 开展证据。 [对象与动作](../../../../dari/native.py#L180)

Submit 在形状和长度通过后注入文本。Expand 从同一 Session 保存的 Work/Draft 重新构建输入并预填。Abort 丢弃会话、保留消耗。Stage 2 的 F3 使用合法即 Submit 的固定策略，无法估计已训练 Regulator 的识别能力。 [运行实现](../../../../dari/native.py#L301)

实测记录含 token 计数、分支延迟及峰值分配显存。共享前缀 GPU 成本、所有分支的一致硬件计量及校准 FLOPs 未保存齐全。S 输入在 Expand 重新计算，不能把生成 tokens 当真实成本。逐案记录保留这些计量区别。 [分支统计](case_branch_records.md)
