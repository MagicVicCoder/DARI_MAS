# 可直接复制的新对话提示词

我正在研究 DARI-MAS，仓库是 https://github.com/MagicVicCoder/DARI_MAS 。目标是在相同任务推理预算下，让动态分配的局部辅助和选择性通信带来单 Agent 额外计算无法解释的收益。请先阅读仓库 README、docs/research_handoff/README.md 及其全部链接，并核对代码、历史报告和案例。上游基线是 46f90ea6151095f103533a3ccfacae8ea99bd361，交接提交还包含已验证的本地 Native 修复。

历史由固定 JSON Steps 和动态 HelpRequest 开始。Phase 1 的 63 项回归及 12 条真实功能样本只验证工程。Phase 2B 的 200/40 LoRA 实验缩短了输出，T0 Draft 命中 32/40→20/40，T1 Base/SFT 都是 13/18。Phase 3A 的旧 Learned Controller 0.833，但 84 次动作均 Continue，平均约 79 秒。旧 HumanEval+ Standard 25/30 对 Anchor-only 6/30，因而切换到 Native。真实 E0 6 个逐 token 对照及 6 个专项均通过。

Native Stage 2 固定 24 题、21 个配对前缀。F3 对 Continue 和等预算 Abort 各为 2/19/0，对 SelfRepair 2/19/0，对 Internal Restart 3/18/0。Expand 对 Submit 0/19/2。Native-intent 21/21 回退，Explore 未形成有效配对。Phase 3D 只认定 9/21 个对象明确适合干预，13/21 Draft 含重复。数学题 582 的独占通过仍采用错误根条件，LiveCodeBench 的通过样本也可由内部修正或重启完成。单审阅者、小样本与成本未校准限制结论。

我们暂停当前 Frontier-driven Auto 的性能扩跑。Task Contract 有 Target、Objective、Premises、Deliverable、Verification Criterion，但字段结构未解决如何选择任务。我的倾向是 Reasoning Allocator 根据原生 Anchor 状态动态决定辅助对象和具体辅助目标，最终算法仍开放。请勿默认旧 Frontier、邻段、规则完整契约或 Complete/Verify/Challenge/Repair 四种固定目标必须保留。早期 Advance/Verify 实测与这四种提案不同。

请从理论重新推导任务分配和协作机制。每个可行方法需说明状态输入、目标由何而来、局部独立性、交付和通信条件、预算、可观察反事实、和同模型额外计算的区别，以及可能失败的条件。先对假设做压力测试，提出能证伪的研究问题。在理论设计成立后再讨论代码修改和验证计划，本次新对话从理论审查开始。
