# 当前架构与验证边界

| 状态 | 对象 | 证据 |
|---|---|---|
| Implemented | 原生 Anchor、确定性边界、邻段、目标候选、固定方向、独立 Standard CoT、私有会话及注入 | [源码路径](PROJECT_AND_CODEBASE.md) |
| 工程验证 | Mock/Scripted 状态隔离、合法动作、私有历史、格式解析。随机小型 Qwen2 CPU 检查独立 greedy 和增量缓存 | [Native tests](../../tests/test_native.py) · [HF integration](../../tests/test_hf_integration.py) |
| Experimentally Validated | 真 Qwen3-8B E0 6+6，Stage 2 固定分支及离线评分 | [实验台账](EXPERIMENT_LEDGER.md) |
| Proposed but Not Validated | Task Contract、动态学习式 Target 与 Objective、基于可验证信息增量的 Regulator | [研究问题](OPEN_RESEARCH_QUESTIONS.md) |
| Rejected / Suspended | 默认 Frontier-driven Auto 的性能扩跑，继续 Specialist SFT、旧 Controller 部署及固定四种 Objective 的正式采用 | [失败方法](FAILED_APPROACHES.md) |

Native KV 复用仅覆盖兼容的活动前缀。分支重放和注入需处理输入。Expand 保留合法 Work/Draft，但会重新预填 Specialist。现有合法性检查不能判断真实信息价值。Native CLI 拒绝旧 Controller checkpoint，旧动作编码、分支数据与成本模型不可直接迁移。模型同权重、各自独立采样和状态，真实能力互补仍待证明。

本地修复包括独立 Standard 对照、持续前缀缓存、无 Specialist 时的 Anchor-only 支持，以及此前已验证的 Specialist 分节文本输入。归档仅收录以上既有工作。 [阶段证据](evidence/phase-report.md)
