# 实验台账

## 历史结构化 Runtime

| 阶段 | 样本和实际结果 | 证据及边界 |
|---|---|---|
| Phase 1 Engineering Validation | 原始 52 项，2 跳过，最终 63 全过。Qwen3-8B 12 个样本中 10 Finish、1 Step Limit、1 Anchor Format Failure，共 45 合法、6 非法输出。4 个提示修复复验独立记录 | 动态请求、SelfRepair、三阶段 Expand/Submit、多会话隔离和 Abort。SFT/DPO 一步 smoke 有梯度和更新，DPO margin 未改善。A 32 次、S 19 次，输入/输出分别 10382/4061 与 7692/4290，总模型时间约 504 秒，成本未校准。 [原报告及指纹](../../experiments/phase1/phase1_report.md) |
| Phase 2A 与 Refinement | 冻结模型、固定策略与同前缀对照，分别保存原结果及重评 | [Phase 2A](../../experiments/phase2a/phase2a_report.md) · [Refinement](../../experiments/phase2a_refinement/report.md) |
| Phase 2B LoRA | 200 train、40 dev，10 构造家族，BF16 r16、α32、dropout .05，AdamW 2e−5，batch 1 累积 8，两轮 50 步，seed 20261126，15,335,424 可训练参数，冻结检查通过 | loss 1.376→0.502，未证明开放任务泛化。 [训练和完整统计](../../experiments/phase2b/report.md) |
| Phase 2B T1 | 36 新题产生 18 合法前缀。Continue、SelfRepair、Extended 各 10/18，Help-Base 与 Help-SFT 均 13/18。SFT 对 Base 0/18/0，对 Continue 与 Extended 各 3/15/0 | 模型耗时分别约 531、464、666、739、824 秒，未校准。Local Oracle A/B/C/D 分别 11/12/14/14（各 18），SFT 未增加 Base 的事后覆盖。 |
| Phase 2B T2 | 同 Draft 的 17 对中 3 beneficial、14 neutral、0 harmful。Submit/Abort 的未来 A 生成 4887/5997 tokens | gsm8k:992 错误 Draft 后终局通过，precalculus/697 的短数值并非符号证明，证据、概率及数学错误见原报告。 |
| Phase 3A C0 | 独立校准平均相对误差 3.38%，A/S MAE 691.26/74.24 ms | 同步串行毫秒，设备共享负载，旧协议范围。 |
| Phase 3A C1–C2 | Train 36 题，Anchor 55 项、Specialist 43 项、333 rollout。Dev 12 题、16/15 项、104 rollout | 按动作奖励、未来耗时和全部 Win/Tie/Loss 见 [原表](../../experiments/phase3a/report.md#c1c2-实测数据)。固定续推，未覆盖 Wide 和第三阶段。 |
| Phase 3A C3–C4 | Full 最佳步 5、Reward MAE/MSE .282/.118。Numeric 最佳步 65、.286/.122 | [Full/Numeric、固定、Random、Oracle 的 Reward、Utility、Regret](../../experiments/phase3a/report.md#c3c4-训练与开发集评价)。有限单次 rollout，离线价值可能偏离闭环。 |
| Phase 3B 历史 | 旧 HumanEval/HE+/LCB 的 Standard 为 26/30、25/30、6/20，Anchor-only 6/30、6/30、1/20，Help 12/30、12/30、1/20 | [历史完整对照](../../experiments/phase3b_collaboration/report.md)。不能与 Native 分支合并。 |

| T0 指标（每组 40） | Base | SFT |
|---|---:|---:|
| Format Valid | 40 | 38 |
| Delivered | 40 | 38 |
| Draft Expected Match | 32 | 20 |
| Work Expected Match | 14 | 21 |
| Both Match | 14 | 18 |
| Output Tokens | 8941 | 4620 |

Work 更短且命中增加，Draft 匹配及交付下降。匹配指标是受限自动代理。早期代码题负例见历史 Phase 3B，协议内终局成功不能说明数学或证据推导正确。

| C5（各 12） | 平均奖励 | 平均毫秒 |
|---|---:|---:|
| Anchor | .667 | 20209.1 |
| Bootstrap | .667 | 20729.2 |
| Extended | .583 | 26867.2 |
| Help | .750 | 31474.2 |
| Learned | .833 | 78976.5 |
| Repair | .583 | 30607.3 |

Learned 的 84 次动作均为 Continue。训练数据和闭环策略的差异会改变动作价值。 [C0–C5 全表](../../experiments/phase3a/report.md)

## Native Runtime

冻结 Qwen3-8B BF16、Thinking Mode off、A greedy、S temperature .7/top-p .95。任务预算 HE/MATH 4096、LCB 8192，S 单阶段 512、Draft 256，seed 7。E0 6 个逐 token 配对与 6 个状态专项全部通过，包含停止原因、答案、兼容 KV 复用及无额外 Forward。24 道固定题产生 72 个 Checkpoint，F1 72/72、F2/F3 62/72，21 个共同前缀。

| 方法 | HumanEval+ | MATH-500 | LiveCodeBench |
|---|---:|---:|---:|
| Standard CoT 全题 | 6/8 | 5/8 | 0/8 |
| Continue 配对 | 5/6 | 4/7 | 0/8 |
| F1 | 5/6 | 4/7 | 0/8 |
| F2 | 5/6 | 3/7 | 0/8 |
| F3 | 5/6 | 5/7 | 1/8 |
| Advance | 5/6 | 4/7 | 0/8 |
| Verify | 5/6 | 5/7 | 0/8 |
| SelfRepair | 5/6 | 3/7 | 1/8 |
| Internal Restart | 3/6 | 4/7 | 1/8 |
| 等预算 Abort | 5/6 | 4/7 | 0/8 |
| Expand | 5/6 | 4/7 | 0/8 |

HumanEval base 的 Standard 也是 6/8，其他分数见原表。F3 对 Continue/SelfRepair/Restart 分别 2/19/0、2/19/0、3/18/0。Native-intent 21/21 回退，Explore 无合法配对。Submit 对 Abort 2 有益、19 持平、0 有害。Expand 对 Submit 0/19/2，三数据集平均多生成 44.2、42.9、133.8 tokens。λ=1 的 ΔQ 为 −.045、−.156、+.077，代价仅以未来生成 token 为代理，未校准预填。 [E0](evidence/e0-comparison.json) · [Stage 2 全表](evidence/stage2-results.md)

## Phase 3D 审计

单一审阅者对 21 个配对前缀评分，无法严格盲评。9/21 对象明确，13/21 Draft 含重复。邻段提供一些被引用的变量和限制，必要性未证实。582 错误根条件仍通过，LCB 3785 自修和重启也成功，HE 148 重述排序和边界。 [逐例审计](evidence/audit/case_by_case_audit.md) · [案例索引](CASE_STUDIES.md)
