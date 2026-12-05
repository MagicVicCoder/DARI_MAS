# DARI-MAS 阶段实验报告

## 阶段判断

E0 和 Stage 2 的主要配对实验已形成可汇报的阶段结果。冻结的 Qwen3-8B 在少数题上从局部辅助中获益，额外一轮 Expand 在本批样本上未提高通过率。当前优先整理机制证据，暂缓 60 题扩大验证和训练。继续用同一提示词扩跑，无法解决 Native-intent 全回退或 Frontier 缺少语义核查的问题。

## 设置与工程验证

在 Ubuntu 22.04.5 和 RTX 3090 上使用项目上游 `46f90ea6151095f103533a3ccfacae8ea99bd361` 加本地修复。模型为 Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`，BF16，关闭 Thinking Mode。Anchor 使用 greedy，Specialist 使用 temperature 0.7、top-p 0.95。HumanEval 和 MATH-500 的任务预算为 4096 tokens，LiveCodeBench 为 8192，单阶段 Specialist 上限为 512，Draft 上限为 256。样本清单使用种子 7。HumanEval、HumanEval+ 和 LiveCodeBench v6 在 Bubblewrap 内评分，MATH-500 使用数学等价性评分。代码从原始轨迹统一提取最后一个完整 Python 围栏。 [环境与复现](report.md)

E0 六道题的初始输入、生成 token、停止原因和提取答案均一致。Anchor-only 跨 Checkpoint 复用 KV Cache，无额外 Forward。六道专项题确认了状态构建无 Forward、Implicit Help 只调用 Specialist，以及 Abort 后在相同后续生成上限内逐 token 一致。早期 JSON 输入导致 Specialist 复述输入并超出预算。改用分节文本后，E1 的 63 个分支均生成了合法 Draft。 [E0 逐题对照](e0-comparison.json)

## Stage 2 结果

24 道固定题产生 72 个未终止 Checkpoint。F1 覆盖 72/72，F2 和 F3 在最多等待 64 tokens 时覆盖 62/72。21 道题有三种方法共用的前缀。F3 使用 F2 的 Frontier 加相邻上下文，以下成绩限相同配对子集。 [逐题结果与完整对照](stage2-results.md)

| 方法 | HumanEval+ | MATH-500 | LiveCodeBench |
|---|---:|---:|---:|
| Continue | 5/6 | 4/7 | 0/8 |
| F1 固定窗口 | 5/6 | 4/7 | 0/8 |
| F2 边界对齐 | 5/6 | 3/7 | 0/8 |
| F3 边界对齐加相邻上下文 | 5/6 | 5/7 | 1/8 |
| Advance | 5/6 | 4/7 | 0/8 |
| Verify | 5/6 | 5/7 | 0/8 |
| SelfRepair | 5/6 | 3/7 | 1/8 |
| Internal Restart | 3/6 | 4/7 | 1/8 |
| 等预算 Abort | 5/6 | 4/7 | 0/8 |
| Expand | 5/6 | 4/7 | 0/8 |

Standard CoT 在全体 24 道题上分别为 HumanEval 与 HumanEval+ 均 6/8、MATH-500 5/8、LiveCodeBench 0/8，与对应 Anchor-only 成绩相同。F3 在 21 个配对前缀上对 Continue 为 2 胜、19 平、0 负，对 SelfRepair 为 2 胜、19 平、0 负，对 Internal Restart 为 3 胜、18 平、0 负。固定策略 Advance 和 Verify 未超过 F3 的正确题数。Native-intent 在 21 个前缀全部回退并复用了 F3。Explore 无有效配对。

Submit 对等预算 Abort 有益 2 例、持平 19 例。Expand 对直接 Submit 为 0 胜、19 平、2 负。Expand 在 HumanEval、MATH-500 和 LiveCodeBench 平均分别增加 44.2、42.9 和 133.8 个生成 tokens。按未来 Anchor 生成 tokens 除以任务预算作为成本代理，λ=1 时 Submit 对 Abort 的平均 ΔQ 分别为 −0.045、−0.156、+0.077。Expand 从私有历史重新预填，实际计算成本尚未校准。 [成本与分组统计](stage2-results.md)

## 案例核查

- **MATH-500 独占通过，但推导有误。** 题目要求计算方程 (x^{10}+(13x-1)^{10}=0) 的五组共轭根模平方倒数之和。Anchor 前缀停在对负号开十次方。Specialist 建议按根分解成线性方程，再计算模平方倒数，但将参数写成满足 (omega^{10}=1) 的单位根，正确条件为 (omega^{10}=-1)。Anchor 接受了错误条件，仍得到评分通过的 850。两组根的参数和均为零，因此这一错误替换仍给出相同的模平方倒数和。这个样本支持“交付后答案通过”，对正确中间推导的证据不足。 [完整轨迹](../CASE_STUDIES.md)
- **LiveCodeBench 的局部帮助与独立修复均成功。** 题目要求统计差分固定、逐元素受区间约束的数组数量。Anchor 前缀已经写出首项加累计差分的关系。Specialist 私有推理将目标定位为确定首项的合法范围，Draft 重申逐位置约束。Anchor 随后计算所有调整后区间的交集，并实现整数计数。Submit 通过，Abort 与 Expand 失败，SelfRepair 和 Internal Restart 也通过。该案例更接近推动已有思路落地，核心变量表示已在共享前缀中出现。 [完整轨迹](../CASE_STUDIES.md)
- **HumanEval+ 的通信持平。** F3 与 Abort 在六道配对题上逐题一致。以行星顺序题为例，Anchor 已写出按两个行星下标截取中间区间的规则，Specialist 的私有推理和 Draft 再次说明排序与边界。 [代表轨迹](../CASE_STUDIES.md)

## 后续实验优先级

阶段结果已显示输出协议、委派覆盖和通信价值是当前瓶颈。F3 的正确题数最高，但 F1/F2 的长度不同，F3 又增加输入，现有样本不足以确定相邻上下文的普遍收益。边界规则只验证了形式覆盖，仍需逐例标注语义完整性、上下文充分性和 Draft 的信息增量。21 个案例包可直接用于这项离线核查。

再次上卡时，优先补三类小规模验证。先验证可判真伪且尚未解决的 Native-intent 和 Explore 候选。再用长度匹配和人工标注检验 Frontier 与 Supporting Context。最后核对正确 Draft、重复 Draft 和错误 Draft 的 Submit/Abort 行为，并在同一硬件计量预填、生成和注入开销。完成这些检查后再决定独立样本扩跑和是否训练决策模块。
