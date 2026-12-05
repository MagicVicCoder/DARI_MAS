# 21 个共同前缀的逐例语义审计

人工定性编码由同一审阅者完成。先读 Frontier、上下文、Work 和 Draft，再检查 Anchor 后续及对照。审阅者已知上一阶段汇总和代表例，无法保证严格盲评。评分为 0–2 的分项判断，无合计分。顺序为 Target Validity、Task Identifiability、Scope Boundedness、Context Sufficiency、Task Relevance、Reasoning Novelty、Reasoning Correctness、Draft Actionability、Integration Quality。整合评分描述观察到的后续表现，重复提示的因果作用无法单独识别。类别代码见 [失败分析](collaboration_failure_analysis.md)。

| 案例 | 对象、未决目标与范围 | Supporting Context 的证据与作用 | 实际 Work / Draft 与 Anchor 整合 | 九项评分 | Draft 类型 | 主因／次因 |
|---|---|---|---|---|---|---|
| [HumanEval/148](../../CASE_STUDIES.md) | 行星区间的逆序分支已明确，局部问题基本已解 | 合法性检查、索引及正序分支在相邻段，Draft 复述，原题可重建 | 又做排序、合法性和切片，Anchor 按既有线路实现 | 0 0 1 2 2 0 2 1 1 | Redundant Information | A／E |
| [HumanEval/150](../../CASE_STUDIES.md) | 素数 helper 已实现，未决部分是外围函数组装 | 素数定义和返回 y 的规则被使用，代码与题面已足够 | 重复平方根界限，指出按布尔值选 x/y，Anchor 写出包装函数 | 1 1 1 2 2 1 2 1 2 | Redundant Information, Reasoning Completion | E／A |
| [HumanEval/156](../../CASE_STUDIES.md) | 小写要求已闭合，具体符号表仍未写 | 降序表和反复减法来自相邻段，均被重述 | Draft 没列减法对，Anchor 自行写出 cm、cd 等条目 | 0 0 1 2 2 0 2 1 1 | Redundant Information | A／E |
| [HumanEval/30](../../CASE_STUDIES.md) | 示例已算完，正数过滤实现已在前缀 | 相邻代码已经有 num > 0 及另一示例 | 要求检查零和负数，无实际反例或检查证据，Anchor 以示例值结束 | 0 0 2 2 2 0 2 0 0 | Redundant Information | A／E |
| [HumanEval/78](../../CASE_STUDIES.md) | 素数十六进制字符集已列出，待实现计数 | 相邻段给十六进制值域和素数定义，字符集已在 Frontier | 重报字符集并补逐字符计数，Anchor 写成集合查找 | 1 1 2 2 2 1 2 2 2 | Redundant Information, Reasoning Completion | E／A |
| [HumanEval/79](../../CASE_STUDIES.md) | 二进制封装函数已完整 | bin 前缀和 db 包装已在代码，前文重复同样步骤 | Draft 又要求实现 bin()[2:] 和封装，Anchor 输出示例 | 0 0 2 2 2 0 2 0 0 | Redundant Information | A／E |
| [LiveCodeBench/3760](../../CASE_STUDIES.md) | 复杂度瓶颈明确，局部目标是高效找最早可整除元素 | 相邻段强调最小索引及元素可复用，题面亦有 | Draft 增加因子索引思路，但对元素取因子回答的是反向整除。Anchor 明确按该反向映射实现 | 2 2 2 2 2 2 0 0 0 | Alternative Reasoning, Incorrect Information | D／G |
| [LiveCodeBench/3763](../../CASE_STUDIES.md) | 二分范围已定，面积函数仍需定量说明 | 相邻段给总面积一半和最小 y 的目标，被复用 | Draft 提到逐方块取部分面积，没给分段公式、边界与精度，Anchor 继续展开 | 1 1 2 2 2 1 2 1 1 | Reasoning Completion, Redundant Information | F／E |
| [LiveCodeBench/3770](../../CASE_STUDIES.md) | 重叠窗口的 T/F 一致性尚未处理 | n、m、T/F 定义进入 Draft，题面可重建 | 自主选择首字符贪心，未证明可扩展性。Anchor 采用逐字符策略，耦合约束未解决 | 1 1 1 2 2 1 0 0 0 | Alternative Reasoning, Incorrect Information | D／B |
| [LiveCodeBench/3777](../../CASE_STUDIES.md) | Frontier 是答案汇总，真正瓶颈在复杂度 | 前文指出 n=150 却建议回溯，Draft 重复这个方向 | 加了笼统的剪枝和 product 跟踪，无可保证的状态或界。Anchor 继续递归枚举 | 0 1 1 2 1 0 1 0 0 | Redundant Information, Incorrect Information | D／A、E |
| [LiveCodeBench/3785](../../CASE_STUDIES.md) | 变量关系已定，首项区间仍可独立推导 | x 和 diff 定义确实被引用，也能由题面和公式重建 | Draft 重写 copy[i] 和逐项约束，Anchor 才给出调整后边界的 max/min 交集 | 2 2 2 2 2 1 2 1 2 | Redundant Information, Reasoning Completion | E |
| [LiveCodeBench/abc388_c](../../CASE_STUDIES.md) | 双指针策略已选，缺的是正确计数边界 | 排序性及不等式被用到，相邻段已有错误区间直觉 | Draft 照搬找最远 j 并计数的说法，未给首个合法 j 或后缀长度，Anchor 写出反向扫描 | 1 1 2 2 2 0 0 0 0 | Redundant Information, Incorrect Information | D／E |
| [LiveCodeBench/arc191_c](../../CASE_STUDIES.md) | 可明确核验 A=2、M=N 的阶 | 相邻段有同余阶定义和候选，缺它会丢失候选参数，题面仍可重建验证任务 | Draft 复述候选并要求检查，没有给出反例。Anchor 自己举 N=3 反驳 | 2 2 2 2 2 0 1 1 1 | Redundant Information | F／E |
| [LiveCodeBench/arc195_a](../../CASE_STUDIES.md) | 第一条贪心匹配已指定，待证明第二条判据 | 前文解释至少两种匹配和索引不同，Draft 确实依赖 | 建议跳过首解的一个索引，但未给正确高效算法。存在性表述有用，Anchor 的实现未通过 | 2 1 2 2 2 1 2 1 1 | Reasoning Completion | F／B |
| [MATH-500/305](../../CASE_STUDIES.md) | 已有垂直渐近线，标题明确要求找水平渐近线 | 相邻段给分母和排除条件，次数判断可直接从原题取得 | 新增分子一次、分母二次推出 y=0，Anchor 用其得和 5 | 2 2 2 2 2 2 2 2 2 | New Derivation, Reasoning Completion | 无 |
| [MATH-500/1849](../../CASE_STUDIES.md) | 对数方程转化是未决步骤 | k 正负对应的定义域来自相邻段，Draft 要求用定义域但没实际分类 | 提议转二次式并检查一解条件，Anchor 完成展开，Draft 未给分类结果 | 2 2 2 2 2 1 2 1 1 | Reasoning Completion | F |
| [MATH-500/2146](../../CASE_STUDIES.md) | f/g 定义有意义，待证明夹逼是否推出凸组合 | 相邻段已提出组合猜测，给 P 的定义和全实数约束 | Draft 重申猜测并用 P(11) 定参，省略必要性证明。Anchor 采用该假设 | 1 1 2 2 2 1 1 1 1 | Redundant Information, Reasoning Completion | D／E |
| [MATH-500/582](../../CASE_STUDIES.md) | 负数开十次方是明确独立的局部问题 | 相邻段复述原方程和共轭对，最关键的负号已在 Frontier | Work/Draft 将参数设为十次单位根，Anchor 明确采用 ω¹⁰=1。正确为 ω¹⁰=−1 | 2 2 2 2 2 2 0 0 0 | New Derivation, Incorrect Information | D／G、I |
| [MATH-500/662](../../CASE_STUDIES.md) | 可独立找公共变量的分式对象 | 前文记录排除点，Work 和 Draft 都未使用。若继续求解须保留 | Draft 只说寻找代换，未发现 x²−2x。Anchor 自己展开为同一变量的分式 | 2 1 2 2 2 0 2 0 0 | Unverifiable | F／B |
| [MATH-500/1002](../../CASE_STUDIES.md) | 合并模 11/13 已完成，剩余与模 7 合并 | 相邻段明确剩余模 7 约束，Draft 实际引用 | 重算模 143，只指出下一步，Anchor 自行写 x=143k+10 并代入 | 1 1 2 2 2 1 2 1 2 | Redundant Information, Reasoning Completion | E／A |
| [MATH-500/1065](../../CASE_STUDIES.md) | 二次同余已得到，待利用奇偶限制求解 | 相邻段重复推导，奇数和范围来自题面 | 新增有限奇数枚举策略，未给具体 t。Anchor 按枚举执行 | 2 2 2 2 2 1 2 2 2 | Reasoning Completion | 无 |

各原始案例包包含完整题面、Anchor 前缀、F3 输入、Work、Draft、后续文本及同前缀分支。逐题终点评价和可比范围见 [原始评分](../scores-summary.json) 与 [分支统计](case_branch_records.md)。历史输出保留原样。
