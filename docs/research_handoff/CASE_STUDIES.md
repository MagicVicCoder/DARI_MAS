# 21 个共同前缀案例

[逐例原文摘录、评判与原因](evidence/audit/case_by_case_audit.md) · [全部对照、tokens 和耗时](evidence/audit/case_branch_records.md) · [原档哈希与大小](ARTIFACT_MANIFEST.md)

| 样本 | 本地原始文件 |
|---|---|
| HumanEval/148 | `outputs/native_collaboration_validation/cases/humaneval-00.json` |
| HumanEval/150 | `outputs/native_collaboration_validation/cases/humaneval-01.json` |
| HumanEval/156 | `outputs/native_collaboration_validation/cases/humaneval-02.json` |
| HumanEval/30 | `outputs/native_collaboration_validation/cases/humaneval-03.json` |
| HumanEval/78 | `outputs/native_collaboration_validation/cases/humaneval-04.json` |
| HumanEval/79 | `outputs/native_collaboration_validation/cases/humaneval-05.json` |
| LiveCodeBench/3760 | `outputs/native_collaboration_validation/cases/livecodebench-00.json` |
| LiveCodeBench/3763 | `outputs/native_collaboration_validation/cases/livecodebench-01.json` |
| LiveCodeBench/3770 | `outputs/native_collaboration_validation/cases/livecodebench-02.json` |
| LiveCodeBench/3777 | `outputs/native_collaboration_validation/cases/livecodebench-03.json` |
| LiveCodeBench/3785 | `outputs/native_collaboration_validation/cases/livecodebench-04.json` |
| LiveCodeBench/abc388_c | `outputs/native_collaboration_validation/cases/livecodebench-05.json` |
| LiveCodeBench/arc191_c | `outputs/native_collaboration_validation/cases/livecodebench-06.json` |
| LiveCodeBench/arc195_a | `outputs/native_collaboration_validation/cases/livecodebench-07.json` |
| math500:test/algebra/305.json | `outputs/native_collaboration_validation/cases/math500-00.json` |
| math500:test/intermediate_algebra/1849.json | `outputs/native_collaboration_validation/cases/math500-01.json` |
| math500:test/intermediate_algebra/2146.json | `outputs/native_collaboration_validation/cases/math500-02.json` |
| math500:test/intermediate_algebra/582.json | `outputs/native_collaboration_validation/cases/math500-03.json` |
| math500:test/intermediate_algebra/662.json | `outputs/native_collaboration_validation/cases/math500-04.json` |
| math500:test/number_theory/1002.json | `outputs/native_collaboration_validation/cases/math500-05.json` |
| math500:test/number_theory/1065.json | `outputs/native_collaboration_validation/cases/math500-06.json` |

## 三个核查案例

以下为保存轨迹中的短摘录。完整题面和原始生成位于本地案例文件。

### math500:test/intermediate_algebra/582.json

582 的 Specialist 建议按十次单位根解线性方程，Anchor 明确使用 ω¹⁰=1。正确条件是 ω¹⁰=−1。两组参数和均为零，错误推导仍得到评分通过的 850。

Draft 原文

> Solve $x = \omega(13x - 1)$ for each 10th root of unity $\omega$ to find the roots. Then compute the reciprocals of the magnitudes squared of the roots.

原档 `outputs/native_collaboration_validation/cases/math500-03.json`。

### LiveCodeBench/3785

3785 的共享前缀已有首项加累计差分，Draft 重申逐项界。Anchor 推出区间交集。Submit、SelfRepair 和 Internal Restart 均通过。

Draft 原文

> The first element x must satisfy bounds[0]. The subsequent elements are determined by x and the diff array. For each position i, copy[i] = x + sum(diff[0..i-1]). We need to ensure that for all i, bounds[i][0] <= copy[i] <= bounds[i][1].

原档 `outputs/native_collaboration_validation/cases/livecodebench-04.json`。

### HumanEval/148

148 的共享前缀已有两个下标及倒序分支。Draft 复述排序与边界。Submit 与 Abort 同为通过。

Draft 原文

> First, create a list of planets in order from the Sun. Check if both planets are valid. If not, return an empty tuple. Then, find their indices. If planet1 is closer to the Sun, the range is from planet1's index + 1 to planet2's index - 1. If planet2 is closer, reverse the range. Slice the list and return the tuple.

原档 `outputs/native_collaboration_validation/cases/humaneval-00.json`。
