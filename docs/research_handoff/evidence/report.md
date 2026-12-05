# DARI-MAS 新服务器验证进度

## 部署与数据

- 工作目录为项目 AGENTS.md 指定的 `MAS_v1`。GitHub 无 release 或 tag，使用默认分支 `main` 的 `46f90ea6151095f103533a3ccfacae8ea99bd361`。Git 传输超时后，从 GitHub 下载该提交的归档并核对 Git tree 和 commit 对象哈希，恢复为浅检出。修复保留在工作树。
- Ubuntu 22.04.5，256 个可见逻辑 CPU，503 GiB RAM，78 TiB 可用盘空间。8 张 RTX 3090，每张 24 GiB，驱动 580.178.04。驱动支持 CUDA 13.0。检查时所有卡有活跃任务，本轮未占用 GPU。具体采样和 Python、PyTorch、Transformers 版本见 `environment/server.txt`。
- Hub 直连超时。使用服务器配置的镜像下载官方 `Qwen/Qwen3-8B`，指定 revision `b968826d9c46dd6066d109eabc6255188de91218`，日志见 `environment/model-download.log`。配置确认 hidden size 4096。截至 2026-12-05，五个权重分片均已下载并通过该 revision 的 SHA-256 校验。ModelScope 用于续传哈希一致的权重。BF16 推理尚待验证。
- 官方 HumanEval 下载并校验 gzip，共 164 题。HumanEval+ v0.1.10 已下载并通过 gzip 校验。MATH-500 共 500 条，原数据含 Level 1–5 标签，保留原始文件哈希。LiveCodeBench 使用项目既有 release v6 样本池和数据 revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`，完整官方数据已下载，175 条记录均可解析。Bubblewrap 的隔离冒烟检查通过，官方评测器尚未执行。
- `manifests/` 固定了 E0 的 6 题和 Stage 2 的另 24 题。随机种子为 7。HumanEval 和 LiveCodeBench 优先复用项目既有候选池，LiveCodeBench 限 medium/hard，MATH-500 限 Level 4/5。

## Native 架构审计与验证

- 上游 Standard CoT 调用了 Anchor-only 循环。现改为独立的 HF greedy `generate()`，沿用相同初始 token IDs、预算、EOS 和答案提取。HF native 后端保留最近的连续前缀 KV，Checkpoint 后输入未消费 token，分支切换时前缀不匹配会 replay。
- 随机小型 Qwen2 CPU 真实库回归通过，逐项检查 prompt IDs、生成 IDs、终止原因、最终答案、增量输入长度及 Forward 次数。全套 85 项通过。新增的 Anchor-only 单模型部署修复通过 6 项定向回归。
- 上游 Anchor 延续原生 token 流，Help 从 Frontier 构建 Specialist 输入，Submit 才注入 Draft。Abort 保留已消耗的 Specialist tokens。原实现允许 Expand 重建包含有效历史的输入，未复用 Specialist KV，无法保留未解析的 Work/Draft 和全部控制历史。
- Stage 2 前仍需落实共享任务生成预算和最终答案预留、F1/F2/F3 公平对比、原生 Cue 的有效性核查、配对分支及完整成本记录。现有 Frontier 判定依赖正则和围栏计数，Supporting Context 按 token 切片。当前 CLI 也未提供完整的 E1–E4 反事实执行链。

## 结果与复现

真实 Qwen3-8B BF16、关闭 Thinking Mode 的 E0 基础配对通过 6/6。三套数据各 2 题，输入和输出 token IDs、停止原因、最终答案完全一致。Anchor-only 跨 Checkpoint 复用 KV，无额外 Forward。一道 MATH-500 两种路径均用满 4096 tokens。HumanEval 和 MATH-500 在 GPU 0 完成剩余分支，LiveCodeBench 在 GPU 1 完成两组，HumanEval Standard CoT 复用此前 GPU 1 输出。比较结果见 `e0_native_consistency/comparison.json`。真实模型 Abort 和 Implicit Help 专项随后完成，见下节。

在 Linux 工作目录运行下列命令可复现 CPU 回归。随后在权重齐全且有可用 GPU 时，可用同一套清单运行六个 E0 生成条件。运行命令仅做生成和保存轨迹。

```sh
runner='/data/conda/envs/agentlab/bin/python'
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.work/deps OMP_NUM_THREADS=2 "$runner" -m pytest -q
out=outputs/native_collaboration_validation
for dataset in humaneval math500 livecodebench; do
  for method in standard anchor_only; do
    target="$out/e0_native_consistency/$dataset-$method.jsonl"
    [ ! -s "$target" ] || continue
    "$runner" -m dari.run --config "$out/manifests/e0-$dataset-$method.json" \
      --tasks "$out/manifests/e0-$dataset.jsonl" --output "$target.partial" --trace &&
      mv "$target.partial" "$target"
  done
done
```

### E0 专项续跑

已在 GPU 0、1、3 分别尝试 HumanEval、MATH-500、LiveCodeBench 的真实模型状态构建、Implicit Help 和 Abort 专项。第一次运行在保存轨迹时误读已登记的 Frontier，记录脚本已修复。第二次启动时，其他任务已抢先加载三张卡，导致 BF16 权重加载 OOM。日志均保留。重试脚本 `.work/queue_e0_specialist.sh` 在每张目标卡达到 20500 MiB 空闲且利用率不高于 30% 时启动，每张卡共享一份冻结权重。匹配的 Abort/Continue 分支采用相同后续生成上限。停用自动队列后，在 GPU 4、5、6 手动启动并完成全部 6 题，6/6 通过。轨迹保存于 `e0_native_consistency/specialist-*.json`，复现入口为 `.work/e0_specialist.py`。每个条件共享冻结权重，观测没有 Forward，Help 只调用 Specialist，Abort 保留原始上下文与缓存，匹配上限的继续生成完全一致。

Stage 2 的 24 题 Anchor-only 轨迹开始在 GPU 4、5、6 采集。F1/F2/F3 配对、E2–E4 和官方评分尚未完成。

### Stage 2 Frontier 初步覆盖及输出协议修复

### Stage 2 评分与决策

三套数据共 24 道 Standard CoT 已生成并评分。代码题初次评分发现通用答案提取丢失了代码块，最终统一从原始轨迹取最后一个完整 Python 围栏，缺少围栏时使用原文，在 Bubblewrap 内重评。逐题分数见 `scores/`，配对胜负和成本代理见 `stage2-results.md`，21 个共同前缀的分支和评价见 `cases/`。复现入口是 `.work/score_stage2.py` 和 `.work/stage2_report.py`。

- F3 对 Continue 共 2 胜、19 平、0 负。F3 对同一 Draft 的等预算 Abort 也是 2 胜、19 平、0 负。Expand 对 F3 为 0 胜、19 平、2 负。成本代理为后续生成 tokens，尚缺校准后的实际计算成本。
- MATH-500 的 `test/intermediate_algebra/582.json` 是配对子集里的独占成功。Draft 提出按 10 次单位根解每条线性方程，再求模平方的倒数。Continue、SelfRepair、Internal Restart、等预算 Abort 和 Expand 均未通过。原题、私有推理、Draft 和后续轨迹见 `cases/math500-03.json`。
- LiveCodeBench 的 `3785` 在 Submit 后通过。Draft 把每个元素表示成首项加差分前缀和，从而将每个位置的约束转为首项区间。SelfRepair 和 Internal Restart 在这一题也通过，Expand 和 Abort 失败。完整轨迹见 `cases/livecodebench-04.json`。
- HumanEval+ 的 6 个共同前缀上，F3 和等预算 Abort 的通过结果逐题一致。该组 Submit 平均增加后续生成成本代理，详见 `stage2-results.md`。
- 暂缓 Stage 3。Native-intent 在全部 21 个前缀回退，Explore 尚无有效配对，Frontier 语义完整性和上下文充分性尚未系统人工标注。Expand 从保存的历史重建并预填 Specialist 上下文，其边际成本包含这次预填。应先解决这些机制验证缺口再扩大样本。

E1 已生成 63/63 个分支，E2 的 Advance / Verify 已生成 42/42 个分支。现有 Native-intent 启发式在 21 个共同前缀上均回退到 F3。SelfRepair 和等预算 Abort 已生成 42/42 个分支。Internal Restart 与 Expand 在 GPU 4、6、7 续跑，输出位于 `e4_regulation/followup-*/`。首次试跑发现分支直接追加到共享前缀列表，已修复并重跑，旧输出保留在 `first-followup-*/`。Expand 从记录的第一阶段私有历史重建输入，当前路径会重新 prefill Specialist。

24 条预注册 Anchor-only 轨迹均已完成。离线重建按每 256 tokens 采样，共 72 个未终止 Checkpoint。F1 固定窗口覆盖 72/72。F2 和 F3 在至多 64 个等待 tokens 内覆盖 62/72，其中 HumanEval 9/11、MATH-500 39/41、LiveCodeBench 14/20。每题选首个共同合法位置，得到 21 个配对前缀。这是确定性规则的覆盖率，语义完整性、相邻上下文充分性和官方下游分数仍待评估。

首轮真实 Specialist 的 JSON 输入协议在 E0 专项六题均出现无完整 JSON 输出。E1 首批也复现了输入重述和预算耗尽，停下旧协议试跑并保留原始轨迹。随后将输入拆成分节文本，固定同一共享前缀、局部及任务生成上限。新输出单独写入 `e1_frontier/pairs-*-sectioned/`。E0 的通过结论覆盖状态与解码不变量，成功通信的验证另见后续消融。
