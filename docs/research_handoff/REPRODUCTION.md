# 复现入口

| 环境 | 实测设置 |
|---|---|
| Phase 1 旧 Runtime | Python 3.10.19、PyTorch 2.10.0+cu128、Transformers 4.57.6、PEFT 0.21.3。Qwen3-8B 指纹 `39d9d997762714f7896f5c9c2a4f8022927af78987925c43351da4a06b21de03`，4096 hidden、BF16、正式模板、Thinking off |
| Native 新服务器 | Ubuntu 22.04.5、Python 3.11.15、Torch 2.10.0+cu128、Transformers 4.57.6、CUDA 12.8（驱动 580.178.04 支持 13.0）、RTX 3090 24 GiB |
| Native 部署 | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`，Qwen2TokenizerFast，官方附带聊天模板，`enable_thinking=false`，两角色冻结同权重，无 adapter |
| Native 数据 | HumanEval 官方、EvalPlus 0.3.1 与 HumanEval+ v0.1.10、MATH-500 含原始 Level、LCB test6 数据提交 `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`，评测代码 `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`，评测 Python 3.10 / Bubblewrap |

历史脚本、配置和样本在 [configs](../../configs) 与 [experiments](../../experiments)。按阶段报告使用 `--help` 检查入口。历史原始大文件和 adapter 若不在当前服务器，复现实验只能基于已追踪配置和报告重新准备，无法做逐 token 复核。见 [清单](ARTIFACT_MANIFEST.md)。

Native 清单中保存题号和配置。按对应官方数据或已追踪历史样本恢复 `task_id/question/sources` JSONL，并按清单顺序排列。先在配置设本地模型目录和可见设备，再使用以下入口。样本种子为 7 加行号。Stage 2 固定前缀及隐藏测试只在本地保存。

```sh
python -m pip install -e '.[models,experiments]'
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -m dari.run --config config.json --tasks tasks.jsonl --output trace.jsonl --trace
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_native.py
```

Native 的原样续跑、离线 Frontier 快照和评分脚本在 [复现脚本](reproduction/)。按脚本预期还原本地布局，先恢复已核验的原始档案，再运行仅分析脚本。隔离评测需要 Bubblewrap 和预先安装的评测依赖。原始数据和模型均需另备。跨阶段的成本因重预填、设备负载和协议不同而不可直接对照。
