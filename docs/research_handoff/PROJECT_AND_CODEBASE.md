# 项目与代码

| 文件 | 真实接口与调用关系 | 状态 |
|---|---|---|
| [run.py](../../dari/run.py) / [native_cli.py](../../dari/native_cli.py) | `run_dataset → run_native_dataset` 加载数据、模型和固定策略，保存评分及原生轨迹 | 默认 Native |
| [native.py](../../dari/native.py) | `initial → run → actions/step → advance`。Anchor 用原题和证据构造一次聊天输入，持续维护生成 IDs、上下文 IDs、RNG、Checkpoint、候选答案 | 已实现和真实验证基础路径 |
| [hf_backend.py](../../dari/hf_backend.py) / [backends.py](../../dari/backends.py) | `PromptCodec`、`GenerationRequest`、`native_generate`、独立 greedy `native_standard`。按可靠前缀复用单个活动 KV Cache，分支不匹配时回放 | 连续解码已验证 |
| [native.py](../../dari/native.py) | `frontier/objects/assistance` 从原生段落取最近完整片段，候选含当前/前一 Frontier、答案、显式意图。Supporting Context 按紧邻 token 截取。F1–F3 路径另有离线重建脚本 | 原生候选已实现，Stage 2 离线分支另行验证 |
| [native.py](../../dari/native.py) | `specialist_request` 输入原题、选段、上下文、私有历史，输出 JSON Work 和 Draft。Expand 增补合法历史并重新 prefill。Submit 注入编码后的 Draft。Abort 清会话并保留消耗 | 接口实现及真实分支 |
| [native_controller.py](../../dari/native_controller.py) | `score_actions` 将合法动作及 Native 状态送入现有值预测结构。实验由固定策略选择 Continue、SelfRepair、Help、Finish 与 Submit、Expand、Abort | 工程接口，当前没有验证过的 Native 学习权重 |
| [runtime.py](../../dari/runtime.py) / [context.py](../../dari/context.py) / [schema.py](../../dari/schema.py) | 历史 `Runtime`、`EpisodeState`、`ContextPack`、动态 HelpRequest 与旧结构化步骤 | 历史显式入口 |
| [controller.py](../../dari/controller.py) | `encode_state_actions` 构造状态动作特征，`ValueController` 预测奖励和成本，`NeuralPolicy` 在合法动作中选择 | 历史验证 |
| [collection.py](../../dari/collection.py) / [receiver_collection.py](../../dari/receiver_collection.py) | `collect_branches` 同前缀展开，`collect_specialist` 复用局部生成做接收效用对照，`preference_pairs` 构造偏好 | 历史结构化状态 |
| [train_specialist.py](../../dari/train_specialist.py) / [training.py](../../dari/training.py) / [alternate.py](../../dari/alternate.py) | SFT、DPO、LoRA、固定 reference 与交替训练入口 | 历史 SFT 实跑，DPO 和交替训练覆盖范围见台账 |
| [phase3a_cost.py](../../dari/phase3a_cost.py) / [costs.py](../../dari/costs.py) | `MeasuredBackend` 与 `profile` 分别校准 Anchor/Specialist，历史 ledger 统计模型及策略开销 | 旧路径校准 |
| [configuration.py](../../dari/configuration.py) / [tests](../../tests) | 载入部署及评测配置，检查模型身份与数据，测试协议、状态、预算、模型与训练接口 | 分阶段回归 |

原生完整任务从 `initial` 建立路径。Continue 原生续写，Checkpoint 观测后可等有限 token。SelfRepair 加入检查指令，Help 由 `actions` 判合法后启动私有会话。调节动作读会话是否合法及历史，当前运行策略使用固定规则。提交后仍在同一 Anchor token 上下文续写，最终由统一答案提取产出。生产 Native 配置分别计 Anchor 与 Specialist 上限。Stage 2 分支脚本另行扣除已用的 Specialist tokens，保留后续 Anchor 预算。动态任务契约暂无正式实现。 [设置与证据](REPRODUCTION.md)
