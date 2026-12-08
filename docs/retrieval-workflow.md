# EvidenceFlow 检索、入库与会话

## 知识库怎么构建

1. 批量导入或在 WebUI 上传 PDF。PyMuPDF 按物理 PDF 页读出正文和结构。切块时记录章节、页码及邻接位置，并给可识别的原生表保留表头、行列和单元格关系。
2. BGE-M3 给原文块生成稠密向量。Milvus 一起存储向量、可供 BM25 使用的文本、正文与块身份，例如 `chunk_id`、`document_id`、文件名和原文页码。入库和运行时用相同的身份证据定位原段落。
3. 生命周期构建把候选写入 `staging`。结构校验检查集合、块及来源身份，显式激活候选还要通过与该候选版本绑定的质量门槛。运行时经 `active` 指针绑定只读快照，`previous` 可用于回退。一次请求的搜索、回读和来源跳转使用同一个快照。 [候选构建](../scripts/build_staging_index.py) · [Milvus 快照](../src/evidenceflow/knowledge/milvus_index.py)

## Agent 如何取证和回答

| 阶段 | 当前实现 |
| --- | --- |
| 解析范围 | WebUI 接收问题和可选的显式论文范围。检索规划解析题项、目录别名和来源约束。跨篇逐项问题保留各自范围。 |
| 召回重排 | BGE-M3 把查询编码成向量，经 Milvus 做稠密召回。适用的篇内和分支检索会使用 BM25 补充词项候选。BGE-Reranker 给查询和候选原文打分，分支路径融合结果。 |
| 循环取证 | 默认 Adaptive 先搜一次，再选择 `search` 补缺、`open` 回读、`answer` 合成或 `insufficient_evidence`。自主导航模式还可先查 `wiki` 或 `sections` 定位原文。在有可执行的补证动作时继续，预算用尽时按已经取得的原文收尾。 |
| 组装与引用 | ContextBuilder 按 token 预算装完整块并分配 `[S#]`。生成与引用解析只使用本轮上下文中的标签，页面点击后按快照和原文身份重新读取对应 PDF 页。可唯一定位的原生表格单值可以直接交付。 |

Wiki 是可选的版本化证据目录。`publish_wiki.py` 读取待发布条目，在对应快照内回读原文、验证标题或摘录的锚点，再保存知识库、数据库、集合与版本身份。自主模式能用 Wiki 卡片找到章节或块；实际引用资格来自随后检索或回读到的原文。默认 Adaptive 的常规召回直接查询 Milvus。 [检索规划](../src/evidenceflow/retrieval/clause_branch.py) · [Wiki 发布](../scripts/publish_wiki.py) · [自主导航](../src/evidenceflow/agent/navigation.py)

## 文献改写和续问

在 WebUI 输入以下形式，Shift+Enter 换行。可以先从文档库限定论文，也可以在写作要求里明确出处。草稿里提到的论文或数值仍需当前原文支持。

```text
请根据库里的论文改写这段话，保留原文引用，语气适合论文相关工作：
PoinTr 使用代理点表达点云。它把点云补全建模为集合到集合的转换。
```

写作要求、草稿和原文分别进入模型。取证阶段按草稿的关键陈述找依据，可以按缺口补搜或回读，再合成一段连贯文字。生成提示要求逐处引用并指出重要缺证，程序核验引用标签与真实页码。用于写作的材料从上下文预算扣除，过长时会提示分段。默认允许 2 次搜索和 2 次回读。整轮截止时间和模型总调用上限可在服务端配置，默认未设置。

改写已指定且能唯一定位论文与 PDF 物理页时，直接回读该页，消耗一次原文回读额度。该页的原文块进入本轮上下文，随即生成，省去向量检索、重排和判断下一步的模型调用。需要中英文回答时，两版分别校验语言和引用。

同一对话可用「再简洁一点」承接最近一次有引用的改写。SQLite 检查点保存最近 4 个有引用的成功轮次；浏览器保存显示用的对话记录。前一版答文作为待编辑材料，同一个快照下经重新核对的原文最多取 3 块作为线索。选择「本轮重新检索」会直接重新找原文。索引换版后用该短指令续写会请用户重新提交段落。

一轮还在执行时，同一会话允许提交一条排队续问。当前请求结束并提交 SQLite 后，工作台才发起下一轮；失败或停止时续问留在输入框。模型提出有效工具动作时继续当前轮，没有待执行动作时提交结果。没有排队消息时，会话进入空闲。同一工具连续三次返回相同的证据集合时暂停探索，已有原文仍可进入答案。运行超时和显式取消沿用同一套预算与停止信号。 [Pi Agent 循环](https://github.com/earendil-works/pi/blob/main/packages/agent/src/agent-loop.ts)

已启动的任务在页面断开后继续运行。页面用 `run_id` 重新订阅进度。生成期间通过 SSE 发送答文快照，页面按绘制帧逐步显示，校验完成后呈现带引文的终稿。运行状态和重连缓冲由当前进程持有，会话历史使用 SQLite 保存。每轮上下文只装入当前任务、可核对的会话线索和版本匹配的原文。 [Pi 会话](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/session-format.md)

### 输入框模型与思考档位

模型和思考强度在提交消息时锁定，适用于该轮的工具决策、生成和修复。工作台展示已配置的模型。使用 DeepSeek 官方 Flash 时，关、低、中、高映射到 `none`、`low`、`high`、`max`，对应每次调用的生成上限 1536、3072、6144、12288 token。该上限覆盖生成的思考和答案 token，实际用量随请求变化。默认选项沿用服务设置。本地模型的生成和上下文上限由本地推理服务控制。 [Codex 单轮参数](https://github.com/openai/codex/blob/main/codex-rs/core/src/client.rs) · [DeepSeek 调用合同](https://api-docs.deepseek.com/api/create-chat-completion/)

## WebUI 验收题

新建对话，保持全库检索。Agent 设置可选用检索 3 次、回读 2 次，并开启会话证据复用。设置作用于保存后提交的消息，取证记录显示实际调用和上限。

```text
请根据论文改写下面这段相关工作，逐处标注引用。核对 PoinTr 如何表示点云、SeedFormer 的 Patch Seeds 在解码中的作用，并补上 SeedFormer 原论文 Table 1 在 PCN 上的平均成绩和指标口径。删去泛化过度的说法，并说明哪里证据不足：
PoinTr 将点云补全视为集合到集合的转换，以 point proxies 表示点云。SeedFormer 通过 Patch Seeds 保留局部结构并逐步恢复细节，因此可以断定它在所有点云数据集上都更准确。
```

核对 PoinTr p1 或 p3 的代理点与集合到集合表述，SeedFormer p4–p5 的 Patch Seeds，以及 SeedFormer p9 Table 1 的 `6.74`。表的口径是 PCN 的逐点 L1 Chamfer Distance ×1000，越低越好。答案应删除「所有点云数据集」的断言。取证记录中若发生补搜，检查后续查询瞄准哪个缺口、带回了哪一页。首轮原文已覆盖全部要求时，直接合成也符合预期。

然后在同一对话发送「再简洁一点」。如果上一轮尚在执行，可排队提交这句。检查短版是否仍保留跨篇引文与数值口径。

流程图的可编辑数据见 [取证流程](evidenceflow-retrieval.architecture.json)和[项目架构](evidenceflow-project.architecture.json)。

## Redis 并发协调

```mermaid
flowchart LR
    W[WebUI 请求] --> E[各进程排队并获取本地槽]
    A[HTTP API 请求] --> E
    E -->|Lua 申请全局租约| R[(Redis 共享 ZSET)]
    R -->|取得租约| T[工作线程执行整轮问答]
    T -->|运行中续租，结束后归还| R
```

安装 `evidenceflow[redis]` 后，为同一组进程配置相同的 `API_REDIS_URL`、`API_REDIS_SLOTS_KEY`、`API_REDIS_GLOBAL_SLOTS` 和 `API_REDIS_LEASE_SECONDS`。Redis 使用有序集合记录租约身份和到期时间。每个进程用同一排队时限等待本地槽和全局槽，获得两者后才启动线程。任务执行时每隔三分之一租期续约，线程结束后归还租约，异常退出的租约到期可回收。未配置 Redis 地址时，每个进程使用自己的本地执行槽。 [配置示例](../.env.example) · [租约实现](../src/evidenceflow/redis_slots.py) · [可编辑架构图](evidenceflow-redis.architecture.json)
