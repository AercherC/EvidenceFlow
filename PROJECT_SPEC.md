# PROJECT_SPEC — 规格索引

**本文件不是原始规格书的副本。** 原始 `PROJECT_SPEC.md` 未随仓库发布，但源码中有 21 个不同的章节号被引用（共 100+ 处）。本文件的作用是：对每一个被引用的章节号，指出它在**当前代码中的真实落点**和**实际生效的契约**。

用途：当你读到 `PROJECT_SPEC §13.1(e)` 这类注释时，来这里查它到底约束了什么、由哪里实现、由哪些测试守住。

> 维护规则：新增或修改一个被 `§` 引用的契约时，同步更新本文件对应条目。不要把本文件变成代码的第二份副本——只写**契约**和**落点**。

---

## §2 架构边界与装配

### §2.1 分层与依赖方向

| 层 | 目录 | 允许依赖 |
|---|---|---|
| domain | `src/evidenceflow/domain/` | 仅 pydantic，无副作用 |
| 适配层 | `embedding/` `storage/` `llm/` `ingestion/` | domain + 第三方 |
| 能力层 | `retrieval/` `context/` `generation/` `citation/` | domain + 适配层，**互不 import** |
| 编排层 | `agent/adaptive.py` `agent/service.py` `rag/service.py` | 能力层 |
| 装配 | `runtime.py` | 全部（唯一装配点） |
| 入口 | `__main__.py` | 编排层 + runtime |

**守住它的测试**：`tests/test_architecture_boundaries.py`（AST 静态扫描）。

### §2.3 编排层不得 import 评测层

`runtime.py` / `retrieval/` / `generation/` / `tracing.py` 不得静态 import `evidenceflow.eval`。反向依赖会成环，并把评测逻辑漏进 tracing。

**落点**：`tests/test_architecture_boundaries.py::test_runtime_modules_do_not_import_eval`。

### §2.4 已退役模块不得复活

`evidenceflow.retrieval.bm25` / `fusion` / `hybrid_fusion` / `multilingual` / `translation` 被永久禁止。

**为什么**：全查询 BM25 + RRF 融合曾经存在并被证伪。现役 `retrieval/clause_bm25.py` 只向重排器提供少量词项候选，最终排序由重排器决定。

**落点**：`test_runtime_modules_do_not_import_retired_retrieval`。

### §2.5 / §2.6 单一装配入口

映射 Settings → 生产依赖只能有一个地方：`runtime.py`。其他模块不得定义 `from_settings`。

**落点**：`test_production_components_do_not_define_secondary_settings_factories`。

---

## §3 领域模型

`src/evidenceflow/domain/` 中的 pydantic 模型均为 **frozen**，且不持有任何资源（无客户端、无文件句柄）。

关键模型：`Document` / `DocumentSegment` / `DocumentChunk` / `RetrievedChunk` / `RerankedRetrievedChunk` / `BuiltContext` / `ContextEntry` / `GeneratedAnswer` / `RAGAnswer` / `SourceReference` / `RunTrace` / `TraceEvent` / `EvidenceIndexIdentity` / `EvidenceNeighborhood`。

**落点**：`tests/test_domain_models.py`。

### §3.1 身份生成

`document_id` = hash(NFC 规范化后的 POSIX 相对路径)；`content_hash` = sha256(**原始文件字节**，不是抽取出的文本)。

`chunk_id` 的身份载荷 = `{document_id, chunk_size, chunk_overlap, chunk_index, content_hash}` —— **不含 `heading_path`**。这一条有实际后果：补全章节归属不需要重算 embedding（见 §9.3）。

**落点**：`src/evidenceflow/domain/ids.py`，`tests/test_domain_models.py`。

### §3.2 只读评测索引身份

`EvidenceIndexIdentity.governance` 有三个取值：`lifecycle_active` / `lifecycle_staging` /
`settings_fallback`。新增 `lifecycle_staging` 只服务于只读评测：它表示这份快照来自 staging 指针，
**不代表** staging 被激活，也不把任何 Collection 的 `lifecycle` flag 改成 ACTIVE。

`runtime.build_evaluation_index(settings, target="active"|"staging")` 是唯一入口：它复用线上
`Settings`（Embedding / Reranker / 候选深度 / Context 预算完全一致），只以
`create_if_missing=False` 打开目标 Collection，读取前后各读一次目标指针并要求完全相等；
staging 集合必须带 `lifecycle=STAGING`、active 集合必须带 `lifecycle=ACTIVE`，否则
`IndexEvaluationError`。`describe_evaluation_index` 只读指针、不打开 Collection、不加载模型。

`scripts/build_staging_index.py` 在结构校验通过后把**实测** document/chunk 数与 staging manifest
写回 staging 指针（`IndexLifecycle.record_staging_measurement`），这样只读评测才能拿到真实
`chunk_count`；active/previous 指针与 Collection flag 均不动。

**落点**：`domain/evidence.py`、`runtime.py`、`knowledge/lifecycle.py`；
`tests/test_evaluation_index.py`。

---

## §6 运行配置

`src/evidenceflow/config.py::Settings` 是运行时参数的唯一来源。`.env` 可覆盖；无真实凭据入库。

`GENERATION_VERIFY_VALUE_BINDINGS` 默认开启。唯一定位的原生表格单值直接取自表体，单项复核按已引用表格校验明确的答值。实验可显式关闭该设置复现对照。

单进程 API 和 WebUI 的问答共用 `AskExecutor` 的本地槽位、队列容量与排队时限。独立 HTTP API
配置 `API_REDIS_URL` 后，在实际开工前再取得共享名额，该段等待计入原排队时限。各 API 实例
共用 Redis 键、全局上限和租期。同步工作线程结束才归还租约，进程异常退出由到期回收。
协调不可用时新请求返回 503 `coordination_unavailable`。单 Redis 协调适用于有界准入，长时间
断连或停顿导致租约过期时，在途同步调用仍可能执行。WebUI 会话与运行 ID 的作用域为工作台进程。
问答日志记录取得槽位前的排队耗时。RunTrace 记录候选召回、重排与生成阶段的耗时。
Adaptive 问答默认给最终作答预留 4 秒。重排按当前请求的剩余时间决定是否开始下一批。
多分支检索按批次轮转。若各题项明确指向不同论文，先在这些题项间轮转，余时再评整题候选；
各路召回仍参加融合，详细追踪中的 `branches[].scored_count` 给出各分支实际完成的评分对数。
实验装配可显式设置 `reuse_scored_clauses=True`，在逐篇独立生成的部分答案只缺一项时，
用同一请求已评分且首答未见的同篇候选补答。换证同时参考缺项和整题的已有排名，沿用原有上下文槽位。
实验首答与补答复核分别检查所求事实、适用条件和实际引用。复核仍可能把相关背景判为完整回答，正式装配默认关闭该实验。
可选模型调用共用原调用额度。生产 OpenAI-compatible 客户端在剩余墙钟到期时停止等待，补答失败时交付原部分答案及引用。
每个进程最多保留四个在途的可选传输。迟到回复不会改写已交付答案，已发送的上游请求可能继续执行。
已评分候选按相关性排序，未评分候选按原召回顺序补位，其 `reranker_score` 为空。
同步编码和已开始的模型前向可能越过截止时间。

**落点**：`concurrency.py::AskExecutor`、`redis_slots.py::RedisAskSlots`、`api/app.py`，
`tests/test_api.py`。

---

## §9 切块策略

### §9.3 hybrid 切块

`chunk_strategy="hybrid"` + PDF 时：
1. `parse_structured_document` 重新打开 PDF、自建 canonical block 视图（**不消费 Cleaner 输出**）；
2. standalone 类型（table / table_caption / figure_caption / equation）独立成块。所有块按首个来源元素的阅读位置编号，同一元素的拆分窗口保持先后顺序；
3. 正文按 `section_path` 连续分组，组边界强制断开；
4. 贪心打包 ≤ `chunk_size` token，**overlap 冻结为 0**；
5. 每块写入 `heading_path = " > ".join(section_path)` 与 `element_ids` 溯源。

`chunk_strategy="fixed"`（回滚通道）与 Markdown/TXT 走固定滑窗，**该路径消费 Cleaner 输出**。

> 2026-11-10 修正：`IngestionService` 此前在 hybrid 路径上**无用地**调用了 `clean_document`，既白算一遍，又让 `DocumentCleaningError` 能失败一条本可成功的路径。现已改为仅在非 hybrid 路径调用。

**落点**：`src/evidenceflow/ingestion/{structure,chunker,service}.py`；
`tests/test_ingestion_service.py`（三个测试锁定：hybrid 在 cleaner 失败时仍成功、hybrid 不调用 cleaner、fixed 仍调用 cleaner）。

### §9.4 索引身份隔离

`chunk_strategy="hybrid"` 不得复用 `FIXED_IDENTITY_COLLECTIONS` 中的 collection 名。混用不同切块语义的向量会让检索语义漂移。

**落点**：`config.py::Settings.validate_chunk_configuration`，`tests/test_config.py`。

---

## §10 Chunk 身份

`build_chunk_id` 的载荷见 §3.1。强制要求：`chunk_index` 在文档内连续、`page_start/page_end` 取自所属元素的真实页码区间（不重编号）。

### §10.1 只读证据导航

`EvidenceNavigator.neighborhood(chunk_id, before, after)` 在一个已加载索引中返回锚点及同一 `document_id` 下按 `chunk_index` 精确相邻的 Chunk；遇到缺失序号即停止，不跨文档。缺失的 `chunk_id` 明确报错，邻域半径限为 0–3。结果保留真实页码和索引身份。`EvidenceNavigator.chunk(chunk_id)` 是同一快照上的身份探针：命中返回深拷贝，缺失同样明确报错。

`runtime.build_evidence_navigator` 仅从当前 active collection 只读装配，不创建 collection 或加载模型；有 lifecycle 时结果绑定 active 指针的 `index_signature` 和 `chunk_count`，快照数量不一致即拒绝。无 lifecycle 的环境明确标记为 `settings_fallback`，不伪造签名。

### §10.2 同一次 run 共享一个索引快照（只读工具）

`runtime.build_evidence_tools(settings)` 装配 `agent/tools.py::EvidenceTools`，对外只有两个只读动作：

| 动作 | 契约 |
|---|---|
| `search(query)` | 返回 `RetrievedChunk` 或 `RerankedRetrievedChunk`。按主键核对完整块与绑定快照，发现正文或引用出处不一致时抛 `EvidenceProvenanceError` |
| `open(chunk_id, before=1, after=1)` | 按同一文档的连续位置读取 `EvidenceNeighborhood`。缺失 ID 抛 `UnknownChunkError`，位置有缺口时停止邻接读取 |

`search` 和 `open` 由 runtime 绑定同一发布版本的 Milvus 物理集合。启动时读取文档目录，候选正文随 Top-K 返回，问答内复用已读锚点，邻块按 `document_id` 和有界 `chunk_index` 区间回读。装配前后核对 active 指针，服务中的请求保留其装配时的版本。Exact 仅为读取同版 Milvus 向量的离线评测基线。

生产调用方只能使用 `build_evidence_tools` 装配；直接调用 `EvidenceTools` 构造器不能证明 retriever 与 navigator 同源，仅供注入受控测试替身。

**失败语义**：

1. 读取前后 active 指针不同，或快照数量与指针 `chunk_count` 不一致（读取期间指针移动或 collection 变化）→ `ActiveCollectionError`，不返回任何结果，不把旧快照标成新签名；
2. 无法证明来源的 retriever 结果 → `EvidenceProvenanceError`；`EvidenceTools` 在构造时要求已绑定索引版本的 `SnapshotNavigator`；
3. 缺失 `chunk_id` → `UnknownChunkError`；重复身份 / 数量不符 → `EvidenceNavigationError`（由 navigator 构造期拒绝）。

CLI `ask`、WebUI 和 HTTP API 统一通过 `build_agent_service` 使用该工具组。评测对照可在显式指定的只读快照上复用这两种工具。

**落点**：`src/evidenceflow/{domain/evidence,retrieval/evidence_navigation,agent/tools,runtime}.py`；`tests/test_evidence_navigation.py`、`tests/test_evidence_tools.py`、`tests/test_runtime.py`。

> 动作 JSON 合同、单题预算和去重规则见 §10.3。

### §10.3 证据 Agent

生产问答由证据 Agent 使用 §10.2 的两个只读工具。普通 RAG 与固定 Agent 由 §13.3 的评测入口装配。
共享的自适应服务实例必须为每次 `run` 隔离证据、动作、预算和生成 Context，避免并发问题串扰。
自主导航在首次全库单问搜索时，若没有历史原文、题面未点名目录中的论文，且模型仅摘取原题中的多个词，会在工具长度上限内使用原问。已点名论文、已选文、带新线索和后续补搜沿用模型提议；动作去重与工具观察使用实际检索词。
请求结束时释放工作线程持有的运行状态，答案只返回其公开结果合同。

#### 公共入口与装配

| 项 | 合同 |
|---|---|
| 装配 | `runtime.build_agent_service` 通过 `build_evidence_tools` 装配共享快照工具，再构造 `AdaptiveAgentService` |
| 入口 | CLI `ask`、WebUI 和 HTTP API 均调用 `build_agent_service`。旧 CLI 参数 `--agent` 兼容同一行为 |
| 模型能力 | 模型输出下述四种结构化动作，代码负责参数校验、去重、预算、截止时间和终止 |
| 回退 | 自适应路径**没有普通 RAG 回退**。预算/截止时间耗尽时不得暗中调用 `RAGService.answer`；固定 Agent 的回退语义不受影响 |

#### HTTP API

FastAPI 在 `lifespan` 装配并绑定一次只读快照。`GET /healthz` 检查进程响应。`GET /readyz` 在索引就绪且配置的
Redis 可响应 `PING` 时返回索引身份，依赖不可用时返回 `503`。共享槽满时探针仍为 `200`。部署账号的 Lua
权限可用独立租约键验证。发布新 active 后重启进程即可切换快照。

`POST /v1/ask` 使用现有 Agent 和引用校验，返回最终回答、实际引用、索引身份、终止原因和 Agent 预算计数。
`answer.missing_parts` 列出结构化回答中缺少所需证据的题号，从 1 开始。未做逐项检查时返回 `null`。
已有摘录但复核未完成的题号单列在 `answer.unverified_parts`，为空时 HTTP 响应省略该字段。
部分回答保留已核验答项及其引用，工作台标明缺证和未核验的题项。
证据不足作为 `200` 的 `insufficient_context` 返回。上游请求或模型输出失败返回 `502`，Agent 执行超时返回 `504`。
问答的 `503` 通过 `detail` 区分 `capacity_exceeded`、`queue_timeout` 和 `coordination_unavailable`。
每次问答整体在一个工作线程执行，工作退出后释放执行名额。
WebUI 与 HTTP API 共用准入实现及 `API_MAX_CONCURRENT_REQUESTS`、`API_MAX_QUEUED_REQUESTS`、`API_QUEUE_TIMEOUT_SECONDS`。
WebUI 拿到执行槽后通过 SSE 返回本轮 `run_id`，停止操作只通知该轮。排队期间连接断开时释放等待名额。
每个 `thread_id` 同时只能有一轮排队或运行，重复提交和删除该会话均返回 `409`。
会话检查点按需打开一个进程内 SQLite 连接，初始化与短事务串行，各会话的 Agent 执行可并行。

#### 动作 JSON 合同

生产模型每次决策返回一个 JSON 对象（`extra="forbid"`），仅含 `action/chunk_id/query/reason`。
需求—证据合同属于本节末尾的实验候选，未启用到生产入口。生产 `action` 为下列之一：

| 动作 | 必填字段 | 代码行为 |
|---|---|---|
| `open` | `chunk_id` | 只允许打开**已由 search 命中**且属于同一 §10.2 快照的块。默认回读左右各一块，启用章节策略时按下文规则回读 |
| `search` | `query`, `reason` | 在剩余检索与重排预算内改写检索；`query` 非空、长度受限、与已执行查询（含原始问题）规范化后不同；模型用 `reason` 描述具体证据缺口 |
| `answer` | — | 用当前收集证据构建上下文并生成答案 |
| `insufficient_evidence` | — | 结束探索并确定性拒答，不调用生成模型 |

普通动作只描述下一步与所需参数。跨文档定向补搜的论文身份由首轮检索计划绑定到快照，模型只提供题项的原文或搜索词。

#### 证据与 Context 纳入

1. 第一次 `search` 使用现有生产 retriever（经 `EvidenceTools`，不另造检索器）。
2. 普通决策最多显示 8 个检索摘要，每个最多 240 字符，并显示打开的邻文。若各题项明确指向不同且唯一的论文，决策在生成 Context 预算内逐项核对原文。摘录必须出现在该题项的论文块中，明确问数值时摘录须包含实值。缺项在原论文范围内补搜，已有支持块和补搜的新首块优先纳入下一轮 Context。

3. `open` 返回同一文档内的原始 `DocumentChunk`。仅经回读取得的块没有相似度或重排名次。
4. `ContextBuilder.build_evidence` 接收检索、回读或会话核验后的真实块。`retrieval` 条目保留真实 `search_index` 与 `retrieval_rank`。其他来源的两者为 `None`。引用通过 `ContextEntry` 映射到真实 `chunk_id`、`document_id`、`file_name` 和页码。
5. 跨 search 命中按块身份去重并保留首次命中来源，检索与打开证据按轮次交错。多子问题先纳入各路前 3 块，再补首轮尾部。`ContextBuilder` 按实际渲染 token 预算纳入证据，生成和引用校验复用同一份 Context。需求驱动的替代选择器暂不接入生产。

6. `RAGAnswer.retrieved_chunks` 只保存真实检索记录（`RetrievedChunk` / `RerankedRetrievedChunk`）；opened 邻居不进入该字段，避免把无分数证据伪装成检索结果。`SourceReference` 仍由 Context 条目生成，现有引用白名单/未知标签校验不变。

#### 预算与截止时间

| 预算 | 默认 | 语义 |
|---|---|---|
| `agent_adaptive_llm_calls_max` | 未设置 | 可选的整轮模型调用上限。设置时预留两次给回答和修复或复核 |
| `agent_adaptive_searches_max` | 2 | 含首次搜索或 Wiki 查询；每次原文搜索有独立的候选重排上限 |
| `agent_adaptive_opens_max` | 2 | `open` 工具调用上限 |
| `agent_adaptive_deadline_seconds` | 未设置 | 可选的整轮耗时限制，启用时模型调用和重排共用同一个截止时间 |

模型选择继续取证、作答或报告证据不足，每次继续取证都消耗一次工具额度。工具用尽时用已取得的原文收尾，无证据时返回证据不足。决策、动作修复和生成的实际调用次数均写入轨迹，显式设置的上限按总次数执行。检索成本上界由实际原文搜索次数与单次重排上限相乘得出。已显式配置的旧决策上限和整轮重排上限继续生效。单次模型请求、Milvus 读取和 API 排队各有自己的超时。

若首次动作无效且已无额度再发修复调用，不额外超支：直接按 `budget_exhausted` 结束（用已收集证据合成，无证据则确定性拒答），而不是把无效动作伪装成证据不足。

生产路径的 `support` 把回答标为 `unassessed`，拒答标为 `none`。预算后的生成仍使用已收集证据。实验候选使用独立支持合同和工具后评估预留，见下文。

**时间限制**：每次 LLM 传输使用客户端超时与剩余时间的较小值。重试和生成修复共用同一截止时间；迟到的回复丢弃。同步网络和本地检索无法被强制抢占，实际端到端耗时单独实测。

#### 失败语义

| 情形 | 行为 |
|---|---|
| 动作 JSON 不合法 / 未知字段 / 字段组合错误 | 不执行该动作；用一次修复请求重问（计入决策与总预算）。修复后仍不合法 → `AdaptiveActionError`，**不**回退普通 RAG |
| `open` 的 `chunk_id` 未被本次搜索召回，或已经打开过 | 拒绝执行，允许一次修复。两次均为不可用的打开目标且已有核验过的命中时，按 `budget_exhausted` 使用剩余生成配额。其余修复失败返回 `AdaptiveActionError` |
| 重复 `search` 同一规范化查询 | 同“无效动作”；重复动作不会再次触发工具调用 |
| 模型请求超出 search/open 次数预算 | 不执行该动作；结束探索并按“预算耗尽”路径处理（有证据则预留合成） |
| 决策/生成所需的 LLM 预算或截止时间已耗尽 | 不启动新调用，不调用普通 RAG；预算耗尽走预留合成/确定性拒答，截止时间耗尽抛 `DeadlineExceeded` |
| LLM 服务/网络失败（`LLMError`） | 原样向上传播；与“证据不足”明确区分，不回退普通 RAG |
| 证据确实不足 | `answer.status = insufficient_context`、`termination_reason = insufficient_evidence`、`support = none`，不调用生成模型 |
| 生成格式错误 | 普通回答沿用一次格式修复；步骤草稿的格式纠正在第二次语义审查中完成。最终合同仍失败时抛 `GenerationContractError`，不增加第三次调用 |

`AdaptiveActionError` 表示模型动作合同失败。`DeadlineExceeded`、`LLMError`、`GenerationContractError` 和 `CitationValidationError` 表示运行或服务失败。

**落点**：`src/evidenceflow/agent/adaptive.py`、`src/evidenceflow/agent/tools.py`、`src/evidenceflow/{runtime,__main__}.py`；`tests/test_ask_cli.py`、`tests/test_webui.py` 和 `tests/test_tracing.py` 覆盖生产装配和公开入口。

#### 按子问题保留候选与前页补读

`AGENT_ADAPTIVE_TARGETED_EVIDENCE` 默认关闭，可在 staging 上单独评测。启用后只为首轮真实拆句分支
保留摘要位，8 条上限及最终 Top-K 沿用配置。若其中一个正文命中以英文小写词起头，且在前两块内
存在同章节的前页正文，可从共享快照补入一块原文。只允许越过同页的一条图表题注；实际新增的块
记为一次 `open`，保留原文和页码，未补到新块时不占用动作预算。单题继续沿用原路径。

#### 逐题项审查对照

`AGENT_ADAPTIVE_PART_REVIEW` 可用于同一生产服务的成对评测，默认关闭。显式绑定不同论文的题仍用现有
跨论文检查。其余题按 `QuestionPlan` 题序，请决策模型在一次调用内提交摘录、剩余缺口及检索或邻读建议。
服务核验摘录属于决策视图及已限定的论文，优先保留已核验原文，按缺失题项选择未执行且预算允许的动作。
有已核验题项时，逐项生成和引用校验仅接受该项核验块。缺少依据的项保留在原题位置，由渲染器列明缺口。
具体数值题被审查为缺值时，公式定义或其中的背景数字不能当作已核验的数值答项。
摘录核验保证原文与身份一致，语义覆盖继续通过成对评测判断。

#### 实体选文、按章节补证与结果审查

- `ENTITY_SOURCE_CATALOG_PATH` 可指向人工登记的 JSON 数组。每条记录包含 `name`、`kind`（`dataset` 或 `method`）、
  `role`（`definition`、`use` 或 `citation`）、`document_id`、`chunk_id`、`quote`。显式选文和标题优先。
  首轮按原有题面和会话规则检索。缺原文触发补搜后，若查询明确询问实体规模、划分或方法步骤，
  当前快照能核对摘录且定义只指向一篇论文，补搜才绑定该文档。首轮证据继续参与组装。
  首轮与补搜采用同样的标题解析规则，目录解析与后端类型无关。Trace 保存补搜的选文依据块 ID。
- `AGENT_ADAPTIVE_SECTION_READ` 默认关闭。启用后，已选文的单篇步骤题按同版本目录边界读取连续章节，
  分页读取取代旧的锚点前后 48 块截断，最终入模仍受 Context token 预算约束。
  同时开启 `AGENT_ADAPTIVE_PART_REVIEW` 时，模型可浏览完整章节目录，包括从未检索命中的章节。
  每个原题项分别返回原文摘录、缺口和 `unread_sections`；目录标题仅用于导航，不可作为引用正文。
  有待读相关章节时不把题项标记为完整；额度耗尽仍保留缺口状态。已核验摘录随实际来源标签进入生成清单，
  未进入 Context 的摘录不会通过清单重新带入。删除旧的算法名大小写匹配和双章节自动补读规则。
  章节目录按快照缓存；同名但不连续或存在索引缺口的章节独立导航。
- 步骤草稿沿用 `grounded-procedure-v2` 的核心操作 `operation` 与必要条件 `qualification`，
  两者独立携带原文摘录并复用同一引用校验。条件无证据时不得借用操作的合法引用。
  仅说明做过某项任务、资源来源、许可或评测规则，不足以证明该任务的具体步骤。
  2026-11-24 起撤销 v2 草稿直接作为最终答案的行为：它允许漏掉同段的另一个操作，且不校验语义切题性。
  当前使用 `grounded-procedure-review-v4`：第二次调用从问题、完整 Context 和草稿独立审查，
  不继承导航阶段的临时完整性结论；按原草稿位置保留、删除、替换、补入操作。
  补充项区分缺失主阶段与已有步骤的细节，后者不会作为新主阶段输出；必要条件通过替换原项表达。
  新增操作与草稿操作均需通过 supported、answers_question 两项判定，避免新增项绕过审查。
  编辑项选择来源标签，程序从本次 Context 绑定原文，并继续执行同一题项来源白名单。
  仅将已知 S 编号缺失的方括号规范为正式标签，未知编号与被排除来源仍拒绝。
  没有保留操作时确定性拒答；部分回答显示尚缺的信息，`answered` 不代表已证明语义完整。
  每次生成仍为草稿、独立审查两次调用；审查合同失败不返回未审查草稿，不额外发起格式修复。
  JSON object 模式的审查提示附完整 schema，并明确原草稿数量和合法插入位置，避免空草稿的索引歧义。
  开启 `AGENT_ADAPTIVE_PART_REVIEW` 且关闭 `AGENT_ADAPTIVE_SECTION_READ` 时，
  已绑定单篇、明确要求步骤／流程的单问题在首轮检索后直接检查完整 Context，
  不先消耗三次片段摘要导航；一般“如何工作”、属性及数量问题保持原导航入口。
  同时开启章节阅读时保留原章节导航策略。默认两个开关均关闭，沿用普通导航与生成。
  最终审查可返回 retrieval_query 或最多两个同篇目录 section_ids。目录不是答案来源；
  服务优先按同版本目录补读完整章节，否则做一次篇内补搜。新增原文实际进入 Context 后才再生成并审查。
  一轮问答最多执行一轮这种补证。候选策略的历史回放配置为 5 次 LLM、2 次搜索、2 次打开、200 对重排和 20 秒。
  新路径通常使用 2 或 4 次生成调用，无单独的导航模型调用。额度不足、重复查询或无新原文入模时，
  返回已审查的原结果。修订 Context 优先保留原结果引用的来源；原结果若直接返回，沿用原 Context 标签。
  该候选在真实回放中改善了 MagiCoder 取证，但数据准备题出现覆盖退化，未替换默认路径。
  落点：`generation/generator.py`、`generation/grounded_parts.py`；验证：`tests/test_procedure.py`、
  `tests/test_webui.py::test_reviewed_procedure_can_open_a_section_outside_the_current_passages`。
- 生成器统一校验普通答文的引文。RAG、默认 Agent、自主路径与评测入口的首答若缺引文或含未知标签，
  均使用已有的一次合同修复机会；JSON 与引用错误共用这一额度。第二次仍不合法则报错，正常首答不增加调用。
  发起后失败的生成和修复也计入调用预算；服务异常继续传播，不转换为缺证。
- 默认 Agent 对各题项分别绑定来源的跨论文请求直接使用逐项生成合同，保留来源白名单、逐字摘录与实值核验，
  不再先执行一遍独立的跨论文证据摘录审查。若生成明确返回缺项，按首个缺项原题和已绑定来源补搜一次，
  只有新证据进入 Context 且剩余额度能容纳生成与一次修复时才再次生成。
  不涉及综合比较、未开启生成审查且每项都已绑定来源的跨篇题，按题序独立调用模型；每次仅提供本项允许的
  原文及原问题的共同限定，返回单个 parts 条目。空范围不调用模型。所有题项共享一次合同修复机会，修复仅
  重做当前项；修复后仍不合法继续报生成错误，不伪装成缺证。已完成项在同次请求补证后直接保留，引用标签
  按未变的 chunk_id、文档和正文映射到新 Context；若原证据被预算排除，则保留原答案与原 Context。
  正常调用数为有证据且尚未完成的题项数，额外修复至多一次。Agent 在每次传输前检查总调用额度、取消与
  截止时间，失败调用仍记账；默认总额度和20秒截止不变。独立生成记录为 `grounded-parts-isolated-v1`。
  无额度或无新原文时返回已有部分答案和缺项标记；原答案引文使用原 Context。整题限定单篇、显式
  `AGENT_ADAPTIVE_PART_REVIEW` 和自主导航仍使用原取证策略。该执行变化不表示语义完整性已得到独立验证。
  联合生成路径把题项和对应证据放在同组，共享段落在同次请求内只发送一次，保留原标签；空范围仍显示待答题项。
  所有路径的来源与摘录继续在渲染时独立检查。数字和拼写数量的识别由领域层供 Agent 与生成器共用，
  不能用纯公式变量充当实值。数量多问使用可解释的逐项回答，保留实值检查；明确名称查值仍要求答案出现在摘录中。
  普通答文和逐项答文共用问题范围约束；普通提示为 `rag-generator-v8`，逐项提示为 `grounded-parts-v4`。
  普通JSON输出显式提供 `clarification_required`：仅在 `insufficient_context` 下允许为真，答文提出澄清问题，
  经来源白名单检查后原样传递给Agent等待用户路径。普通缺证仍使用固定文案，旧输出未带该字段时按false解析。
  澄清标志不是语义正确性证明；是否需要澄清及问题是否恰当由同一答案评测复核。
  清单题要求跨全部允许原文列举符合限定条件的项目；该语义要求由答案验收判断，标签与摘录有效不等于条件满足。
- `GENERATION_RESULT_REVIEW` 默认关闭。开启后，结构化多问使用预留的第二次生成调用核对草稿与原文，
  返回重新校验过的修订稿。修订不合法则报错，不交付旧草稿或再发第三次请求。
  单项实测结果先抽取陈述和短摘录，代码核验引用身份、原文与同篇归属，
  询问哪些数据集、任务或基准达到结果时，要求摘录包含实际比较或测量表述，避免拼接实验名单和摘要泛称。
  第二次调用分别判断陈述是否回答了问题所问的结果，以及这些摘录能否共同支持结果及限定条件。
  对最先进或最佳的问法，要求陈述覆盖同一实验条件下的最强比较范围。单个对手的实测胜出用于对应的具名比较问法。
  明确要求单一压缩倍数时，引文须包含对应倍数，语义审查仍核对该值是否确属所问实验。
  两项均通过的陈述才输出并沿用原始块引文。单项结果可与逐项审查组合，核验与输出都使用该题项允许的引用标签。
  无支持时返回证据不足，合同格式错误由 `GenerationContractError` 表示。Trace 分开记录候选、有效摘录和通过审查的陈述数。

#### 未启用的需求—证据候选

2026-11-13 成对验证后未通过生产替换验收：诊断 5/7 → 7/7，回归 9/10 → 8/10，新留出 6/6 → 5/6。`agent.experimental` 保留候选。`runtime` 只在 `build_evaluation_paths` 显式选择 `hybrid_agent` 时装配它。

`hybrid_agent` 复用评测索引快照及正规检索器。先执行一次首轮检索，有命中且题面明确查询单个属性时可用首轮 Context 直接生成，标记 `unassessed`。其他请求由需求—证据循环补证，最终共享生成和引用校验。评测报告保存实际分支和实际搜索词，用于检查直答漏路由和补搜质量。

直答返回证据不足后，候选只在剩余额度可覆盖两次评估和最终生成时尝试恢复。最多补搜一次，检索短语必须逐字来自原问题或带块 ID 的候选原文。子句检索启用 BM25 时，非 CJK 的单句补搜用正分词项候选替换少量 Dense 尾部位置，沿用相同重排器、重排深度与 TopK。新块进入完整支持的 Context 后才重新生成；否则返回原拒答与其对应 Context。评测把该分支记为 `direct_recovery`。

生成接收每个已选要点的一组支持原文及其当前 Context 标签。原文校验与标签绑定可确定执行，语义完整性和归属由逐项答案评审验收。

实验模型每次决策返回一个 JSON 对象（`extra="forbid"`），包含 `action/chunk_id/query/reason/requirement_key/requirements`。
`requirements` 为非空列表；每条含稳定的 `key`、来自原问题的要点 `text`、证据直接给出的具体 `answer`、支持组合 `evidence_sets` 及部分支持时待补的 `missing_detail`。
组合外层为 OR、内层为 AND，每组共同支持已知事实；块引用含 `chunk_id` 与连续原文 `quote`。空列表表示尚无支持。
实验响应的 `cross_document` 标记要点是否需要跨文档比较或综合。单篇论文要点只保留同一文档内的组合；整组证据都被排除时，该要点仍可继续补证。历史评测回放按原记录解释未标记的组合。
程序校验候选身份与原文匹配（允许空白、Unicode 连字和真实行尾断词差异；不删除普通词内连字符或数值符号），拒绝空组合以及后轮删除或改写既有要点。同一块可引用多个片段，逐条验证后按块去重计量。
缺失具体答案时 `answer=null`、`evidence_sets=[]`，可用 `missing_detail` 提供定向补搜的问题。非空答案与非空支持组合必须同时出现。旧记录省略 `missing_detail` 时按原有合同解释。
这些检查不证明语义支持；语义判断仍需成对评测。动作名称沿用生产四种动作。


候选将累计候选全文交给决策模型，校验需求与引用后使用 `EvidenceSelector` 构建同一份生成/引用上下文。
选择器先覆盖完整要点，再优先保留可纳入的部分支持，最后用余量保留完整要点的替代组合。
结果区分 covered、partial、missing、budget_excluded。合规的补证动作仍按预算执行，即使评估暂标为全覆盖。
工具调用须预留下一轮评估；部分回答前可按具体缺口定向补搜。支持评估通过后，动作失败仅修动作；若修复额度已尽，可使用已验证原文的支持进行生成。
补搜以待补属性为查询核心，可用目标论文或方法的名称、已发现的章节号和术语。实验响应可用
`search_query` 单独表达查询；自动补搜优先用它，其次尝试 `missing_detail` 或要点文本。
显式补搜通过 `requirement_key` 指向待补要点，优先使用该要点未执行过的专用查询，
其次使用动作的 `query`。旧响应在缺口唯一时可省略标识。动作修复遵循同一合同，检索
仍受现有次数、重排与评估预算约束。已有合格首轮证据与补搜结果共用选择器。
`support` 独立于生成状态，覆盖提示不作为事实来源。需求与证据状态按线程隔离。

离线行为测试见 `tests/test_agent_experimental.py`、`tests/test_evidence_assessment.py`、`tests/test_evidence_selection.py`。
历史成对报告见 `artifacts/agent_diagnosis_2026_11_13/assessed-agent-final.json`。定点复测见同目录的
`focused-current-diagnostics.json`、`focused-source-scope.json` 和 `focused-verified-context-generation.json`。
M216 验收需要明确新增带噪查询与自适应查询一起输入 decoder，以及 PF-Net 对抗训练目标。
M221 验收需要核对 CMLP 确实属于 PF-Net 编码器，并在答案写出论文名时核对 SVDFormer 的名称。
两题的关键词分数用于快速回归。逐项验收记录保存在本地开发目录的 `evals/rag_e2e_v1.5/AGENT_ANSWER_REVIEW.md`。生产替换另需独立留出集验证。

---

## §12.5 RunTrace

**契约**：tracing 只观察，永不改变答案或异常传播。

| 规则 | 实现 |
|---|---|
| 线上按原输出深度检索，完整排名仅供明确请求它的观察器读取 | `RunTraceRecorder(full_ranking=True)` |
| recorder 自身抛错只 warn，不改变结果 | `tracing.safe_record` |
| 并发请求各自隔离 | `tracing.trace_scope`（ContextVar）+ `resolve_recorder` |
| 完整轨迹以成功或失败事件结尾，阶段耗时按实际开始和完成事件计算 | `RunTraceRecorder.finish()` |
| payload 只含 ID、计数、分数、耗时、token 用量 | `domain/trace.py` 白名单 |

证据 Agent 记录来源类型、决策视图的块 ID、提议动作、通过校验的动作、预算阻断和实际工具结果。
搜索、邻读和生成可通过 `decision_index` 关联。逐项检查记录证据块、缺项和摘录校验原因码。
补搜执行与取证面板共用实际检索计划。每轮另记录相对之前检索新出现的块 ID，便于追踪补证增量。
目录补位记录词项和语义候选的文档 ID、重合数、尾部配额、新增及被替换的块。详细轨迹保留按文档过滤
所得的块 ID，可和实际重排、Top-K、最终 Context 及引用对照。
`e2e_path_compare.py` 在同一次 Agent 调用中收集脱敏轨迹，分别记录完成重排的对数和预算记账对数。

WebUI 通过 SSE 用同一请求的公开 Trace 更新检索时间线。每条回答可重新打开对应的步骤详情，查看实际检索轮次、候选分数、耗时和引用数量。左侧导航切换浏览器内保存的对话，行内引文按回答和标签定位到同版本索引中的真实引用块。文档库从同一只读快照列出文档及可阅读片段。查询全文、自由文本决策原因和引文正文留在 Trace 之外。

**落点**：`src/evidenceflow/tracing.py`、`src/evidenceflow/domain/trace.py`、`tests/test_tracing.py`。

---

## §13.1 端到端评测（rag_e2e_v1 合同）

这是被引用最多的章节。它是**冻结评测集**的完整合同。

### 数据集与身份

- 数据目录：`evals/rag_e2e_v1.5/`（当前冻结版本；v1.4 保留为历史）。
- **不要原地修改**：`evals/` 下全部是冻结产物，改题集只能新开版本目录。
- 数据集 `fingerprint` 与 `dataset.sha256` 必须可复现。

### 分项合同

| 章节 | 内容 | 落点 |
|---|---|---|
| §13.1(a) | 数据集 schema、`required_claims`、`required_evidence_groups`、`case_id` 命名 | `eval/e2e/dataset.py`、`scripts/e2e_dataset.py` |
| §13.1(b) | 证据映射：`document_id + page_range + evidence_anchor`，与 chunk_id 解耦 | `eval/e2e/mapping.py` |
| §13.1(c) | 观测记录 `E2EObservation`（检索阶段、最终集合、token 统计） | `eval/e2e/diagnosis.py` |
| §13.1(c′) | 冻结 fixture 与 `mapping_sha256` 绑定 | `evals/*/evidence/fixtures/` |
| §13.1(d) | `key_match`：答案键匹配（NFKC、行尾连字符折叠、千分位归一） | `eval/e2e/key_match.py` |
| §13.1(e) | 失败归因：检索层 / 生成层 / 引用层分层归因 | `eval/e2e/diagnosis.py`、`scripts/e2e_diagnose.py` |
| §13.1(f) | 门禁判定与预注册 | `evals/*/evidence/round*/PREREG*` |
| §13.1(g) | 指标口径（Precision / Recall / MRR / MAP / nDCG，TREC-BEIR 语义） | `eval/ir_metrics.py`、`eval/metrics.py` |

### 索引身份强制（2026-11-10 起）

`e2e_diagnose.py observe` 通过 `build_evaluation_index` 读取 active 快照，输出该快照的集合名、块数和签名。
观测使用线上 Top-K，并从同次重排读取完整排名。额外的深度评分仅供显式的离线对照。
新观测要求已登记 active 指针。`check_identity` 拒绝与 mapping 签名冲突的观测，并继续读取历史无签名记录。

**为什么需要三条**：`collection_name` 与 `chunk_count` 的组合**不能唯一标识一个索引**——重建后同名同数、但证据已经移动是可能的。2026-11-09 激活 staging 后就发生过这种情况（同名同数、483 处 heading 差异）。

**落点**：`eval/e2e/diagnosis.py::check_identity`、`scripts/e2e_dataset.py::verify_manifest_identity`，
`tests/test_rag_e2e_v14_frozen.py`（含 `test_mapping_is_bound_to_one_index_identity`）。

### §13.2 active/staging 质量报告与激活门禁

**评测只读 staging，不切 active。** `scripts/e2e_index_quality.py compare` 通过
`runtime.build_evaluation_index(target="staging")` 只读打开 staging，active 指针全程不变；
两侧用同一份题集、同一套模型与配置，gold 映射各由 `scripts/e2e_dataset.py map --target
active|staging` 在对应索引上生成。

**报告合同** `rag-e2e-index-quality-v1`（`eval/e2e/index_quality.py`）：

- 绑定两个真实身份：`active` / `staging` 各自的 `collection_name` + `index_signature` +
  `chunk_count`；mapping 的这三项必须与对应指针一致，否则拒绝出报告。
  比对脚本还会用已读快照核对 mapping 已记录的 `chunk_id_hash`，防止同签名同块数的重建混用映射。
- 复用既有口径，不新造指标：候选证据覆盖与最终 Context 覆盖直接来自
  `diagnosis` 的 group stage（`CANDIDATE_COVERED_STAGES` / `CONTEXT_COVERED_STAGES`）。
- 新观测读取同一次检索 trace 的分支排名，按实际参与重排的候选并集归因。Context 覆盖按实际纳入的块判定。
  已冻结的旧观测缺少分支候选时，沿用全局 Dense 候选和已返回分支片段的估算口径。
- 输出逐题变化（`CaseChange`）与受影响切片（`SliceChange`，含 `multi_doc` / `single_doc` /
  `unanswerable` / `all`）。

**三种结论**（代码不发明普适阈值）：

| 结论 | 条件 |
|---|---|
| `passed` | 无 blocker、旧题没有最终 Context 覆盖丢失，且新增 PDF 的人工批准证据组题全部进入最终 Context |
| `failed` | 旧题丢失最终 Context 覆盖，或新增 PDF 的人工批准证据组题在 staging 漏检 |
| `unverifiable` | 有 blocker：新增文档缺人工批准证据组 gold、gold 在 staging 上无法定位、两侧题集不一致、或只观测了部分题集（`--limit` 冒烟） |

**CLI 激活门禁。** CLI 的 `--activate`、`--activate-staging` 在结构校验
`validate_collection` 通过后，必须再复核一份 `--quality-report`：两个身份与当前指针完全一致、
`status == "passed"`、无 blocker、无 `new_documents_without_human_gold`、无 `context_groups_lost`、
无 `new_document_context_misses`。
未提供报告、报告不可读、身份不符或结论不达标一律拒绝激活（退出码 4），staging 与指针保留、
active 不动。结构校验（可读性 / 数量 / 维度 / smoke）仍**独立**存在，它不构成质量门禁。

**WebUI 增量入库。** 上传一份 PDF 后复用原索引的片段和向量，只解析、清洗、切块和向量化新增文档。
后台确认索引写入完整后原子切换 active 指针，旧索引可回滚。增量清单记录复用的索引签名。
质量评测可单独运行。「就此文档提问」按文档 ID 限定整轮检索和补搜。

**分阶段检索。** 单篇范围依次采用显式文档 ID、题面能唯一定位的论文、WebUI 会话中的唯一已引用文档。
知识库换版后，依次按文档 ID 和当前目录中唯一的旧文件名重新定位，命中后从新版取证。每题有独立主题线索时
可搜索全库。无法消解且缺少可检索主题的指代直接返回 `insufficient_context`。已定位时 Dense 和 BM25 先过滤
再取候选，补搜沿用该范围。Milvus 按各分支配额返回候选，词项命中保留实际 BM25 名次。已定位的跨论文题
按各自来源补搜，改写保留完整技术术语和待找的具体数值。
来源目录可登记完整标题、经核验的别名及摘要。唯一名称解析使用已绑定目录的 `document_id`，重名、同名
数据集及比较题按原有分支处理。旧目录继续支持文件名与已配置的别名。
PDF 的内嵌标题在首页可核对时写入来源目录。Exact 与 Milvus 读取各自绑定版本的清单。
正式语料根目录可放置 `.evidenceflow-sources.json`。按语料相对路径登记人工核验的名称与摘要，
仅采用本次候选中已有来源的条目。省略字段沿用来源原值，空 `aliases` 列表用于清除旧别名。
全量候选构建和目录刷新都会读取该文件。目录别名与旧文件名指向不同论文时，保留名称歧义。

```json
[
  {
    "relative_path": "papers/study.pdf",
    "title": "A Study on Evidence",
    "aliases": ["Evidence Study"],
    "abstract": "We compare passage retrieval across three evidence collections."
  }
]
```

运行 `python scripts/build_staging_index.py --refresh-source-catalog` 可为当前索引登记人工名称与摘要，
并从原版 PDF 补缺失标题。独立候选沿用原流水线身份，复用已存的块和向量，发布仍走 CLI 质量报告门禁。
开启目录补位后，普通无范围单问可用目录 BM25 推荐最多 3 篇文档。实验开关 `CLAUSE_BRANCH_DOCUMENT_SEMANTIC_RECALL`
默认关闭。开启时用同版标题、摘要和别名构建 BGE-M3 目录向量，为有主题的普通单问追加最多 3 篇推荐。
沿用同一查询向量和同版文档过滤取原文。默认 `tail` 模式按文档轮转去重后最多替换 5 个全库 Dense 尾部候选。
多个明确引用编号可为单题提供跨语言词项候选；词项候选使用原重排预算中的尾部位置。
双题项策略从整题分支借出配额给各题项，保持总重排上限。能唯一识别论文的题项可独立定向，
另一题项仍按全库检索。两项来源都不明确的跨语言查询沿用原整题候选深度。
默认 Agent 优先把已召回的各题项首块放入上下文，沿用原 token
预算和引用身份。评测分别观察送重排的候选、融合后名次、最终上下文和答案。

**服务存储与发布。** Milvus 是唯一正式存储，入库、增量、构建、原文、向量、BM25 及发布标记共用同一集合。逻辑集合名与 active/previous/staging 指针沿用；物理名由逻辑名确定，集合属性保存身份与生命周期。发布沿用现有结构校验和质量门禁，按“提升新集合 → 提交指针 → 降级旧集合”更新标记。回滚直接恢复 previous。复制旧版本时复用缓存向量，无需重新 embedding。正式运行不再依赖 Chroma、镜像同步脚本或本地向量库路径。

**工作台取证与会话。** SSE 单独发布已执行的搜索、阅读、证据复用与上下文条目。面板可以按同一快照
读取原文，通用 RunTrace 继续脱敏。LangGraph 按 `thread_id` 将近四次有引文的回答存入本地 SQLite。
对话文本用于解析指代，回答证据按索引版本、文档与片段身份校验，证据仍使用既有 token 预算。
失败和取消的操作不写入可复用证据。每轮的参数覆盖在提交时固定。
重复提问复用答文时，同时恢复 `missing_parts`、`unverified_parts` 和 `clarification_required`。
旧检查点缺失的字段各自沿用缺项未知、无未核验记录、无需澄清的默认值。
缓存往返及旧记录兼容由 `tests/test_harness_regression.py::test_conversation_cache_preserves_answer_state` 覆盖。

**新 PDF 必须有可核验的题。** `unstested_new_documents` 要求每篇新增文档至少被一道人为批准的
证据组题引用；缺失则报告为 `unverifiable`。已批准的证据组在 staging 上无法映射同样为
`unverifiable`，可映射但未进入最终 Context 则为 `failed`。不得用"检索跑通了"代替人工 gold。

**落点**：`domain/index_quality.py`（报告合同与门禁）、`eval/e2e/index_quality.py`、`eval/e2e/observe.py`、`scripts/e2e_index_quality.py`、
`knowledge/staging.py`、`webui/imports.py`；`tests/test_e2e_index_quality.py`、
`tests/test_staging_quality_gate.py`、`tests/test_e2e_path_compare.py`、`tests/test_webui_imports.py`。

WebUI 从 active 的语料清单追加一份 PDF 并构建候选，阶段来自现有 BuildJob。发布成功后，新问答和文档库按 active 指针加载新快照，在途问答绑定其起始版本。

### §13.3 同题三路径对照（普通 RAG / 固定 Agent / 自适应 Agent）

`domain/question.py` 提供普通 RAG 和证据 Agent 共用的题项计划。已登记标题内的标点不参与拆题。
已定位单篇论文时，已确认的独立来源前缀从 Dense 和重排查询中移除，生成仍接收原问，并沿用检索的题项顺序。
范围与题项独立确定。同一篇论文的多问句分别召回，题项和整题分支使用同一文档范围。
自主策略的第一个动作若是同范围的整题搜索，且用户写出多个独立问句，
题项分支保留用户问句及来源，整题分支使用模型改写。首轮明确只搜一问、后续补搜或另选来源仍按模型动作执行。
受限上下文优先保留各题项的首个独立真实命中。
HTTP 和检索回归见 `tests/test_api.py`、`tests/test_clause_branch.py`。命名题以题面描述补入正分词项，
替换 Dense 尾部。并列机制题取各自的描述，点名的训练任务可在快照中唯一对应的论文内召回，
以所问细节重排。训练主语的来源识别必须在查询规划中完成，与目录、文件名共用唯一性和冲突规则；
执行阶段只遵守计划的公共范围与题项绑定，使检索与生成共享同一份来源约束。显式范围优先。
规划冲突及 RAG／Agent 生成约束贯通由 `tests/test_harness_regression.py` 的训练来源回归覆盖。
若不同题项分别明确限定不同且唯一的论文，先在各论文内取 Dense 与正分词项候选，
保持真实的全库 Dense 名次。多目标候选分配完后，整题分支用剩余重排配额搜索全库。

`CLAUSE_BRANCH_FUSION_ORDER` 默认 `rank_aware`。整题分支每轮先选一次；各子问题每轮至多一次，
按下一块未入选证据在子问题和整题中的逆名次之和分配取块顺序，平局按题序。轮转顺序与要求的
输出深度无关，评测可以用同次完整融合的前缀复现线上 Top-K。`clause_first` 和 `original_first`
保留历史顺序。各模式共用候选、重排预算和 Top-K，命中的分数、候选名次和 Trace 分支均来自实际
选中该块的分支。行为与 runtime 装配由 `tests/test_clause_branch.py` 覆盖。

命名、显式多个问句和并列机制题使用 `generation/grounded_parts.py` 的逐项合同。每条答项保留题序，
引文摘录须匹配所引块原文，查值还须匹配该摘录。机制与目标按字段分别提交。生成器从校验后的标签
渲染引文，并沿用单次修复额度。至少一个答项通过原文校验时返回 `answered`，正文写明缺项；所有答项为空时
返回 `insufficient_context`。来源匹配验证的是原文位置，语义完整性及事实是否受支持仍按题验收。

`CLAUSE_BRANCH_SINGLE_QUERY_BM25` 为非 CJK、未拆句的常规问题保留 Dense 候选，在每次搜索的
重排上限内追加少量正分 BM25 命中，检索 Trace 记录实际候选数。`RERANKER_DENSE_RRF_WEIGHT` 在基础 Dense
路径中用 Dense 与 Cross-Encoder 名次做加权 RRF。两项默认关闭，沿用原 Top-K，引用继续使用索引原文。
远端 BM25 补位在截取词项名额前排除 Dense 候选，按本次词项查询的真实名次记录新增块。

`CLAUSE_BRANCH_DOCUMENT_RECALL` 默认关闭。普通全库单问直接重排 Dense 候选。显式开启时，目录 BM25 按标题和摘要
最多选 3 篇论文，用同一查询向量在各篇内补正文候选。排除整库已有块后，最多用 5 个新块替换候选池尾部，
再用同一个重排器排序。引文来自索引中的正文块。

`CLAUSE_BRANCH_DOCUMENT_RECALL_MODE=two_stage` 用于启用目录召回后的配对对照。只处理有独立主题且范围未绑定的单问题。
最多给 3 篇目录推荐的文档各 5 个篇内证据位置，符合词项召回条件时，每篇最多 2 个来自正文 BM25。
保留全库前排和全库已经命中的候选文档块，用其他文档的尾部名额补入新证据。
重复块只重排一次，整体重排与 Top-K 额度沿用原参数。

共同属性紧跟两个明确论文主语及“各自／分别／each”时，规划器将属性分别绑定为两个待答题项。
它们沿用多题项的候选、重排总预算和 Top-K，生成器也收到同一份 `part_documents`。
原 `CLAUSE_BRANCH_PARALLEL_PAPERS` 试验开关和执行阶段专用分支已移除，来源语义不由检索开关决定。
`retrieval/source_scope.py` 统一目录、文件名和别名的身份与角色：参考文献中的被引论文是查找对象，
明确的宿主来源参与硬范围选择；“像另一篇一样／like／the way”需要同时核对比较对象，保留跨篇范围。
重名或两个实际来源冲突时不猜测，显式 `document_id` 仍优先。

`scripts/e2e_path_compare.py` 在同一 `EvaluationIndex` 快照上装配三条路径：普通 RAG 用线上
`multi_doc_strategy` 的检索器；固定 Agent 对照强制 `clause_branch`；证据 Agent 沿用线上配置
策略并使用绑定同一快照的只读 `EvidenceTools`。每条结果记录答案、真实引用（标签 / chunk /
文件 / 页码）、已有确定性 `answer_level.grade_answer` 的 PASS 与 claim 计数、耗时、LLM 调用数、rerank pairs、终止原因；普通 RAG 的检索观测复用
`eval/e2e/observe.py::observe_case`（与 `e2e_diagnose.py observe` 同一实现，不再有第二份）。

自适应结果额外记录实际传给 Generator 的 `context_chunk_ids`，以及其中首轮未命中的
`supplemental_context_chunk_ids`。确定性拒答没有进入生成路径时，这两项为 `null`。
`evidence` 逐块记录本次收集的唯一证据，包括被 Context 预算排除的块。每条包含 `origin`、
`search_index`、`in_generation_context` 和 `cited`，可用来区分首轮命中、补搜和 `open`。
报告保存实际自适应预算；重复使用 `--case-id` 可在原冻结题集上选择同一批题做配对实验。

答案评分和诊断共用 D7 状态规则。允许拒答的可答题可用拒答通过答案评分，但仍受禁止论断约束。
单题单路径失败记异常类型、耗时和未知调用数，保留同题其他路径及后续题的结果。报告写出后，有失败时退出码为 1。

**真实 LLM 必须显式 opt-in**：不给 `--allow-llm` 时只做 retrieval-only（默认仅 `rag` 路径，
不构造 LLM 客户端）；Agent 路径在 retrieval-only 下直接拒绝，避免"看起来跑了"。

**落点**：`scripts/e2e_path_compare.py`、`runtime.build_evaluation_paths`；
`tests/test_e2e_path_compare.py`。

### 已知的指标口径限制（重要）

1. **指标是集合型，不是排序型。** 每个 case 的 `included_count == len(rows)` 且 `skipped_count == 0`——`max_context_tokens=4096` 从不触底。因此**只改变排序、不改变最终集合的处理，在指标上必然恒等**。

   > 2026-11-10 复核并更新：`reranker_final_k` 已由 6 提到 8，实测 207 题中 **206 题为 8 条、1 题为 7 条**，`skipped_count` 仍全为 0。本地实验记录在未纳入仓库的 `work/analysis/prod_reach.json`。论证链不变，但**常量必须写成随 k 变化的表述**，否则后来者会用 6 这个过时值去复核。
2. `near_miss` 的实体×属性共现判定使用 200 字符邻近窗口，属冻结口径，不得修改。
3. 两类不可答题不参与证据映射，不进 `context_all_required` / `context_claim_recall` 的分母。
4. `out_of_corpus` 题复用 `GEN-U01..05`；语料变更后必须重新核对 absence_terms。
5. **语料一旦真正变化**（新增 PDF、重新切分），证据映射必须重做。

### 检索变体的验收标准（2026-11-10 起）

单点帕累托判据（`groups >= baseline+3` 且 `0 single-doc lost`）已废弃——中间那条在结构上不可通过，任何重排序改动都必然有得有失。

现行标准如下；原始分析记录 `work/agent_design/next/GATE_UPGRADE_2026-11-10.md` 是未纳入仓库的本地文件，不作为本规格的外部依赖：

```
主判据：配对 bootstrap 95% CI 下界 > 0（重采样单位为 case，不是 group）
辅判据：single_doc 切片 CI 下界 >= 0
参考项：context drop、pairs、p95 latency
```

本地分析脚本 `work/agent_design/next/paired_gate.py` 使用固定 seed；该脚本未纳入仓库，不是发布工具。需要在干净检出中重跑门禁时，须先将其作为独立任务整理入库。

---

## §17.3.1 并发安全

共享组件（`Generator` / `LearnedReranker` / `LLMClient`）的每调用诊断量必须按线程隔离；模型与 tokenizer 调用必须串行化（fast tokenizer 并发会 "Already borrowed"）。

**落点**：`src/evidenceflow/concurrency.py::PerThread`、`tests/test_concurrency.py`。

---

## §17.3.2 本地模型部署合同（2026-12-03）

设备分配和 LLM 请求配置留在 Settings／runtime 装配层，不进入问题规划、来源约束或排序融合逻辑。

- `MODEL_DEVICE` 选择 Embedding 设备，并作为未覆盖时的重排设备。可选 `RERANKER_DEVICE` 只覆盖重排；
  基础与论文专用重排、正式服务与 `e2e_step1.py` 重评分入口使用同一覆盖规则，评分精度仍为 float32。
- `LLM_REASONING_EFFORT`、`LLM_PRESENCE_PENALTY` 未设置时不发送字段，保留既有请求语义。
  使用 `LLM_REASONING_EFFORT` 时必须设置 `LLM_THINKING=auto`，避免同时发送两种思考协议。
  两个配置经正式客户端用于普通和 JSON 请求，格式修复与网络重试也沿用同一客户端。
- 本地已测配置为 `MODEL_DEVICE=cpu`、`RERANKER_DEVICE=cuda`、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`，
  Qwen3.5:4b 的思考强度为 `none`、presence penalty 为0；Ollama 服务窗口8192、并发1。
  部署步骤见 README，不更改默认远程服务配置，也不因时延改善将回答完整性标为通过。

**落点与验证**：`src/evidenceflow/{config,runtime}.py`、`llm/openai_compatible.py`；
`tests/test_runtime.py::test_runtime_factory_wires_formal_components_from_settings` 验证设备覆盖与默认继承，
`tests/test_harness_regression.py::test_local_llm_request_options_reach_the_sdk_from_settings` 验证正式请求，
`test_local_request_does_not_mix_two_thinking_protocols` 验证冲突配置拒绝。
真实 staging 记录位于 `work/agent_design/staging_acceptance_20261203/local_runtime_final.jsonl`，
只证明所列三题在该部署下完成，不构成整体质量或 P95 验收。

---

## 附：修改本文件时

- 只写**契约**与**落点**，不复制实现细节。
- 每加一条契约，如果它能被测试守住，就加一个指向该测试的链接。
- 如果某条契约已被撤销或证伪，**保留条目并注明撤销原因与日期**，不要删除——历史判断的痕迹比干净的目录更有价值。
