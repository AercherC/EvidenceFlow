"""WebUI 共用的问答、公开检索轨迹和同快照引文读取逻辑。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from evidenceflow.agent.adaptive import (
    AdaptiveActionError, AdaptiveAgentAnswer, AdaptiveAgentService, begin_assistant_turn, combine_assistant_reply,
    finish_assistant_turn,
)
from evidenceflow.agent.intent import AssistantTurn, Clarification, plan_assistant_evidence
from evidenceflow.agent.navigation import NavigationResultError
from evidenceflow.agent.policy import AgentPolicyError, DeadlineExceeded, RunCancelled
from evidenceflow.agent.tools import EvidenceTools
from evidenceflow.citation import CitationValidationError
from evidenceflow.config import Settings
from evidenceflow.domain.answer import RAGAnswer, SourceReference
from evidenceflow.domain.evidence import EvidenceNeighborhood, IndexedDocument
from evidenceflow.domain.generation import AnswerStatus, ClarificationOption
from evidenceflow.domain.question import PDF_QUESTION_PREFIX, QuestionPlan, refers_to_document
from evidenceflow.domain.table import NUMBERED_TABLE_REF, PREVIOUS_TABLE_REF, TABLE_CAPTION_START
from evidenceflow.domain.trace import RunTrace, TraceEvent
from evidenceflow.generation import GenerationContractError
from evidenceflow.generation.preview import answer_preview
from evidenceflow.knowledge import ActiveCollectionError, IndexPointer, LifecycleState
from evidenceflow.knowledge.wiki import WikiUnavailable, published_wiki_path
from evidenceflow.llm import LLMConfigurationError, LLMRequestError
from evidenceflow.llm.base import LLMClient, LLMOutputLimitError
from evidenceflow.llm.openai_compatible import TurnModelOptions, turn_model_options
from evidenceflow.llm.usage import USAGE_EVENT
from evidenceflow.retrieval.evidence_navigation import UnknownChunkError
from evidenceflow.retrieval.exact_dense import ExactDenseIndexError
from evidenceflow.retrieval.milvus_dense import MilvusConnectionError
from evidenceflow.tracing import RunTraceRecorder, passage_identity, safe_record, trace_scope
from evidenceflow.webui.memory import (
    ConversationDocuments, DocumentIdentity, RememberedTurn, ReplyLanguage, continued_rewrite,
    is_paper_follow_up, legacy_documents, normalized_question, paper_ordinals, reply_language_preference,
)
from evidenceflow.webui.preferences import AgentPreferences

_TERMINATION_LABELS = {
    "answered": "正常回答",
    "insufficient_context": "生成判定证据不足",
    "clarification_required": "需要澄清",
    "insufficient_evidence": "自适应判定证据不足",
    "budget_exhausted": "预算耗尽",
    "tool_stalled": "工具结果连续重复，暂停取证",
    "verification_incomplete": "未完成证据核验",
}

_TRACE_STATUS_LABELS = {
    "completed": "完成",
    "failed": "失败",
    "incomplete": "未完成（运行中断）",
    "not_started": "未开始",
}

_BUDGET_LABELS = {
    "llm_calls": "LLM 调用",
    "decisions": "决策调用",
    "rerank_pairs": "重排 pair",
    "searches": "检索次数",
    "opens": "打开片段",
}

# 这些完整问句询问的是运行配置，交给知识库检索会把系统信息误当成论文事实。
_MODEL_QUESTIONS = frozenset({
    "你是什么模型", "你用的是什么模型", "当前用的是什么模型",
    "当前使用的是什么模型", "what model are you", "which model are you using",
})


class WebUIDependencyError(RuntimeError):
    """Web 服务依赖缺失，提示安装可选的 web extra。"""


Builder = Callable[[Settings], AdaptiveAgentService]


def describe_error(exc: Exception) -> str:
    """将边界异常映射到可操作的 UI 提示，省略可能含敏感值的异常消息。"""

    # SQLite 扩展错误码的低八位保留主错误码，用于识别各类只读写入失败。
    if isinstance(exc, sqlite3.OperationalError):
        code = getattr(exc, "sqlite_errorcode", 0)
        if (code & 0xFF) == sqlite3.SQLITE_READONLY:
            return "当前后端无法写入会话数据库，请检查数据库文件和运行环境的写入权限。"
    if isinstance(exc, MilvusConnectionError) or isinstance(exc.__cause__, MilvusConnectionError):
        return "无法连接 Milvus。请启动 Milvus 或检查 MILVUS_URI，然后刷新文档库。"
    prefixes = (
        ((ActiveCollectionError, ExactDenseIndexError), "索引配置错误，请检查当前索引后重试。"),
        (LLMConfigurationError, "LLM 配置错误，请检查服务端模型设置。"),
        (LLMOutputLimitError, "模型服务达到生成长度限制，回答未生成完整。"),
        (LLMRequestError, "LLM 请求失败，请检查模型服务后重试。"),
        (AdaptiveActionError, "Agent 动作校验失败，请重试或调整问题。"),
        (NavigationResultError, "取证工具返回了无效结果，请重试。"),
        (DeadlineExceeded, "本轮问答达到已配置的执行时限。"),
        (AgentPolicyError, "本轮取证达到运行额度。可以在 Agent 设置中调整本轮预算。"),
        (GenerationContractError, "生成格式错误，请重试。"),
        (CitationValidationError, "引用校验失败，请重试。"),
    )
    for error_type, message in prefixes:
        if isinstance(exc, error_type):
            return message
    return f"Agent 处理失败（{type(exc).__name__}），请重试。"


@dataclass(frozen=True)
class WebUIResult:
    """一次提问的页面数据：最终答案、Agent 元数据、本次 RunTrace 与错误提示。"""

    question: str
    answer: RAGAnswer | None = None
    agent: AdaptiveAgentAnswer | None = None
    trace: RunTrace | None = None
    events: tuple[TraceEvent, ...] = ()
    trace_status: str = "not_started"
    error: str | None = None
    elapsed_ms: float = 0.0
    limits: Mapping[str, int | float | bool] = field(default_factory=dict)
    cancelled: bool = False
    snapshot: str | None = None
    resolved_query: str | None = None
    document_id: str | None = None
    # 即使没有可引用答案，已经核对的文档范围仍可用于下一轮指代。
    discussed_documents: tuple[DocumentIdentity, ...] = ()
    rebound_document: tuple[str, DocumentIdentity] | None = None
    rewrite_search_query: str | None = None
    model_selection: dict[str, str | int | None] | None = None
    # 仅供更新会话摘要和验证缓存命中，不发布为网页检索证据。
    question_plan: QuestionPlan | None = None
    intent_key: str | None = None
    # 自动压缩提交后才随本轮结果发布，对话中显示的是历史部分的估算。
    context_compaction: dict[str, int] | None = None
    # 仅独立偏好指令设置该值，普通单轮语言要求不落入会话配置。
    reply_language: ReplyLanguage | None = None


@dataclass(frozen=True)
class RuntimeSnapshot:
    """单次问答或读取固定使用的 Agent、工具和索引版本。"""

    agent: AdaptiveAgentService
    active: IndexPointer | None
    token: str
    wiki_revision: tuple[Path, int] | None = None

    def citation_context(self, source: SourceReference, *, radius: int = 0) -> EvidenceNeighborhood | None:
        """校验引文身份后返回原文与同文档邻块，radius 控制两侧块数。"""

        try:
            neighborhood = self.agent.tools.open(source.chunk_id, before=radius, after=radius)
        except UnknownChunkError:
            return None
        chunk = neighborhood.anchor
        expected = (source.document_id, source.file_name, source.page_start, source.page_end)
        actual = (chunk.document_id, chunk.file_name, chunk.page_start, chunk.page_end)
        return neighborhood if actual == expected else None


class RuntimeServices:
    """首次读取或 active 切换后装配 Agent，单个请求固定使用装配时的快照。"""

    def __init__(
        self,
        settings: Settings,
        *,
        builder: Builder | None = None,
    ) -> None:
        self.settings = settings
        self._builder = builder
        self._snapshot: RuntimeSnapshot | None = None
        self._assistant_client: LLMClient | None = None
        # 并发首次读取或发布后的读取只装配一次。
        self._lock = threading.Lock()

    def assistant_client(self) -> LLMClient | None:
        """默认入口只装配模型客户端，首条消息无需加载索引或词向量模型。"""
        if self._builder is not None:
            # 调用方注入的服务保留自身入口，便于加载隔离的评测装配。
            return None
        with self._lock:
            if self._assistant_client is None:
                from evidenceflow.runtime import build_llm_client

                self._assistant_client = build_llm_client(self.settings)
            return self._assistant_client

    def snapshot(self) -> RuntimeSnapshot:
        """读取已发布指针，候选构建和失败发布不触发重装配。"""

        with self._lock:
            try:
                state = Path(self.settings.index_state_path).read_text(encoding="utf-8")
                active = LifecycleState.model_validate_json(state).active
            except FileNotFoundError:
                active = None
            except (OSError, ValueError) as exc:
                raise ActiveCollectionError("无法读取生命周期状态") from exc
            wiki_revision = None
            if active is not None:
                try:
                    path = published_wiki_path(self.settings.wiki_dir, active.index_signature, active.collection_name)
                    wiki_revision = path, path.stat().st_mtime_ns
                except (OSError, WikiUnavailable):
                    pass
            if self._snapshot is None or self._snapshot.active != active:
                builder = self._builder
                if builder is None:
                    from evidenceflow.runtime import build_agent_service

                    builder = build_agent_service
                # 旧快照由尚在执行的请求持有；空闲时释放缓存引用再加载模型。
                self._snapshot = None
                agent = builder(self.settings)
                identity = getattr(agent.tools, "identity", None)
                signature = identity.index_signature if identity is not None else None
                token = f"{identity.collection_name}:{signature}" if signature is not None else uuid4().hex
                self._snapshot = RuntimeSnapshot(agent, active, token, wiki_revision)
            elif self._snapshot.wiki_revision != wiki_revision:
                from evidenceflow.runtime import _load_agent_wiki

                # 安装轻量导航副本，已在执行的请求继续使用自己的版本和原文工具。
                agent = self._snapshot.agent
                attribute = "navigation" if agent.navigation is not None else "discovery_navigation"
                if navigator := getattr(agent, attribute, None):
                    agent = copy(agent)
                    navigator = copy(navigator)
                    navigator.wiki = _load_agent_wiki(self.settings, agent.tools)
                    setattr(agent, attribute, navigator)
                self._snapshot = replace(self._snapshot, agent=agent, wiki_revision=wiki_revision)
            return self._snapshot

    def get(self) -> AdaptiveAgentService:
        """返回当前版本的 Agent。"""

        return self.snapshot().agent

    def snapshot_token(self) -> str:
        """为对话历史绑定索引版本，无签名的旧索引仅在当前进程内定位。"""
        return self.snapshot().token

    def budget_limits(self) -> dict:
        """读取服务默认预算，无需装配模型。"""

        return AgentPreferences().effective(self.settings)

    def read_citation(self, source: SourceReference) -> str | None:
        """读取当前快照内与引文完整身份匹配的片段正文。"""

        match = self.citation_context(source)
        return match.anchor.content if match is not None else None

    def citation_context(self, source: SourceReference, *, radius: int = 0) -> EvidenceNeighborhood | None:
        """从当前版本校验并读取引用及邻块。"""

        return self.snapshot().citation_context(source, radius=radius)


def _current_document(tools: EvidenceTools, source: DocumentIdentity) -> IndexedDocument | None:
    """历史身份只提供定位线索，优先采用稳定 ID，其次采用当前目录中唯一的文件名。"""
    document_id, file_name = source
    try:
        return tools.document(document_id)
    except UnknownChunkError:
        matches = [doc for doc in tools.list_documents() if doc.file_name == file_name]
        return matches[0] if len(matches) == 1 else None


def _conversation_reference(
    text: str, plan: QuestionPlan, documents: ConversationDocuments, tools: EvidenceTools,
) -> tuple[DocumentIdentity | None, str | None]:
    """从有序身份解析单篇追问，范围已有依据或涉及比较时沿用原规划。"""
    if plan.document_id or any(plan.part_documents):
        return None, None
    ordinals = paper_ordinals(text)
    if ordinals:
        if plan.comparison and tools.mentions_paper_name(text):
            return None, None
        if len(ordinals) == 1 and ordinals[0] <= len(documents["ordered"]):
            return documents["ordered"][ordinals[0] - 1], None
        return None, "请指出要查询的论文名称，或在文档库选择论文。"
    if not is_paper_follow_up(text, plan) or tools.mentions_paper_name(text):
        return None, None
    active = documents["active"]
    if len(active) == 1:
        return active[0], None
    if len(active) > 1 and (refers_to_document(text) or PREVIOUS_TABLE_REF.search(text) is not None):
        return None, "刚才涉及多篇论文。请告诉我你指哪一篇，可以用论文名或序号。"
    return None, None


def _previous_table_caption(snapshot: RuntimeSnapshot, sources: Sequence[SourceReference],
                            document_id: str | None, previous_answer: str) -> tuple[SourceReference, str] | None:
    """寻找当前快照中的唯一表题。旧答表号仅用于从已引用的表体定位邻块。"""
    captions: dict[tuple[str, str], SourceReference] = {}
    numbers = set(NUMBERED_TABLE_REF.findall(previous_answer))
    for source in sources:
        if document_id is not None and source.document_id != document_id:
            continue
        original = snapshot.citation_context(source, radius=1 if len(numbers) == 1 else 0)
        if original is None:
            continue
        if title := TABLE_CAPTION_START.match(original.anchor.content):
            captions.setdefault((source.document_id, title[1]), source)
            continue
        for neighbor in (*original.previous, *original.following):
            title = TABLE_CAPTION_START.match(neighbor.content)
            if title and title[1] in numbers and source.page_start == neighbor.page_start:
                captions.setdefault((source.document_id, title[1]), source.model_copy(update={
                    "chunk_id": neighbor.chunk_id, "page_start": neighbor.page_start, "page_end": neighbor.page_end,
                }))
    if len(captions) == 1:
        ((_, number), source), = captions.items()
        return source, number
    return None


def ask_question(
    services: RuntimeServices, question: str, *, on_event: Callable[[TraceEvent], None] | None = None,
    on_preview: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    document_id: str | None = None,
    recent: Sequence[RememberedTurn] = (),
    conversation_documents: ConversationDocuments | None = None,
    planning_history: str = "",
    clarification_context: str = "",
    force_search: bool = False,
    preferences: AgentPreferences | None = None,
    model_options: TurnModelOptions | None = None,
    reply_language: ReplyLanguage | None = None,
) -> WebUIResult:
    """先处理独立偏好或直答，再用会话文档消解需要证据的追问。"""

    text = question.strip() if isinstance(question, str) else ""
    options = preferences or AgentPreferences()
    limits = options.effective(services.settings)
    model = model_options.model if model_options else services.settings.llm_model
    selection = {"model": model, "effort": model_options.effort} if model_options else None
    if not text:
        return WebUIResult(
            question="",
            trace_status="not_started",
            error="请输入非空问题。",
            limits=limits,
        )

    if document_id is None and text.rstrip("？?。.!！").rstrip().casefold() in _MODEL_QUESTIONS:
        return WebUIResult(
            question=text,
            answer=RAGAnswer(
                query=text, status=AnswerStatus.ANSWERED,
                answer=f"当前工作台配置的问答模型是 {model}。",
                sources=[], retrieved_chunks=[],
            ),
            trace_status="completed",
            limits=limits,
            model_selection=selection,
        )

    recorder = RunTraceRecorder(on_event=on_event, tool_details=True)
    recorder.start_run(text)
    started = time.perf_counter()
    answer: RAGAnswer | None = None
    agent: AdaptiveAgentAnswer | None = None
    error: str | None = None
    stopped = False
    snapshot_token: str | None = None
    request_text = f"{clarification_context}\n用户对澄清问题的回答：{text}" if clarification_context else text
    resolved = request_text
    question_plan = None
    discussed_documents: tuple[DocumentIdentity, ...] = ()
    rebound_document: tuple[str, DocumentIdentity] | None = None
    intent_key = None
    reply = None
    language_update = reply_language_preference(text) if not clarification_context else None
    try:
        run_limits = options.run_limits()
        first_evidence = None
        last_turn = recent[-1] if recent else None
        # 已保存的文献改写续修继续使用原有文本和引用核验入口。
        if language_update is not None:
            if cancelled is not None and cancelled():
                raise RunCancelled()
            confirmation = ("好的，之后我会用中文回答。" if language_update == "Chinese"
                            else "I'll reply in English from now on.")
            reply = AssistantTurn(content=confirmation, calls=0)
        elif continued_rewrite(text, last_turn, same_snapshot=True) is None:
            with trace_scope(recorder), turn_model_options(model_options):
                if (client := services.assistant_client()) is not None:
                    deadline_seconds = limits.get("deadline_seconds")
                    reply = begin_assistant_turn(
                        request_text, client=client, document_id=document_id, history=planning_history,
                        force_search=force_search, call_limit=limits.get("llm_calls"),
                        remaining=lambda: None if deadline_seconds is None else
                            deadline_seconds - (time.perf_counter() - started),
                        cancelled=cancelled, recorder=recorder, reply_language=reply_language,
                    )
                    first_evidence = reply.evidence_call
        if reply is not None and not reply.needs_evidence:
            agent = finish_assistant_turn(text, reply, recorder)
            return WebUIResult(
                question=text, answer=agent.answer, agent=agent, trace=_finish_trace(recorder),
                events=tuple(recorder.events), trace_status="completed", limits=limits, model_selection=selection,
                elapsed_ms=(time.perf_counter() - started) * 1000.0, reply_language=language_update,
            )
        snapshot = services.snapshot()
        service = snapshot.agent
        semantic_planning = isinstance(service, AdaptiveAgentService) and service.interpret_requests
        deadline_seconds = limits.get("deadline_seconds") if semantic_planning else None
        deadline = (service.clock() + deadline_seconds - (time.perf_counter() - started if reply is not None else 0)
                    if deadline_seconds is not None else None)
        snapshot_token = snapshot.token
        # 当前题面明确指向的论文优先，历史身份需由本次索引确认。
        scope_tools = service.tools if isinstance(service.tools, EvidenceTools) else None
        if scope_tools is not None:
            if document_id is None and (prefix := PDF_QUESTION_PREFIX.match(request_text)):
                name = prefix["file"].casefold()
                matches = [doc.document_id for doc in scope_tools.list_documents() if doc.file_name.casefold() == name]
                if len(matches) == 1:
                    document_id, = matches
                    # 用题首文件名绑定范围，文件名前缀不进入向量检索词。
                    resolved = request_text = request_text[prefix.end():] or request_text
            question_plan = scope_tools.plan_query(request_text, document_id=document_id)
        previous = last_turn if last_turn and last_turn["snapshot"] == snapshot.token else None
        sources = [SourceReference.model_validate(item) for item in previous["sources"]] if previous else []
        revision = None
        if question_plan is None or question_plan.rewrite is None:
            revision = continued_rewrite(text, last_turn, same_snapshot=previous is not None)
        old_table = None
        proposed = reply.evidence_call.intent if reply and reply.evidence_call else None
        if (revision is None and scope_tools is not None and question_plan is not None and question_plan.rewrite is None
                and len(proposed.questions if proposed else question_plan.parts) == 1
                and not question_plan.comparison and previous and sources
                and PREVIOUS_TABLE_REF.search(text) and not NUMBERED_TABLE_REF.search(text)
                and not scope_tools.mentions_paper_name(text)):
            old_table = _previous_table_caption(snapshot, sources, question_plan.document_id, previous["answer"])
        clarification = None
        contextual_document = None
        if (old_table is None and revision is None and scope_tools is not None and question_plan is not None
                and question_plan.rewrite is None and (conversation_documents is not None or recent)):
            documents = conversation_documents if conversation_documents is not None else legacy_documents(recent)
            reference, clarification = _conversation_reference(text, question_plan, documents, scope_tools)
            if reference is not None:
                contextual_document = _current_document(scope_tools, reference)
                if contextual_document is not None:
                    resolved = f"关于 {contextual_document.file_name}，{request_text}"
                elif paper_ordinals(text):
                    clarification = "当前文档库无法定位这篇论文。请在文档库重新选择。"
        if old_table is not None:
            source, number = old_table
            fact = f"Table {number}，{request_text}"
            resolved = f"关于 {source.file_name} 的 {fact}"
            # 续问沿用原始要求，首轮模型猜测的倍率或其他表号不进入检索与生成。
            requirements = "\n".join(proposed.requirements) if proposed else ""
            question_plan = replace(question_plan, parts=(fact,), search_query=fact, document_id=source.document_id,
                                    part_documents=(), part_attributions=(), scope_source="conversation",
                                    answer_requirements=requirements, interpretation_calls=reply.calls if reply else 0,
                                    table_followup_anchor=source.chunk_id)
        elif clarification is not None:
            # 候选来自本轮同版本已知的会话论文。选择后沿用聊天续问。
            choices = tuple(ClarificationOption(label=name) for key, name in documents["active"][:4]
                            if 0 < len(name) <= 120 and _current_document(scope_tools, (key, name)) is not None)
            if len({item.label.casefold() for item in choices}) != len(choices) or len(choices) < 2:
                choices = ()
            agent = finish_assistant_turn(text, AssistantTurn(
                content=clarification, clarification=Clarification(question=clarification, options=choices),
                calls=reply.calls if reply else 0,
            ), recorder)
            answer = agent.answer
        elif revision is None and reply is not None and reply.needs_evidence and scope_tools is not None:
            question_plan = plan_assistant_evidence(reply, resolved, tools=scope_tools, document_id=document_id)
        elif revision is None and scope_tools is not None and semantic_planning:
            if cancelled is not None and cancelled():
                raise RunCancelled()
            with trace_scope(recorder), turn_model_options(model_options):
                question_plan = service.plan_request(resolved, document_id=document_id, deadline=deadline,
                                                     history=planning_history, run_limits=run_limits)
        if contextual_document is not None and question_plan is not None:
            current_id = contextual_document.document_id
            # 语义规划若给出了其他题项来源，保留它的多篇检索范围。
            scopes = (question_plan.document_id, *question_plan.part_documents)
            other_scope = any(key is not None and key != current_id for key in scopes)
            if other_scope or (question_plan.comparison and not paper_ordinals(text)):
                resolved = request_text
            else:
                question_plan = replace(question_plan, document_id=current_id, scope_source="conversation")
                if current_id != reference[0]:
                    rebound_document = (reference[0], (current_id, contextual_document.file_name))
        if question_plan is not None:
            document_id = question_plan.document_id
        if revision is not None:
            # 本轮显式选择优先。上一版只作为待编辑文本，所有引文都重新核对。
            if previous is not None and document_id is None:
                document_id = previous["document_id"]
            topic = last_turn["rewrite_search_query"]
            question_plan = QuestionPlan(
                (topic,), topic, document_id=document_id, rewrite=revision,
                answer_requirements=revision.instruction if semantic_planning else None,
                scope_source=("explicit" if question_plan and question_plan.scope_source == "explicit" else
                              "conversation" if document_id is not None else None),
            )
        writing = question_plan is not None and question_plan.rewrite is not None
        if question_plan is not None and reply_language is not None:
            language = f"Default reply language: {reply_language}. Follow any different language requested in this turn."
            requirements = "\n".join(filter(None, (language, question_plan.answer_requirements)))
            rewrite = question_plan.rewrite
            if rewrite is not None:
                rewrite = replace(rewrite, instruction=f"{rewrite.instruction}\n{language}")
            question_plan = replace(question_plan, answer_requirements=requirements, rewrite=rewrite)
        if question_plan is not None and question_plan.answer_requirements is not None:
            # 同一句追问可能指向不同议题，缓存身份还要匹配本轮的语义计划和继承约束。
            identity = (question_plan.parts, question_plan.search_query, question_plan.answer_requirements,
                        question_plan.part_documents, question_plan.comparison)
            if question_plan.table_followup_anchor:
                identity = (*identity, question_plan.table_followup_anchor)
            intent_key = json.dumps(identity, ensure_ascii=False)
        if document_id is not None:
            document = service.tools.document(document_id)
            discussed_documents = ((document.document_id, document.file_name),)
            safe_record(recorder, "agent.scope.selected", document_id=document_id, file_name=document.file_name)
        elif question_plan is not None and scope_tools is not None:
            # 逐题显式指定的论文按题项顺序记录，区别于检索结果的排序。
            selected = (scope_tools.document(key) for key in dict.fromkeys(filter(None, question_plan.part_documents)))
            discussed_documents = tuple((doc.document_id, doc.file_name) for doc in selected)
        # trace_scope 用 ContextVar 绑定当前线程/协程的 recorder；共享组件保持无 recorder 状态，
        # 因此并发请求不会串 trace。
        with trace_scope(recorder), turn_model_options(model_options), answer_preview(on_preview):
            if cancelled is not None and cancelled():
                raise RunCancelled()
            kwargs = {}
            if cancelled is not None:
                kwargs["cancelled"] = cancelled
            if document_id is not None:
                kwargs["document_id"] = document_id
            if question_plan is not None:
                kwargs["question_plan"] = question_plan
            if first_evidence is not None and revision is None:
                kwargs["first_evidence"] = first_evidence
            if deadline is not None:
                remaining = deadline - service.clock()
                if remaining <= 0:
                    raise DeadlineExceeded("adaptive agent deadline exceeded before retrieval")
                run_limits["deadline_seconds"] = remaining
            if run_limits:
                kwargs["run_limits"] = run_limits
            if (answer is None and options.reuse_evidence and not force_search and not writing
                    and not (reply and reply.content)
                    and not (question_plan and question_plan.clarification)):
                for turn in reversed(recent):
                    if (turn["snapshot"], turn["document_id"], turn["settings"]) != (snapshot.token, document_id, limits):
                        continue
                    if turn.get("model_selection") != selection:
                        continue
                    if turn.get("intent_key") != intent_key:
                        continue
                    if normalized_question(turn["resolved_query"]) != normalized_question(resolved):
                        continue
                    refs = [SourceReference.model_validate(item) for item in turn["sources"]]
                    matches = [snapshot.citation_context(source) for source in refs]
                    if matches and all(matches):
                        safe_record(recorder, "run.started")
                        safe_record(recorder, "agent.memory.reused", passages=[passage_identity(match.anchor) for match in matches])
                        safe_record(recorder, "run.completed")
                        # 复用答文必须保留缺项和澄清状态；旧检查点仍表示未做逐项检查。
                        answer = RAGAnswer(query=text, status=AnswerStatus.ANSWERED, answer=turn["answer"],
                                           missing_parts=turn.get("missing_parts"),
                                           unverified_parts=turn.get("unverified_parts", ()),
                                           clarification_required=turn.get("clarification_required", False),
                                           sources=refs, retrieved_chunks=[])
                        break
            # 同篇的普通问答即使没有指代词，也先让现有决策循环判断旧原文是否足够。
            scoped_question = (document_id is not None and question_plan is not None and not writing
                               and not (question_plan.comparison or question_plan.clarification)
                               and len(question_plan.parts) == 1
                               and NUMBERED_TABLE_REF.search(question_plan.parts[0]) is None)
            if (options.reuse_evidence and not force_search and answer is None and previous
                    and not (question_plan and question_plan.table_followup_anchor)
                    and (resolved != text or revision or scoped_question)):
                eligible = [source for source in sources if document_id is None or source.document_id == document_id]
                matches = [snapshot.citation_context(source) for source in eligible[:3]]
                remembered = [match.anchor for match in matches if match is not None]
                if remembered:
                    kwargs["remembered"] = remembered
            if answer is None:
                agent = service.run(resolved, **kwargs)
                answer = agent.answer
        if reply and reply.content and agent is not None:
            agent = combine_assistant_reply(agent, reply.content)
            answer = agent.answer
    except RunCancelled:
        stopped = True
    except UnknownChunkError:
        error = "选中的文档当前不可检索，请返回文档库重新选择。"
    except Exception as exc:  # noqa: BLE001 - 页面需要稳定提示，而不是把 traceback 抛给用户
        error = describe_error(exc)
    if error and reply and reply.content:
        # 原文工具失败时仍保留已经完成的贴文处理，单独报告查证失败。
        answer = RAGAnswer(query=text, status=AnswerStatus.INSUFFICIENT_CONTEXT,
                           answer=f"{reply.content}\n\n论文查证失败。{error}", sources=[], retrieved_chunks=[])
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    trace = _finish_trace(recorder)
    events = tuple(recorder.events)
    if trace is not None:
        trace_status = trace.status
    else:
        trace_status = "failed" if error is not None else "incomplete"
    return WebUIResult(
        question=text,
        answer=answer,
        agent=agent,
        trace=trace,
        events=events,
        trace_status=trace_status,
        error=error,
        elapsed_ms=elapsed_ms,
        limits=limits,
        cancelled=stopped,
        snapshot=snapshot_token,
        resolved_query=resolved,
        document_id=document_id,
        discussed_documents=discussed_documents,
        rebound_document=rebound_document,
        rewrite_search_query=question_plan.search_query if question_plan and question_plan.rewrite else None,
        model_selection=selection,
        question_plan=question_plan,
        intent_key=intent_key,
    )


def _finish_trace(recorder: RunTraceRecorder) -> RunTrace | None:
    """尽力产出 RunTrace；装配失败等中断场景返回 None，页面仍展示已有事件。"""

    try:
        return recorder.finish()
    except ValueError:
        return None


def model_usage(events: Sequence[TraceEvent]) -> dict:
    """汇总逐次请求，证据量是输入的子项。缺少回执的调用单独计数。"""
    keys = ("calls", "input_tokens", "output_tokens", "evidence_tokens", "estimated_calls", "unreported_calls")
    stages = {stage: dict.fromkeys(keys, 0) for stage in ("intent", "decision", "generation")}
    for event in events:
        if event.name != USAGE_EVENT:
            continue
        call = event.payload
        stage = stages[call["stage"]]
        stage["calls"] += 1
        for field in ("input_tokens", "output_tokens", "evidence_tokens"):
            stage[field] += call[field] or 0
        stage["estimated_calls"] += int(call["estimated"])
        stage["unreported_calls"] += int(call["input_tokens"] is None or call["output_tokens"] is None)
    total = {key: sum(stage[key] for stage in stages.values()) for key in keys}
    return {"stages": stages, "total": total}


# ---------- Markdown 渲染 ----------


def _md_cell(value: object) -> str:
    """单元格内容压成单行并转义竖线，避免破坏 Markdown 表格。"""

    return str(value).replace("|", "\\|").replace("\n", " ")


def _number(value: object, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _page_text(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return "-"
    if page_start == page_end:
        return str(page_start)
    return f"{page_start}-{page_end}"


def render_answer(result: WebUIResult) -> str:
    """对话正文只显示可读答案，有拒答或故障时补充对应状态。"""

    if result.error is not None:
        return f"> **处理失败**：{_md_cell(result.error)}"
    if result.answer is None:
        return "_没有可展示的回答。_"
    if result.answer.clarification_required:
        return f"**需要澄清**\n\n{result.answer.answer}"
    if result.answer.unverified_parts:
        return result.answer.answer  # 逐项正文已标记未核验原因，避免统一显示为知识库缺证。
    if result.answer.status is AnswerStatus.INSUFFICIENT_CONTEXT:
        return f"**证据不足，已拒答**\n\n{result.answer.answer}"
    return result.answer.answer


def render_sources(result: WebUIResult) -> str:
    """引用面板：只列回答中真实出现的标签，不把候选或内部 ID 当作引用。"""

    lines = ["### 引用来源", ""]
    if result.answer is None:
        lines.append("没有可用的引用信息。")
        return "\n".join(lines)
    sources = result.answer.sources
    if not sources:
        lines.append("本次回答没有实际引用来源。")
        return "\n".join(lines)
    lines += ["| 标签 | 文件 | 页码 |", "| --- | --- | --- |"]
    for source in sources:
        lines.append(
            f"| {_md_cell(source.source_label)} | {_md_cell(source.file_name)} | "
            f"{_page_text(source.page_start, source.page_end)} |"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class ProgressStep:
    """实时面板中的一步，时长仅在相应公开事件记录了时长时提供。"""

    title: str
    phase: str
    detail: str
    duration_ms: float | None


def evidence_actions(events: Sequence[TraceEvent], *, status: str = "running") -> list[dict]:
    """从工具的公开输入与结果生成时间线，不读取模型的自由文本理由。"""

    rows: list[dict] = []
    searches: dict[int, dict] = {}
    opens: dict[int, dict] = {}
    scope_names: dict[str, str] = {}
    for event in events:
        name, data = event.name, event.payload
        if name == "agent.scope.selected":
            scope_names[data["document_id"]] = data["file_name"]
        elif name == "agent.search.started":
            index = data.get("search_index", 1)
            row = {"kind": "search", "index": index, "query": data.get("query"),
                   "document_id": data.get("document_id"),
                   "file_name": scope_names.get(data.get("document_id")), "phase": "started"}
            if data.get("scope_chunk_id"):
                row["scope_chunk_id"] = data["scope_chunk_id"]
            if data.get("tool"):
                row["tool"] = data["tool"]
            searches[index] = row
            rows.append(row)
        elif name == "retrieval.branch.planned" and searches:
            searches[next(reversed(searches))]["branches"] = data.get("queries", [])
        elif name == "agent.search.completed" and (row := searches.get(data.get("search_index"))):
            row.update(phase="completed", duration_ms=event.duration_ms,
                       hit_count=data.get("hit_count", 0), passages=data.get("passages", []))
        elif name == "agent.open.started":
            row = {"kind": "open", "phase": "started"}
            for locator in ("page", "table_number"):
                if locator in data:
                    row[locator] = data[locator]
            opens[data.get("open_index", 1)] = row
            rows.append(row)
        elif name == "agent.open.completed" and (row := opens.get(data.get("open_index"))):
            row.update(phase="completed", duration_ms=event.duration_ms,
                       anchor=data.get("anchor"), passages=data.get("passages", []))
            if data.get("heading_path"):
                # 章节回读显示实际标题与新增量，原文仍通过同版本块链接查看。
                row.update(heading_path=data["heading_path"], new_count=len(data["new_chunk_ids"]))
        elif name == "agent.navigation.lookup":
            # 元数据定位单独展示，避免被当作正文检索或读取而误报额度。
            rows.append({"kind": "lookup", "phase": "completed", "tool": data["tool"],
                         "reason": data["reason"], "hit_count": data["hit_count"]})
        elif name == "agent.memory.reused":
            rows.append({"kind": "reuse", "phase": "completed", "passages": data.get("passages", [])})
        elif name == "context.completed":
            rows.append({"kind": "context", "phase": "completed", "passages": data.get("entries", []),
                         "tokens": data.get("total_tokens"), "skipped": data.get("skipped_count")})
    if status != "running":
        for row in rows:
            if row["phase"] == "started":
                row["phase"] = "interrupted"
    return rows


def progress_steps(events: Sequence[TraceEvent], *, status: str = "running") -> list[ProgressStep]:
    """由同一轮公开事件生成有序步骤，终态将未完成的步骤标为中断。"""

    steps: dict[tuple[str, int], ProgressStep] = {}
    titles = {
        "agent.search": "定向补搜",
        "agent.intent": "理解问题与回答要求",
        "agent.decision": "判断下一步",
        "agent.assessment": "检查要点覆盖",
        "agent.open": "打开相邻原文",
        "context": "选入回答证据",
        "generation": "生成回答",
        "generation.result_review": "检查结果是否有原文支持",
        "citation_validation": "核对引文",
    }
    indices = {"agent.search": "search_index", "agent.decision": "decision_index", "agent.open": "open_index"}
    latest_decision = None
    for event in events:
        stage, _, phase = event.name.rpartition(".")
        if event.name == "agent.navigation.lookup":
            wiki = event.payload["tool"] == "wiki"
            index = sum(step[0] == event.name for step in steps) + 1
            unit = "篇候选论文" if wiki else "个章节"
            steps[event.name, index] = ProgressStep("Wiki 找论文" if wiki else "定位章节", "completed",
                                                     f"{event.payload['hit_count']} {unit}", event.duration_ms)
            continue
        if event.name == "agent.adaptive.action_rejected" and latest_decision in steps:
            detail = "动作修复失败" if event.payload.get("repair") else "动作需要重试"
            steps[latest_decision] = replace(steps[latest_decision], phase="interrupted", detail=detail)
        if stage not in titles or phase not in {"started", "completed"}:
            continue
        index = event.payload.get(indices.get(stage, ""), 1)
        key = (stage, index)
        title = titles[stage]
        detail = ""
        if stage == "agent.search" and index == 1:
            title = "首轮检索"
        if stage == "agent.decision":
            latest_decision = key
        if "hit_count" in event.payload:
            detail = f"{event.payload['hit_count']} 个片段"
        if stage == "agent.open" and event.payload.get("heading_path"):
            title = "回读章节"
            detail = f"{event.payload['heading_path']} · 新增 {len(event.payload['new_chunk_ids'])} 段"
        if stage == "agent.open" and event.payload.get("page") is not None:
            title = "回读指定原文页"
            detail = f"第 {event.payload['page']} 页" + (f" · {detail}" if detail else "")
        if stage == "agent.open" and event.payload.get("table_number"):
            title = f"回读表 {event.payload['table_number']} 原文"
        if stage == "generation.result_review":
            detail = f"保留 {event.payload['supported']}/{event.payload['proposed']} 条结果"
        if "included_count" in event.payload:
            detail = f"采用 {event.payload['included_count']} 段"
        if stage == "citation_validation":
            detail = f"{event.payload.get('source_count', 0)} 条引文"
        if stage == "agent.assessment":
            covered = event.payload.get("covered_count", 0)
            required = event.payload.get("required_count", 0)
            detail = f"覆盖 {covered}/{required} 个要点"
            index = sum(step[0] == stage for step in steps) + 1
            key = (stage, index)
        steps[key] = ProgressStep(title, phase, detail, event.duration_ms)
    return [
        replace(step, phase="interrupted", detail="中断")
        if status != "running" and step.phase == "started" else step
        for step in steps.values()
    ]


def render_evidence(result: WebUIResult) -> str:
    """用最终结果标明证据去向；候选被检索到并不代表实际用于生成或引用。"""
    if result.agent is None or not result.agent.evidence:
        return ""
    lines = ["| 证据块 | 来源 | 进入上下文 | 被引用 |", "| --- | --- | --- | --- |"]
    for entry in result.agent.evidence:
        origin = {
            "retrieval": f"检索 {entry.search_index}",
            "opened_neighborhood": "相邻原文",
            "opened_section": "章节回读",
            "opened_page": "指定页回读",
            "conversation_memory": "会话原文",
        }[entry.origin]
        lines.append(
            f"| `{_md_cell(entry.chunk_id)}` | {origin} | "
            f"{'是' if entry.in_generation_context else '—'} | {'是' if entry.cited else '—'} |"
        )
    return "\n".join(lines)


def render_trace(result: WebUIResult) -> str:
    """Trace 面板：阶段时间线、候选/重排明细、Agent 动作与预算；不含提示词或私有推理。"""

    events = result.events
    lines = [
        "### 运行 Trace（只读）",
        "",
        "> 仅展示 RunTrace 已记录的事件、计数与分数；不包含提示词、模型原文或私有推理。",
        "",
    ]
    if result.trace is not None:
        lines += [
            f"- Run ID：`{result.trace.run_id}`",
            f"- 状态：{_TRACE_STATUS_LABELS.get(result.trace.status, result.trace.status)}"
            f"（`{result.trace.status}`）",
        ]
    else:
        lines.append(
            f"- 状态：{_TRACE_STATUS_LABELS.get(result.trace_status, result.trace_status)}"
            f"（`{result.trace_status}`）"
        )
    lines += [
        f"- 事件数：{len(events)}",
        f"- 请求耗时：{result.elapsed_ms:.0f} ms",
    ]
    if not events:
        lines += ["", "_本次请求没有产生 trace 事件。_"]
        return "\n".join(lines)

    lines += [
        "",
        "#### 阶段时间线",
        "",
        "| # | 事件 | 相对耗时 (ms) | 时长 (ms) | 摘要 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for event in events:
        duration = "-" if event.duration_ms is None else f"{event.duration_ms:.0f}"
        lines.append(
            f"| {event.seq} | `{event.name}` | {event.elapsed_ms:.0f} | {duration} | "
            f"{_md_cell(_stage_summary(event))} |"
        )
    lines += _candidate_sections(events)
    lines += _agent_section(result)
    return "\n".join(lines)


def _stage_summary(event: TraceEvent) -> str:
    """每个事件压成一行摘要；只读取 §12.5 白名单字段，不推断模型内部过程。"""

    payload = event.payload
    name = event.name
    if name == USAGE_EVENT:
        status = " · 估算" if payload["estimated"] else ""
        return (f"输入 {payload['input_tokens'] if payload['input_tokens'] is not None else '—'} / "
                f"输出 {payload['output_tokens'] if payload['output_tokens'] is not None else '—'} tokens{status}")
    if name == "retrieval.dense.completed":
        return f"Dense 候选 {payload.get('candidate_count', 0)} 条"
    if name == "rerank.completed":
        return (
            f"重排 {payload.get('input_count')} → {payload.get('output_count')}，"
            f"截断 pair {payload.get('truncated_pair_count')}"
        )
    if name == "retrieval.branch.planned":
        return (
            f"子句 {payload.get('clause_count')} 个，BM25 子句 "
            f"{payload.get('bm25_clause_count')} 个，原查询深度 {payload.get('original_depth')}"
        )
    if name == "retrieval.branch.completed":
        return (
            f"重排 pair {payload.get('pair_count')}，输出 {payload.get('output_count')}，"
            f"分支 {len(payload.get('branches', []))} 个"
        )
    if name == "context.completed":
        return (
            f"纳入 {payload.get('included_count')} / 跳过 {payload.get('skipped_count')}，"
            f"tokens {payload.get('total_tokens')}"
        )
    if name == "generation.completed":
        repaired = "是" if payload.get("repair_attempted") else "否"
        return (
            f"status={payload.get('status')}，调用 LLM="
            f"{'是' if payload.get('llm_called') else '否'}，格式修复={repaired}"
        )
    if name == "generation.result_review.completed":
        return f"{payload['proposed']} 条候选，{payload['checked']} 条摘录有效，{payload['supported']} 条通过审查"
    if name == "citation_validation.completed":
        return (
            f"有效标签 {payload.get('valid_labels')}，无效 {payload.get('invalid_labels')}，"
            f"来源 {payload.get('source_count')}"
        )
    if name == "run.failed":
        return f"error_type={payload.get('error_type')}，stage={payload.get('stage')}"
    if name == "agent.adaptive.terminated":
        return (
            f"reason={payload.get('reason')}，support={payload.get('support')}，"
            f"searches={payload.get('searches')}，opens={payload.get('opens')}，"
            f"llm_calls={payload.get('llm_calls')}，rerank_pairs={payload.get('rerank_pairs')}"
        )
    if name == "agent.adaptive.action_rejected":
        return f"code={payload.get('code')}"
    if name == "agent.initial_tool.routed":
        reasons = {
            "model_selected": "沿用模型首选",
            "multipart_search": "多题合并取证",
            "planned_search": "沿用已确定的范围和检索计划",
            "fixed_rag_search": "先执行固定 RAG 检索",
            "numbered_table": "优先回读明确表号",
            "reference_page": "直接回读指定页",
            "verified_conversation_evidence": "复用已核对的会话原文",
            "tool_unavailable_in_scope": "工具在当前范围不可用，交由后续导航",
            "deferred_to_navigation": "交由后续导航选择",
            "unresolved_source": "论文范围未确定",
            "tool_budget": "工具额度不足",
        }
        return (f"首选 {payload['requested']}，执行 {payload['executed'] or '—'}，"
                f"{reasons.get(payload['reason'], payload['reason'])}")
    if name == "agent.search.started":
        return f"search_index={payload.get('search_index')}"
    # 兜底只显示标量字段，列表/字典折叠成计数，避免把大对象塞进表格。
    parts = []
    for key, value in payload.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            parts.append(f"{key}={value}")
        elif isinstance(value, (list, tuple, dict)):
            parts.append(f"{key}[{len(value)}]")
    return "，".join(parts) if parts else "-"


def _candidate_sections(events: Sequence[TraceEvent]) -> list[str]:
    """按检索顺序展示每轮候选和重排，子句计划与同轮结果一起显示。"""

    lines: list[str] = []
    dense = planned = None
    search = 0
    for event in events:
        if event.name in {"retrieval.dense.started", "retrieval.branch.planned"}:
            search += 1
            lines += ["", f"#### 第 {search} 轮检索"]
        if event.name == "retrieval.dense.completed":
            dense = event
        elif event.name == "rerank.completed":
            lines += _dense_details(dense, event)
            dense = None
        elif event.name == "retrieval.branch.planned":
            planned = event
        elif event.name == "retrieval.branch.completed":
            lines += _branch_details(planned, event)
            planned = None
    # 失败可能发生在候选召回或分支计划之后，仍展示已经记录的部分。
    if dense is not None:
        lines += _dense_details(dense, None)
    if planned is not None:
        lines += _branch_details(planned, None)
    return lines


def _dense_details(dense: TraceEvent | None, rerank: TraceEvent | None) -> list[str]:
    """展示一轮全局 Dense 与重排结果。"""

    lines: list[str] = []
    if dense is not None:
        lines += [
            "",
            "##### Dense 候选（Top-K）",
            "",
            "| 名次 | chunk_id | 相似度 |",
            "| --- | --- | --- |",
        ]
        for item in dense.payload.get("candidates", []):
            lines.append(
                f"| {item.get('rank')} | `{_md_cell(item.get('chunk_id'))}` | "
                f"{_number(item.get('similarity_score'))} |"
            )

    if rerank is not None:
        lines += [
            "",
            "##### 重排结果",
            "",
            "| 名次 | chunk_id | 候选名次 | 重排分 |",
            "| --- | --- | --- | --- |",
        ]
        for item in rerank.payload.get("results", []):
            lines.append(
                f"| {item.get('rank')} | `{_md_cell(item.get('chunk_id'))}` | "
                f"{item.get('candidate_rank')} | {_number(item.get('reranker_score'))} |"
            )

    return lines


def _branch_details(planned: TraceEvent | None, completed: TraceEvent | None) -> list[str]:
    """展示一轮子句分支的召回配置和合并后的候选。"""

    lines: list[str] = []
    if planned is not None or completed is not None:
        lines += ["", "##### 子句分支检索", ""]
        if planned is not None:
            lines.append(
                f"- 子句 {planned.payload.get('clause_count')} 个，BM25 子句 "
                f"{planned.payload.get('bm25_clause_count')} 个，原查询深度 "
                f"{planned.payload.get('original_depth')}"
            )
        if completed is not None:
            lines += [
                f"- 重排 pair {completed.payload.get('pair_count')}，输出 "
                f"{completed.payload.get('output_count')}",
                "",
                "| 分支 | 类型 | Dense 候选 | BM25 候选 |",
                "| --- | --- | --- | --- |",
            ]
            for branch in completed.payload.get("branches", []):
                lines.append(
                    f"| {branch.get('branch')} | {branch.get('kind')} | "
                    f"{branch.get('dense_count')} | {branch.get('bm25_count')} |"
                )
            lines += [
                "",
                "| 名次 | chunk_id | 分支 | 候选名次 | 重排分 |",
                "| --- | --- | --- | --- | --- |",
            ]
            for item in completed.payload.get("results", []):
                # 词项候选显示实际 BM25 名次，Dense 名次由相应向量查询提供。
                lexical_rank = item.get("lexical_rank")
                candidate = f"BM25 {lexical_rank}" if lexical_rank is not None else item.get("candidate_rank")
                lines.append(
                    f"| {item.get('rank')} | `{_md_cell(item.get('chunk_id'))}` | "
                    f"{item.get('branch')} | {candidate} | "
                    f"{_number(item.get('reranker_score'))} |"
                )
    return lines


def _budget_parts(result: WebUIResult) -> list[str]:
    agent = result.agent
    if agent is None:
        return []
    used = [
        ("llm_calls", agent.llm_calls),
        ("decisions", sum(event.name == "agent.decision.started" for event in result.events)),
        ("rerank_pairs", agent.rerank_pairs),
        ("searches", agent.searches),
        ("opens", agent.opens),
    ]
    parts = []
    for key, value in used:
        label = _BUDGET_LABELS.get(key, key)
        cap = result.limits.get(key)
        parts.append(f"{label} {value}/{cap}" if cap is not None else f"{label} {value}")
    return parts


def _agent_section(result: WebUIResult) -> list[str]:
    """按执行顺序显示工具动作，并标出预算用量与终止原因。"""

    agent = result.agent
    if agent is None:
        return []
    lines = ["", "#### Agent 动作、预算与终止", ""]
    if agent.actions:
        lines.append("- 动作序列：" + " → ".join(f"`{action}`" for action in agent.actions))
    budget = _budget_parts(result)
    if budget:
        lines.append("- 预算使用：" + "，".join(budget))
    termination = agent.termination_reason
    lines.append(f"- 终止原因：{_TERMINATION_LABELS.get(termination, termination)}（`{termination}`）")
    return lines
