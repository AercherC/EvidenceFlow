"""按工作台会话持久化有界的问答状态，证据原文按快照重新读取。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from evidenceflow.agent.intent import intent_context_limits, intent_history_budget
from evidenceflow.config import DEFAULT_WEBUI_INTENT_CONTEXT_WINDOW_TOKENS
from evidenceflow.domain.generation import AnswerStatus
from evidenceflow.domain.question import QuestionPlan, RewriteRequest, refers_to_document
from evidenceflow.domain.table import PREVIOUS_TABLE_REF
from evidenceflow.llm.usage import estimate_text_tokens

if TYPE_CHECKING:
    from langgraph.checkpoint.sqlite import SqliteSaver

    from evidenceflow.webui.history import LegacyTurn
    from evidenceflow.webui.service import WebUIResult


class RememberedTurn(TypedDict):
    """保留引文身份、文档范围和回答状态；新增状态字段可缺省以兼容旧检查点。"""

    turn_id: str
    question: str
    resolved_query: str
    answer: str
    missing_parts: NotRequired[tuple[int, ...] | None]
    unverified_parts: NotRequired[tuple[int, ...]]
    clarification_required: NotRequired[bool]
    # 续写仍使用首次改写的主题检索；旧检查点没有选做标记。
    rewrite_search_query: NotRequired[str]
    model_selection: NotRequired[dict[str, str | int | None]]
    intent_key: NotRequired[str]
    snapshot: str
    document_id: str | None
    sources: list[dict]
    settings: dict


DocumentIdentity = tuple[str, str]  # 当前目录可核对的文档 ID 和文件名。
ReplyLanguage = Literal["Chinese", "English"]


class ConversationDocuments(TypedDict):
    """用文档身份压缩会话范围，序号随首次讨论的顺序固定。"""

    ordered: tuple[DocumentIdentity, ...]
    active: tuple[DocumentIdentity, ...]


class _DialogueBrief(TypedDict):
    """移出近期窗口后保留的问题、约束和未完成状态。"""

    turn_id: str
    question: str
    constraints: str
    papers: str
    unresolved: bool


class _DialogueTurn(TypedDict):
    """近期问答原样保存，预备摘要来自该轮已经执行的计划。"""

    user: str
    assistant: str
    brief: _DialogueBrief


class _DialogueState(TypedDict):
    """供意图规划使用的对话记录，与可引用的证据缓存各自更新。"""

    older: list[_DialogueBrief]
    recent: list[_DialogueTurn]


class _ThreadState(TypedDict, total=False):
    """仅保存有界的会话状态，原文、模型和运行句柄均留在请求内。"""

    turn_id: str
    recent: list[RememberedTurn]
    documents: ConversationDocuments
    dialogue: _DialogueState
    reply_language: ReplyLanguage


# 答案缓存保留少量已验证轮次，对话原文保留到规划请求达到长度阈值。
_EVIDENCE_CACHE_TURNS = 4


_FOLLOW_UP = re.compile(
    r"^(?:那(?:么|它|篇|个|这个|该)|那[，, ]|它|该(?:文|模型|方法|模块)|这(?:篇|个|种)|"
    r"其(?:损失|方法|训练|结构|性能|结果)|(?:还能|再|继续)(?:解释|总结|说明|补充)|"
    r"那[^。？！?!\n]+呢[。？！?!]*$|"
    r"what about\b|and (?:its|their)\b|how does it\b|what (?:does|is) it\b|its\b)",
    re.IGNORECASE,
)
_REWRITE_FOLLOW_UP = re.compile(
    r"^(?:把|将)?(?:上一版|上一段|上面这段)|^(?:再|请再)(?:改|润色|简洁|精炼|简短|学术|正式|压缩|缩短)|"
    r"^(?:make (?:it|the previous (?:version|paragraph))|shorten it|revise (?:it|the previous\b))", re.I,
)
_ORDINAL_PAPER = re.compile(
    r"第([一二三四五六七八九十]|[1-9][0-9]{0,2})\s*篇|\b(first|second|third)\s+paper\b", re.I,
)
_ORDINALS = {value: index for index, value in enumerate("一二三四五六七八九十", 1)} | {
    "first": 1, "second": 2, "third": 3,
}
_LANGUAGE_PREFERENCE = re.compile(
    r"(?:请\s*)?(?:从现在开始|从今以后|接下来|之后|后续|以后|今后)\s*(?:请\s*)?(?:都|只|一直|统一)?\s*"
    r"(?:用|使用)\s*(?P<language>中文|汉语|英文|英语)(?:来)?(?:回答|回复|作答|交流)(?:我)?[。！!.]?"
)
_ENGLISH_LANGUAGE_PREFERENCE = re.compile(
    r"(?:please\s+)?(?:always\s+)?(?:reply|answer|respond)\s+in\s+(Chinese|English)\s+(?:from now on|going forward)[.!]?",
    re.I,
)


def reply_language_preference(query: str) -> ReplyLanguage | None:
    """只认独立的持久语言指令；混合任务和单轮语言要求仍交给模型。"""
    if match := _LANGUAGE_PREFERENCE.fullmatch(query.strip()):
        return "Chinese" if match["language"] in {"中文", "汉语"} else "English"
    if match := _ENGLISH_LANGUAGE_PREFERENCE.fullmatch(query.strip()):
        return "Chinese" if match[1].lower() == "chinese" else "English"
    return None


def continued_rewrite(query: str, turn: RememberedTurn | None, *, same_snapshot: bool) -> RewriteRequest | None:
    """上一版只作为写作材料，清除旧编号；快照变动时请用户提交当前要改的材料。"""
    if not turn or not turn.get("rewrite_search_query") or not _REWRITE_FOLLOW_UP.match(query):
        return None
    draft = re.sub(r"[ \t]*\[S[1-9]\d*\]", "", turn["answer"]) if same_snapshot else ""
    return RewriteRequest(query, draft.strip())


def normalized_question(text: str) -> str:
    """去掉句尾标点和空白差异，保留词语、数字和技术标识本身。"""

    return " ".join(text.strip().rstrip("。？！?!.").strip().casefold().split())


def paper_ordinals(query: str) -> tuple[int, ...]:
    """提取已讨论论文的明确序号，同时保留多篇问法的歧义。"""
    names = ((match[1] or match[2]).lower() for match in _ORDINAL_PAPER.finditer(query))
    ordinals = (int(name) if name.isdigit() else _ORDINALS[name] for name in names)
    return tuple(dict.fromkeys(ordinals))


def is_paper_follow_up(query: str, plan: QuestionPlan) -> bool:
    """识别使用上一话题的追问，避免用单篇范围覆盖独立子题或比较。"""
    if plan.comparison:
        return False
    return (refers_to_document(query) or PREVIOUS_TABLE_REF.search(query) is not None
            or (len(plan.parts) == 1 and bool(_FOLLOW_UP.match(query))))


def legacy_documents(recent: Sequence[RememberedTurn]) -> ConversationDocuments:
    """升级前的检查点用仍保留的引文恢复论文顺序和最近话题。"""
    ordered: dict[str, str] = {}
    active: dict[str, str] = {}
    for turn in recent:
        active = {source["document_id"]: source["file_name"] for source in turn["sources"]}
        ordered.update(active)
    return {"ordered": tuple(ordered.items()), "active": tuple(active.items())}


def _compact_text(text: str, limit: int) -> str:
    """压缩规划字段的空白，并让过长字段的开头和末尾要求都可见。"""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    half = (limit - 1) // 2
    return f"{text[:half]}…{text[-half:]}"


def _legacy_dialogue(recent: list[RememberedTurn]) -> _DialogueState:
    """旧检查点没有意图摘要，用仍可读取的原问、已解析问题和引文定位。"""
    turns: list[_DialogueTurn] = []
    for turn in recent:
        papers = "、".join(dict.fromkeys(source["file_name"] for source in turn["sources"]))
        turns.append({"user": turn["question"], "assistant": turn["answer"], "brief": {
            "turn_id": turn["turn_id"], "question": _compact_text(turn["resolved_query"], 520),
            "constraints": "", "papers": _compact_text(papers, 260),
            "unresolved": bool(turn.get("clarification_required") or turn.get("missing_parts") or turn.get("unverified_parts")),
        }})
    return {"older": [], "recent": turns}


def _json(value: object) -> str:
    """用同一种紧凑序列化计算输入长度和渲染规划背景。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _brief_payload(brief: _DialogueBrief) -> dict:
    """规划只读摘要内容，会话重试用的 ID 留在检查点。"""
    return {key: value for key, value in brief.items() if key != "turn_id"}


def _pair_payload(turn: _DialogueTurn) -> dict[str, str]:
    """发送完整问答，避免按字符截断近期消息。"""
    return {"user": turn["user"], "assistant": turn["assistant"]}


def _history_payload(dialogue: _DialogueState) -> dict[str, list[dict]]:
    """上下文面板和意图规划使用同一组历史字段。"""
    return {"older_dialogue_summary": [_brief_payload(brief) for brief in dialogue["older"]],
            "recent_dialogue": [_pair_payload(turn) for turn in dialogue["recent"]]}


def _planning_history(dialogue: _DialogueState) -> str:
    """仅渲染会话摘要和未压缩问答，检索证据沿用原文装包。"""
    return _json(_history_payload(dialogue)) if dialogue["older"] or dialogue["recent"] else ""


def _fit_suffix(costs: list[int], budget: int) -> int:
    """从最新条目向前计算分界点，旧条目无法装入时保留连续后缀。"""
    index = len(costs)
    for cost in reversed(costs):
        if cost > budget:
            break
        budget -= cost
        index -= 1
    return index


def _compact_dialogue(dialogue: _DialogueState, target: int, *, manual_recent_target: int | None = None) -> _DialogueState:
    """按 token 预算选择近期完整轮次，并将分界点以前的轮次合并到摘要。"""
    recent = dialogue["recent"]
    remaining = max(0, target - estimate_text_tokens('{"older_dialogue_summary":[],"recent_dialogue":[]}'))
    pair_costs = [estimate_text_tokens(_json(_pair_payload(turn))) + 1 for turn in recent]
    keep_budget = remaining // 2
    if manual_recent_target is not None and pair_costs:
        # 手动压缩允许提前收起较早轮次，大窗口也可压缩中等长度历史。
        keep_budget = min(keep_budget, max(manual_recent_target, pair_costs[-1]))
    split = _fit_suffix(pair_costs, keep_budget)
    older = dialogue["older"] + [turn["brief"] for turn in recent[:split]]
    brief_costs = [estimate_text_tokens(_json(_brief_payload(brief))) + 1 for brief in older]
    cutoff = _fit_suffix(brief_costs, remaining - sum(pair_costs[split:]))
    return {"older": older[cutoff:], "recent": recent[split:]}


def _dialogue_turn(turn_id: str, result: WebUIResult) -> _DialogueTurn:
    """摘取既有规划的待查问题和用户约束，旧轮摘要不保存助手给出的事实答案。"""
    plan, answer = result.question_plan, result.answer
    question = " ".join(plan.parts) if plan and plan.parts else result.resolved_query or result.question
    papers = [name for _, name in result.discussed_documents]
    if not papers and answer:
        papers = list(dict.fromkeys(source.file_name for source in answer.sources))
    return {"user": result.question, "assistant": answer.answer if answer else "", "brief": {
        "turn_id": turn_id, "question": _compact_text(question, 520),
        "constraints": _compact_text((plan.answer_requirements or "") if plan else "", 420),
        "papers": _compact_text("、".join(papers), 260),
        "unresolved": (answer is None or answer.status != AnswerStatus.ANSWERED
                       or bool(answer.clarification_required or answer.missing_parts or answer.unverified_parts)),
    }}


class ConversationMemory:
    """各问答线程共用一个进程内 SQLite 检查点连接。"""

    def __init__(self, path: Path, *, context_window: int = DEFAULT_WEBUI_INTENT_CONTEXT_WINDOW_TOKENS) -> None:
        self.path = path
        self._context_window = context_window
        self._lock = Lock()
        self._connections = ExitStack()
        self._saver: SqliteSaver | None = None

    def _checkpointer(self) -> SqliteSaver:
        """按需打开连接，由同一个 saver 的锁串行化建表和短事务。"""
        with self._lock:
            if self._saver is None:
                from langgraph.checkpoint.sqlite import SqliteSaver

                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._saver = self._connections.enter_context(SqliteSaver.from_conn_string(str(self.path)))
            return self._saver

    def close(self) -> None:
        """执行池排空后关闭 SQLite 连接。"""
        self._connections.close()
        self._saver = None

    def run(
        self, thread_id: str, turn_id: str,
        execute: Callable[[list[RememberedTurn], ConversationDocuments, str, ReplyLanguage | None], WebUIResult],
        *, query: str = "",
    ) -> WebUIResult:
        """写入对话窗口和旧轮摘要，并按引文状态更新现有证据缓存。"""

        result: WebUIResult | None = None

        def answer_node(state: _ThreadState) -> _ThreadState:
            """缺少证据时仍可记住已选论文，最近四份可复用答案独立更新。"""
            nonlocal result
            recent = state.get("recent", [])
            documents = state.get("documents") or legacy_documents(recent)
            dialogue = state.get("dialogue") or _legacy_dialogue(recent)
            # 界面重试沿用同一轮 ID，避免旧答复又作为本轮规划的历史指令。
            dialogue = {
                "older": [brief for brief in dialogue["older"] if brief["turn_id"] != turn_id],
                "recent": [turn for turn in dialogue["recent"] if turn["brief"]["turn_id"] != turn_id],
            }
            history = _planning_history(dialogue)
            tokens_before = estimate_text_tokens(history)
            compaction = None
            available = intent_history_budget(query, self._context_window)
            if available == 0:
                # 本轮输入已用完规划预算时省略历史，留待之后仍能使用。
                history = ""
            elif tokens_before > available:
                # 压缩到比触发线低的目标，为后续轮次留空间。
                dialogue = _compact_dialogue(dialogue, available // 2)
                history = _planning_history(dialogue)
                compaction = {"tokens_before": tokens_before, "tokens_after": estimate_text_tokens(history)}
            result = execute(recent, documents, history, state.get("reply_language"))
            if result.error is not None or result.cancelled:
                return {}
            if compaction is not None:
                result = replace(result, context_compaction=compaction)
            answer = result.answer
            update: _ThreadState = {"dialogue": {
                "older": dialogue["older"],
                "recent": [*dialogue["recent"], _dialogue_turn(turn_id, result)],
            }}
            if result.reply_language is not None:
                update["reply_language"] = result.reply_language
            selected = result.discussed_documents
            if not selected and answer is not None:
                selected = tuple({source.document_id: source.file_name for source in answer.sources}.items())
            if selected:
                ordered = dict(documents["ordered"])
                if result.rebound_document is not None:
                    # 索引换版导致 ID 变化时更新原位置，保持“第几篇”的含义。
                    old_id, current = result.rebound_document
                    ordered = dict(current if doc_id == old_id else (doc_id, name) for doc_id, name in ordered.items())
                ordered.update(selected)
                update["documents"] = {"ordered": tuple(ordered.items()), "active": selected}
            if answer is None or answer.status != AnswerStatus.ANSWERED or not answer.sources or not result.snapshot:
                return update
            item: RememberedTurn = {
                "turn_id": turn_id,
                "question": result.question,
                "resolved_query": result.resolved_query or result.question,
                "answer": answer.answer,
                "missing_parts": answer.missing_parts,
                "unverified_parts": answer.unverified_parts,
                "clarification_required": answer.clarification_required,
                "snapshot": result.snapshot,
                "document_id": result.document_id,
                "sources": [source.model_dump(mode="json") for source in answer.sources],
                "settings": dict(result.limits),
            }
            if result.rewrite_search_query:
                item["rewrite_search_query"] = result.rewrite_search_query
            if result.model_selection:
                item["model_selection"] = result.model_selection
            if result.intent_key is not None:
                item["intent_key"] = result.intent_key
            update["recent"] = [*(turn for turn in recent if turn["turn_id"] != turn_id), item][-_EVIDENCE_CACHE_TURNS:]
            return update

        self._update(thread_id, answer_node, turn_id=turn_id)
        assert result is not None
        return result

    def compact(self, thread_id: str) -> dict[str, int | bool]:
        """手动使用同一分界规则压缩会话，返回前后的历史 token 估算。"""
        report = {"compacted": False, "tokens_before": 0, "tokens_after": 0}

        def compact_node(state: _ThreadState) -> _ThreadState:
            """只更新模型可见的历史，原问答界面和证据缓存各自保持原有状态。"""
            dialogue = state.get("dialogue") or _legacy_dialogue(state.get("recent", []))
            before = estimate_text_tokens(_planning_history(dialogue))
            report.update(tokens_before=before, tokens_after=before)
            available = intent_history_budget("", self._context_window)
            if before <= available and len(dialogue["recent"]) < 2:
                return {}
            compacted = _compact_dialogue(dialogue, available // 2, manual_recent_target=before // 2)
            after = estimate_text_tokens(_planning_history(compacted))
            if after >= before:
                return {}
            report.update(compacted=True, tokens_after=after)
            return {"dialogue": compacted}

        self._update(thread_id, compact_node)
        return report

    def context_usage(self, thread_id: str, draft: str) -> dict[str, int]:
        """只读取已提交的会话状态，估算输入框草稿对应的下一次规划请求。"""
        state = {}
        if self._saver is not None or self.path.is_file():
            checkpoint = self._checkpointer().get({"configurable": {"thread_id": thread_id}})
            if checkpoint is not None:
                state = checkpoint["channel_values"]
        dialogue = state.get("dialogue") or _legacy_dialogue(state.get("recent", []))
        payload = _history_payload(dialogue)
        history_tokens = estimate_text_tokens(_json(payload)) if any(payload.values()) else 0
        summary_tokens = estimate_text_tokens(_json(payload["older_dialogue_summary"])) if dialogue["older"] else 0
        recent_tokens = estimate_text_tokens(_json(payload["recent_dialogue"])) if dialogue["recent"] else 0
        draft_tokens = estimate_text_tokens(draft.strip())
        limits = intent_context_limits(self._context_window)
        return limits | {
            "used_tokens": limits["prompt_tokens"] + history_tokens + draft_tokens,
            "history_format_tokens": history_tokens - summary_tokens - recent_tokens,
            "summary_tokens": summary_tokens,
            "recent_tokens": recent_tokens,
            "draft_tokens": draft_tokens,
            "summarized_turns": len(dialogue["older"]),
            "recent_turns": len(dialogue["recent"]),
        }

    def _update(self, thread_id: str, node: Callable[[_ThreadState], _ThreadState], *, turn_id: str = "") -> None:
        """在同一个检查点图上提交问答或压缩，保留原有节点身份。"""
        from langgraph.graph import END, START, StateGraph
        from langsmith import tracing_context

        # 本地会话仅写入本机检查点，不继承机器上其他项目的 LangSmith 采集设置。
        with tracing_context(enabled=False):
            builder = StateGraph(_ThreadState)
            builder.add_node("answer", node)
            builder.add_edge(START, "answer")
            builder.add_edge("answer", END)
            builder.compile(checkpointer=self._checkpointer()).invoke(
                {"turn_id": turn_id}, {"configurable": {"thread_id": thread_id}},
            )

    def recover_history(self) -> list[LegacyTurn]:
        """从旧检查点恢复原问答和仍在库内的引文，摘要本身不能作为答文回放。"""
        if not self.path.is_file():
            return []
        turns: dict[tuple[str, str], LegacyTurn] = {}
        cited: set[tuple[str, str]] = set()
        for saved in self._checkpointer().list(None):
            config = saved.config["configurable"]
            thread_id = config["thread_id"]
            if config.get("checkpoint_ns"):
                continue
            state = saved.checkpoint["channel_values"]
            updated = int(datetime.fromisoformat(saved.checkpoint["ts"]).timestamp() * 1000)
            evidence = {turn["turn_id"]: turn for turn in state.get("recent", [])}
            dialogue = state.get("dialogue") or _legacy_dialogue(state.get("recent", []))
            for entry in dialogue["recent"]:
                turn_id = entry["brief"]["turn_id"]
                key = (thread_id, turn_id)
                original = evidence.get(turn_id)
                if key in turns and (key in cited or original is None):
                    # 同一轮会出现在后续检查点。保留原出现顺序和最新可读的答文。
                    turns[key] = (*turns[key][:-1], updated)
                    continue
                result = {
                    "status": "insufficient_context" if entry["brief"]["unresolved"] else "answered",
                    "answer": entry["assistant"], "sources": original["sources"] if original else [],
                    "snapshot": original["snapshot"] if original else None, "steps": [], "evidence_actions": [],
                    "clarification_required": original.get("clarification_required", False) if original else False,
                }
                turns[key] = (thread_id, turn_id, entry["user"], original["document_id"] if original else None,
                              _json(result), updated)
                if original is not None:
                    cited.add(key)
        return sorted(turns.values(), key=lambda turn: turn[-1])
