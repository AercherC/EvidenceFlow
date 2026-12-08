"""按工作台会话持久化有界的问答状态，证据原文按快照重新读取。"""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, NotRequired, TypedDict

from evidenceflow.domain.answer import SourceReference
from evidenceflow.domain.generation import AnswerStatus
from evidenceflow.domain.question import QuestionPlan, RewriteRequest, plan_question, refers_to_document

if TYPE_CHECKING:
    from langgraph.checkpoint.sqlite import SqliteSaver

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
    snapshot: str
    document_id: str | None
    sources: list[dict]
    settings: dict


class _ThreadState(TypedDict, total=False):
    """仅保存有界的会话状态，原文、模型和运行句柄均留在请求内。"""

    turn_id: str
    recent: list[RememberedTurn]


_FOLLOW_UP = re.compile(
    r"^(?:那(?:么|它|篇|个|这个|该)|那[，, ]|它|该(?:文|模型|方法|模块)|这(?:篇|个|种)|"
    r"其(?:损失|方法|训练|结构|性能|结果)|(?:还能|再|继续)(?:解释|总结|说明|补充)|"
    r"what about\b|and (?:its|their)\b|how does it\b|what (?:does|is) it\b|its\b)",
    re.IGNORECASE,
)
_REWRITE_FOLLOW_UP = re.compile(
    r"^(?:把|将)?(?:上一版|上一段|上面这段)|^(?:再|请再)(?:改|润色|简洁|精炼|简短|学术|正式|压缩|缩短)|"
    r"^(?:make (?:it|the previous (?:version|paragraph))|shorten it|revise (?:it|the previous\b))", re.I,
)


def continued_rewrite(query: str, turn: RememberedTurn | None, *, same_snapshot: bool) -> RewriteRequest | None:
    """上一版只作为写作材料，清除旧编号；快照变动时请用户提交当前要改的材料。"""
    if not turn or not turn.get("rewrite_search_query") or not _REWRITE_FOLLOW_UP.match(query):
        return None
    draft = re.sub(r"[ \t]*\[S[1-9]\d*\]", "", turn["answer"]) if same_snapshot else ""
    return RewriteRequest(query, draft.strip())


def normalized_question(text: str) -> str:
    """去掉句尾标点和空白差异，保留词语、数字和技术标识本身。"""

    return " ".join(text.strip().rstrip("。？！?!.").strip().casefold().split())


def follow_up_query(query: str, sources: list[SourceReference], *, plan: QuestionPlan | None = None) -> str:
    """仅用唯一已引用文档消解追问，并沿用本轮的题项与比较判断。"""

    if len({source.document_id for source in sources}) != 1:
        return query
    reference = refers_to_document(query)
    if not (_FOLLOW_UP.match(query) or reference):
        return query
    # 独立的多个子题和比较题应自行确定论文范围，避免继承上一题的单篇文档。
    plan = plan if plan is not None else plan_question(query)
    if plan.comparison or (not reference and len(plan.parts) > 1):
        return query
    return f"关于 {sources[0].file_name}，{query}"


class ConversationMemory:
    """各问答线程共用一个进程内 SQLite 检查点连接。"""

    def __init__(self, path: Path) -> None:
        self.path = path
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
        self, thread_id: str, turn_id: str, execute: Callable[[list[RememberedTurn]], WebUIResult],
    ) -> WebUIResult:
        """仅在回答有已校验引文时写入记忆，失败和取消保留原会话状态。"""

        from langgraph.graph import END, START, StateGraph
        from langsmith import tracing_context

        result: WebUIResult | None = None

        def answer_node(state: _ThreadState) -> _ThreadState:
            """把历史交给本轮问答。成功后更新最近四轮，不保存检索正文。"""
            nonlocal result
            recent = state.get("recent", [])
            result = execute(recent)
            answer = result.answer
            if answer is None or answer.status != AnswerStatus.ANSWERED or not answer.sources or not result.snapshot:
                return {}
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
            return {"recent": [*(turn for turn in recent if turn["turn_id"] != turn_id), item][-4:]}

        # 本地会话仅写入本机检查点，不继承机器上其他项目的 LangSmith 采集设置。
        with tracing_context(enabled=False):
            builder = StateGraph(_ThreadState)
            builder.add_node("answer", answer_node)
            builder.add_edge(START, "answer")
            builder.add_edge("answer", END)
            builder.compile(checkpointer=self._checkpointer()).invoke(
                {"turn_id": turn_id}, {"configurable": {"thread_id": thread_id}},
            )
        assert result is not None
        return result

    def delete(self, thread_id: str) -> None:
        """删除工作台对话时，清除它的全部追问检查点。"""

        if self.path.is_file():
            self._checkpointer().delete_thread(thread_id)
