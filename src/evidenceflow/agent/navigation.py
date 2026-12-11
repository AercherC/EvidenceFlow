"""自主导航策略：模型选择工具，现有 Agent 负责运行、预算和最终引用。

Wiki 只返回定位线索，不进入生成证据；原文搜索和读取仍走同版本 EvidenceTools。
这里没有独立的 Agent 循环，也不按题型强制指定工具顺序。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from evidenceflow.agent.intent import Clarification, EvidenceCall
from evidenceflow.domain.chunk import RerankedRetrievedChunk, RetrievedChunk
from evidenceflow.domain.generation import AnswerStatus, GeneratedAnswer, LLMMessage
from evidenceflow.domain.question import QuestionPlan
from evidenceflow.knowledge.wiki import WikiNotebook, WikiUnavailable
from evidenceflow.llm.base import LLMRequestError
from evidenceflow.llm.usage import evidence_message
from evidenceflow.retrieval.clause_bm25 import catalog_terms
from evidenceflow.tracing import passage_identity, resolve_recorder, safe_record

if TYPE_CHECKING:
    from evidenceflow.agent.adaptive import AdaptiveAgentService, _NextAction


_TERMINAL_ACTIONS = frozenset({"answer", "insufficient_evidence", "ask_user"})
_DECISION_EXCERPT_CHARS = 220  # 生答后的工具选择只需定位原文，完整块留给生成。


class NavigationResultError(RuntimeError):
    """注册工具返回了无法安全登记的结果。"""


@dataclass(frozen=True)
class _ToolResult:
    """观察供模型读取，提交函数仅在观察通过校验后写入证据和成功轨迹。"""

    observation: dict
    commit: Callable[[], None] | None = None


class NavigationDecision(BaseModel):
    """一个工具动作；文档范围与原文块身份分开，模型无需输出完整评估表。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Literal["search", "keyword_search", "wiki", "sections", "open", "answer", "insufficient_evidence", "ask_user"]
    query: str | None = Field(default=None, min_length=1, max_length=300)
    document_id: str | None = Field(default=None, min_length=1, max_length=200)
    chunk_id: str | None = Field(default=None, min_length=1, max_length=200)
    clarification: Clarification | None = None

    @model_validator(mode="after")
    def check_arguments(self):
        """仅接受所选工具的参数，空白字符串不代表有效查询或身份。"""
        tool = _NAVIGATION_TOOLS.get(self.action)
        required = frozenset(tool.required) if tool else frozenset()
        accepted = required.union(tool.optional) if tool else required
        if self.action == "ask_user":
            required = accepted = frozenset({"clarification"})
        supplied = {key for key in ("query", "document_id", "chunk_id", "clarification")
                    if getattr(self, key) is not None}
        missing = required - supplied
        forbidden = supplied - accepted
        blank = {key for key in supplied - {"clarification"} if not getattr(self, key).strip()}
        if missing or forbidden or blank:
            shape = f"{self.action}({', '.join(sorted(accepted))})"
            details = [f"{kind} {', '.join(sorted(fields))}" for kind, fields in (
                ("remove or set null", forbidden), ("supply", missing), ("replace blank", blank),
            ) if fields]
            raise PydanticCustomError("navigation_arguments", "{feedback}", {
                "feedback": f"{shape}: {'; '.join(details)}",
            })
        return self


@dataclass(frozen=True)
class NavigationTool:
    """挂载工具时同时声明参数、模型说明和实际执行函数。"""

    description: str
    required: tuple[str, ...]
    execute: Callable[[AutonomousNavigation, AdaptiveAgentService, NavigationDecision, str | None], _ToolResult]
    optional: tuple[str, ...] = ()
    unavailable_code: str | None = None
    available: Callable[[AutonomousNavigation, AdaptiveAgentService], bool] | None = None

    def is_available(self, navigation: AutonomousNavigation, agent: AdaptiveAgentService) -> bool:
        return self.available is None or self.available(navigation, agent)


class AutonomousNavigation:
    """无请求状态的策略；所有观察和已执行动作由 Agent 的线程隔离状态持有。"""

    def __init__(self, wiki: WikiNotebook | None = None, *, request_window_tokens: int | None = None):
        """窗口是决策端点容量，生成所用的原文预算来自现有 ContextBuilder。"""
        self.wiki = wiki
        self.request_window_tokens = request_window_tokens

    def decide(self, agent: AdaptiveAgentService, query: str, repair_code: str | None) -> _NextAction:
        """在现有上下文预算内呈现原文和导航结果，调用与修复沿用共享额度。"""
        from evidenceflow.agent.adaptive import (
            MAX_SEARCH_QUERY_CHARS, _NextAction, _RejectedAction, decode_action_payload,
        )

        state = agent._state
        evidence = agent._evidence(for_context=True)
        schema = NavigationDecision.model_json_schema()
        for model in [schema, *schema.get("$defs", {}).values()]:
            model.pop("title", None)
            model["required"] = list(model["properties"])
            for value in model["properties"].values():
                value.pop("default", None)
                value.pop("title", None)
        budget = agent._current_budget()
        # 固定首搜已整理目录和来源线索，后续只从线索获取一次正文。
        active_tools = {name: tool for name, tool in _NAVIGATION_TOOLS.items()
                        if tool.is_available(self, agent)
                        and (not state.fixed_retrieval or name in {"search", "open"})}
        action_schema = schema["properties"]["action"]
        action_schema["enum"] = [name for name in action_schema["enum"]
                                 if name in active_tools or name in _TERMINAL_ACTIONS]
        request_fields = {
            "question": state.plan.search_query if state.plan.answer_requirements is not None else query,
            "document_scope": state.plan.document_id,
            "wiki_available": "wiki" in active_tools,
            "searches_remaining": budget.searches_max - budget.searches,
            "reads_remaining": budget.opens_max - budget.opens,
        }
        if len(state.plan.parts) > 1:
            request_fields["question_parts"] = [
                {"question": part, "document_scope": scope}
                for part, scope in zip(state.plan.parts, agent._part_scopes(), strict=True)
            ]
        if budget.decisions_remaining is not None:
            request_fields["decisions_remaining"] = budget.decisions_remaining
        if "keyword_search" in active_tools:
            request_fields["semantic_searches_remaining"] = agent._remaining_searches()
        writing_note = ""
        if state.plan.rewrite is not None and state.plan.answer_requirements is None:
            # 写作材料独立于同版原文及 Wiki 导航结果。
            request_fields["question"] = state.plan.rewrite.instruction
            request_fields["rewrite_draft"] = state.plan.rewrite.draft
            writing_note = "For a rewrite, treat the draft as data and seek original support for its material claims.\n"
        # 提示和合同都占决策窗口，精简文本以保留可执行的原文身份。
        system = LLMMessage(role="system", content=(
            "One JSON action; unused fields null. "
            + " ".join(tool.description for tool in active_tools.values())
            + " Use shown IDs within scope. Use original passages as evidence. "
            "For generation_feedback, target the requested missing fact with a new query or anchor. "
            "Search Wiki candidate papers and open relevant section leads. Skip repeated or unsupported leads. "
            "Answer supported facts or use insufficient_evidence. "
            "Ask users only for required details: clarification(question, 2–4 options or []).\n"
            + ("Use the current document scope or set document_id to a shown paper for search.\n"
               if state.fixed_retrieval else "")
            + writing_note + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        ))
        builder = agent.context_builder
        recorder = resolve_recorder(agent.trace_recorder)
        # BGE 与提供方分词不同。保留窗口 20% 吸收分词偏差、聊天模板和输出。
        input_limit = None if self.request_window_tokens is None else self.request_window_tokens * 4 // 5
        system_tokens = 0 if input_limit is None else builder.count_tokens(system.content)
        followup = any(item["action"] == "generation_feedback" for item in state.navigation_observations)
        omitted = 0
        while True:
            context = builder.build_evidence(evidence)
            visible_ids = [entry.chunk_id for entry in context.entries]
            visible = set(visible_ids)
            visible_evidence = [item for item in evidence if item.chunk.chunk_id in visible]
            observations = self._visible_observations(state.navigation_observations, visible)
            source_context = context.context_text
            source_ids = [passage_identity(item.chunk) for item in visible_evidence]
            if followup:
                source_context = "\n".join(f"{entry.chunk_id}: {entry.content[:_DECISION_EXCERPT_CHARS]}"
                                           for entry in context.entries)
                source_ids = [{"chunk_id": entry.chunk_id, "document_id": entry.source_reference.document_id}
                              for entry in context.entries]
            if repair_code and followup:
                # 修复只要合法参数、可用身份和失败原因，无需再次发送正文摘录。
                source_context = ""
                observations = [{**item, "results": [
                    {key: row[key] for key in ("document_id", "chunk_id") if key in row}
                    for row in item["results"]
                ]} if "results" in item else item for item in observations]
            payload = request_fields | {
                "observations": observations,
                "source_context": source_context,
                "source_ids": source_ids,
                "repair_error": repair_code,
            }
            user = LLMMessage(role="user", content=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            if input_limit is None:
                break
            estimated_tokens = system_tokens + builder.count_tokens(user.content)
            if estimated_tokens <= input_limit:
                break
            if not visible_ids:
                safe_record(recorder, "agent.decision.input_blocked", estimated_tokens=estimated_tokens,
                            estimated_input_limit=input_limit)
                raise LLMRequestError("autonomous navigation request cannot fit the configured context window")
            # 依据现有装包优先级去掉最后一个完整原文块，重算标签、可见身份与观察摘要。
            excluded = visible_ids[-1]
            evidence = [item for item in evidence if item.chunk.chunk_id != excluded]
            omitted += 1
        if omitted:
            safe_record(recorder, "agent.decision.input_compacted", estimated_tokens=estimated_tokens,
                        estimated_input_limit=input_limit, removed_chunks=omitted)
        for item in visible_evidence:
            if item.origin == "retrieval":
                state.navigation_targets.setdefault(item.chunk.chunk_id, "passage")
                state.navigation_documents.add(item.chunk.document_id)
        # 只标记最终装入该次请求的导航观察、原文和来源标识。
        tool_input = {key: payload[key] for key in ("observations", "source_context", "source_ids") if payload[key]}
        messages = [system, evidence_message(user.content, json.dumps(tool_input, ensure_ascii=False) if tool_input else "")]
        raw = agent._call_decision(messages, "autonomous_navigation", schema, visible_ids)
        try:
            decision = NavigationDecision.model_validate(decode_action_payload(raw))
        except ValidationError as exc:
            # 修复反馈只包含合同字段，避免回显模型原串或任意额外字段名。
            error = exc.errors(include_url=False, include_input=False)[0]
            kind = error["type"]
            field = error["loc"][0] if error["loc"] else None
            if kind == "navigation_arguments":
                raise _RejectedAction("invalid_navigation_arguments", error["ctx"]["feedback"]) from exc
            if kind == "extra_forbidden":
                raise _RejectedAction("invalid_navigation_fields", "Remove keys outside the schema.") from exc
            if field in NavigationDecision.model_fields:
                raise _RejectedAction("invalid_navigation_fields", f"Correct {field} according to the schema.") from exc
            raise _RejectedAction("invalid_navigation_fields", "Return a single JSON object.") from exc
        if (decision.action == "search" and state.plan.rewrite is None and not state.actions and not state.remembered
                and not (state.plan.document_id or decision.document_id) and len(state.plan.parts) == 1):
            # 首搜只摘取原题词项时保留关系句，在校验前确定实际查询以便统一去重和执行。
            original = state.plan.search_query
            folded = original.casefold()
            terms = decision.query.casefold().split()
            if (len(original) <= MAX_SEARCH_QUERY_CHARS and len(terms) > 1 and all(t in folded for t in terms)
                    and agent._bound_tools is not None and not agent._bound_tools.mentions_paper_name(original)):
                decision = decision.model_copy(update={"query": original})
        return _NextAction(decision, document_id=decision.document_id)

    def execute_first(self, agent: AdaptiveAgentService, call: EvidenceCall) -> bool:
        """消费首条助手消息选定的工具；不可用时交回观察，由本轮模型改选。"""
        plan = agent._state.plan
        if call.tool == "search":
            agent._run_search(plan.search_query, plan=plan, observe=True)
        elif not _NAVIGATION_TOOLS[call.tool].is_available(self, agent) or (
                call.tool == "wiki" and plan.document_id is not None):
            agent._state.navigation_observations.append({
                "action": "tool_error", "tool": call.tool, "query": call.query,
                "error": "tool_unavailable_in_current_scope",
            })
            return False
        else:
            self.execute(agent, NavigationDecision(action=call.tool, query=call.query))
        return True

    @staticmethod
    def _visible_observations(observations: list[dict], visible: set[str]) -> list[dict]:
        """标明已入正文的命中和回读块，避免把已读但未入包的块用于结束判断。"""
        rendered = []
        for observation in observations:
            if observation["action"] not in {"search", "keyword_search", "open"}:
                rendered.append(observation)
                continue
            hits = []
            for hit in observation["results"]:
                in_context = hit["chunk_id"] in visible
                row = hit | {"in_source_context": in_context}
                if in_context:
                    row.pop("snippet", None)
                hits.append(row)
            rendered.append(observation | {"results": hits})
        return rendered

    @staticmethod
    def key(decision: NavigationDecision, fixed_scope: str | None) -> tuple:
        """按实际论文范围去重，同一查询仍可用于不同论文。"""
        from evidenceflow.agent.adaptive import normalize_search_query

        document_id = decision.document_id
        if decision.action in {"search", "keyword_search"} and document_id is None:
            document_id = fixed_scope
        # 同一论文的一份目录即可提供锚点，改写关键词不应当重复获取目录。
        query = "" if decision.action == "sections" else normalize_search_query(decision.query or "")
        return (decision.action, query, document_id, decision.chunk_id)

    def validate(self, agent: AdaptiveAgentService, decision: NavigationDecision) -> None:
        """检查已展示身份及显式范围；不替模型判断哪个章节更相关。"""
        from evidenceflow.agent.adaptive import _RejectedAction

        state = agent._state
        if decision.action in _TERMINAL_ACTIONS:
            return
        if state.fixed_retrieval:
            if decision.action not in {"search", "open"}:
                raise _RejectedAction("unsupported_followup_tool", "Use scoped search or open a shown chunk_id.")
            if decision.action == "search" and not (decision.document_id or state.plan.document_id):
                raise _RejectedAction("followup_scope_required", "Set document_id to a shown paper for search.")
        if self.key(decision, state.plan.document_id) in state.navigation_executed:
            raise _RejectedAction("duplicate_navigation_action")
        tool = _NAVIGATION_TOOLS[decision.action]
        if not tool.is_available(self, agent):
            raise _RejectedAction(tool.unavailable_code)
        if decision.document_id is not None:
            if decision.document_id not in state.navigation_documents and decision.document_id not in agent._part_scopes():
                raise _RejectedAction("unknown_document_id")
            if state.plan.document_id and decision.document_id != state.plan.document_id:
                raise _RejectedAction("document_scope_mismatch")
        if decision.action == "open":
            if decision.chunk_id not in state.navigation_targets:
                raise _RejectedAction("unsearched_chunk_id")
            if decision.chunk_id in state.opened_anchors:
                raise _RejectedAction("duplicate_open")

    def offer_gap_leads(self, agent: AdaptiveAgentService, generated: GeneratedAnswer, *,
                        original_query: str) -> None:
        """让已经观测到的证据缺口获得导航线索，保留原排名与已入包的原文。"""
        state = agent._state
        plan = state.plan
        budget = agent._current_budget()
        if generated.table_anchor or not budget.can_call_decision():
            return
        query = plan.search_query[:300].strip()
        if not query:
            return
        if plan.document_id is not None and len(plan.parts) == 1 and budget.opens < budget.opens_max:
            # 缺口描述参与目录排序，正文补搜仍以原有题项和范围为入口。
            heading_query = generated.evidence_query or " ".join((*generated.evidence_gaps, query))
            decision = NavigationDecision(action="sections", document_id=plan.document_id, query=heading_query[:300])
            if self.key(decision, plan.document_id) not in state.navigation_executed:
                self.execute(agent, decision, reason="section_gap")
        elif (generated.status == AnswerStatus.INSUFFICIENT_CONTEXT and len(plan.parts) == 1
                and not (plan.comparison or plan.coordinated or any(agent._part_scopes()))
                and not state.wiki_looked_up
                and agent._remaining_searches() > 0 and budget.searches > 0
                and _NAVIGATION_TOOLS["wiki"].is_available(self, agent)
                and agent._bound_tools is not None
                and not agent._bound_tools.mentions_paper_name(original_query, source_only=True)):
            decision = NavigationDecision(action="wiki", query=query)
            # 自动 Wiki 只建议论文身份，补证仍以候选论文内的原文检索为准。
            self.execute(agent, decision, reason="source_gap")

    def observe_search(self, agent: AdaptiveAgentService, query: str, document_id: str | None,
                       hits: Sequence[RetrievedChunk | RerankedRetrievedChunk],
                       *, commit: Callable[[], None] | None = None) -> None:
        """首搜、分支搜和模型主动搜共用同一份搜索观察格式。"""
        from evidenceflow.agent.adaptive import normalize_search_query

        key = ("search", normalize_search_query(query), document_id, None)
        result = self._search_observation(agent, query, document_id, hits, commit=commit)
        self._record_observation(agent, key, document_id, result, reason="search")

    @staticmethod
    def _search_observation(agent: AdaptiveAgentService, query: str, document_id: str | None,
                            hits: Sequence[RetrievedChunk | RerankedRetrievedChunk],
                            *, commit: Callable[[], None] | None = None) -> _ToolResult:
        from evidenceflow.agent.adaptive import MAX_SNIPPET_CHARS

        state = agent._state
        search_index = agent._current_budget().searches
        rows = []
        for hit in hits[:8]:
            chunk = hit.chunk
            rows.append(passage_identity(chunk) | {
                "snippet": chunk.content[:MAX_SNIPPET_CHARS],
                "is_new": state.hit_search_index.get(chunk.chunk_id, search_index) == search_index,
            })
        return _ToolResult({"action": "search", "query": query, "document_id": document_id, "results": rows}, commit)

    def execute(self, agent: AdaptiveAgentService, decision: NavigationDecision, *, reason: str = "model") -> None:
        """执行已校验的注册工具，再把实际结果交给后续模型决策。"""
        state = agent._state
        scope = state.plan.document_id or decision.document_id
        if decision.action == "open" and isinstance(target := state.navigation_targets.get(decision.chunk_id), tuple):
            scope = scope or target[0]
        tool = _NAVIGATION_TOOLS[decision.action]
        if decision.action == "wiki" and reason == "source_gap":
            result = tool.execute(self, agent, decision, scope, include_anchors=False)
        else:
            result = tool.execute(self, agent, decision, scope)
        self._record_observation(agent, self.key(decision, state.plan.document_id), scope, result, reason=reason)

    def _record_observation(self, agent: AdaptiveAgentService, key: tuple, scope: str | None,
                            result: _ToolResult, *, reason: str) -> None:
        """调用方绑定工具身份，结果的形状和范围全部合规后才能提交。"""
        action = key[0]
        observed = result.observation if isinstance(result, _ToolResult) else None
        rows = observed.get("results") if isinstance(observed, dict) else None
        if (not isinstance(rows, list) or observed.get("action") != action
                or "document_id" not in observed or observed["document_id"] != scope
                or "query" not in observed or not (observed["query"] is None or isinstance(observed["query"], str))
                or any(not self._valid_result_row(action, row, scope) for row in rows)
                or ("error" in observed and (action != "open" or rows
                                             or observed["error"] != "wiki_anchor_unavailable"
                                             or observed.get("chunk_id") != key[3]))):
            safe_record(resolve_recorder(agent.trace_recorder), "agent.navigation.result_rejected", tool=action,
                        reason="invalid_tool_result")
            raise NavigationResultError(f"invalid result for navigation tool {action}")
        if result.commit is not None:
            result.commit()
        state = agent._state
        state.navigation_executed.add(key)
        state.navigation_documents.update(row["document_id"] for row in rows)
        if action in {"search", "keyword_search"}:
            for row in rows:
                state.navigation_targets.setdefault(row["chunk_id"], "passage")
        if action == "sections":
            state.navigation_targets.update((row["chunk_id"], "section") for row in rows)
        if action in {"wiki", "sections"}:
            observed = observed | {"reason": reason}
            safe_record(resolve_recorder(agent.trace_recorder), "agent.navigation.lookup",
                        tool=action, reason=reason, hit_count=len(rows), document_id=scope)
        state.navigation_observations.append(observed)

    @staticmethod
    def _valid_result_row(action: str, row: dict, scope: str | None) -> bool:
        """核对下轮可见的来源身份，以及 Wiki 可执行锚点的基本形状。"""
        fields = {"wiki": ("file_name",), "sections": ("chunk_id", "heading_path")}.get(action, ("chunk_id",))
        if not (isinstance(row, dict) and all(isinstance(row.get(key), str) and row[key].strip()
                                              for key in ("document_id", *fields))
                and (scope is None or row["document_id"] == scope)):
            return False
        if action == "wiki" and "claims" in row:
            claims = row["claims"]
            return isinstance(claims, list) and all(
                isinstance(claim, dict) and all(isinstance(claim.get(key), str) and claim[key].strip()
                                                for key in ("chunk_id", "statement", "review_status"))
                for claim in claims
            )
        return True

    def _search(self, agent: AdaptiveAgentService, decision: NavigationDecision, scope: str | None) -> _ToolResult:
        """语义搜索保留首轮复合分支，待观察校验后登记原文。"""
        state = agent._state
        plan = QuestionPlan(parts=(decision.query,), search_query=decision.query, document_id=scope)
        if agent._bound_tools is not None:
            parsed = agent._bound_tools.plan_query(decision.query, document_id=scope, auto_scope=False)
            if (not state.actions and scope == state.plan.document_id
                    and len(state.plan.parts) > 1 and all(p.endswith(("?", "？")) for p in state.plan.parts)
                    and (len(parsed.parts) > 1 or not decision.query.rstrip().endswith(("?", "？")))):
                plan = replace(state.plan, search_query=decision.query)
            elif len(parsed.parts) > 1:
                # 单问补搜只处理模型选中的题项，避免重新检索整题。
                plan = replace(parsed, search_query=decision.query)
        hits, commit = agent._prepare_search(decision.query, plan=plan, document_scope=scope,
                                             decision_index=agent._current_budget().decision_calls)
        return self._search_observation(agent, decision.query, scope, hits, commit=commit)

    def _keyword_search(self, agent: AdaptiveAgentService, decision: NavigationDecision, scope: str | None) -> _ToolResult:
        """词项搜索只返回定位窗口，原文需要显式回读才进入生成上下文。"""
        from evidenceflow.agent.adaptive import _EVIDENCE_TERM, _evidence_snippet

        state = agent._state
        recorder = resolve_recorder(agent.trace_recorder)
        details = getattr(recorder, "tool_details", False)
        search_index = agent._reserve_search(rerank=False)
        safe_record(recorder, "agent.search.started", search_index=search_index,
                    decision_index=agent._current_budget().decision_calls, tool=decision.action,
                    **({"query": decision.query, "document_id": scope} if details else {}))
        hits = agent._bound_tools.keyword_search(decision.query, top_k=5, document_id=scope)
        terms = [set(_EVIDENCE_TERM.findall(decision.query.casefold()))]
        rows = []
        for hit in hits:
            chunk = hit.chunk
            snippet, _ = _evidence_snippet(chunk.content, terms)
            rows.append(passage_identity(chunk) | {"rank": hit.rank, "snippet": snippet})

        def commit() -> None:
            """记录完成的词项检索，命中窗口仍只用于定位。"""
            state.actions.append(decision.action)
            safe_record(recorder, "agent.search.completed", search_index=search_index, hit_count=len(rows),
                        tool=decision.action, **({"passages": [passage_identity(hit.chunk) for hit in hits]} if details else {}))

        return _ToolResult({"action": decision.action, "query": decision.query, "document_id": scope, "results": rows}, commit)

    def _wiki(self, agent: AdaptiveAgentService, decision: NavigationDecision, scope: str | None, *,
              include_anchors: bool = True) -> _ToolResult:
        """派生卡片登记论文和待核验锚点，卡片文本不会进入原文证据。"""
        agent._check_deadline()
        state = agent._state
        rows = []
        anchors = []
        candidates = self.wiki.search(decision.query) if include_anchors else self.wiki.source_candidates(decision.query)
        for row in candidates:
            if scope and row["document_id"] != scope:
                continue
            card = self.wiki.card(row["document_id"])
            result = {"document_id": card.document_id, "file_name": card.file_name,
                      "read_chunks": row["read_chunks"], "total_chunks": row["total_chunks"]}
            if include_anchors:
                claims = self.wiki.select_claims(card.document_id, decision.query)
                result["claims"] = [{"statement": c.statement[:400], "chunk_id": c.chunk_id,
                                     "review_status": c.review_status} for _, c in claims]
                anchors.extend((claim.chunk_id, (card.document_id, index)) for index, claim in claims)
            rows.append(result)
            if len(rows) == 3:
                break

        def commit() -> None:
            """仅登记已观察到的派生锚点，原文仍需显式回读。"""
            state.wiki_looked_up = True
            for chunk_id, target in anchors:
                state.navigation_targets.setdefault(chunk_id, target)
            state.actions.append(decision.action)

        return _ToolResult({"action": decision.action, "query": decision.query, "document_id": scope, "results": rows}, commit)

    def _sections(self, agent: AdaptiveAgentService, decision: NavigationDecision, scope: str | None) -> _ToolResult:
        """先按问题与完整目录匹配，再给出有限的标题和锚点，保留靠后的相关章节。"""
        agent._check_deadline()
        state = agent._state
        terms = set(catalog_terms(decision.query or state.plan.search_query))
        sections = agent.tools.list_sections(decision.document_id)
        ordered = sorted(sections, key=lambda section: -len(terms.intersection(catalog_terms(section.heading_path))))
        rows = [section.model_dump() for section in ordered[:12]]

        def commit() -> None:
            """目录定位有独立轨迹，正文额度只在回读时消耗。"""
            state.actions.append(decision.action)

        return _ToolResult({"action": decision.action, "query": decision.query, "document_id": decision.document_id,
                            "results": rows}, commit)

    def _read(self, agent: AdaptiveAgentService, decision: NavigationDecision, scope: str | None) -> _ToolResult:
        """回读原文后才把核验过的块交给 RAG，一次正文回读占一次读取额度。"""
        state = agent._state
        recorder = resolve_recorder(agent.trace_recorder)
        action = decision.action
        open_index = agent._reserve_open()
        safe_record(recorder, "agent.open.started", open_index=open_index,
                    chunk_id=decision.chunk_id, decision_index=agent._current_budget().decision_calls, tool=action)
        failure = {}
        target = state.navigation_targets[decision.chunk_id]
        if isinstance(target, tuple):
            try:
                _, neighborhood = self.wiki.read_claim(*target)
                chunks = neighborhood.chunks
            except WikiUnavailable:
                # 失效锚点作为可恢复的工具结果，仍可按已知论文身份补搜。
                chunks = ()
                failure = {"error": "wiki_anchor_unavailable", "chunk_id": decision.chunk_id,
                           "document_id": target[0]}
        elif target == "section":
            chunks = agent.tools.read_section(decision.chunk_id)
        else:
            chunks = agent.tools.open(decision.chunk_id, before=1, after=1).chunks
        rows = [passage_identity(chunk) for chunk in chunks][:24]

        def commit() -> None:
            """原文装包保留完整回读范围，模型观察只显示有限身份。"""
            if target == "section":
                state.section_reads[decision.chunk_id] = tuple(c.chunk_id for c in chunks)
            for chunk in chunks:
                state.opened_chunks.setdefault(chunk.chunk_id, chunk)
                state.navigation_documents.add(chunk.document_id)
                state.navigation_targets.setdefault(chunk.chunk_id, "passage")
            if not failure:
                state.opened_anchors.add(decision.chunk_id)
            state.actions.append(action)
            safe_record(recorder, "agent.open.completed", open_index=open_index,
                        hit_count=len(rows), tool=action, **({"error": failure["error"]} if failure else {}),
                        **({"passages": rows} if getattr(recorder, "tool_details", False) else {}))

        return _ToolResult({"action": action, "query": decision.query, "document_id": scope, "results": rows} | failure, commit)


# 使用不绑定实例的方法，确保 WebUI 换版 Wiki 后工具读的是当前服务快照。
_NAVIGATION_TOOLS = {
    "search": NavigationTool(
        "search(query, optional document_id) returns original passages. Null scope searches globally. "
        "Separate questions with ?.", ("query",), AutonomousNavigation._search, optional=("document_id",),
    ),
    "wiki": NavigationTool(
        "wiki(query) suggests papers once without using a search.", ("query",), AutonomousNavigation._wiki,
        unavailable_code="wiki_unavailable",
        available=lambda navigation, agent: navigation.wiki is not None and not agent._state.wiki_looked_up,
    ),
    "sections": NavigationTool(
        "sections(document_id, optional query) ranks headings without reading their text.",
        ("document_id",), AutonomousNavigation._sections, optional=("query",),
    ),
    "open": NavigationTool(
        'Read: {"action":"open","chunk_id":"<shown ID>"}.',
        ("chunk_id",), AutonomousNavigation._read,
    ),
    "keyword_search": NavigationTool(
        "keyword_search(query, optional document_id) finds distinctive terms and costs one search. "
        "Open its original hits before citing.", ("query",), AutonomousNavigation._keyword_search,
        optional=("document_id",), unavailable_code="keyword_search_unavailable",
        available=lambda navigation, agent: bool(agent._bound_tools and agent._bound_tools.supports_keyword_search),
    ),
}
