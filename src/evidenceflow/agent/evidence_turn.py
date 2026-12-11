"""在 Agent 循环中执行 EvidenceFlow 的取证动作和 RAG 答案交付策略。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from evidenceflow.agent.loop import AdaptiveActionError, LoopControl
from evidenceflow.agent.navigation import NavigationResultError
from evidenceflow.agent.policy import BudgetExceeded
from evidenceflow.agent.state import Support, TerminationReason
from evidenceflow.citation import CitationValidationError
from evidenceflow.domain.context import BuiltContext
from evidenceflow.domain.generation import AnswerStatus, GeneratedAnswer
from evidenceflow.generation import GenerationContractError
from evidenceflow.tracing import TraceRecorder, safe_record

if TYPE_CHECKING:
    from evidenceflow.agent.adaptive import AdaptiveAgentService, _NextAction

EvidenceOutcome = tuple[TerminationReason, Support, GeneratedAnswer]
AnswerCheckpoint = tuple[GeneratedAnswer, BuiltContext, tuple[str, ...] | None]


class EvidenceTurn:
    """把工具结果和生答缺口交回本轮模型，保留最近一次可提交的答案及引文上下文。"""

    def __init__(self, agent: AdaptiveAgentService, query: str, recorder: TraceRecorder | None) -> None:
        self.agent = agent
        self.query = query
        self.recorder = recorder
        self.pending: AnswerCheckpoint | None = None
        self.new_context = False

    def answer_first(self) -> EvidenceOutcome | None:
        """固定首搜后直接尝试生答，只有看到缺口才开启工具决策。"""
        outcome = self._answer()
        return None if outcome is LoopControl.CONTINUE else outcome

    def apply(self, route: _NextAction) -> EvidenceOutcome | LoopControl:
        """执行已校验的动作。查证工具完成后，只有新入包的原文才允许触发重答。"""
        agent = self.agent
        decision = route.decision
        index = agent._current_budget().decision_calls
        if decision.action == "answer":
            safe_record(self.recorder, "agent.decision.applied", decision_index=index, action=decision.action)
            return self._answer()
        if decision.action == "ask_user":
            agent._state.actions.append("ask_user")
            return "clarification_required", "none", GeneratedAnswer(
                status=AnswerStatus.INSUFFICIENT_CONTEXT, answer_text=decision.clarification.question,
                clarification_required=True, clarification_options=decision.clarification.options,
            )
        if decision.action == "insufficient_evidence":
            safe_record(self.recorder, "agent.decision.applied", decision_index=index, action=decision.action)
            if self.pending is not None:
                self.new_context = False
                return LoopControl.FINISH
            agent._state.actions.append("insufficient_evidence")
            return "insufficient_evidence", "none", agent._abstain(self.query)
        try:
            if navigation := agent._state.navigation:
                navigation.execute(agent, decision)
                if self.pending is not None and not self.new_context:
                    previous_ids = {entry.chunk_id for entry in self.pending[1].entries}
                    current, _, _ = agent._generation_context()
                    self.new_context = any(entry.chunk_id not in previous_ids for entry in current.entries)
                    if not self.new_context and decision.action in {"search", "open"}:
                        safe_record(self.recorder, "agent.generation.followup", outcome="skipped",
                                    reason="no_new_context")
                        return LoopControl.FINISH
                if agent._state.fixed_retrieval and decision.action in {"search", "open"}:
                    # 一次正文补证完成后直接合成，省去再次向模型请求结束动作。
                    return LoopControl.FINISH
            elif decision.action == "search":
                agent._run_search(decision.clean_query, document_scope=route.document_id, decision_index=index)
            else:
                agent._run_open(decision, decision_index=index)
                agent._state.actions.append("open")
        except BudgetExceeded:
            safe_record(self.recorder, "agent.decision.blocked", decision_index=index, reason="tool_budget")
            return LoopControl.FINISH
        except NavigationResultError as exc:
            return self._recover_pending(exc, "tool_result_invalid")
        return LoopControl.CONTINUE

    def _answer(self) -> EvidenceOutcome | LoopControl:
        agent = self.agent
        state = agent._state
        plan = state.plan
        pending = self.pending
        if pending is not None and not self.new_context:
            first = pending[0]
            scoped_gap = plan.scope_source == "explicit" and bool(first.evidence_gaps)
            if plan.document_id and len(plan.parts) == 1 and (scoped_gap or first.table_anchor):
                # 普通缺口只在用户确认的单篇范围内自动补搜，表锚点仍走精确回读。
                try:
                    revised = agent._structured_followup(self.query, first, scoped_gap=scoped_gap)
                except (GenerationContractError, CitationValidationError):
                    return agent._restore_answer(pending, "answer_output_invalid")
                if (revised is not first and revised.status == AnswerStatus.ANSWERED
                        and not revised.evidence_gaps and not revised.table_anchor):
                    return agent._generated_outcome(revised)
            return LoopControl.FINISH
        budget = agent._current_budget()
        before = (budget.searches, budget.opens)
        outcome = agent._answer_outcome(self.query, previous=pending)
        generated = outcome[2]
        if pending is not None and generated is pending[0]:
            return outcome
        context = state.built_context
        # 已查到可回读的线索时，即便生答没有输出结构化缺口，也允许定位一次原文。
        has_leads = (generated.status == AnswerStatus.INSUFFICIENT_CONTEXT and any(
            item["action"] in {"wiki", "sections", "keyword_search"} and item.get("results")
            for item in state.navigation_observations
        ))
        needs_evidence = (generated.missing_parts or generated.evidence_gaps or generated.evidence_query
                          or generated.evidence_sections or generated.table_anchor or has_leads)
        navigation = state.navigation
        if navigation is None or generated.clarification_required or not needs_evidence or context is None:
            return outcome
        budget = agent._current_budget()
        if state.fixed_retrieval and before != (budget.searches, budget.opens):
            # 分项补搜已消费本轮补证机会，保留它核验后的答复。
            return outcome
        self.pending = generated, context, agent._generation_ids()[0]
        self.new_context = False
        state.navigation_observations.append({
            "action": "generation_feedback", "missing_parts": generated.missing_parts,
            "gaps": generated.evidence_gaps, "query": generated.evidence_query,
            "table_anchor": generated.table_anchor, "status": generated.status.value,
        })
        if state.fixed_retrieval:
            try:
                navigation.offer_gap_leads(agent, generated, original_query=self.query)
            except NavigationResultError as exc:
                return self._recover_pending(exc, "tool_result_invalid")
            if not (any(agent._part_scopes()) or any(
                item["action"] in {"wiki", "sections"} and item.get("results")
                for item in state.navigation_observations
            )):
                safe_record(self.recorder, "agent.generation.followup", outcome="skipped",
                            reason="no_source_lead")
                return outcome
        return LoopControl.CONTINUE

    def recover_decision(self, error: AdaptiveActionError) -> EvidenceOutcome:
        """动作修复仍失败时，恢复本轮已记录的答案或缺证结论。"""
        return self._recover_pending(error, "decision_output_invalid")

    def _recover_pending(self, error: AdaptiveActionError | NavigationResultError, reason: str) -> EvidenceOutcome:
        """内部取证结果和模型动作分开记错，共用原答案及引用上下文。"""
        if self.pending is None:
            raise error
        return self.agent._restore_answer(self.pending, reason)

    def finish(self) -> EvidenceOutcome:
        """探索结束后，在剩余额度内提交一次生答或恢复先前结果。"""
        agent = self.agent
        pending = self.pending
        if pending is None:
            return agent._budget_outcome(self.query)
        if self.new_context and agent._current_budget().can_generate():
            return agent._answer_outcome(self.query, previous=pending)
        return agent._restore_answer(pending, "no_improved_answer")


def loses_supported_answer(previous: GeneratedAnswer, current: GeneratedAnswer) -> bool:
    """补答不得使任何原先已完成的题项变成缺证或待核验。"""
    previous_gaps = set(previous.missing_parts or ()) | set(previous.unverified_parts)
    current_gaps = set(current.missing_parts or ()) | set(current.unverified_parts)
    return previous.status == AnswerStatus.ANSWERED and (
        current.status != AnswerStatus.ANSWERED
        or bool(current_gaps - previous_gaps)
        or (not previous.evidence_gaps and bool(current.evidence_gaps))
    )
