"""构建单项复核请求，并检查复核判定能否支持原答文。"""

import json
from collections.abc import Callable, Sequence

from pydantic import ValidationError

from evidenceflow.domain.context import ContextEntry
from evidenceflow.domain.generation import LLMMessage
from evidenceflow.domain.question import source_attribution
from evidenceflow.generation.contracts import GenerationContractError, extract_json_text
from evidenceflow.generation.grounded_parts import (
    CANDIDATE_EVIDENCE_INSTRUCTION, PART_COMPLETION_INSTRUCTION,
    CandidateEvidenceReview, CandidateEvidenceVerdict, PartCompletionReview,
)
from evidenceflow.generation.table_lookup import review_table_value_conflicts
from evidenceflow.generation.value_bindings import ordered_value_conflicts, parallel_subject_value_conflicts
from evidenceflow.llm.base import remaining_llm_time
from evidenceflow.llm.usage import evidence_message


def review_part_completion(
    call_llm: Callable[..., str], query: str, part: str, answer: str, sources: Sequence[ContextEntry],
    *, schema_name: str, candidate_evidence_review: bool, verify_value_bindings: bool,
    source_identity: tuple[str, str | None] | None = None,
) -> bool:
    """只复核本项实引原文；source_identity 提供计划文档和可选的已核验名称。"""
    if verify_value_bindings:
        if source_identity is not None:
            document_id, name = source_identity
            if not sources or any(entry.source_reference.document_id != document_id for entry in sources):
                return False
        else:
            name = None
        # 目录身份解决出处。模型仍负责核验去掉出处后的事实及其限制，例如验证集的数量。
        if name is not None and (attribution := source_attribution(part)):
            if name.casefold() != attribution[0].casefold():
                return False
            query = query.replace(part, attribution[1], 1)
            part = attribution[1]
    passages = {entry.source_label: entry.content for entry in sources}
    material = {"original_question": query, "question": part, "proposed_answer": answer,
                "cited_sources": [{"source_label": label, "passage": text} for label, text in passages.items()]}
    instruction = PART_COMPLETION_INSTRUCTION
    review_type = CandidateEvidenceReview if candidate_evidence_review else PartCompletionReview
    if candidate_evidence_review:
        instruction += CANDIDATE_EVIDENCE_INSTRUCTION
    if schema_name == "part_revision_review":
        # 引文可能被脚注或换页隔开，复核要为每段独立给出可定位的原文。
        instruction += (
            " Each quote must be contiguous in its passage. When a footnote, page insert, or other text "
            "interrupts the wording, return separate evidence entries on either side. Never join the pieces "
            "into one quote, even if they belong to the same sentence."
        )
    raw = call_llm(
        [LLMMessage(role="system", content=instruction),
         evidence_message(json.dumps(material, ensure_ascii=False), json.dumps(material["cited_sources"], ensure_ascii=False))],
        schema_name=schema_name, json_schema=review_type.model_json_schema(),
    )
    remaining_llm_time()
    try:
        review = review_type.model_validate_json(extract_json_text(raw))
    except ValidationError:
        raise GenerationContractError("invalid part completion review JSON") from None
    if len(review.verdicts) != 1:
        raise GenerationContractError("part completion review count does not match the draft")
    verdict = review.verdicts[0]
    if isinstance(verdict, CandidateEvidenceVerdict) and not verdict.candidate_evidence_bound(passages):
        raise GenerationContractError("candidate evidence disagrees with support or is absent from its cited source")
    if not verdict.accepts_requested_facts(part, query, answer, passages):
        return False
    if verify_value_bindings and len(verdict.facts) == 1:
        fact = verdict.facts[0]
        fact_quotes = [(excerpt.source_label, excerpt.quote) for excerpt in fact.evidence]
        scope_quotes = [(excerpt.source_label, excerpt.quote) for check in fact.scope_checks for excerpt in check.evidence]
        evidence = ([(excerpt.source_label, excerpt.quote) for excerpt in verdict.candidate_evidence]
                    if isinstance(verdict, CandidateEvidenceVerdict) else fact_quotes)
        binding_quotes = [*fact_quotes, *scope_quotes]
        if (ordered_value_conflicts(part, answer, passages, evidence, binding_quotes)
                or parallel_subject_value_conflicts(part, answer, passages, evidence, binding_quotes)):
            return False
        if review_table_value_conflicts(part, answer, sources, [*evidence, *fact_quotes]):
            return False
    return True
