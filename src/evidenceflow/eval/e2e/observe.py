"""Run one case through the production stage order and keep every stage's result.

This is the single observation implementation shared by ``scripts/e2e_diagnose.py observe`` and the
index comparison entry (PROJECT_SPEC §13.1(c)): the Dense ranking, the Reranker's full ordering, the
final Top-K, the chunks admitted into BuiltContext and, when generation runs, the answer, its actual
citations and the LLM usage of the Generator.

It loads no model and opens no index itself: the retriever / context builder / generator are injected
by the caller, so the same code observes the active index, a read-only staging index, or a test
double without a second evaluation framework.
"""

from __future__ import annotations

import json
import time

from evidenceflow.citation import CitationValidationError, assemble_rag_answer
from evidenceflow.eval.e2e.dataset import EvalCase
from evidenceflow.eval.e2e.diagnosis import (
    E2EObservation,
    GenerationCost,
    ObservedChunk,
)
from evidenceflow.eval.e2e.step0 import CaseRerankScores, score_pool
from evidenceflow.generation import GenerationContractError, Generator
from evidenceflow.llm import LLMRequestError
from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
from evidenceflow.retrieval.reranker import DenseRerankerRetriever
from evidenceflow.tracing import RunTraceRecorder, trace_scope

# These three are generation/citation contract failures, attributed per §13.1(e) rule 1; any
# other exception (retrieval, configuration) aborts the whole run instead.
RECORDED_ERRORS = (LLMRequestError, GenerationContractError, CitationValidationError)


def observe_case(
    case: EvalCase,
    *,
    retriever,
    context_builder,
    generator,
    depth: int,
    retrieval_only: bool,
    collection_name: str,
    chunk_count: int,
    index_signature: str | None = None,
    rerank_depth: int | None = None,
) -> tuple[E2EObservation, CaseRerankScores | None]:
    """Run one case in the ``RAGService.answer`` stage order and keep every stage's result.

    检索调用使用真实 Top-K。实际候选与完整排名来自本次打分，避免观测改变检索分支。

    With ``rerank_depth`` the Dense Top-``rerank_depth`` is also scored once by the same scorer,
    after the online call, so the online result is never affected by the extra pass; those scores
    come back as the second item (None without ``rerank_depth``).
    """

    query = case.query
    # 离线观察与普通 RAG 使用同一份来源和题项计划，保留额外的全库 Dense 排名用于归因。
    plan = retriever.plan_query(query) if isinstance(retriever, ClauseBranchRetriever) else None
    search_query = plan.search_query if plan is not None else query
    pool_k = retriever.candidate_pool_k
    final_top_k = retriever.top_k_for_plan(plan) if plan is not None else retriever.final_top_k
    dense = retriever.dense_retriever.retrieve(search_query, top_k=max(depth, pool_k))
    recorder = RunTraceRecorder(full_ranking=True)
    recorder.start_run(query)
    with trace_scope(recorder):
        reranked = (retriever.retrieve_plan(plan).hits if plan is not None
                    else retriever.retrieve(query, top_k=final_top_k))
    ranking = None
    candidates = None
    for event in recorder.events:
        if event.name == "retrieval.branch.completed":
            candidates = list({
                item["chunk_id"]: item
                for branch in event.payload["branches"]
                for item in branch["ranking"]
            }.values())
            ranking = event.payload.get("ranking")
        elif event.name == "rerank.completed" and isinstance(
            retriever, (DenseRerankerRetriever, ClauseBranchRetriever)
        ):
            ranking = event.payload.get("ranking")
            candidates = ranking
    final = reranked[:final_top_k]
    context = context_builder.build(final)
    # 子句分支可把全局 Dense Top-K 外的证据送入最终排序；保留这些真实返回项的文档身份，
    # 供归因时区分“全局 Dense 未覆盖”与“生产检索确实找到了”。
    dense_candidates = {item.chunk.chunk_id for item in dense[:pool_k]}
    known = {item.chunk.chunk_id: item.chunk for item in [*dense, *reranked]}
    if ranking is None:
        ranking = [{"chunk_id": item.chunk.chunk_id, "document_id": item.chunk.document_id} for item in reranked]
    outside_dense = []
    for item in ranking:
        chunk_id = item["chunk_id"]
        if chunk_id not in dense_candidates:
            chunk = known.get(chunk_id)
            outside_dense.append(ObservedChunk(**item, heading_path=chunk.metadata.get("heading_path") if chunk else None))
    record = {
        "case_id": case.case_id,
        "collection_name": collection_name,
        "index_signature": index_signature,
        "chunk_count": chunk_count,
        "dense_ranking": [
            ObservedChunk(
                chunk_id=item.chunk.chunk_id,
                document_id=item.chunk.document_id,
                heading_path=item.chunk.metadata.get("heading_path"),
            )
            for item in dense
        ],
        "candidate_pool_k": pool_k,
        "reranked_pool": [item["chunk_id"] for item in ranking],
        "rerank_candidates": candidates,
        "reranked_outside_dense": outside_dense,
        "final_top_k": final_top_k,
        "context_chunk_ids": [entry.chunk_id for entry in context.entries],
        "generation_ran": not retrieval_only,
    }
    scores = None if rerank_depth is None else _score_depth(case.case_id, retriever, search_query, dense, rerank_depth)
    if retrieval_only:
        return E2EObservation(**record), scores
    started = time.perf_counter()
    try:
        # 与单轮 RAG 对齐，引用失败的修复调用也须纳入评测成本。
        generated = (generator.generate(query, context, plan=plan)
                     if isinstance(generator, Generator) else generator.generate(query, context))
        answer = assemble_rag_answer(
            query=query, generated_answer=generated, built_context=context, retrieved_chunks=final
        )
    except RECORDED_ERRORS as exc:
        record["error_type"] = type(exc).__name__
    else:
        record.update(status=answer.status, clarification_required=answer.clarification_required,
                      unverified_parts=answer.unverified_parts,
                      answer=answer.answer, source_chunk_ids=[source.chunk_id for source in answer.sources])
    if isinstance(generator, Generator):
        # 单项白名单可能隐藏原文，即使引文校验失败也沿用实际请求的块编号。
        record["context_chunk_ids"] = list(generator.last_diagnostics["visible_chunk_ids"])
    cost = generation_cost(generator, time.perf_counter() - started)
    return E2EObservation(**record, generation_cost=cost), scores


def _score_depth(case_id: str, retriever, query: str, dense, rerank_depth: int) -> CaseRerankScores:
    """Sidecar record: one scoring pass over the Dense Top-``rerank_depth``."""

    if rerank_depth > len(dense):
        raise ValueError(f"--rerank-depth {rerank_depth} exceeds the observed dense depth {len(dense)}")
    reranker = retriever.reranker
    scored = score_pool(reranker.scorer, query, [item.chunk for item in dense[:rerank_depth]],
                        batch_size=reranker.batch_size)
    return CaseRerankScores(
        case_id=case_id,
        dense_scores=[item.similarity_score for item in dense],
        rerank_scores=scored.scores,
        rerank_truncated=scored.truncated,
        rerank_batch_seconds=scored.batch_seconds,
    )


def generation_cost(generator, seconds: float) -> GenerationCost:
    """Wall-clock seconds plus this thread's ``Generator.last_diagnostics``.

    Read right after ``generate`` on the same thread, so the diagnostics belong to this case (also
    when it raised: the usage of every call that returned is already recorded).
    """

    return GenerationCost(seconds=round(seconds, 4), **generation_diagnostics(generator))


def generation_diagnostics(generator) -> dict:
    """从本线程的生成诊断提取评测允许记录的字段，避免写入提供方的额外信息。"""
    diagnostics = generator.last_diagnostics
    return {
        "llm_called": diagnostics["llm_called"],
        "usages": [
            None if usage is None else {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens")}
            for usage in diagnostics["usages"]
        ],
        "repair_attempted": diagnostics["repair_attempted"],
        "repair_succeeded": diagnostics["repair_succeeded"],
    }


def observation_line(observation: E2EObservation) -> str:
    """One JSONL line. An unset ``generation_cost`` (retrieval-only) is left out, so retrieval-only
    lines are the same as before the field existed."""

    exclude = {"generation_cost"} if observation.generation_cost is None else set()
    if not observation.clarification_required:
        exclude.add("clarification_required")
    if not observation.unverified_parts:
        exclude.add("unverified_parts")
    return json.dumps(observation.model_dump(mode="json", exclude=exclude), ensure_ascii=False, sort_keys=True)
