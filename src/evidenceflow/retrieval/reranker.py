"""真实 Cross-Encoder 重排、候选名次融合及来源保留。"""

from __future__ import annotations

import math
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Protocol

from evidenceflow.concurrency import PerThread
from evidenceflow.domain.chunk import (
    DocumentChunk,
    LexicalRetrievedChunk,
    RetrievedChunk,
    RerankedRetrievedChunk,
)
from evidenceflow.model_device import resolve_model_device
from evidenceflow.domain.question import has_cjk
from evidenceflow.retrieval.retriever import DenseRetriever, InvalidQueryError
from evidenceflow.tracing import TraceRecorder, resolve_recorder, safe_record


logger = logging.getLogger(__name__)

# RRF 使用名次而非分数，避免直接混合 Dense 余弦值和 Cross-Encoder logits。
RRF_RANK_CONSTANT = 60


# 首批尚无实测耗时，仅在有足够余量时发起同步前向。
_COLD_BATCH_SECONDS = 5.0


@dataclass
class _RerankDeadline:
    """同次检索共享绝对截止时间及各评分器的已观测批耗时。"""

    deadline: float
    clock: Callable[[], float]
    longest_batch_seconds: dict[int, float] = field(default_factory=dict)

    def remaining(self) -> float:
        """按调用方使用的单调钟计算重排剩余秒数。"""
        return self.deadline - self.clock()


_RERANK_DEADLINE: ContextVar[_RerankDeadline | None] = ContextVar("rerank_deadline", default=None)


def has_rerank_deadline() -> bool:
    """只有限时请求需要在多个分支之间轮转评分机会。"""
    return _RERANK_DEADLINE.get() is not None


@contextmanager
def rerank_deadline(deadline: float, *, clock: Callable[[], float]) -> Iterator[None]:
    """绑定本次检索的重排截止时间；各条款分支共用，普通检索维持全量评分。"""
    token = _RERANK_DEADLINE.set(_RerankDeadline(deadline, clock))
    try:
        yield
    finally:
        _RERANK_DEADLINE.reset(token)


def dense_rrf_score(dense_rank: int, reranker_rank: int, weight: float) -> float:
    """按配置权重融合向量候选名次和交叉编码器名次。"""
    return weight / (RRF_RANK_CONSTANT + dense_rank) + (1 - weight) / (RRF_RANK_CONSTANT + reranker_rank)


class RerankerError(RuntimeError):
    """Signals that candidates were recalled but the Learned Reranker could not produce a trustworthy ordering."""


class PairScorerProtocol(Protocol):
    """Defines the minimal Query-Passage batch scoring interface the Reranker needs."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return finite relevance scores in one-to-one correspondence with the input order."""


@dataclass(frozen=True)
class RerankedChunk:
    """Holds the Learned score, the final rank and the candidate's original order."""

    chunk: DocumentChunk
    rank: int
    relevance_score: float
    original_rank: int


class LearnedReranker:
    """Batch-scores candidates with a replaceable PairScorer and applies a stable deterministic ordering."""

    # Truncation count and timing of the most recent rerank are isolated per thread, so concurrent
    # requests each read their own values.
    last_truncated_pair_count = PerThread(int)
    last_timing_seconds = PerThread(dict)

    def __init__(
        self,
        scorer: PairScorerProtocol,
        *,
        batch_size: int = 4,
        max_candidates: int = 100,
    ) -> None:
        """Store the batch size and candidate cap; reject booleans posing as positive integers."""

        for value, name in ((batch_size, "batch_size"), (max_candidates, "max_candidates")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.scorer = scorer
        self.batch_size = batch_size
        self.max_candidates = max_candidates
        self.last_truncated_pair_count = 0
        # Aggregate only the stage timings the scorer exposes; test doubles missing the field are
        # treated as zero.
        self.last_timing_seconds: dict[str, float] = {}

    def rerank(
        self,
        query: str,
        candidates: Sequence[DocumentChunk],
        *,
        top_k: int | None = None,
        passage_text: Callable[[DocumentChunk], str] | None = None,
    ) -> list[RerankedChunk]:
        """重排已完成评分的候选；限时调用可只评分前缀，原文和溯源保持完整。"""

        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
            raise ValueError("top_k must be a positive integer")
        self.reset_timing()
        scores = [score for batch in self.score_batches(query, candidates, passage_text=passage_text) for score in batch]
        return rank_scored_candidates(candidates[:len(scores)], scores, top_k=top_k)

    def reset_timing(self) -> None:
        """一次检索只重置一次统计；多分支共享评分器时累加实际完成的批次。"""
        self.last_truncated_pair_count = 0
        self.last_timing_seconds = {}

    def score_batches(
        self, query: str, candidates: Sequence[DocumentChunk], *,
        passage_text: Callable[[DocumentChunk], str] | None = None,
    ) -> Iterator[list[float]]:
        """按输入顺序逐批产出原始分数；每次恢复迭代时使用当前剩余时限。"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")
        if len(candidates) > self.max_candidates:
            raise ValueError("candidate count exceeds max_candidates")
        ids = [chunk.chunk_id for chunk in candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate chunk IDs must be unique")
        deadline = _RERANK_DEADLINE.get()
        score_pairs_before = getattr(self.scorer, "score_pairs_before", None)
        scorer_identity = id(self.scorer)
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            if deadline is not None:
                # 所有分支消耗同一个时限。用本次检索最慢的已完成批次估算下一批。
                estimated = deadline.longest_batch_seconds.get(scorer_identity, _COLD_BATCH_SECONDS)
                if deadline.remaining() <= estimated:
                    break
                batch_started = deadline.clock()
            pairs = [
                (query, passage_text(chunk) if passage_text else chunk.content)
                for chunk in batch
            ]
            if deadline is not None and deadline.remaining() <= estimated:
                break
            if deadline is not None and callable(score_pairs_before):
                batch_scores = score_pairs_before(pairs, deadline.remaining, estimated)
                if batch_scores is None:
                    break
            else:
                batch_scores = self.scorer.score_pairs(pairs)
            if deadline is not None:
                observed = deadline.clock() - batch_started
                deadline.longest_batch_seconds[scorer_identity] = max(
                    observed, deadline.longest_batch_seconds.get(scorer_identity, 0.0),
                )
            # The real Transformers scorer exposes the per-batch truncation count; a test double
            # without that field counts as 0.
            self.last_truncated_pair_count += int(
                getattr(self.scorer, "last_truncated_pair_count", 0)
            )
            for name, seconds in getattr(self.scorer, "last_timing_seconds", {}).items():
                self.last_timing_seconds[name] = self.last_timing_seconds.get(name, 0.0) + float(seconds)
            if len(batch_scores) != len(batch):
                raise ValueError("pair scorer returned an unexpected score count")
            if any(not math.isfinite(score) for score in batch_scores):
                raise ValueError("pair scorer returned a non-finite score")
            yield [float(score) for score in batch_scores]


def rank_scored_candidates(
    candidates: Sequence[DocumentChunk],
    scores: Sequence[float],
    *,
    top_k: int | None = None,
) -> list[RerankedChunk]:
    """Sort precomputed Learned scores so budget experiments can reuse a single model forward pass."""

    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have the same length")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("scores must be finite")
    effective_top_k = len(candidates) if top_k is None else top_k
    if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int) or effective_top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    indexed = list(enumerate(zip(candidates, scores), start=1))
    # Python 的稳定排序在同分时保留候选顺序。
    indexed.sort(key=lambda item: -item[1][1])
    return [
        RerankedChunk(
            chunk=chunk.model_copy(deep=True),
            rank=rank,
            relevance_score=score,
            original_rank=original_rank,
        )
        for rank, (original_rank, (chunk, score)) in enumerate(
            indexed[:effective_top_k], start=1
        )
    ]


def rerank_candidates(
    query: str, candidates: Sequence[RetrievedChunk | LexicalRetrievedChunk], reranker: LearnedReranker,
    *, passage_text: Callable[[DocumentChunk], str] | None = None, dense_rrf_weight: float = 0.0,
    final_top_k: int | None = None,
    trace_recorder: TraceRecorder | None = None,
) -> list[RerankedRetrievedChunk]:
    """统一基础与题项路径的重排、名次融合及来源回传，不追加模型评分。

    融合使用合并候选池的顺序，避免把不同文档内的第一名误当全库第一名；
    candidate_rank 和 lexical_rank 仍保留各召回来源的真实名次。中文到英文的
    PDF 回归出现退化，因此 CJK 查询保留重排器排序，不混入 Dense 名次。
    final_top_k 是调用方已验证的实际输出预算：混合名次把模型首位挤出时仅在边界补回，
    不置顶、不扩额；完整追踪排序与最终截取共用这一边界。未指定则只返回融合排序。
    时间不足时先排已完成评分的前缀，未评分候选按原召回顺序接在其后。
    """
    try:
        ranked = reranker.rerank(query, [hit.chunk for hit in candidates], passage_text=passage_text)
    except Exception as exc:
        raise RerankerError('learned reranker failed') from exc
    return merge_candidate_ranks(query, candidates, ranked, dense_rrf_weight=dense_rrf_weight,
                                 final_top_k=final_top_k, trace_recorder=trace_recorder)


def merge_candidate_ranks(
    query: str, candidates: Sequence[RetrievedChunk | LexicalRetrievedChunk], ranked: list[RerankedChunk],
    *, dense_rrf_weight: float, final_top_k: int | None, trace_recorder: TraceRecorder | None,
) -> list[RerankedRetrievedChunk]:
    """在已评分前缀上融合名次，未评分候选按原序补位，并保留真实来源。"""
    by_id = {hit.chunk.chunk_id: hit for hit in candidates}
    if dense_rrf_weight and not has_cjk(query):
        model_first = ranked[0] if ranked else None
        positions = {hit.chunk.chunk_id: rank for rank, hit in enumerate(candidates, 1)}
        ranked.sort(key=lambda hit: dense_rrf_score(
            positions[hit.chunk.chunk_id], hit.rank, dense_rrf_weight), reverse=True)
        # 保留已入选候选的顺序。权重为1表示显式纯Dense排序，不添加模型席位。
        if model_first is not None and final_top_k is not None and dense_rrf_weight < 1:
            position = ranked.index(model_first)
            if position >= final_top_k:
                ranked.insert(final_top_k - 1, ranked.pop(position))
    results = []
    for rank, hit in enumerate(ranked, 1):
        source = by_id[hit.chunk.chunk_id]
        dense = isinstance(source, RetrievedChunk)
        results.append(RerankedRetrievedChunk(
            chunk=hit.chunk, rank=rank, reranker_score=hit.relevance_score,
            candidate_rank=source.rank if dense else None,
            similarity_score=source.similarity_score if dense else None,
            lexical_rank=None if dense else source.rank,
        ))
    if len(ranked) < len(candidates):
        safe_record(
            resolve_recorder(trace_recorder), "rerank.budget_limited",
            input_count=len(candidates), scored_count=len(ranked),
        )
        for rank, source in enumerate(candidates[len(ranked):], start=len(ranked) + 1):
            dense = isinstance(source, RetrievedChunk)
            results.append(RerankedRetrievedChunk(
                chunk=source.chunk.model_copy(deep=True), rank=rank, reranker_score=None,
                candidate_rank=source.rank if dense else None,
                similarity_score=source.similarity_score if dense else None,
                lexical_rank=None if dense else source.rank,
            ))
    return results


def _zero_scorer_timings() -> dict[str, float]:
    """Initial per-stage scorer timings; every thread gets its own copy on first read."""

    return {
        "untruncated_tokenization": 0.0,
        "model_tokenization": 0.0,
        "model_forward": 0.0,
        "score_postprocess": 0.0,
    }


class TransformersCrossEncoderScorer:
    """Compute Cross-Encoder logits with a Hugging Face Sequence Classification model."""

    # Truncation count and timings of the most recent batch are isolated per thread; the caller
    # reads them on the same thread right afterwards.
    last_truncated_pair_count = PerThread(int)
    last_timing_seconds = PerThread(_zero_scorer_timings)

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        dtype: str = "float32",
        max_length: int = 512,
        inference_mode: bool = False,
    ) -> None:
        """Load the frozen model; the device and truncation length must be recorded explicitly by the experiment manifest."""

        if not model_name.strip():
            raise ValueError("model_name must not be blank")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        if dtype != "float32":
            # 已验收的评分使用 float32；改变设备分配不隐式改变模型精度。
            raise ValueError("dtype must be float32 in the promoted runtime")
        effective_device = resolve_model_device(device)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = effective_device
        self.dtype = dtype
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        # The Tokenizer stays on CPU; only the encoded batch is moved to the model device before
        # the forward pass.
        self.model.to(device=self.device, dtype=torch.float32)
        self.model.eval()
        self._torch = torch
        # A fast tokenizer mutates internal state when truncation/padding settings change, so
        # concurrent calls raise "Already borrowed"; tokenization and the forward pass run serially
        # for the whole batch, which also keeps the counters intact.
        self._lock = threading.Lock()
        self.forward_passes = 0
        self.last_truncated_pair_count = 0
        self.inference_mode = inference_mode
        # Only the stage timings of the most recent batch are kept, per thread, to locate
        # bottlenecks in performance experiments; they take no part in scoring or ranking.
        self.last_timing_seconds = _zero_scorer_timings()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Run one forward pass over a single batch and return the raw logits; concurrent calls are
        serialized batch by batch."""

        with self._lock:
            scores = self._score_pairs_locked(pairs)
        assert scores is not None
        return scores

    def score_pairs_before(
        self, pairs: Sequence[tuple[str, str]], remaining: Callable[[], float], estimated: float,
    ) -> list[float] | None:
        """只用超出预计批耗时的余量等待共享模型；前向已经启动时同步等其完成。"""
        wait_seconds = remaining() - estimated
        if wait_seconds <= 0 or not self._lock.acquire(timeout=wait_seconds):
            return None
        try:
            if remaining() <= estimated:
                return None
            return self._score_pairs_locked(pairs, can_forward=lambda: remaining() > estimated)
        finally:
            self._lock.release()

    def _score_pairs_locked(
        self, pairs: Sequence[tuple[str, str]], *, can_forward: Callable[[], bool] | None = None,
    ) -> list[float] | None:
        """在模型锁内完成编码和打分；耗尽余量时不再发起模型前向。"""

        if not pairs:
            self.last_truncated_pair_count = 0
            return []
        # First obtain the untruncated length for observability only; reaching the limit must never
        # be misreported as truncation.
        tokenization_started = time.perf_counter()
        untruncated = self.tokenizer(
            list(pairs),
            padding=False,
            truncation=False,
        )
        self.last_timing_seconds["untruncated_tokenization"] = (
            time.perf_counter() - tokenization_started
        )
        self.last_truncated_pair_count = sum(
            len(input_ids) > self.max_length
            for input_ids in untruncated["input_ids"]
        )
        tokenization_started = time.perf_counter()
        inputs = self.tokenizer(
            list(pairs),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        self.last_timing_seconds["model_tokenization"] = time.perf_counter() - tokenization_started
        if can_forward is not None and not can_forward():
            return None
        forward_started = time.perf_counter()
        # inference_mode only removes autograd metadata; the model, inputs and float32 logits stay
        # unchanged.
        context = self._torch.inference_mode if self.inference_mode else self._torch.no_grad
        with context():
            logits = self.model(**inputs, return_dict=True).logits.view(-1).float()
        self.last_timing_seconds["model_forward"] = time.perf_counter() - forward_started
        self.forward_passes += 1
        postprocess_started = time.perf_counter()
        scores = logits.cpu().tolist()
        self.last_timing_seconds["score_postprocess"] = time.perf_counter() - postprocess_started
        return scores


class DenseRerankerRetriever:
    """Execute Original Dense Candidate Generation followed by final retrieval with the Learned Reranker."""

    retrieval_strategy = "dense_reranker"

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        reranker: LearnedReranker,
        *,
        candidate_pool_k: int = 20,
        reranker_input_k: int = 20,
        final_top_k: int = 5,
        trace_recorder: TraceRecorder | None = None,
        passage_text: Callable[[DocumentChunk], str] | None = None,
        dense_rrf_weight: float = 0.0,
    ) -> None:
        """Freeze the layered contract of candidate pool, Reranker input and final depth.

        ``trace_recorder`` is optional (default None): it only observes retrieval.dense.* and rerank.* events and does not
        affect candidates, ordering, scores, exceptions or logging (PROJECT_SPEC §12.5).
        `passage_text` 只影响交叉编码器的输入，检索结果仍携带原文和来源。
        `dense_rrf_weight` 为零时沿用模型排序；非零时仅对非 CJK 全库查询融合两路名次。
        """

        for value, name in (
            (candidate_pool_k, "candidate_pool_k"),
            (reranker_input_k, "reranker_input_k"),
            (final_top_k, "final_top_k"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if reranker_input_k > candidate_pool_k:
            raise ValueError("reranker_input_k must not exceed candidate_pool_k")
        if final_top_k > reranker_input_k:
            raise ValueError("final_top_k must not exceed reranker_input_k")
        if not 0 <= dense_rrf_weight <= 1:
            raise ValueError("dense_rrf_weight must be between 0 and 1")
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.candidate_pool_k = candidate_pool_k
        self.reranker_input_k = reranker_input_k
        self.final_top_k = final_top_k
        self.passage_text = passage_text
        self.dense_rrf_weight = dense_rrf_weight
        # Public attribute: callers (including the B2 trace comparison experiment) may swap the
        # recorder between two retrieve calls. When one instance serves concurrent requests, use
        # tracing.trace_scope instead of replacing this attribute.
        self.trace_recorder = trace_recorder

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        document_id: str | None = None,
    ) -> list[RerankedRetrievedChunk]:
        """先从指定文档或全库召回候选，再使用同一重排流程。"""

        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("query must not be empty or whitespace")
        effective_top_k = self.final_top_k if top_k is None else top_k
        if (
            isinstance(effective_top_k, bool)
            or not isinstance(effective_top_k, int)
            or effective_top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k > self.reranker_input_k:
            raise ValueError("top_k must not exceed reranker_input_k")

        # This call pins a single recorder: an explicitly injected one wins, otherwise the recorder
        # installed by ``tracing.trace_scope`` for the current request is used. When it is None no
        # payload is built below, so the cost matches an untraced run.
        recorder = resolve_recorder(self.trace_recorder)
        full_ranking = getattr(recorder, "full_ranking", False)
        safe_record(recorder, "retrieval.dense.started")
        candidates = (
            self.dense_retriever.retrieve(query, top_k=self.candidate_pool_k)
            if document_id is None else self.dense_retriever.retrieve(
                query, top_k=self.candidate_pool_k, document_id=document_id,
            )
        )
        if recorder is not None:
            # Record only IDs and the raw float32 similarity, never the chunk body.
            safe_record(
                recorder,
                "retrieval.dense.completed",
                candidate_count=len(candidates),
                candidates=[
                    {
                        "rank": item.rank,
                        "chunk_id": item.chunk.chunk_id,
                        "similarity_score": item.similarity_score,
                    }
                    for item in candidates
                ],
            )
        selected = candidates[: self.reranker_input_k]
        candidate_ids = [item.chunk.chunk_id for item in selected]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("dense candidates must have unique chunk IDs")

        safe_record(recorder, "rerank.started")
        started = time.perf_counter()
        reranked = rerank_candidates(
            query, selected, self.reranker, passage_text=self.passage_text,
            dense_rrf_weight=self.dense_rrf_weight if document_id is None else 0.0,
            final_top_k=effective_top_k,
            trace_recorder=recorder,
        )
        latency = time.perf_counter() - started
        results = reranked[:effective_top_k]
        scored_count = sum(item.reranker_score is not None for item in reranked)
        logger.info(
            "retrieval completed",
            extra={
                "retrieval_strategy": self.retrieval_strategy,
                "candidate_count": len(candidates),
                "reranker_enabled": True,
                "reranker_input_count": len(selected),
                "reranker_scored_count": scored_count,
                "reranker_output_count": len(results),
                "reranker_latency": latency,
                "reranker_truncated_pair_count": self.reranker.last_truncated_pair_count,
            },
        )
        if recorder is not None:
            # truncated_pair_count is one value for the whole batch; results are recorded with ID
            # and score by reranked rank.
            safe_record(
                recorder,
                "rerank.completed",
                input_count=len(selected),
                output_count=len(results),
                truncated_pair_count=self.reranker.last_truncated_pair_count,
                results=[
                    {
                        "rank": item.rank,
                        "chunk_id": item.chunk.chunk_id,
                        "candidate_rank": item.candidate_rank,
                        "reranker_score": item.reranker_score,
                    }
                    for item in results
                ],
                **({"ranking": [
                    {"chunk_id": item.chunk.chunk_id, "document_id": item.chunk.document_id}
                    for item in reranked
                ]} if full_ranking else {}),
            )
        return results
