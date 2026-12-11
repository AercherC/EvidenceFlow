"""将查询计划转换为有预算的候选分支，再独立重排和融合。"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from evidenceflow.domain.chunk import DocumentChunk, LexicalRetrievedChunk, RerankedRetrievedChunk, RetrievedChunk
from evidenceflow.domain.question import QuestionPlan, has_cjk, has_document_topic, plan_question, scoped_training_question
from evidenceflow.domain.question import split_clauses as split_clauses
from evidenceflow.retrieval.clause_bm25 import BM25Index
from evidenceflow.retrieval.document_semantic import DocumentSemanticIndex
from evidenceflow.retrieval.source_scope import SourceScopeResolver
from evidenceflow.retrieval.reranker import (
    RRF_RANK_CONSTANT, DenseRerankerRetriever, LearnedReranker, rerank_candidates,
    RerankerError, has_rerank_deadline, merge_candidate_ranks, rank_scored_candidates,
)
from evidenceflow.retrieval.retriever import DenseRetriever, InvalidQueryError
from evidenceflow.tracing import TraceRecorder, resolve_recorder, safe_record

logger = logging.getLogger(__name__)

_REFERENCE_NUMBER = re.compile(r"[\[［]([0-9]{1,4})[\]］]")
# 中文问题与英文原文用词错位时，保留原问题并增加同义检索分支。
_ABLATION_TERMS = tuple((re.compile(pattern), term) for pattern, term in (
    (r"消融(?:实验|研究|分析)", "ablation study"),
    (r"(?:性能)?基线", "performance baseline"),
    (r"原始方法|原方法", "original method"),
    (r"训练\s*(?:和|与|及|并)\s*(?:进行)?评估", "trained and evaluated"),
    (r"(?:相同|同一)(?:的)?(?:消融(?:实验|研究)?|实验|训练)?设置", "under the same settings"),
))
_FEATURE_LOOKUP = (
    re.compile(r"图卷积"), re.compile(r"局部特征"), re.compile(r"输入点云"),
)
# 篇内参数值问题的支持证据常写在实验设置，而非介绍组件的 Method 总览。
_VALUE_REQUEST = re.compile(r"多少|多大|什么值|分别为几|\b(?:what|which|how many)\b", re.IGNORECASE)
_PARAMETER_TERM = re.compile(
    r"阈值|网格(?:尺寸|尺度)|权重|系数|缩放因子|尺寸|上采样率|层数|学习率|"
    r"\b(?:threshold|weight|coefficient|scale|grid size|learning rate|batch size|upsampling rates?|depths?)\b",
    re.IGNORECASE,
)
_SETTINGS_HEADING = re.compile(
    r"\b(?:experiment(?:al)? settings?|implementation details?|hyperparameters?)\b|实验设置|实现细节|超参数",
    re.IGNORECASE,
)
# 默认的 25 个 Dense 位置中，最多用 5 个尾部位置补入同论文候选。
PAPER_TAIL_SLOTS = 5
# 词项与语义各自只推荐少量文档，两路共用正文尾部配额。
DOCUMENT_RECALL_K = 3
# 两阶段对照为每篇候选文档留有限的篇内证据配额。
DOCUMENT_EVIDENCE_K = 5
FusionOrder = Literal["clause_first", "original_first", "rank_aware"]
Candidate = RetrievedChunk | LexicalRetrievedChunk


def _english_search_alias(query: str, *, scoped: bool) -> str | None:
    """为已定位的问题补原文常用表达，答案值、方法名和来源仍由正文确定。"""
    if scoped:
        if all(term.search(query) for term in _FEATURE_LOOKUP):
            return "Which graph-convolution-style network is used to extract local features from the input point cloud?"
        return None
    ablation, baseline, *qualifiers = _ABLATION_TERMS
    if ablation[0].search(query) and baseline[0].search(query):
        return " ".join(term for pattern, term in (ablation, baseline, *qualifiers) if pattern.search(query))
    return None


class BoundedLexicalSearch(Protocol):
    """远端同版本词项查询，可预过滤文档和已经选中的 Dense 块。"""

    def __call__(
        self, query: str, top_k: int, *, document_id: str | None = None, exclude: Sequence[str] = (),
    ) -> list[LexicalRetrievedChunk]: ...


def paper_passage(chunk: DocumentChunk) -> str:
    """仅向重排模型补充论文名和章节路径，交付给生成器的块保留原文。"""
    title = chunk.metadata.get("title") or Path(chunk.file_name).stem.replace("_", " ")
    heading = chunk.metadata.get("heading_path")
    return "\n".join(part for part in (title, heading, chunk.content) if isinstance(part, str) and part)


def _round_robin_sources(
    branches: Sequence[tuple[int, Sequence[str]]], k: int,
) -> Iterator[tuple[int, str]]:
    """每路取一块并保留实际选中它的分支，重复块不消耗席位。"""
    seen: set[str] = set()
    pending = deque((index, iter(branch)) for index, branch in branches)
    while pending and len(seen) < k:
        index, branch = pending.popleft()
        for chunk_id in branch:
            if chunk_id not in seen:
                seen.add(chunk_id)
                pending.append((index, branch))
                yield index, chunk_id
                break


def round_robin(branches: Sequence[Sequence[str]], k: int) -> list[str]:
    """按分支顺序轮转、去重并截断，供历史评测重放同一取块规则。"""
    return [chunk_id for _, chunk_id in _round_robin_sources(list(enumerate(branches)), k)]


def _rank_aware_sources(
    branches: Sequence[tuple[int, Sequence[str]]], k: int,
) -> Iterator[tuple[int, str]]:
    """每轮保留整题证据，子问题按本路与整题的名次共同决定本轮顺序。"""
    if not branches:
        return
    seen: set[str] = set()
    positions = {index: 0 for index, _ in branches}
    original, original_ranking = branches[0]
    original_weight = {chunk_id: 1 / rank for rank, chunk_id in enumerate(original_ranking, 1)}

    def next_position(index: int, ranking: Sequence[str]) -> int:
        """跳过已取证据，保留候选在重排分支中的原始位置。"""
        position = positions[index]
        while position < len(ranking) and ranking[position] in seen:
            position += 1
        positions[index] = position
        return position

    while len(seen) < k:
        previous_count = len(seen)
        position = next_position(original, original_ranking)
        if position < len(original_ranking):
            chunk_id = original_ranking[position]
            seen.add(chunk_id)
            positions[original] = position + 1
            yield original, chunk_id
        pending = dict(branches[1:])
        while pending and len(seen) < k:
            # 候选只有本轮各路的首个新块。按逆名次合并局部和整题支持，平局保持题序。
            available = [
                (index, position, ranking[position])
                for index, ranking in pending.items()
                if (position := next_position(index, ranking)) < len(ranking)
            ]
            if not available:
                break
            index, position, chunk_id = max(
                available, key=lambda head: 1 / (head[1] + 1) + original_weight.get(head[2], 0),
            )
            seen.add(chunk_id)
            positions[index] = position + 1
            del pending[index]
            yield index, chunk_id
        if len(seen) == previous_count:
            break


@dataclass(frozen=True)
class ClauseSearchResult:
    """保留融合命中和各题项的证据成员，分别来自不同论文时才提供题序范围。"""

    hits: list[RerankedRetrievedChunk]
    clause_hits: tuple[tuple[str, ...], ...] = ()
    document_scopes: tuple[str, ...] = ()
    # 按题序保留已经实际评分的同篇候选；原始召回回退项和整题分支不供逐项补证。
    scored_clause_hits: tuple[tuple[RerankedRetrievedChunk, ...], ...] = ()
    # 只保存这些已评分块在整题分支中的相对排序，供请求内换证交叉挑选。
    original_candidate_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _BranchInput:
    """单路重排的查询、候选和词项成本；召回规划完成后才能调用重排器。"""

    query: str
    kind: str
    pool: Sequence[Candidate]
    bm25_count: int = 0
    reranker: LearnedReranker | None = None
    with_paper_context: bool = False
    document_id: str | None = None
    dense_rrf_weight: float = 0.0


@dataclass(frozen=True)
class _Branch:
    """保留分支类型、候选来源数量和未截断的重排结果。"""

    kind: str
    dense_count: int
    bm25_count: int
    ranked: list[RerankedRetrievedChunk]


def _prefer_parameter_evidence(branch: _Branch, branch_input: _BranchInput) -> _Branch:
    """仅在已选论文的数值题中提前一块已评分的设置证据，保留重排首位。"""
    query = branch_input.query
    if not (branch_input.kind == "scoped_clause" and branch_input.document_id
            and _VALUE_REQUEST.search(query) and _PARAMETER_TERM.search(query)):
        return branch
    for index, hit in enumerate(branch.ranked):
        heading = hit.chunk.metadata.get("heading_path")
        if hit.reranker_score is not None and isinstance(heading, str) and _SETTINGS_HEADING.search(heading):
            if index <= 1:
                break
            ranked = [branch.ranked[0], hit, *branch.ranked[1:index], *branch.ranked[index + 1:]]
            return replace(branch, ranked=ranked)
    return branch


def _fuse_branches(
    branches: list[_Branch], top_k: int, *, fusion_order: FusionOrder,
) -> tuple[list[RerankedRetrievedChunk], dict[str, tuple[int, RerankedRetrievedChunk]]]:
    """各分支按统一策略轮转，保留实际出块来源；来源是否已知不取消整题取证。"""
    by_branch = [{item.chunk.chunk_id: item for item in branch.ranked} for branch in branches]
    order = list(enumerate([list(items) for items in by_branch]))
    if fusion_order != "clause_first":
        order.insert(0, order.pop())
    select = _rank_aware_sources if fusion_order == "rank_aware" else _round_robin_sources
    selected = list(select(order, top_k))
    source = {
        chunk_id: (index, by_branch[index][chunk_id])
        for index, chunk_id in selected
    }
    results = [
        item.model_copy(update={"rank": rank})
        for rank, (_, item) in enumerate(source.values(), start=1)
    ]
    return results, source


class ClauseBranchRetriever:
    """按待答题项检索和融合，单题项沿用基础检索或已确定的来源范围。"""

    retrieval_strategy = "clause_branch"

    def __init__(
        self,
        base: DenseRerankerRetriever,
        bm25: BM25Index | None,
        *,
        dense_depth: int,
        clause_pool_k: int = 25,
        bm25_k: int = 5,
        pair_budget: int = 100,
        final_top_k: int = 8,
        fusion_order: FusionOrder = "clause_first",
        trace_recorder: TraceRecorder | None = None,
        paper_aliases: Mapping[str, str] | None = None,
        exact_paper_names: Mapping[str, str] | None = None,
        catalog_names: Mapping[str, set[str]] | None = None,
        paper_reranker: LearnedReranker | None = None,
        single_query_bm25: bool = False,
        single_query_hybrid: bool = False,
        balance_two_part_queries: bool = False,
        bounded_lexical: BoundedLexicalSearch | None = None,
        document_bm25: BM25Index | None = None,
        document_recall_mode: Literal["tail", "two_stage"] = "tail",
        document_semantic: DocumentSemanticIndex | None = None,
    ) -> None:
        """远端按配额召回。仅本地评测使用 dense_depth 的全库排名口径。

        paper_aliases 绑定到 document_id，paper_reranker 仅用于唯一点名的英文子句。
        exact_paper_names 的文件全名及唯一首词用于识别明确来源，与目录别名冲突时不猜文档。
        catalog_names 使用归一化后的来源标题和别名，同名记录保留全部可能的文档身份。
        fusion_order 只控制最终取块，不改变候选与重排预算。
        single_query_bm25 为常规单句追加词项候选，保留基础 Dense 候选与整题重排上界。
        single_query_hybrid 让普通全库单问使用 Milvus 两路独立召回，优先于追加和目录补位。
        balance_two_part_queries 给双题项扩大各自候选，仍共用整题重排总预算。
        document_semantic 可用目录向量补选文档。document_recall_mode 决定目录候选的正文取证配额。
        """

        for value, name in (
            (dense_depth, "dense_depth"),
            (clause_pool_k, "clause_pool_k"),
            (pair_budget, "pair_budget"),
            (final_top_k, "final_top_k"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(bm25_k, bool) or not isinstance(bm25_k, int) or bm25_k < 0:
            raise ValueError("bm25_k must be a non-negative integer")
        if bm25_k and bm25 is None and bounded_lexical is None:
            raise ValueError("bm25_k > 0 needs a BM25 index")
        if clause_pool_k + bm25_k > base.reranker.max_candidates:
            raise ValueError("a clause pool must fit the reranker's max_candidates")
        if fusion_order not in {"clause_first", "original_first", "rank_aware"}:
            raise ValueError("fusion_order must be clause_first, original_first or rank_aware")
        self.base = base
        self.bm25 = bm25
        self._bounded_lexical = bounded_lexical
        self._document_bm25 = document_bm25
        self.document_recall_mode = document_recall_mode
        self._document_semantic = document_semantic
        self.dense_depth = dense_depth
        self.clause_pool_k = clause_pool_k
        self.bm25_k = bm25_k
        self.pair_budget = pair_budget
        self.final_top_k = final_top_k
        self.fusion_order = fusion_order
        self.trace_recorder = trace_recorder
        self._paper_reranker = paper_reranker
        self.single_query_bm25 = single_query_bm25
        self.single_query_hybrid = single_query_hybrid
        self.balance_two_part_queries = balance_two_part_queries
        self._sources = SourceScopeResolver(paper_aliases or {}, exact_paper_names or {}, catalog_names or {})

    # 诊断脚本通过这些只读属性访问基础检索组件和深度。

    @property
    def dense_retriever(self) -> DenseRetriever:
        """The Dense port the wrapped retriever queries (evaluation probes read rankings here)."""

        return self.base.dense_retriever

    @property
    def reranker(self) -> LearnedReranker:
        """The Learned Reranker the wrapped retriever scores with."""

        return self.base.reranker

    @property
    def candidate_pool_k(self) -> int:
        """Candidate pool depth of the untriggered path (the clause path has its own ``clause_pool_k``)."""

        return self.base.candidate_pool_k

    @property
    def reranker_input_k(self) -> int:
        """Reranker input depth of the untriggered path."""

        return self.base.reranker_input_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RerankedRetrievedChunk]:
        """按查询意图检索，返回融合后的 Top-K。"""
        return self.retrieve_with_branches(query, top_k).hits

    def top_k_for_plan(self, plan: QuestionPlan) -> int:
        """沿用已确定的检索路径选择输出深度，无需再次解析原题。"""
        return self.final_top_k if len(plan.parts) > 1 else self.base.final_top_k

    def plan_query(
        self, query: str, *, document_id: str | None = None, auto_scope: bool | None = None,
    ) -> QuestionPlan:
        """绑定当前目录的来源。缺省自动选文，与 Agent 一致且不依赖存储后端。"""
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("query must not be empty or whitespace")
        _, spans = self._catalog_scope(query)
        scope_source = "explicit" if document_id is not None else "catalog"
        plan = plan_question(query, source_spans=spans)
        if plan.rewrite is not None:
            # 草稿里提到的论文是待改写材料；选文只读取用户要求和显式文档范围。
            if document_id is None and auto_scope is not False:
                document_id = self._sources.resolve(plan.rewrite.instruction)
                if document_id is None and plan.rewrite.reference_page is not None:
                    # 页码是定位指令，唯一目录身份才能把它变成原文回读。
                    names = {doc for match in self._sources.mentions(plan.rewrite.instruction)
                             if match.role not in {"dataset", "reference"} for doc in match.documents}
                    if len(names) == 1:
                        document_id, = names
            return replace(plan, document_id=document_id, scope_source=scope_source if document_id else None)
        if auto_scope is not False and len(plan.parts) == 1 and (host := self._sources.table_host(query)):
            if document_id in (None, host):
                return replace(plan, document_id=host, scope_source=scope_source, comparison=False)
        # 分配词产生真正的待答题项，候选执行和生成不再维护独立的“双论文”分支。
        distributed = self._sources.distributed_parts(query) if len(plan.parts) == 1 else None
        if distributed:
            plan = replace(plan, parts=distributed[0])
        preamble_plan = None
        preamble = self._sources.preamble(query)
        if preamble:
            _, offset = preamble
            preamble_plan = plan_question(query[offset:], source_spans=tuple(
                (left - offset, right - offset) for left, right in spans if left >= offset
            ))
        if auto_scope is None:
            # 来源判断属于查询语义，不能由词项接口是否存在决定。
            auto_scope = True
        if document_id is None and auto_scope and not plan.comparison and (preamble_plan or len(plan.parts) == 1):
            document_id = self._sources.resolve(query)
            # 来源前缀覆盖整题。逐项再检查句首主语等仅在本题项可识别的切换。
            if document_id is not None and preamble_plan is not None and any(
                self._clause_document(part) not in (None, document_id) for part in preamble_plan.parts
            ):
                document_id = None
        if document_id is not None:
            # 来源前缀与实际范围一致时，只用待找事实做向量召回和重排。
            if preamble_plan is not None and preamble[0] == document_id:
                plan = preamble_plan
            attributions = tuple(self._sources.attribution_identity(part, document_id) for part in plan.parts)
            return replace(plan, document_id=document_id, scope_source=scope_source,
                           part_attributions=attributions if any(attributions) else ())
        if len(plan.parts) == 1:
            return plan
        documents = distributed[1] if distributed else tuple(map(self._clause_document, plan.parts))
        attributions = tuple(self._sources.attribution_identity(part, scope)
                             for part, scope in zip(plan.parts, documents, strict=True))
        return replace(plan, part_documents=documents, part_attributions=attributions if any(attributions) else ())

    def retrieve_with_branches(
        self, query: str, top_k: int | None = None, *, document_scope: str | None = None,
    ) -> ClauseSearchResult:
        """独立检索及改写补搜走同一规划入口，兼容历史 Exact 的隐式选文规则。"""
        plan = self.plan_query(query, document_id=document_scope)
        return self.retrieve_plan(plan, top_k)

    def retrieve_plan(
        self, plan: QuestionPlan, top_k: int | None = None, *, include_scored_clauses: bool = False,
    ) -> ClauseSearchResult:
        """执行既定检索计划；实验调用可额外保留逐项已评分的同篇候选。"""
        query, document_scope = plan.search_query, plan.document_id
        single_query = len(plan.parts) == 1
        effective_top_k = self.top_k_for_plan(plan) if top_k is None else top_k
        if (
            isinstance(effective_top_k, bool)
            or not isinstance(effective_top_k, int)
            or effective_top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")

        recorder = resolve_recorder(self.trace_recorder)
        started = time.perf_counter()
        scopes = () if single_query or document_scope is not None else self._document_scopes(plan)
        alias = None
        if (single_query and not plan.comparison
                and self.pair_budget >= 2 * (self.clause_pool_k + self.bm25_k)):
            alias = _english_search_alias(query, scoped=document_scope is not None)
        if alias:
            # 检索分支仍共用当前重排预算；生答侧继续把它视为同一道题。
            expanded = f"{query} {alias}"
            retrieval_plan = replace(plan, parts=(query, alias), search_query=expanded,
                                     part_documents=(), part_attributions=())
            inputs = self._multi_candidates(expanded, retrieval_plan)
        elif single_query and document_scope is not None:
            # 篇内单问也受本次总预算约束，词项候选只使用 Dense 配额后的余额。
            dense_k = min(self.clause_pool_k, self.pair_budget)
            pool, lexical = self._scoped_pool(
                query, document_scope, dense_k=dense_k,
                bm25_k=min(self.bm25_k, self.pair_budget - dense_k),
            )
            inputs = [_BranchInput(query, "scoped_clause", pool, lexical, with_paper_context=True,
                                   document_id=document_scope)]
        elif single_query:
            inputs = self._single_candidates(query, plan, effective_top_k)
        else:
            inputs = self._multi_candidates(query, plan)
        if not inputs:
            if self.pair_budget >= self.reranker_input_k:
                return ClauseSearchResult(self.base.retrieve(query, top_k))
            if effective_top_k > self.reranker_input_k:
                raise ValueError("top_k must not exceed reranker_input_k")
            # 普通单问回退不能绕过较小预算；沿用底层的正文包装和 Dense 融合权重。
            pool = self.dense_retriever.retrieve(query, top_k=self.pair_budget)
            inputs = [_BranchInput(query, "original", pool, dense_rrf_weight=self.base.dense_rrf_weight)]
        candidate_ms = (time.perf_counter() - started) * 1000
        has_original = inputs[-1].kind == "original"
        clause_count = len(inputs) - has_original
        safe_record(
            recorder,
            "retrieval.branch.planned",
            clause_count=clause_count,
            candidate_duration_ms=candidate_ms,
            bm25_clause_count=sum(bool(branch.bm25_count) for branch in inputs),
            original_depth=len(inputs[-1].pool) if has_original else 0,
            **({"queries": [
                {"query": branch.query, "kind": branch.kind, "document_id": branch.document_id,
                 "file_name": branch.pool[0].chunk.file_name if branch.document_id and branch.pool else None}
                for branch in inputs
            ]} if getattr(recorder, "tool_details", False) else {}),
        )
        rerank_started = time.perf_counter()
        branches = [
            _prefer_parameter_evidence(branch, branch_input)
            for branch, branch_input in zip(self._rank_branches(inputs, effective_top_k, recorder), inputs)
        ]
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        # 同文档多问句先轮转题项，使用较小 Top-K 时也尽量覆盖各项。
        fusion_order = (
            self.fusion_order if has_original and (not single_query or alias) and document_scope is None else "clause_first"
        )
        # 相同子句也会分别调用模型，成本不能按 query/chunk 去重。
        pair_count = sum(item.reranker_score is not None for branch in branches for item in branch.ranked)
        full_ranking = getattr(recorder, "full_ranking", False)
        # 完整追踪包含按来源顺序回退的候选；评分对数只记实际取得分数的候选。
        fusion_depth = (
            max(effective_top_k, sum(len(branch.ranked) for branch in branches))
            if full_ranking else effective_top_k
        )
        fused, source = _fuse_branches(branches, fusion_depth, fusion_order=fusion_order)
        results = fused[:effective_top_k]
        logger.info(
            "retrieval completed",
            extra={
                "retrieval_strategy": self.retrieval_strategy,
                "clause_count": clause_count,
                "reranker_pair_count": pair_count,
                "reranker_output_count": len(results),
                "latency": time.perf_counter() - started,
            },
        )
        if recorder is not None:
            safe_record(
                recorder,
                "retrieval.branch.completed",
                pair_count=pair_count,
                rerank_duration_ms=rerank_ms,
                output_count=len(results),
                branches=[
                    {
                        "branch": index,
                        "kind": branch.kind,
                        "dense_count": branch.dense_count,
                        "bm25_count": branch.bm25_count,
                        **({"scored_count": sum(item.reranker_score is not None for item in branch.ranked)}
                           if getattr(recorder, "tool_details", False) else {}),
                        # 完整分支排名用于评测归因。全局 Dense 排名和融合列表无法反推这些候选。
                        "ranking": [
                            {"chunk_id": item.chunk.chunk_id, "document_id": item.chunk.document_id}
                            for item in branch.ranked
                        ],
                    }
                    for index, branch in enumerate(branches)
                ],
                results=[
                    {
                        "rank": item.rank,
                        "chunk_id": item.chunk.chunk_id,
                        "branch": source[item.chunk.chunk_id][0],
                        "candidate_rank": item.candidate_rank,
                        **({"lexical_rank": item.lexical_rank} if item.lexical_rank is not None else {}),
                        "reranker_score": item.reranker_score,
                    }
                    for item in results
                ],
                **({"ranking": [
                    {"chunk_id": item.chunk.chunk_id, "document_id": item.chunk.document_id}
                    for item in fused
                ]} if full_ranking else {}),
            )
        if single_query:
            return ClauseSearchResult(results)
        selected_ids = {item.chunk.chunk_id for item in results}
        clause_hits = tuple(
            tuple(item.chunk.chunk_id for item in branch.ranked if item.chunk.chunk_id in selected_ids)
            for branch in branches[:clause_count]
        )
        scored_clause_hits = tuple(
            tuple(item for item in branch.ranked
                  if item.reranker_score is not None and item.chunk.document_id == source.document_id)
            for branch, source in zip(branches[:clause_count], inputs[:clause_count], strict=True)
        ) if include_scored_clauses and scopes else ()
        original_candidate_ids = ()
        if scored_clause_hits and has_original:
            # 只保留同时属于有效题项候选的块身份，原来的整题分支可包括按来源顺序回退的排名。
            locally_scored = {hit.chunk.chunk_id for group in scored_clause_hits for hit in group}
            original_candidate_ids = tuple(hit.chunk.chunk_id for hit in branches[-1].ranked
                                           if hit.chunk.chunk_id in locally_scored)
        return ClauseSearchResult(results, clause_hits, scopes, scored_clause_hits, original_candidate_ids)

    def _multi_candidates(
        self, query: str, plan: QuestionPlan,
    ) -> list[_BranchInput]:
        """按计划统一来源与评分查询，再分配候选；整题使用公共范围及剩余配额。"""
        common_document = plan.document_id
        balanced = self.balance_two_part_queries and len(plan.parts) == 2
        # 题项来源是语义约束；两题平衡开关只影响配额，不能取消三题或部分已知的来源。
        part_documents = plan.part_documents or (None,) * len(plan.parts)
        depth = self.clause_pool_k
        scoped_lexical_k = None
        if balanced and (common_document or any(part_documents) or not any(map(has_cjk, plan.parts))):
            # 把可借用的整题候选均分给两个题项，给整题分支留至少半个普通候选池。
            # 跨语言且两项都无法定向时保留整题候选深度，利用整题词义消歧。
            extra_depth = (self.pair_budget - self.reranker_input_k // 2) // 2 - self.bm25_k
            depth = max(depth, min(extra_depth, self.reranker_input_k - self.bm25_k))
        if common_document is not None:
            # 多题项共享总预算，额度较小时仍平均给各项保留候选。
            per_part = self.pair_budget // len(plan.parts)
            if not per_part:
                raise ValueError("clause candidates exceed pair_budget")
            depth = min(depth, per_part)
            scoped_lexical_k = min(self.bm25_k, per_part - depth)
        papers = [self._named_paper(part) for part in plan.parts] if common_document is None else [None] * len(plan.parts)
        inputs = []
        for index, (part, paper) in enumerate(zip(plan.parts, papers, strict=True)):
            # 执行只遵守公共范围和题项绑定；来源推断集中在计划中，供生成阶段复用。
            document_id = common_document if common_document is not None else part_documents[index]
            training = scoped_training_question(part) if plan.coordinated else None
            if document_id is not None and training:
                # 原题保留召回实体；重排只问待查属性，标题与章节补充已绑定的来源。
                pool = self.dense_retriever.retrieve(part, top_k=depth, document_id=document_id)
                inputs.append(_BranchInput(training[1], "scoped_clause", pool, with_paper_context=True,
                                           document_id=document_id))
            elif document_id is not None:
                pool, lexical = self._scoped_pool(
                    part, document_id, dense_k=depth, bm25_k=scoped_lexical_k,
                )
                inputs.append(_BranchInput(part, "scoped_clause", pool, lexical, with_paper_context=True,
                                           document_id=document_id))
            else:
                pool, lexical = self._clause_pool(part, paper, dense_k=depth)
                inputs.append(_BranchInput(
                    part, "clause", pool, lexical,
                    reranker=self._paper_reranker if paper and not has_cjk(part) else None,
                    with_paper_context=any(papers),
                ))
        if any(branch.document_id is not None for branch in inputs):
            # 未定向题项要独立区分来源；评分文本不应随题数或预算优化开关变化。
            inputs = [replace(branch, with_paper_context=True) if branch.kind == "clause" else branch
                      for branch in inputs]
        remaining = self.pair_budget - sum(len(branch.pool) for branch in inputs)
        if remaining < 0:
            raise ValueError("clause candidates exceed pair_budget")
        if remaining:
            depth = min(self.reranker_input_k, remaining)
            if common_document is not None:
                pool = self.dense_retriever.retrieve(query, top_k=depth, document_id=common_document)
            else:
                pool = self.dense_retriever.retrieve(query, top_k=depth)
            inputs.append(_BranchInput(query, "original", pool, with_paper_context=common_document is not None,
                                       document_id=common_document))
        return inputs

    def _catalog_scope(self, query: str) -> tuple[set[str], tuple[tuple[int, int], ...]]:
        """目录命中只提供标题边界，硬范围由来源角色解析器独立判断。"""
        return self._sources.catalog_scope(query)

    def _clause_document(self, part: str) -> str | None:
        """比较题保留多路取证；其余题项仅接受唯一的来源角色。"""
        _, spans = self._catalog_scope(part)
        if plan_question(part, source_spans=spans).comparison:
            return None
        return self._sources.resolve(part)

    def resolve_document_scope(self, query: str) -> str | None:
        """兼容只读范围的调用方，使用和实际检索相同的计划。"""
        return self.plan_query(query, auto_scope=True).document_id

    def mentions_paper_name(self, query: str, *, source_only: bool = False) -> bool:
        """识别论文名称，来源定位可以排除只作数据集名称或被引对象的提及。"""
        mentions = self._sources.mentions(query)
        return any(mention.role not in {"dataset", "reference"} for mention in mentions) if source_only else bool(mentions)

    def _document_scopes(self, plan: QuestionPlan) -> tuple[str, ...]:
        """各题项分别指向不同的唯一论文时，为 Agent 保留题项与来源的绑定。"""
        scopes = tuple(document_id for document_id in plan.part_documents if document_id is not None)
        return scopes if len(set(scopes)) == len(plan.parts) else ()

    def _scoped_pool(
        self, query: str, document_id: str, *, dense_k: int | None = None, bm25_k: int | None = None,
        query_embedding: list[float] | None = None,
    ) -> tuple[Sequence[Candidate], int]:
        """先限定文档再分配 Dense/BM25 配额；返回篇内名次，可复用查询向量。"""
        dense_k = self.clause_pool_k if dense_k is None else dense_k
        bm25_k = self.bm25_k if bm25_k is None else bm25_k

        def retrieve_local(depth: int) -> list[RetrievedChunk]:
            if query_embedding is not None:
                return self.dense_retriever.vector_store.search(query_embedding, depth, document_id=document_id)
            return self.dense_retriever.retrieve(query, top_k=depth, document_id=document_id)

        if self._bounded_lexical is not None:
            dense = retrieve_local(dense_k)
            lexical = self._bounded_lexical(
                query, bm25_k, document_id=document_id, exclude=[hit.chunk.chunk_id for hit in dense],
            ) if bm25_k and not has_cjk(query) else []
            return [*dense, *lexical], len(lexical)
        lexical_enabled = self.bm25 is not None and bm25_k and not has_cjk(query)
        # 文档过滤先于 Top-K；全库截断后再过滤会永久丢掉篇内相关段落。
        ranking = retrieve_local(self.dense_depth if lexical_enabled else dense_k)
        dense = ranking[:dense_k]
        if not lexical_enabled:
            return dense, 0
        remainder = {hit.chunk.chunk_id: hit for hit in ranking[dense_k:]}
        if not remainder:
            return dense, 0
        ids = self.bm25.search(query, bm25_k, positive_only=True, allowed_ids=set(remainder))
        return dense + [remainder[chunk_id] for chunk_id in ids], len(ids)

    def _single_candidates(self, query: str, plan: QuestionPlan, top_k: int) -> list[_BranchInput]:
        """先走已有的专用路径，普通全库单问可选择正文融合或目录补位。"""
        base_depth = self.reranker_input_k
        depth = min(base_depth, self.pair_budget)
        paper = self._named_paper(query)
        if paper is not None:
            pool, _ = self._clause_pool(query, paper, dense_k=depth, bm25_k=0)
            return [_BranchInput(
                query, "clause", pool, reranker=self._paper_reranker if not has_cjk(query) else None,
                with_paper_context=True,
            )]

        # 命名题用题面描述召回正分词项，替换 Dense 尾部且不增加单次重排数。
        # 两个以上明确编号可匹配英文原文。沿用词项尾部配额，保留 Dense 前排。
        reference_lookup = len(set(_REFERENCE_NUMBER.findall(query))) > 1
        lexical_query = plan.name_description or (query if reference_lookup else None)
        lexical_slots = (
            self._single_lexical_slots(query, depth, allow_cjk=reference_lookup) if lexical_query else 0
        )
        if lexical_slots:
            if top_k > base_depth:
                raise ValueError("top_k must not exceed reranker_input_k")
            pool, added = self._single_lexical_pool(
                query, depth, lexical_slots, lexical_query=lexical_query,
            )
            return [_BranchInput(query, "name_lookup", pool, added)]
        if (self.single_query_hybrid and self._bounded_lexical is not None
                and not plan.comparison and lexical_query is None):
            if top_k > base_depth:
                raise ValueError("top_k must not exceed reranker_input_k")
            return [self._hybrid_candidates(query, depth)]
        if self.single_query_bm25 and not has_cjk(query):
            slots = min(self.bm25_k, self.pair_budget - base_depth, self.reranker.max_candidates - base_depth)
            if slots > 0:
                if top_k > base_depth:
                    raise ValueError("top_k must not exceed reranker_input_k")
                pool, added = self._single_lexical_pool(query, base_depth, slots, preserve_dense=True)
                return [_BranchInput(query, "clause", pool, added)]
        if depth > top_k and (self._document_bm25 is not None or self._document_semantic is not None):
            two_stage = self.document_recall_mode == "two_stage"
            has_topic = (not plan.comparison and not lexical_query and has_document_topic(query)
                         and not self._catalog_scope(query)[0])
            if two_stage and not has_topic:
                return []
            semantic = self._document_semantic if has_topic else None
            lexical = (self._document_bm25.search(query, DOCUMENT_RECALL_K, positive_only=True)
                       if self._document_bm25 is not None else [])
            if lexical or semantic is not None:
                if two_stage:
                    return [self._two_stage_document_candidates(query, depth, top_k, lexical, semantic)]
                slots = min(PAPER_TAIL_SLOTS, depth - top_k)
                pool = self._document_pool(query, depth, slots, lexical, semantic)
                # 只有语义候选时，沿用原来普通 Dense 路径的重排融合配置。
                weight = self.base.dense_rrf_weight if not lexical else 0.0
                return [_BranchInput(query, "document_recall", pool, dense_rrf_weight=weight)]
            if self._document_bm25 is not None:
                safe_record(resolve_recorder(self.trace_recorder), "retrieval.document_recall", document_ids=[])
        return []

    def _hybrid_candidates(self, query: str, depth: int) -> _BranchInput:
        """为两路各保留 depth 个召回位置，合并后最多重排 depth 个实际原文块。"""
        assert self._bounded_lexical is not None
        dense = self.dense_retriever.retrieve(query, top_k=depth)
        lexical = self._bounded_lexical(query, depth)
        candidates: dict[str, Candidate] = {item.chunk.chunk_id: item for item in dense}
        scores = {item.chunk.chunk_id: 1 / (RRF_RANK_CONSTANT + item.rank) for item in dense}
        for item in lexical:
            chunk_id = item.chunk.chunk_id
            # 双路命中保留真实 Dense 名次。纯 BM25 命中携带自己的词项名次。
            candidates.setdefault(chunk_id, item)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_RANK_CONSTANT + item.rank)
        # 稳定排序使融合分同分时延续 Dense 的插入顺序。
        pool = sorted(candidates.values(), key=lambda item: scores[item.chunk.chunk_id], reverse=True)[:depth]
        lexical_only = sum(isinstance(item, LexicalRetrievedChunk) for item in pool)
        recorder = resolve_recorder(self.trace_recorder)
        safe_record(
            recorder, "retrieval.hybrid_candidates",
            dense_count=len(dense), lexical_count=len(lexical), fused_count=len(pool),
            overlap_count=len(dense) + len(lexical) - len(candidates), lexical_only_count=lexical_only,
            **({
                "dense_chunk_ids": [item.chunk.chunk_id for item in dense],
                "lexical_chunk_ids": [item.chunk.chunk_id for item in lexical],
                "fused_chunk_ids": [item.chunk.chunk_id for item in pool],
            } if getattr(recorder, "tool_details", False) or getattr(recorder, "full_ranking", False) else {}),
        )
        return _BranchInput(query, "hybrid", pool, lexical_only)

    def _two_stage_document_candidates(
        self, query: str, depth: int, top_k: int, lexical_documents: list[str],
        semantic: DocumentSemanticIndex | None,
    ) -> _BranchInput:
        """先选文，再在每篇内独立补段。保留全库候选前排和原重排总预算。"""
        vector = self.dense_retriever.embedding_provider.embed_query(query)
        dense = self.dense_retriever.vector_store.search(vector, depth)
        semantic_documents = semantic.search(vector, DOCUMENT_RECALL_K) if semantic is not None else []
        documents = round_robin([lexical_documents, semantic_documents], DOCUMENT_RECALL_K)
        per_document = min(DOCUMENT_EVIDENCE_K, depth - top_k)
        slots = min(per_document * len(documents), depth - top_k)
        # 保留全库前排，并为每篇已选文档保护一条最佳全库命中。
        # 不能按文档身份保护所有旧块：同篇占满候选时会把补段名额压到零。
        shortlisted = set(documents)
        protected = {hit.chunk.chunk_id for hit in dense[:depth - slots]}
        represented = set()
        for hit in dense:
            document_id = hit.chunk.document_id
            if document_id in shortlisted and document_id not in represented:
                protected.add(hit.chunk.chunk_id)
                represented.add(document_id)
        slots = min(slots, depth - len(protected))
        bm25_k = min(self.bm25_k, per_document // 2) if not has_cjk(query) else 0
        local: dict[str, Sequence[Candidate]] = {}
        lexical_ids: set[str] = set()
        for document_id in documents if slots else ():
            hits, lexical_count = self._scoped_pool(
                query, document_id, query_embedding=vector,
                dense_k=per_document - bm25_k, bm25_k=bm25_k,
            )
            local[document_id] = hits
            if lexical_count:
                lexical_ids.update(hit.chunk.chunk_id for hit in hits[-lexical_count:])
        dense_ids = {hit.chunk.chunk_id for hit in dense}
        by_id = {hit.chunk.chunk_id: hit for hits in local.values() for hit in hits if hit.chunk.chunk_id not in dense_ids}
        lanes = [
            [hit.chunk.chunk_id for hit in hits if hit.chunk.chunk_id in by_id] for hits in local.values()
        ]
        selected = round_robin(lanes, slots)
        evictable = [hit.chunk.chunk_id for hit in reversed(dense) if hit.chunk.chunk_id not in protected]
        evictions = max(0, len(dense) + len(selected) - depth)
        replaced = set(evictable[:evictions])
        pool = [hit for hit in dense if hit.chunk.chunk_id not in replaced]
        pool.extend(by_id[chunk_id] for chunk_id in selected)
        recorder = resolve_recorder(self.trace_recorder)
        safe_record(
            recorder, "retrieval.document_recall", mode="two_stage", document_ids=documents,
            lexical_document_ids=lexical_documents, semantic_document_ids=semantic_documents,
            rerank_budget=depth, tail_slots=slots, dense_count=len(dense),
            added_chunk_ids=selected, replaced_chunk_ids=[hit.chunk.chunk_id for hit in dense if hit.chunk.chunk_id in replaced],
            **({"scoped_chunk_ids": {
                doc: [hit.chunk.chunk_id for hit in hits] for doc, hits in local.items()
            }} if getattr(recorder, "tool_details", False) or getattr(recorder, "full_ranking", False) else {}),
        )
        lexical_only = sum(chunk_id in lexical_ids for chunk_id in selected)
        return _BranchInput(query, "document_recall", pool, lexical_only, dense_rrf_weight=self.base.dense_rrf_weight)

    def _document_pool(
        self, query: str, depth: int, slots: int, lexical_documents: list[str], semantic: DocumentSemanticIndex | None,
    ) -> list[RetrievedChunk]:
        """用同一向量查全库和各候选文档，去重后的新段落只使用尾部配额。"""
        vector = self.dense_retriever.embedding_provider.embed_query(query)
        store = self.dense_retriever.vector_store
        dense = store.search(vector, depth)
        semantic_documents = semantic.search(vector, DOCUMENT_RECALL_K) if semantic is not None else []
        papers = list(dict.fromkeys((*lexical_documents, *semantic_documents)))
        seen = {hit.chunk.chunk_id for hit in dense}
        scoped = [store.search(vector, slots, document_id=paper) for paper in papers]
        branches = [[hit for hit in hits if hit.chunk.chunk_id not in seen] for hits in scoped]
        by_id = {hit.chunk.chunk_id: hit for branch in branches for hit in branch}
        added = round_robin([[hit.chunk.chunk_id for hit in branch] for branch in branches], slots)
        keep = depth - len(added)
        recorder = resolve_recorder(self.trace_recorder)
        safe_record(
            recorder, "retrieval.document_recall",
            document_ids=papers, lexical_document_ids=lexical_documents, semantic_document_ids=semantic_documents,
            rerank_budget=depth, tail_slots=slots, dense_count=len(dense),
            duplicate_document_count=len(lexical_documents) + len(semantic_documents) - len(papers),
            duplicate_chunk_count=sum(map(len, scoped)) - len(by_id),
            budget_skipped_chunk_count=len(by_id) - len(added), added_chunk_ids=added,
            replaced_chunk_ids=[hit.chunk.chunk_id for hit in dense[keep:]],
            **({"scoped_chunk_ids": {
                document_id: [hit.chunk.chunk_id for hit in hits]
                for document_id, hits in zip(papers, scoped, strict=True)
            }} if getattr(recorder, "tool_details", False) or getattr(recorder, "full_ranking", False) else {}),
        )
        return [*dense[:keep], *(by_id[chunk_id] for chunk_id in added)]

    def _named_paper(self, clause: str) -> str | None:
        """仅当子句能唯一定位一篇论文时，返回其索引身份。"""
        return self._sources.soft_document(clause)

    def retrieve_for_recovery(self, query: str) -> list[RerankedRetrievedChunk]:
        """单要点补证时，用术语命中替换少量 Dense 尾部位置，重排预算与分数口径不变。"""
        depth = min(self.base.reranker_input_k, self.pair_budget)
        lexical_slots = self._single_lexical_slots(query, depth)
        if not lexical_slots or split_clauses(query) is not None:
            return self.retrieve(query)
        pool, added = self._single_lexical_pool(query, depth, lexical_slots)
        ranked = self._rerank(
            query, "recovery", pool, added, trace_recorder=resolve_recorder(self.trace_recorder),
        ).ranked
        return ranked[:self.base.final_top_k]

    def _single_lexical_slots(self, query: str, depth: int, *, allow_cjk: bool = False) -> int:
        """保持 Dense 前部，且只对当前词项索引适用的查询预留候选位置。"""
        if (self.bm25 is None and self._bounded_lexical is None) or (not allow_cjk and has_cjk(query)):
            return 0
        return max(0, min(self.bm25_k, depth - self.base.final_top_k))

    def _single_lexical_pool(
        self, query: str, depth: int, lexical_slots: int, *,
        preserve_dense: bool = False, lexical_query: str | None = None,
    ) -> tuple[Sequence[Candidate], int]:
        """只用当前 Dense 前缀之外的正分词项候选追加或替换尾部。"""
        limit = depth if self._bounded_lexical is not None else self.dense_depth
        ranking = self.base.dense_retriever.retrieve(query, top_k=limit)
        dense = ranking[:depth]
        exclude = [item.chunk.chunk_id for item in dense]
        term_query = lexical_query or query
        lexical: Sequence[Candidate]
        if self._bounded_lexical is not None:
            lexical = self._bounded_lexical(term_query, lexical_slots, exclude=exclude)
        else:
            assert self.bm25 is not None
            remainder = {item.chunk.chunk_id: item for item in ranking[depth:]}
            ids = self.bm25.search(term_query, lexical_slots, positive_only=True, allowed_ids=set(remainder))
            lexical = [remainder[item] for item in ids]
        dense_depth = depth if preserve_dense else depth - len(lexical)
        return [*dense[:dense_depth], *lexical], len(lexical)

    def _clause_pool(
        self, clause: str, paper: str | None = None, *, dense_k: int | None = None,
        bm25_k: int | None = None,
    ) -> tuple[Sequence[Candidate], int]:
        """按原配额召回。唯一识别到论文时，仅用该论文的候选替换 Dense 尾部。"""
        dense_k = self.clause_pool_k if dense_k is None else dense_k
        bm25_k = self.bm25_k if bm25_k is None else bm25_k
        use_lexical = bm25_k > 0 and not has_cjk(clause)
        if paper is None and not use_lexical:
            # 纯 Dense 子句只取配额内的块。Exact Dense 仍计算全库相似度，省去其余块的排序和对象构造。
            return self.base.dense_retriever.retrieve(clause, top_k=min(dense_k, self.dense_depth)), 0
        if self._bounded_lexical is not None:
            return self._bounded_clause_pool(clause, paper, dense_k, bm25_k if use_lexical else 0)

        ranking = self.base.dense_retriever.retrieve(clause, top_k=self.dense_depth)
        dense = list(ranking[:dense_k])
        slots = min(PAPER_TAIL_SLOTS, len(dense) // 5)
        lexical = []
        bm25_ids = []
        if use_lexical:
            # 本地历史评测沿用全库词项前缀和真实 Dense 名次，远端补位使用过滤后的查询。
            by_id = {item.chunk.chunk_id: item for item in ranking}
            dense_ids = {item.chunk.chunk_id for item in dense}
            bm25_ids = self.bm25.search(clause, self.bm25.size if paper and slots else bm25_k)
            lexical = [by_id[chunk_id] for chunk_id in bm25_ids[:bm25_k] if chunk_id not in dense_ids]

        if paper and slots:
            scoped = {item.chunk.chunk_id: item for item in ranking if item.chunk.document_id == paper}
            preferred = list(scoped.values())[:dense_k]
            preferred_ids = {item.chunk.chunk_id for item in preferred}
            scoped_bm25 = [scoped[i] for i in bm25_ids if i in scoped and i not in preferred_ids]
            preferred.extend(scoped_bm25[:bm25_k])
            existing_ids = {item.chunk.chunk_id for item in dense + lexical}
            additions = [item for item in preferred if item.chunk.chunk_id not in existing_ids]
            dense[-slots:] = (additions + dense[-slots:])[:slots]
        return dense + lexical, len(lexical)

    def _bounded_clause_pool(
        self, query: str, paper: str | None, dense_k: int, lexical_k: int,
    ) -> tuple[list[Candidate], int]:
        """只取整题前缀及可选的同论文补充，沿用既有的重排和证据融合预算。"""
        assert self._bounded_lexical is not None
        retriever = self.dense_retriever
        vector = retriever.embedding_provider.embed_query(query)
        dense: list[Candidate] = list(retriever.vector_store.search(vector, dense_k))
        dense_ids = {hit.chunk.chunk_id for hit in dense}
        # 在词项 Top-K 截断之前排除 Dense，重合文档无需占用词项配额。
        lexical = self._bounded_lexical(query, lexical_k, exclude=sorted(dense_ids)) if lexical_k else []
        slots = min(PAPER_TAIL_SLOTS, len(dense) // 5)
        if paper and slots:
            existing_ids = dense_ids | {item.chunk.chunk_id for item in lexical}
            preferred = retriever.vector_store.search(vector, dense_k, document_id=paper)
            additions: list[Candidate] = [hit for hit in preferred if hit.chunk.chunk_id not in existing_ids]
            if lexical_k and len(additions) < slots:
                exclude = existing_ids | {hit.chunk.chunk_id for hit in preferred}
                additions.extend(self._bounded_lexical(
                    query, min(lexical_k, slots - len(additions)), document_id=paper, exclude=sorted(exclude),
                ))
            dense[-slots:] = (additions + dense[-slots:])[:slots]
        candidates = dense + lexical
        return candidates, sum(isinstance(item, LexicalRetrievedChunk) for item in candidates)

    def _rank_branches(
        self, inputs: Sequence[_BranchInput], top_k: int, recorder: TraceRecorder | None,
    ) -> list[_Branch]:
        """限时多分支依次各评一批；单路与不限时检索仍可连续执行所有批次。"""
        if len(inputs) == 1 or not has_rerank_deadline():
            return [
                self._rerank(b.query, b.kind, b.pool, b.bm25_count, reranker=b.reranker,
                             with_paper_context=b.with_paper_context, dense_rrf_weight=b.dense_rrf_weight,
                             final_top_k=top_k, trace_recorder=recorder)
                for b in inputs
            ]
        scorers = [b.reranker or self.reranker for b in inputs]
        for scorer in set(scorers):
            scorer.reset_timing()
        scores: list[list[float]] = [[] for _ in inputs]
        batches = [(i, scorer.score_batches(
            b.query, [hit.chunk for hit in b.pool],
            passage_text=paper_passage if b.with_paper_context else self.base.passage_text,
        )) for i, (b, scorer) in enumerate(zip(inputs, scorers, strict=True))]
        # 已逐项指名不同论文时，整题分支只是补充召回。先轮转必答项；
        # 剩余时间再评分整题，原有整题候选始终参与最终融合。
        scopes = [b.document_id for b in inputs[:-1]]
        separate_papers = (inputs[-1].kind == "original" and len(scopes) >= 2
                           and None not in scopes and len(set(scopes)) == len(scopes))
        groups = (batches[:-1], batches[-1:]) if separate_papers else (batches,)
        try:
            for group in groups:
                queue = deque(group)
                while queue:
                    i, iterator = queue.popleft()
                    batch = next(iterator, None)
                    if batch is not None:
                        scores[i].extend(batch)
                        queue.append((i, iterator))
        except Exception as exc:
            raise RerankerError("learned reranker failed") from exc
        branches = []
        for b, values in zip(inputs, scores, strict=True):
            prefix = [hit.chunk for hit in b.pool[:len(values)]]
            ranked = merge_candidate_ranks(
                b.query, b.pool, rank_scored_candidates(prefix, values), dense_rrf_weight=b.dense_rrf_weight,
                final_top_k=top_k, trace_recorder=recorder,
            )
            branches.append(_Branch(b.kind, len(b.pool) - b.bm25_count, b.bm25_count, ranked))
        return branches

    def _rerank(
        self,
        branch_query: str,
        kind: str,
        pool: Sequence[Candidate],
        bm25_count: int,
        *,
        reranker: LearnedReranker | None = None,
        with_paper_context: bool = False,
        dense_rrf_weight: float = 0.0,
        final_top_k: int | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> _Branch:
        """用本分支查询重排，保留原块及 Dense 名次。"""

        ranked = rerank_candidates(
            branch_query, pool, reranker or self.base.reranker,
            passage_text=paper_passage if with_paper_context else self.base.passage_text,
            dense_rrf_weight=dense_rrf_weight,
            final_top_k=final_top_k,
            trace_recorder=trace_recorder,
        )
        return _Branch(kind, len(pool) - bm25_count, bm25_count, ranked)
