"""绑定同一发布快照的只读取证工具，核对检索结果的正文和引用出处。"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from evidenceflow.domain.chunk import DocumentChunk, LexicalRetrievedChunk, RerankedRetrievedChunk, RetrievedChunk
from evidenceflow.domain.evidence import EvidenceIndexIdentity, EvidenceNeighborhood, IndexedDocument, IndexedSection
from evidenceflow.domain.grounding import quote_in_source
from evidenceflow.domain.question import (
    QuestionPlan, asks_for_dataset_property, asks_for_procedure, plan_question, refers_to_document,
)
from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever, ClauseSearchResult
from evidenceflow.retrieval.evidence_navigation import (
    SnapshotNavigator,
    UnknownChunkError,
)


class EvidenceProvenanceError(RuntimeError):
    """A retrieval result cannot be re-identified in the snapshot the tools were built from."""


class EvidenceRetrieverProtocol(Protocol):
    """The minimal read-only retrieval interface the tools need."""

    def retrieve(
        self, query: str, *, document_id: str | None = None, top_k: int | None = None,
    ) -> list[RetrievedChunk | RerankedRetrievedChunk]: ...


class EntitySource(BaseModel):
    """人工登记的实体出处和原文锚点。只有定义关系可用于自动选文。"""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    kind: Literal["dataset", "method"]
    role: Literal["definition", "use", "citation"]
    document_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class EvidenceTools:
    """检索、浏览和打开邻块都使用装配时绑定的只读快照。"""

    def __init__(
        self,
        retriever: EvidenceRetrieverProtocol,
        navigator: SnapshotNavigator,
        *,
        entity_sources: Sequence[EntitySource] = (),
    ) -> None:
        """生产调用方由 runtime 组装同版本检索和导航，调用时仍核对返回块。"""
        if not isinstance(navigator, SnapshotNavigator):
            raise TypeError(
                "navigator must be an EvidenceNavigator built from one index snapshot, "
                f"not {type(navigator).__name__}"
            )
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must expose retrieve(query)")
        self._retriever = retriever
        self._navigator = navigator
        names: dict[str, list[EntitySource]] = {}
        for source in entity_sources:
            names.setdefault(source.name.casefold(), []).append(source)
        self._entity_sources = names
        # 长名称优先，避免把一个带后缀的数据集误认为其短名称。
        alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        self._entity_names = (
            re.compile(rf"(?<![a-z0-9_-])(?:{alternatives})(?![a-z0-9_-])") if names else None
        )

    @property
    def identity(self) -> EvidenceIndexIdentity:
        """Return the identity shared by every result these tools can produce."""

        return self._navigator.identity

    @property
    def chunk_count(self) -> int:
        """Return the number of chunks in the bound snapshot."""

        return self._navigator.chunk_count

    def read_session(self) -> AbstractContextManager[None]:
        """允许一个 Agent 请求复用已经核验的同版候选。"""
        return self._navigator.read_session()

    def resolve_document_scope(self, query: str) -> str | None:
        """兼容只读取文档范围的调用方。"""
        return self.plan_query(query).document_id

    def plan_query(
        self, query: str, *, document_id: str | None = None, auto_scope: bool | None = True,
        entity_scope: bool = False,
    ) -> QuestionPlan:
        """先处理显式范围和标题。entity_scope 允许用已核验的定义为补搜定向。"""
        if isinstance(self._retriever, ClauseBranchRetriever):
            plan = self._retriever.plan_query(query, document_id=document_id, auto_scope=auto_scope)
        else:
            plan = replace(plan_question(query), document_id=document_id,
                           scope_source="explicit" if document_id is not None else None)
        if (plan.rewrite is not None or not entity_scope or self._entity_names is None or auto_scope is False or plan.document_id is not None
                or plan.comparison or len(plan.parts) != 1 or refers_to_document(query)
                or self.mentions_paper_name(query)):
            return plan
        names = {match.group() for match in self._entity_names.finditer(query.casefold())}
        if len(names) != 1:
            return plan
        name, = names
        subject = "dataset" if asks_for_dataset_property(query) else "method" if asks_for_procedure(query) else None
        verified: dict[str, str] = {}
        for source in self._entity_sources[name]:
            if source.role != "definition" or source.kind != subject:
                continue
            # 锚点可能随发布切换失效。用当前只读快照核对文档与原文后才采用该范围。
            try:
                chunk = self._navigator.chunk(source.chunk_id)
            except UnknownChunkError:
                continue
            quote_names = {match.group() for match in self._entity_names.finditer(source.quote.casefold())}
            if chunk.document_id == source.document_id and name in quote_names and quote_in_source(source.quote, chunk.content):
                verified.setdefault(source.document_id, source.chunk_id)
        if len(verified) != 1:
            return plan
        document_id, = verified
        return replace(plan, document_id=document_id, scope_source="entity", scope_chunk_id=verified[document_id])

    def mentions_paper_name(self, query: str, *, source_only: bool = False) -> bool:
        """目录名称可阻止误继承。仅判定来源时排除已识别的数据集和被引对象。"""
        return (isinstance(self._retriever, ClauseBranchRetriever)
                and self._retriever.mentions_paper_name(query, source_only=source_only))

    def search(
        self, query: str, *, retrieve: Callable[[str], list[RetrievedChunk | RerankedRetrievedChunk]] | None = None,
    ) -> list[RetrievedChunk | RerankedRetrievedChunk]:
        """Run the production retriever and prove every hit belongs to the bound snapshot."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")
        # 实验补证可换候选策略，但证据仍由同一个快照验证。
        with self.read_session():
            results = (retrieve or self._retriever.retrieve)(query)
            for item in results:
                self._require_same_snapshot(item.chunk)
        return results

    @property
    def supports_keyword_search(self) -> bool:
        """有原生词项索引的快照才向决策端暴露关键词搜索。"""
        return callable(getattr(self._navigator, "search_lexical", None))

    def keyword_search(self, query: str, *, top_k: int, document_id: str | None = None) -> list[LexicalRetrievedChunk]:
        """从同版原文召回技术词命中，供 Agent 定位可打开的块。"""
        search = getattr(self._navigator, "search_lexical", None)
        if not callable(search):
            raise ValueError("keyword search unavailable for this snapshot")
        if document_id is not None:
            self._navigator.document(document_id)
        with self.read_session():
            hits = search(query, top_k, document_id=document_id)
            for hit in hits:
                self._require_same_snapshot(hit.chunk)
                if document_id is not None and hit.chunk.document_id != document_id:
                    raise EvidenceProvenanceError("keyword hit outside document scope")
        return hits

    def open(
        self,
        chunk_id: str,
        *,
        before: int = 1,
        after: int = 1,
    ) -> EvidenceNeighborhood:
        """Return the anchor and its exact adjacent chunks from the bound snapshot.

        A ``chunk_id`` outside the snapshot raises ``UnknownChunkError``; there is no fallback to
        another document, another index, or a freshly opened collection.
        """

        return self._navigator.neighborhood(chunk_id, before=before, after=after)

    def list_sections(self, document_id: str) -> tuple[IndexedSection, ...]:
        """返回当前快照的完整章节目录，未命中的章节也可导航。"""
        return self._navigator.list_sections(document_id)

    def read_section(self, chunk_id: str) -> tuple[DocumentChunk, ...]:
        """回读锚点所属的连续章节，使用本轮快照和原始块身份。"""
        return self._navigator.section(chunk_id)

    def list_documents(self) -> list[IndexedDocument]:
        """列出问答所用快照的文档，供 WebUI 浏览。"""
        return self._navigator.list_documents()

    @property
    def document_count(self) -> int:
        """返回同版目录的文档数。"""
        return self._navigator.document_count

    def document(self, document_id: str) -> IndexedDocument:
        """从目录校验文档范围并读来源名称。"""
        return self._navigator.document(document_id)

    def document_chunk(self, document_id: str, offset: int) -> DocumentChunk:
        """从问答所用快照按文档顺序读取一个索引片段。"""
        return self._navigator.document_chunk(document_id, offset)

    def document_table(self, document_id: str, number: str) -> tuple[DocumentChunk, ...]:
        """从当前快照回读已选论文的编号表。"""
        return self._navigator.document_table(document_id, number)

    def document_table_caption(self, document_id: str, dataset: str) -> tuple[str, DocumentChunk] | None:
        """在已选论文中核验具名结果表的原文表题。"""
        found = self._navigator.document_table_caption(document_id, dataset)
        if found is not None:
            self._require_same_snapshot(found[1])
        return found

    def document_page(self, document_id: str, page: int) -> tuple[DocumentChunk, ...]:
        """按物理页回读已绑定文档并校验来源与页码。"""
        if type(page) is not int or page < 1:
            raise ValueError("page must be a positive integer")
        chunks = self._navigator.document_page(document_id, page)
        for chunk in chunks:
            if (chunk.document_id != document_id or chunk.page_start is None or chunk.page_end is None
                    or not chunk.page_start <= page <= chunk.page_end):
                raise EvidenceProvenanceError("page read returned a passage outside its source")
        return chunks

    def search_with_branches(
        self, query: str, *, plan: QuestionPlan | None = None, top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk | RerankedRetrievedChunk], tuple[tuple[str, ...], ...], tuple[str, ...]]:
        """按已解析的计划执行首轮取证，返回命中、子句排名和论文身份。"""
        document_id = plan.document_id if plan is not None else None
        if not isinstance(self._retriever, ClauseBranchRetriever):
            if document_id is not None:
                return self.search_in_document(plan.search_query, document_id, top_k=top_k), (), ()
            # 关闭分支时仍执行同一个计划；经 search 回读核验，保持证据身份合同。
            search_query = plan.search_query if plan is not None else query
            depth_override = {} if top_k is None else {"top_k": top_k}
            return self.search(search_query, retrieve=lambda text: self._retriever.retrieve(
                text, **depth_override,
            )), (), ()
        result = self._search_branches(query, plan, top_k)
        return list(result.hits), result.clause_hits, result.document_scopes

    def search_plan_with_candidates(
        self, plan: QuestionPlan, *, top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk | RerankedRetrievedChunk], tuple[tuple[str, ...], ...],
               tuple[tuple[RerankedRetrievedChunk, ...], ...], tuple[str, ...]]:
        """额外返回同题已评分候选和其整题排序，只有实际补证的块才回读核对。"""
        if not isinstance(self._retriever, ClauseBranchRetriever):
            hits, clause_hits, _ = self.search_with_branches(plan.search_query, plan=plan, top_k=top_k)
            return hits, clause_hits, (), ()
        result = self._search_branches(plan.search_query, plan, top_k, include_scored_clauses=True)
        return list(result.hits), result.clause_hits, result.scored_clause_hits, result.original_candidate_ids

    def verify_branch_evidence(self, chunk: DocumentChunk, document_id: str) -> None:
        """补用已评分的候选前，核对它属于本请求的同版索引和该题项指定的论文。"""
        if chunk.document_id != document_id:
            raise EvidenceProvenanceError("branch candidate is outside the requested document")
        self._require_same_snapshot(chunk)

    def _search_branches(
        self, query: str, plan: QuestionPlan | None, top_k: int | None, *, include_scored_clauses: bool = False,
    ) -> ClauseSearchResult:
        """分支检索共用融合命中的来源核验，调用方按需取用同轮候选。"""
        assert isinstance(self._retriever, ClauseBranchRetriever)
        document_id = plan.document_id if plan is not None else None
        with self.read_session():
            if plan is None:
                result = self._retriever.retrieve_with_branches(query, top_k)
            elif include_scored_clauses:
                result = self._retriever.retrieve_plan(plan, top_k, include_scored_clauses=True)
            else:
                result = self._retriever.retrieve_plan(plan, top_k)
            for item in result.hits:
                self._require_same_snapshot(item.chunk)
                if document_id is not None and item.chunk.document_id != document_id:
                    raise EvidenceProvenanceError("scoped search returned a chunk from another document")
        return result

    def search_in_document(
        self, query: str, document_id: str, *, top_k: int | None = None,
    ) -> list[RetrievedChunk | RerankedRetrievedChunk]:
        """按文档身份取证并核对快照；top_k 仅覆盖重排后的输出深度。"""
        retriever = self._retriever
        depth_override = {} if top_k is None else {"top_k": top_k}
        if isinstance(retriever, ClauseBranchRetriever):
            hits = self.search(query, retrieve=lambda text: list(retriever.retrieve_with_branches(
                text, document_scope=document_id, **depth_override,
            ).hits))
        else:
            hits = self.search(query, retrieve=lambda text: retriever.retrieve(
                text, document_id=document_id, **depth_override,
            ))
        if any(hit.chunk.document_id != document_id for hit in hits):
            raise EvidenceProvenanceError("scoped search returned a chunk from another document")
        return hits

    def previous_page_continuation(self, chunk_id: str) -> DocumentChunk | None:
        """只从工具绑定的版本中读取可能续接的前页原文。"""
        return self._navigator.previous_page_continuation(chunk_id)

    def _require_same_snapshot(self, chunk: DocumentChunk) -> None:
        """Re-identify one returned chunk against the snapshot, or refuse the result.

        ``chunk_id`` alone is not provenance: an index rebuilt after an ingest can reuse an ID whose
        document, position or text has moved. The identity fields are therefore compared as well.
        """

        if not isinstance(chunk, DocumentChunk):
            raise EvidenceProvenanceError(
                f"retriever returned {type(chunk).__name__}, expected DocumentChunk"
            )
        try:
            known = self._navigator.chunk(chunk.chunk_id)
        except UnknownChunkError as exc:
            raise EvidenceProvenanceError(
                f"retriever returned chunk_id {chunk.chunk_id!r} that is not part of index "
                f"{self.identity.collection_name!r}"
            ) from exc
        if chunk != known:
            raise EvidenceProvenanceError(
                f"retriever result for chunk_id {chunk.chunk_id!r} does not match index "
                f"{self.identity.collection_name!r}; it did not come from this snapshot"
            )
