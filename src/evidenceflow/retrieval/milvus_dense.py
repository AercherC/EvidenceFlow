"""Milvus 同版本集合的候选召回、正文及邻块读取。"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from evidenceflow.domain.chunk import DocumentChunk, LexicalRetrievedChunk, RetrievedChunk
from evidenceflow.domain.evidence import EvidenceIndexIdentity, IndexedDocument
from evidenceflow.retrieval.evidence_navigation import SnapshotNavigator, UnknownChunkError, _validate_chunk_id
from evidenceflow.retrieval.retriever import _validate_top_k

if TYPE_CHECKING:
    from pymilvus import MilvusClient

# 命中、标量读和发布对照使用同一组原文和来源字段。
MILVUS_CHUNK_FIELDS = tuple(DocumentChunk.model_fields)
_MAX_ROWS = 16_383  # Milvus 普通搜索的单次窗口上界。
_RPC_TIMEOUT = 30.0
_READ = {"consistency_level": "Strong", "timeout": 5.0}


class MilvusSnapshotError(RuntimeError):
    """物理集合不可读，或返回结果不满足绑定快照的约束。"""


class MilvusConnectionError(MilvusSnapshotError):
    """无法建立 Milvus 客户端连接，供 WebUI 区分服务断连和索引身份错误。"""


def _scope(document_id: str | None) -> str:
    """将外部提供的文档身份编码成过滤表达式中的字符串值。"""
    return "" if document_id is None else f"document_id == {json.dumps(document_id, ensure_ascii=False)}"


class MilvusEvidenceSnapshot(SnapshotNavigator):
    """将有界检索、引用回读与邻块导航绑定到一个已校验的物理集合。"""

    def __init__(
        self, client: MilvusClient, collection_name: str, identity: EvidenceIndexIdentity,
        documents: Sequence[IndexedDocument], source_hashes: dict[str, str], *, metric: str = "IP",
    ) -> None:
        """仅保留文档目录和来源哈希，正文和向量留在 Milvus。"""
        super().__init__(identity, documents)
        self._client = client
        self._metric = metric
        self.collection_name = collection_name
        self._source_hashes = source_hashes.copy()
        if (len(self._documents) != len(documents) or set(self._documents) != set(source_hashes)
                or not documents or sum(doc.chunk_count for doc in documents) != identity.chunk_count):
            raise MilvusSnapshotError("Milvus 文档目录与快照来源或块数不一致")
        self._seen: ContextVar[dict[str, DocumentChunk] | None] = ContextVar("milvus_chunks", default=None)

    @property
    def embedding_dimension(self) -> int:
        """查询模型与发布向量必须使用相同维度。"""
        fields = self._client.describe_collection(self.collection_name)["fields"]
        return next(int(field["params"]["dim"]) for field in fields if field["name"] == "embedding")

    @contextmanager
    def read_session(self) -> Iterator[None]:
        """在单次取证中复用已读正文，供来源核对和打开锚点使用。"""
        if self._seen.get() is not None:
            yield
            return
        token = self._seen.set({})
        try:
            yield
        finally:
            self._seen.reset(token)

    def _decode(self, row: dict, *, document_id: str | None = None) -> DocumentChunk:
        """校验 Milvus 行的原文契约，并将证据核对与调用方修改隔离。"""
        try:
            chunk = DocumentChunk.model_validate({field: row.get(field) for field in MILVUS_CHUNK_FIELDS})
        except ValueError as exc:
            raise MilvusSnapshotError("Milvus 块的字段不完整或非法") from exc
        doc = self._documents.get(chunk.document_id)
        if (doc is None or chunk.file_name != doc.file_name or
                self._source_hashes[chunk.document_id] != chunk.content_hash or
                (document_id is not None and chunk.document_id != document_id)):
            raise MilvusSnapshotError("Milvus 块超出同版本的来源或文档范围")
        seen = self._seen.get()
        if seen is not None:
            previous = seen.setdefault(chunk.chunk_id, chunk.model_copy(deep=True))
            if previous != chunk:
                raise MilvusSnapshotError("同一次取证读到不同版本的块")
        return chunk

    def chunk(self, chunk_id: str) -> DocumentChunk:
        """读同一物理集合的主键，优先复用当次有限候选中的锚点。"""
        _validate_chunk_id(chunk_id)
        seen = self._seen.get()
        if seen is not None and (chunk := seen.get(chunk_id)) is not None:
            return chunk.model_copy(deep=True)
        try:
            rows = self._client.get(self.collection_name, ids=[chunk_id], output_fields=list(MILVUS_CHUNK_FIELDS), **_READ)
        except Exception as exc:
            raise MilvusSnapshotError(f"Milvus 回读失败（{type(exc).__name__}）") from exc
        if not rows:
            raise UnknownChunkError(f"chunk_id {chunk_id!r} is not in index {self.identity.collection_name!r}")
        if len(rows) != 1 or rows[0].get("chunk_id") != chunk_id:
            raise MilvusSnapshotError("Milvus 返回了不同主键的块")
        return self._decode(rows[0])

    def _query(self, expression: str, limit: int, *, document_id: str) -> list[DocumentChunk]:
        """在已知文档范围内有界地读取少量正文。"""
        try:
            rows = self._client.query(
                self.collection_name, filter=expression, limit=limit, output_fields=list(MILVUS_CHUNK_FIELDS), **_READ,
            )
        except Exception as exc:
            raise MilvusSnapshotError(f"Milvus 导航失败（{type(exc).__name__}）") from exc
        return [self._decode(row, document_id=document_id) for row in rows]

    def document_chunk(self, document_id: str, offset: int) -> DocumentChunk:
        """序号按实际存在的块生成，文档浏览会跨过旧索引的切块缺口。"""
        doc = self._documents.get(document_id)
        if doc is None or not 0 <= offset < doc.chunk_count:
            raise UnknownChunkError("document passage is not in the index snapshot")
        # 按实际块位置浏览，增量写入或旧切块缺口都不需要重写整篇向量。
        rows = sorted(self._section_rows(document_id), key=lambda row: row[1])
        if len(rows) != doc.chunk_count:
            raise MilvusSnapshotError("Milvus 文档片段数与发布目录不一致")
        return self.chunk(rows[offset][0])

    def document_page(self, document_id: str, page: int) -> tuple[DocumentChunk, ...]:
        """直接按文档及物理页回读当前集合，省去向量召回与重排。"""
        doc = self.document(document_id)
        expression = f"{_scope(document_id)} and page_start <= {page} and page_end >= {page}"
        chunks = self._query(expression, min(doc.chunk_count, _MAX_ROWS), document_id=document_id)
        return tuple(sorted(chunks, key=lambda chunk: chunk.chunk_index))

    def document_chunks(self, document_id: str) -> list[DocumentChunk]:
        """分页读取单篇正文，避免每读一块都重新扫描章节目录。"""
        doc = self.document(document_id)
        chunks = []
        iterator = self._client.query_iterator(
            collection_name=self.collection_name, filter=_scope(document_id), batch_size=256,
            output_fields=list(MILVUS_CHUNK_FIELDS), **_READ,
        )
        try:
            while batch := iterator.next():
                chunks.extend(self._decode(row, document_id=document_id) for row in batch)
        finally:
            iterator.close()
        if len(chunks) != doc.chunk_count or len({c.chunk_index for c in chunks}) != doc.chunk_count:
            raise MilvusSnapshotError("Milvus 文档片段目录与正文不一致")
        return sorted(chunks, key=lambda chunk: chunk.chunk_index)

    def _table_candidates(self, document_id: str) -> Sequence[DocumentChunk]:
        """表号是原文定位符，直接在已选论文中读取表题候选。"""
        doc = self.document(document_id)
        prefixes = ("Table", "TABLE", "table", "Tab.", "TAB.", "tab.", "表")
        captions = " or ".join(f'content like "{prefix}%"' for prefix in prefixes)
        return self._query(f"{_scope(document_id)} and ({captions})", min(doc.chunk_count, _MAX_ROWS),
                           document_id=document_id)

    def _section_rows(self, document_id: str) -> Sequence[tuple[str, int, str | None]]:
        """分页读取单篇标题与锚点，正文只在真正打开章节时读取。"""
        rows = []
        iterator = self._client.query_iterator(
            collection_name=self.collection_name, filter=_scope(document_id), batch_size=256,
            output_fields=["chunk_id", "document_id", "chunk_index", "metadata"], **_READ,
        )
        try:
            while batch := iterator.next():
                for row in batch:
                    if row["document_id"] != document_id:
                        raise MilvusSnapshotError("章节目录越过文档范围")
                    rows.append((row["chunk_id"], row["chunk_index"], row["metadata"].get("heading_path")))
        finally:
            iterator.close()
        return rows

    def _positions(self, document_id: str, start: int, end: int) -> dict[int, DocumentChunk]:
        """以一次闭区间查询读取邻块，缺口由通用导航逻辑处理。"""
        expression = f"{_scope(document_id)} and chunk_index >= {start} and chunk_index <= {end}"
        chunks = self._query(expression, end - start + 1, document_id=document_id)
        positions = {chunk.chunk_index: chunk for chunk in chunks}
        if len(positions) != len(chunks) or any(not start <= index <= end for index in positions):
            raise MilvusSnapshotError("Milvus 返回了重复或越界的邻块")
        return positions

    def search(
        self, query_embedding: list[float], top_k: int, *, document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """先过滤文档再返回有限 Dense 候选，名次对应本次搜索的实际范围。"""
        _validate_top_k(top_k)
        doc = self._documents.get(document_id) if document_id is not None else None
        scope_size = self.chunk_count if document_id is None else doc.chunk_count if doc is not None else 0
        if not scope_size:
            return []
        if min(top_k, scope_size) > _MAX_ROWS:
            raise MilvusSnapshotError("Dense 请求超出 Milvus 的返回窗口")
        # 多取一条识别截断边界上的同分；仅在同分时才扩大，保持 chunk_id 稳定排序。
        limit = min(top_k + 1, scope_size, _MAX_ROWS)
        while True:
            hits = self._search(query_embedding, limit, "embedding", self._metric, _scope(document_id), document_id)
            if len(hits) != limit:
                raise MilvusSnapshotError("Milvus Dense 命中数量与快照范围不一致")
            if limit == scope_size or hits[top_k - 1][0] != hits[-1][0]:
                break
            if limit == _MAX_ROWS:
                raise MilvusSnapshotError("Dense 同分项超出 Milvus 的返回窗口")
            limit = min(limit * 2, scope_size, _MAX_ROWS)
        return [
            RetrievedChunk(chunk=chunk, rank=rank, similarity_score=score)
            for rank, (score, chunk) in enumerate(hits[:top_k], start=1)
        ]

    def search_lexical(
        self, query: str, top_k: int, *, document_id: str | None = None, exclude: Sequence[str] = (),
    ) -> list[LexicalRetrievedChunk]:
        """只召回预算内的正分 BM25 候选，保留实际词项名次。"""
        _validate_top_k(top_k)
        filters = [_scope(document_id)] if document_id is not None else []
        if exclude:
            filters.append(f"chunk_id not in {json.dumps(list(exclude), ensure_ascii=False)}")
        hits = self._search(query, top_k, "lexical", "BM25", " and ".join(filters), document_id)
        return [LexicalRetrievedChunk(chunk, rank) for rank, (score, chunk) in enumerate(hits, start=1) if score > 0]

    def _search(
        self, query: list[float] | str, limit: int, field: str, metric: str, expression: str, document_id: str | None,
    ) -> list[tuple[float, DocumentChunk]]:
        """获取候选和出处同行结果，避免重排前逐块回表。"""
        try:
            batches = self._client.search(
                collection_name=self.collection_name, data=[query], anns_field=field, filter=expression, limit=limit,
                search_params={"metric_type": metric}, output_fields=list(MILVUS_CHUNK_FIELDS), **_READ,
            )
        except Exception as exc:
            raise MilvusSnapshotError(f"Milvus {metric} 检索失败（{type(exc).__name__}）") from exc
        if len(batches) != 1 or len(batches[0]) > limit:
            raise MilvusSnapshotError("Milvus 返回了非法的候选窗口")
        hits = []
        seen = set()
        for hit in batches[0]:
            # SDK 版本不同，主键键名可能使用 schema 的字段名或 id。
            key = hit.get("chunk_id", hit.get("id"))
            row = hit["entity"]
            score = float(hit["distance"])
            if key is None or key in seen or row.get("chunk_id", key) != key or not math.isfinite(score):
                raise MilvusSnapshotError("Milvus 返回了重复主键或无效分数")
            hits.append((score, self._decode({**row, "chunk_id": key}, document_id=document_id)))
            seen.add(key)
        return sorted(hits, key=lambda item: (-item[0], item[1].chunk_id))


def connect_milvus(uri: str, token: str = "", *, db_name: str = "default") -> MilvusClient:
    """创建可选 Milvus 连接，错误消息避免包含连接配置。"""
    try:
        from pymilvus import MilvusClient
    except ImportError as exc:
        raise MilvusSnapshotError("请安装项目依赖 pymilvus") from exc
    try:
        return MilvusClient(uri=uri, token=token, db_name=db_name, timeout=_READ["timeout"])
    except Exception as exc:
        raise MilvusConnectionError(f"无法连接 Milvus（{type(exc).__name__}）") from exc


def create_chunk_collection(client: MilvusClient, collection: str, *, dimension: int, metric: str = "IP", properties: dict | None = None) -> None:
    """同一行存正文、来源和归一化向量，按词项建立原生 BM25 辅助索引。"""
    from pymilvus import DataType, Function, FunctionType

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=128, is_primary=True)
    schema.add_field("document_id", DataType.VARCHAR, max_length=128)
    schema.add_field("file_name", DataType.VARCHAR, max_length=1024)
    schema.add_field("content_hash", DataType.VARCHAR, max_length=128)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("document_ordinal", DataType.INT64)
    schema.add_field("page_start", DataType.INT64, nullable=True)
    schema.add_field("page_end", DataType.INT64, nullable=True)
    schema.add_field("token_count", DataType.INT64)
    schema.add_field("content", DataType.VARCHAR, max_length=65_535, enable_analyzer=True)
    schema.add_field("metadata", DataType.JSON)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dimension)
    schema.add_field("lexical", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(
        name="content_bm25", input_field_names=["content"], output_field_names=["lexical"], function_type=FunctionType.BM25,
    ))
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="embedding", index_type="FLAT", metric_type=metric)
    indexes.add_index(field_name="lexical", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    indexes.add_index(field_name="document_id", index_type="INVERTED")
    client.create_collection(collection, schema=schema, index_params=indexes, properties=properties or {}, timeout=_RPC_TIMEOUT)
