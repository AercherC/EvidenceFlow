"""Milvus 唯一正式存储：原文、向量、词项及集合身份共用一份持久数据。"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from hashlib import sha256
from typing import Any, Mapping
from weakref import finalize

from evidenceflow.config import Settings
from evidenceflow.domain.chunk import DocumentChunk, RetrievedChunk

METADATA_PROPERTY = "evidenceflow.metadata"

class VectorStoreError(RuntimeError):
    """存储配置、写入或读取失败。"""
class VectorStoreConfigurationError(VectorStoreError):
    """集合不存在或不满足存储合同。"""
class VectorStoreWriteError(VectorStoreError):
    """写入、删除或清空失败。"""
class VectorStoreQueryError(VectorStoreError):
    """读取结果无法恢复成领域对象。"""

def physical_collection_name(name: str) -> str:
    """保留逻辑身份，映射为 Milvus 接受的固定物理名称。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("collection_name must not be empty")
    return "ef_store_" + sha256(name.encode("utf-8")).hexdigest()

def connect_store(settings: Settings | str):
    """生产连接使用 Settings，测试或维护入口可直接传 URI。"""
    from evidenceflow.retrieval.milvus_dense import connect_milvus
    if isinstance(settings, Settings):
        token = settings.milvus_token.get_secret_value() if settings.milvus_token else ""
        return connect_milvus(settings.milvus_uri, token, db_name=settings.milvus_db_name)
    return connect_milvus(str(settings))

def collection_metadata(client: Any, name: str) -> dict[str, Any] | None:
    """只读查询，不因检查不存在的集合而创建空库。"""
    physical = physical_collection_name(name)
    if not client.has_collection(physical):
        return None
    raw = client.describe_collection(physical).get("properties", {}).get(METADATA_PROPERTY)
    if raw is None:
        raise VectorStoreConfigurationError("Milvus collection is missing its identity metadata")
    metadata = json.loads(raw)
    if metadata.pop("_logical_name", None) != name:
        raise VectorStoreConfigurationError("Milvus collection identity mismatch")
    return metadata

def require_cosine_index(client: Any, physical_name: str) -> None:
    """余弦分数是领域合同，拒绝把其他距离度量解释成相似度。"""
    index = client.describe_index(physical_name, "embedding")
    if index.get("metric_type") != "COSINE":
        raise VectorStoreConfigurationError("Milvus collection is not configured for cosine")


def read_collection_metadata(settings: Settings | str, collection_name: str) -> dict[str, Any] | None:
    """生命周期保护在加载模型前读取远端标记。"""
    client = connect_store(settings)
    try:
        return collection_metadata(client, collection_name)
    finally:
        client.close()

def write_collection_metadata(client: Any, name: str, metadata: Mapping[str, Any]) -> None:
    """更新集合属性中的业务标记，不修改向量索引或正文。"""
    client.alter_collection_properties(physical_collection_name(name), {
        METADATA_PROPERTY: json.dumps({**metadata, "_logical_name": name}, ensure_ascii=False, allow_nan=False),
    })

def list_collections(client: Any) -> set[str]:
    """仅列出本应用正式存储集合，不纳入旧镜像或其他应用数据。"""
    result = set()
    for name in client.list_collections():
        if name.startswith("ef_store_"):
            raw = client.describe_collection(name).get("properties", {}).get(METADATA_PROPERTY)
            if raw:
                result.add(json.loads(raw)["_logical_name"])
    return result

def _vector(value: Sequence[float]) -> list[float]:
    """拒绝空、非有限或零向量，余弦检索不改变存储的原始向量。"""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("embedding must be a numeric sequence")
    result = [float(v) for v in value]
    if not result:
        raise ValueError("embedding must not be empty")
    if not all(math.isfinite(v) for v in result) or not any(result):
        raise ValueError("embedding must be finite and nonzero")
    return result

class MilvusVectorStore:
    """支持入库、增量复制和生命周期检查；首次写入确定向量维度。"""
    def __init__(self, settings: Settings | str, collection_name: str, *,
                 collection_metadata: Mapping[str, Any] | None = None,
                 create_if_missing: bool = True) -> None:
        self.collection_name = collection_name
        self.physical_name = physical_collection_name(collection_name)
        self._client = connect_store(settings)
        self._finalizer = finalize(self, self._client.close)
        self._pending_metadata = dict(collection_metadata or {})
        self._exists = self._client.has_collection(self.physical_name)
        if not self._exists and not create_if_missing:
            self.close()
            raise VectorStoreConfigurationError(f"Collection {collection_name!r} does not exist")
        if self._exists:
            self._pending_metadata = self.metadata
            require_cosine_index(self._client, self.physical_name)
            self._client.load_collection(self.physical_name)

    def close(self) -> None:
        """构建和维护调用方可及时释放连接，在线快照由引用生命周期释放。"""
        self._finalizer()

    @property
    def metadata(self) -> dict[str, Any]:
        """返回集合身份标记的独立副本。"""
        return collection_metadata(self._client, self.collection_name) if self._exists else dict(self._pending_metadata)

    @property
    def count(self) -> int:
        """以强一致查询读取已写入的可见行数。"""
        if not self._exists:
            return 0
        return int(self._client.query(self.physical_name, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"])

    @property
    def embedding_dimension(self) -> int | None:
        """未首次写入时维度未知，已有集合以服务端 schema 为准。"""
        if not self._exists:
            return None
        return next(int(f["params"]["dim"]) for f in self._client.describe_collection(self.physical_name)["fields"] if f["name"] == "embedding")

    def add_chunks(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> None:
        """一次批次先完整校验，再写入；不允许覆盖已有块身份。"""
        from evidenceflow.retrieval.milvus_dense import create_chunk_collection
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise VectorStoreWriteError("Duplicate chunk IDs exist in the input batch")
        vectors = [_vector(v) for v in embeddings]
        dimensions = {len(v) for v in vectors}
        if len(dimensions) != 1:
            raise ValueError("All embeddings in one batch must have the same dimension")
        if self.embedding_dimension is not None and self.embedding_dimension not in dimensions:
            raise ValueError("Embedding dimension does not match the existing collection")
        # JSON 和字符串上限在创建前检查，失败不会留下半批正文。
        for c in chunks:
            try:
                json.dumps(c.metadata, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise VectorStoreWriteError("DocumentChunk metadata must be JSON serializable") from exc
            if len(c.content.encode("utf-8")) > 65535:
                raise VectorStoreWriteError("Chunk content exceeds Milvus VARCHAR limit")
        if not self._exists:
            create_chunk_collection(self._client, self.physical_name, dimension=len(vectors[0]), metric="COSINE",
                                    properties={METADATA_PROPERTY: json.dumps({**self._pending_metadata, "_logical_name": self.collection_name})})
            self._exists = True
            self._client.load_collection(self.physical_name)
        if self._client.get(self.physical_name, ids=ids, output_fields=["chunk_id"], consistency_level="Strong"):
            raise VectorStoreWriteError("One or more chunk IDs already exist in the collection")
        rows = [{**c.model_dump(mode="json"), "embedding": v, "document_ordinal": c.chunk_index} for c, v in zip(chunks, vectors)]
        receipt = self._client.insert(self.physical_name, rows)
        if receipt["insert_count"] != len(rows):
            raise VectorStoreWriteError("Milvus inserted an incomplete batch")

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """检索原始向量的余弦相似度，供入库与发布 smoke 使用。"""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        vector = _vector(query_embedding)
        if not self.count:
            return []
        if len(vector) != self.embedding_dimension:
            raise ValueError("Query embedding dimension does not match the collection")
        fields = list(DocumentChunk.model_fields)
        hits = self._client.search(self.physical_name, data=[vector], anns_field="embedding", limit=min(top_k, self.count),
                                   search_params={"metric_type": "COSINE"}, output_fields=fields, consistency_level="Strong")[0]
        return [RetrievedChunk(chunk=DocumentChunk.model_validate(hit["entity"]), rank=i,
                               similarity_score=float(hit["distance"])) for i, hit in enumerate(hits, 1)]

    def contains_document(self, document_id: str, content_hash: str | None = None) -> bool:
        """按文档身份及可选内容版本判断新增、未变或需替换。"""
        if not document_id or content_hash == "":
            raise ValueError("document identity must not be empty")
        if not self._exists:
            return False
        expression = f"document_id == {json.dumps(document_id)}"
        if content_hash is not None:
            expression += f" and content_hash == {json.dumps(content_hash)}"
        return bool(self._client.query(self.physical_name, filter=expression, limit=1, output_fields=["chunk_id"], consistency_level="Strong"))

    def delete_document(self, document_id: str) -> None:
        """仅删除指定逻辑文档，供增量替换和失败撤回使用。"""
        if not document_id:
            raise ValueError("document_id must not be empty")
        if self._exists:
            self._client.delete(self.physical_name, filter=f"document_id == {json.dumps(document_id)}")

    def _rows(self, *, embeddings: bool = False) -> Iterator[dict]:
        """用服务端游标遍历，避免 offset 窗口限制与遗漏。"""
        if not self._exists:
            return
        # 只在内存保留主键；按主键分批回读，兼顾稳定顺序和向量内存上界。
        iterator = self._client.query_iterator(self.physical_name, batch_size=256,
                    output_fields=["chunk_id"], consistency_level="Strong")
        ids = []
        try:
            while batch := iterator.next():
                ids.extend(row["chunk_id"] for row in batch)
        finally:
            iterator.close()
        fields = [*DocumentChunk.model_fields, *(["embedding"] if embeddings else [])]
        ids.sort()
        for offset in range(0, len(ids), 256):
            keys = ids[offset:offset + 256]
            rows = self._client.get(self.physical_name, ids=keys, output_fields=fields, consistency_level="Strong")
            by_id = {row["chunk_id"]: row for row in rows}
            if set(by_id) != set(keys) or len(rows) != len(keys):
                raise VectorStoreQueryError("Collection changed during iteration")
            for key in keys:
                yield by_id[key]

    def iter_all_chunks(self) -> Iterator[DocumentChunk]:
        """按 chunk_id 顺序枚举完整领域正文。"""
        for row in self._rows():
            yield DocumentChunk.model_validate(row)

    def iter_all_chunks_with_embeddings(self) -> Iterator[tuple[DocumentChunk, list[float]]]:
        """复制原有向量和元数据，不调用 embedding 模型。"""
        for row in self._rows(embeddings=True):
            vector = row.pop("embedding")
            yield DocumentChunk.model_validate(row), _vector(vector)

    def clear(self) -> None:
        """只删除当前集合；保留构建参数以便下次写入重新创建。"""
        if self._exists:
            self._pending_metadata = self.metadata
            self._client.drop_collection(self.physical_name)
            self._exists = False
