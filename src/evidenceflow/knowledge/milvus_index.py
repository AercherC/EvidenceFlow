"""发布和读取 Milvus 正式集合，生命周期指针绑定同版正文与检索。"""
from __future__ import annotations
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from weakref import finalize
from evidenceflow.config import Settings
from evidenceflow.domain.evidence import EvidenceIndexIdentity, IndexedDocument
from evidenceflow.knowledge.lifecycle import IndexPointer
from evidenceflow.knowledge.manifest import KnowledgeBaseManifest, load_manifest
from evidenceflow.retrieval.milvus_dense import MilvusEvidenceSnapshot, MilvusSnapshotError
from evidenceflow.storage.milvus import connect_store, physical_collection_name, collection_metadata, require_cosine_index
if TYPE_CHECKING:
    from pymilvus import MilvusClient
_RPC_TIMEOUT = 30.0

def _pointer_manifest(pointer: IndexPointer, manifest: KnowledgeBaseManifest | None) -> KnowledgeBaseManifest:
    """沿用发布 manifest 的来源证明。回滚时旧 manifest 可能仍记为 ACTIVE。"""
    try:
        manifest = manifest if manifest is not None else load_manifest(Path(pointer.manifest_path))
    except (OSError, ValueError) as exc:
        raise MilvusSnapshotError("无法读取索引指针绑定的 manifest") from exc
    if IndexPointer.from_manifest(manifest, status=pointer.status, manifest_path=pointer.manifest_path) != pointer:
        raise MilvusSnapshotError("索引指针和 manifest 身份或规模不一致")
    return manifest


def _read_catalog(
    client: MilvusClient, name: str, manifest: KnowledgeBaseManifest, *, dimension: int | None,
) -> tuple[list[IndexedDocument], dict[str, str]]:
    """用服务端文档聚合验证集合规模与来源，仅传输目录元信息。"""
    if dimension is not None:
        fields = client.describe_collection(name, timeout=_RPC_TIMEOUT)["fields"]
        if not any(field["name"] == "embedding" and field["params"].get("dim") == dimension for field in fields):
            raise MilvusSnapshotError("Milvus 向量维度与查询模型不一致")
    require_cosine_index(client, name)
    client.load_collection(name, timeout=_RPC_TIMEOUT)
    groups = client.query(
        name, filter="", group_by_fields=["document_id", "file_name", "content_hash"],
        output_fields=["document_id", "file_name", "content_hash", "count(*)", "min(page_start)", "max(page_end)"],
        consistency_level="Strong", timeout=_RPC_TIMEOUT,
    )
    expected = {source.document_id: source for source in manifest.sources}
    documents = []
    hashes = {}
    for row in groups:
        document_id = row["document_id"]
        source = expected.get(document_id)
        if (source is None or document_id in hashes or row["content_hash"] != source.content_hash
                or row["file_name"] != PurePosixPath(source.relative_path).name):
            raise MilvusSnapshotError("Milvus 文档目录与 manifest 的来源不一致")
        hashes[document_id] = source.content_hash
        documents.append(IndexedDocument(
            document_id=document_id, file_name=row["file_name"], chunk_count=row["count(*)"],
            page_start=row.get("min(page_start)"), page_end=row.get("max(page_end)"),
            title=source.title, aliases=source.aliases, abstract=source.abstract,
        ))

    if (len(documents) != manifest.index.document_count or
            sum(doc.chunk_count for doc in documents) != manifest.index.chunk_count):
        raise MilvusSnapshotError("Milvus 文档数或块数与发布快照不一致")
    return documents, hashes


def build_milvus_snapshot(
    settings: Settings, pointer: IndexPointer, *, dimension: int | None = None,
) -> MilvusEvidenceSnapshot:
    """只读绑定已经发布的版本，查询模型出现不一致时拒绝提供服务。"""

    manifest = _pointer_manifest(pointer, None)
    if dimension is not None and manifest.pipeline.embedding_model != settings.embedding_model:
        raise MilvusSnapshotError("查询模型与 Milvus 快照的发布模型不一致")
    identity = EvidenceIndexIdentity(
        collection_name=pointer.collection_name, index_signature=pointer.index_signature,
        chunk_count=pointer.chunk_count, governance="lifecycle_staging" if pointer.status == "STAGING" else "lifecycle_active",
    )
    name = physical_collection_name(pointer.collection_name)
    client = connect_store(settings)
    try:
        metadata = collection_metadata(client, pointer.collection_name)
        if metadata is None or metadata.get("lifecycle") != pointer.status:
            raise MilvusSnapshotError("Milvus 集合生命周期标记与指针不一致")
        documents, hashes = _read_catalog(client, name, manifest, dimension=dimension)
        snapshot = MilvusEvidenceSnapshot(client, name, identity, documents, hashes, metric="COSINE")
    except MilvusSnapshotError:
        client.close()
        raise
    except Exception as exc:
        client.close()
        raise MilvusSnapshotError(f"已发布 Milvus 集合不可读： {name}") from exc
    # WebUI 刷新 active 时旧快照仍可能有在途请求。随适配器引用释放连接。
    finalize(snapshot, client.close)
    return snapshot


def build_unmanaged_snapshot(settings: Settings, collection_name: str) -> MilvusEvidenceSnapshot:
    """全新环境允许按配置读已有集合；没有清单时不伪造发布签名。"""
    client = connect_store(settings)
    name = physical_collection_name(collection_name)
    try:
        metadata = collection_metadata(client, collection_name)
        if metadata is None or metadata.get("lifecycle") not in {None, "ACTIVE"}:
            raise MilvusSnapshotError("集合不存在或尚未发布")
        require_cosine_index(client, name)
        client.load_collection(name)
        groups = client.query(name, filter="", group_by_fields=["document_id", "file_name", "content_hash"],
            output_fields=["document_id", "file_name", "content_hash", "count(*)", "min(page_start)", "max(page_end)"],
            consistency_level="Strong", timeout=_RPC_TIMEOUT)
        documents = [IndexedDocument(document_id=r["document_id"], file_name=r["file_name"], chunk_count=r["count(*)"],
                     page_start=r.get("min(page_start)"), page_end=r.get("max(page_end)")) for r in groups]
        hashes = {r["document_id"]:r["content_hash"] for r in groups}
        identity = EvidenceIndexIdentity(collection_name=collection_name, index_signature=None,
                   chunk_count=sum(d.chunk_count for d in documents), governance="settings_fallback")
        snapshot = MilvusEvidenceSnapshot(client, name, identity, documents, hashes, metric="COSINE")
    except Exception:
        client.close()
        raise
    finalize(snapshot, client.close)
    return snapshot
