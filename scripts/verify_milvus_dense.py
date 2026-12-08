"""对照已发布 Milvus 集合与 Exact 的命中、文档过滤、原文和 PDF 页码。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidenceflow import runtime  # noqa: E402
from evidenceflow.agent import EvidenceTools  # noqa: E402
from evidenceflow.citation.parser import assemble_rag_answer  # noqa: E402
from evidenceflow.config import Settings  # noqa: E402
from evidenceflow.domain.answer import SourceReference  # noqa: E402
from evidenceflow.domain.chunk import RetrievedChunk  # noqa: E402
from evidenceflow.domain.generation import AnswerStatus, GeneratedAnswer  # noqa: E402
from evidenceflow.knowledge.manifest import load_manifest  # noqa: E402
from evidenceflow.retrieval import DenseRetriever, EvidenceNavigator, ExactDenseIndex  # noqa: E402
from evidenceflow.retrieval.milvus_dense import MilvusSnapshotError  # noqa: E402
from evidenceflow.retrieval.retriever import DenseSearch  # noqa: E402

_SCORE_TOLERANCE = 1e-5


class _ComparedSearch:
    """把同一个查询向量交给两个索引，核对顺序与分数后返回 Milvus 命中。"""

    def __init__(self, exact: ExactDenseIndex, milvus: DenseSearch) -> None:
        self.exact = exact
        self.milvus = milvus
        self.max_score_delta = 0.0

    def search(
        self, query_embedding: list[float], top_k: int, *, document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        reference = self.exact.search(query_embedding, top_k, document_id=document_id)
        actual = self.milvus.search(query_embedding, top_k, document_id=document_id)
        scope = "指定论文" if document_id is not None else "发布索引"
        if [hit.chunk for hit in reference] != [hit.chunk for hit in actual]:
            raise MilvusSnapshotError(f"{scope}的 Milvus 与 Exact Top-{top_k} 内容或顺序不同")
        delta = max((abs(a.similarity_score - b.similarity_score) for a, b in zip(reference, actual)), default=0.0)
        if delta > _SCORE_TOLERANCE:
            raise MilvusSnapshotError(f"{scope}的最大分数差 {delta:.6g} 超过 {_SCORE_TOLERANCE:g}")
        self.max_score_delta = max(self.max_score_delta, delta)
        return actual


def _normalize(text: str) -> str:
    """对照 PDF 文本层与索引片段时，忽略大小写与换行空白。"""

    return " ".join(text.casefold().split())


def _verify_citation(
    settings: Settings, tools: EvidenceTools, hits: list[RetrievedChunk], *,
    query: str, expected_text: str, expected_page: int, manifest_path: Path,
) -> SourceReference:
    """对预期命中走现有上下文、引文和打开原文流程，再核对来源 PDF 的物理页。"""

    context = runtime.build_context_builder(settings).build(hits)
    needle = _normalize(expected_text)
    entry = next((
        item for item in context.entries
        if needle in _normalize(item.content)
        and item.source_reference.page_start is not None
        and item.source_reference.page_end is not None
        and item.source_reference.page_start <= expected_page <= item.source_reference.page_end
    ), None)
    if entry is None:
        raise MilvusSnapshotError(f"指定论文的上下文未纳入预期第 {expected_page} 页的原文")
    answer = assemble_rag_answer(
        query=query,
        generated_answer=GeneratedAnswer(status=AnswerStatus.ANSWERED, answer_text=entry.source_label),
        built_context=context,
        retrieved_chunks=hits,
    )
    citation, = answer.sources
    opened = tools.open(citation.chunk_id)
    anchor = opened.anchor
    if citation != entry.source_reference or (
        citation.document_id, citation.file_name, citation.page_start, citation.page_end
    ) != (anchor.document_id, anchor.file_name, anchor.page_start, anchor.page_end):
        raise MilvusSnapshotError("引文的文档或页码和打开的原文不一致")
    if anchor.content != entry.content or opened.identity != tools.identity:
        raise MilvusSnapshotError("打开的原文和上下文来自不同快照")

    manifest = load_manifest(manifest_path)
    source = next((item for item in manifest.sources if item.document_id == anchor.document_id), None)
    if source is None or source.content_hash != anchor.content_hash:
        raise MilvusSnapshotError("快照清单中找不到同版本的 PDF 来源")
    with pymupdf.open(settings.source_docs_path / source.relative_path) as pdf:
        if expected_page > len(pdf) or needle not in _normalize(pdf[expected_page - 1].get_text()):
            raise MilvusSnapshotError(f"来源 PDF 第 {expected_page} 页没有预期原文")
    return citation


def run(args: argparse.Namespace) -> dict:
    """使用实际 active 物理集合，通过本地 Exact 和导航核对返回结果。"""

    names = {args.target, *args.distractor}
    if len(names) < 2 or any(Path(name).suffix.lower() != ".pdf" for name in names):
        raise MilvusSnapshotError("请选择目标 PDF 和至少一份不同的干扰 PDF")
    if args.top_k < 1 or args.expected_page < 1 or not args.expected_text.strip() or not args.query.strip():
        raise MilvusSnapshotError("Top-K 和 PDF 页码需为正整数，问题和预期原文需为非空文本")
    settings = Settings(milvus_uri=args.milvus_uri) if args.milvus_uri else Settings()
    if settings.milvus_uri is None:
        raise MilvusSnapshotError("请配置 MILVUS_URI 或 --milvus-uri")
    pointer = runtime._load_lifecycle_state(settings).active
    collection = runtime.resolve_active_collection(settings)
    if collection != pointer.collection_name:
        raise MilvusSnapshotError("active 指针在开始读取前发生变化")
    store = runtime._open_active_store(settings, collection)
    records = list(store.iter_all_chunks_with_embeddings())
    identity = runtime._bind_identity_to_snapshot(settings, collection, len(records), pointer)
    document_ids = {
        name: {chunk.document_id for chunk, _ in records if chunk.file_name == name}
        for name in names
    }
    for name in sorted(names):
        if len(document_ids[name]) != 1:
            raise MilvusSnapshotError(f"快照中没有唯一匹配的 PDF 文件名 {name!r}")
    target_id, = document_ids[args.target]

    exact = ExactDenseIndex([chunk for chunk, _ in records], [vector for _, vector in records])
    provider = runtime.BgeM3EmbeddingProvider(settings.embedding_model, device=settings.model_device)
    runtime._validate_exact_dimension(exact, provider)
    local = EvidenceNavigator([chunk for chunk, _ in records], identity, source_names=runtime._source_names_for_index(pointer))
    milvus = runtime._read_milvus_snapshot(settings, dimension=runtime.expected_embedding_dimension(provider))
    if milvus.identity != identity or milvus.list_documents() != local.list_documents():
        raise MilvusSnapshotError("发布版本或文档目录与 Milvus 不一致")
    compared = _ComparedSearch(exact, milvus)
    tools = EvidenceTools(DenseRetriever(provider, compared, top_k=args.top_k), milvus)
    with tools.read_session():
        global_hits = tools.search(args.query)
        if all(hit.chunk.document_id == target_id for hit in global_hits):
            raise MilvusSnapshotError("未过滤的 Top-K 未出现干扰论文，请更换问题或候选论文")
        scoped_hits = tools.search_in_document(args.query, target_id)
        for name in sorted(names - {args.target}):
            distractor_id, = document_ids[name]
            tools.search_in_document(args.query, distractor_id)
        citation = _verify_citation(
            settings, tools, scoped_hits, query=args.query, expected_text=args.expected_text,
            expected_page=args.expected_page, manifest_path=Path(pointer.manifest_path),
        )
        if tools.open(citation.chunk_id) != local.neighborhood(citation.chunk_id):
            raise MilvusSnapshotError("Milvus 和 Milvus 的同文档邻块不一致")
        return {
            "milvus_mode": "standalone",
            "source_index": identity.model_dump(mode="json"),
            "documents": sorted(names),
            "checked_index_chunks": len(records),
            "top_k": args.top_k,
            "unfiltered_files": [hit.chunk.file_name for hit in global_hits],
            "filtered_files": [hit.chunk.file_name for hit in scoped_hits],
            "max_score_delta": compared.max_score_delta,
            "citation": citation.model_dump(mode="json"),
        }


def main() -> None:
    """解析来源文档、查询及预先核对的 PDF 原文和页码。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="active 索引中的目标 PDF 文件名")
    parser.add_argument("--distractor", action="append", required=True, help="干扰 PDF 文件名，可重复传入")
    parser.add_argument("--query", required=True, help="对 Exact 和 Milvus 使用的同一个问题")
    parser.add_argument("--expected-text", required=True, help="已知应召回的 PDF 文本层原文，建议使用短语")
    parser.add_argument("--expected-page", type=int, required=True, help="原文所在的 1-based PDF 物理页")
    parser.add_argument("--top-k", type=int, default=8, help="两边核对的候选深度，默认 8")
    parser.add_argument("--milvus-uri", help="Standalone 连接地址，省略时使用 MILVUS_URI")
    try:
        print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2))
    except (MilvusSnapshotError, runtime.ActiveCollectionError, runtime.ExactDenseIndexError) as exc:
        parser.exit(1, f"对照失败：{exc}\n")


if __name__ == "__main__":
    main()
