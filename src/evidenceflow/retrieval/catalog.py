"""将同版来源目录转换为检索文本与论文别名；不依赖模型、存储或运行时装配。"""
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from evidenceflow.domain.chunk import DocumentChunk
from evidenceflow.domain.evidence import IndexedDocument, SourceCatalogText


def document_recall_texts(
    documents: Iterable[DocumentChunk | IndexedDocument], source_names: Mapping[str, SourceCatalogText] | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """只用同版目录。缺少摘要时还可使用标题和别名，Milvus 无需把正文读入进程。"""
    lexical, semantic = {}, {}
    names = source_names or {}
    for document in {doc.document_id: doc for doc in documents}.values():
        if record := names.get(document.document_id):
            title, aliases = record[:2]
            abstract = record[2] if len(record) == 3 else None
        elif isinstance(document, IndexedDocument):
            title, aliases, abstract = document.title, document.aliases, document.abstract
        else:
            title = document.metadata.get("title")
            aliases = document.metadata.get("aliases")
            abstract = document.metadata.get("abstract")
        fields = [value for value in (title, abstract) if isinstance(value, str) and value.strip()]
        if isinstance(aliases, (tuple, list)):
            fields.extend(alias for alias in aliases if isinstance(alias, str) and alias.strip())
        if fields:
            # 同版核验别名同时服务词项和语义选文，中文别名不能只供范围解析使用。
            text = "\n".join(dict.fromkeys(fields))
            lexical[document.document_id] = text
            semantic[document.document_id] = text
    return lexical, semantic


def resolve_paper_aliases(
    documents: Iterable[DocumentChunk | IndexedDocument], paper_names: dict[str, str],
    *, source_names: Mapping[str, SourceCatalogText] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """绑定同版的 PDF 名、显式配置和目录名称，保留目录重名的全部身份。"""
    documents_by_file: dict[str, set[str]] = defaultdict(set)
    documents_by_stem: dict[str, set[str]] = defaultdict(set)
    catalog_names: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        documents_by_file[document.file_name].add(document.document_id)
        if source_names is not None and document.document_id in source_names:
            title, aliases = source_names[document.document_id][:2]
        elif isinstance(document, IndexedDocument):
            title, aliases = document.title, document.aliases
        else:
            title, aliases = document.metadata.get("title"), document.metadata.get("aliases")
        names = (title, *aliases) if isinstance(aliases, (list, tuple)) else (title,)
        for name in names:
            if isinstance(name, str) and (key := " ".join(name.casefold().split())):
                catalog_names[key].add(document.document_id)
        if Path(document.file_name).suffix.casefold() == ".pdf":
            stem = Path(document.file_name).stem.replace("_", " ").strip().casefold()
            if stem:
                documents_by_stem[stem].add(document.document_id)
    file_aliases = {stem: next(iter(ids)) for stem, ids in documents_by_stem.items() if len(ids) == 1}
    explicit_aliases = {
        alias.casefold(): next(iter(documents_by_file[file_name]))
        for alias, file_name in paper_names.items()
        if len(documents_by_file[file_name]) == 1
    }
    return file_aliases, explicit_aliases, catalog_names
