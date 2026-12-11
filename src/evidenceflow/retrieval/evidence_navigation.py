"""同版本的证据导航约束，供内存索引与远端集合共用。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext

from evidenceflow.domain.chunk import DocumentChunk
from evidenceflow.domain.evidence import EvidenceIndexIdentity, EvidenceNeighborhood, IndexedDocument, IndexedSection, SourceCatalogText
from evidenceflow.domain.table import TABLE_CAPTION_START

# A neighbourhood is deliberately small: the anchor plus at most three neighbours on each side.
MAX_NEIGHBOR_RADIUS = 3
_CAPTION_START = re.compile(r"^(?:fig\.?|figure|table)\s+(?:\d+|[IVX]+)\b", re.IGNORECASE)
_TABLE_DATASET_TITLE = re.compile(
    r"^\s*(?:table|tab\.|表)\s*(\d+)[\s:.：]+(?:quantitative\s+)?results?\s+(?:on|for)\s+"
    r"(?:the\s+)?([a-z][a-z\d-]*)(?![a-z\d-])", re.I,
)


class EvidenceNavigationError(RuntimeError):
    """The snapshot cannot be navigated (duplicate identity, wrong type, or size mismatch)."""


class UnknownChunkError(EvidenceNavigationError):
    """请求的文档或块不在当前索引快照中。"""


def _validate_radius(value: int, *, name: str) -> int:
    """Accept only 0..MAX_NEIGHBOR_RADIUS, rejecting booleans that pose as integers."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= MAX_NEIGHBOR_RADIUS
    ):
        raise ValueError(f"{name} must be an integer between 0 and {MAX_NEIGHBOR_RADIUS}")
    return value


def _validate_chunk_id(chunk_id: str) -> None:
    """导航查询必须使用有效主键，空值不会发到存储后端。"""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("chunk_id must not be empty")


class SnapshotNavigator(ABC):
    """对同一只读版本提供块身份、文档顺序和相邻位置查询。"""

    def __init__(self, identity: EvidenceIndexIdentity, documents: Sequence[IndexedDocument]) -> None:
        """绑定版本及文档目录，目录只在装配时排序。"""
        self._identity = identity
        self._sections: dict[str, tuple[IndexedSection, ...]] = {}
        self._documents = {
            doc.document_id: doc.model_copy()
            for doc in sorted(documents, key=lambda item: (item.file_name.casefold(), item.document_id))
        }

    @property
    def identity(self) -> EvidenceIndexIdentity:
        """Return the immutable identity of the snapshot this navigator reads."""

        return self._identity

    @property
    def chunk_count(self) -> int:
        """Return the number of Chunks in the snapshot."""

        return self._identity.chunk_count

    @property
    def document_count(self) -> int:
        """返回当前版本的文档数，用于判断是否需要确认范围。"""
        return len(self._documents)

    def read_session(self) -> AbstractContextManager[None]:
        """划定一次工具读的范围，内存快照无需保留额外状态。"""
        return nullcontext()

    @abstractmethod
    def chunk(self, chunk_id: str) -> DocumentChunk:
        """按主键读独立副本，缺失时抛出 UnknownChunkError。"""

    def list_documents(self) -> list[IndexedDocument]:
        """按文件名列出文档目录，同名文件保留独立身份。"""
        return [doc.model_copy() for doc in self._documents.values()]

    def document(self, document_id: str) -> IndexedDocument:
        """按索引身份读取目录记录，无需查询正文。"""
        doc = self._documents.get(document_id)
        if doc is None:
            raise UnknownChunkError("document is not in the index snapshot")
        return doc.model_copy()

    @abstractmethod
    def document_chunk(self, document_id: str, offset: int) -> DocumentChunk:
        """按文档内已索引片段的 0-based 顺序读取，跳过位置缺口。"""

    def document_chunks(self, document_id: str) -> list[DocumentChunk]:
        """按原文顺序读取一篇文档，供入库后的离线整理使用。"""
        return [self.document_chunk(document_id, offset) for offset in range(self.document(document_id).chunk_count)]

    @abstractmethod
    def document_page(self, document_id: str, page: int) -> tuple[DocumentChunk, ...]:
        """读取一篇论文的指定物理页，包含与该页相交的原文块。"""

    @abstractmethod
    def _table_candidates(self, document_id: str) -> Sequence[DocumentChunk]:
        """读取同篇论文中可能以表号开头的块。"""

    def document_table(self, document_id: str, number: str) -> tuple[DocumentChunk, ...]:
        """按表题定位结构化表块，旧索引以唯一表题所在的原文页补齐列头和表体。"""
        captions = [chunk for chunk in self._table_candidates(document_id)
                    if (title := TABLE_CAPTION_START.match(chunk.content)) and title[1] == number]
        table_ids = {chunk.metadata.get("table_id") for chunk in captions}
        if len(table_ids) == 1 and None not in table_ids:
            return tuple(sorted(captions, key=lambda chunk: chunk.chunk_index))
        pages = {chunk.page_start for chunk in captions}
        if len(pages) != 1 or None in pages:
            return ()
        page, = pages
        chunks = self.document_page(document_id, page)
        # 旧索引同页多表且没有结构归属时，整页不能当作单张表的证据。
        if any((title := TABLE_CAPTION_START.match(chunk.content)) and title[1] != number for chunk in chunks):
            return ()
        return chunks

    def document_table_caption(self, document_id: str, dataset: str) -> tuple[str, DocumentChunk] | None:
        """按完整数据集名定位唯一编号的结果表，返回原文表题作为定位锚点。"""
        matches: dict[str, list[DocumentChunk]] = {}
        for chunk in self._table_candidates(document_id):
            title = _TABLE_DATASET_TITLE.match(chunk.content)
            if title and title[2].casefold() == dataset.casefold():
                matches.setdefault(title[1], []).append(chunk)
        if len(matches) != 1:
            return None
        number, = matches
        captions = matches[number]
        if len({(chunk.page_start, chunk.metadata.get("table_id")) for chunk in captions}) != 1:
            return None
        return number, min(captions, key=lambda chunk: chunk.chunk_index)

    @abstractmethod
    def _positions(self, document_id: str, start: int, end: int) -> dict[int, DocumentChunk]:
        """查询同文档内闭区间，键为原始 chunk_index。"""

    def list_sections(self, document_id: str) -> tuple[IndexedSection, ...]:
        """按文档原序返回连续章节的首块；同名但不连续的章节保持独立。"""
        self.document(document_id)
        if document_id in self._sections:
            return self._sections[document_id]
        sections = []
        previous_heading, previous_index = None, -2
        for chunk_id, index, heading in sorted(self._section_rows(document_id), key=lambda row: row[1]):
            if isinstance(heading, str) and heading and (heading != previous_heading or index != previous_index + 1):
                sections.append(IndexedSection(chunk_id=chunk_id, document_id=document_id,
                                               heading_path=heading, chunk_index=index, end_index=index))
            elif isinstance(heading, str) and heading:
                sections[-1] = sections[-1].model_copy(update={"end_index": index})
            previous_heading, previous_index = heading, index
        self._sections[document_id] = tuple(sections)
        return self._sections[document_id]

    @abstractmethod
    def _section_rows(self, document_id: str) -> Sequence[tuple[str, int, str | None]]:
        """只读取单篇目录所需字段，不载入整库正文和向量。"""

    def neighborhood(
        self,
        chunk_id: str,
        *,
        before: int = 1,
        after: int = 1,
    ) -> EvidenceNeighborhood:
        """Return the anchor and up to ``before`` / ``after`` adjacent Chunks of its own document.

        Adjacency is the exact ``chunk_index`` sequence: a missing index stops the walk instead of
        jumping over the gap, and the walk never leaves the anchor's ``document_id``. A ``chunk_id``
        absent from this snapshot raises ``UnknownChunkError``; there is no cross-document or
        cross-index fallback.
        """

        before = _validate_radius(before, name="before")
        after = _validate_radius(after, name="after")
        anchor = self.chunk(chunk_id)
        return self._neighbourhood(anchor, before=before, after=after)

    def previous_page_continuation(self, chunk_id: str) -> DocumentChunk | None:
        """为以英文小写词起头的正文查找前页同章节，最多越过一条插入图表题注。"""
        anchor = self.chunk(chunk_id)
        heading = anchor.metadata.get("heading_path")
        page = anchor.page_start
        text = anchor.content.lstrip()
        if not heading or page is None or page <= 1 or not re.match(r"[a-z]{2,}\b", text) or _CAPTION_START.match(text):
            return None
        # 只有可能跨页接续的锚点才需要查询邻块。
        near = self._neighbourhood(anchor, before=2, after=0)
        for previous in reversed(near.previous):
            if previous.metadata.get("heading_path") != heading:
                return None
            caption = _CAPTION_START.match(previous.content.lstrip())
            if caption and previous.page_start == page:
                continue
            if not caption and previous.page_start == page - 1 and previous.page_end in (page - 1, page):
                return previous
            return None
        return None

    def section(self, chunk_id: str) -> tuple[DocumentChunk, ...]:
        """按原始顺序返回同标题的连续块，遇到边界或索引缺口即停止。"""
        anchor = self.chunk(chunk_id)
        heading = anchor.metadata.get("heading_path")
        if not isinstance(heading, str) or not heading:
            return ()
        section = next((item for item in self.list_sections(anchor.document_id)
                        if item.chunk_index <= anchor.chunk_index <= item.end_index), None)
        if section is None:
            return ()
        chunks = []
        for start in range(section.chunk_index, section.end_index + 1, 256):
            end = min(section.end_index, start + 255)
            positions = self._positions(anchor.document_id, start, end)
            for index in range(start, end + 1):
                chunk = positions.get(index)
                if chunk is None or chunk.metadata.get("heading_path") != heading:
                    raise EvidenceNavigationError("章节目录与当前快照正文不一致")
                chunks.append(chunk.model_copy(deep=True))
        return tuple(chunks)

    def _neighbourhood(
        self,
        anchor: DocumentChunk,
        *,
        before: int,
        after: int,
    ) -> EvidenceNeighborhood:
        """Walk exact adjacent positions inside the anchor's document and compute the real page span."""

        # Neighbours are looked up only in the anchor's own document table, so another document that
        # happens to use the same chunk_index values can never appear here.
        positions = self._positions(
            anchor.document_id, max(0, anchor.chunk_index - before), anchor.chunk_index + after,
        ) if before or after else {}
        previous: list[DocumentChunk] = []
        for offset in range(1, before + 1):
            neighbor = positions.get(anchor.chunk_index - offset)
            if neighbor is None:
                break
            previous.append(neighbor)
        # Emit in document order: farthest first, nearest last.
        previous.reverse()

        following: list[DocumentChunk] = []
        for offset in range(1, after + 1):
            neighbor = positions.get(anchor.chunk_index + offset)
            if neighbor is None:
                break
            following.append(neighbor)

        page_starts = [
            chunk.page_start
            for chunk in (*previous, anchor, *following)
            if chunk.page_start is not None
        ]
        page_ends = [
            chunk.page_end
            for chunk in (*previous, anchor, *following)
            if chunk.page_end is not None
        ]
        return EvidenceNeighborhood(
            anchor=anchor,
            previous=tuple(chunk.model_copy(deep=True) for chunk in previous),
            following=tuple(chunk.model_copy(deep=True) for chunk in following),
            identity=self._identity,
            page_start=min(page_starts) if page_starts else None,
            page_end=max(page_ends) if page_ends else None,
        )


class EvidenceNavigator(SnapshotNavigator):
    """从已装载的离线快照读取正文和相邻块。"""

    def __init__(
        self, chunks: Sequence[DocumentChunk], identity: EvidenceIndexIdentity, *,
        source_names: Mapping[str, SourceCatalogText] | None = None,
    ) -> None:
        """核对快照块身份。发布清单登记的名称优先于块内名称。"""
        self._by_id: dict[str, DocumentChunk] = {}
        self._by_document: dict[str, dict[int, DocumentChunk]] = {}
        for chunk in chunks:
            if not isinstance(chunk, DocumentChunk):
                raise EvidenceNavigationError(
                    f"snapshot contains {type(chunk).__name__}, expected DocumentChunk"
                )
            if chunk.chunk_id in self._by_id:
                raise EvidenceNavigationError(f"duplicate chunk_id in snapshot: {chunk.chunk_id}")
            positions = self._by_document.setdefault(chunk.document_id, {})
            if chunk.chunk_index in positions:
                raise EvidenceNavigationError(
                    f"duplicate chunk_index in snapshot: {chunk.document_id}#{chunk.chunk_index}"
                )
            self._by_id[chunk.chunk_id] = chunk
            positions[chunk.chunk_index] = chunk
        if len(self._by_id) != identity.chunk_count:
            raise EvidenceNavigationError(
                f"snapshot has {len(self._by_id)} chunks but identity declares {identity.chunk_count}"
            )

        # 本地快照从已有块一次性汇总目录，后续选文无需重扫正文。
        documents = []
        for document_id, positions in self._by_document.items():
            chunks = positions.values()
            first = positions[min(positions)]
            abstract = None
            if source_names is not None and document_id in source_names:
                record = source_names[document_id]
                title, aliases = record[:2]
                abstract = record[2] if len(record) == 3 else None
            else:
                raw_title, raw_aliases = first.metadata.get("title"), first.metadata.get("aliases")
                title = raw_title if isinstance(raw_title, str) else None
                aliases = tuple(name for name in raw_aliases if isinstance(name, str)) if isinstance(
                    raw_aliases, (tuple, list),
                ) else ()
            documents.append(IndexedDocument(
                document_id=document_id,
                file_name=first.file_name,
                chunk_count=len(positions),
                page_start=min((chunk.page_start for chunk in chunks if chunk.page_start is not None), default=None),
                page_end=max((chunk.page_end for chunk in chunks if chunk.page_end is not None), default=None),
                title=title, aliases=aliases, abstract=abstract,
            ))
        super().__init__(identity, documents)

    def chunk(self, chunk_id: str) -> DocumentChunk:
        """读同版本的块，即使调用方修改返回值也能继续核对原文。"""
        _validate_chunk_id(chunk_id)
        chunk = self._by_id.get(chunk_id)
        if chunk is None:
            raise UnknownChunkError(f"chunk_id {chunk_id!r} is not in index {self.identity.collection_name!r}")
        return chunk.model_copy(deep=True)

    def document_chunk(self, document_id: str, offset: int) -> DocumentChunk:
        """按文档内存在的片段排序读取，允许旧索引的位置存在缺口。"""
        positions = self._by_document.get(document_id)
        if positions is None or not 0 <= offset < len(positions):
            raise UnknownChunkError("document passage is not in the index snapshot")
        return self.chunk(positions[sorted(positions)[offset]].chunk_id)

    def document_page(self, document_id: str, page: int) -> tuple[DocumentChunk, ...]:
        """从按文档分组的内存块中提取指定页，保留原文顺序。"""
        self.document(document_id)
        return tuple(self.chunk(chunk.chunk_id) for _, chunk in sorted(self._by_document[document_id].items())
                     if chunk.page_start is not None and chunk.page_end is not None
                     and chunk.page_start <= page <= chunk.page_end)

    def _table_candidates(self, document_id: str) -> Sequence[DocumentChunk]:
        """使用内存中的同篇原文查找表题，返回独立块副本。"""
        self.document(document_id)
        return [self.chunk(chunk.chunk_id) for chunk in self._by_document[document_id].values()
                if TABLE_CAPTION_START.match(chunk.content)]

    def _section_rows(self, document_id: str) -> Sequence[tuple[str, int, str | None]]:
        """复用内存快照的章节元数据。"""
        return [(chunk.chunk_id, chunk.chunk_index, chunk.metadata.get("heading_path"))
                for chunk in self._by_document[document_id].values()]

    def _positions(self, document_id: str, start: int, end: int) -> dict[int, DocumentChunk]:
        """内存已按文档分组，可直接按位置读取。"""
        return self._by_document[document_id]
