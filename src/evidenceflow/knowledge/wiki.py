"""同版 Wiki 导航数据：派生陈述用于选文，引用按位置回读原始块。"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from evidenceflow.domain.chunk import DocumentChunk
from evidenceflow.domain.evidence import IndexedDocument
from evidenceflow.retrieval.clause_bm25 import BM25Index, catalog_terms
from evidenceflow.retrieval.evidence_navigation import UnknownChunkError
from evidenceflow.retrieval.source_scope import SourceScopeResolver, source_name_key

TOPICS = {"representation": "输入表示与结构关系", "generation": "生成与逐步细化",
          "training_evaluation": "训练与评测条件"}

_WIKI_STOP_TERMS = frozenset("哪篇 工作 论文 研究 方法 这篇 模型 找到 想找 一篇 两篇 文献 对比 结果 采用 还有 在哪 分别".split())
# 大写指标缩写和带版本号的数据集名是用户明确给出的主题标识。
_TOPIC_IDENTIFIERS = re.compile(r"(?<![A-Za-z0-9-])(?:[A-Z][A-Z0-9]{2,}|[A-Za-z]+-\d+)(?![A-Za-z0-9-])")
# 带加号的模型名保留完整拼写，避免把 PointNet++ 的训练问题转给引用它的论文。
_SYMBOLIC_MODEL_NAME = re.compile(r"(?<![A-Za-z0-9_+-])[A-Za-z][A-Za-z0-9_-]*\+{1,2}(?![A-Za-z0-9_+-])")


def _wiki_terms(text: str) -> list[str]:
    """从 Wiki 词项中去除通用问法和论文套语，保留区分论文的内容词。"""
    return [term for term in catalog_terms(text) if term not in _WIKI_STOP_TERMS]


class WikiUnavailable(ValueError):
    """派生数据不可用时只影响导航，不阻止原文问答。"""


class WikiSource(BaseModel):
    """复用原文生命周期身份，数据库由服务端配置提供。"""
    knowledge_base_id: str
    database: str
    collection_name: str
    index_signature: str


class WikiClaim(BaseModel):
    """引文定位与语义审核分开；未经逐条审核的陈述不会自动标为可信。"""
    statement: str = Field(min_length=1)
    topic: Literal["representation", "generation", "training_evaluation"]
    document_id: str
    chunk_id: str
    quote: str = Field(min_length=1)
    span_start: int = Field(ge=0)
    span_end: int = Field(gt=0)
    page_start: int | None
    page_end: int | None
    review_status: Literal["unreviewed", "needs_review"] = "unreviewed"
    review_note: str | None = None

    @model_validator(mode="after")
    def validate_span(self):
        """位置长度必须对应保存的逐字引文，实际内容在回读时核对。"""
        if self.span_end - self.span_start != len(self.quote):
            raise ValueError("wiki_quote_span_length")
        return self

    def matches_chunk(self, chunk: DocumentChunk, file_name: str) -> bool:
        """仅核验原文出处与逐字片段，语义审核状态由卡片独立记录。"""
        return (chunk.chunk_id == self.chunk_id and chunk.document_id == self.document_id
                and chunk.file_name == file_name
                and (chunk.page_start, chunk.page_end) == (self.page_start, self.page_end)
                and self.span_end <= len(chunk.content)
                and chunk.content[self.span_start:self.span_end] == self.quote)


class WikiCard(BaseModel):
    """记录编译覆盖范围，避免把少量摘录展示为全文理解。"""
    document_id: str
    file_name: str
    aliases: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    read_chunk_ids: list[str]
    total_chunks: int = Field(gt=0)
    claims: list[WikiClaim]

    @model_validator(mode="after")
    def validate_sources(self):
        """卡片内引用只能来自自身已读块，覆盖数不能超过原文块数。"""
        read = set(self.read_chunk_ids)
        if len(read) != len(self.read_chunk_ids) or len(read) > self.total_chunks:
            raise ValueError("wiki_invalid_coverage")
        if any(c.document_id != self.document_id or c.chunk_id not in read for c in self.claims):
            raise ValueError("wiki_cross_document_claim")
        return self


class WikiPayload(BaseModel):
    """只读取运行所需字段；编译日志和失败项继续留在原始产物中。"""
    source: WikiSource
    cards: list[WikiCard]

    @model_validator(mode="after")
    def unique_documents(self):
        """文档 ID 唯一，避免列表和详情读取到不同卡片。"""
        if len({c.document_id for c in self.cards}) != len(self.cards):
            raise ValueError("wiki_duplicate_document")
        return self


class WikiNotebook:
    """绑定单次请求的工具快照，不接受浏览器指定数据库或原文路径。"""
    def __init__(
        self, payload: WikiPayload, expected: WikiSource, tools, *, documents: Sequence[IndexedDocument] = (),
    ):
        identity = tools.identity
        if (payload.source != expected or identity.collection_name != expected.collection_name
                or identity.index_signature != expected.index_signature):
            raise WikiUnavailable("知识导航与当前原文版本不匹配，请更新导航内容。")
        self.payload = payload
        self.tools = tools
        self.cards = {c.document_id: c for c in payload.cards}
        names: dict[str, set[str]] = defaultdict(set)
        for card in self.cards.values():
            for name in (card.file_name, Path(card.file_name).stem):
                names[source_name_key(name)].add(card.document_id)
        # 同版目录保留重名，即使其中一篇暂时没有发布 Wiki 卡片。
        for document in documents:
            for name in (document.title, *document.aliases):
                if name:
                    names[source_name_key(name)].add(document.document_id)
        # 编译器生成的别名可能提及其他工作，已登记的身份优先。
        known_names = set(names)
        for card in self.cards.values():
            for alias in card.aliases:
                key = source_name_key(alias)
                if key not in known_names:
                    names[key].add(card.document_id)
        self._sources = SourceScopeResolver({}, {}, names)
        texts = {key: "\n".join([c.file_name, *c.aliases, *c.keywords, *[x.statement for x in c.claims]])
                 for key, c in self.cards.items()}
        self.index = BM25Index(texts, _wiki_terms) if texts else None

    def search(self, query: str = "", topic: str | None = None) -> list[dict]:
        """空查询浏览全库；主题筛选只改变导航列表，不修改问答范围。"""
        _, cards = self._ranked_cards(query)
        return [self._summary(card) for card in cards
                if topic is None or any(claim.topic == topic for claim in card.claims)]

    def _ranked_cards(self, query: str) -> tuple[bool, list[WikiCard]]:
        """显式浏览和自动补证共用同版目录与候选顺序。"""
        exact = self._sources.lookup(query)
        if exact is not None:
            return True, [self.cards[exact]] if exact in self.cards else []
        if query.strip() and self.index:
            ranked = self.index.search(query, len(self.cards), positive_only=True)
            return False, [self.cards[key] for key in ranked]
        return False, list(self.cards.values())

    @staticmethod
    def _summary(card: WikiCard) -> dict:
        """返回公共 Wiki 列表和导航工具共用的论文摘要字段。"""
        return {"document_id": card.document_id, "file_name": card.file_name,
                "read_chunks": len(card.read_chunk_ids), "total_chunks": card.total_chunks,
                "claim_count": len(card.claims), "review_needed": sum(c.review_status == "needs_review" for c in card.claims)}

    def card(self, document_id: str) -> WikiCard:
        """未收录的论文不通过标题猜测身份。"""
        if document_id not in self.cards:
            raise KeyError(document_id)
        return self.cards[document_id]

    def source_candidates(self, query: str) -> list[dict]:
        """自动补证只建议有同主题线索的论文，普通 Wiki 搜索继续保留宽召回。"""
        exact, cards = self._ranked_cards(query)
        if exact:
            return [self._summary(card) for card in cards]
        terms = set(_wiki_terms(query))
        identifiers = {match.casefold() for match in _TOPIC_IDENTIFIERS.findall(query)}
        models = {match.casefold() for match in _SYMBOLIC_MODEL_NAME.findall(query)}
        candidates = []
        for card in cards:
            names = " ".join([Path(card.file_name).stem, *card.aliases])
            if models and not models.issubset(match.casefold() for match in _SYMBOLIC_MODEL_NAME.findall(names)):
                continue
            topics = f"{names} {' '.join(card.keywords)}"
            claims = " ".join(claim.statement for claim in card.claims)
            if identifiers and not identifiers.intersection(
                match.casefold() for match in _TOPIC_IDENTIFIERS.findall(f"{topics} {claims}")
            ):
                # 仅有通用主题词重合时，不能用不相关候选消耗一次原文补搜。
                continue
            if terms.intersection(_wiki_terms(topics)) or len(terms.intersection(_wiki_terms(claims))) >= 2:
                candidates.append(self._summary(card))
        return candidates

    def select_claims(self, document_id: str, query: str) -> list[tuple[int, WikiClaim]]:
        """最多呈现三条查询词重合度较高的陈述，返回原始索引用于核对引文。"""
        terms = set(catalog_terms(query))
        indexed_claims = enumerate(self.card(document_id).claims)
        # 标题或别名命中时，陈述可能都不含查询词；同分按卡片原顺序展示。
        return sorted(indexed_claims, key=lambda item: -len(terms.intersection(
            catalog_terms(item[1].statement),
        )))[:3]

    def read_claim(self, document_id: str, claim_index: int):
        """逐字匹配与页码核验后返回原文，失效或被篡改的锚点拒绝展示。"""
        card = self.card(document_id)
        if not 0 <= claim_index < len(card.claims):
            raise KeyError(claim_index)
        claim = card.claims[claim_index]
        try:
            neighborhood = self.tools.open(claim.chunk_id, before=1, after=1)
        except UnknownChunkError:
            raise WikiUnavailable("此条原文锚点已失效，请重新构建知识导航。") from None
        chunk = neighborhood.anchor
        if not claim.matches_chunk(chunk, card.file_name):
            raise WikiUnavailable("此条原文锚点与当前正文不一致，请重新构建知识导航。")
        return claim.quote, neighborhood


def wiki_path(directory: Path, signature: str, collection_name: str | None = None) -> Path:
    """新文件按物理集合分目录，支持内容签名相同的重建和回滚。"""
    parts = (signature,) if collection_name is None else (signature, collection_name)
    if any(not part or part in {".", ".."} or any(c in part for c in '/\\:') for part in parts):
        raise WikiUnavailable("原文版本标识不能用于定位知识导航。")
    return directory.joinpath(*parts[1:], f"{signature}.json")


def published_wiki_path(directory: Path, signature: str, collection_name: str) -> Path:
    """优先加载物理集合对应的文件，兼容旧版平铺的 Wiki 产物。"""
    path = wiki_path(directory, signature, collection_name)
    return path if path.is_file() else wiki_path(directory, signature)
