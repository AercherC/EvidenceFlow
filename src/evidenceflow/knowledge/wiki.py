"""同版 Wiki 导航数据：派生陈述用于选文，引用按位置回读原始块。"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from evidenceflow.retrieval.clause_bm25 import BM25Index, catalog_terms
from evidenceflow.retrieval.evidence_navigation import UnknownChunkError

TOPICS = {"representation": "输入表示与结构关系", "generation": "生成与逐步细化",
          "training_evaluation": "训练与评测条件"}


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


class WikiCard(BaseModel):
    """记录编译覆盖范围，避免把少量摘录展示为全文理解。"""
    document_id: str
    file_name: str
    aliases: list[str] = Field(default_factory=list)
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
    def __init__(self, payload: WikiPayload, expected: WikiSource, tools):
        identity = tools.identity
        if (payload.source != expected or identity.collection_name != expected.collection_name
                or identity.index_signature != expected.index_signature):
            raise WikiUnavailable("知识导航与当前原文版本不匹配，请更新导航内容。")
        self.payload = payload
        self.tools = tools
        self.cards = {c.document_id: c for c in payload.cards}
        texts = {key: "\n".join([c.file_name, *c.aliases, *[x.statement for x in c.claims]])
                 for key, c in self.cards.items()}
        self.index = BM25Index(texts, catalog_terms) if texts else None

    def search(self, query: str = "", topic: str | None = None) -> list[dict]:
        """空查询浏览全库；主题筛选只改变导航列表，不修改问答范围。"""
        keys = (self.index.search(query, len(self.cards), positive_only=True) if query.strip() and self.index
                else [] if query.strip() else self.cards)
        return [{"document_id": c.document_id, "file_name": c.file_name,
                 "read_chunks": len(c.read_chunk_ids), "total_chunks": c.total_chunks,
                 "claim_count": len(c.claims), "review_needed": sum(x.review_status == "needs_review" for x in c.claims)}
                for key in keys if (c := self.cards[key]) and (topic is None or any(x.topic == topic for x in c.claims))]

    def card(self, document_id: str) -> WikiCard:
        """未收录的论文不通过标题猜测身份。"""
        if document_id not in self.cards:
            raise KeyError(document_id)
        return self.cards[document_id]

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
        if (chunk.document_id != card.document_id or chunk.file_name != card.file_name
                or (chunk.page_start, chunk.page_end) != (claim.page_start, claim.page_end)
                or not 0 <= claim.span_start < claim.span_end <= len(chunk.content)
                or chunk.content[claim.span_start:claim.span_end] != claim.quote):
            raise WikiUnavailable("此条原文锚点与当前正文不一致，请重新构建知识导航。")
        return claim.quote, neighborhood


def wiki_path(directory: Path, signature: str) -> Path:
    """发布签名只作单个文件名；不允许状态值改变导航目录。"""
    if not signature or any(c in signature for c in '/\\:') or signature in {".", ".."}:
        raise WikiUnavailable("原文版本标识不能用于定位知识导航。")
    return directory / f"{signature}.json"
