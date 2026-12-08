"""索引内的 BM25 候选补充，供子句池和实验 Agent 的单要点补证复用。

BM25 只提供少量词项候选，最终排序仍由重排器决定。

The spec is fixed by the round-2 pre-registration (work/agent_design/candidate_miss): terms are the
embedding model's SentencePiece pieces, lowercased, with '▁'-only and pure-punctuation pieces
dropped; k1 = 1.2, b = 0.75, idf = ln(1 + (N - df + 0.5) / (df + 0.5)); ties break on chunk_id.
"""

from __future__ import annotations

import math
from heapq import nsmallest
from itertools import islice
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)
_CATALOG_TERMS = re.compile(r"[a-z0-9]{2,}|[\u3400-\u9fff]+")
_CATALOG_STOP_WORDS = frozenset(
    "the and a an to of is are was were this that what which how when why where did does do use uses used "
    "for at by in on with it its they their paper study work our we as from has have can could".split()
)


def catalog_terms(text: str) -> list[str]:
    """保留标题和摘要的实词。连续中文取双字词，用同规则匹配在线问题。"""
    terms = []
    for token in _CATALOG_TERMS.findall(text.casefold()):
        if token.isascii():
            if token not in _CATALOG_STOP_WORDS:
                terms.append(token)
        else:
            terms.extend(token[index : index + 2] for index in range(len(token) - 1))
    return terms


def bm25_terms(pieces: Sequence[str]) -> list[str]:
    """Lowercase tokenizer pieces and drop the ones that carry no term.

    A leading '▁' is ignored for the punctuation test but kept in the term, so a word-initial piece
    and the same piece inside a word stay distinct terms.
    """

    terms = []
    for piece in pieces:
        piece = piece.lower()
        core = piece.replace("▁", "")
        if not core or _PUNCT.match(core):
            continue
        terms.append(piece)
    return terms


class SentencePieceTerms:
    """Turn text into BM25 terms with the embedding model's Hugging Face tokenizer."""

    def __init__(self, model_name: str) -> None:
        """Load only the tokenizer files; no model weights."""

        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Fast tokenizers are not safe for concurrent calls (same reason as BgeM3Tokenizer).
        self._lock = threading.Lock()

    def __call__(self, text: str) -> list[str]:
        with self._lock:
            pieces = self._tokenizer.tokenize(text)
        return bm25_terms(pieces)


class BM25Index:
    """Okapi BM25 over a fixed set of documents, ranked by score DESC, chunk_id ASC."""

    def __init__(
        self,
        documents: Mapping[str, str],
        terms: Callable[[str], list[str]],
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        """构建带固定 BM25 权重的倒排表，查询只累加包含查询词的文档。"""

        if not documents:
            raise ValueError("BM25Index needs at least one document")
        self._terms = terms
        self._ids = tuple(sorted(documents))
        self._positions = {chunk_id: position for position, chunk_id in enumerate(self._ids)}
        self.k1, self.b = k1, b
        frequencies = [Counter(terms(documents[chunk_id])) for chunk_id in self._ids]
        lengths = [sum(tf.values()) for tf in frequencies]
        average_length = sum(lengths) / len(lengths) or 1.0
        document_frequency: Counter[str] = Counter()
        for tf in frequencies:
            document_frequency.update(tf.keys())
        n = len(self._ids)
        idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }
        self._postings: dict[str, list[tuple[int, float]]] = {}
        for position, (tf, length) in enumerate(zip(frequencies, lengths)):
            norm = k1 * (1 - b + b * length / average_length)
            for term, frequency in tf.items():
                weight = idf[term] * frequency * (k1 + 1) / (frequency + norm)
                self._postings.setdefault(term, []).append((position, weight))

    @property
    def size(self) -> int:
        return len(self._ids)

    def search(
        self, query: str, top_k: int, *, positive_only: bool = False,
        allowed_ids: set[str] | None = None,
    ) -> list[str]:
        """在可选的片段范围内取前 K，沿用同一快照的 IDF。"""

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        allowed = None if allowed_ids is None else {
            self._positions[cid] for cid in allowed_ids if cid in self._positions
        }
        scores: dict[int, float] = {}
        # 保留查询词的累加顺序和重复次数，避免重构改变同分边界。
        for term in self._terms(query):
            for position, weight in self._postings.get(term, ()):
                if allowed is None or position in allowed:
                    scores[position] = scores.get(position, 0.0) + weight
        positions = nsmallest(top_k, scores, key=lambda pos: (-scores[pos], pos))
        if not positive_only and len(positions) < top_k:
            # 历史调用允许零分补位；正分检索不扫描无关文档。
            eligible = range(len(self._ids)) if allowed is None else sorted(allowed)
            positions.extend(islice((pos for pos in eligible if pos not in scores), top_k - len(positions)))
        return [self._ids[position] for position in positions]
