"""为同版来源目录建立轻量语义索引，召回结果只提供文档 ID。"""

from collections.abc import Mapping, Sequence

import numpy as np

from evidenceflow.embedding.base import EmbeddingProvider


class DocumentSemanticIndex:
    """每篇文档保留一条目录向量；正文取块仍由发布索引负责。"""

    def __init__(self, texts: Mapping[str, str], embedding_provider: EmbeddingProvider) -> None:
        """texts 是可用的同版标题、摘要和别名，使用正文召回的归一化模型。"""
        self._document_ids = tuple(sorted(texts))
        self._vectors = np.asarray(
            embedding_provider.embed_documents([texts[document_id] for document_id in self._document_ids]),
            dtype=np.float32,
        )

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[str]:
        """复用线上查询向量按内积选文，同分时按文档 ID 稳定排序。"""
        scores = self._vectors @ np.asarray(query_embedding, dtype=np.float32)
        positions = np.argsort(-scores, kind="stable")[:top_k]
        return [self._document_ids[position] for position in positions]
