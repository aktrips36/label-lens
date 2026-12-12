"""Hybrid retriever: BM25 (keyword) + dense embeddings, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .kb import Doc, KnowledgeBase


EMBED_BATCH_SIZE = 16


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Hit:
    doc: Doc
    score: float  # fused (RRF) score
    similarity: float  # dense cosine similarity, used for thresholding


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.docs = kb.docs
        texts = [d.search_text() for d in self.docs]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self._embedder = None
        self.matrix = self._load_or_build_embeddings(texts)

    # ---------------------------------------------------------------- embeddings
    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(config.EMBED_MODEL)
        return self._embedder

    def _embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:  # bge models recommend an instruction prefix for short queries
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        # Small batches keep peak memory low: ONNX attention memory grows with batch size x text length,
        # and fastembed's default batch of 256 peaked at about 4 GB while building the index.
        vecs = np.array(list(self.embedder.embed(texts, batch_size=EMBED_BATCH_SIZE)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def _load_or_build_embeddings(self, texts: list[str]) -> np.ndarray:
        digest = hashlib.sha256(("\n".join(texts) + config.EMBED_MODEL).encode()).hexdigest()
        path = config.EMBEDDINGS_FILE
        if path.exists():
            cached = np.load(path)
            if str(cached["digest"]) == digest:
                return cached["matrix"]
        matrix = self._embed(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, matrix=matrix, digest=digest)
        return matrix

    # ---------------------------------------------------------------- search
    def _filter(self, domain: str | None) -> np.ndarray:
        if not domain:
            return np.ones(len(self.docs), dtype=bool)
        return np.array([d.domain in (domain, "any") for d in self.docs])

    def bm25_ranking(self, query: str, domain: str | None = None) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        scores = np.where(self._filter(domain), scores, -np.inf)
        return [int(i) for i in np.argsort(-scores) if scores[i] > 0]

    def dense_scores(self, query: str) -> np.ndarray:
        return self.matrix @ self._embed([query], query=True)[0]

    def dense_ranking(self, query: str, domain: str | None = None, sims: np.ndarray | None = None) -> list[int]:
        sims = self.dense_scores(query) if sims is None else sims
        sims = np.where(self._filter(domain), sims, -np.inf)
        return [int(i) for i in np.argsort(-sims) if np.isfinite(sims[i])]

    def search(self, query: str, k: int = 5, domain: str | None = None, mode: str = "hybrid") -> list[Hit]:
        sims = self.dense_scores(query)
        if mode == "bm25":
            order = self.bm25_ranking(query, domain)
            return [Hit(self.docs[i], 1 / (r + 1), float(sims[i])) for r, i in enumerate(order[:k])]
        if mode == "dense":
            order = self.dense_ranking(query, domain, sims)
            return [Hit(self.docs[i], float(sims[i]), float(sims[i])) for i in order[:k]]
        fused: dict[int, float] = {}
        for ranking in (self.bm25_ranking(query, domain)[:50], self.dense_ranking(query, domain, sims)[:50]):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        order = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.docs[i], fused[i], float(sims[i])) for i in order]
