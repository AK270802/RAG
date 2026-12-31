"""Chunking and hybrid retrieval: BM25 and dense embeddings, fused by rank."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

Embedder = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(source: str, text: str, size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Pack whole words into chunks of up to `size` characters with a word overlap."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    words, chunks, start = text.split(), [], 0
    while start < len(words):
        end, length = start, 0
        while end < len(words) and (end == start or length + len(words[end]) + 1 <= size):
            length += len(words[end]) + 1
            end += 1
        chunks.append(Chunk(source, len(chunks), " ".join(words[start:end])))
        if end == len(words):
            break
        back, kept = end, 0
        while back - 1 > start and kept + len(words[back - 1]) + 1 <= overlap:
            back -= 1
            kept += len(words[back]) + 1
        start = back
    return chunks


class Index:
    """In-memory index. `mode` is "bm25", "dense" or "hybrid"."""

    def __init__(self, embed: Embedder | None = None):
        self.embed = embed
        self.chunks: list[Chunk] = []
        self._terms: list[Counter[str]] = []
        self._vectors: np.ndarray | None = None

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        if self.embed:
            vectors = self._normalise(self.embed([c.text for c in chunks]))
            self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        self.chunks.extend(chunks)
        self._terms.extend(Counter(tokenize(c.text)) for c in chunks)

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[int]:
        n = len(self.chunks)
        lengths = [sum(t.values()) for t in self._terms]
        average = sum(lengths) / n or 1
        scores = [0.0] * n
        for term in set(tokenize(query)):
            df = sum(term in t for t in self._terms)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, terms in enumerate(self._terms):
                tf = terms[term]
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
        return sorted((i for i in range(n) if scores[i] > 0), key=lambda i: -scores[i])

    def _dense(self, query: str) -> list[int]:
        scores = self._vectors @ self._normalise(self.embed([query]))[0]
        return [int(i) for i in np.argsort(-scores)]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Chunk]:
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown mode: {mode}")
        if mode == "dense" and not self.embed:
            raise ValueError("dense search needs an embedding model")
        if not self.chunks or not tokenize(query):
            return []
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self._bm25(query))
        if mode in ("dense", "hybrid") and self.embed:
            rankings.append(self._dense(query))
        # Reciprocal rank fusion
        fused: Counter[int] = Counter()
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (60 + rank + 1)
        return [self.chunks[i] for i, _ in fused.most_common(k)]


def minilm() -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    return lambda texts: model.encode(list(texts))
