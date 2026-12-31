"""Recall@k and MRR on the small demo set. Run with `python -m eval.run`."""
import json
import os
from pathlib import Path

from app.retrieval import Index, chunk_text, minilm

HERE = Path(__file__).parent


def evaluate(index: Index, mode: str, k: int = 3) -> tuple[float, float, float]:
    cases = json.loads((HERE / "questions.json").read_text())
    top1 = topk = reciprocal = 0.0
    for case in cases:
        sources = [c.source for c in index.search(case["question"], k=len(index.chunks), mode=mode)]
        if case["source"] in sources:
            rank = sources.index(case["source"]) + 1
            top1 += rank == 1
            topk += rank <= k
            reciprocal += 1 / rank
    n = len(cases)
    return top1 / n, topk / n, reciprocal / n


if __name__ == "__main__":
    bm25_only = bool(os.getenv("RAG_BM25_ONLY"))
    index = Index(None if bm25_only else minilm())
    for path in sorted((HERE / "corpus").glob("*.txt")):
        index.add(chunk_text(path.name, path.read_text()))
    print("mode    recall@1  recall@3  MRR")
    for mode in ["bm25"] if bm25_only else ["bm25", "dense", "hybrid"]:
        print("{:<7} {:.2f}      {:.2f}      {:.2f}".format(mode, *evaluate(index, mode)))
