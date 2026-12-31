# RAG: hybrid retrieval web app

[![CI](https://github.com/AK270802/RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/AK270802/RAG/actions/workflows/ci.yml)

Upload PDF or text files and search them. The app returns the matching passages with their file and position. It does not generate answers yet.

```mermaid
flowchart LR
  Upload[PDF or text] --> Chunk[Chunk 1000 / 200] --> Index[(In-memory index)]
  Q[Question] --> BM25 --> Fuse[Reciprocal rank fusion]
  Q --> Dense[all-MiniLM-L6-v2] --> Fuse
  Index --> BM25
  Index --> Dense
  Fuse --> Passages[Cited passages]
```

## Quick start

```bash
pip install -r requirements-app.txt
uvicorn app.main:build --factory
# open http://localhost:8000
```

Or with Docker: `docker build -t rag . && docker run -p 8000:8000 rag`

## Evaluation

`python -m eval.run` reports recall@1, recall@3 and mean reciprocal rank for BM25, dense and hybrid search. The set is small: 20 questions over 10 short passages written for this demo. It checks that changes do not make retrieval worse; it does not predict quality on real documents. CI prints the current numbers. On 31 December 2026:

| Mode | recall@1 | recall@3 | MRR |
|---|---|---|---|
| BM25 | 0.55 | 0.85 | 0.72 |
| Dense | 0.75 | 0.95 | 0.85 |
| Hybrid | 0.70 | 1.00 | 0.83 |

## Tests

```bash
pip install -r requirements-test.txt
python -m pytest
```

## Limits

- The index is held in memory and is lost on restart.
- No sign-in or per-user permissions, so do not expose it publicly or upload private files.
- Chunking ignores headings and tables. Scanned PDFs are not read.

## Roadmap

- Answer generation with citations, and refusal when evidence is weak.
- A persistent vector store and a re-ranker.

The earlier experiments are in `notebook/`.
