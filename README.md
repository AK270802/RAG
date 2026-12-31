# RAG: ingestion and retrieval experiments

The retrieval half of a RAG system, built in notebooks. Answer generation and evaluation are not built yet.

```mermaid
flowchart LR
  PDF --> Chunk[Chunk 1000 / 200] --> Embed[all-MiniLM-L6-v2] --> Chroma[(Chroma)] --> Retrieve
```

See `notebook/pdf_loader.ipynb`.

## Current limits

- Fixed-size chunks ignore headings and tables.
- Dense retrieval only: no keyword search or re-ranking.
- No labelled questions, so retrieval quality is unmeasured.

## Roadmap

Next, I am rebuilding these notebooks into a web application, with a Dockerfile, tests and an evaluation.


| Step | Measure |
|---|---|
| Labelled question set | Recall@k, mean reciprocal rank |
| Hybrid search and re-ranking | Change in the same measures |
| Generation with citations | Citation accuracy, unsupported-claim rate |
| Refuse when evidence is weak | Correct refusals on unanswerable questions |
