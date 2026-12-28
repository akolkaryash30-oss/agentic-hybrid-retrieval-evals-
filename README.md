# Hybrid Retrieval & Eval Engine

Vector search on its own is bad at hard rules. You say "no agencies", "no unpaid" or "remote only", and those jobs still show up. So in this small job-matching pipeline, code filters them out first, and then BM25, dense retrieval and a cross-encoder reranker do the ranking.

I built it mainly to learn two things: how to keep "no X" constraints out of the embedding model, and how to measure retrieval misses with a script instead of eyeballing the output.

## How it works

1. `src/filters.py` reads a plain-text query, pulls out `min_stipend`, `allow_agency` and `locations`, and validates them with Pydantic.
2. Jobs that break these rules are dropped before retrieval, so the ranking models never see them.
3. `src/retrieval.py` runs BM25 (`BM25Okapi`) and dense search (`BAAI/bge-small-en-v1.5`), then merges the two lists with Reciprocal Rank Fusion (`k=60`).
4. `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each query and job description pair and picks the final top K.
5. `src/api.py` is a FastAPI app with `POST /search` and `GET /evals/latest`. There's also an optional MCP server (`src/mcp_server.py`) if you want to use it from Claude Desktop.

## Eval results

The test set is tiny and synthetic (3 queries, 8 jobs, K = 2–3), so don't read too much into these numbers. Raw output is in `evals/eval_report.json`.

| Metric | Score |
|---|---|
| Precision@K | 0.7778 |
| Recall@K | 0.8889 |
| MRR | 1.0000 |
| Constraint violation rate | 0.00% |

The top result was relevant for all 3 queries, and no job got past the agency or stipend filters.

## A bug I fixed

Removing salary text like `50k+` left a stray `+` in `clean_query`. Changing the regex to `\d+k\+?` (without the closing `\b`) fixed it.

## What's still rough

- The parser is rigid. If you word a constraint in a way it doesn't recognise, it gets through.
- The reranker sometimes gets the order wrong. For a broad query about LLM agents and evals, it put job 6 (Product Engineer Intern) above job 8 (LLM Eval Engineer). I want to try query expansion or calibrating the reranker.
- Keyword matching is too literal. The grounding check only caught "remote" on job 8, because the posting says "evaluation loops" rather than "evals". A basic synonym map should help.

## Running it

```bash
pip install -r requirements.txt
uvicorn src.api:app --reload
```
