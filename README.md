# Hybrid Retrieval & Eval Engine

Vector search on its own is bad at hard rules. You say "no agencies", "no unpaid" or "remote only", and those jobs still show up. In this small job-matching pipeline, deterministic code filters them out first, and then BM25, dense retrieval, and a cross-encoder reranker do the ranking.

I built it mainly to learn two things: how to keep hard "no X" constraints out of the embedding model, and how to measure retrieval misses with a script instead of eyeballing the output.

## How it works

1. `src/filters.py` reads a plain-text query, extracts `min_stipend`, `allow_agency`, and `locations`, and validates them with Pydantic.
2. Jobs that violate these rules are dropped before retrieval, so the ranking models never see them.
3. `src/retrieval.py` runs BM25 (`BM25Okapi`) and dense search (`BAAI/bge-small-en-v1.5`), then merges the two lists with Reciprocal Rank Fusion (`k=60`).
4. `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each `(query, job_description)` pair and selects the final top K.
5. `src/api.py` exposes a FastAPI app with `POST /search` and `GET /evals/latest`. An optional MCP server (`src/mcp_server.py`) lets you call the pipeline directly from Claude Desktop.

## Eval results

The current test set is synthetic and small (3 queries, 8 jobs in `data/jobs.csv`, `K = 2–3`), so don't read too much into the absolute numbers yet. Raw output lives in `evals/eval_report.json`.

| Metric | Score |
| :--- | :--- |
| Precision@K | 0.7778 |
| Recall@K | 0.8889 |
| MRR | 1.0000 |
| nDCG@K | *run snippet below* |
| Constraint violation rate | 0.00% |

The top result was relevant for all 3 queries, and no job slipped past the agency or stipend filters.

## A bug I fixed

Removing salary text like `50k+` left a stray `+` in `clean_query`. Changing the regex to `\d+k\+?` (without the closing `\b`) fixed it.

## What's still rough

* **Rigid constraint parser:** If you word a constraint in a way the parser doesn't recognise, it slips through.
* **Reranker ordering on broad queries:** For a broad query about LLM agents and evals, it ranked Job 6 (Product Engineer Intern) above Job 8 (LLM Eval Engineer). I want to test query expansion and reranker calibration next.
* **Literal keyword grounding:** The grounding check only caught "remote" on Job 8 because the posting says "evaluation loops" instead of "evals". A lightweight synonym map should fix this.

## Running it

```bash
pip install -r requirements.txt
uvicorn src.api:app --reload
