# Hybrid Retrieval & Eval Engine

A job-search retrieval API combining hard eligibility filters, keyword search, dense retrieval, and cross-encoder reranking.

Semantic similarity alone is not enough for job search. A result can look relevant while violating a user's minimum stipend, location, or agency preference. This repo keeps hard rules in code and leaves ranking to the models.

## How it works

1. **Query parsing** — `src/filters.py` extracts constraints like `min_stipend`, `allow_agency`, and `locations` from plain-text queries. Pydantic validates the parsed filters.
2. **Hard filtering** — Ineligible jobs are dropped before retrieval, so they cannot enter the candidate set.
3. **Hybrid retrieval** — `src/retrieval.py` runs `BM25Okapi` and `BAAI/bge-small-en-v1.5`, then merges both lists with Reciprocal Rank Fusion (`k=60`).
4. **Reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks the retrieved query–job pairs.
5. **Serving** — FastAPI (`src/api.py`) exposes `POST /search` and `GET /evals/latest`. An optional MCP server (`src/mcp_server.py`) lets you call it directly from Claude Desktop.

## Evaluation

The initial sanity-check runs on a small synthetic set of 3 queries and 8 jobs (`K = 2–3`). Raw output is in `evals/eval_report.json`.

| Metric | Result |
| :--- | :--- |
| Precision@K | 0.7778 |
| Recall@K | 0.8889 |
| MRR | 1.0000 |
| Constraint violation rate | 0.00% |

The top result was relevant for all 3 queries, and no job passed the agency or stipend filters when it should have been excluded. These are early sanity-check numbers, not a benchmark of real-world performance.

## A bug I fixed

Stripping salary strings like `50k+` left a stray `+` in `clean_query`. Changing the regex to `\d+k\+?` (without the closing `\b`) fixed it.

## What's still rough

- **Rigid parser:** If a constraint is phrased in a way the parser doesn't recognize, it slips through.
- **Reranker ordering:** For a broad query about LLM agents and evals, it ranked Product Engineer Intern above LLM Eval Engineer.
- **Terminology mismatch:** A query using `"evals"` did not always align cleanly with job descriptions using `"evaluation loops"`.

## Project structure

```text
.
├── src/
│   ├── api.py
│   ├── filters.py
│   ├── retrieval.py
│   └── mcp_server.py
├── data/
│   └── jobs.csv
├── evals/
│   └── eval_report.json
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
