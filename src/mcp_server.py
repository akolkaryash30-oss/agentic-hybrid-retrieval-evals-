import json
from mcp.server.fastmcp import FastMCP
from src.retrieval import HybridRetriever

mcp = FastMCP("hybrid-job-search")
retriever = HybridRetriever("data/jobs.csv")


@mcp.tool()
def search_jobs(query: str, top_k: int = 3) -> str:
    """Search jobs with deterministic hard filtering, BM25+BGE hybrid RRF, and cross-encoder reranking."""
    res = retriever.search(query, top_k=top_k)
    return json.dumps(res, indent=2)


@mcp.tool()
def get_latest_evals() -> str:
    """Return the latest retrieval evaluation report."""
    with open("evals/eval_report.json", "r") as f:
        return f.read()


if __name__ == "__main__":
    mcp.run()
