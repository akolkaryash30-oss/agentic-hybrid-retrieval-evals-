import json
from fastapi import FastAPI
from pydantic import BaseModel
from .retrieval import HybridRetriever

app = FastAPI(title="Hybrid Retrieval & Eval Engine")
retriever = HybridRetriever("data/jobs.csv")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/search")
def search_jobs(req: SearchRequest):
    return retriever.search(req.query, top_k=req.top_k)


@app.get("/evals/latest")
def latest_evals():
    with open("evals/eval_report.json", "r") as f:
        return json.load(f)
