import time
from typing import Any, Dict, List
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from .filters import parse_intent

EMBEDDER_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetriever:
    def __init__(self, csv_path: str = "data/jobs.csv"):
        self.df = pd.read_csv(csv_path)
        self.embedder = SentenceTransformer(EMBEDDER_NAME)
        self.reranker = CrossEncoder(RERANKER_NAME)

    def _hard_filter(self, df: pd.DataFrame, filters) -> pd.DataFrame:
        out = df[df["stipend"] >= filters.min_stipend]
        if not filters.allow_agency:
            out = out[out["is_agency"] == False]  # noqa: E712
        if filters.locations:
            out = out[out["location"].isin(filters.locations)]
        return out.reset_index(drop=True)

    def search(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        t0 = time.perf_counter()
        filters = parse_intent(query)
        filtered = self._hard_filter(self.df, filters)
        if filtered.empty:
            return {
                "filters": filters.model_dump(),
                "latency_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 2)},
                "results": [],
            }

        docs = (filtered["title"] + " " + filtered["desc"]).tolist()

        # 1. BM25
        t_bm25 = time.perf_counter()
        tokenized_docs = [d.lower().split() for d in docs]
        bm25 = BM25Okapi(tokenized_docs)
        bm25_scores = bm25.get_scores(filters.clean_query.lower().split())
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_scores.argsort()[::-1])}
        bm25_ms = round((time.perf_counter() - t_bm25) * 1000, 2)

        # 2. Dense vector search
        t_dense = time.perf_counter()
        doc_embs = self.embedder.encode(docs, normalize_embeddings=True)
        q_emb = self.embedder.encode([filters.clean_query], normalize_embeddings=True)[0]
        dense_scores = doc_embs @ q_emb
        dense_ranks = {idx: rank for rank, idx in enumerate(dense_scores.argsort()[::-1])}
        dense_ms = round((time.perf_counter() - t_dense) * 1000, 2)

        # 3. Reciprocal Rank Fusion (k=60)
        k_rrf = 60
        rrf_scores = {}
        for idx in range(len(filtered)):
            rrf_scores[idx] = (1.0 / (k_rrf + bm25_ranks[idx] + 1)) + (
                1.0 / (k_rrf + dense_ranks[idx] + 1)
            )
        top_candidates = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[: max(top_k * 2, 5)]

        # 4. Cross-encoder reranking
        t_rerank = time.perf_counter()
        rerank_query = filters.expanded_query or filters.clean_query
        pairs = [[rerank_query, docs[i]] for i in top_candidates]
        ce_scores = self.reranker.predict(pairs)
        reranked = sorted(zip(top_candidates, ce_scores), key=lambda x: x[1], reverse=True)[:top_k]
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)

        results: List[Dict[str, Any]] = []
        for idx, score in reranked:
            row = filtered.iloc[idx].to_dict()
            row["rerank_score"] = float(score)
            results.append(row)

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "filters": filters.model_dump(),
            "latency_ms": {
                "bm25_ms": bm25_ms,
                "dense_ms": dense_ms,
                "rerank_ms": rerank_ms,
                "total_ms": total_ms,
            },
            "results": results,
        }
