"""Hybrid retrieval: combine vector and BM25 results with Reciprocal Rank
Fusion (RRF), then return merged candidates for reranking.

RRF is robust because it works on ranks rather than raw scores, so it doesn't
matter that cosine similarity and BM25 live on different scales.
"""
from typing import Dict, List

from .store import store

RRF_K = 60  # standard constant; dampens the influence of very low ranks


def hybrid_search(query: str, top_k: int) -> List[Dict]:
    vec = store.vector_search(query, top_k)
    bm25 = store.bm25_search(query, top_k)

    fused: Dict[str, Dict] = {}

    def fuse(results: List[Dict], score_key: str):
        for rank, item in enumerate(results):
            cid = item["chunk_id"]
            entry = fused.setdefault(cid, {
                "chunk_id": cid,
                "text": item["text"],
                "source": item["source"],
                "page": item["page"],
                "vector_score": None,
                "bm25_score": None,
                "rrf": 0.0,
            })
            entry["rrf"] += 1.0 / (RRF_K + rank + 1)
            entry[score_key] = item["score"]

    fuse(vec, "vector_score")
    fuse(bm25, "bm25_score")

    merged = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
    return merged[:top_k]
