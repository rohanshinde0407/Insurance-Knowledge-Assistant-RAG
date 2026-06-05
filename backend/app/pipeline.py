"""End-to-end RAG pipeline: retrieve -> rerank -> generate.

Shared by the /ask endpoint and the evaluation harness so both exercise the
exact same path.
"""
from typing import Dict

from .config import settings
from .generate import answer_question
from .rerank import rerank
from .retrieval import hybrid_search


def run_rag(question: str) -> Dict:
    candidates = hybrid_search(question, settings.RETRIEVE_TOP_K)
    reranked = rerank(question, candidates, settings.RERANK_TOP_K)
    result = answer_question(question, reranked)

    sources = []
    for i, c in enumerate(reranked, start=1):
        sources.append({
            "id": i,
            "chunk_id": c["chunk_id"],
            "source": c["source"],
            "page": c.get("page"),
            "text": c["text"],
            "vector_score": c.get("vector_score"),
            "bm25_score": c.get("bm25_score"),
            "rerank_score": c.get("rerank_score"),
        })

    return {
        "answer": result["answer"],
        "answer_found": result["answer_found"],
        "used_sources": result["used_sources"],
        "sources": sources,
    }
