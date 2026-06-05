"""End-to-end RAG pipeline: retrieve -> rerank -> generate.

Shared by the /ask endpoint and the evaluation harness so both exercise the
exact same path. run_rag() also returns a `_meta` block (per-stage latency +
token usage) that the API layer pops off for observability before responding.
"""
import time
from typing import Dict

from .config import settings
from .gemini import get_usage, start_usage_capture
from .generate import answer_question
from .rerank import rerank
from .retrieval import hybrid_search


def run_rag(question: str) -> Dict:
    start_usage_capture()

    t0 = time.perf_counter()
    candidates = hybrid_search(question, settings.RETRIEVE_TOP_K)
    t1 = time.perf_counter()
    reranked = rerank(question, candidates, settings.RERANK_TOP_K)
    t2 = time.perf_counter()
    result = answer_question(question, reranked)
    t3 = time.perf_counter()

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

    usage = get_usage()
    return {
        "answer": result["answer"],
        "answer_found": result["answer_found"],
        "used_sources": result["used_sources"],
        "sources": sources,
        "_meta": {
            "error": result.get("error"),  # "quota" | None
            "retrieve_ms": (t1 - t0) * 1000,
            "rerank_ms": (t2 - t1) * 1000,
            "generate_ms": (t3 - t2) * 1000,
            "total_ms": (t3 - t0) * 1000,
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "embed_tokens": usage["embed_tokens"],
            "num_sources": len(sources),
            "num_cited": len(result["used_sources"]),
        },
    }
