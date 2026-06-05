"""LLM-as-reranker.

The all-Google stack has no local cross-encoder, so we use Gemini to score how
well each candidate chunk answers the question (0-10) and keep the top ones.
This plays the same role a cross-encoder would: a precise, query-aware second
pass over the cheap first-stage retrieval.
"""
from typing import Dict, List

from .gemini import generate_json

_SYSTEM = (
    "You are a precise relevance grader for an insurance document assistant. "
    "Given a user question and a numbered list of candidate passages, rate how "
    "directly each passage helps answer the question on a 0-10 scale "
    "(10 = directly answers it, 0 = irrelevant). Judge only the text shown."
)


def rerank(query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
    if not candidates:
        return []
    if len(candidates) == 1:
        candidates[0]["rerank_score"] = 10.0
        return candidates

    listing = "\n\n".join(
        f"[{i}] {c['text'][:1200]}" for i, c in enumerate(candidates)
    )
    prompt = (
        f"Question: {query}\n\n"
        f"Candidate passages:\n{listing}\n\n"
        'Return JSON: {"scores": [{"index": <int>, "score": <0-10>}, ...]} '
        "with one entry per passage index shown above."
    )
    try:
        data = generate_json(prompt, system=_SYSTEM)
        scores = {int(s["index"]): float(s["score"]) for s in data.get("scores", [])}
    except Exception:
        # Reranking is best-effort: fall back to the fused order on any failure.
        scores = {}

    for i, c in enumerate(candidates):
        c["rerank_score"] = scores.get(i, 0.0)

    ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]
