"""Evaluation harness.

For each question in the eval set we run the full RAG pipeline, then:
  * factual correctness — an LLM judge scores the answer against the expected
    answer / key points (0..1).
  * citation grounding — we confirm the answer actually cited a retrieved source
    that the judge agrees supports it.

The aggregate must clear a pass threshold; the same function backs both the UI
view and the standalone runner (see eval/run_eval.py).
"""
import json
from typing import Dict, List

from .config import settings
from .gemini import generate_json
from .pipeline import run_rag

PASS_THRESHOLD = 0.7  # min average factual score to pass

_JUDGE_SYSTEM = (
    "You are a strict evaluator for an insurance Q&A system. Compare the system's "
    "answer to the expected answer / key facts. Score factual correctness from 0.0 "
    "to 1.0 (1.0 = fully correct and complete, 0.0 = wrong or fabricated). Also "
    "judge whether the answer is grounded in the cited evidence it was given."
)


def _load_eval_set() -> List[Dict]:
    with open(settings.EVAL_SET, "r", encoding="utf-8") as f:
        return json.load(f)


def _judge(question: str, expected: str, answer: str, cited_text: str) -> Dict:
    prompt = (
        f"QUESTION: {question}\n\n"
        f"EXPECTED ANSWER / KEY FACTS: {expected}\n\n"
        f"SYSTEM ANSWER: {answer}\n\n"
        f"EVIDENCE THE SYSTEM CITED:\n{cited_text or '(none)'}\n\n"
        'Return JSON: {"factual_score": <0.0-1.0>, '
        '"citation_grounded": <true|false>, "reasoning": "<one sentence>"}'
    )
    try:
        data = generate_json(prompt, system=_JUDGE_SYSTEM)
        return {
            "factual_score": max(0.0, min(1.0, float(data.get("factual_score", 0.0)))),
            "citation_grounded": bool(data.get("citation_grounded", False)),
            "reasoning": str(data.get("reasoning", "")).strip(),
        }
    except Exception as exc:  # noqa: BLE001
        return {"factual_score": 0.0, "citation_grounded": False,
                "reasoning": f"judge error: {exc}"}


def run_evaluation() -> Dict:
    cases = _load_eval_set()
    results: List[Dict] = []
    total_factual = 0.0
    grounded = 0

    for case in cases:
        question = case["question"]
        expected = case.get("expected", "")
        rag = run_rag(question)

        cited_text = "\n\n".join(
            s["text"] for s in rag["sources"] if s["id"] in rag["used_sources"]
        )
        verdict = _judge(question, expected, rag["answer"], cited_text)

        total_factual += verdict["factual_score"]
        if verdict["citation_grounded"] and rag["used_sources"]:
            grounded += 1

        results.append({
            "question": question,
            "expected": expected,
            "answer": rag["answer"],
            "answer_found": rag["answer_found"],
            "factual_score": verdict["factual_score"],
            "citation_grounded": verdict["citation_grounded"] and bool(rag["used_sources"]),
            "used_sources": rag["used_sources"],
            "reasoning": verdict["reasoning"],
        })

    n = len(cases) or 1
    avg = total_factual / n
    return {
        "num_cases": len(cases),
        "avg_factual_score": round(avg, 3),
        "citation_grounding_rate": round(grounded / n, 3),
        "pass_threshold": PASS_THRESHOLD,
        "passed": avg >= PASS_THRESHOLD,
        "results": results,
    }
