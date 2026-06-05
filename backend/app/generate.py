"""Answer generation with strict citation enforcement.

The model is instructed to answer ONLY from the supplied numbered sources and to
cite the source numbers it relied on. If the answer isn't in the context it must
say so rather than guess — this is the core anti-hallucination guard.
"""
from typing import Dict, List

from .gemini import QuotaExhaustedError, generate_json

_SYSTEM = (
    "You are an insurance policy assistant. Answer the user's question using ONLY "
    "the numbered SOURCES provided. Rules:\n"
    "1. Never use outside knowledge or invent coverage details.\n"
    "2. Cite the source numbers you used inline like [1] or [2].\n"
    "3. If the sources do not contain the answer, set answer_found=false and say "
    "the policy documents don't cover this question.\n"
    "4. Explain in simple, plain language a non-expert can understand.\n"
    "5. Keep the answer concise and grounded in the quoted clauses."
)


def answer_question(query: str, sources: List[Dict]) -> Dict:
    if not sources:
        return {
            "answer": "No documents have been uploaded yet, so I can't answer policy "
                      "questions. Please upload an insurance document first.",
            "answer_found": False,
            "used_sources": [],
            "error": "no_documents",
        }

    blocks = []
    for i, s in enumerate(sources, start=1):
        loc = f"{s['source']}" + (f", p.{s['page']}" if s.get("page") else "")
        blocks.append(f"[{i}] (from {loc})\n{s['text']}")
    context = "\n\n".join(blocks)

    prompt = (
        f"SOURCES:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        'Return JSON with this exact shape: '
        '{"answer": "<plain-language answer with inline [n] citations>", '
        '"answer_found": <true|false>, '
        '"used_sources": [<source numbers you cited>]}'
    )

    try:
        data = generate_json(prompt, system=_SYSTEM, temperature=0.1)
    except QuotaExhaustedError as exc:
        return {"answer": str(exc), "answer_found": False, "used_sources": [], "error": "quota"}
    except Exception:
        return {
            "answer": "I ran into an error generating the answer. Please try again.",
            "answer_found": False,
            "used_sources": [],
            "error": "error",
        }

    used = data.get("used_sources") or []
    used = [int(n) for n in used if isinstance(n, (int, float)) and 1 <= int(n) <= len(sources)]
    return {
        "answer": str(data.get("answer", "")).strip(),
        "answer_found": bool(data.get("answer_found", False)),
        "used_sources": used,
        "error": None,
    }
