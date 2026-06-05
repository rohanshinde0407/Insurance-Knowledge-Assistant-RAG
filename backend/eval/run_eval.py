"""Standalone evaluation runner — the CI-gate entry point.

Runs the full evaluation against whatever documents are currently indexed and
exits non-zero if the average factual score is below the pass threshold. A
GitHub Actions step (or any CI) can call:

    python -m eval.run_eval

and fail the build on regression. Run it from the backend/ directory.
"""
import json
import sys

# Allow running as `python eval/run_eval.py` or `python -m eval.run_eval`.
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from app.evaluate import run_evaluation  # noqa: E402
from app.store import store  # noqa: E402


def main() -> int:
    if store.count() == 0:
        print("No documents indexed. Upload documents before running eval.", file=sys.stderr)
        return 2

    report = run_evaluation()
    print(json.dumps(report, indent=2))
    print(
        f"\nAvg factual score: {report['avg_factual_score']:.3f} "
        f"(threshold {report['pass_threshold']}) | "
        f"citation grounding: {report['citation_grounding_rate']:.3f}"
    )
    if report["passed"]:
        print("EVAL PASSED ✅")
        return 0
    print("EVAL FAILED ❌ — factual score below threshold", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
