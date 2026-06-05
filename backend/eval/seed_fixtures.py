"""Seed the vector + BM25 store from committed fixture documents.

Used by CI so the evaluation has something to retrieve against. Run from the
backend/ directory:  python -m eval.seed_fixtures
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import parse_and_chunk  # noqa: E402
from app.store import store  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def main() -> int:
    files = sorted(p for p in FIXTURES.iterdir() if p.suffix.lower() in
                   {".pdf", ".docx", ".txt", ".md"})
    if not files:
        print("No fixture documents found.", file=sys.stderr)
        return 1

    store.clear()
    total = 0
    for f in files:
        chunks = parse_and_chunk(f, f.name)
        added = store.add_chunks(chunks)
        total += added
        print(f"seeded {f.name}: {added} chunks")
    print(f"done — {total} chunks indexed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
