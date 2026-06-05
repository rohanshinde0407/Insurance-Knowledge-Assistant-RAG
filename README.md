# 🛡️ Insurance Knowledge Assistant

A small, single-user **Production RAG** application: upload insurance brochures /
policy documents, ask plain-language questions, and get answers grounded in the
actual policy text with citations. Built for the Month-3 (RAG) roadmap project.

It demonstrates the full production-RAG pipeline:

| Stage | What it does | Implementation |
|-------|--------------|----------------|
| **Ingest** | Parse + chunk PDFs / DOCX / TXT | `pypdf`, sentence-aware splitter |
| **Index** | Embeddings **+** keyword index | Google `text-embedding-004` → ChromaDB, and BM25 (`rank-bm25`) |
| **Hybrid retrieval** | Combine semantic + keyword hits | Reciprocal Rank Fusion |
| **Rerank** | Precise second pass | Gemini LLM-as-reranker (0–10 relevance) |
| **Generate** | Plain-language answer | Gemini, **citations enforced**, refuses if not in docs |
| **Evaluate** | Factual correctness + grounding | LLM-as-judge over a fixed test set, CI-ready gate |
| **Observe** | Latency, cost, citation & failure metrics | Per-request timing + token usage persisted to **PostgreSQL**, dashboard in the UI |

Stack: **FastAPI** backend (all Google AI Studio / Gemini — no heavy local ML
deps) + **React (Vite)** frontend + **PostgreSQL** (metrics) via Docker.

## Observability (the metrics dashboard)

Every `/ask` request is timed (end-to-end + per stage), its token usage captured,
and a row written to Postgres. The **Metrics dashboard** (sidebar → "Metrics
dashboard") shows:

- **Latency** — P50 / P95 / P99 / max, plus average time in retrieve / rerank / generate
- **Cost & tokens** — estimated USD per request and total, with token counts
- **Citation coverage** — % of answers citing ≥1 source, grounding rate, avg citations
- **Reliability** — failure rate, broken down by quota vs. other errors
- **Recent requests** — a live table of the last 20 calls

Start Postgres before the backend:

```bash
docker compose up -d        # from the project root; Postgres on :5432
```

The app still runs without it — the dashboard just reports the DB as unreachable.

---

## Prerequisites

- Python 3.10+
- Node 18+
- A free **Google AI Studio** API key → https://aistudio.google.com/apikey

## 1. Backend setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# add your key
cp .env.example .env
# edit .env and paste:  GEMINI_API_KEY=your_key_here

# run the API (http://localhost:8000)
uvicorn app.main:app --reload
```

## 2. Frontend setup

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Open http://localhost:5173. The Vite dev server proxies `/api/*` to the backend.

## 3. Use it

1. **Documents** tab → upload one or more insurance PDFs.
2. **Ask** tab → e.g. *"Does this policy cover accidental hospitalization?"*
   The answer shows inline `[n]` citations linking to the exact source chunks.
3. **Evaluation** tab → runs the test set and reports factual + grounding scores.

## Evaluation as a CI gate

`backend/eval/eval_set.json` holds the question set. To run the gate locally
(exits non-zero on regression):

```bash
cd backend
source .venv/bin/activate
python -m eval.seed_fixtures   # index the committed sample policy
python -m eval.run_eval        # run eval; non-zero exit if below threshold
```

The pass threshold (avg factual score ≥ 0.7) lives in `app/evaluate.py`.

This is wired into CI at `.github/workflows/eval.yml`: on every push/PR it seeds
the sample policy, runs the eval, and **fails the build** if quality drops below
the threshold. Add your key as a repo secret `GEMINI_API_KEY` (Settings → Secrets
and variables → Actions) so the workflow can call the API.

## How hallucination is prevented

- The generator is instructed to answer **only** from the retrieved sources and
  to set `answer_found=false` when the policy doesn't cover the question.
- Every answer carries citations to the specific chunks used; the UI highlights
  which sources were actually cited.
- The evaluation judge separately checks that answers are **grounded** in their
  citations, not just plausible.

## Project layout

```
backend/
  app/
    config.py      settings / env
    ingest.py      parse + chunk documents
    gemini.py      Google AI Studio client (embed / generate / JSON)
    store.py       ChromaDB + BM25 (single source of truth)
    retrieval.py   hybrid RRF
    rerank.py      Gemini reranker
    generate.py    citation-enforced answer
    evaluate.py    LLM-as-judge eval
    pipeline.py    retrieve → rerank → generate
    main.py        FastAPI routes
  eval/
    eval_set.json  test questions
    run_eval.py    CI gate
frontend/
  src/
    App.jsx, api.js, components/{Upload,Chat,Evaluation}.jsx
```
