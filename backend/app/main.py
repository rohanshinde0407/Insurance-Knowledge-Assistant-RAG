"""FastAPI application: upload docs, ask questions, run evaluation."""
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from .config import settings
from .evaluate import run_evaluation
from .ingest import parse_and_chunk
from .pipeline import run_rag
from .schemas import (AskRequest, AskResponse, DocumentInfo, EvalReport,
                      HealthResponse)
from .store import store

app = FastAPI(title="Insurance Knowledge Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    """Friendly landing page so visiting the backend directly isn't confusing.
    The actual app is the React frontend on port 5173."""
    return """
    <!doctype html><html><head><meta charset="utf-8">
    <title>Insurance Knowledge Assistant — API</title>
    <style>
      body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#f7f7f8;
           color:#0d0d0d;display:flex;min-height:100vh;align-items:center;
           justify-content:center;margin:0}
      .card{background:#fff;border:1px solid #e5e5e5;border-radius:16px;
            padding:36px 40px;max-width:460px;text-align:center;
            box-shadow:0 2px 12px rgba(0,0,0,.06)}
      h1{font-size:20px;margin:0 0 6px}
      p{color:#5d5d5d;font-size:14px;line-height:1.6}
      a.btn{display:inline-block;margin-top:14px;background:#10a37f;color:#fff;
            text-decoration:none;padding:11px 22px;border-radius:10px;font-weight:500}
      code{background:#f7f7f8;padding:2px 7px;border-radius:5px;font-size:13px}
    </style></head><body>
      <div class="card">
        <div style="font-size:40px">🛡️</div>
        <h1>This is the backend API</h1>
        <p>You've reached the API server. The actual app — the chat interface —
           runs on a different port.</p>
        <a class="btn" href="http://localhost:5173">Open the app →</a>
        <p style="margin-top:18px">API status: <code><a href="/api/health">/api/health</a></code><br>
           API docs: <code><a href="/docs">/docs</a></code></p>
      </div>
    </body></html>
    """


@app.get("/api/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        api_key_set=settings.api_key_set,
        chat_model=settings.CHAT_MODEL,
        embed_model=settings.EMBED_MODEL,
        num_documents=len(store.documents()),
        num_chunks=store.count(),
    )


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    if not settings.api_key_set:
        raise HTTPException(400, "Set GEMINI_API_KEY in backend/.env before uploading "
                                 "(embeddings require the API key).")
    summary = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file: {f.filename}. "
                                     f"Allowed: {', '.join(sorted(ALLOWED_EXT))}")
        dest = settings.UPLOAD_DIR / f.filename
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            chunks = parse_and_chunk(dest, f.filename)
            added = store.add_chunks(chunks)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Failed to process {f.filename}: {exc}")
        summary.append({"source": f.filename, "chunks": added})
    return {"uploaded": summary, "total_chunks": store.count()}


@app.get("/api/documents", response_model=list[DocumentInfo])
def documents():
    return store.documents()


@app.delete("/api/documents/{source}")
def delete_document(source: str):
    store.delete_source(source)
    return {"deleted": source, "total_chunks": store.count()}


@app.delete("/api/documents")
def clear_documents():
    store.clear()
    return {"cleared": True, "total_chunks": store.count()}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not settings.api_key_set:
        raise HTTPException(400, "Set GEMINI_API_KEY in backend/.env before asking.")
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    return run_rag(req.question.strip())


@app.post("/api/evaluate", response_model=EvalReport)
def evaluate():
    if not settings.api_key_set:
        raise HTTPException(400, "Set GEMINI_API_KEY in backend/.env before evaluating.")
    if store.count() == 0:
        raise HTTPException(400, "Upload documents before running evaluation.")
    return run_evaluation()
