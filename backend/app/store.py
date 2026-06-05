"""Persistent storage for chunks.

Chroma is the single source of truth: it holds every chunk's text, metadata and
Google-computed embedding. The BM25 index is an in-memory structure rebuilt from
Chroma's documents on startup and after every upload, so the two indexes never
drift apart.
"""
import logging
import os
import re
import threading
from typing import Dict, List, Optional

# Disable Chroma's telemetry and silence its posthog wrapper, which otherwise
# logs harmless "capture() takes 1 positional argument" version-mismatch errors
# on every event.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb
from rank_bm25 import BM25Okapi

from .config import settings
from .gemini import embed_texts
from .ingest import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class Store:
    def __init__(self):
        self._lock = threading.Lock()
        self._client = chromadb.PersistentClient(
            path=str(settings.CHROMA_DIR),
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=settings.COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[str] = []
        self._build_bm25()

    # ---- ingestion -------------------------------------------------------
    def add_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        with self._lock:
            embeddings = embed_texts([c.text for c in chunks], is_query=False)
            ids, docs, metas = [], [], []
            for c in chunks:
                cid = f"{c.source}::{c.chunk_index}"
                ids.append(cid)
                docs.append(c.text)
                metas.append({
                    "source": c.source,
                    "page": c.page if c.page is not None else -1,
                    "chunk_index": c.chunk_index,
                })
            self._col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
            self._build_bm25_locked()
            return len(chunks)

    def delete_source(self, source: str) -> None:
        with self._lock:
            self._col.delete(where={"source": source})
            self._build_bm25_locked()

    def clear(self) -> None:
        with self._lock:
            self._client.delete_collection(settings.COLLECTION)
            self._col = self._client.get_or_create_collection(
                name=settings.COLLECTION, metadata={"hnsw:space": "cosine"}
            )
            self._build_bm25_locked()

    # ---- introspection ---------------------------------------------------
    def count(self) -> int:
        return self._col.count()

    def documents(self) -> List[Dict]:
        data = self._col.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas", []) or []:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return [{"source": s, "chunks": n} for s, n in sorted(counts.items())]

    def _all(self) -> Dict:
        return self._col.get(include=["documents", "metadatas"])

    # ---- retrieval primitives -------------------------------------------
    def vector_search(self, query: str, top_k: int) -> List[Dict]:
        if self.count() == 0:
            return []
        q_emb = embed_texts([query], is_query=True)[0]
        res = self._col.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append({
                "chunk_id": cid,
                "text": doc,
                "source": meta["source"],
                "page": None if meta["page"] == -1 else meta["page"],
                "score": 1.0 - dist,  # cosine distance -> similarity
            })
        return out

    def bm25_search(self, query: str, top_k: int) -> List[Dict]:
        if self._bm25 is None or not self._bm25_ids:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        data = self._all()
        id_to_pos = {cid: i for i, cid in enumerate(data["ids"])}
        out = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            cid = self._bm25_ids[i]
            pos = id_to_pos.get(cid)
            if pos is None:
                continue
            meta = data["metadatas"][pos]
            out.append({
                "chunk_id": cid,
                "text": data["documents"][pos],
                "source": meta["source"],
                "page": None if meta["page"] == -1 else meta["page"],
                "score": float(scores[i]),
            })
        return out

    # ---- BM25 (re)build --------------------------------------------------
    def _build_bm25(self):
        with self._lock:
            self._build_bm25_locked()

    def _build_bm25_locked(self):
        data = self._all()
        docs = data.get("documents") or []
        self._bm25_ids = data.get("ids") or []
        if docs:
            self._bm25 = BM25Okapi([tokenize(d) for d in docs])
        else:
            self._bm25 = None


store = Store()
