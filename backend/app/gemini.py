"""Thin wrapper around the Google GenAI SDK (Google AI Studio).

Everything that talks to Google lives here: embeddings, text generation and
JSON-structured generation. The client is created lazily so the server can boot
(and report health) even before an API key is provided.
"""
import json
import re
import threading
import time
from typing import List, Optional

from google import genai
from google.genai import types

from .config import settings

_client: Optional[genai.Client] = None

# Client-side throttles so bursts don't blow past the free tier's per-minute
# limits (generate_content ~10/min, embed_content ~100/min). Each guarded call
# waits its minimum interval since the previous call of the same kind.
_gen_lock = threading.Lock()
_last_gen_at = 0.0
_embed_lock = threading.Lock()
_last_embed_at = 0.0

# Per-request token-usage capture. The pipeline opens a bucket before a request
# and reads it after, so cost can be computed without threading usage through
# every function signature. Thread-local because FastAPI runs sync endpoints in
# a worker thread and each request stays on one thread end-to-end.
_usage = threading.local()


def start_usage_capture() -> None:
    _usage.bucket = {"input_tokens": 0, "output_tokens": 0, "embed_tokens": 0, "calls": 0}


def get_usage() -> dict:
    return getattr(_usage, "bucket", None) or {
        "input_tokens": 0, "output_tokens": 0, "embed_tokens": 0, "calls": 0
    }


def _record_generate_usage(resp) -> None:
    bucket = getattr(_usage, "bucket", None)
    if bucket is None:
        return
    um = getattr(resp, "usage_metadata", None)
    if um is not None:
        bucket["input_tokens"] += getattr(um, "prompt_token_count", 0) or 0
        bucket["output_tokens"] += getattr(um, "candidates_token_count", 0) or 0
    bucket["calls"] += 1


def _record_embed_usage(resp) -> None:
    bucket = getattr(_usage, "bucket", None)
    if bucket is None:
        return
    um = getattr(resp, "usage_metadata", None) or getattr(resp, "metadata", None)
    if um is not None:
        bucket["embed_tokens"] += getattr(um, "total_token_count", 0) or getattr(
            um, "billable_character_count", 0
        ) or 0
    bucket["calls"] += 1


def _throttle_generate() -> None:
    global _last_gen_at
    interval = settings.GEN_MIN_INTERVAL
    if interval <= 0:
        return
    with _gen_lock:
        wait = interval - (time.monotonic() - _last_gen_at)
        if wait > 0:
            time.sleep(wait)
        _last_gen_at = time.monotonic()


def _throttle_embed() -> None:
    global _last_embed_at
    interval = settings.EMBED_MIN_INTERVAL
    if interval <= 0:
        return
    with _embed_lock:
        wait = interval - (time.monotonic() - _last_embed_at)
        if wait > 0:
            time.sleep(wait)
        _last_embed_at = time.monotonic()


def get_client() -> genai.Client:
    global _client
    if not settings.api_key_set:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create backend/.env from .env.example "
            "and paste your Google AI Studio key."
        )
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


_RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
_RETRY_DELAY_RE = re.compile(r"retry in ([\d.]+)s|retryDelay['\":\s]+([\d.]+)s")


class QuotaExhaustedError(RuntimeError):
    """Raised when a daily free-tier quota is used up — retrying is futile, so
    we fail fast with a clear, user-facing message instead of hanging."""


def _retry_after(exc: Exception) -> Optional[float]:
    """If the error tells us how long to wait (free-tier 429s include a
    retryDelay), return that many seconds so we don't give up prematurely."""
    m = _RETRY_DELAY_RE.search(str(exc))
    if not m:
        return None
    return float(m.group(1) or m.group(2))


def _retry(fn, attempts: int = 4, base_delay: float = 2.0, max_sleep: float = 20.0):
    """Retry transient failures. Per-minute 429s and 503 overloads are transient
    and worth a short backoff (honoring the server's retryDelay when given). A
    *daily* quota (PerDay…) is NOT transient — retrying just hangs the request,
    so we raise QuotaExhaustedError immediately."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surface after retries
            last = exc
            msg = str(exc)
            if "PerDay" in msg:
                raise QuotaExhaustedError(
                    "The Google AI Studio free-tier DAILY quota for this model is "
                    "used up. It resets every 24h — or enable billing for higher "
                    "limits. (You can also set a different GEMINI_CHAT_MODEL in "
                    "backend/.env that still has quota.)"
                ) from exc
            if not any(code in msg for code in _RETRYABLE) or i == attempts - 1:
                raise
            server_delay = _retry_after(exc)
            delay = server_delay + 1.0 if server_delay is not None else base_delay * (2 ** i)
            time.sleep(min(delay, max_sleep))
    raise last


def embed_texts(texts: List[str], *, is_query: bool) -> List[List[float]]:
    """Embed a batch of texts. Uses task-type hints so document and query
    embeddings live in compatible spaces."""
    client = get_client()
    task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    out: List[List[float]] = []
    # Google's embed endpoint handles batches; keep them modest to stay safe.
    for start in range(0, len(texts), 100):
        batch = texts[start:start + 100]

        def call():
            _throttle_embed()
            return client.models.embed_content(
                model=settings.EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task),
            )

        resp = _retry(call)
        _record_embed_usage(resp)
        out.extend([e.values for e in resp.embeddings])
    return out


def generate_text(prompt: str, *, system: str = "", temperature: float = 0.2) -> str:
    client = get_client()

    def call():
        _throttle_generate()
        return client.models.generate_content(
            model=settings.CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                temperature=temperature,
            ),
        )

    resp = _retry(call)
    _record_generate_usage(resp)
    return (resp.text or "").strip()


def generate_json(prompt: str, *, system: str = "", temperature: float = 0.0) -> dict:
    """Generate JSON using Gemini's JSON mode and parse it defensively."""
    client = get_client()

    def call():
        _throttle_generate()
        return client.models.generate_content(
            model=settings.CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )

    resp = _retry(call)
    _record_generate_usage(resp)
    raw = (resp.text or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Strip code fences / stray text and try once more.
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1:
            return json.loads(cleaned[start:end + 1])
        raise
