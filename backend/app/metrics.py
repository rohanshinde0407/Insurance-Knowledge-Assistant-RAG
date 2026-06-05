"""Request observability — persists one row per /ask request to Postgres and
computes the aggregate metrics shown on the dashboard:

  * latency        — P50 / P95 / P99 / avg / max, end-to-end and per stage
  * cost            — estimated USD + token counts per request and in total
  * citation        — coverage (% answers citing >=1 source), grounding, avg cites
  * failure rate    — % of requests that errored or hit quota, by type

Postgres is a connection-pool-free, single-file-equivalent here: one small
table. Recording is best-effort — a metrics write must never break a user's
request, so failures are swallowed and logged.
"""
import logging
import threading
from typing import Dict, Optional

import psycopg

from .config import settings

log = logging.getLogger("metrics")

_init_lock = threading.Lock()
_initialized = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_metrics (
    id            BIGSERIAL PRIMARY KEY,
    ts            TIMESTAMPTZ  NOT NULL DEFAULT now(),
    question      TEXT,
    status        TEXT         NOT NULL,           -- success | quota | error
    error_type    TEXT,
    total_ms      DOUBLE PRECISION,
    retrieve_ms   DOUBLE PRECISION,
    rerank_ms     DOUBLE PRECISION,
    generate_ms   DOUBLE PRECISION,
    input_tokens  INTEGER       NOT NULL DEFAULT 0,
    output_tokens INTEGER       NOT NULL DEFAULT 0,
    embed_tokens  INTEGER       NOT NULL DEFAULT 0,
    cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0,
    num_sources   INTEGER       NOT NULL DEFAULT 0,
    num_cited     INTEGER       NOT NULL DEFAULT 0,
    answer_found  BOOLEAN       NOT NULL DEFAULT FALSE,
    grounded      BOOLEAN       NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_request_metrics_ts ON request_metrics (ts DESC);
"""


def _connect():
    return psycopg.connect(settings.DATABASE_URL, connect_timeout=5)


def init_db() -> None:
    """Create the table if needed. Called on startup; safe to call repeatedly."""
    global _initialized
    with _init_lock:
        if _initialized:
            return
        with _connect() as conn:
            conn.execute(_SCHEMA)
            conn.commit()
        _initialized = True


def healthy() -> bool:
    try:
        with _connect() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


def record_request(row: Dict) -> None:
    """Best-effort insert of one request's metrics. Never raises."""
    try:
        init_db()
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO request_metrics
                    (question, status, error_type, total_ms, retrieve_ms, rerank_ms,
                     generate_ms, input_tokens, output_tokens, embed_tokens, cost_usd,
                     num_sources, num_cited, answer_found, grounded)
                VALUES (%(question)s, %(status)s, %(error_type)s, %(total_ms)s,
                        %(retrieve_ms)s, %(rerank_ms)s, %(generate_ms)s,
                        %(input_tokens)s, %(output_tokens)s, %(embed_tokens)s,
                        %(cost_usd)s, %(num_sources)s, %(num_cited)s,
                        %(answer_found)s, %(grounded)s)
                """,
                {
                    "question": row.get("question", "")[:500],
                    "status": row.get("status", "success"),
                    "error_type": row.get("error_type"),
                    "total_ms": row.get("total_ms"),
                    "retrieve_ms": row.get("retrieve_ms"),
                    "rerank_ms": row.get("rerank_ms"),
                    "generate_ms": row.get("generate_ms"),
                    "input_tokens": row.get("input_tokens", 0),
                    "output_tokens": row.get("output_tokens", 0),
                    "embed_tokens": row.get("embed_tokens", 0),
                    "cost_usd": row.get("cost_usd", 0.0),
                    "num_sources": row.get("num_sources", 0),
                    "num_cited": row.get("num_cited", 0),
                    "answer_found": row.get("answer_found", False),
                    "grounded": row.get("grounded", False),
                },
            )
            conn.commit()
    except Exception as exc:  # noqa: BLE001 - metrics must never break a request
        log.warning("failed to record metrics: %s", exc)


def summary(window: int = 200) -> Dict:
    """Aggregate the most recent `window` requests into dashboard metrics."""
    init_db()
    with _connect() as conn:
        total = conn.execute("SELECT count(*) FROM request_metrics").fetchone()[0]
        if total == 0:
            return _empty(window)

        # Limit aggregation to the most recent `window` rows.
        recent_cte = (
            "WITH recent AS (SELECT * FROM request_metrics ORDER BY ts DESC LIMIT %s)"
        )

        # Latency percentiles computed over successful requests only.
        lat = conn.execute(
            recent_cte
            + """
            SELECT
              percentile_cont(0.5)  WITHIN GROUP (ORDER BY total_ms),
              percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms),
              percentile_cont(0.99) WITHIN GROUP (ORDER BY total_ms),
              avg(total_ms), max(total_ms),
              avg(retrieve_ms), avg(rerank_ms), avg(generate_ms)
            FROM recent WHERE status = 'success'
            """,
            (window,),
        ).fetchone()

        agg = conn.execute(
            recent_cte
            + """
            SELECT
              count(*) AS n,
              count(*) FILTER (WHERE status <> 'success') AS failures,
              count(*) FILTER (WHERE status = 'quota')   AS quota,
              count(*) FILTER (WHERE status = 'error')   AS errors,
              count(*) FILTER (WHERE status = 'success') AS successes,
              coalesce(sum(cost_usd), 0),
              coalesce(avg(cost_usd), 0),
              coalesce(sum(input_tokens + output_tokens + embed_tokens), 0),
              coalesce(avg(input_tokens + output_tokens + embed_tokens), 0),
              count(*) FILTER (WHERE status = 'success' AND num_cited > 0) AS cited,
              count(*) FILTER (WHERE status = 'success' AND answer_found)  AS answered,
              count(*) FILTER (WHERE status = 'success' AND grounded)      AS grounded,
              coalesce(avg(num_cited) FILTER (WHERE status = 'success'), 0)
            FROM recent
            """,
            (window,),
        ).fetchone()

        recent_rows = conn.execute(
            """
            SELECT ts, question, status, error_type, total_ms, cost_usd,
                   input_tokens + output_tokens + embed_tokens AS tokens,
                   num_sources, num_cited, answer_found, grounded
            FROM request_metrics ORDER BY ts DESC LIMIT 20
            """
        ).fetchall()

    (p50, p95, p99, avg_ms, max_ms, avg_ret, avg_rer, avg_gen) = lat
    (n, failures, quota, errors, successes, cost_sum, cost_avg,
     tok_sum, tok_avg, cited, answered, grounded, avg_cites) = agg

    return {
        "total_requests": total,
        "window": window,
        "window_count": n,
        "latency_ms": {
            "p50": _r(p50), "p95": _r(p95), "p99": _r(p99),
            "avg": _r(avg_ms), "max": _r(max_ms),
            "retrieve_avg": _r(avg_ret), "rerank_avg": _r(avg_rer),
            "generate_avg": _r(avg_gen),
        },
        "cost": {
            "total_usd": round(cost_sum, 6),
            "avg_usd": round(cost_avg, 6),
            "total_tokens": int(tok_sum),
            "avg_tokens": int(tok_avg),
        },
        "citations": {
            # coverage = of answered questions, how many cited a source
            "coverage_rate": _rate(cited, answered),
            "grounding_rate": _rate(grounded, successes),
            "avg_citations": round(avg_cites, 2),
            "answered": answered,
            "successes": successes,
        },
        "reliability": {
            "failure_rate": _rate(failures, n),
            "success_rate": _rate(successes, n),
            "failures": failures,
            "quota_errors": quota,
            "other_errors": errors,
        },
        "recent": [
            {
                "ts": r[0].isoformat(),
                "question": r[1],
                "status": r[2],
                "error_type": r[3],
                "total_ms": _r(r[4]),
                "cost_usd": round(r[5], 6),
                "tokens": int(r[6] or 0),
                "num_sources": r[7],
                "num_cited": r[8],
                "answer_found": r[9],
                "grounded": r[10],
            }
            for r in recent_rows
        ],
    }


def _r(v) -> Optional[float]:
    return round(float(v), 1) if v is not None else None


def _rate(num, denom) -> float:
    return round(num / denom, 3) if denom else 0.0


def _empty(window: int) -> Dict:
    return {
        "total_requests": 0,
        "window": window,
        "window_count": 0,
        "latency_ms": {"p50": None, "p95": None, "p99": None, "avg": None, "max": None,
                       "retrieve_avg": None, "rerank_avg": None, "generate_avg": None},
        "cost": {"total_usd": 0.0, "avg_usd": 0.0, "total_tokens": 0, "avg_tokens": 0},
        "citations": {"coverage_rate": 0.0, "grounding_rate": 0.0, "avg_citations": 0.0,
                      "answered": 0, "successes": 0},
        "reliability": {"failure_rate": 0.0, "success_rate": 0.0, "failures": 0,
                        "quota_errors": 0, "other_errors": 0},
        "recent": [],
    }
