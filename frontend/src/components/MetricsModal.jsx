import { useEffect, useState } from "react";
import { api } from "../api";

const ms = (v) => (v == null ? "—" : `${(v / 1000).toFixed(2)}s`);
const pct = (v) => `${(v * 100).toFixed(0)}%`;
const usd = (v) => `$${Number(v).toFixed(4)}`;

function Stat({ label, value, sub, tone }) {
  return (
    <div className={`m-stat ${tone || ""}`}>
      <span className="m-stat-label">{label}</span>
      <span className="m-stat-value">{value}</span>
      {sub && <span className="m-stat-sub">{sub}</span>}
    </div>
  );
}

export default function MetricsModal({ onClose }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  async function load() {
    setLoading(true);
    setError("");
    try {
      setData(await api.metrics());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  const lat = data?.latency_ms;
  const cost = data?.cost;
  const cit = data?.citations;
  const rel = data?.reliability;

  return (
    <div className="modal-scrim" onClick={onClose}>
      <div className="modal wide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>📊 Observability dashboard</h2>
          <div>
            <button className="ghost-btn" onClick={load}>↻ Refresh</button>
            <button className="icon-btn" onClick={onClose} aria-label="Close">✕</button>
          </div>
        </div>

        {loading && <p className="modal-sub">Loading metrics…</p>}
        {error && <div className="side-error">{error}</div>}

        {data && !loading && (
          <>
            <p className="modal-sub">
              Aggregated over the last {data.window_count} of {data.total_requests} total
              requests. Metrics are persisted in PostgreSQL.
            </p>

            {data.total_requests === 0 ? (
              <div className="m-empty">No requests recorded yet — ask a question first.</div>
            ) : (
              <>
                <h3 className="m-section">Latency</h3>
                <div className="m-grid">
                  <Stat label="P50" value={ms(lat.p50)} />
                  <Stat label="P95" value={ms(lat.p95)} tone="accent" />
                  <Stat label="P99" value={ms(lat.p99)} />
                  <Stat label="Max" value={ms(lat.max)} />
                </div>
                <div className="m-stages">
                  <span>Avg per stage:</span>
                  <span className="m-chip">retrieve {ms(lat.retrieve_avg)}</span>
                  <span className="m-chip">rerank {ms(lat.rerank_avg)}</span>
                  <span className="m-chip">generate {ms(lat.generate_avg)}</span>
                </div>

                <h3 className="m-section">Cost &amp; tokens</h3>
                <div className="m-grid">
                  <Stat label="Avg cost / request" value={usd(cost.avg_usd)} />
                  <Stat label="Total cost" value={usd(cost.total_usd)} />
                  <Stat label="Avg tokens / req" value={cost.avg_tokens.toLocaleString()} />
                  <Stat label="Total tokens" value={cost.total_tokens.toLocaleString()} />
                </div>
                <p className="m-note">
                  Cost is an estimate from token usage at paid-tier rates (≈$0 on the free tier).
                </p>

                <h3 className="m-section">Citation coverage</h3>
                <div className="m-grid">
                  <Stat
                    label="Coverage"
                    value={pct(cit.coverage_rate)}
                    sub={`${cit.answered} answered`}
                    tone="accent"
                  />
                  <Stat label="Grounding rate" value={pct(cit.grounding_rate)} />
                  <Stat label="Avg citations" value={cit.avg_citations} />
                  <Stat label="Successes" value={cit.successes} />
                </div>

                <h3 className="m-section">Reliability</h3>
                <div className="m-grid">
                  <Stat
                    label="Failure rate"
                    value={pct(rel.failure_rate)}
                    tone={rel.failure_rate > 0 ? "bad" : "ok"}
                  />
                  <Stat label="Success rate" value={pct(rel.success_rate)} tone="ok" />
                  <Stat label="Quota errors" value={rel.quota_errors} />
                  <Stat label="Other errors" value={rel.other_errors} />
                </div>

                <h3 className="m-section">Recent requests</h3>
                <div className="m-table">
                  <div className="m-tr m-th">
                    <span>Question</span>
                    <span>Status</span>
                    <span>Latency</span>
                    <span>Tokens</span>
                    <span>Cited</span>
                  </div>
                  {data.recent.map((r, i) => (
                    <div className="m-tr" key={i}>
                      <span className="m-q" title={r.question}>{r.question}</span>
                      <span className={`m-badge m-${r.status}`}>{r.status}</span>
                      <span>{ms(r.total_ms)}</span>
                      <span>{r.tokens.toLocaleString()}</span>
                      <span>{r.num_cited}/{r.num_sources}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}
