import { useState } from "react";
import { api } from "../api";

export default function EvalModal({ onClose, ready }) {
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    setReport(null);
    try {
      setReport(await api.evaluate());
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-scrim" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>Evaluation</h2>
          <button className="icon-btn" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>

        <p className="modal-sub">
          Runs the full pipeline over a fixed question set, scores factual correctness
          with an LLM judge, and checks that answers are grounded in their citations.
          This is the same check the CI gate runs.
        </p>

        <button className="primary" disabled={busy || !ready} onClick={run}>
          {busy ? "Evaluating…" : "Run evaluation"}
        </button>
        {!ready && <p className="modal-note">Upload documents first.</p>}
        {error && <div className="side-error">{error}</div>}

        {report && (
          <div className="eval">
            <div className="eval-summary">
              <div className={`stat ${report.passed ? "pass" : "fail"}`}>
                <span className="stat-label">Result</span>
                <span className="stat-value">{report.passed ? "PASSED" : "FAILED"}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Avg factual</span>
                <span className="stat-value">{report.avg_factual_score.toFixed(2)}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Grounding</span>
                <span className="stat-value">
                  {(report.citation_grounding_rate * 100).toFixed(0)}%
                </span>
              </div>
              <div className="stat">
                <span className="stat-label">Threshold</span>
                <span className="stat-value">{report.pass_threshold.toFixed(2)}</span>
              </div>
            </div>

            {report.results.map((r, i) => (
              <div className="eval-case" key={i}>
                <div className="eval-q">{r.question}</div>
                <div className="eval-a">{r.answer}</div>
                <div className="eval-meta">
                  <span className={`pill ${r.factual_score >= 0.7 ? "ok" : "bad"}`}>
                    factual {r.factual_score.toFixed(2)}
                  </span>
                  <span className={`pill ${r.citation_grounded ? "ok" : "bad"}`}>
                    {r.citation_grounded ? "grounded" : "not grounded"}
                  </span>
                  <span className="eval-cited">cited {r.used_sources.join(", ") || "none"}</span>
                </div>
                <div className="eval-reason">{r.reasoning}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
