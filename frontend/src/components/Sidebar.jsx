import { useRef, useState } from "react";
import { api } from "../api";

export default function Sidebar({
  open,
  onClose,
  health,
  documents,
  onChanged,
  onNewChat,
  onRunEval,
  onShowMetrics,
  ready,
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setBusy(true);
    setError("");
    try {
      await api.upload(files);
      await onChanged();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  async function remove(source) {
    setBusy(true);
    try {
      await api.deleteDocument(source);
      await onChanged();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className={`sidebar-scrim ${open ? "show" : ""}`} onClick={onClose} />
      <aside className={`sidebar ${open ? "open" : ""}`}>
        <button className="new-chat" onClick={onNewChat}>
          <span>＋</span> New chat
        </button>

        <div className="side-section">
          <div className="side-label">Knowledge base</div>

          <label className={`upload-btn ${busy ? "disabled" : ""}`}>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md"
              disabled={busy}
              onChange={(e) => handleFiles(e.target.files)}
            />
            {busy ? "Processing…" : "⬆ Upload documents"}
          </label>
          {error && <div className="side-error">{error}</div>}

          <div className="side-docs">
            {documents.length === 0 && (
              <div className="side-empty">No documents yet</div>
            )}
            {documents.map((d) => (
              <div className="side-doc" key={d.source} title={d.source}>
                <span className="side-doc-icon">📄</span>
                <span className="side-doc-name">{d.source}</span>
                <span className="side-doc-meta">{d.chunks}</span>
                <button
                  className="side-doc-del"
                  disabled={busy}
                  onClick={() => remove(d.source)}
                  aria-label="Remove"
                >
                  ✕
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="side-section">
          <button className="side-action" disabled={!ready} onClick={onRunEval}>
            ✅ Run evaluation
          </button>
          <button className="side-action" onClick={onShowMetrics} style={{ marginTop: 8 }}>
            📊 Metrics dashboard
          </button>
        </div>

        <div className="side-footer">
          {health && (
            <>
              <div className="side-status">
                <span className={`dot ${health.api_key_set ? "ok" : "bad"}`} />
                API key {health.api_key_set ? "configured" : "missing"}
              </div>
              <div className="side-status-sub">
                {health.num_documents} docs · {health.num_chunks} chunks
              </div>
              <div className="side-status-sub">{health.chat_model}</div>
            </>
          )}
        </div>
      </aside>
    </>
  );
}
