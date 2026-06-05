import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import Sidebar from "./components/Sidebar";
import ChatThread from "./components/ChatThread";
import Composer from "./components/Composer";
import EvalModal from "./components/EvalModal";
import MetricsModal from "./components/MetricsModal";

export default function App() {
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [messages, setMessages] = useState([]); // {role, content, sources?, usedSources?, answerFound?, error?}
  const [sending, setSending] = useState(false);
  const [bootError, setBootError] = useState("");
  const [showEval, setShowEval] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([api.health(), api.documents()]);
      setHealth(h);
      setDocuments(docs);
      setBootError("");
    } catch {
      setBootError(
        "Cannot reach the backend at http://localhost:8000. Start it with " +
          "`uvicorn app.main:app --reload` from the backend/ folder."
      );
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const ready = (health?.num_chunks ?? 0) > 0 && health?.api_key_set;

  async function send(question) {
    const text = question.trim();
    if (!text || sending) return;
    setMessages((m) => [...m, { role: "user", content: text }]);
    setSending(true);
    try {
      const res = await api.ask(text);
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: res.answer,
          sources: res.sources,
          usedSources: res.used_sources,
          answerFound: res.answer_found,
        },
      ]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        { role: "assistant", content: e.message, error: true },
      ]);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="layout">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        health={health}
        documents={documents}
        onChanged={refresh}
        onNewChat={() => setMessages([])}
        onRunEval={() => setShowEval(true)}
        onShowMetrics={() => setShowMetrics(true)}
        ready={ready}
      />

      <div className="main">
        <header className="topbar">
          <button className="icon-btn mobile-only" onClick={() => setSidebarOpen(true)} aria-label="Menu">
            ☰
          </button>
          <div className="topbar-title">
            <span className="topbar-logo">🛡️</span>
            <div>
              <div className="topbar-name">Insurance Knowledge Assistant</div>
              <div className="topbar-sub">
                Hybrid retrieval · reranking · cited, grounded answers
              </div>
            </div>
          </div>
        </header>

        {bootError && <div className="alert">{bootError}</div>}
        {health && !health.api_key_set && (
          <div className="alert">
            GEMINI_API_KEY is not set — add it to <code>backend/.env</code> and restart the backend.
          </div>
        )}

        <ChatThread
          messages={messages}
          sending={sending}
          ready={ready}
          hasDocs={(health?.num_documents ?? 0) > 0}
          onExample={send}
        />

        <Composer onSend={send} disabled={sending || !ready} sending={sending} ready={ready} />
      </div>

      {showEval && <EvalModal onClose={() => setShowEval(false)} ready={ready} />}
      {showMetrics && <MetricsModal onClose={() => setShowMetrics(false)} />}
    </div>
  );
}
