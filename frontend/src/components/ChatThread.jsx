import { useEffect, useRef, useState } from "react";

const EXAMPLES = [
  "Does this policy cover accidental hospitalization?",
  "What is the waiting period for pre-existing diseases?",
  "Which treatments or situations are excluded?",
  "How do I file a claim and what documents are required?",
];

// Turn [n] / [1, 2] citation markers into clickable chips that scroll to the source.
function renderAnswer(text, usedSources, onJump) {
  const parts = String(text).split(/(\[[\d,\s]+\])/g);
  return parts.map((part, i) => {
    const m = part.match(/^\[([\d,\s]+)\]$/);
    if (!m) return <span key={i}>{part}</span>;
    const nums = m[1].split(",").map((n) => parseInt(n.trim(), 10)).filter(Boolean);
    return (
      <span key={i}>
        {nums.map((n, j) => (
          <button
            key={j}
            className={`cite ${usedSources?.includes(n) ? "" : "cite-dim"}`}
            onClick={() => onJump(n)}
          >
            {n}
          </button>
        ))}
      </span>
    );
  });
}

function score(v) {
  return typeof v === "number" ? v.toFixed(2) : "—";
}

function AssistantMessage({ msg }) {
  const [showSources, setShowSources] = useState(false);
  const refs = useRef({});

  if (msg.error) {
    return (
      <div className="bubble assistant error">
        <div className="msg-text">⚠ {msg.content}</div>
      </div>
    );
  }

  const jump = (n) => {
    setShowSources(true);
    setTimeout(() => {
      refs.current[n]?.scrollIntoView({ behavior: "smooth", block: "center" });
      refs.current[n]?.classList.add("flash");
      setTimeout(() => refs.current[n]?.classList.remove("flash"), 1200);
    }, 50);
  };

  return (
    <div className="bubble assistant">
      {!msg.answerFound && (
        <div className="not-found">⚠ Not found in the policy documents</div>
      )}
      <div className="msg-text">
        {renderAnswer(msg.content, msg.usedSources, jump)}
      </div>

      {msg.sources?.length > 0 && (
        <div className="sources-wrap">
          <button className="sources-toggle" onClick={() => setShowSources((s) => !s)}>
            {showSources ? "▾" : "▸"} {msg.sources.length} sources
            {msg.usedSources?.length > 0 && ` · cited ${msg.usedSources.join(", ")}`}
          </button>
          {showSources && (
            <div className="sources">
              {msg.sources.map((s) => {
                const used = msg.usedSources?.includes(s.id);
                return (
                  <div
                    key={s.chunk_id}
                    ref={(el) => (refs.current[s.id] = el)}
                    className={`source ${used ? "used" : ""}`}
                  >
                    <div className="source-head">
                      <span className="source-num">{s.id}</span>
                      <span className="source-file">
                        {s.source}
                        {s.page ? `, p.${s.page}` : ""}
                      </span>
                      {used && <span className="source-cited">cited</span>}
                    </div>
                    <p className="source-text">{s.text}</p>
                    <div className="source-scores">
                      <span>rerank {score(s.rerank_score)}</span>
                      <span>vector {score(s.vector_score)}</span>
                      <span>bm25 {score(s.bm25_score)}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function ChatThread({ messages, sending, ready, hasDocs, onExample }) {
  const endRef = useRef(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  if (messages.length === 0) {
    return (
      <div className="thread">
        <div className="welcome">
          <div className="welcome-logo">🛡️</div>
          <h1>Insurance Knowledge Assistant</h1>
          <p className="welcome-sub">
            Ask questions about your uploaded policy documents. Answers are grounded
            in the source text with citations — no guessing.
          </p>

          {!hasDocs && (
            <div className="welcome-hint">
              Upload an insurance document from the sidebar to get started.
            </div>
          )}

          <div className="example-grid">
            {EXAMPLES.map((ex) => (
              <button
                key={ex}
                className="example-card"
                disabled={!ready}
                onClick={() => onExample(ex)}
              >
                {ex}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="thread">
      <div className="thread-inner">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div className="row user-row" key={i}>
              <div className="bubble user">
                <div className="msg-text">{m.content}</div>
              </div>
              <div className="avatar user-avatar">You</div>
            </div>
          ) : (
            <div className="row assistant-row" key={i}>
              <div className="avatar bot-avatar">🛡️</div>
              <AssistantMessage msg={m} />
            </div>
          )
        )}

        {sending && (
          <div className="row assistant-row">
            <div className="avatar bot-avatar">🛡️</div>
            <div className="bubble assistant">
              <div className="typing">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>
    </div>
  );
}
