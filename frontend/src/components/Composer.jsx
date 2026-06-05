import { useEffect, useRef, useState } from "react";

export default function Composer({ onSend, disabled, sending, ready }) {
  const [value, setValue] = useState("");
  const taRef = useRef(null);

  // Auto-grow the textarea like ChatGPT.
  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 200) + "px";
  }, [value]);

  function submit() {
    const text = value.trim();
    if (!text || disabled) return;
    onSend(text);
    setValue("");
  }

  function onKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  }

  const placeholder = !ready
    ? "Upload a document to start asking…"
    : "Ask about your policy… (Shift+Enter for new line)";

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          ref={taRef}
          rows={1}
          value={value}
          placeholder={placeholder}
          disabled={!ready}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKeyDown}
        />
        <button
          className="send-btn"
          disabled={disabled || !value.trim()}
          onClick={submit}
          aria-label="Send"
        >
          {sending ? "…" : "↑"}
        </button>
      </div>
      <div className="composer-foot">
        Answers are generated from your documents and may contain mistakes — check the citations.
      </div>
    </div>
  );
}
