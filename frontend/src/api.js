// Tiny API client. Calls are proxied to the FastAPI backend via vite.config.js.

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* keep statusText */
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => fetch("/api/health").then(handle),

  documents: () => fetch("/api/documents").then(handle),

  upload: (files) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    return fetch("/api/upload", { method: "POST", body: form }).then(handle);
  },

  deleteDocument: (source) =>
    fetch(`/api/documents/${encodeURIComponent(source)}`, {
      method: "DELETE",
    }).then(handle),

  ask: (question) =>
    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }).then(handle),

  evaluate: () => fetch("/api/evaluate", { method: "POST" }).then(handle),

  metrics: () => fetch("/api/metrics").then(handle),
};
