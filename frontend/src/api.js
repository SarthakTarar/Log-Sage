// Small client for the LogSage API. The base URL comes from VITE_API_URL at build time.
export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_URL}${path}`, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request("/health"),
  stats: () => request("/stats"),
  logSets: () => request("/log-sets"),
  events: (logSet, { offset = 0, level = "", q = "" } = {}) => {
    const params = new URLSearchParams({ offset, limit: 100 });
    if (level) params.set("level", level);
    if (q) params.set("q", q);
    return request(`/log-sets/${encodeURIComponent(logSet)}/events?${params}`);
  },
  event: (id) => request(`/events/${encodeURIComponent(id)}?context=6`),
  investigations: (logSet) => request(`/investigations?log_set=${encodeURIComponent(logSet)}&limit=30`),
  investigation: (id) => request(`/investigations/${id}`),
  anomalies: () => request("/anomalies?limit=30"),
  approve: (investigation_id, approved, comment) => request("/approve", json({ investigation_id, approved, comment })),
  report: (investigation_id) => request("/report", json({ investigation_id })),
  reportStatus: (id) => request(`/reports/${id}`),
  reportUrl: (id) => `${API_URL}/reports/${id}/download`,
  ingest: (file, name) => {
    const form = new FormData();
    form.append("file", file);
    if (name) form.append("name", name);
    return request("/ingest", { method: "POST", body: form });
  },
};

// POST /investigate streams Server-Sent Events. EventSource only supports GET, so read the stream by hand.
export async function investigate(body, onEvent, signal) {
  const res = await fetch(`${API_URL}/investigate`, { ...json(body), signal });
  if (!res.ok || !res.body) throw new Error(`${res.status}: ${res.statusText}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop();
    for (const block of blocks) {
      const data = block
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (data) {
        try {
          onEvent(JSON.parse(data));
        } catch {
          /* keep-alive or partial */
        }
      }
    }
  }
}
