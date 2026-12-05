// The agent's progress, streamed step by step.

const TOOL_LABEL = {
  search_logs: "Hybrid search",
  query_events: "SQL",
  find_similar_incidents: "Similar incidents",
  get_timeline: "Timeline",
  classify_error: "Classify error",
};

function describe(s) {
  switch (s.type) {
    case "cache_hit":
      return { icon: "⚡", text: "Answered from cache (identical question on this log set)" };
    case "step":
      if (s.node === "triage") return { icon: "◎", text: "Triage: initial search + error classification" };
      if (s.node === "plan") return null;
      if (s.node === "check_evidence")
        return {
          icon: s.status === "weak" ? "!" : "✓",
          text: s.status === "weak" ? `Evidence weak: ${s.reason}. Searching again.` : `Evidence check passed (${s.lines} lines retrieved)`,
          tone: s.status === "weak" ? "warn" : "good",
        };
      if (s.node === "answer") return { icon: "✎", text: `Writing the structured answer${s.attempt > 1 ? ` (attempt ${s.attempt})` : ""}` };
      return null;
    case "plan":
      if (!s.tool_calls?.length) return { icon: "→", text: `Enough evidence; planner (${s.provider}) stops searching` };
      return null;
    case "tool": {
      if (s.status === "started") return null;
      const label = TOOL_LABEL[s.tool] || s.tool;
      const arg = s.args?.query || s.args?.sql || s.args?.text || (s.args?.component && `${s.args.component} @ ${s.args.around}`) || "";
      const failed = /^(Query failed|Query rejected|Tool .* failed|Unknown tool)/.test(s.summary || "");
      return { icon: failed ? "!" : "⌕", text: label, arg, detail: s.summary, tone: failed ? "warn" : "" };
    }
    case "grounding":
      if (s.status === "rejected")
        return { icon: "✗", text: "Grounding check rejected the answer (cited lines it never retrieved); retrying", tone: "bad" };
      if (s.status === "ungrounded") return { icon: "!", text: "Answer kept only its verifiable evidence", tone: "warn" };
      return { icon: "✓", text: "Grounding check passed: every cited line was really retrieved", tone: "good" };
    case "approval_required":
      return { icon: "⏸", text: "Paused: the suggested action needs human approval", tone: "warn" };
    default:
      return null;
  }
}

export default function Steps({ steps, running }) {
  const rows = steps.map(describe).filter(Boolean);
  if (!rows.length && !running) return null;
  return (
    <ol className="steps">
      {rows.map((r, i) => (
        <li key={i} className={r.tone || ""}>
          <span className="step-icon" aria-hidden="true">
            {r.icon}
          </span>
          <div>
            <span>{r.text}</span>
            {r.arg && <code className="step-arg">{r.arg}</code>}
            {r.detail && <span className="step-detail">{r.detail}</span>}
          </div>
        </li>
      ))}
      {running && (
        <li className="running">
          <span className="spinner" aria-hidden="true" />
          <span className="muted">Investigating…</span>
        </li>
      )}
    </ol>
  );
}
