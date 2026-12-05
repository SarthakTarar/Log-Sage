import { useState } from "react";
import { api } from "../api.js";
import { statusTone } from "./Investigate.jsx";

export default function Result({ turn, onOpenEvent, onDecided }) {
  const r = turn.result;
  const meta = turn.meta || {};
  const pct = Math.round((r.confidence || 0) * 100);
  return (
    <section className="result" aria-label="Root cause analysis">
      <div className="result-head">
        <h3>Root cause</h3>
        <div className="badges">
          {r.error_category && <span className="tag">{r.error_category.replace("_", " ")}</span>}
          {meta.grounded === false ? (
            <span className="tag warn">partly grounded</span>
          ) : (
            <span className="tag good">grounded</span>
          )}
          {meta.cached && <span className="tag">cached</span>}
          <span className={`tag ${statusTone(turn.status)}`}>{(turn.status || "").replace("_", " ")}</span>
        </div>
      </div>
      <p className="root-cause">{r.root_cause}</p>
      {r.hypothesis && (
        <p className="hypothesis">
          <span className="tag">hypothesis</span> {r.hypothesis}
          <span className="small muted"> Not shown by the logs; verify before acting.</span>
        </p>
      )}

      <dl className="facts">
        <div>
          <dt>Confidence</dt>
          <dd>
            <span className="meter" role="meter" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
              <span style={{ width: `${pct}%` }} className={pct < 50 ? "low" : ""} />
            </span>
            {pct}%
          </dd>
        </div>
        <div>
          <dt>Affected component</dt>
          <dd>
            <code>{r.affected_component}</code>
          </dd>
        </div>
        <div className="wide">
          <dt>Suggested fix</dt>
          <dd>{r.suggested_fix}</dd>
        </div>
      </dl>

      <h4>Evidence</h4>
      <ul className="evidence">
        {r.evidence.map((e) => (
          <li key={e.event_id}>
            <button className="event-id" onClick={() => onOpenEvent(e.event_id)} title="Show surrounding lines">
              {e.event_id}
            </button>
            <div>
              <pre className="logline">{e.excerpt}</pre>
              <p className="small muted">{e.why}</p>
            </div>
          </li>
        ))}
      </ul>

      {r.suggested_action && <Approval turn={turn} onDecided={onDecided} />}

      <footer className="result-foot">
        <span className="small muted">
          {meta.providers?.length ? `LLM: ${[...new Set(meta.providers)].join(", ")} · ` : ""}
          {meta.tool_calls != null ? `${meta.tool_calls} tool call(s) · ` : ""}
          {meta.usage?.input_tokens != null ? `${(meta.usage.input_tokens + meta.usage.output_tokens).toLocaleString()} tokens · ` : ""}
          {meta.latency_ms ? `${(meta.latency_ms / 1000).toFixed(1)} s` : ""}
        </span>
        {turn.investigationId && <ReportButton investigationId={turn.investigationId} />}
      </footer>
    </section>
  );
}

function Approval({ turn, onDecided }) {
  const action = turn.result.suggested_action;
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const decided = turn.approval;

  async function decide(approved) {
    setBusy(true);
    setError("");
    try {
      const res = await api.approve(turn.investigationId, approved, comment);
      onDecided(res.approval, res.status);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={`approval ${decided ? (decided.approved ? "approved" : "rejected") : ""}`}>
      <div>
        <h4>Suggested action · needs approval</h4>
        <p>
          <strong>{action.action}</strong> <span className={`tag ${action.risk === "high" ? "bad" : "warn"}`}>risk {action.risk}</span>
        </p>
      </div>
      {decided ? (
        <p className="small">
          {decided.approved ? "Approved" : "Rejected"}
          {decided.comment ? `: “${decided.comment}”` : ""}. {decided.approved && "Added to the incident knowledge base."}
        </p>
      ) : turn.status === "awaiting_approval" ? (
        <div className="approval-actions">
          <input value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Comment (optional)" aria-label="Comment" />
          <button className="btn" disabled={busy} onClick={() => decide(true)}>
            Approve
          </button>
          <button className="btn danger" disabled={busy} onClick={() => decide(false)}>
            Reject
          </button>
        </div>
      ) : (
        <p className="small muted">No decision recorded ({turn.status}).</p>
      )}
      {error && <p className="small error-text">{error}</p>}
    </div>
  );
}

function ReportButton({ investigationId }) {
  const [state, setState] = useState({ status: "idle" });

  async function make() {
    setState({ status: "queued" });
    try {
      const { report_id } = await api.report(investigationId);
      const poll = setInterval(async () => {
        const r = await api.reportStatus(report_id);
        if (r.status === "done") {
          clearInterval(poll);
          setState({ status: "done", url: api.reportUrl(report_id) });
        } else if (r.status === "failed") {
          clearInterval(poll);
          setState({ status: "failed", error: r.error });
        }
      }, 1500);
    } catch (e) {
      setState({ status: "failed", error: e.message });
    }
  }

  if (state.status === "done")
    return (
      <a className="btn secondary" href={state.url} target="_blank" rel="noreferrer">
        Download PDF report
      </a>
    );
  return (
    <button className="btn secondary" onClick={make} disabled={state.status === "queued"} title={state.error || ""}>
      {state.status === "queued" ? "Generating report…" : state.status === "failed" ? "Report failed, retry" : "PDF report"}
    </button>
  );
}
