import { useEffect, useRef, useState } from "react";
import { api, investigate } from "../api.js";
import Result from "./Result.jsx";
import Steps from "./Steps.jsx";

const EXAMPLES = {
  hdfs: ["Why are DataNodes failing to serve blocks?", "Which DataNode has the most exceptions and why?"],
  openssh: ["Why are there so many failed SSH logins?", "Is someone trying to break in? From which IPs?"],
  apache: ["Why is mod_jk in error state?", "Why are clients being denied directory listings?"],
  bgl: ["Why did compute nodes hit fatal kernel errors?", "Why did the Lustre mount fail?"],
  hadoop: ["Why did the MapReduce task attempts fail?", "Why can't the ApplicationMaster contact the RM?"],
  zookeeper: ["Why are ZooKeeper peers losing their connections?", "Why are sessions expiring?"],
  linux: ["Why are there authentication failures for root?", "Why did logrotate exit abnormally?"],
};

function examplesFor(logSet) {
  const key = Object.keys(EXAMPLES).find((k) => logSet.id === k || logSet.id.startsWith(`${k}-`));
  return EXAMPLES[key] || ["Why did this fail?", "What is the most frequent error and its cause?"];
}

export default function Investigate({ logSet, onOpenEvent, initialInvestigation }) {
  const [turns, setTurns] = useState([]);
  const [question, setQuestion] = useState("");
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState([]);
  const abortRef = useRef(null);
  const endRef = useRef(null);
  const threadId = turns.length ? turns[turns.length - 1].threadId : null;

  useEffect(() => {
    api.investigations(logSet.id).then(setHistory).catch(() => {});
  }, [logSet.id, running]);

  useEffect(() => {
    if (initialInvestigation) loadPast(initialInvestigation);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialInvestigation]);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function loadPast(id) {
    const inv = await api.investigation(id);
    setTurns([
      {
        question: inv.question,
        threadId: inv.thread_id,
        investigationId: inv.id,
        steps: (inv.steps || []).filter((s) => s.type !== "meta"),
        meta: (inv.steps || []).find((s) => s.type === "meta"),
        result: inv.result,
        status: inv.status,
        approval: inv.approval,
        error: inv.error,
        trigger: inv.trigger,
      },
    ]);
  }

  function patchLast(fn) {
    setTurns((ts) => ts.map((t, i) => (i === ts.length - 1 ? fn(t) : t)));
  }

  async function ask(q) {
    const text = (q ?? question).trim();
    if (!text || running) return;
    setQuestion("");
    setRunning(true);
    setTurns((ts) => [...ts, { question: text, threadId, steps: [], result: null, status: "running" }]);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await investigate(
        { log_set: logSet.id, question: text, thread_id: threadId },
        (ev) => {
          if (ev.type === "start") {
            patchLast((t) => ({ ...t, threadId: ev.thread_id, investigationId: ev.investigation_id }));
          } else if (ev.type === "result") {
            patchLast((t) => ({
              ...t,
              result: ev.result,
              status: ev.status,
              meta: { latency_ms: ev.latency_ms, usage: ev.usage, providers: ev.providers, grounded: ev.grounded,
                      cached: ev.cached, tool_calls: ev.tool_calls },
            }));
          } else if (ev.type === "error") {
            patchLast((t) => ({ ...t, status: "failed", error: ev.message }));
          } else {
            patchLast((t) => ({ ...t, steps: [...t.steps, ev] }));
          }
          endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
        },
        controller.signal
      );
    } catch (e) {
      if (e.name !== "AbortError") patchLast((t) => ({ ...t, status: "failed", error: e.message }));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="investigate">
      <div className="conversation">
        {turns.length === 0 && (
          <div className="intro">
            <p>
              Ask why something failed. LogSage searches the logs, runs read-only SQL over the parsed events, compares
              with past incidents and answers with a root cause that cites the exact log lines.
            </p>
            <div className="chips">
              {examplesFor(logSet).map((ex) => (
                <button key={ex} className="chip" onClick={() => ask(ex)}>
                  {ex}
                </button>
              ))}
            </div>
          </div>
        )}

        {turns.map((t, i) => (
          <article key={i} className="turn">
            <div className="question">
              <span className="who">You{t.trigger === "anomaly" ? " (automatic: anomaly alert)" : ""}</span>
              <p>{t.question}</p>
            </div>
            <Steps steps={t.steps} running={t.status === "running"} />
            {t.error && <div className="banner error">{t.error}</div>}
            {t.result && (
              <Result
                turn={t}
                onOpenEvent={onOpenEvent}
                onDecided={(approval, status) => {
                  setTurns((ts) => ts.map((x) => (x === t ? { ...x, approval, status } : x)));
                }}
              />
            )}
          </article>
        ))}
        <div ref={endRef} />
      </div>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault();
          ask();
        }}
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={threadId ? "Ask a follow-up, e.g. “what happened just before that?”" : "Why did this fail?"}
          disabled={running}
          aria-label="Question"
        />
        {running ? (
          <button type="button" className="btn secondary" onClick={() => abortRef.current?.abort()}>
            Stop
          </button>
        ) : (
          <button className="btn" disabled={!question.trim()}>
            {threadId ? "Ask follow-up" : "Investigate"}
          </button>
        )}
        {threadId && !running && (
          <button type="button" className="btn ghost" onClick={() => setTurns([])}>
            New thread
          </button>
        )}
      </form>

      {history.length > 0 && (
        <details className="history">
          <summary>Past investigations on this log set ({history.length})</summary>
          <ul>
            {history.map((h) => (
              <li key={h.id}>
                <button className="link" onClick={() => loadPast(h.id)}>
                  {h.question}
                </button>
                <span className={`tag ${statusTone(h.status)}`}>{h.status.replace("_", " ")}</span>
                {h.trigger !== "user" && <span className="tag">{h.trigger}</span>}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

export function statusTone(status) {
  return { completed: "good", approved: "good", awaiting_approval: "warn", failed: "bad", rejected: "bad" }[status] || "";
}
