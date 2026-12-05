import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

export default function Sidebar({ logSets, selected, onSelect, onUploaded, refresh, onOpenInvestigation }) {
  return (
    <aside className="sidebar">
      <section>
        <h2 className="section-title">Log sets</h2>
        <ul className="logset-list">
          {logSets.map((s) => (
            <li key={s.id}>
              <button className={`logset ${s.id === selected ? "active" : ""}`} onClick={() => onSelect(s.id)}>
                <span className="logset-name">{s.name}</span>
                <span className="logset-meta">
                  {s.line_count.toLocaleString()} lines
                  {s.status !== "ready" && <span className="tag warn">{s.status}</span>}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
      <Upload onUploaded={onUploaded} refresh={refresh} />
      <AutoInvestigations onOpen={onOpenInvestigation} />
    </aside>
  );
}

function Upload({ onUploaded, refresh }) {
  const input = useRef(null);
  const [state, setState] = useState({ busy: false, msg: "" });

  async function upload(file) {
    if (!file) return;
    setState({ busy: true, msg: `Uploading ${file.name}…` });
    try {
      const res = await api.ingest(file);
      setState({
        busy: false,
        msg:
          res.mode === "kafka"
            ? `Streaming ${res.lines} lines through Kafka…`
            : `Indexing ${res.lines} lines… (embedding takes a moment)`,
      });
      await onUploaded(res.log_set);
      // poll until the log set is ready
      const timer = setInterval(async () => {
        const sets = await api.logSets();
        const s = sets.find((x) => x.id === res.log_set);
        if (s && (s.status === "ready" || s.status.startsWith("failed"))) {
          clearInterval(timer);
          setState({ busy: false, msg: s.status === "ready" ? `Ready: ${s.line_count} lines` : s.status });
          refresh();
        }
      }, 2500);
    } catch (e) {
      setState({ busy: false, msg: e.message });
    }
  }

  return (
    <section>
      <h2 className="section-title">Upload a log</h2>
      <button className="btn secondary full" disabled={state.busy} onClick={() => input.current?.click()}>
        Choose a .log / .txt file
      </button>
      <input
        ref={input}
        type="file"
        accept=".log,.txt,text/plain"
        hidden
        onChange={(e) => upload(e.target.files?.[0])}
      />
      {state.msg && <p className="small muted">{state.msg}</p>}
      <p className="small muted">Formats are detected automatically (HDFS, syslog, Apache, ISO timestamps…).</p>
    </section>
  );
}

function AutoInvestigations({ onOpen }) {
  const [items, setItems] = useState([]);
  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .anomalies()
        .then((a) => alive && setItems(a.filter((x) => x.investigation_id && !x.investigation_id.startsWith("skipped"))))
        .catch(() => {});
    load();
    const t = setInterval(load, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  return (
    <section>
      <h2 className="section-title">Auto-investigated anomalies</h2>
      {items.length === 0 ? (
        <p className="small muted">
          Error spikes detected by the Kafka anomaly worker appear here with the agent's analysis.
        </p>
      ) : (
        <ul className="anomaly-list">
          {items.slice(0, 8).map((a) => (
            <li key={a.id}>
              <button
                className="anomaly"
                onClick={() => onOpen({ id: a.investigation_id, log_set: a.log_set })}
                title="Open the investigation"
              >
                <span className="tag bad">{a.error_count} errors</span>
                <span>
                  {a.component} <span className="muted">in {a.log_set}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
