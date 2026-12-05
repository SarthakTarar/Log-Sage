import { useEffect, useState } from "react";
import { api } from "../api.js";

const LEVELS = ["", "FATAL", "ERROR", "WARN", "INFO"];

export default function LogBrowser({ logSet, onOpenEvent }) {
  const [rows, setRows] = useState([]);
  const [level, setLevel] = useState("");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    api
      .events(logSet.id, { offset, level, q: query })
      .then(setRows)
      .finally(() => setLoading(false));
  }, [logSet.id, offset, level, query]);

  return (
    <div className="browser">
      <form
        className="filters"
        onSubmit={(e) => {
          e.preventDefault();
          setOffset(0);
          setQuery(q);
        }}
      >
        <select
          value={level}
          onChange={(e) => {
            setOffset(0);
            setLevel(e.target.value);
          }}
          aria-label="Level"
        >
          {LEVELS.map((l) => (
            <option key={l} value={l}>
              {l || "All levels"}
            </option>
          ))}
        </select>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter messages (contains…)" aria-label="Filter" />
        <button className="btn secondary">Filter</button>
      </form>

      <div className="table-wrap">
        <table className="events">
          <thead>
            <tr>
              <th>Event</th>
              <th>Time</th>
              <th>Level</th>
              <th>Component</th>
              <th>Message</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.event_id}>
                <td>
                  <button className="event-id" onClick={() => onOpenEvent(r.event_id)}>
                    {r.event_id}
                  </button>
                </td>
                <td className="nowrap">{r.ts ? r.ts.replace("T", " ").slice(0, 19) : "-"}</td>
                <td>
                  <span className={`level ${r.level}`}>{r.level}</span>
                </td>
                <td className="mono small">{r.component}</td>
                <td className="mono small">{r.message}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!loading && rows.length === 0 && <p className="muted pad">No lines match.</p>}
      </div>

      <div className="pager">
        <button className="btn ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 100))}>
          ← Previous
        </button>
        <span className="small muted">
          {loading ? "loading…" : `lines ${offset + 1}–${offset + rows.length}`}
        </span>
        <button className="btn ghost" disabled={rows.length < 100} onClick={() => setOffset(offset + 100)}>
          Next →
        </button>
      </div>
    </div>
  );
}
