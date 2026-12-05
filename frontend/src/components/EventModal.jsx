import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

// Shows a cited log line with the lines around it, so a reader can verify the evidence.
export default function EventModal({ eventId, onClose }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const dialog = useRef(null);

  useEffect(() => {
    dialog.current?.showModal();
    api.event(eventId).then(setData).catch((e) => setError(e.message));
  }, [eventId]);

  return (
    <dialog ref={dialog} className="modal" onClose={onClose} onClick={(e) => e.target === dialog.current && onClose()}>
      <div className="modal-head">
        <h3>
          Log line <code>{eventId}</code>
        </h3>
        <button className="btn ghost" onClick={onClose} aria-label="Close">
          ✕
        </button>
      </div>
      {error && <p className="error-text">{error}</p>}
      {data && (
        <>
          <p className="small muted">
            {data.event.log_set} · line {data.event.line_no} · component <code>{data.event.component}</code>
            {data.event.host ? <> · host <code>{data.event.host}</code></> : null}
          </p>
          <ol className="context">
            {data.context.map((c) => (
              <li key={c.event_id} className={c.event_id === eventId ? "hit" : ""}>
                <span className="ctx-id">{c.event_id}</span>
                <span className={`level ${c.level}`}>{c.level}</span>
                <span className="mono">{c.message}</span>
              </li>
            ))}
          </ol>
        </>
      )}
    </dialog>
  );
}
