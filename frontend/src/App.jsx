import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import Sidebar from "./components/Sidebar.jsx";
import Investigate from "./components/Investigate.jsx";
import LogBrowser from "./components/LogBrowser.jsx";
import EventModal from "./components/EventModal.jsx";

export default function App() {
  const [health, setHealth] = useState(null);
  const [logSets, setLogSets] = useState([]);
  const [selected, setSelected] = useState(null);
  const [tab, setTab] = useState("investigate");
  const [openEvent, setOpenEvent] = useState(null);
  const [apiError, setApiError] = useState("");
  const [pendingInvestigation, setPendingInvestigation] = useState(null);

  const refreshLogSets = useCallback(async () => {
    try {
      const sets = await api.logSets();
      setLogSets(sets);
      setApiError("");
      setSelected((cur) => cur ?? sets.find((s) => s.id === "hdfs")?.id ?? sets[0]?.id ?? null);
    } catch (e) {
      setApiError(e.message);
    }
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setApiError(e.message));
    refreshLogSets();
    // Shareable links: ?investigation=<id> opens that investigation.
    const shared = new URLSearchParams(window.location.search).get("investigation");
    if (shared) {
      api
        .investigation(shared)
        .then((inv) => {
          setSelected(inv.log_set);
          setPendingInvestigation(inv.id);
        })
        .catch((e) => setApiError(e.message));
    }
  }, [refreshLogSets]);

  const current = logSets.find((s) => s.id === selected);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span className="brand-name">LogSage</span>
          <span className="brand-tag">root-cause analysis for system logs</span>
        </div>
        <HealthPill health={health} error={apiError} />
      </header>

      {apiError && !health && (
        <div className="banner error">
          Can't reach the API ({apiError}). Start it with <code>python -m app</code>. Free hosting sleeps when idle, so
          the first request can take 30 to 60 seconds.
        </div>
      )}

      <div className="layout">
        <Sidebar
          logSets={logSets}
          selected={selected}
          onSelect={(id) => {
            setSelected(id);
            setPendingInvestigation(null);
          }}
          onUploaded={async (id) => {
            await refreshLogSets();
            setSelected(id);
          }}
          refresh={refreshLogSets}
          onOpenInvestigation={(inv) => {
            setSelected(inv.log_set);
            setTab("investigate");
            setPendingInvestigation(inv.id);
          }}
        />

        <main className="main">
          {current ? (
            <>
              <div className="main-head">
                <div>
                  <h1>{current.name}</h1>
                  <p className="muted">
                    {current.line_count.toLocaleString()} lines · format {current.format || "unknown"} · {current.status}
                  </p>
                </div>
                <nav className="tabs" role="tablist">
                  <button role="tab" aria-selected={tab === "investigate"} onClick={() => setTab("investigate")}>
                    Investigate
                  </button>
                  <button role="tab" aria-selected={tab === "logs"} onClick={() => setTab("logs")}>
                    Browse logs
                  </button>
                </nav>
              </div>
              {tab === "investigate" ? (
                <Investigate
                  key={current.id}
                  logSet={current}
                  onOpenEvent={setOpenEvent}
                  initialInvestigation={pendingInvestigation}
                />
              ) : (
                <LogBrowser key={current.id} logSet={current} onOpenEvent={setOpenEvent} />
              )}
            </>
          ) : (
            <div className="empty">
              <h2>No log sets yet</h2>
              <p className="muted">
                Upload a log file on the left, or load the Loghub samples with <code>python -m ingest.load</code>.
              </p>
            </div>
          )}
        </main>
      </div>

      {openEvent && <EventModal eventId={openEvent} onClose={() => setOpenEvent(null)} />}
    </div>
  );
}

function HealthPill({ health, error }) {
  if (!health) return <span className="pill bad">{error ? "API offline" : "connecting…"}</span>;
  const ok = health.status === "ok";
  return (
    <span className={`pill ${ok ? "good" : "bad"}`} title={JSON.stringify(health, null, 2)}>
      <span className="dot" /> {ok ? "API online" : "degraded"} · LLM {health.llm_providers.join(" → ")} ·{" "}
      {health.pipeline_mode} pipeline
    </span>
  );
}
