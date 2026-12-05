"""The agent's tools.

Each tool has two halves:
  * a schema the LLM sees (name, description, arguments) - `TOOL_SCHEMAS`, bound with bind_tools();
  * an async implementation that also receives the current log set (the LLM never chooses which log
    set it can read) and returns a ToolOutput: text for the LLM + the log lines it retrieved, which
    become the only ids the final answer may cite (see agent/grounding.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import httpx
from pydantic import BaseModel, Field

from agent.sql_guard import LOG_EVENTS_COLUMNS, UnsafeSQLError, scope_sql
from app.config import get_settings
from app.db import fetch_all, get_pool, get_readonly_pool
from app.models import embed_query
from app.retrieval import hybrid_search
from finetune.labels import CATEGORY_DESCRIPTIONS, build_prompt, label_chunk, parse_answer

log = logging.getLogger(__name__)


@dataclass
class ToolOutput:
    content: str
    lines: dict[str, str] = field(default_factory=dict)  # event_id -> formatted log line
    data: dict = field(default_factory=dict)  # extra structured info for the UI / traces


# ---------- schemas the LLM sees ----------

class SearchLogs(BaseModel):
    """Hybrid search (semantic + keyword, reranked) over the log set. Returns the 5 most relevant
    20-line windows, each line prefixed with its event id. Use specific terms: error messages,
    exception names, block ids, IPs, component names."""
    query: str = Field(description="What to look for, e.g. 'exception while serving block' or 'Failed password root'.")


class QueryEvents(BaseModel):
    """Run a read-only PostgreSQL SELECT over the parsed log lines. Table `log_events` has columns:
    event_id, line_no, ts (timestamptz), level (DEBUG/INFO/WARN/ERROR/FATAL), component, host, message,
    template_id, template. Already filtered to the current log set; at most 100 rows. Always select
    event_id when returning lines. Good for counts, top components, first/last occurrence, grouping by
    template."""
    sql: str = Field(description="One SELECT statement on log_events, e.g. \"SELECT component, count(*) FROM log_events WHERE level IN ('ERROR','FATAL') GROUP BY 1 ORDER BY 2 DESC\".")


class FindSimilarIncidents(BaseModel):
    """Vector search over past resolved incidents (title, root cause, resolution). Use it to compare the
    current failure with known failure patterns."""
    text: str = Field(description="A description of the symptoms, e.g. 'many Failed password lines from one IP'.")


class GetTimeline(BaseModel):
    """Events for one component (or host) around a point in time, in order. Use it to see what
    happened just before and after a failure."""
    component: str = Field(description="Component or host name exactly as it appears in the logs, e.g. 'dfs.DataNode' or 'sshd'.")
    around: str = Field(description="An event id (e.g. 'hdfs-1042') or an ISO timestamp to centre the window on.")
    window_minutes: int = Field(default=10, ge=1, le=1440, description="Minutes before and after.")


class ClassifyError(BaseModel):
    """Classify log text into an error category using LogSage's fine-tuned classifier."""
    text: str = Field(description="One or more log lines.")


TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "search_logs": SearchLogs,
    "query_events": QueryEvents,
    "find_similar_incidents": FindSimilarIncidents,
    "get_timeline": GetTimeline,
    "classify_error": ClassifyError,
}


def tool_specs() -> list[dict]:
    """OpenAI-style function specs (accepted by Gemini, Groq and Ollama via bind_tools)."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    specs = []
    for name, model in TOOL_SCHEMAS.items():
        spec = convert_to_openai_tool(model)
        spec["function"]["name"] = name
        specs.append(spec)
    return specs


# ---------- implementations ----------

def _fmt_row_line(r: dict) -> str:
    ts = r["ts"].strftime("%Y-%m-%d %H:%M:%S") if r.get("ts") else "-"
    host = f" {r['host']}" if r.get("host") else ""
    return f"{ts}{host} {r['level']} {r['component']}: {r['message']}"


async def search_logs(log_set: str, query: str) -> ToolOutput:
    res = await hybrid_search(query, log_set)
    if not res.hits:
        return ToolOutput(content=f"No log windows matched '{query}'. Try other terms or query_events.")
    parts, lines = [], {}
    for i, h in enumerate(res.hits, start=1):
        score = f"rerank={h.rerank_score:.2f}" if h.rerank_score is not None else f"rrf={h.rrf_score:.4f}"
        meta = h.metadata
        parts.append(f"### Result {i} ({h.chunk_id}, lines {meta.get('start_line')}-{meta.get('end_line')}, {score})\n"
                     f"{h.rendered()}")
        for eid, line in zip(h.event_ids, h.text.split("\n"), strict=False):
            lines[eid] = line
    return ToolOutput(
        content="\n\n".join(parts),
        lines=lines,
        data={"hits": [h.brief() for h in res.hits], "timings_ms": res.timings_ms, "reranked": res.reranked,
              "top_score": res.hits[0].rerank_score if res.reranked else None})


async def query_events(log_set: str, sql: str) -> ToolOutput:
    try:
        scoped = scope_sql(sql)
    except UnsafeSQLError as e:
        return ToolOutput(content=f"Query rejected: {e}", data={"rejected": True, "reason": str(e)})
    rows = await _run_readonly(scoped, {"log_set": log_set})
    if isinstance(rows, str):
        return ToolOutput(content=f"Query failed: {rows}\nHint: use single quotes for strings ('ERROR'), "
                                  f"columns are {', '.join(sorted(LOG_EVENTS_COLUMNS - {'log_set', 'raw'}))}.",
                          data={"error": rows})
    if not rows:
        return ToolOutput(content="Query returned 0 rows.", data={"rows": 0})
    cols = list(rows[0].keys())
    lines: dict[str, str] = {}
    if {"event_id", "message"} <= set(cols):
        for r in rows:
            if {"ts", "level", "component", "host"} <= set(cols):
                lines[r["event_id"]] = _fmt_row_line(r)
            else:
                lines[r["event_id"]] = str(r["message"])
    elif "event_id" in cols:
        # Ids without text: fetch the lines so they can be cited with their real content.
        ids = [r["event_id"] for r in rows if r.get("event_id")]
        for r in await fetch_all("SELECT * FROM log_events WHERE event_id = ANY(%s)", (ids,)):
            lines[r["event_id"]] = _fmt_row_line(r)
    header = " | ".join(cols)
    body = "\n".join(" | ".join(_cell(r[c]) for c in cols) for r in rows[:100])
    note = "" if len(rows) < 100 else "\n(truncated at 100 rows)"
    return ToolOutput(content=f"{len(rows)} row(s):\n{header}\n{body}{note}", lines=lines, data={"rows": len(rows)})


def _cell(v) -> str:
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    s = str(v)
    return s if len(s) <= 200 else s[:200] + "..."


async def _run_readonly(sql: str, params: dict) -> list[dict] | str:
    """Execute as the read-only role. Falls back to a READ ONLY transaction on the main role if the
    reader role isn't available (e.g. a hosted database where init.sql wasn't run)."""
    try:
        pool = await get_readonly_pool()
        role = "reader"
    except Exception as e:  # noqa: BLE001
        log.warning("read-only role unavailable (%s); using READ ONLY transaction on main role", e)
        pool = await get_pool()
        role = "main"
    try:
        async with pool.connection() as conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL statement_timeout = '5s'")
            cur = await conn.execute(sql, params)
            return await cur.fetchall()
    except Exception as e:  # noqa: BLE001 - SQL errors go back to the LLM so it can fix its query
        log.info("query_events error (%s role): %s", role, e)
        return str(e).splitlines()[0][:300]


async def find_similar_incidents(log_set: str, text: str) -> ToolOutput:
    import asyncio

    emb = await asyncio.to_thread(embed_query, text)
    vec = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
    rows = await fetch_all(
        """SELECT id, title, root_cause, resolution, category, 1 - (embedding <=> %s::vector) AS similarity
           FROM incidents WHERE embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT 3""", (vec, vec))
    if not rows:
        return ToolOutput(content="No past incidents found.")
    parts = [f"- [{r['similarity']:.2f}] {r['title']} (category: {r['category']})\n  Root cause: {r['root_cause']}\n"
             f"  Resolution: {r['resolution']}" for r in rows]
    return ToolOutput(content="Similar past incidents (similarity in brackets; these are context, not evidence "
                              "from this log):\n" + "\n".join(parts),
                      data={"incidents": [{"id": r["id"], "title": r["title"], "similarity": float(r["similarity"])}
                                          for r in rows]})


async def get_timeline(log_set: str, component: str, around: str, window_minutes: int = 10) -> ToolOutput:
    center: datetime | None = None
    if around and "-" in around and not around[:4].isdigit():
        row = await fetch_all("SELECT ts FROM log_events WHERE event_id = %s AND log_set = %s", (around, log_set))
        center = row[0]["ts"] if row else None
    if center is None:
        try:
            center = datetime.fromisoformat(around.replace("Z", "+00:00"))
        except ValueError:
            return ToolOutput(content=f"Could not resolve '{around}' to an event id or ISO timestamp.")
    delta = timedelta(minutes=window_minutes)
    rows = await fetch_all(
        """SELECT * FROM log_events
           WHERE log_set = %s AND (component ILIKE %s OR host ILIKE %s) AND ts BETWEEN %s AND %s
           ORDER BY ts, line_no LIMIT 60""",
        (log_set, f"%{component}%", f"%{component}%", center - delta, center + delta))
    if not rows:
        return ToolOutput(content=f"No events for '{component}' within {window_minutes} min of {center:%Y-%m-%d %H:%M:%S}.")
    lines = {r["event_id"]: _fmt_row_line(r) for r in rows}
    body = "\n".join(f"[{eid}] {line}" for eid, line in lines.items())
    return ToolOutput(content=f"{len(rows)} event(s) for '{component}' around {center:%Y-%m-%d %H:%M:%S} "
                              f"(+/- {window_minutes} min):\n{body}", lines=lines)


async def classify_error(log_set: str, text: str) -> ToolOutput:
    category, source = await classify_text(text)
    return ToolOutput(content=f"Error category: {category} ({CATEGORY_DESCRIPTIONS.get(category, '')}). "
                              f"Classifier: {source}.", data={"category": category, "classifier": source})


async def classify_text(text: str) -> tuple[str, str]:
    """Fine-tuned model via Ollama if configured (CLASSIFIER_OLLAMA_MODEL), else the rule-based labeler."""
    s = get_settings()
    if s.classifier_ollama_model:
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.post(f"{s.ollama_base_url}/api/generate", json={
                    "model": s.classifier_ollama_model, "prompt": build_prompt(text),
                    "stream": False, "options": {"temperature": 0, "num_predict": 8}})
                r.raise_for_status()
                answer = r.json().get("response", "")
                cat = parse_answer(answer)
                if cat:
                    return cat, f"fine-tuned ({s.classifier_ollama_model})"
                log.info("classifier returned unknown label %r; using rules", answer)
        except Exception as e:  # noqa: BLE001
            log.warning("fine-tuned classifier unavailable: %s", e)
    return label_chunk(text.splitlines()), "rules"


IMPLEMENTATIONS = {
    "search_logs": lambda ls, a: search_logs(ls, a["query"]),
    "query_events": lambda ls, a: query_events(ls, a["sql"]),
    "find_similar_incidents": lambda ls, a: find_similar_incidents(ls, a["text"]),
    "get_timeline": lambda ls, a: get_timeline(ls, a["component"], a["around"], int(a.get("window_minutes", 10))),
    "classify_error": lambda ls, a: classify_error(ls, a["text"]),
}


async def run_tool(name: str, log_set: str, args: dict) -> ToolOutput:
    impl = IMPLEMENTATIONS.get(name)
    if impl is None:
        return ToolOutput(content=f"Unknown tool '{name}'. Available: {', '.join(IMPLEMENTATIONS)}.")
    try:
        return await impl(log_set, args)
    except KeyError as e:
        return ToolOutput(content=f"Missing argument {e} for {name}.")
    except Exception as e:  # noqa: BLE001 - tool errors are reported to the LLM, not raised
        log.exception("tool %s failed", name)
        return ToolOutput(content=f"Tool {name} failed: {type(e).__name__}: {e}")
