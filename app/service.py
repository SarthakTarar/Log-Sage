"""Running investigations: shared by the API (user questions) and the agent worker (anomaly alerts).

`investigate()` is an async generator of progress events (start, steps, tool calls, approval requests,
result, error). The API streams them to the browser as Server-Sent Events; the worker just drains them.
Results are persisted in the `investigations` table; graph state lives in the PostgreSQL checkpointer,
so a run paused for approval in one process can be resumed from another.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent.graph import build_graph, new_question_input
from app import cache, tracing
from app.config import get_settings
from app.db import execute, fetch_one, to_json
from app.models import embed_texts

log = logging.getLogger(__name__)

_graph = None
_graph_lock = asyncio.Lock()
_cp_pool: AsyncConnectionPool | None = None


async def get_graph():
    """Compile the graph once per process with a PostgreSQL checkpointer."""
    global _graph, _cp_pool
    async with _graph_lock:
        if _graph is None:
            _cp_pool = AsyncConnectionPool(
                get_settings().database_url, min_size=1, max_size=5, open=False,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
            await _cp_pool.open()
            saver = AsyncPostgresSaver(_cp_pool)
            await saver.setup()
            _graph = build_graph(saver)
    return _graph


async def close_graph() -> None:
    global _graph, _cp_pool
    if _cp_pool is not None:
        await _cp_pool.close()
    _graph, _cp_pool = None, None


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


async def _save(investigation_id: str, **fields) -> None:
    sets, params = [], []
    for k, v in fields.items():
        sets.append(f"{k} = %s")
        params.append(to_json(v) if k in ("result", "steps", "approval") and v is not None else v)
    sets.append("updated_at = now()")
    await execute(f"UPDATE investigations SET {', '.join(sets)} WHERE id = %s", (*params, investigation_id))


async def _pending_interrupt(graph, config) -> dict | None:
    state = await graph.aget_state(config)
    for task in state.tasks or ():
        for intr in getattr(task, "interrupts", ()) or ():
            return intr.value
    return None


async def _expire_pending(graph, config, thread_id: str) -> None:
    """A follow-up question while an action awaits approval: close the old request without approving it."""
    pending = await _pending_interrupt(graph, config)
    if not pending:
        return
    async for _ in graph.astream(Command(resume={"approved": False, "comment": "No decision: a follow-up question "
                                                 "was asked in this thread."}), config, stream_mode="updates"):
        pass
    if pending.get("investigation_id"):
        await _save(pending["investigation_id"], status="expired")


async def investigate(log_set: str, question: str, thread_id: str | None = None, trigger: str = "user",
                      use_cache: bool = True, investigation_id: str | None = None) -> AsyncIterator[dict]:
    graph = await get_graph()
    investigation_id = investigation_id or _new_id()
    thread_id = thread_id or uuid.uuid4().hex
    config = tracing.trace_config(thread_id=thread_id, investigation_id=investigation_id, log_set=log_set,
                                  trigger=trigger)
    log_row = await fetch_one("SELECT line_count FROM log_sets WHERE id = %s", (log_set,))
    if log_row is None:
        yield {"type": "error", "message": f"Unknown log set '{log_set}'."}
        return

    before = await graph.aget_state(config)
    is_followup = bool(before.values.get("messages"))
    await execute(
        """INSERT INTO investigations (id, thread_id, log_set, question, trigger, status)
           VALUES (%s, %s, %s, %s, %s, 'running')""", (investigation_id, thread_id, log_set, question, trigger))
    yield {"type": "start", "investigation_id": investigation_id, "thread_id": thread_id, "followup": is_followup}

    key = cache.cache_key(log_set, log_row["line_count"], question)
    if use_cache and not is_followup:
        cached = await cache.get_cached(key)
        if cached:
            result = cached["result"]
            status = "awaiting_approval" if result.get("suggested_action") else "completed"
            await _save(investigation_id, status=status, result=result, steps=[{"type": "cache_hit"}])
            yield {"type": "cache_hit", "saved_ms": cached.get("latency_ms"), "saved_tokens": cached.get("tokens")}
            if status == "awaiting_approval":
                yield {"type": "approval_required", "investigation_id": investigation_id,
                       "action": result["suggested_action"]["action"], "risk": result["suggested_action"]["risk"]}
            yield {"type": "result", "investigation_id": investigation_id, "thread_id": thread_id, "result": result,
                   "grounded": cached.get("grounded", True), "status": status, "cached": True,
                   "providers": cached.get("providers", []), "usage": {}, "latency_ms": 0}
            return

    if is_followup:
        await _expire_pending(graph, config, thread_id)
        before = await graph.aget_state(config)
    usage_before = dict(before.values.get("usage") or {})
    providers_before = len(before.values.get("providers") or [])

    t0 = time.perf_counter()
    steps: list[dict] = []
    interrupted: dict | None = None
    try:
        async for mode, chunk in graph.astream(new_question_input(question, log_set, investigation_id, trigger),
                                               config, stream_mode=["custom", "updates"]):
            if mode == "custom":
                event = dict(chunk)
                if event.get("tool") != "search_logs":  # keep search hit details (for the UI), drop bulky rest
                    event.pop("data", None)
                steps.append(event)
                yield event
            elif mode == "updates" and "__interrupt__" in chunk:
                interrupted = chunk["__interrupt__"][0].value
                yield interrupted

        state = await graph.aget_state(config)
        values = state.values
        latency_ms = round((time.perf_counter() - t0) * 1000)
        usage_after = values.get("usage") or {}
        usage = {k: usage_after.get(k, 0) - usage_before.get(k, 0) for k in usage_after}
        providers = (values.get("providers") or [])[providers_before:]
        result = values.get("result")
        grounded = bool(values.get("grounded"))
        status = "awaiting_approval" if interrupted else "completed"
        steps.append({"type": "meta", "latency_ms": latency_ms, "usage": usage, "providers": providers,
                      "tool_calls": values.get("tool_calls_used", 0), "grounded": grounded})
        await _save(investigation_id, status=status, result=result, steps=steps)
        if result and use_cache and not is_followup:
            await cache.set_cached(key, {"result": result, "grounded": grounded, "providers": providers,
                                         "latency_ms": latency_ms,
                                         "tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)})
        yield {"type": "result", "investigation_id": investigation_id, "thread_id": thread_id, "result": result,
               "grounded": grounded, "status": status, "cached": False, "providers": providers, "usage": usage,
               "latency_ms": latency_ms, "tool_calls": values.get("tool_calls_used", 0)}
    except Exception as e:  # noqa: BLE001 - report a clear error instead of a broken stream
        log.exception("investigation %s failed", investigation_id)
        await _save(investigation_id, status="failed", error=f"{type(e).__name__}: {e}"[:2000], steps=steps)
        yield {"type": "error", "investigation_id": investigation_id, "message": _friendly(e)}
    finally:
        tracing.flush()


def _friendly(e: Exception) -> str:
    from app.llm import LLMUnavailableError

    if isinstance(e, LLMUnavailableError):
        return ("No LLM provider is reachable right now (free-tier rate limits or Ollama not running). "
                "Wait a minute and retry, or start Ollama locally.")
    return f"The investigation failed: {type(e).__name__}: {str(e)[:300]}"


async def run_to_completion(**kwargs) -> dict:
    """Drain an investigation (used by the anomaly worker); returns the final event."""
    last: dict = {}
    async for event in investigate(**kwargs):
        last = event
    return last


async def approve(investigation_id: str, approved: bool, comment: str = "") -> dict:
    row = await fetch_one("SELECT * FROM investigations WHERE id = %s", (investigation_id,))
    if row is None:
        raise LookupError(f"Unknown investigation '{investigation_id}'.")
    if row["status"] != "awaiting_approval":
        raise ValueError(f"Investigation is '{row['status']}', not awaiting approval.")
    graph = await get_graph()
    config = tracing.trace_config(thread_id=row["thread_id"], investigation_id=investigation_id,
                                  log_set=row["log_set"], trigger="approval")
    decision = {"approved": approved, "comment": comment}
    pending = await _pending_interrupt(graph, config)
    if pending and pending.get("investigation_id") == investigation_id:
        async for _ in graph.astream(Command(resume=decision), config, stream_mode="updates"):
            pass
        approval = (await graph.aget_state(config)).values.get("approval") or {}
    else:  # served from cache (no paused graph run): record the decision directly
        action = (row["result"] or {}).get("suggested_action") or {}
        approval = {"approved": approved, "comment": comment, "action": action.get("action"),
                    "decided_at": datetime.now(UTC).isoformat()}
    status = "approved" if approved else "rejected"
    await _save(investigation_id, status=status, approval=approval)
    if approved and row["result"]:
        await _remember_incident(row)
    tracing.flush()
    return {"investigation_id": investigation_id, "status": status, "approval": approval,
            "note": "LogSage records the decision; executing actions on real infrastructure is out of scope "
                    "for this demo."}


async def _remember_incident(row: dict) -> None:
    """Approved investigations join the knowledge base used by find_similar_incidents."""
    r = row["result"]
    title = f"[{row['log_set']}] {row['question']}"[:300]
    text = f"{title}. Root cause: {r['root_cause']}"
    vec = (await asyncio.to_thread(embed_texts, [text]))[0]
    await execute(
        """INSERT INTO incidents (title, summary, root_cause, resolution, category, source, embedding)
           VALUES (%s, %s, %s, %s, %s, 'investigation', %s::vector) ON CONFLICT (title) DO NOTHING""",
        (title, f"Investigated on log set {row['log_set']}.", r["root_cause"], r["suggested_fix"],
         r.get("error_category"), "[" + ",".join(map(str, vec)) + "]"))
