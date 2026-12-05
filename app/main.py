"""LogSage API (async FastAPI).

    POST /ingest            upload a log file -> 202 Accepted (Kafka producer, or direct indexing in the demo)
    POST /investigate       ask a question; streams the agent's steps as Server-Sent Events
    POST /approve           approve/reject an action the agent suggested (resumes the paused graph)
    POST /report            queue a PDF report job (RabbitMQ)  |  GET /reports/{id}[/download]
    GET  /health            dependencies status
    GET  /log-sets, /log-sets/{id}/events, /events/{id}, /investigations, /anomalies, /stats
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from app import cache, service
from app.config import get_settings
from app.db import close_pools, execute, fetch_all, fetch_one, init_schema_sync
from app.reports import build_pdf, report_path
from app.schemas import ApproveRequest, IngestResponse, InvestigateRequest, ReportRequest
from app.tracing import tracing_enabled
from ingest.parse import slugify

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("logsage.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(init_schema_sync)
    try:
        from ingest.index import ensure_chunks_table

        await asyncio.to_thread(ensure_chunks_table)
    except Exception as e:  # noqa: BLE001
        log.warning("could not prepare chunks table yet: %s", e)
    warmup = asyncio.create_task(asyncio.to_thread(_warm_models))  # first request shouldn't pay model loading
    yield
    warmup.cancel()
    await service.close_graph()
    await close_pools()


def _warm_models() -> None:
    try:
        from app.models import get_embed_model, get_reranker

        get_embed_model().get_query_embedding("warm-up")
        if get_settings().reranker_enabled:
            get_reranker().predict([("warm-up", "warm-up")])
        log.info("models loaded")
    except Exception as e:  # noqa: BLE001
        log.warning("model warm-up failed: %s", e)


app = FastAPI(title="LogSage", version="0.1.0", lifespan=lifespan,
              description="AI agent that finds the root cause of failures in system logs.")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origin_list or ["*"],
                   allow_methods=["*"], allow_headers=["*"])


# ---------- health & metadata ----------

@app.get("/health")
async def health():
    s = get_settings()
    checks: dict = {"pipeline_mode": s.pipeline_mode, "reranker": s.reranker_enabled,
                    "tracing": tracing_enabled(),
                    "llm_providers": [p for p, ok in (("gemini", s.google_api_key), ("groq", s.groq_api_key),
                                                      ("ollama", True)) if ok]}
    try:
        await fetch_one("SELECT 1 AS ok")
        checks["database"] = "ok"
    except Exception as e:  # noqa: BLE001
        checks["database"] = f"error: {e}"
    checks["redis"] = "ok" if await cache.ping() else ("disabled" if not s.redis_url else "unreachable")
    status = 200 if checks["database"] == "ok" else 503
    return JSONResponse({"status": "ok" if status == 200 else "degraded", **checks}, status_code=status)


@app.get("/log-sets")
async def list_log_sets():
    return await fetch_all("SELECT * FROM log_sets ORDER BY created_at")


@app.get("/log-sets/{log_set}/events")
async def list_events(log_set: str, offset: int = 0, limit: int = Query(100, le=500), level: str | None = None,
                      q: str | None = None):
    where, params = ["log_set = %s"], [log_set]
    if level:
        where.append("level = %s")
        params.append(level.upper())
    if q:
        where.append("message ILIKE %s")
        params.append(f"%{q}%")
    rows = await fetch_all(
        f"SELECT event_id, line_no, ts, level, component, host, message FROM log_events "
        f"WHERE {' AND '.join(where)} ORDER BY line_no OFFSET %s LIMIT %s", (*params, offset, limit))
    return rows


@app.get("/events/{event_id}")
async def get_event(event_id: str, context: int = Query(5, le=50)):
    row = await fetch_one("SELECT * FROM log_events WHERE event_id = %s", (event_id,))
    if row is None:
        raise HTTPException(404, f"Unknown event '{event_id}'.")
    around = await fetch_all(
        """SELECT event_id, line_no, ts, level, component, host, message FROM log_events
           WHERE log_set = %s AND line_no BETWEEN %s AND %s ORDER BY line_no""",
        (row["log_set"], row["line_no"] - context, row["line_no"] + context))
    return {"event": row, "context": around}


# ---------- ingest ----------

@app.post("/ingest", status_code=202, response_model=IngestResponse)
async def ingest(background: BackgroundTasks, file: UploadFile = File(...), name: str | None = Form(None)):
    s = get_settings()
    data = await file.read()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {s.max_upload_mb} MB).")
    lines = data.decode("utf-8", errors="replace").splitlines()
    if not any(ln.strip() for ln in lines):
        raise HTTPException(400, "The file has no log lines.")
    display = name or file.filename or "upload.log"
    log_set = f"{slugify(display)}-{uuid.uuid4().hex[:6]}"
    if s.pipeline_mode == "kafka":
        from ingest.producer import publish_lines

        background.add_task(_kafka_ingest, publish_lines, lines, log_set, display)
        return IngestResponse(log_set=log_set, mode="kafka", lines=len(lines), status="streaming",
                              detail={"topic": "raw-logs"})
    from ingest.load import ingest_lines

    await execute("INSERT INTO log_sets (id, name, source, status) VALUES (%s, %s, 'upload', 'indexing') "
                  "ON CONFLICT (id) DO NOTHING", (log_set, display))
    background.add_task(_direct_ingest, lines, log_set, display, ingest_lines)
    return IngestResponse(log_set=log_set, mode="direct", lines=len(lines), status="indexing")


async def _kafka_ingest(publish_lines, lines, log_set, display) -> None:
    try:
        result = await asyncio.to_thread(publish_lines, lines, log_set, display)
        log.info("published %s", result)
    except Exception as e:  # noqa: BLE001
        log.exception("publishing to Kafka failed")
        await execute("UPDATE log_sets SET status = %s WHERE id = %s", (f"failed: {e}"[:200], log_set))


async def _direct_ingest(lines, log_set, display, ingest_lines) -> None:
    try:
        await asyncio.to_thread(ingest_lines, lines, log_set, display)
    except Exception as e:  # noqa: BLE001
        log.exception("direct ingest failed")
        await execute("UPDATE log_sets SET status = %s WHERE id = %s", (f"failed: {e}"[:200], log_set))


# ---------- investigate / approve ----------

@app.post("/investigate")
async def investigate(req: InvestigateRequest, stream: bool = True):
    gen = service.investigate(req.log_set, req.question, thread_id=req.thread_id, use_cache=req.use_cache)
    if not stream:
        last = {}
        async for ev in gen:
            last = ev
        if last.get("type") == "error":
            raise HTTPException(502, last.get("message"))
        return last

    async def events():
        async for ev in gen:
            yield {"event": ev.get("type", "message"), "data": json.dumps(ev, default=str)}

    return EventSourceResponse(events(), ping=15)


@app.post("/approve")
async def approve(req: ApproveRequest):
    try:
        return await service.approve(req.investigation_id, req.approved, req.comment)
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/investigations")
async def list_investigations(log_set: str | None = None, trigger: str | None = None, limit: int = Query(50, le=200)):
    where, params = [], []
    if log_set:
        where.append("log_set = %s")
        params.append(log_set)
    if trigger:
        where.append("trigger = %s")
        params.append(trigger)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    return await fetch_all(
        f"SELECT id, thread_id, log_set, question, trigger, status, result, approval, error, created_at "
        f"FROM investigations {clause} ORDER BY created_at DESC LIMIT %s", (*params, limit))


@app.get("/investigations/{investigation_id}")
async def get_investigation(investigation_id: str):
    row = await fetch_one("SELECT * FROM investigations WHERE id = %s", (investigation_id,))
    if row is None:
        raise HTTPException(404, "Unknown investigation.")
    return row


@app.get("/anomalies")
async def list_anomalies(log_set: str | None = None, limit: int = Query(50, le=200)):
    if log_set:
        return await fetch_all("SELECT * FROM anomalies WHERE log_set = %s ORDER BY window_start DESC LIMIT %s",
                               (log_set, limit))
    return await fetch_all("SELECT * FROM anomalies ORDER BY created_at DESC LIMIT %s", (limit,))


# ---------- reports ----------

@app.post("/report", status_code=202)
async def create_report(req: ReportRequest):
    inv = await fetch_one("SELECT id, status FROM investigations WHERE id = %s", (req.investigation_id,))
    if inv is None:
        raise HTTPException(404, "Unknown investigation.")
    if inv["status"] in ("running", "failed"):
        raise HTTPException(409, f"Investigation is {inv['status']}; nothing to report yet.")
    report_id = uuid.uuid4().hex[:16]
    await execute("INSERT INTO reports (id, investigation_id, status) VALUES (%s, %s, 'queued')",
                  (report_id, req.investigation_id))
    mode = "rabbitmq"
    try:
        from ingest.rabbit_io import publish_report_job

        await asyncio.to_thread(publish_report_job, report_id, req.investigation_id)
    except Exception as e:  # noqa: BLE001 - no broker (e.g. free hosted demo): generate it in-process
        log.warning("RabbitMQ unavailable (%s); generating report inline", e)
        mode = "inline"
        asyncio.create_task(_inline_report(report_id, req.investigation_id))
    return {"report_id": report_id, "status": "queued", "mode": mode}


async def _inline_report(report_id: str, investigation_id: str) -> None:
    inv = await fetch_one("SELECT * FROM investigations WHERE id = %s", (investigation_id,))
    path = report_path(report_id)
    try:
        await asyncio.to_thread(build_pdf, inv, path)
        await execute("UPDATE reports SET status = 'done', path = %s, updated_at = now() WHERE id = %s",
                      (str(path), report_id))
    except Exception as e:  # noqa: BLE001
        await execute("UPDATE reports SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
                      (str(e)[:500], report_id))


@app.get("/reports/{report_id}")
async def get_report(report_id: str):
    row = await fetch_one("SELECT id, investigation_id, status, attempts, error, created_at, updated_at "
                          "FROM reports WHERE id = %s", (report_id,))
    if row is None:
        raise HTTPException(404, "Unknown report.")
    return row


@app.get("/reports/{report_id}/download")
async def download_report(report_id: str):
    row = await fetch_one("SELECT status, path FROM reports WHERE id = %s", (report_id,))
    if row is None or row["status"] != "done" or not row["path"]:
        raise HTTPException(404, "Report not ready.")
    return FileResponse(row["path"], media_type="application/pdf", filename=f"logsage-report-{report_id}.pdf")


# ---------- stats ----------

@app.get("/stats")
async def stats():
    counts = await fetch_one(
        """SELECT (SELECT count(*) FROM log_sets) AS log_sets, (SELECT count(*) FROM log_events) AS events,
                  (SELECT count(*) FROM investigations) AS investigations,
                  (SELECT count(*) FROM anomalies) AS anomalies,
                  (SELECT count(*) FROM incidents) AS incidents""")
    latency = await fetch_one(
        """SELECT round(avg((steps->-1->>'latency_ms')::numeric)) AS avg_latency_ms,
                  round(avg(((steps->-1->'usage'->>'input_tokens')::numeric
                            + (steps->-1->'usage'->>'output_tokens')::numeric))) AS avg_tokens
           FROM investigations WHERE status <> 'failed' AND steps->-1->>'type' = 'meta'""")
    return {**counts, **(latency or {}), "cache": await cache.cache_stats()}
