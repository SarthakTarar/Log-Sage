"""PostgreSQL access: schema, connection pools, and the writes shared by the API and the workers.

Two roles connect to the same database:
  * `logsage` (DATABASE_URL) - full access, used by the app and workers.
  * `logsage_reader` (READONLY_DATABASE_URL) - SELECT on log_events only, read-only transactions and a
    5 s statement timeout. The agent's SQL tool uses it, so even a query that slipped past the SQL
    validator could not modify anything.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings
from ingest.parse import LogEvent

log = logging.getLogger(__name__)

if sys.platform == "win32":  # psycopg's async mode cannot use the Proactor loop that Windows defaults to
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

CHUNKS_TABLE = "data_log_chunks"  # created by LlamaIndex PGVectorStore(table_name="log_chunks")

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS log_sets (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'upload',
    format      TEXT,
    line_count  INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'ready',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS log_events (
    event_id     TEXT PRIMARY KEY,
    log_set      TEXT NOT NULL,
    line_no      INTEGER NOT NULL,
    ts           TIMESTAMPTZ,
    level        TEXT NOT NULL,
    component    TEXT NOT NULL,
    host         TEXT,
    message      TEXT NOT NULL,
    template_id  TEXT NOT NULL,
    template     TEXT NOT NULL,
    raw          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS log_events_set_line ON log_events (log_set, line_no);
CREATE INDEX IF NOT EXISTS log_events_set_ts ON log_events (log_set, ts);
CREATE INDEX IF NOT EXISTS log_events_set_component ON log_events (log_set, component, ts);
CREATE INDEX IF NOT EXISTS log_events_set_level ON log_events (log_set, level);

CREATE TABLE IF NOT EXISTS incidents (
    id           SERIAL PRIMARY KEY,
    title        TEXT NOT NULL,
    summary      TEXT NOT NULL,
    root_cause   TEXT NOT NULL,
    resolution   TEXT NOT NULL,
    category     TEXT,
    source       TEXT NOT NULL DEFAULT 'seed',
    embedding    vector(384),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (title)
);
CREATE INDEX IF NOT EXISTS incidents_embedding ON incidents USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS investigations (
    id           TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    log_set      TEXT NOT NULL,
    question     TEXT NOT NULL,
    trigger      TEXT NOT NULL DEFAULT 'user',
    status       TEXT NOT NULL,
    result       JSONB,
    steps        JSONB NOT NULL DEFAULT '[]'::jsonb,
    approval     JSONB,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS investigations_set ON investigations (log_set, created_at DESC);

CREATE TABLE IF NOT EXISTS anomalies (
    id            TEXT PRIMARY KEY,
    log_set       TEXT NOT NULL,
    component     TEXT NOT NULL,
    window_start  TIMESTAMPTZ NOT NULL,
    window_end    TIMESTAMPTZ NOT NULL,
    error_count   INTEGER NOT NULL,
    sample_event_ids TEXT[] NOT NULL DEFAULT '{}',
    investigation_id TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS reports (
    id                TEXT PRIMARY KEY,
    investigation_id  TEXT NOT NULL,
    status            TEXT NOT NULL,
    path              TEXT,
    attempts          INTEGER NOT NULL DEFAULT 0,
    error             TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Applied after LlamaIndex has created the chunks table: our own full-text column + indexes.
# The tsvector indexes both whole tokens (java.io.ioexception) and their parts (java io ioexception),
# so an exact error code and a fragment of it both match.
CHUNKS_SETUP = f"""
ALTER TABLE {CHUNKS_TABLE} ADD COLUMN IF NOT EXISTS fts tsvector
    GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(text, '') || ' ' || regexp_replace(coalesce(text, ''), '[^A-Za-z0-9]+', ' ', 'g'))
    ) STORED;
CREATE INDEX IF NOT EXISTS {CHUNKS_TABLE}_fts ON {CHUNKS_TABLE} USING gin (fts);
CREATE INDEX IF NOT EXISTS {CHUNKS_TABLE}_log_set ON {CHUNKS_TABLE} ((metadata_->>'log_set'));
"""
# (The HNSW vector index on the same table is created by LlamaIndex: see ingest/index.py hnsw_kwargs.)

READER_GRANTS = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'logsage_reader') THEN
        GRANT SELECT ON log_events TO logsage_reader;
    END IF;
END
$$;
"""

SCHEMA_LOCK_ID = 7_412_093  # arbitrary constant shared by every LogSage process

_pool: AsyncConnectionPool | None = None
_ro_pool: AsyncConnectionPool | None = None


def init_schema_sync(url: str | None = None) -> None:
    """Create tables (idempotent). Safe to call from every process at startup."""
    url = url or get_settings().database_url
    with psycopg.connect(url, autocommit=True) as conn:
        # API + several workers start together; an advisory lock makes them run the DDL one at a time
        # (concurrent CREATE/GRANT on the same objects fails with "tuple concurrently updated").
        conn.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_LOCK_ID,))
        try:
            conn.execute(SCHEMA)
            conn.execute(READER_GRANTS)
            exists = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (CHUNKS_TABLE,)).fetchone()[0]
            if exists:
                conn.execute(CHUNKS_SETUP)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_LOCK_ID,))


async def get_pool() -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        _pool = AsyncConnectionPool(get_settings().database_url, min_size=1, max_size=10, open=False,
                                    kwargs={"row_factory": dict_row, "autocommit": True})
        await _pool.open()
    return _pool


async def get_readonly_pool() -> AsyncConnectionPool:
    global _ro_pool
    if _ro_pool is None:
        _ro_pool = AsyncConnectionPool(get_settings().readonly_database_url, min_size=1, max_size=5,
                                       open=False, kwargs={"row_factory": dict_row, "autocommit": False})
        await _ro_pool.open()
    return _ro_pool


async def close_pools() -> None:
    global _pool, _ro_pool
    for p in (_pool, _ro_pool):
        if p is not None:
            await p.close()
    _pool = _ro_pool = None


async def fetch_all(sql: str, params: Sequence[Any] | dict | None = None) -> list[dict]:
    pool = await get_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return await cur.fetchall()


async def fetch_one(sql: str, params: Sequence[Any] | dict | None = None) -> dict | None:
    rows = await fetch_all(sql, params)
    return rows[0] if rows else None


async def execute(sql: str, params: Sequence[Any] | dict | None = None) -> None:
    pool = await get_pool()
    async with pool.connection() as conn:
        await conn.execute(sql, params)


# --- shared writes ----------------------------------------------------------------------------------

INSERT_EVENT_SQL = """
INSERT INTO log_events (event_id, log_set, line_no, ts, level, component, host, message, template_id, template, raw)
VALUES (%(event_id)s, %(log_set)s, %(line_no)s, %(ts)s, %(level)s, %(component)s, %(host)s, %(message)s,
        %(template_id)s, %(template)s, %(raw)s)
ON CONFLICT (event_id) DO NOTHING
"""


def _event_params(e: LogEvent) -> dict:
    return {
        "event_id": e.event_id, "log_set": e.log_set, "line_no": e.line_no, "ts": e.ts, "level": e.level,
        "component": e.component, "host": e.host, "message": e.message, "template_id": e.template_id,
        "template": e.template, "raw": e.raw,
    }


def insert_events_sync(conn: psycopg.Connection, events: Iterable[LogEvent]) -> int:
    """Idempotent bulk insert. Returns the number of rows actually inserted (duplicates are skipped)."""
    params = [_event_params(e) for e in events]
    if not params:
        return 0
    with conn.cursor() as cur:
        cur.executemany(INSERT_EVENT_SQL, params, returning=False)
        inserted = cur.rowcount
    return inserted if inserted is not None and inserted >= 0 else len(params)


def upsert_log_set_sync(conn: psycopg.Connection, log_set: str, name: str, source: str, fmt: str | None,
                        status: str = "ready") -> None:
    conn.execute(
        """INSERT INTO log_sets (id, name, source, format, status) VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, format = EXCLUDED.format, status = EXCLUDED.status""",
        (log_set, name, source, fmt, status))


def refresh_line_count_sync(conn: psycopg.Connection, log_set: str) -> None:
    conn.execute("UPDATE log_sets SET line_count = (SELECT count(*) FROM log_events WHERE log_set = %s) "
                 "WHERE id = %s", (log_set, log_set))


def to_json(value: Any) -> str:
    return json.dumps(value, default=str)
