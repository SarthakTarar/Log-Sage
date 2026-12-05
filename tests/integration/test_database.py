"""Integration tests against PostgreSQL + pgvector.

* Idempotent writes and the read-only role run in a throwaway pgvector container (testcontainers).
* The retrieval test needs the Loghub datasets loaded (`python -m ingest.load`) in the database at
  DATABASE_URL; it's skipped when they aren't there. CI loads them before running it.
"""

import asyncio
import sys

import psycopg
import pytest

from app.config import ROOT, get_settings
from ingest.parse import parse_lines

pytestmark = pytest.mark.integration
HDFS = "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_3886 terminating"


@pytest.fixture(scope="module")
def pg_url():
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg16", username="logsage", password="logsage", dbname="logsage") as pg:
        url = f"postgresql://logsage:logsage@{pg.get_container_host_ip()}:{pg.get_exposed_port(5432)}/logsage"
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute((ROOT / "scripts" / "db" / "init.sql").read_text())
        yield url


def test_event_writes_are_idempotent(pg_url):
    from app.db import init_schema_sync, insert_events_sync

    init_schema_sync(pg_url)
    events = list(parse_lines([HDFS, HDFS], "t"))
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert_events_sync(conn, events)
        insert_events_sync(conn, events)  # a replayed batch
        insert_events_sync(conn, events[:1])
        assert conn.execute("SELECT count(*) FROM log_events WHERE log_set = 't'").fetchone()[0] == 2


def test_reader_role_cannot_write(pg_url):
    from app.db import init_schema_sync

    init_schema_sync(pg_url)
    reader = pg_url.replace("logsage:logsage@", "logsage_reader:logsage_reader@")
    with psycopg.connect(reader) as conn:
        assert conn.execute("SELECT count(*) FROM log_events").fetchone()[0] >= 0
        with pytest.raises(psycopg.Error):
            conn.execute("DELETE FROM log_events")
    with psycopg.connect(reader) as conn, pytest.raises(psycopg.Error):
        conn.execute("SELECT * FROM investigations")


def _loaded() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=3) as conn:
            return conn.execute("SELECT count(*) FROM log_events WHERE log_set = 'hdfs'").fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _loaded(), reason="Loghub datasets not loaded in DATABASE_URL")
def test_known_error_query_returns_right_chunk_in_top5():
    from app.retrieval import hybrid_search

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    async def go():
        from app.db import close_pools

        try:
            # hdfs-78 (line 78 -> window 3) is the first "Got exception while serving" for this block
            res = await hybrid_search("Got exception while serving blk_-2918118818249673980", "hdfs",
                                      use_reranker=False)
            return [h.chunk_id for h in res.hits]
        finally:
            await close_pools()

    assert "hdfs:w3" in asyncio.run(go())
