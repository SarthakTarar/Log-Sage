"""Embedding consumer (group `embedders`): parsed-events -> 20-line windows -> embeddings in pgvector.

The parser and this embedder are separate consumer groups reading separate topics, and the anomaly
detector is a third group reading the same parsed-events topic as this one. Each group keeps its own
offsets, so they progress independently: a slow embedder never slows down parsing or anomaly alerts.

Messages only say "window k of log set X has new lines". When a window is complete (20 lines), the
buffer is large, or the stream has been idle for a few seconds, the touched windows are loaded from
log_events (the source of truth written by the parser) and embedded. Chunk ids are deterministic, so
re-embedding a window replaces it.
"""

from __future__ import annotations

import json
import time

import psycopg

from app.config import get_settings
from app.db import init_schema_sync
from app.models import get_embed_model
from ingest.chunking import build_chunk, window_of
from ingest.index import ensure_chunks_table, index_chunks
from ingest.kafka_io import PARSED_EVENTS, make_consumer, process_with_retry, send_to_dlq
from ingest.parse import LogEvent
from ingest.workers.base import Shutdown, Throughput, setup_logging

log = setup_logging("embedder")
IDLE_FLUSH_SECONDS = 3.0
MAX_BUFFERED_MESSAGES = 2000


def load_window(conn: psycopg.Connection, log_set: str, window: int, size: int) -> list[LogEvent]:
    lo, hi = window * size + 1, (window + 1) * size
    rows = conn.execute(
        "SELECT event_id, log_set, line_no, ts, level, component, host, message, template_id, template, raw "
        "FROM log_events WHERE log_set = %s AND line_no BETWEEN %s AND %s ORDER BY line_no",
        (log_set, lo, hi)).fetchall()
    return [LogEvent(*r) for r in rows]


def main() -> None:
    s = get_settings()
    init_schema_sync()
    ensure_chunks_table()
    log.info("loading embedding model...")
    get_embed_model().get_text_embedding("warm-up")  # load before consuming, so the first flush is fast
    consumer = make_consumer("embedders", [PARSED_EVENTS])
    conn = psycopg.connect(s.database_url, autocommit=True)
    stop, meter = Shutdown(), Throughput(log)
    pending: dict[tuple[str, int], set[str]] = {}  # window -> event ids seen
    pending_msgs = []
    last_msg_at = time.monotonic()
    log.info("embedder started")

    def flush(keys: list[tuple[str, int]]) -> None:
        chunks = []
        for log_set, window in keys:
            events = load_window(conn, log_set, window, s.chunk_size_lines)
            if events:
                chunks.append(build_chunk(log_set, window, events))
        if chunks:
            index_chunks(chunks)
            log.info("embedded %d window(s): %s", len(chunks), ", ".join(c.chunk_id for c in chunks[:5]))

    try:
        while not stop.stop:
            msgs = consumer.consume(num_messages=500, timeout=1.0)
            for msg in msgs:
                if msg.error():
                    continue
                ev = json.loads(msg.value())
                key = (ev["log_set"], window_of(int(ev["line_no"]), s.chunk_size_lines))
                pending.setdefault(key, set()).add(ev["event_id"])
                pending_msgs.append(msg)
            if msgs:
                last_msg_at = time.monotonic()
                meter.add(len(msgs))
            idle = time.monotonic() - last_msg_at > IDLE_FLUSH_SECONDS
            full = any(len(ids) >= s.chunk_size_lines for ids in pending.values())
            if not pending or not (idle or full or len(pending_msgs) >= MAX_BUFFERED_MESSAGES):
                continue
            keys = list(pending)
            ok, attempts, err = process_with_retry(lambda k=keys: flush(k))
            if not ok:
                for msg in pending_msgs:
                    send_to_dlq(msg, err, attempts)
                log.error("embedding failed; %d messages sent to DLQ: %s", len(pending_msgs), err)
            consumer.commit(asynchronous=False)  # every buffered window is written (or parked in the DLQ)
            pending.clear()
            pending_msgs.clear()
    finally:
        consumer.close()
        conn.close()
        log.info("embedder stopped")


if __name__ == "__main__":
    main()
