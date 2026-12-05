"""Publish raw log lines to Kafka (`raw-logs`), one message per line, keyed by component.

Keying by component sends all lines of a component to the same partition, and Kafka keeps order within a
partition, so the parser sees each component's lines in order.
"""

from __future__ import annotations

import time

import psycopg

from app.config import get_settings
from app.db import upsert_log_set_sync
from ingest.kafka_io import RAW_LOGS, get_producer, produce_json
from ingest.parse import detect_format, parse_line


def publish_lines(lines: list[str], log_set: str, name: str, source: str = "upload", start_line: int = 1,
                  rate: float | None = None, fmt: str | None = None) -> dict:
    """Send lines to raw-logs. `rate` (lines/sec) throttles sending to simulate live traffic."""
    fmt = fmt or detect_format(lines)
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        upsert_log_set_sync(conn, log_set, name, source, fmt, status="streaming")
    producer = get_producer()
    t0 = time.perf_counter()
    sent = 0
    for i, line in enumerate(lines, start=start_line):
        if not line.strip():
            continue
        component = parse_line(line, log_set, i, fmt).component
        produce_json(RAW_LOGS, {"log_set": log_set, "line_no": i, "raw": line, "format": fmt},
                     key=f"{log_set}:{component}", producer=producer)
        sent += 1
        if rate:
            target = t0 + sent / rate
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    producer.flush(30)
    took = time.perf_counter() - t0
    return {"log_set": log_set, "format": fmt, "sent": sent, "seconds": round(took, 2),
            "lines_per_sec": round(sent / took, 1) if took else None}
