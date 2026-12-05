"""Parser consumer (group `parsers`): raw-logs -> log_events table + parsed-events topic.

For each batch: parse lines (reusing ingest/parse.py), write them to PostgreSQL idempotently, publish the
parsed rows, and only then commit the Kafka offsets. If the process dies before the commit, the batch is
re-delivered and re-processed; ON CONFLICT DO NOTHING on the deterministic event_id makes that harmless.

Failures are retried 3 times with exponential backoff, then the message goes to raw-logs-dlq with the
error reason. For demos, PARSER_FAIL_PATTERN=<regex> makes matching lines fail on purpose, so the DLQ and
`python -m ingest.replay_dlq` can be shown end to end (unset it = "the fix", then replay).

Run several copies (`docker compose up --scale parser=3`) and Kafka spreads raw-logs' 3 partitions across them.
"""

from __future__ import annotations

import json
import os
import re

import psycopg

from app.config import get_settings
from app.db import init_schema_sync, insert_events_sync, refresh_line_count_sync
from ingest.kafka_io import (
    PARSED_EVENTS,
    RAW_LOGS,
    get_producer,
    make_consumer,
    process_with_retry,
    produce_json,
    send_to_dlq,
)
from ingest.parse import LogEvent, parse_line
from ingest.workers.base import Shutdown, Throughput, setup_logging

log = setup_logging("parser")
FAIL_PATTERN = re.compile(os.environ["PARSER_FAIL_PATTERN"]) if os.environ.get("PARSER_FAIL_PATTERN") else None


def parse_message(value: bytes) -> LogEvent:
    m = json.loads(value)
    if FAIL_PATTERN and FAIL_PATTERN.search(m["raw"]):
        raise ValueError(f"line matches PARSER_FAIL_PATTERN ({FAIL_PATTERN.pattern})")
    return parse_line(m["raw"], m["log_set"], int(m["line_no"]), m.get("format") or "raw")


def main() -> None:
    s = get_settings()
    init_schema_sync()
    consumer = make_consumer("parsers", [RAW_LOGS])
    producer = get_producer()
    conn = psycopg.connect(s.database_url, autocommit=True)
    stop, meter = Shutdown(), Throughput(log)
    log.info("parser started")
    try:
        while not stop.stop:
            msgs = consumer.consume(num_messages=500, timeout=1.0)
            if not msgs:
                continue
            events: list[LogEvent] = []
            ok_msgs = []
            for msg in msgs:
                if msg.error():
                    log.error("consumer error: %s", msg.error())
                    continue
                holder: list[LogEvent] = []
                ok, attempts, err = process_with_retry(
                    lambda m=msg, h=holder: h.append(parse_message(m.value())), base_delay=0.05)
                if ok:
                    events.append(holder[0])
                    ok_msgs.append(msg)
                else:
                    send_to_dlq(msg, err, attempts, producer)
                    log.warning("sent offset %d to DLQ: %s", msg.offset(), err)

            def write(batch=events) -> None:
                with conn.transaction():
                    insert_events_sync(conn, batch)

            if events:
                ok, attempts, err = process_with_retry(write)
                if not ok:  # database still failing after retries: park the batch, keep the stream moving
                    for msg in ok_msgs:
                        send_to_dlq(msg, err, attempts, producer)
                    log.error("DB write failed, %d messages sent to DLQ: %s", len(ok_msgs), err)
                    events = []
            for e in events:
                produce_json(PARSED_EVENTS, e.to_dict(), key=e.log_set, producer=producer)
            producer.flush(30)
            consumer.commit(asynchronous=False)  # only after DB write + publish succeeded
            for log_set in {e.log_set for e in events}:
                refresh_line_count_sync(conn, log_set)
                conn.execute("UPDATE log_sets SET status = 'ready' WHERE id = %s", (log_set,))
            meter.add(len(msgs))
    finally:
        consumer.close()
        conn.close()
        log.info("parser stopped")


if __name__ == "__main__":
    main()
