"""Anomaly consumer (group `anomaly-detectors`): parsed-events -> error-spike alerts on `anomalies`.

Rule: more than ANOMALY_THRESHOLD (default 20) ERROR/FATAL lines from one component of one log set within
ANOMALY_WINDOW_SECONDS (default 60) of *event time* (the timestamps in the log, not wall-clock time, so
replaying an old log file detects the spikes that happened back then).

parsed-events is keyed by log set, so one consumer sees every line of a log set: the counts per component
are complete even with several detectors running. Duplicated deliveries are ignored (event ids are tracked
per window), and each (log set, component) alerts once per spike: after an alert it stays quiet until
the rate drops back to the threshold or below, so one long brute-force attack is one alert, not twenty.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from datetime import datetime, timedelta

import psycopg

from app.config import get_settings
from app.db import init_schema_sync
from ingest.kafka_io import ANOMALIES, PARSED_EVENTS, get_producer, make_consumer, produce_json
from ingest.workers.base import Shutdown, Throughput, setup_logging

log = setup_logging("anomaly")


class SpikeDetector:
    def __init__(self, threshold: int, window_seconds: int) -> None:
        self.threshold = threshold
        self.window = timedelta(seconds=window_seconds)
        self.recent: dict[tuple[str, str], deque[tuple[datetime, str]]] = defaultdict(deque)
        self.seen: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.in_spike: set[tuple[str, str]] = set()

    def observe(self, ev: dict) -> list[dict]:
        if ev.get("level") not in ("ERROR", "FATAL") or not ev.get("ts"):
            return []
        ts = datetime.fromisoformat(ev["ts"])
        key = (ev["log_set"], ev["component"])
        if ev["event_id"] in self.seen[key]:
            return []
        q, seen = self.recent[key], self.seen[key]
        q.append((ts, ev["event_id"]))
        seen.add(ev["event_id"])
        while q and q[0][0] < ts - self.window:
            _, old = q.popleft()
            seen.discard(old)
        if len(q) <= self.threshold:
            self.in_spike.discard(key)  # rate back to normal: the next spike will alert again
            return []
        if key in self.in_spike:
            return []
        self.in_spike.add(key)
        start, end = q[0][0], ts
        anomaly_id = hashlib.sha1(f"{key[0]}|{key[1]}|{start.isoformat()}".encode()).hexdigest()[:16]
        return [{
            "id": anomaly_id,
            "log_set": key[0],
            "component": key[1],
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "error_count": len(q),
            "sample_event_ids": [eid for _, eid in list(q)[:10]],
        }]


def main() -> None:
    s = get_settings()
    init_schema_sync()
    consumer = make_consumer("anomaly-detectors", [PARSED_EVENTS])
    producer = get_producer()
    conn = psycopg.connect(s.database_url, autocommit=True)
    detector = SpikeDetector(s.anomaly_threshold, s.anomaly_window_seconds)
    stop, meter = Shutdown(), Throughput(log)
    log.info("anomaly detector started (threshold > %d errors / %ds)", s.anomaly_threshold, s.anomaly_window_seconds)
    try:
        while not stop.stop:
            msgs = consumer.consume(num_messages=500, timeout=1.0)
            if not msgs:
                continue
            for msg in msgs:
                if msg.error():
                    continue
                for a in detector.observe(json.loads(msg.value())):
                    inserted = conn.execute(
                        """INSERT INTO anomalies (id, log_set, component, window_start, window_end, error_count,
                                                  sample_event_ids)
                           VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
                        (a["id"], a["log_set"], a["component"], a["window_start"], a["window_end"],
                         a["error_count"], a["sample_event_ids"])).rowcount
                    if inserted:  # a re-delivered batch doesn't re-alert
                        produce_json(ANOMALIES, a, key=a["log_set"], producer=producer)
                        log.info("ANOMALY %s/%s: %d errors %s..%s", a["log_set"], a["component"],
                                 a["error_count"], a["window_start"], a["window_end"])
            producer.flush(10)
            consumer.commit(asynchronous=False)
            meter.add(len(msgs))
    finally:
        consumer.close()
        conn.close()


if __name__ == "__main__":
    main()
