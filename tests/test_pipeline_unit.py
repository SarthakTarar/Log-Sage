"""Event-pipeline logic without a broker: retries, DLQ routing, idempotent writes, anomaly detection."""

from datetime import UTC, datetime, timedelta

from app.db import INSERT_EVENT_SQL
from ingest.kafka_io import DLQ, process_with_retry, send_to_dlq
from ingest.workers.anomaly import SpikeDetector


def test_retry_counts_and_succeeds_on_last_retry():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 4:
            raise RuntimeError("db down")

    ok, attempts, err = process_with_retry(flaky, max_retries=3, base_delay=0.1, sleep=sleeps.append)
    assert ok and attempts == 4 and err is None
    assert sleeps == [0.1, 0.2, 0.4]  # exponential backoff


def test_retry_gives_up_after_max_retries():
    calls = []

    def always_fails():
        calls.append(1)
        raise ValueError("bad line")

    ok, attempts, err = process_with_retry(always_fails, max_retries=3, base_delay=0, sleep=lambda s: None)
    assert not ok and attempts == 4 and len(calls) == 4 and isinstance(err, ValueError)


class FakeMsg:
    def topic(self):
        return "raw-logs"

    def partition(self):
        return 2

    def offset(self):
        return 41

    def key(self):
        return b"hdfs:dfs.DataNode"

    def value(self):
        return b'{"raw": "x"}'

    def headers(self):
        return None


class FakeProducer:
    def __init__(self):
        self.sent = []

    def produce(self, topic, value=None, key=None, headers=None):
        self.sent.append((topic, value, key, dict(headers)))

    def flush(self, timeout=None):
        return 0


def test_dlq_routing_keeps_payload_and_context():
    p = FakeProducer()
    send_to_dlq(FakeMsg(), ValueError("unparseable"), attempts=4, producer=p)
    topic, value, key, headers = p.sent[0]
    assert topic == DLQ and value == b'{"raw": "x"}' and key == b"hdfs:dfs.DataNode"
    assert headers["original_topic"] == "raw-logs" and headers["original_offset"] == "41"
    assert headers["attempts"] == "4" and "unparseable" in headers["error"]


def test_event_insert_is_idempotent_sql():
    assert "ON CONFLICT (event_id) DO NOTHING" in INSERT_EVENT_SQL


def test_spike_detector_fires_once_per_window_and_ignores_duplicates():
    det = SpikeDetector(threshold=5, window_seconds=60)
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    alerts = []
    for i in range(12):
        ev = {"event_id": f"x-{i}", "log_set": "x", "component": "db", "level": "ERROR",
              "ts": (t0 + timedelta(seconds=i)).isoformat()}
        alerts += det.observe(ev)
        alerts += det.observe(ev)  # at-least-once delivery: duplicates must not inflate the count
    assert len(alerts) == 1
    a = alerts[0]
    assert a["component"] == "db" and a["error_count"] == 6 and len(a["sample_event_ids"]) <= 10
    # INFO lines and other components don't count
    assert det.observe({"event_id": "y-1", "log_set": "x", "component": "web", "level": "INFO",
                        "ts": t0.isoformat()}) == []
