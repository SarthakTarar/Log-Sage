"""Measure parser throughput and consumer lag (run it once with 1 parser, once with 3).

    docker compose --profile app up -d --scale parser=1   # then:
    python -m ingest.benchmark --consumers 1
    docker compose --profile app up -d --scale parser=3
    python -m ingest.benchmark --consumers 3

It sends N lines unthrottled to raw-logs, then polls the `parsers` group's committed offsets until the lag
is 0. Throughput = lines / (time until lag hits 0). Results are appended to evals/results/pipeline.json.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime

from confluent_kafka import Consumer, KafkaException, TopicPartition

from app.config import ROOT, get_settings
from ingest.download import DATA_DIR, download
from ingest.kafka_io import RAW_LOGS, TOPICS
from ingest.producer import publish_lines


def group_lag(group: str, topic: str, attempts: int = 10) -> int:
    """Committed-offset lag, retried: right after a rebalance the coordinator answers NOT_COORDINATOR."""
    for i in range(attempts):
        try:
            return _group_lag(group, topic)
        except KafkaException:
            if i == attempts - 1:
                raise
            time.sleep(1)
    return 0


def _group_lag(group: str, topic: str) -> int:
    c = Consumer({"bootstrap.servers": get_settings().kafka_bootstrap_servers, "group.id": group,
                  "enable.auto.commit": False})
    try:
        parts = [TopicPartition(topic, p) for p in range(TOPICS[topic])]
        committed = c.committed(parts, timeout=10)
        lag = 0
        for tp in committed:
            _low, high = c.get_watermark_offsets(tp, timeout=10)
            pos = tp.offset if tp.offset >= 0 else 0
            lag += max(0, high - pos)
        return lag
    finally:
        c.close()


def main(consumers: int, dataset: str, repeat: int) -> dict:
    download([dataset])
    lines = (DATA_DIR / f"{dataset}_2k.log").read_text(encoding="utf-8", errors="replace").splitlines() * repeat
    log_set = f"bench-{consumers}c-{uuid.uuid4().hex[:4]}"
    base_lag = group_lag("parsers", RAW_LOGS)
    t0 = time.perf_counter()
    sent = publish_lines(lines, log_set, f"benchmark {consumers} consumer(s)", source="benchmark")
    max_lag, samples = 0, []
    while True:
        lag = group_lag("parsers", RAW_LOGS) - base_lag
        max_lag = max(max_lag, lag)
        samples.append((round(time.perf_counter() - t0, 2), lag))
        if lag <= 0 and time.perf_counter() - t0 > 1:
            break
        time.sleep(0.5)
    took = time.perf_counter() - t0
    result = {"when": datetime.now(UTC).isoformat(timespec="seconds"), "consumers": consumers, "lines": len(lines),
              "produce_lines_per_sec": sent["lines_per_sec"], "end_to_end_seconds": round(took, 2),
              "parsed_lines_per_sec": round(len(lines) / took, 1), "max_lag": max_lag, "log_set": log_set}
    out = ROOT / "evals" / "results" / "pipeline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(out.read_text()) if out.exists() else []
    history.append(result)
    out.write_text(json.dumps(history, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumers", type=int, required=True, help="how many parser processes are running")
    ap.add_argument("--dataset", default="HDFS")
    ap.add_argument("--repeat", type=int, default=10, help="send the 2k-line file N times")
    a = ap.parse_args()
    print(json.dumps(main(a.consumers, a.dataset, a.repeat), indent=2))
