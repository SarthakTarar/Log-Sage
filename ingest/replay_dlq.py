"""Reprocess dead-lettered messages after a fix.

    python -m ingest.replay_dlq --list      # show what's in the DLQ (doesn't consume)
    python -m ingest.replay_dlq             # republish every DLQ message to its original topic

Each message goes back to the topic in its `original_topic` header with a `replayed_from_dlq` header,
and the DLQ offsets are committed only after the republish is acknowledged by the broker.
"""

from __future__ import annotations

import argparse
import uuid

from ingest.kafka_io import DLQ, get_producer, headers_dict, make_consumer


def main(list_only: bool, idle_seconds: float = 5.0) -> None:
    group = f"dlq-viewer-{uuid.uuid4().hex[:6]}" if list_only else "dlq-replayer"
    consumer = make_consumer(group, [DLQ])
    producer = get_producer()
    replayed, idle = 0, 0.0
    try:
        while idle < idle_seconds:
            msg = consumer.poll(1.0)
            if msg is None:
                idle += 1
                continue
            if msg.error():
                continue
            idle = 0.0
            h = headers_dict(msg)
            if list_only:
                print(f"offset={msg.offset()} topic={h.get('original_topic')} attempts={h.get('attempts')} "
                      f"error={h.get('error')} value={msg.value()[:120]!r}")
                continue
            keep = {k: v for k, v in h.items() if k not in ("error", "failed_at")}
            keep["replayed_from_dlq"] = "1"
            producer.produce(h.get("original_topic", "raw-logs"), value=msg.value(), key=msg.key(),
                             headers=list(keep.items()))
            producer.flush(10)
            consumer.commit(message=msg, asynchronous=False)
            replayed += 1
    finally:
        consumer.close()
    if not list_only:
        print(f"replayed {replayed} message(s) from {DLQ}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    main(ap.parse_args().list)
