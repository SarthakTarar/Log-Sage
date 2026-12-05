"""Kafka helpers: topics, producer, consumers, retries and the dead-letter queue.

Topics
  raw-logs        (3 partitions) one message per raw line, keyed by component -> lines of a component stay in order
  parsed-events   (3 partitions) parsed rows, keyed by log set -> one consumer sees a whole log set (windows, rates)
  anomalies       (1 partition)  error-spike alerts for the agent worker
  raw-logs-dlq    (1 partition)  messages that failed after retries, with the error and original topic in headers

Delivery semantics: at-least-once. Consumers commit offsets only after their side effects succeed, so a
crash means a message is processed again, and every side effect is idempotent (deterministic event ids +
ON CONFLICT DO NOTHING, deterministic chunk ids, de-duplicated anomaly windows).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from confluent_kafka import Consumer, KafkaException, Message, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from app.config import get_settings

log = logging.getLogger(__name__)

RAW_LOGS = "raw-logs"
PARSED_EVENTS = "parsed-events"
ANOMALIES = "anomalies"
DLQ = "raw-logs-dlq"

TOPICS = {RAW_LOGS: 3, PARSED_EVENTS: 3, ANOMALIES: 1, DLQ: 1}

_producer: Producer | None = None


def admin() -> AdminClient:
    return AdminClient({"bootstrap.servers": get_settings().kafka_bootstrap_servers})


def create_topics(timeout: float = 30) -> dict[str, str]:
    a = admin()
    existing = set(a.list_topics(timeout=timeout).topics)
    new = [NewTopic(name, num_partitions=parts, replication_factor=1)
           for name, parts in TOPICS.items() if name not in existing]
    results = {name: "exists" for name in TOPICS if name in existing}
    if new:
        for name, fut in a.create_topics(new).items():
            try:
                fut.result()
                results[name] = "created"
            except KafkaException as e:
                results[name] = f"error: {e}"
    return results


def get_producer() -> Producer:
    global _producer
    if _producer is None:
        _producer = Producer({
            "bootstrap.servers": get_settings().kafka_bootstrap_servers,
            "acks": "all",
            "enable.idempotence": True,  # broker de-duplicates producer retries
            "linger.ms": 20,  # small batching window -> much higher throughput
            "compression.type": "lz4",
            "client.id": "logsage",
        })
    return _producer


def _delivery(err, msg) -> None:
    if err is not None:
        log.error("delivery to %s failed: %s", msg.topic(), err)


def produce_json(topic: str, value: Any, key: str | None = None, headers: dict | None = None,
                 producer: Producer | None = None) -> None:
    p = producer or get_producer()
    payload = json.dumps(value, default=str).encode()
    while True:
        try:
            p.produce(topic, value=payload, key=key.encode() if key else None,
                      headers=[(k, str(v).encode()) for k, v in (headers or {}).items()], on_delivery=_delivery)
            break
        except BufferError:  # local queue full: let the producer send some messages, then retry
            p.poll(0.5)
    p.poll(0)


def make_consumer(group_id: str, topics: list[str], **overrides) -> Consumer:
    conf = {
        "bootstrap.servers": get_settings().kafka_bootstrap_servers,
        "group.id": group_id,
        "enable.auto.commit": False,  # we commit only after the work is done (at-least-once)
        "auto.offset.reset": "earliest",
        "max.poll.interval.ms": 600000,
        "session.timeout.ms": 30000,
        "partition.assignment.strategy": "cooperative-sticky",
    }
    conf.update(overrides)
    c = Consumer(conf, logger=log)
    c.subscribe(topics, on_assign=lambda _c, parts: log.info("assigned %s", [p.partition for p in parts]),
                on_revoke=lambda _c, parts: log.info("revoked %s", [p.partition for p in parts]))
    return c


def headers_dict(msg: Message) -> dict[str, str]:
    return {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in (msg.headers() or [])}


def send_to_dlq(msg: Message, error: BaseException | str, attempts: int, producer: Producer | None = None) -> None:
    """Park a message we couldn't process, with enough context to replay it after a fix."""
    p = producer or get_producer()
    hdrs = headers_dict(msg)
    hdrs.update({
        "original_topic": hdrs.get("original_topic", msg.topic()),
        "original_partition": str(msg.partition()),
        "original_offset": str(msg.offset()),
        "error": f"{type(error).__name__}: {error}"[:500] if isinstance(error, BaseException) else str(error)[:500],
        "attempts": str(attempts),
        "failed_at": str(int(time.time())),
    })
    p.produce(DLQ, value=msg.value(), key=msg.key(), headers=list(hdrs.items()))
    p.flush(10)


def process_with_retry(fn: Callable[[], Any], *, max_retries: int | None = None, base_delay: float = 0.5,
                       sleep: Callable[[float], None] = time.sleep) -> tuple[bool, int, BaseException | None]:
    """Run fn; on failure retry up to max_retries times with exponential backoff.

    Returns (succeeded, attempts, last_error). The caller decides what to do on failure (DLQ).
    """
    max_retries = get_settings().max_retries if max_retries is None else max_retries
    last: BaseException | None = None
    for attempt in range(1, max_retries + 2):
        try:
            fn()
            return True, attempt, None
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt <= max_retries:
                delay = base_delay * (2 ** (attempt - 1))
                log.warning("attempt %d failed (%s); retrying in %.1fs", attempt, e, delay)
                sleep(delay)
    return False, max_retries + 1, last
