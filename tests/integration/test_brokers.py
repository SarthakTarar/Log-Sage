"""Integration tests against real Kafka and RabbitMQ, started in Docker by testcontainers.

    pytest -m integration tests/integration/test_brokers.py

Works locally (Docker Desktop) and on GitHub Actions' free ubuntu runners.
"""

import json
import time
import uuid

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def kafka_bootstrap():
    from testcontainers.kafka import KafkaContainer

    with KafkaContainer("confluentinc/cp-kafka:7.6.1").with_kraft() as kafka:
        yield kafka.get_bootstrap_server()


@pytest.fixture(scope="module")
def rabbit_url():
    from testcontainers.rabbitmq import RabbitMqContainer

    with RabbitMqContainer("rabbitmq:3.13-management") as rmq:
        params = rmq.get_connection_params()
        yield f"amqp://guest:guest@{params.host}:{params.port}/%2F"


def _settings(monkeypatch, **env):
    from app import config

    for k, v in env.items():
        monkeypatch.setenv(k, v)
    config.get_settings.cache_clear()
    import ingest.kafka_io as kio

    kio._producer = None


def _drain(consumer, n, timeout=30):
    out, deadline = [], time.time() + timeout
    while len(out) < n and time.time() < deadline:
        msg = consumer.poll(1.0)
        if msg is not None and not msg.error():
            out.append(msg)
    return out


def test_topics_dlq_and_at_least_once(monkeypatch, kafka_bootstrap):
    _settings(monkeypatch, KAFKA_BOOTSTRAP_SERVERS=kafka_bootstrap)
    from ingest import kafka_io as kio

    assert set(kio.create_topics()) == set(kio.TOPICS)
    assert set(kio.create_topics().values()) == {"exists"}  # idempotent

    for i in range(3):
        kio.produce_json(kio.RAW_LOGS, {"log_set": "t", "line_no": i + 1, "raw": f"line {i}"}, key="t:comp")
    kio.get_producer().flush(10)

    group = f"g-{uuid.uuid4().hex[:6]}"
    c1 = kio.make_consumer(group, [kio.RAW_LOGS])
    msgs = _drain(c1, 3)
    assert [json.loads(m.value())["line_no"] for m in msgs] == [1, 2, 3]  # same key -> same partition -> ordered

    # message 2 "fails" after retries -> DLQ with context
    ok, attempts, err = kio.process_with_retry(lambda: (_ for _ in ()).throw(ValueError("bad line")),
                                               max_retries=3, base_delay=0, sleep=lambda s: None)
    assert not ok and attempts == 4
    kio.send_to_dlq(msgs[1], err, attempts)

    # commit only the first message, then "crash": a new consumer in the group gets messages 2 and 3 again
    c1.commit(message=msgs[0], asynchronous=False)
    c1.close()
    c2 = kio.make_consumer(group, [kio.RAW_LOGS])
    again = _drain(c2, 2)
    c2.close()
    assert [json.loads(m.value())["line_no"] for m in again] == [2, 3]

    dlq = kio.make_consumer(f"d-{uuid.uuid4().hex[:6]}", [kio.DLQ])
    parked = _drain(dlq, 1)
    dlq.close()
    h = kio.headers_dict(parked[0])
    assert h["original_topic"] == kio.RAW_LOGS and h["attempts"] == "4" and "bad line" in h["error"]


def test_rabbitmq_ack_requeue_and_dead_letter(monkeypatch, rabbit_url):
    _settings(monkeypatch, RABBITMQ_URL=rabbit_url)
    from ingest import rabbit_io

    rabbit_io.publish_report_job("r1", "inv1")
    conn = rabbit_io.connect()
    ch = conn.channel()
    rabbit_io.declare(ch)

    # a worker takes the job but dies before acking -> the job goes back to the queue
    method, _props, body = ch.basic_get(rabbit_io.REPORTS_QUEUE, auto_ack=False)
    assert json.loads(body)["report_id"] == "r1" and not method.redelivered
    conn.close()

    conn = rabbit_io.connect()
    ch = conn.channel()
    method, _props, body = ch.basic_get(rabbit_io.REPORTS_QUEUE, auto_ack=False)
    assert method is not None and method.redelivered  # redelivered to the next worker

    # final failure: reject without requeue -> dead-lettered to reports.dlq
    ch.basic_nack(method.delivery_tag, requeue=False)
    time.sleep(0.5)
    method, _props, body = ch.basic_get(rabbit_io.REPORTS_DLQ, auto_ack=True)
    assert method is not None and json.loads(body)["report_id"] == "r1"
    conn.close()
