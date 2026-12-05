"""RabbitMQ helpers for PDF report jobs.

Why a queue here and a stream (Kafka) for logs?
  * A report job must run exactly once by one worker, then disappear: a classic task queue.
    RabbitMQ gives per-message acknowledgements, redelivery of unacked jobs, prefetch limits and
    dead-lettering - exactly what job processing needs.
  * Log lines are read by several independent consumers (parser, embedder, anomaly detector) and should
    be replayable; that's a log/stream, which is what Kafka is.

Topology
  reports       durable queue; failed jobs (after 3 attempts) are dead-lettered to ->
  reports.dlx   exchange -> reports.dlq queue
"""

from __future__ import annotations

import json

import pika

from app.config import get_settings

REPORTS_QUEUE = "reports"
REPORTS_DLX = "reports.dlx"
REPORTS_DLQ = "reports.dlq"


def connect() -> pika.BlockingConnection:
    params = pika.URLParameters(get_settings().rabbitmq_url)
    params.heartbeat = 60
    params.blocked_connection_timeout = 30
    params.socket_timeout = 5
    return pika.BlockingConnection(params)


def declare(channel) -> None:
    channel.exchange_declare(exchange=REPORTS_DLX, exchange_type="fanout", durable=True)
    channel.queue_declare(queue=REPORTS_DLQ, durable=True)
    channel.queue_bind(queue=REPORTS_DLQ, exchange=REPORTS_DLX)
    channel.queue_declare(queue=REPORTS_QUEUE, durable=True,
                          arguments={"x-dead-letter-exchange": REPORTS_DLX})


def publish_report_job(report_id: str, investigation_id: str) -> None:
    conn = connect()
    try:
        ch = conn.channel()
        declare(ch)
        ch.confirm_delivery()  # broker confirms it has stored the message
        ch.basic_publish(
            exchange="", routing_key=REPORTS_QUEUE,
            body=json.dumps({"report_id": report_id, "investigation_id": investigation_id}).encode(),
            properties=pika.BasicProperties(delivery_mode=pika.DeliveryMode.Persistent,
                                            content_type="application/json"),
            mandatory=True)
    finally:
        conn.close()
