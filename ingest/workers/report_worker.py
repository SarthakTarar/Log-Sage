"""Report worker (RabbitMQ): consumes the durable `reports` queue and writes PDF reports.

* prefetch_count=1: the broker gives this worker one job at a time; the next job goes to whichever worker
  is free (fair dispatch when several workers run).
* Manual ack, sent only after the PDF is saved and the row is updated. If the worker crashes mid-job, the
  unacked message goes back to the queue and another worker picks it up.
* A job that fails 3 times is rejected without requeue, so RabbitMQ dead-letters it to `reports.dlq`.
"""

from __future__ import annotations

import json

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from app.db import init_schema_sync
from app.reports import build_pdf, report_path
from ingest.rabbit_io import REPORTS_QUEUE, connect, declare
from ingest.workers.base import setup_logging

log = setup_logging("report-worker")
MAX_ATTEMPTS = 3


def handle_job(conn: psycopg.Connection, job: dict) -> str:
    conn.execute("UPDATE reports SET status = 'running', attempts = attempts + 1, updated_at = now() WHERE id = %s",
                 (job["report_id"],))
    inv = conn.execute("SELECT * FROM investigations WHERE id = %s", (job["investigation_id"],)).fetchone()
    if inv is None:
        raise LookupError(f"investigation {job['investigation_id']} not found")
    path = build_pdf(inv, report_path(job["report_id"]))
    conn.execute("UPDATE reports SET status = 'done', path = %s, error = NULL, updated_at = now() WHERE id = %s",
                 (str(path), job["report_id"]))
    return str(path)


def main() -> None:
    init_schema_sync()
    db = psycopg.connect(get_settings().database_url, autocommit=True, row_factory=dict_row)
    rmq = connect()
    ch = rmq.channel()
    declare(ch)
    ch.basic_qos(prefetch_count=1)

    def on_message(channel, method, _props, body):
        job = json.loads(body)
        try:
            path = handle_job(db, job)
            channel.basic_ack(delivery_tag=method.delivery_tag)  # ack only after the file is saved
            log.info("report %s -> %s", job["report_id"], path)
        except Exception as e:  # noqa: BLE001
            row = db.execute("SELECT attempts FROM reports WHERE id = %s", (job.get("report_id"),)).fetchone()
            attempts = row["attempts"] if row else MAX_ATTEMPTS
            give_up = attempts >= MAX_ATTEMPTS
            db.execute("UPDATE reports SET status = %s, error = %s, updated_at = now() WHERE id = %s",
                       ("failed" if give_up else "retrying", str(e)[:500], job.get("report_id")))
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=not give_up)
            log.warning("report %s failed (attempt %d): %s%s", job.get("report_id"), attempts, e,
                        " -> dead-lettered" if give_up else " -> requeued")

    ch.basic_consume(queue=REPORTS_QUEUE, on_message_callback=on_message, auto_ack=False)
    log.info("report worker waiting for jobs on '%s'", REPORTS_QUEUE)
    try:
        ch.start_consuming()
    except KeyboardInterrupt:
        ch.stop_consuming()
    finally:
        rmq.close()
        db.close()


if __name__ == "__main__":
    main()
