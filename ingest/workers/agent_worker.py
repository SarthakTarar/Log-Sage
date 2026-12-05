"""Agent worker (group `agent-workers`): anomalies -> automatic investigations.

Each anomaly alert becomes a question for the agent ("Why did <component> log N ERROR/FATAL lines between
<start> and <end>?"). The RCAResult is stored in `investigations` (trigger='anomaly') and linked from the
anomaly row, so the frontend shows it. If the agent suggests an action, the run pauses for approval like
any other investigation; a person approves it from the UI (the paused state is in the shared checkpointer).

Zero-cost guard: at most AUTO_INVESTIGATIONS_PER_LOG_SET automatic runs per log set, so a noisy log can't
burn the free LLM quota. LLM failures are retried 3 times with backoff, then the alert goes to the DLQ.
"""

from __future__ import annotations

import asyncio
import json
import os

from app.db import execute, fetch_one, init_schema_sync
from app.service import run_to_completion
from ingest.kafka_io import ANOMALIES, make_consumer, send_to_dlq
from ingest.workers.base import Shutdown, setup_logging

log = setup_logging("agent-worker")
MAX_AUTO = int(os.environ.get("AUTO_INVESTIGATIONS_PER_LOG_SET", "3"))
RETRIES = 3


def question_for(a: dict) -> str:
    return (f"Why did the component '{a['component']}' log {a['error_count']} ERROR/FATAL lines between "
            f"{a['window_start']} and {a['window_end']}? What is the root cause?")


async def handle(a: dict) -> str:
    row = await fetch_one("SELECT investigation_id FROM anomalies WHERE id = %s", (a["id"],))
    if row and row["investigation_id"]:
        return "already investigated"  # re-delivered message
    done = await fetch_one("SELECT count(*) AS n FROM investigations WHERE log_set = %s AND trigger = 'anomaly'",
                           (a["log_set"],))
    if done and done["n"] >= MAX_AUTO:
        await execute("UPDATE anomalies SET investigation_id = 'skipped:cap' WHERE id = %s", (a["id"],))
        return f"skipped (cap of {MAX_AUTO} automatic investigations per log set)"
    last: Exception | None = None
    for attempt in range(1, RETRIES + 2):
        final = await run_to_completion(log_set=a["log_set"], question=question_for(a), trigger="anomaly",
                                        use_cache=False)
        if final.get("type") == "result":
            await execute("UPDATE anomalies SET investigation_id = %s WHERE id = %s",
                          (final["investigation_id"], a["id"]))
            return f"investigated -> {final['investigation_id']} ({final['status']})"
        last = RuntimeError(final.get("message", "investigation failed"))
        if attempt <= RETRIES:
            await asyncio.sleep(2 ** attempt)
    raise last or RuntimeError("investigation failed")


def main() -> None:
    init_schema_sync()
    consumer = make_consumer("agent-workers", [ANOMALIES], **{"max.poll.interval.ms": 1800000})
    stop = Shutdown()
    loop = asyncio.new_event_loop()
    log.info("agent worker started")
    try:
        while not stop.stop:
            msg = consumer.poll(1.0)
            if msg is None or msg.error():
                continue
            a = json.loads(msg.value())
            try:
                log.info("anomaly %s/%s: %s", a["log_set"], a["component"], loop.run_until_complete(handle(a)))
            except Exception as e:  # noqa: BLE001
                log.error("anomaly %s failed after retries: %s", a["id"], e)
                send_to_dlq(msg, e, RETRIES + 1)
            consumer.commit(message=msg, asynchronous=False)
    finally:
        consumer.close()
        loop.close()


if __name__ == "__main__":
    main()
