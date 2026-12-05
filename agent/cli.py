"""Ask LogSage a question from the terminal (handy for debugging without the API/frontend).

    python -m agent.cli --log-set hdfs "Why are DataNodes failing to serve blocks?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from app.db import init_schema_sync  # noqa: E402
from app.service import close_graph, investigate  # noqa: E402


async def main(log_set: str, question: str, thread: str | None, no_cache: bool) -> None:
    async for ev in investigate(log_set, question, thread_id=thread, use_cache=not no_cache):
        t = ev.get("type")
        if t == "result":
            print("\n=== RESULT ===")
            print(json.dumps(ev, indent=2, default=str))
        elif t == "tool":
            if ev.get("status") != "started":
                print(f"[tool] {ev['tool']} {json.dumps(ev.get('args'))[:150]} -> {ev.get('summary', '')}")
        elif t == "plan":
            print(f"[plan:{ev['provider']}] calls={ev['tool_calls']} {ev.get('thought', '')[:200]}")
        else:
            print(f"[{t}] {json.dumps({k: v for k, v in ev.items() if k != 'type'}, default=str)[:300]}")
    await close_graph()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--log-set", required=True)
    ap.add_argument("--thread")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    init_schema_sync()
    asyncio.run(main(a.log_set, a.question, a.thread, a.no_cache))
