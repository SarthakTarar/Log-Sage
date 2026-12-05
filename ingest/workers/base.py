"""Shared plumbing for the long-running consumer processes."""

from __future__ import annotations

import logging
import signal
import sys
import time

if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s [{name}] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger(name)


class Shutdown:
    """Flip to stop=True on Ctrl+C / SIGTERM so loops finish their batch, commit and close cleanly."""

    def __init__(self) -> None:
        self.stop = False
        signal.signal(signal.SIGINT, self._handle)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, *_):
        self.stop = True


class Throughput:
    """Logs messages/sec every `every` seconds (used for the 1-vs-3 consumer measurements)."""

    def __init__(self, log: logging.Logger, every: float = 10.0) -> None:
        self.log, self.every = log, every
        self.count, self.total, self.t0 = 0, 0, time.perf_counter()

    def add(self, n: int) -> None:
        self.count += n
        self.total += n
        now = time.perf_counter()
        if now - self.t0 >= self.every:
            self.log.info("throughput: %.0f msg/s (total %d)", self.count / (now - self.t0), self.total)
            self.count, self.t0 = 0, now
