"""Redis cache for answers to identical questions on the same log set.

Key = sha256(log_set, current line count of the log set, normalized question). Including the line count
means the cache invalidates itself when new lines are ingested into the log set.

Every hit records how much latency and how many LLM tokens it saved (the latency/tokens the original
investigation took), so GET /stats can report what caching is worth.
Only the first question of a thread is cached: follow-ups depend on the conversation so far.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re

from app.config import get_settings

log = logging.getLogger(__name__)

STATS_KEY = "logsage:cache:stats"
_client = None


def _redis():
    global _client
    s = get_settings()
    if not s.redis_url:
        return None
    if _client is None:
        import redis.asyncio as redis

        _client = redis.from_url(s.redis_url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)
    return _client


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip("?.! ")


def cache_key(log_set: str, line_count: int, question: str) -> str:
    raw = f"{log_set}|{line_count}|{normalize_question(question)}"
    return "logsage:rca:" + hashlib.sha256(raw.encode()).hexdigest()


async def get_cached(key: str) -> dict | None:
    r = _redis()
    if r is None:
        return None
    try:
        raw = await r.get(key)
        if raw is None:
            await r.hincrby(STATS_KEY, "misses", 1)
            return None
        value = json.loads(raw)
        await r.hincrby(STATS_KEY, "hits", 1)
        await r.hincrbyfloat(STATS_KEY, "saved_ms", float(value.get("latency_ms", 0)))
        await r.hincrbyfloat(STATS_KEY, "saved_tokens", float(value.get("tokens", 0)))
        return value
    except Exception as e:  # noqa: BLE001 - cache problems must never fail a request
        log.warning("cache get failed: %s", e)
        return None


async def set_cached(key: str, value: dict) -> None:
    r = _redis()
    if r is None:
        return
    try:
        await r.set(key, json.dumps(value, default=str), ex=get_settings().cache_ttl_seconds)
    except Exception as e:  # noqa: BLE001
        log.warning("cache set failed: %s", e)


async def cache_stats() -> dict:
    r = _redis()
    if r is None:
        return {"enabled": False}
    try:
        raw = await r.hgetall(STATS_KEY)
    except Exception as e:  # noqa: BLE001
        return {"enabled": True, "error": str(e)}
    hits, misses = int(raw.get("hits", 0)), int(raw.get("misses", 0))
    return {
        "enabled": True,
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / (hits + misses), 3) if hits + misses else None,
        "saved_seconds": round(float(raw.get("saved_ms", 0)) / 1000, 1),
        "saved_tokens": int(float(raw.get("saved_tokens", 0))),
    }


async def ping() -> bool:
    r = _redis()
    if r is None:
        return False
    try:
        return bool(await r.ping())
    except Exception:  # noqa: BLE001
        return False
