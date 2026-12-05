"""Langfuse tracing (optional). Enabled when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

Each investigation becomes one trace: every LangGraph node, LLM call (prompt, output, tokens, latency,
model -> estimated cost) and tool call is a span under it. Traces are grouped by session (thread_id), so a
conversation with follow-ups shows up together.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from app.config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def _client():
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key, host=s.langfuse_host)
    except Exception as e:  # noqa: BLE001 - tracing must never break the app
        log.warning("Langfuse disabled: %s", e)
        return None


def tracing_enabled() -> bool:
    return _client() is not None


def trace_config(*, thread_id: str, investigation_id: str, log_set: str, trigger: str) -> dict:
    """LangGraph/LangChain run config with the Langfuse callback attached (if enabled)."""
    config: dict = {
        "configurable": {"thread_id": thread_id},
        "run_name": "investigation",
        "metadata": {
            "investigation_id": investigation_id,
            "log_set": log_set,
            "trigger": trigger,
            "langfuse_session_id": thread_id,
            "langfuse_tags": ["logsage", log_set, trigger],
        },
        "recursion_limit": 40,
    }
    if _client() is not None:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler(public_key=get_settings().langfuse_public_key)]
    return config


def flush() -> None:
    c = _client()
    if c is not None:
        try:
            c.flush()
        except Exception as e:  # noqa: BLE001
            log.warning("Langfuse flush failed: %s", e)
