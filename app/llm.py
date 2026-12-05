"""LLM access with retries and a provider fallback chain: Gemini -> Groq -> local Ollama.

Every call goes through `ainvoke_with_fallback`, which, for each configured provider in order:
  * retries transient failures (rate limits / 429, timeouts, 5xx) with exponential backoff + jitter,
  * moves on to the next provider when retries are exhausted or the error is not transient,
  * reports which provider answered, so traces and the UI can show it.
Free tiers rate-limit quickly; this turns a rate limit into a slowdown instead of an outage.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.config import get_settings

log = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("429", "rate limit", "rate_limit", "ratelimit", "quota", "resource_exhausted",
                      "resource exhausted", "timeout", "timed out", "503", "502", "500", "unavailable",
                      "overloaded", "connection", "temporarily")


# Backoff between retries of one provider: 1s, 2s, 4s... (+ jitter), capped at 20s. Tests swap it for wait_none().
RETRY_WAIT = wait_exponential_jitter(initial=1, max=20)


class LLMUnavailableError(RuntimeError):
    pass


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(m in text for m in _TRANSIENT_MARKERS)


@dataclass
class Provider:
    name: str
    model: BaseChatModel


def get_providers() -> list[Provider]:
    s = get_settings()
    providers: list[Provider] = []
    if s.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        providers.append(Provider("gemini", ChatGoogleGenerativeAI(
            model=s.gemini_model, google_api_key=s.google_api_key, temperature=0,
            timeout=s.llm_timeout_seconds, max_retries=0)))
    if s.groq_api_key:
        from langchain_groq import ChatGroq

        providers.append(Provider("groq", ChatGroq(
            model=s.groq_model, api_key=s.groq_api_key, temperature=0, timeout=s.llm_timeout_seconds,
            max_retries=0)))
    from langchain_ollama import ChatOllama

    providers.append(Provider("ollama", ChatOllama(
        model=s.ollama_model, base_url=s.ollama_base_url, temperature=0, num_ctx=8192)))
    return providers


def _from_gemini(msg: AIMessage) -> bool:
    meta = msg.response_metadata or {}
    return str(meta.get("model_name") or meta.get("model") or "").startswith("gemini")


def adapt_messages(messages: Any, provider: str) -> Any:
    """Make a conversation that switched providers acceptable to the next one.

    Gemini rejects tool calls in the history that it did not produce itself ("Function call is missing a
    thought_signature"). After a fallback (say Gemini hit its quota and Groq ran the next tool call), those
    foreign tool calls and their results are rewritten as plain text for Gemini. Other providers accept them.
    """
    if provider != "gemini" or not isinstance(messages, list):
        return messages
    foreign: dict[str, str] = {}  # tool_call_id -> tool name, for calls Gemini did not make
    out: list = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls and not _from_gemini(m):
            calls = "; ".join(f"{c['name']}({json.dumps(c['args'], default=str)})" for c in m.tool_calls)
            foreign.update({c["id"]: c["name"] for c in m.tool_calls})
            text = f"{m.content}\n" if isinstance(m.content, str) and m.content else ""
            out.append(AIMessage(content=f"{text}[called tools] {calls}"))
        elif isinstance(m, ToolMessage) and m.tool_call_id in foreign:
            out.append(HumanMessage(content=f"[tool result: {foreign[m.tool_call_id]}]\n{m.content}"))
        else:
            out.append(m)
    return out


async def ainvoke_with_fallback(build: Callable[[BaseChatModel, str], Runnable], messages: Any,
                                config: dict | None = None, providers: list[Provider] | None = None,
                                attempts: int = 3) -> tuple[Any, str]:
    """Run `build(model, provider_name).ainvoke(messages)` on each provider until one succeeds."""
    providers = providers if providers is not None else get_providers()
    last: BaseException | None = None
    for p in providers:
        runnable = build(p.model, p.name)
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=RETRY_WAIT,
                retry=retry_if_exception(is_transient),
                reraise=True,
            ):
                with attempt:
                    if attempt.retry_state.attempt_number > 1:
                        log.warning("retrying %s (attempt %d)", p.name, attempt.retry_state.attempt_number)
                    return await runnable.ainvoke(adapt_messages(messages, p.name), config=config), p.name
        except Exception as e:  # noqa: BLE001 - any provider failure moves us to the next provider
            log.warning("provider %s failed: %s: %s", p.name, type(e).__name__, str(e)[:300])
            last = e
            continue
    raise LLMUnavailableError(
        f"All LLM providers failed ({', '.join(p.name for p in providers)}). Last error: {last}")
