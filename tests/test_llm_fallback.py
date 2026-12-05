import pytest

from app.llm import LLMUnavailableError, Provider, ainvoke_with_fallback, is_transient


class FakeRunnable:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


class FakeModel:
    def __init__(self, runnable):
        self.runnable = runnable


def _providers(*runnables):
    return [Provider(f"p{i}", FakeModel(r)) for i, r in enumerate(runnables)]


@pytest.fixture(autouse=True)
def fast_backoff(monkeypatch):
    from tenacity import wait_none

    monkeypatch.setattr("app.llm.RETRY_WAIT", wait_none())


async def test_retries_transient_errors_then_succeeds():
    r = FakeRunnable([RuntimeError("429 rate limit exceeded"), "ok"])
    out, name = await ainvoke_with_fallback(lambda m, n: m.runnable, [], providers=_providers(r))
    assert (out, name, r.calls) == ("ok", "p0", 2)


async def test_falls_back_to_next_provider():
    gemini = FakeRunnable([RuntimeError("quota exhausted")] * 3)
    groq = FakeRunnable(["answer"])
    out, name = await ainvoke_with_fallback(lambda m, n: m.runnable, [], providers=_providers(gemini, groq))
    assert (out, name) == ("answer", "p1")
    assert gemini.calls == 3  # 3 attempts on the first provider before falling back


async def test_non_transient_error_skips_retries():
    bad = FakeRunnable([ValueError("invalid schema")])
    good = FakeRunnable(["fine"])
    out, name = await ainvoke_with_fallback(lambda m, n: m.runnable, [], providers=_providers(bad, good))
    assert bad.calls == 1 and name == "p1"


async def test_all_fail_raises_clear_error():
    with pytest.raises(LLMUnavailableError):
        await ainvoke_with_fallback(lambda m, n: m.runnable, [],
                                    providers=_providers(FakeRunnable([ValueError("x")])))


def test_is_transient():
    assert is_transient(RuntimeError("Error code: 429 - rate_limit_exceeded"))
    assert is_transient(TimeoutError())
    assert not is_transient(ValueError("bad request: invalid argument"))


def test_adapt_messages_rewrites_foreign_tool_calls_for_gemini():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from app.llm import adapt_messages

    gemini_call = AIMessage(content="", tool_calls=[{"name": "search_logs", "args": {"query": "a"}, "id": "g1"}],
                            response_metadata={"model_name": "gemini-2.5-flash"})
    groq_call = AIMessage(content="", tool_calls=[{"name": "run_sql", "args": {"sql": "SELECT 1"}, "id": "q1"}],
                          response_metadata={"model_name": "openai/gpt-oss-120b"})
    history = [HumanMessage(content="why?"), gemini_call, ToolMessage(content="hits", tool_call_id="g1"),
               groq_call, ToolMessage(content="1 row", tool_call_id="q1")]

    out = adapt_messages(history, "gemini")
    assert out[1] is gemini_call and isinstance(out[2], ToolMessage)  # Gemini's own calls are kept as-is
    assert isinstance(out[3], AIMessage) and not out[3].tool_calls and "run_sql" in out[3].content
    assert isinstance(out[4], HumanMessage) and "1 row" in out[4].content
    assert adapt_messages(history, "groq") is history  # other providers get the history unchanged
