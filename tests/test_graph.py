"""Agent graph tests with the LLM and the tools mocked (no database, no network)."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import agent.graph as graph_mod
from agent.tools import ToolOutput
from app.config import get_settings

LINES = {"hdfs-10": "2008-11-10 08:08:47 WARN dfs.DataNode$DataXceiver: Got exception while serving blk_1",
         "hdfs-11": "2008-11-10 08:08:48 INFO dfs.DataNode$DataXceiver: Served block blk_2"}


def _answer(ids, action=None):
    from app.schemas import RCAResult

    return RCAResult(root_cause="Network resets while DataNodes serve blocks", confidence=0.7,
                     affected_component="dfs.DataNode$DataXceiver", suggested_fix="Check NICs",
                     evidence=[{"event_id": i, "excerpt": "x", "why": "y"} for i in ids],
                     suggested_action=action)


class FakeLLM:
    """Scripted stand-in for ainvoke_with_fallback: plan calls get `plans`, answer calls get `answers`."""

    def __init__(self, plans, answers):
        self.plans, self.answers = list(plans), list(answers)
        self.plan_calls = self.answer_calls = 0

    async def __call__(self, build, messages, config=None, **_):
        kind = build(_Probe(), "fake")
        if kind == "plan":
            self.plan_calls += 1
            return (self.plans.pop(0) if self.plans else AIMessage(content="done")), "fake"
        self.answer_calls += 1
        return {"parsed": self.answers.pop(0), "raw": AIMessage(content=""), "parsing_error": None}, "fake"


class _Probe:
    def bind_tools(self, _specs):
        return "plan"

    def with_structured_output(self, *_a, **_k):
        return "answer"


def _tool_call(i, name="search_logs", args=None):
    return {"id": f"call_{i}", "name": name, "args": args or {"query": f"q{i}"}}


@pytest.fixture
def patched(monkeypatch):
    calls = []

    async def fake_search(log_set, query):
        return ToolOutput(content="[hdfs-10] ...", lines=dict(LINES), data={"hits": [], "top_score": 0.9})

    async def fake_run_tool(name, log_set, args):
        calls.append(name)
        return ToolOutput(content=f"{name} ok", lines={"hdfs-11": LINES["hdfs-11"]}, data={})

    async def fake_classify(text):
        return "network_error", "rules"

    async def fake_context(log_set):
        return {"line_count": 2000, "log_format": "hdfs", "time_range": "x", "top_components": "y"}

    monkeypatch.setattr(graph_mod, "search_logs", fake_search)
    monkeypatch.setattr(graph_mod, "run_tool", fake_run_tool)
    monkeypatch.setattr(graph_mod, "classify_text", fake_classify)
    monkeypatch.setattr(graph_mod, "_log_set_context", fake_context)
    return calls


def _config(thread="t1"):
    return {"configurable": {"thread_id": thread}, "recursion_limit": 60}


async def test_graph_stops_after_max_tool_calls(monkeypatch, patched):
    # The LLM asks for a tool on every turn, forever; the graph must stop at MAX_TOOL_CALLS.
    fake = FakeLLM(plans=[AIMessage(content="", tool_calls=[_tool_call(i)]) for i in range(50)],
                   answers=[_answer(["hdfs-10"])])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    g = graph_mod.build_graph(InMemorySaver())
    out = await g.ainvoke(graph_mod.new_question_input("why?", "hdfs", "inv1"), _config())
    cap = get_settings().max_tool_calls
    assert out["tool_calls_used"] == cap
    assert len(patched) == cap
    assert out["result"]["root_cause"].startswith("Network")


async def test_extra_parallel_calls_beyond_budget_are_not_executed(monkeypatch, patched):
    many = AIMessage(content="", tool_calls=[_tool_call(i) for i in range(8)])
    fake = FakeLLM(plans=[many], answers=[_answer(["hdfs-10"])])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    await graph_mod.build_graph(InMemorySaver()).ainvoke(
        graph_mod.new_question_input("why?", "hdfs", "inv1"), _config())
    assert len(patched) == get_settings().max_tool_calls


async def test_invalid_evidence_is_rejected_then_retried(monkeypatch, patched):
    fake = FakeLLM(plans=[AIMessage(content="found it")],
                   answers=[_answer(["hdfs-999"]), _answer(["hdfs-10"])])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    out = await graph_mod.build_graph(InMemorySaver()).ainvoke(
        graph_mod.new_question_input("why?", "hdfs", "inv1"), _config())
    assert fake.answer_calls == 2
    assert out["grounded"] is True
    assert [e["event_id"] for e in out["result"]["evidence"]] == ["hdfs-10"]
    assert out["result"]["evidence"][0]["excerpt"] == LINES["hdfs-10"]  # real line, not the model's text


async def test_persistent_hallucination_is_marked_ungrounded(monkeypatch, patched):
    fake = FakeLLM(plans=[AIMessage(content="x")], answers=[_answer(["fake-1"]), _answer(["fake-2"])])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    out = await graph_mod.build_graph(InMemorySaver()).ainvoke(
        graph_mod.new_question_input("why?", "hdfs", "inv1"), _config())
    assert out["grounded"] is False and out["result"]["confidence"] <= 0.2


async def test_suggested_action_pauses_for_approval_and_resumes(monkeypatch, patched):
    action = {"action": "Restart the DataNode on 10.251.26.8", "risk": "medium"}
    fake = FakeLLM(plans=[AIMessage(content="x")], answers=[_answer(["hdfs-10"], action)])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    g = graph_mod.build_graph(InMemorySaver())
    out = await g.ainvoke(graph_mod.new_question_input("why?", "hdfs", "inv42"), _config("t9"))
    assert "__interrupt__" in out
    assert out["__interrupt__"][0].value["investigation_id"] == "inv42"
    state = await g.aget_state(_config("t9"))
    assert state.next == ("approval_gate",)
    final = await g.ainvoke(Command(resume={"approved": True, "comment": "go"}), _config("t9"))
    assert final["approval"]["approved"] is True and final["approval"]["comment"] == "go"


async def test_follow_up_keeps_memory(monkeypatch, patched):
    fake = FakeLLM(plans=[AIMessage(content="a"), AIMessage(content="b")],
                   answers=[_answer(["hdfs-10"]), _answer(["hdfs-11"])])
    monkeypatch.setattr(graph_mod, "ainvoke_with_fallback", fake)
    g = graph_mod.build_graph(InMemorySaver())
    await g.ainvoke(graph_mod.new_question_input("why?", "hdfs", "i1"), _config("mem"))
    out = await g.ainvoke(graph_mod.new_question_input("what happened before that?", "hdfs", "i2"), _config("mem"))
    humans = [m.content for m in out["messages"] if m.type == "human" and not getattr(m, "name", None)]
    assert humans == ["why?", "what happened before that?"]
    assert out["tool_calls_used"] == 0  # per-question counter reset
    assert "hdfs-10" in out["retrieved"]  # evidence from the first question is still citable
