"""The LogSage investigation graph (LangGraph).

    START -> triage -> plan <-> tools          (loop, capped at MAX_TOOL_CALLS tool calls)
                        |
                        v
                  check_evidence --weak--> plan (with a hint)
                        |
                        v
                      answer --grounding failed--> answer (retry with the errors)
                        |
                        v
                  approval_gate --(suggested action?)--> interrupt() ... human approves/rejects ... -> END

* triage: a fixed first step: hybrid search on the question + classify_error on the top results, so the
  agent knows the failure type before it investigates.
* plan: the LLM (with tools bound) decides the next tool calls, or stops with a summary.
* tools: runs the requested tools, records every log line they returned (the only citable evidence) and
  counts calls against the budget.
* check_evidence: deterministic gate before answering: no evidence / low reranker scores -> back to plan.
* answer: structured output (RCAResult) + grounding check: cited ids must have been retrieved.
* approval_gate: if the answer suggests an operational action, pause with interrupt() until a person
  approves or rejects it (POST /approve resumes the graph with Command(resume=...)).

State is checkpointed in PostgreSQL per thread_id, so follow-up questions in the same thread see the
earlier conversation and evidence ("what happened just before that?").
"""

from __future__ import annotations

import json
import logging
import operator
import re
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from agent import prompts
from agent.grounding import drop_ungrounded, fill_excerpts, grounding_errors
from agent.tools import classify_text, run_tool, search_logs, tool_specs
from app.config import get_settings
from app.db import fetch_all
from app.llm import ainvoke_with_fallback
from app.schemas import ERROR_CATEGORIES, RCAResult

log = logging.getLogger(__name__)

WEAK_RERANK_SCORE = 0.05  # reranker relevance probability; below this the best match is essentially unrelated
MAX_EVIDENCE_LINES = 120
MAX_ANSWER_ATTEMPTS = 2
MAX_NUDGES = 1


def merge_dicts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


def sum_usage(a: dict | None, b: dict | None) -> dict:
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + (v or 0)
    return out


def take_max(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    log_set: str
    question: str
    investigation_id: str
    trigger: str
    context: dict
    tool_calls_used: int
    nudges: int
    retrieved: Annotated[dict[str, str], merge_dicts]
    best_rerank: Annotated[float | None, take_max]
    error_category: str | None
    classifier: str | None
    result: dict | None
    grounded: bool
    grounding_errors: list[str]
    answer_attempts: int
    approval: dict | None
    providers: Annotated[list[str], operator.add]
    usage: Annotated[dict, sum_usage]


def new_question_input(question: str, log_set: str, investigation_id: str, trigger: str = "user") -> dict:
    """Input for one question. Per-question counters reset; messages and retrieved evidence accumulate."""
    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "log_set": log_set,
        "investigation_id": investigation_id,
        "trigger": trigger,
        "tool_calls_used": 0,
        "nudges": 0,
        "answer_attempts": 0,
        "grounding_errors": [],
        "result": None,
        "approval": None,
        "best_rerank": None,
    }


def _emit(event: dict) -> None:
    try:
        get_stream_writer()(event)
    except Exception:  # noqa: BLE001 - outside a streaming run there is no writer
        pass


def _usage(msg: Any) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    return {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
            "llm_calls": 1}


async def _log_set_context(log_set: str) -> dict:
    stats = await fetch_all(
        """SELECT count(*) AS n, min(ts) AS t0, max(ts) AS t1,
                  (SELECT format FROM log_sets WHERE id = %s) AS fmt
           FROM log_events WHERE log_set = %s""", (log_set, log_set))
    top = await fetch_all(
        """SELECT component, count(*) AS n FROM log_events
           WHERE log_set = %s AND level IN ('WARN', 'ERROR', 'FATAL') GROUP BY component ORDER BY n DESC LIMIT 5""",
        (log_set,))
    s = stats[0] if stats else {}
    t0, t1 = s.get("t0"), s.get("t1")
    return {
        "line_count": s.get("n", 0),
        "log_format": s.get("fmt") or "unknown",
        "time_range": f"{t0:%Y-%m-%d %H:%M:%S} to {t1:%Y-%m-%d %H:%M:%S}" if t0 and t1 else "unknown",
        "top_components": ", ".join(f"{r['component']} ({r['n']})" for r in top) or "none",
    }


def _system(state: AgentState) -> SystemMessage:
    s = get_settings()
    ctx = state.get("context") or {}
    return SystemMessage(content=prompts.SYSTEM_PROMPT.format(
        log_set=state["log_set"], line_count=ctx.get("line_count", "?"), log_format=ctx.get("log_format", "?"),
        time_range=ctx.get("time_range", "?"), top_components=ctx.get("top_components", "?"),
        max_tool_calls=s.max_tool_calls, remaining=max(0, s.max_tool_calls - state.get("tool_calls_used", 0))))


# ---------- nodes ----------

async def triage(state: AgentState) -> dict:
    _emit({"type": "step", "node": "triage", "status": "started"})
    context = await _log_set_context(state["log_set"])
    search = await search_logs(state["log_set"], state["question"])
    top_text = "\n".join(list(search.lines.values())[:40])
    category, classifier = await classify_text(top_text) if top_text else ("normal", "none")
    note = prompts.TRIAGE_NOTE.format(category=category, classifier=classifier, search_results=search.content)
    _emit({"type": "tool", "node": "triage", "tool": "search_logs", "args": {"query": state["question"]},
           "summary": f"{len(search.data.get('hits', []))} windows", "data": search.data})
    _emit({"type": "tool", "node": "triage", "tool": "classify_error", "args": {},
           "summary": f"{category} ({classifier})"})
    return {
        "context": context,
        "messages": [HumanMessage(content=note, name="triage")],
        "retrieved": search.lines,
        "best_rerank": search.data.get("top_score"),
        "error_category": category,
        "classifier": classifier,
    }


async def plan(state: AgentState, config) -> dict:
    s = get_settings()
    if state.get("tool_calls_used", 0) >= s.max_tool_calls:
        return {}
    _emit({"type": "step", "node": "plan", "status": "started"})
    messages = [_system(state), *state["messages"]]
    specs = tool_specs()
    ai, provider = await ainvoke_with_fallback(lambda m, _n: m.bind_tools(specs), messages, config=config)
    calls = [{"tool": c["name"], "args": c["args"]} for c in (ai.tool_calls or [])]
    _emit({"type": "plan", "provider": provider, "tool_calls": calls,
           "thought": (ai.content if isinstance(ai.content, str) else "")[:500]})
    return {"messages": [ai], "providers": [provider], "usage": _usage(ai)}


def route_after_plan(state: AgentState) -> str:
    last = state["messages"][-1]
    used = state.get("tool_calls_used", 0)
    if isinstance(last, AIMessage) and last.tool_calls and used < get_settings().max_tool_calls:
        return "tools"
    return "check_evidence"


async def tools(state: AgentState) -> dict:
    s = get_settings()
    last: AIMessage = state["messages"][-1]
    used = state.get("tool_calls_used", 0)
    budget = max(0, s.max_tool_calls - used)
    out_messages, lines, best = [], {}, None
    executed = 0
    for call in last.tool_calls:
        if executed >= budget:
            out_messages.append(ToolMessage(content="Not executed: tool-call budget exhausted. Answer with the "
                                                    "evidence you have.", tool_call_id=call["id"], name=call["name"]))
            continue
        _emit({"type": "tool", "node": "tools", "tool": call["name"], "args": call["args"], "status": "started"})
        res = await run_tool(call["name"], state["log_set"], call["args"] or {})
        executed += 1
        lines.update(res.lines)
        if res.data.get("top_score") is not None:
            best = res.data["top_score"] if best is None else max(best, res.data["top_score"])
        out_messages.append(ToolMessage(content=res.content[:12000], tool_call_id=call["id"], name=call["name"]))
        _emit({"type": "tool", "node": "tools", "tool": call["name"], "args": call["args"], "status": "done",
               "summary": res.content.split("\n", 1)[0][:200], "lines": len(res.lines), "data": res.data})
    return {"messages": out_messages, "retrieved": lines, "tool_calls_used": used + executed, "best_rerank": best}


def route_after_tools(state: AgentState) -> str:
    return "check_evidence" if state.get("tool_calls_used", 0) >= get_settings().max_tool_calls else "plan"


def _weak_reason(state: AgentState) -> str | None:
    if not state.get("retrieved"):
        return "no log lines have been retrieved yet"
    best = state.get("best_rerank")
    if best is not None and best < WEAK_RERANK_SCORE:
        return f"the best search match scored only {best:.2f} with the reranker (unrelated)"
    return None


async def check_evidence(state: AgentState) -> dict:
    s = get_settings()
    remaining = s.max_tool_calls - state.get("tool_calls_used", 0)
    reason = _weak_reason(state)
    weak = reason is not None and remaining > 0 and state.get("nudges", 0) < MAX_NUDGES
    _emit({"type": "step", "node": "check_evidence", "status": "weak" if weak else "ok",
           "reason": reason, "lines": len(state.get("retrieved") or {})})
    if weak:
        return {"nudges": state.get("nudges", 0) + 1,
                "messages": [HumanMessage(content=prompts.WEAK_EVIDENCE_NUDGE.format(reason=reason, remaining=remaining),
                                          name="evidence_check")]}
    return {}


def route_after_check(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and getattr(last, "name", None) == "evidence_check":
        return "plan"
    return "answer"


_LEVEL_RE = re.compile(r"\s(ERROR|FATAL|WARN)\s")


def _evidence_list(retrieved: dict[str, str]) -> str:
    items = list(retrieved.items())
    important = [kv for kv in items if _LEVEL_RE.search(f" {kv[1]} ")]
    rest = [kv for kv in items if not _LEVEL_RE.search(f" {kv[1]} ")]
    chosen = (important + rest)[:MAX_EVIDENCE_LINES]
    chosen_ids = {k for k, _ in chosen}
    ordered = [(k, v) for k, v in items if k in chosen_ids]  # keep retrieval order for readability
    return "\n".join(f"[{k}] {v}" for k, v in ordered)


def _conversation(messages: list[AnyMessage], limit: int = 8) -> list[AnyMessage]:
    """Human/AI text turns only (no tool chatter), so the answer step sees the dialogue, not raw outputs."""
    turns = []
    for m in messages:
        if isinstance(m, ToolMessage):
            continue
        if isinstance(m, AIMessage) and m.tool_calls:
            continue
        if isinstance(m, HumanMessage) and getattr(m, "name", None) in ("triage", "evidence_check"):
            continue
        content = m.content if isinstance(m.content, str) else json.dumps(m.content)
        if not content.strip():
            continue
        turns.append(type(m)(content=content[:2000]))
    return turns[-limit:]


async def answer(state: AgentState, config) -> dict:
    _emit({"type": "step", "node": "answer", "status": "started", "attempt": state.get("answer_attempts", 0) + 1})
    retrieved = state.get("retrieved") or {}
    errors = state.get("grounding_errors") or []
    retry_note = prompts.GROUNDING_RETRY_NOTE.format(errors="\n".join(f"- {e}" for e in errors)) if errors else ""
    prompt = prompts.ANSWER_PROMPT.format(
        question=state["question"], evidence_list=_evidence_list(retrieved) or "(none)",
        categories=", ".join(ERROR_CATEGORIES), category=state.get("error_category") or "unknown",
        retry_note=retry_note)
    messages = [_system(state), *_conversation(state["messages"]), HumanMessage(content=prompt)]

    def build(model, _name):
        return model.with_structured_output(RCAResult, include_raw=True)

    out, provider = await ainvoke_with_fallback(build, messages, config=config)
    parsed: RCAResult | None = out.get("parsed")
    if parsed is None:
        raise ValueError(f"LLM did not return a valid RCAResult: {out.get('parsing_error')}")
    usage = _usage(out.get("raw"))
    attempts = state.get("answer_attempts", 0) + 1
    errs = grounding_errors(parsed, retrieved)
    if errs and attempts < MAX_ANSWER_ATTEMPTS:
        _emit({"type": "grounding", "status": "rejected", "errors": errs, "provider": provider})
        return {"grounding_errors": errs, "answer_attempts": attempts, "providers": [provider], "usage": usage}
    if errs:
        parsed, grounded = drop_ungrounded(parsed, retrieved)
    else:
        parsed, grounded = fill_excerpts(parsed, retrieved), True
    if not parsed.error_category:
        parsed.error_category = state.get("error_category")
    result = parsed.model_dump()
    _emit({"type": "grounding", "status": "ok" if grounded else "ungrounded", "errors": errs, "provider": provider})
    summary = (f"Root cause: {parsed.root_cause} (confidence {parsed.confidence:.2f}; component "
               f"{parsed.affected_component}; evidence {', '.join(e.event_id for e in parsed.evidence)}). "
               + (f"Unproven hypothesis: {parsed.hypothesis} " if parsed.hypothesis else "")
               + f"Fix: {parsed.suggested_fix}")
    return {"result": result, "grounded": grounded, "grounding_errors": errs, "answer_attempts": attempts,
            "messages": [AIMessage(content=summary)], "providers": [provider], "usage": usage}


def route_after_answer(state: AgentState) -> str:
    return "answer" if state.get("result") is None else "approval_gate"


async def approval_gate(state: AgentState) -> dict:
    action = (state.get("result") or {}).get("suggested_action")
    if not action:
        return {}
    # Pauses the run here. The checkpointer saves the state; POST /approve resumes it with the decision.
    decision = interrupt({
        "type": "approval_required",
        "investigation_id": state.get("investigation_id"),
        "action": action.get("action"),
        "risk": action.get("risk"),
    })
    decision = decision if isinstance(decision, dict) else {"approved": bool(decision)}
    return {"approval": {"approved": bool(decision.get("approved")), "comment": decision.get("comment", ""),
                         "action": action.get("action"), "decided_at": datetime.now(UTC).isoformat()}}


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("triage", triage)
    g.add_node("plan", plan)
    g.add_node("tools", tools)
    g.add_node("check_evidence", check_evidence)
    g.add_node("answer", answer)
    g.add_node("approval_gate", approval_gate)
    g.add_edge(START, "triage")
    g.add_edge("triage", "plan")
    g.add_conditional_edges("plan", route_after_plan, {"tools": "tools", "check_evidence": "check_evidence"})
    g.add_conditional_edges("tools", route_after_tools, {"plan": "plan", "check_evidence": "check_evidence"})
    g.add_conditional_edges("check_evidence", route_after_check, {"plan": "plan", "answer": "answer"})
    g.add_conditional_edges("answer", route_after_answer, {"answer": "answer", "approval_gate": "approval_gate"})
    g.add_edge("approval_gate", END)
    return g.compile(checkpointer=checkpointer)
