"""LogSage evals: retrieval and answers are measured separately.

    python -m evals.run_evals retrieval                 # recall@5, precision@5, hit@5, MRR - with and without reranker
    python -m evals.run_evals answers --limit 10        # agent answers: Ragas faithfulness + answer correctness, etc.
    python -m evals.run_evals rescore                   # re-judge saved answers only (no agent runs)
    python -m evals.run_evals gate --limit 10           # CI: both, then fail (exit 1) if below evals/thresholds.json

Retrieval (no LLM needed), per golden question, over the top 5 chunks:
  * recall@5     share of the golden evidence lines whose window is in the top 5
  * precision@5  share of the top 5 chunks that contain at least one relevant line (golden relevant_regex)
  * hit@5        1 if any top-5 chunk is relevant
  * MRR          1 / rank of the first relevant chunk
Answers (runs the full agent, so it uses LLM quota - keep --limit small in CI):
  * faithfulness        Ragas: share of the answer's claims supported by the retrieved log lines (judge LLM)
  * answer_correctness  Ragas: agreement with the reference root cause (judge LLM + embeddings)
  * evidence_hit        deterministic: the answer cites at least one relevant line
  * category_accuracy   deterministic: error_category == golden category
  * grounded_rate       deterministic: all cited ids were really retrieved
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from datetime import UTC, datetime

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from app.config import ROOT, get_settings  # noqa: E402
from ingest.chunking import window_of  # noqa: E402

GOLDEN = ROOT / "evals" / "golden.jsonl"
THRESHOLDS = ROOT / "evals" / "thresholds.json"
RESULTS = ROOT / "evals" / "results"


def load_golden(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit and limit < len(rows):
        step = len(rows) / limit  # spread the subset across all systems, deterministically
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def _line_no(event_id: str) -> int:
    return int(event_id.rsplit("-", 1)[1])


# ---------------- retrieval ----------------

def retrieval_metrics(q: dict, hits) -> dict:
    size = get_settings().chunk_size_lines
    gold_windows = {f"{q['log_set']}:w{window_of(_line_no(e), size)}" for e in q["evidence_event_ids"]}
    top = hits[:5]
    rel_re = re.compile(q["relevant_regex"])
    relevant = [bool(rel_re.search(h.text)) for h in top]
    recall = sum(1 for e in q["evidence_event_ids"]
                 if f"{q['log_set']}:w{window_of(_line_no(e), size)}" in {h.chunk_id for h in top}) / len(q["evidence_event_ids"])
    first = next((i for i, r in enumerate(relevant, 1) if r), None)
    return {"recall@5": recall, "precision@5": sum(relevant) / 5, "hit@5": 1.0 if first else 0.0,
            "mrr": 1.0 / first if first else 0.0, "gold_windows": sorted(gold_windows),
            "top5": [h.chunk_id for h in top]}


async def run_retrieval(rows: list[dict], rerankers: tuple[bool, ...] = (False, True)) -> dict:
    from app.retrieval import hybrid_search

    out: dict = {"n": len(rows), "variants": {}}
    for use_rr in rerankers:
        name = "hybrid+reranker" if use_rr else "hybrid (RRF only)"
        per_q, t0 = [], time.perf_counter()
        for q in rows:
            res = await hybrid_search(q["question"], q["log_set"], top_k=5, use_reranker=use_rr)
            per_q.append({"id": q["id"], **retrieval_metrics(q, res.hits)})
        agg = {m: round(statistics.mean(r[m] for r in per_q), 4) for m in ("recall@5", "precision@5", "hit@5", "mrr")}
        agg["avg_ms"] = round((time.perf_counter() - t0) * 1000 / len(rows))
        out["variants"][name] = {"metrics": agg, "per_question": per_q}
        print(f"{name:20} " + "  ".join(f"{k}={v}" for k, v in agg.items()))
    return out


# ---------------- answers ----------------

def make_judge():
    """Ragas judge LLM + embeddings on the free tiers. None if no key.

    EVAL_JUDGE=auto picks Groq when its key is set: the agent prefers Gemini, so judging with Groq keeps the two
    free quotas separate and avoids a model grading its own answers.
    """
    s = get_settings()
    choice = s.eval_judge
    if choice == "auto":
        choice = "groq" if s.groq_api_key else "gemini"
    try:
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import llm_factory

        if choice == "groq" and s.groq_api_key:
            # Ragas' instructor adapter wants an OpenAI client; Groq serves the same API.
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=s.groq_api_key, base_url="https://api.groq.com/openai/v1")
            # gpt-oss is a reasoning model: its hidden reasoning counts against max_tokens, and Ragas' default of
            # 1024 truncates the verdicts (scores then jump around run to run). 2048 still fits Groq's free
            # 8k tokens/minute next to the prompt (see JUDGE_CONTEXT_CHARS).
            llm = llm_factory(s.groq_model, provider="openai", client=client, max_tokens=2048, temperature=0.0)
            used = "groq"
        elif s.google_api_key:
            from google import genai

            llm = llm_factory(s.gemini_model, provider="google", client=genai.Client(api_key=s.google_api_key))
            used = "gemini"
        else:
            return None, None
        print(f"judge: {used} ({s.groq_model if used == 'groq' else s.gemini_model})", flush=True)
        class SharedEmbeddings(HuggingFaceEmbeddings):
            """Reuse the SentenceTransformer the retriever already loaded instead of loading a second copy."""

            def _setup_local_model(self):
                from app.models import get_embed_model

                self.model_instance = get_embed_model()._model

        return llm, SharedEmbeddings(model=s.embed_model)
    except Exception as e:  # noqa: BLE001
        print(f"judge unavailable: {e}")
        return None, None


# Groq's free tier allows 8,000 tokens per minute per model, and a request's prompt + max_tokens must fit in
# that on its own. ~10k characters of log lines is ~3k tokens, which leaves room for the prompt and the answer.
JUDGE_CONTEXT_CHARS = 10_000
JUDGE_ATTEMPTS = 4
_RETRY_AFTER = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s", re.I)


def judge_contexts(contexts: list[str], budget: int = JUDGE_CONTEXT_CHARS) -> list[str]:
    """The first lines of `contexts` (cited evidence comes first) that fit in `budget` characters."""
    out, used = [], 0
    for c in contexts:
        if used + len(c) > budget and out:
            break
        out.append(c)
        used += len(c)
    return out


MAX_JUDGE_WAIT_S = 120  # a per-minute limit clears within this; a daily limit ("try again in 20m") does not


def retry_delay(exc: BaseException, attempt: int) -> float | None:
    """Wait as long as the provider asks ("try again in 41.7s"), else back off 20s, 40s, 60s.

    None = don't retry: the request can never fit (413 too large) or the provider wants longer than
    MAX_JUDGE_WAIT_S (daily quota used up), so the metric is recorded as missing instead of stalling CI.
    """
    text = str(exc)
    if "413" in text or "Request too large" in text:
        return None
    m = _RETRY_AFTER.search(text)
    if m:
        wait = int(m.group(1) or 0) * 60 + float(m.group(2)) + 1
        return wait if wait <= MAX_JUDGE_WAIT_S else None
    return 20.0 * (attempt + 1)


async def ragas_scores(judge, emb, question: str, answer: str, contexts: list[str], reference: str) -> dict:
    from ragas.metrics.collections import AnswerCorrectness, Faithfulness

    ctx = judge_contexts(contexts)
    out = {}
    for name, coro in (
        ("faithfulness", lambda: Faithfulness(llm=judge).ascore(user_input=question, response=answer,
                                                                 retrieved_contexts=ctx)),
        ("answer_correctness", lambda: AnswerCorrectness(llm=judge, embeddings=emb).ascore(
            user_input=question, response=answer, reference=reference)),
    ):
        for attempt in range(JUDGE_ATTEMPTS):  # free-tier judges rate-limit; wait and retry
            try:
                out[name] = round(float((await coro()).value), 4)
                break
            except Exception as e:  # noqa: BLE001
                delay = retry_delay(e, attempt)
                if delay is None or attempt == JUDGE_ATTEMPTS - 1:
                    print(f"  ragas {name} failed: {str(e)[:300]}", flush=True)
                    out[name] = None
                    break
                await asyncio.sleep(delay)
    return out


async def run_answers(rows: list[dict]) -> dict:
    from agent.graph import _evidence_list
    from app import service
    from app.tracing import trace_config

    judge, emb = make_judge()
    per_q = []
    for q in rows:
        t0 = time.perf_counter()
        final = await service.run_to_completion(log_set=q["log_set"], question=q["question"], use_cache=False,
                                                trigger="eval")
        if final.get("type") != "result" or not final.get("result"):
            per_q.append({"id": q["id"], "error": final.get("message", "no result")})
            print(f"  {q['id']}: ERROR {final.get('message', '')[:150]}")
            continue
        r = final["result"]
        graph = await service.get_graph()
        state = await graph.aget_state(trace_config(thread_id=final["thread_id"], investigation_id="eval",
                                                    log_set=q["log_set"], trigger="eval"))
        retrieved: dict = state.values.get("retrieved") or {}
        rel_re = re.compile(q["relevant_regex"])
        cited = [e["excerpt"] for e in r["evidence"]]
        # Faithfulness judges the factual claim (the root cause), not the advice in suggested_fix, against the
        # evidence list the answer step was shown - cited lines first, so they survive the judge's size budget.
        answer = r["root_cause"]
        cited_ids = {f"[{e['event_id']}]" for e in r["evidence"]}
        shown = _evidence_list(retrieved).splitlines()
        contexts = ([c for c in shown if c.split(" ", 1)[0] in cited_ids]
                    + [c for c in shown if c.split(" ", 1)[0] not in cited_ids])
        row = {
            "id": q["id"],
            "evidence_hit": 1.0 if any(rel_re.search(c) for c in cited) else 0.0,
            "category_accuracy": 1.0 if r.get("error_category") == q["category"] else 0.0,
            "grounded_rate": 1.0 if final.get("grounded") else 0.0,
            "confidence": r.get("confidence"),
            "latency_s": round(time.perf_counter() - t0, 1),
            "providers": final.get("providers"),
            "root_cause": r["root_cause"],
            "question": q["question"],
            "reference": q["reference"],
            "contexts": contexts,
        }
        if judge is not None:
            row |= await ragas_scores(judge, emb, q["question"], answer, contexts, q["reference"])
        per_q.append(row)
        save("answers.partial", {"n": len(rows), "done": len(per_q), "per_question": per_q})  # survive a crash
        print(f"  {q['id']}: " + "  ".join(f"{k}={row.get(k)}" for k in
                                           ("faithfulness", "answer_correctness", "evidence_hit", "category_accuracy")),
              flush=True)
    await service.close_graph()
    (RESULTS / "answers.partial.json").unlink(missing_ok=True)
    return {"n": len(rows), "judge": bool(judge), "metrics": aggregate(per_q), "per_question": per_q}


def aggregate(per_q: list[dict]) -> dict:
    metrics = {}
    for m in ("faithfulness", "answer_correctness", "evidence_hit", "category_accuracy", "grounded_rate", "latency_s"):
        vals = [r[m] for r in per_q if r.get(m) is not None]
        metrics[m] = round(statistics.mean(vals), 4) if vals else None
    metrics["errors"] = sum(1 for r in per_q if "error" in r)
    print("answers: " + "  ".join(f"{k}={v}" for k, v in metrics.items()))
    return metrics


async def rescore() -> dict:
    """Re-run only the Ragas judge on the answers saved in evals/results/answers.json (no agent runs)."""
    report = json.loads((RESULTS / "answers.json").read_text())
    judge, emb = make_judge()
    if judge is None:
        raise SystemExit("rescore needs GOOGLE_API_KEY or GROQ_API_KEY")
    for row in report["per_question"]:
        if "contexts" not in row:
            raise SystemExit("answers.json predates saved contexts; run `answers` again")
        row |= await ragas_scores(judge, emb, row["question"], row["root_cause"], row["contexts"], row["reference"])
        print(f"  {row['id']}: faithfulness={row['faithfulness']}  answer_correctness={row['answer_correctness']}",
              flush=True)
    report["metrics"] = aggregate(report["per_question"])
    return report


# ---------------- gate ----------------

def check_gate(report: dict, answers: bool = True) -> list[str]:
    th = json.loads(THRESHOLDS.read_text())
    failures = []
    rr = report.get("retrieval", {}).get("variants", {}).get("hybrid+reranker", {}).get("metrics", {})
    for metric, minimum in th.get("retrieval", {}).items():
        v = rr.get(metric)
        if v is None or v < minimum:
            failures.append(f"retrieval {metric}={v} < {minimum}")
    am = report.get("answers", {}).get("metrics", {})
    for metric, minimum in (th.get("answers", {}) if answers else {}).items():
        v = am.get(metric)
        if v is None or v < minimum:
            failures.append(f"answers {metric}={v} < {minimum}")
    return failures


def save(kind: str, report: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    report["when"] = datetime.now(UTC).isoformat(timespec="seconds")
    (RESULTS / f"{kind}.json").write_text(json.dumps(report, indent=2, default=str))


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["retrieval", "answers", "rescore", "gate"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retrieval-only", action="store_true", help="gate on retrieval metrics only (no LLM)")
    a = ap.parse_args()
    rows = load_golden(a.limit)
    if a.mode == "retrieval":
        save("retrieval", await run_retrieval(rows))
        return 0
    if a.mode == "answers":
        save("answers", await run_answers(rows))
        return 0
    if a.mode == "rescore":
        save("answers", await rescore())
        return 0
    report = {"retrieval": await run_retrieval(rows, rerankers=(True,))}
    if not a.retrieval_only:
        report["answers"] = await run_answers(rows)
    save("gate", report)
    failures = check_gate(report, answers=not a.retrieval_only)
    if failures:
        print("EVAL GATE FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("eval gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
