"""Grounding check: an answer may only cite log lines the agent actually retrieved.

LLMs sometimes invent plausible-looking evidence ("hdfs-1234: DataNode crashed"). Every evidence item's
event_id must be in the set of ids returned by a tool during this investigation; otherwise the answer
is rejected and the model is asked to try again with real ids.
"""

from __future__ import annotations

from app.schemas import RCAResult


def grounding_errors(result: RCAResult, retrieved: dict[str, str]) -> list[str]:
    errors = []
    if not result.evidence:
        errors.append("The answer cites no evidence.")
    for ev in result.evidence:
        if ev.event_id not in retrieved:
            errors.append(f"Evidence id '{ev.event_id}' was never retrieved by a tool.")
    return errors


def drop_ungrounded(result: RCAResult, retrieved: dict[str, str]) -> tuple[RCAResult, bool]:
    """Last resort after retries: keep only valid evidence, fill excerpts from the real lines.

    Returns (result, grounded). If nothing valid remains, confidence is capped at 0.2.
    """
    valid = [ev for ev in result.evidence if ev.event_id in retrieved]
    for ev in valid:
        ev.excerpt = retrieved[ev.event_id]
    data = result.model_dump()
    data["evidence"] = [ev.model_dump() for ev in valid]
    if not valid:
        data["evidence"] = []
        data["confidence"] = min(result.confidence, 0.2)
        return RCAResult.model_construct(**{**data, "evidence": []}), False
    return RCAResult(**data), True


def fill_excerpts(result: RCAResult, retrieved: dict[str, str]) -> RCAResult:
    """Replace model-written excerpts with the exact retrieved line text (models paraphrase)."""
    for ev in result.evidence:
        if ev.event_id in retrieved:
            ev.excerpt = retrieved[ev.event_id]
    return result
