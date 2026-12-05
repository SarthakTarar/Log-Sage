"""Pydantic models: the structured answer the LLM must produce, and the API request/response bodies."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ERROR_CATEGORIES = [
    "auth_failure",
    "security_alert",
    "network_error",
    "timeout",
    "storage_error",
    "hardware_error",
    "config_error",
    "permission_denied",
    "process_crash",
    "out_of_memory",
    "normal",
]

# Words models use instead of the exact label ("authentication failure", "Network Error", "OOM" ...).
_CATEGORY_HINTS = [
    ("auth", "auth_failure"), ("login", "auth_failure"), ("password", "auth_failure"),
    ("security", "security_alert"), ("intrusion", "security_alert"), ("attack", "security_alert"),
    ("permission", "permission_denied"), ("access denied", "permission_denied"), ("forbidden", "permission_denied"),
    ("timeout", "timeout"), ("timed out", "timeout"), ("expired", "timeout"),
    ("memory", "out_of_memory"), ("oom", "out_of_memory"),
    ("network", "network_error"), ("connection", "network_error"), ("socket", "network_error"),
    ("storage", "storage_error"), ("disk", "storage_error"), ("block", "storage_error"), ("i/o", "storage_error"),
    ("hardware", "hardware_error"), ("ecc", "hardware_error"),
    ("config", "config_error"), ("misconfig", "config_error"),
    ("crash", "process_crash"), ("killed", "process_crash"), ("exit", "process_crash"), ("fatal", "process_crash"),
    ("normal", "normal"), ("none", "normal"),
]


def normalize_category(v) -> str | None:
    """Map a model's category text onto ERROR_CATEGORIES; None when it matches nothing."""
    if v is None:
        return None
    text = str(v).strip().lower()
    label = text.replace("-", "_").replace(" ", "_")
    if label in ERROR_CATEGORIES:
        return label
    return next((cat for hint, cat in _CATEGORY_HINTS if hint in text), None)


class Evidence(BaseModel):
    event_id: str = Field(description="The exact id of a retrieved log line, e.g. 'hdfs-1042'. Copy it verbatim.")
    excerpt: str = Field(description="The log line text (or the relevant part of it).")
    why: str = Field(description="One sentence: what this line shows about the failure.")


class SuggestedAction(BaseModel):
    action: str = Field(description="A concrete operational action, e.g. 'Restart the DataNode on 10.251.73.220'.")
    risk: Literal["low", "medium", "high"] = Field(description="Operational risk of performing the action.")


class RCAResult(BaseModel):
    """Root-cause analysis of a failure, grounded in retrieved log lines."""

    root_cause: str = Field(description="What the cited log lines show went wrong, in 1-3 sentences. Only facts "
                                        "the lines support; no guessed reasons.")
    hypothesis: str | None = Field(
        default=None,
        description="Optional: the likely deeper reason the logs do not prove (e.g. 'probably a client timeout'), "
                    "in one sentence. Leave empty when the lines already show the reason.")
    confidence: float = Field(ge=0.0, le=1.0, description="0-1. Lower it when evidence is thin or indirect.")
    evidence: list[Evidence] = Field(min_length=1, description="Log lines that support the root cause (1-8).")
    affected_component: str = Field(description="The component/host/service where the failure originates.")
    suggested_fix: str = Field(description="What an engineer should do to fix or prevent it.")
    error_category: str | None = Field(default=None, description=f"One of: {', '.join(ERROR_CATEGORIES)}.")
    suggested_action: SuggestedAction | None = Field(
        default=None,
        description="Only if an operational action (restart, block IP, failover...) would help; it needs human approval.")

    @field_validator("error_category", mode="before")
    @classmethod
    def _category(cls, v):
        return normalize_category(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.5
        if v > 1.0 and v <= 100.0:  # some models answer 85 instead of 0.85
            v = v / 100.0
        return max(0.0, min(1.0, v))


# --- API bodies -------------------------------------------------------------------------------------

class InvestigateRequest(BaseModel):
    log_set: str
    question: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = Field(default=None, description="Pass the thread_id from a previous answer to ask a follow-up.")
    use_cache: bool = True


class ApproveRequest(BaseModel):
    investigation_id: str
    approved: bool
    comment: str = ""


class ReportRequest(BaseModel):
    investigation_id: str


class IngestResponse(BaseModel):
    log_set: str
    mode: Literal["direct", "kafka"]
    lines: int
    status: str
    detail: dict = {}
