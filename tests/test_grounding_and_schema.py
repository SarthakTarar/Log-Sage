import pytest
from pydantic import ValidationError

from agent.grounding import drop_ungrounded, fill_excerpts, grounding_errors
from app.cache import cache_key, normalize_question
from app.schemas import RCAResult
from finetune.labels import label_chunk, label_line


def _result(ids):
    return RCAResult(root_cause="disk failed", confidence=0.8, affected_component="dfs.DataNode",
                     suggested_fix="replace disk",
                     evidence=[{"event_id": i, "excerpt": "...", "why": "shows it"} for i in ids])


RETRIEVED = {"hdfs-1": "WARN Got exception while serving", "hdfs-2": "INFO Served block"}


def test_valid_evidence_passes():
    assert grounding_errors(_result(["hdfs-1"]), RETRIEVED) == []


def test_invented_evidence_is_rejected():
    errs = grounding_errors(_result(["hdfs-1", "hdfs-999"]), RETRIEVED)
    assert len(errs) == 1 and "hdfs-999" in errs[0]


def test_drop_ungrounded_keeps_valid_and_caps_confidence_when_none_left():
    r, grounded = drop_ungrounded(_result(["hdfs-1", "hdfs-999"]), RETRIEVED)
    assert grounded and [e.event_id for e in r.evidence] == ["hdfs-1"]
    r2, grounded2 = drop_ungrounded(_result(["nope"]), RETRIEVED)
    assert not grounded2 and r2.confidence <= 0.2 and r2.evidence == []


def test_fill_excerpts_uses_real_lines():
    r = fill_excerpts(_result(["hdfs-2"]), RETRIEVED)
    assert r.evidence[0].excerpt == RETRIEVED["hdfs-2"]


def test_schema_requires_evidence_and_clamps_confidence():
    with pytest.raises(ValidationError):
        RCAResult(root_cause="x", confidence=0.5, evidence=[], affected_component="a", suggested_fix="b")
    r = RCAResult(root_cause="x", confidence=85, affected_component="a", suggested_fix="b",
                  evidence=[{"event_id": "a-1", "excerpt": "e", "why": "w"}])
    assert r.confidence == 0.85


def test_cache_key_normalizes_question_and_depends_on_line_count():
    assert normalize_question("  Why did it  FAIL? ") == "why did it fail"
    assert cache_key("hdfs", 2000, "Why did it fail?") == cache_key("hdfs", 2000, "why did it fail")
    assert cache_key("hdfs", 2000, "q") != cache_key("hdfs", 2001, "q")


@pytest.mark.parametrize("line,cat", [
    ("Failed password for root from 1.2.3.4 port 22 ssh2", "auth_failure"),
    ("reverse mapping checking getaddrinfo for x [1.2.3.4] failed - POSSIBLE BREAK-IN ATTEMPT!", "security_alert"),
    ("10.0.0.1:50010:Got exception while serving blk_1 to /10.0.0.2:", "network_error"),
    ("ciod: Error reading message prefix on CioStream socket to 1.2.3.4:5, Connection timed out", "timeout"),
    ("ciod: Error loading /x: invalid or missing program image, Permission denied", "permission_denied"),
    ("instruction cache parity error corrected", "hardware_error"),
    ("Lustre mount FAILED : bglio11 : point /p", "storage_error"),
    ("mod_jk child workerEnv in error state 6", "config_error"),
    ("generating core.1234", "process_crash"),
    ("java.lang.OutOfMemoryError: Java heap space", "out_of_memory"),
    ("PacketResponder 1 for block blk_1 terminating", "normal"),
])
def test_rule_labels(line, cat):
    assert label_line(line) == cat


def test_chunk_label_is_most_frequent_failure():
    assert label_chunk(["ok", "Failed password for x", "Failed password for y", "generating core"]) == "auth_failure"
    assert label_chunk(["all good", "fine"]) == "normal"


def test_error_category_is_normalized():
    from app.schemas import normalize_category

    assert normalize_category("auth_failure") == "auth_failure"
    assert normalize_category("Network Error") == "network_error"
    assert normalize_category("authentication failure") == "auth_failure"
    assert normalize_category("Out of memory") == "out_of_memory"
    assert normalize_category("something unrelated") is None
    assert normalize_category(None) is None
