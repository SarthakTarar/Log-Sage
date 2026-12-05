from evals.run_evals import judge_contexts, retry_delay


def test_judge_contexts_keeps_leading_lines_within_budget():
    lines = ["a" * 40, "b" * 40, "c" * 40]
    assert judge_contexts(lines, budget=100) == lines[:2]
    assert judge_contexts(lines, budget=1000) == lines
    assert judge_contexts(["x" * 500], budget=100) == ["x" * 500]  # never empty: the first line always goes in


def test_retry_delay_follows_provider_hint():
    assert retry_delay(Exception("Rate limit reached. Please try again in 41.7s."), 0) == 42.7
    assert retry_delay(Exception("Please try again in 1m2.5s"), 0) == 63.5
    assert retry_delay(Exception("boom"), 1) == 40.0
    # daily quota (wait far too long) and oversized requests are not retried
    assert retry_delay(Exception("tokens per day (TPD) ... Please try again in 20m35.52s."), 0) is None
    assert retry_delay(Exception("Error code: 413 - Request too large"), 0) is None
