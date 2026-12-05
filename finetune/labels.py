"""Rule-based error categories for log lines.

Used for two things:
  1. Weak labels for the QLoRA fine-tuning dataset (finetune/build_dataset.py). Loghub ships event
     templates but not error categories, so each template family is mapped to a category by these
     hand-written rules. This is "weak supervision": the labels are only as good as the rules, which
     the README states plainly.
  2. The fallback for the agent's `classify_error` tool when the fine-tuned model isn't being served.

Order matters: the first matching rule wins (e.g. "Connection timed out" is a timeout, not a generic
network error; "Error loading ... Permission denied" is a permission problem, not a config problem).
"""

from __future__ import annotations

import re
from collections import Counter

CATEGORIES = [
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

CATEGORY_DESCRIPTIONS = {
    "auth_failure": "failed logins, wrong passwords, unknown users, Kerberos/PAM failures",
    "security_alert": "brute-force or break-in attempts, too many authentication failures",
    "network_error": "connection reset/broken/refused, unreachable hosts, severed links",
    "timeout": "operations or sessions exceeding a time limit",
    "storage_error": "disk, file system, mount, HDFS block/pipeline or lease failures",
    "hardware_error": "memory/cache parity, ECC/DDR, machine checks, node card or interconnect faults",
    "config_error": "wrong configuration, missing/invalid program images or files, bad worker setup",
    "permission_denied": "access forbidden or permission denied",
    "process_crash": "crashes, core dumps, panics, abnormal exits, killed tasks",
    "out_of_memory": "memory exhaustion, OutOfMemoryError, allocation failures",
    "normal": "routine operation, no failure",
}

_RULES: list[tuple[str, re.Pattern]] = [(cat, re.compile(p, re.I)) for cat, p in [
    ("security_alert", r"POSSIBLE BREAK-IN ATTEMPT|Too many authentication failures|ignoring max retries|"
                       r"more authentication failures?"),
    ("out_of_memory", r"OutOfMemory|out of memory|Cannot allocate memory|oom-killer|heap space"),
    ("permission_denied", r"Permission denied|forbidden|not permitted|access denied"),
    ("auth_failure", r"Failed password|Failed none|authentication failure|Invalid user|check pass; user unknown|"
                     r"Kerberos authentication failed|Authentication failed|Couldn't authenticate|Auth fail|"
                     r"No more user authentication methods|User unknown timed out"),
    ("timeout", r"timed out|time ?out|Expiring session|Slow ReadProcessor"),
    ("storage_error", r"Lustre mount FAILED|NFS Mount failed|data storage interrupt|bad datanode|"
                      r"DataStreamer Exception|DFSOutputStream|Failed to renew lease|Error Recovery for block|"
                      r"I/O error|Input/output error|No space left|disk (failure|error|full)"),
    ("hardware_error", r"parity error|ddr error|machine check|TLB error|Node ?card (is not|status: ALERT|VPD)|"
                       r"VPD check|torus .*error|tree receiver|EDRAM error|critical input interrupt|"
                       r"link training failed|NodeCard is not"),
    ("network_error", r"Got exception while serving|Connection broken|Cannot open channel|NoRouteToHost|"
                      r"No Route to Host|ERROR IN CONTACTING RM|Retrying connect to server|Connection reset|"
                      r"connection abort|Link has been severed|end of stream exception|"
                      r"Transport endpoint is not connected|Did not receive identification string|"
                      r"Write failed|Error receiving packet|Error reading message prefix|"
                      r"failed to read message prefix|can't get client address|getpeername"),
    ("config_error", r"in error state|Can't find child|invalid or missing program image|Exec format error|"
                     r"node map file|Missing or invalid fields|program image too big|LOGIN chdir|"
                     r"Error creating node map|Error loading"),
    ("process_crash", r"generating core|core files|rts panic|kernel terminated|exited abnormally|"
                      r"Unexpected exception causing shutdown|threw an Exception|program interrupt: "
                      r"(illegal|privileged|unimplemented)|KILLING attempt|Task cleanup failed|failures on node|"
                      r"list of failed maps|ZooKeeperServer not running|rts internal error|Unexpected Exception"),
]]


PROMPT_TEMPLATE = (
    "Classify the log text into exactly one error category.\n"
    "Categories:\n{categories}\n\n"
    "Log:\n{text}\n\n"
    "Answer with the category name only.\nCategory:"
)


def build_prompt(text: str) -> str:
    """The single prompt used for the baseline, for fine-tuning (finetune/LogSage_QLoRA.ipynb) and in the agent."""
    cats = "\n".join(f"- {c}: {CATEGORY_DESCRIPTIONS[c]}" for c in CATEGORIES)
    return PROMPT_TEMPLATE.format(categories=cats, text=text.strip()[:2000])


def parse_answer(answer: str) -> str | None:
    """First category name mentioned in a model's answer (models add words or punctuation)."""
    a = answer.strip().lower().replace("-", "_").replace(" ", "_")
    hits = [(a.find(c), c) for c in CATEGORIES if c in a]
    return min(hits)[1] if hits else None


def label_line(message: str) -> str:
    for cat, pattern in _RULES:
        if pattern.search(message):
            return cat
    return "normal"


def label_chunk(lines: list[str]) -> str:
    """A chunk's label = its most frequent non-normal line category (rule priority breaks ties)."""
    cats = [label_line(ln) for ln in lines]
    failures = Counter(c for c in cats if c != "normal")
    if not failures:
        return "normal"
    top = max(failures.values())
    return next(c for c, _ in _RULES if failures.get(c) == top)
