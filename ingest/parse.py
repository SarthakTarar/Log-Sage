"""Turn raw log lines into structured rows for the `log_events` table.

Each line becomes a LogEvent with: event_id, log_set, line_no, ts, level, component, host, message,
template_id and template. The format is detected automatically from the first lines of a file, so
the same parser handles the Loghub datasets (HDFS, OpenSSH, Apache, BGL, Hadoop, Zookeeper, Linux),
common ISO-timestamp logs, and falls back to "raw" for anything else.

`event_id` is deterministic (`<log_set>-<line_no>`), which is what makes writes idempotent:
re-processing the same line produces the same id and `ON CONFLICT DO NOTHING` skips it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "FATAL")

_LEVEL_ALIASES = {
    "TRACE": "DEBUG",
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "NOTICE": "INFO",
    "WARN": "WARN",
    "WARNING": "WARN",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "SEVERE": "ERROR",
    "CRIT": "FATAL",
    "CRITICAL": "FATAL",
    "ALERT": "FATAL",
    "EMERG": "FATAL",
    "FATAL": "FATAL",
    "FAILURE": "FATAL",
    "PANIC": "FATAL",
}

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


@dataclass(slots=True)
class LogEvent:
    event_id: str
    log_set: str
    line_no: int
    ts: datetime | None
    level: str
    component: str
    host: str | None
    message: str
    template_id: str
    template: str
    raw: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat() if self.ts else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> LogEvent:
        d = dict(d)
        if d.get("ts"):
            d["ts"] = datetime.fromisoformat(d["ts"])
        return cls(**d)


def normalize_level(value: str | None) -> str | None:
    if not value:
        return None
    return _LEVEL_ALIASES.get(value.strip().upper())


_FATAL_RE = re.compile(r"\b(fatal|panic|core dump|generating core|kernel terminated)\b", re.I)
_ERROR_RE = re.compile(
    r"\b(error|exception|fail(ed|ure|s)?|denied|refused|break-in|abnormally|forbidden|severed|"
    r"can't|cannot|unable)\b", re.I)
_WARN_RE = re.compile(r"\b(warn(ing)?|invalid|time(d)? ?out|unknown|retry(ing)?|disconnect)\b", re.I)


def infer_level(message: str) -> str:
    """For formats without a level field (syslog-style), guess one from the message text."""
    if _FATAL_RE.search(message):
        return "FATAL"
    if _ERROR_RE.search(message):
        return "ERROR"
    if _WARN_RE.search(message):
        return "WARN"
    return "INFO"


# --- templates: mask variable parts so similar lines share a template ----------------------------

_MASKS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"blk_-?\d+"), "blk_<*>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{12,}\b"), "<HEX>"),
    (re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?"), "<*>"),
]


def make_template(message: str) -> tuple[str, str]:
    t = message
    for pattern, repl in _MASKS:
        t = pattern.sub(repl, t)
    t = re.sub(r"\s+", " ", t).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:10], t


# --- formats ----------------------------------------------------------------------------------------

@dataclass(slots=True)
class _Parsed:
    ts: datetime | None
    level: str | None
    component: str
    host: str | None
    message: str


def _hdfs(m: re.Match, _: int) -> _Parsed:
    date, time, _pid, level, component, message = m.groups()
    ts = datetime.strptime(date + time, "%y%m%d%H%M%S").replace(tzinfo=UTC)
    return _Parsed(ts, normalize_level(level), component, None, message)


def _bgl(m: re.Match, _: int) -> _Parsed:
    # Field 1 is Loghub's alert label; it is ground truth, so it is NOT stored (the agent must not see it).
    _label, _unix, _date, node, time, _node2, _typ, component, level, message = m.groups()
    ts = datetime.strptime(time, "%Y-%m-%d-%H.%M.%S.%f").replace(tzinfo=UTC)
    return _Parsed(ts, normalize_level(level), component, node, message)


def _hadoop(m: re.Match, _: int) -> _Parsed:
    ts_s, level, _thread, component, message = m.groups()
    ts = datetime.strptime(ts_s, "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=UTC)
    return _Parsed(ts, normalize_level(level), component.rsplit(".", 1)[-1], None, message)


def _zookeeper(m: re.Match, _: int) -> _Parsed:
    ts_s, level, where, message = m.groups()
    ts = datetime.strptime(ts_s, "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=UTC)
    component = where.rsplit(":", 1)[-1].split("@", 1)[0] or where
    return _Parsed(ts, normalize_level(level), component, None, message)


def _apache(m: re.Match, _: int) -> _Parsed:
    ts_s, level, message = m.groups()
    ts = datetime.strptime(ts_s, "%a %b %d %H:%M:%S %Y").replace(tzinfo=UTC)
    if message.startswith("[client"):
        component = "client"
    else:
        component = re.split(r"[\s(]", message, maxsplit=1)[0].rstrip(":") or "httpd"
    return _Parsed(ts, normalize_level(level), component, None, message)


def _syslog(m: re.Match, year: int) -> _Parsed:
    mon, day, time, host, component, _pid, message = m.groups()
    ts = None
    if mon in _MONTHS:
        h, mi, s = (int(x) for x in time.split(":"))
        ts = datetime(year, _MONTHS[mon], int(day), h, mi, s, tzinfo=UTC)
    return _Parsed(ts, None, component.strip(), host, message)


def _iso(m: re.Match, _: int) -> _Parsed:
    ts_s, level, component, message = m.groups()
    ts_s = ts_s.replace(",", ".").replace("Z", "+00:00")
    try:
        ts = datetime.fromisoformat(ts_s)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
    except ValueError:
        ts = None
    return _Parsed(ts, normalize_level(level), (component or "app").strip("[]:"), None, message)


_LEVEL_WORDS = "|".join(sorted(_LEVEL_ALIASES, key=len, reverse=True))

FORMATS: dict[str, tuple[re.Pattern, Callable[[re.Match, int], _Parsed]]] = {
    "hdfs": (re.compile(r"^(\d{6}) (\d{6}) (\d+) (\w+) ([^:]+): (.*)$"), _hdfs),
    "bgl": (re.compile(
        r"^(\S+) (\d+) (\d{4}\.\d{2}\.\d{2}) (\S+) (\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) "
        r"(\S+) (\w+) (\w+) (\w+) (.*)$"), _bgl),
    "hadoop": (re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) (\w+) \[([^\]]+)\] ([^:\s]+): (.*)$"), _hadoop),
    "zookeeper": (re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - (\w+)\s+\[(.+?)\] - (.*)$"), _zookeeper),
    "apache": (re.compile(r"^\[(\w{3} \w{3} \d{2} \d{2}:\d{2}:\d{2} \d{4})\] \[(\w+)\] (.*)$"), _apache),
    "syslog": (re.compile(
        r"^(\w{3})\s+(\d{1,2}) (\d{2}:\d{2}:\d{2}) (\S+) ([^:\[]+?)(?:\[(\d+)\])?: (.*)$"), _syslog),
    "iso": (re.compile(
        r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+[\[-]?\s*"
        rf"({_LEVEL_WORDS})\]?\s+(?:-\s+)?(?:(\[[^\]]+\]|[\w.$/-]+):\s+)?(.*)$", re.I), _iso),
}


def detect_format(lines: Iterable[str], sample: int = 50) -> str:
    """Pick the format that matches the most of the first `sample` non-empty lines."""
    head = [ln for ln in (s.rstrip("\r\n") for s in lines) if ln.strip()][:sample]
    if not head:
        return "raw"
    best, best_hits = "raw", 0
    for name, (pattern, _) in FORMATS.items():
        hits = sum(1 for ln in head if pattern.match(ln))
        if hits > best_hits:
            best, best_hits = name, hits
    return best if best_hits >= max(1, len(head) // 2) else "raw"


def parse_line(line: str, log_set: str, line_no: int, fmt: str, year: int = 2000) -> LogEvent:
    raw = line.rstrip("\r\n")
    parsed: _Parsed | None = None
    if fmt in FORMATS:
        pattern, builder = FORMATS[fmt]
        m = pattern.match(raw)
        if m:
            try:
                parsed = builder(m, year)
            except ValueError:
                parsed = None
    if parsed is None:
        parsed = _Parsed(None, None, "unknown", None, raw.strip())
    level = parsed.level or infer_level(parsed.message)
    template_id, template = make_template(parsed.message)
    return LogEvent(
        event_id=f"{log_set}-{line_no}",
        log_set=log_set,
        line_no=line_no,
        ts=parsed.ts,
        level=level,
        component=parsed.component[:200],
        host=parsed.host,
        message=parsed.message,
        template_id=template_id,
        template=template,
        raw=raw,
    )


def parse_lines(lines: Iterable[str], log_set: str, fmt: str | None = None, start_line: int = 1,
                year: int = 2000) -> Iterator[LogEvent]:
    """Parse an iterable of lines. Blank lines are skipped but still count toward line numbers."""
    lines = list(lines)
    fmt = fmt or detect_format(lines)
    prev_month = None
    for i, line in enumerate(lines, start=start_line):
        if not line.strip():
            continue
        if fmt == "syslog":  # syslog has no year: roll over when the month goes backwards (Dec -> Jan)
            month = _MONTHS.get(line[:3])
            if prev_month and month and month < prev_month:
                year += 1
            prev_month = month or prev_month
        yield parse_line(line, log_set, i, fmt, year)


def slugify(name: str) -> str:
    s = re.sub(r"\.(log|txt)$", "", name.lower())
    s = re.sub(r"_2k$", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s[:40] or "logs"
