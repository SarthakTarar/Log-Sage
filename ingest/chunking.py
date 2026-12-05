"""Group parsed log lines into small consecutive windows ("chunks") for retrieval.

Windows are fixed by line number: window k holds lines [k*size + 1, (k+1)*size]. Because the boundaries
depend only on line numbers, the batch loader and the streaming embedder (which sees lines in any
order, in pieces) produce exactly the same chunk ids, so re-embedding a window replaces it instead
of duplicating it.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from ingest.parse import LogEvent

_NS = uuid.UUID("6f1c2a5e-9a39-4c3e-bb0b-2b2f0c6f0a11")


@dataclass
class Chunk:
    chunk_id: str
    log_set: str
    window: int
    lines: list[str]
    event_ids: list[str]
    start_line: int
    end_line: int
    start_ts: str | None
    end_ts: str | None
    components: list[str] = field(default_factory=list)
    hosts: list[str] = field(default_factory=list)
    error_count: int = 0

    @property
    def node_id(self) -> str:
        return str(uuid.uuid5(_NS, self.chunk_id))

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def metadata(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "log_set": self.log_set,
            "window": self.window,
            "event_ids": self.event_ids,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "components": self.components,
            "hosts": self.hosts,
            "error_count": self.error_count,
        }


def format_line(e: LogEvent) -> str:
    ts = e.ts.strftime("%Y-%m-%d %H:%M:%S") if e.ts else "-"
    host = f" {e.host}" if e.host else ""
    return f"{ts}{host} {e.level} {e.component}: {e.message}"


def window_of(line_no: int, size: int) -> int:
    return (line_no - 1) // size


def chunk_id_for(log_set: str, window: int) -> str:
    return f"{log_set}:w{window}"


def build_chunk(log_set: str, window: int, events: list[LogEvent]) -> Chunk:
    events = sorted(events, key=lambda e: e.line_no)
    components = list(dict.fromkeys(e.component for e in events))[:10]
    hosts = list(dict.fromkeys(e.host for e in events if e.host))[:10]
    stamps = [e.ts for e in events if e.ts]
    return Chunk(
        chunk_id=chunk_id_for(log_set, window),
        log_set=log_set,
        window=window,
        lines=[format_line(e) for e in events],
        event_ids=[e.event_id for e in events],
        start_line=events[0].line_no,
        end_line=events[-1].line_no,
        start_ts=min(stamps).isoformat() if stamps else None,
        end_ts=max(stamps).isoformat() if stamps else None,
        components=components,
        hosts=hosts,
        error_count=sum(1 for e in events if e.level in ("ERROR", "FATAL")),
    )


def build_chunks(events: Iterable[LogEvent], size: int = 20) -> list[Chunk]:
    groups: dict[tuple[str, int], list[LogEvent]] = defaultdict(list)
    for e in events:
        groups[(e.log_set, window_of(e.line_no, size))].append(e)
    return [build_chunk(ls, w, evs) for (ls, w), evs in sorted(groups.items())]


def render_chunk(text: str, event_ids: list[str]) -> str:
    """Chunk text with each line prefixed by its event id, so the LLM can cite exact lines."""
    lines = text.split("\n")
    return "\n".join(f"[{eid}] {line}" for eid, line in zip(event_ids, lines, strict=False))
