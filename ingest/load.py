"""Direct (non-Kafka) ingestion: parse -> log_events -> chunk -> embed -> pgvector.

Used by POST /ingest when PIPELINE_MODE=direct (the free hosted demo) and by the CLI below to load the
Loghub sample datasets:

    python -m ingest.load                        # download (if needed) + load all default datasets
    python -m ingest.load --datasets HDFS Apache
    python -m ingest.load --file path/to/app.log --name my-app
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import psycopg

from app.config import get_settings
from app.db import init_schema_sync, insert_events_sync, refresh_line_count_sync, upsert_log_set_sync
from ingest.chunking import build_chunks
from ingest.download import DATA_DIR, DATASETS, download
from ingest.incidents import seed_incidents
from ingest.index import delete_log_set_chunks, ensure_chunks_table, index_chunks
from ingest.parse import detect_format, parse_lines, slugify

log = logging.getLogger(__name__)


def ingest_lines(lines: list[str], log_set: str, name: str, source: str = "upload",
                 replace: bool = True) -> dict:
    """Synchronously ingest a whole log file. Idempotent: re-running it yields the same rows and chunks."""
    s = get_settings()
    t0 = time.perf_counter()
    fmt = detect_format(lines)
    events = list(parse_lines(lines, log_set, fmt))
    with psycopg.connect(s.database_url, autocommit=True) as conn:
        upsert_log_set_sync(conn, log_set, name, source, fmt, status="indexing")
        with conn.transaction():
            inserted = insert_events_sync(conn, events)
    if replace:
        delete_log_set_chunks(log_set)
    chunks = build_chunks(events, s.chunk_size_lines)
    indexed = index_chunks(chunks)
    with psycopg.connect(s.database_url, autocommit=True) as conn:
        refresh_line_count_sync(conn, log_set)
        conn.execute("UPDATE log_sets SET status = 'ready' WHERE id = %s", (log_set,))
    took = round(time.perf_counter() - t0, 2)
    log.info("ingested %s: %d lines (%d new), %d chunks, format=%s in %ss",
             log_set, len(events), inserted, indexed, fmt, took)
    return {"log_set": log_set, "format": fmt, "lines": len(events), "inserted": inserted,
            "chunks": indexed, "seconds": took}


def load_datasets(names: list[str]) -> list[dict]:
    download(names)
    out = []
    for name in names:
        path = DATA_DIR / f"{name}_2k.log"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        out.append(ingest_lines(lines, slugify(path.name), f"Loghub {name} (2k sample)", source="loghub"))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--name")
    args = ap.parse_args()

    init_schema_sync()
    ensure_chunks_table()
    print(f"seeded {seed_incidents()} incidents")
    if args.file:
        lines = args.file.read_text(encoding="utf-8", errors="replace").splitlines()
        name = args.name or args.file.name
        print(ingest_lines(lines, slugify(name), name))
    else:
        for r in load_datasets(args.datasets):
            print(r)


if __name__ == "__main__":
    main()
