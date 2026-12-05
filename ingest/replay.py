"""Stream a Loghub file (or any log file) into Kafka at a fixed rate to simulate live traffic.

    python -m ingest.replay --dataset HDFS --rate 500
    python -m ingest.replay --file app.log --name my-app --rate 0     # 0 = as fast as possible
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from ingest.download import DATA_DIR, download
from ingest.parse import slugify
from ingest.producer import publish_lines

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="HDFS")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--log-set", help="target log set id (default: <name>-live-<random>)")
    ap.add_argument("--rate", type=float, default=500, help="lines per second (0 = unthrottled)")
    ap.add_argument("--repeat", type=int, default=1, help="send the file N times (line numbers continue)")
    a = ap.parse_args()

    if a.file:
        path = a.file
    else:
        download([a.dataset])
        path = DATA_DIR / f"{a.dataset}_2k.log"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    name = a.name or path.stem
    log_set = a.log_set or f"{slugify(name)}-live-{uuid.uuid4().hex[:4]}"
    lines = lines * a.repeat
    print(f"streaming {len(lines)} lines of {path.name} to raw-logs as log set '{log_set}' at "
          f"{a.rate or 'max'} lines/s")
    print(publish_lines(lines, log_set, f"{name} (live replay)", source="replay", rate=a.rate or None))
