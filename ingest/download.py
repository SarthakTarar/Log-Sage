"""Download the Loghub 2k-line sample datasets (public, from github.com/logpai/loghub).

    python -m ingest.download                 # default datasets
    python -m ingest.download HDFS OpenSSH    # pick some

Files land in data/loghub/: <Name>_2k.log plus Loghub's structured CSV and template CSV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

from app.config import ROOT

DATASETS = ["HDFS", "OpenSSH", "Apache", "BGL", "Hadoop", "Zookeeper", "Linux"]
BASE = "https://raw.githubusercontent.com/logpai/loghub/master"
DATA_DIR = ROOT / "data" / "loghub"


def download(names: list[str] | None = None, dest: Path = DATA_DIR) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for name in names or DATASETS:
            for suffix in ("_2k.log", "_2k.log_structured.csv", "_2k.log_templates.csv"):
                path = dest / f"{name}{suffix}"
                if path.exists() and path.stat().st_size > 0:
                    out.append(path)
                    continue
                r = client.get(f"{BASE}/{name}/{name}{suffix}")
                r.raise_for_status()
                path.write_bytes(r.content)
                out.append(path)
                print(f"downloaded {path.name} ({len(r.content) // 1024} KB)")
    return out


if __name__ == "__main__":
    download(sys.argv[1:] or None)
