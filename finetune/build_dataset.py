"""Build the error-classification dataset for QLoRA fine-tuning.

    python -m finetune.build_dataset

Input:  the Loghub 2k samples (7 systems).
Output: finetune/data/{train,val,test}.jsonl with {"input": <1-3 log lines>, "label": <category>} and stats.json.

* Examples are short windows of consecutive lines (1-3 lines, message part only, like the agent sees them).
* Labels come from finetune/labels.py rules (weak supervision); see that file for why.
* De-duplication + grouped split: windows are keyed by their *template signature* (numbers, IPs, ids
  masked). Every window with the same signature lands in the same split, so the test set never contains a
  near-copy of a training example ("Failed password for root from 1.2.3.4" vs "... from 5.6.7.8").
* Classes are capped so 'normal' doesn't swamp the rest; the split is 80/10/10 per class over signatures.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from app.config import ROOT
from finetune.labels import CATEGORIES, label_chunk
from ingest.download import DATA_DIR, DATASETS, download
from ingest.parse import make_template, parse_lines, slugify

OUT = ROOT / "finetune" / "data"
SEED = 42
MAX_PER_CLASS = 260
MAX_PER_SIGNATURE = 3  # at most 3 examples sharing one template signature


def windows():
    download(DATASETS)
    for name in DATASETS:
        lines = (DATA_DIR / f"{name}_2k.log").read_text(encoding="utf-8", errors="replace").splitlines()
        events = list(parse_lines(lines, slugify(name)))
        for size in (1, 2, 3):
            for i in range(0, len(events) - size + 1, size):
                chunk = events[i:i + size]
                msgs = [f"{e.component}: {e.message}" for e in chunk]
                signature = " | ".join(make_template(m)[1] for m in msgs)
                yield {"input": "\n".join(msgs), "label": label_chunk(msgs), "source": name, "signature": signature}


def build() -> dict:
    rng = random.Random(SEED)
    by_label_sig: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    seen_inputs = set()
    for ex in windows():
        if ex["input"] in seen_inputs:
            continue
        seen_inputs.add(ex["input"])
        by_label_sig[ex["label"]][ex["signature"]].append(ex)

    splits = {"train": [], "val": [], "test": []}
    for label in CATEGORIES:
        sigs = list(by_label_sig.get(label, {}).items())
        if not sigs:
            continue
        rng.shuffle(sigs)
        # take up to MAX_PER_SIGNATURE examples per signature, until the class cap
        groups, total = [], 0
        for _sig, exs in sigs:
            rng.shuffle(exs)
            take = exs[:MAX_PER_SIGNATURE]
            if total >= MAX_PER_CLASS:
                break
            groups.append(take)
            total += len(take)
        n = len(groups)
        n_test = max(1, round(n * 0.1)) if n >= 3 else 0
        n_val = max(1, round(n * 0.1)) if n >= 3 else 0
        for i, g in enumerate(groups):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            splits[split].extend(g)

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "splits": {}}
    for split, rows in splits.items():
        rng.shuffle(rows)
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"input": r["input"], "label": r["label"], "source": r["source"]}) + "\n")
        stats["splits"][split] = {"n": len(rows), "labels": dict(Counter(r["label"] for r in rows))}
    # sanity: no signature is shared between train and test
    train_sigs = {r["signature"] for r in splits["train"]}
    stats["signature_overlap_train_test"] = sum(1 for r in splits["test"] if r["signature"] in train_sigs)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
