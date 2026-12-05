"""Evaluate an error classifier on the held-out test set: accuracy, macro-F1, per-class F1, confusion matrix.

    python -m finetune.evaluate --name base-qwen2.5-1.5b --ollama-model qwen2.5:1.5b      # baseline
    python -m finetune.evaluate --name logsage-qlora --ollama-model logsage-classifier      # after fine-tuning
    python -m finetune.evaluate --name colab-qlora --predictions finetune/results/colab_predictions.jsonl

Results go to finetune/results/<name>.json; `python -m finetune.compare` prints the before/after table.
The Colab notebook writes a predictions file in the same format, so GPU results can be scored here too.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

from app.config import ROOT, get_settings
from finetune.labels import CATEGORIES, build_prompt, parse_answer

DATA = ROOT / "finetune" / "data"
RESULTS = ROOT / "finetune" / "results"


def load(split: str) -> list[dict]:
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def predict_ollama(model: str, rows: list[dict]) -> list[str]:
    url = f"{get_settings().ollama_base_url}/api/generate"
    preds = []
    with httpx.Client(timeout=120) as client:
        for i, r in enumerate(rows, 1):
            resp = client.post(url, json={"model": model, "prompt": build_prompt(r["input"]), "stream": False,
                                          "options": {"temperature": 0, "num_predict": 10}})
            resp.raise_for_status()
            preds.append(parse_answer(resp.json().get("response", "")) or "unparseable")
            if i % 25 == 0:
                print(f"  {i}/{len(rows)}")
    return preds


def score(gold: list[str], pred: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    labels = [c for c in CATEGORIES if c in set(gold)]
    cm = confusion_matrix(gold, pred, labels=labels + ["unparseable"]).tolist()
    per_class = f1_score(gold, pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(f1_score(gold, pred, labels=labels, average="macro", zero_division=0), 4),
        "unparseable": pred.count("unparseable"),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(labels, per_class, strict=True)},
        "confusion_matrix": {"labels": labels + ["unparseable"], "rows_gold_cols_pred": cm},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ollama-model")
    ap.add_argument("--predictions", type=Path, help="jsonl with {'input','label','prediction'} per test row")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = load("test")[: a.limit] if a.limit else load("test")
    t0 = time.perf_counter()
    if a.predictions:
        pred_rows = [json.loads(x) for x in a.predictions.read_text(encoding="utf-8").splitlines() if x.strip()]
        by_input = {p["input"]: (parse_answer(p["prediction"]) or "unparseable") for p in pred_rows}
        preds = [by_input.get(r["input"], "unparseable") for r in rows]
    elif a.ollama_model:
        preds = predict_ollama(a.ollama_model, rows)
    else:
        raise SystemExit("give --ollama-model or --predictions")
    result = {"name": a.name, "model": a.ollama_model or str(a.predictions), **score([r["label"] for r in rows], preds),
              "seconds": round(time.perf_counter() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    main()
