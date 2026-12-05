"""Print the before/after table from finetune/results/*.json (for the README and model card).

    python -m finetune.compare
"""

import json

from finetune.evaluate import RESULTS

if __name__ == "__main__":
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json")) if p.stem != "colab_predictions"]
    print("| Model | Test examples | Accuracy | Macro-F1 | Unparseable |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['name']} | {r['n']} | {r['accuracy']:.1%} | {r['macro_f1']:.3f} | {r['unparseable']} |")
    for r in rows:
        print(f"\n{r['name']} per-class F1: " + ", ".join(f"{k}={v:.2f}" for k, v in r["per_class_f1"].items()))
