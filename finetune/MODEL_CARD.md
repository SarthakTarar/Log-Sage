---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
tags: [qlora, lora, unsloth, log-analysis, text-classification, aiops]
datasets: [logpai/loghub]
---

# LogSage log error classifier (Qwen2.5-1.5B + QLoRA)

LoRA adapter that classifies 1-3 log lines into one of 10 error categories. It powers the `classify_error`
tool of [LogSage](https://github.com/SarthakTarar/Log-Sage), an AI agent for log root-cause analysis.

## Task

Input: short log text (component + message). Output: one category name:
`auth_failure, security_alert, network_error, timeout, storage_error, hardware_error, config_error,
permission_denied, process_crash, normal` (`out_of_memory` exists in the label set but has no examples in
the source data).

## Data

* Source: the public [Loghub](https://github.com/logpai/loghub) 2k-line samples of HDFS, OpenSSH, Apache, BGL,
  Hadoop, Zookeeper and Linux.
* Labels: **weak labels** from hand-written rules over Loghub event templates (`finetune/labels.py`). The model
  learns to reproduce and generalise those rules; it is not trained on human-annotated incident categories.
* 1,841 examples (train 1,467 / val 191 / test 183). The split is grouped by masked template signature, so no
  test example is a near-copy of a training example (overlap = 0).

## Training

QLoRA with Unsloth on a free Colab T4: 4-bit base model, LoRA rank 16, alpha 16, dropout 0, all attention and
MLP projections, 2 epochs, lr 2e-4, effective batch 16, loss on the answer tokens only.

## Results (same 183-example test set)

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct, zero-shot (Ollama q4, measured locally) | 41.0% | 0.407 |
| Qwen2.5-1.5B-Instruct, zero-shot (4-bit on Colab, notebook cell 7) | 37.2% | 0.332 |
| + QLoRA (this adapter, notebook cell 11) | **97.8%** | **0.982** |
| Same, exported to GGUF q4_k_m and served by Ollama (laptop, ~0.76 s/example) | 96.7% | — |

Base and fine-tuned come from the same Colab run, so the comparison is like for like. Zero-shot, the base model
labelled almost everything `auth_failure` or `network_error` (recall 1.00 and 0.70) and never chose
`config_error` or `process_crash` (F1 0.00). After fine-tuning every class is at F1 0.94 or higher; the weakest
are `normal` (recall 0.92, a few benign lines called errors) and `process_crash` (0.95).

How to read 97.8%: the labels come from rules, so the adapter has learned to apply those rules to log
templates it never saw in training (the split is grouped by template, overlap 0). It measures how well a
1.5B model can absorb a labelling policy, not agreement with human SREs.

## Limitations

Weak labels: errors in the rules are learned too. Only 7 systems are covered; logs from other software will
look different. Rare categories have few examples (permission_denied, security_alert: ~85 each).
