"""Generate finetune/LogSage_QLoRA.ipynb (the free-Colab fine-tuning notebook).

    python -m finetune.make_notebook

The notebook embeds the exact categories and prompt from finetune/labels.py, so training, the local
baseline (finetune/evaluate.py) and the agent's classify_error tool all use the same prompt.
"""

from __future__ import annotations

import json
import textwrap

from app.config import ROOT
from finetune.labels import CATEGORIES, CATEGORY_DESCRIPTIONS, PROMPT_TEMPLATE

OUT = ROOT / "finetune" / "LogSage_QLoRA.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": textwrap.dedent(text).strip("\n").splitlines(True)}


def cells() -> list[dict]:
    return [
        md("""
        # LogSage: QLoRA fine-tuning of a 1.5B model for log error classification

        Runs on **free Google Colab** (T4 GPU) with [Unsloth](https://github.com/unslothai/unsloth). No paid plan needed.

        **Before you start:** `Runtime -> Change runtime type -> T4 GPU`.

        What this notebook does:
        1. Loads the dataset (`train/val/test.jsonl` built by `python -m finetune.build_dataset`).
        2. Measures the **untouched base model** on the test set (the baseline).
        3. Fine-tunes LoRA adapters on a **4-bit** base model (QLoRA), saving checkpoints to Google Drive so a
           session timeout doesn't lose work (re-run all cells: training resumes from the last checkpoint).
        4. Evaluates the fine-tuned model on the **same test set** (accuracy, macro-F1, confusion matrix).
        5. Pushes the LoRA adapter + model card to the Hugging Face Hub and exports a GGUF file for Ollama.
        """),
        code("""
        # 1. Install (about 2 minutes)
        !pip install -q unsloth
        !pip install -q scikit-learn
        """),
        code("""
        # 2. Google Drive for checkpoints (survives session timeouts)
        from google.colab import drive
        drive.mount('/content/drive')
        import os
        WORK = '/content/drive/MyDrive/logsage_qlora'
        os.makedirs(WORK, exist_ok=True)
        print('checkpoints ->', WORK)
        """),
        md("""
        ### 3. Get the dataset
        **Option A** (repo is on GitHub): set `REPO_URL` and the cell clones it and builds the dataset.
        **Option B**: leave `REPO_URL` empty and upload `finetune/data/train.jsonl`, `val.jsonl`, `test.jsonl` when asked.
        """),
        code("""
        REPO_URL = ''  # e.g. 'https://github.com/SarthakTarar/Log-Sage'
        import json, os, subprocess
        DATA = '/content/data'
        os.makedirs(DATA, exist_ok=True)
        if REPO_URL:
            subprocess.run(['git', 'clone', '--depth', '1', REPO_URL, '/content/logsage'], check=True)
            subprocess.run(['pip', 'install', '-q', 'pydantic-settings', 'httpx'], check=True)
            subprocess.run(['python', '-m', 'finetune.build_dataset'], cwd='/content/logsage', check=True)
            DATA = '/content/logsage/finetune/data'
        elif not os.path.exists(f'{DATA}/test.jsonl'):
            from google.colab import files
            for name, content in files.upload().items():
                open(f'{DATA}/{name}', 'wb').write(content)

        def load(split):
            with open(f'{DATA}/{split}.jsonl') as f:
                return [json.loads(l) for l in f]
        train, val, test = load('train'), load('val'), load('test')
        print(len(train), len(val), len(test))
        """),
        code(f"""
        # 4. The prompt (generated from finetune/labels.py - keep them in sync by re-running make_notebook.py)
        CATEGORIES = {json.dumps(CATEGORIES)}
        DESCRIPTIONS = {json.dumps(CATEGORY_DESCRIPTIONS)}
        PROMPT_TEMPLATE = {json.dumps(PROMPT_TEMPLATE)}

        def build_prompt(text):
            cats = '\\n'.join(f'- {{c}}: {{DESCRIPTIONS[c]}}' for c in CATEGORIES)
            return PROMPT_TEMPLATE.format(categories=cats, text=text.strip()[:2000])

        def parse_answer(answer):
            a = answer.strip().lower().replace('-', '_').replace(' ', '_')
            hits = [(a.find(c), c) for c in CATEGORIES if c in a]
            return min(hits)[1] if hits else 'unparseable'

        print(build_prompt(test[0]['input']))
        """),
        code("""
        # 5. Load the base model in 4-bit (the "Q" in QLoRA)
        from unsloth import FastLanguageModel
        import torch
        BASE = 'unsloth/Qwen2.5-1.5B-Instruct'
        MAX_LEN = 1024
        model, tokenizer = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True)
        """),
        code("""
        # 6. Evaluation helper (greedy decoding, same prompt for base and fine-tuned model)
        from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

        def predict(rows, batch_size=16):
            FastLanguageModel.for_inference(model)
            tokenizer.padding_side = 'left'
            preds = []
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                texts = [tokenizer.apply_chat_template([{'role': 'user', 'content': build_prompt(r['input'])}],
                                                       tokenize=False, add_generation_prompt=True) for r in batch]
                enc = tokenizer(texts, return_tensors='pt', padding=True).to('cuda')
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=8, do_sample=False)
                for row, seq in zip(batch, out):
                    answer = tokenizer.decode(seq[enc['input_ids'].shape[1]:], skip_special_tokens=True)
                    preds.append({'input': row['input'], 'label': row['label'], 'prediction': answer.strip()})
            return preds

        def report(preds, name):
            gold = [p['label'] for p in preds]
            pred = [parse_answer(p['prediction']) for p in preds]
            labels = [c for c in CATEGORIES if c in set(gold)]
            acc = accuracy_score(gold, pred)
            f1 = f1_score(gold, pred, labels=labels, average='macro', zero_division=0)
            print(f'{name}: accuracy={acc:.3f} macro_f1={f1:.3f} unparseable={pred.count("unparseable")}')
            print(classification_report(gold, pred, labels=labels, zero_division=0))
            with open(f'{WORK}/{name}_predictions.jsonl', 'w') as f:
                for p in preds:
                    f.write(json.dumps(p) + '\\n')
            return {'accuracy': round(acc, 4), 'macro_f1': round(f1, 4), 'labels': labels,
                    'confusion': confusion_matrix(gold, pred, labels=labels + ['unparseable']).tolist()}
        """),
        code("""
        # 7. BASELINE: the untouched base model on the test set
        base_metrics = report(predict(test), 'base')
        """),
        code("""
        # 8. Add LoRA adapters (rank 16) - only these small matrices are trained; the 4-bit base stays frozen
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=16, lora_dropout=0, bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing='unsloth', random_state=42)
        model.print_trainable_parameters()
        """),
        code("""
        # 9. Chat-formatted training data; loss only on the answer (the category), not on the prompt
        from datasets import Dataset
        def to_text(r):
            msgs = [{'role': 'user', 'content': build_prompt(r['input'])}, {'role': 'assistant', 'content': r['label']}]
            return {'text': tokenizer.apply_chat_template(msgs, tokenize=False)}
        train_ds = Dataset.from_list(train).map(to_text)
        val_ds = Dataset.from_list(val).map(to_text)
        print(train_ds[0]['text'][-300:])
        """),
        code("""
        # 10. Train (1-3 epochs; ~10-15 min on a T4). Checkpoints go to Drive; re-running resumes.
        import glob
        from trl import SFTTrainer, SFTConfig
        from unsloth.chat_templates import train_on_responses_only

        FastLanguageModel.for_training(model)
        tokenizer.padding_side = 'right'
        trainer = SFTTrainer(
            model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=val_ds,
            args=SFTConfig(
                dataset_text_field='text', max_seq_length=MAX_LEN, output_dir=f'{WORK}/checkpoints',
                per_device_train_batch_size=8, gradient_accumulation_steps=2, num_train_epochs=2,
                learning_rate=2e-4, lr_scheduler_type='linear', warmup_steps=10, weight_decay=0.01,
                optim='adamw_8bit', logging_steps=10, eval_strategy='steps', eval_steps=50,
                save_strategy='steps', save_steps=50, save_total_limit=2, seed=42,
                fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(), report_to='none'))
        trainer = train_on_responses_only(trainer, instruction_part='<|im_start|>user\\n',
                                          response_part='<|im_start|>assistant\\n')
        resume = bool(glob.glob(f'{WORK}/checkpoints/checkpoint-*'))
        stats = trainer.train(resume_from_checkpoint=resume)
        model.save_pretrained(f'{WORK}/lora_adapter'); tokenizer.save_pretrained(f'{WORK}/lora_adapter')
        print(stats)
        """),
        code("""
        # 11. FINE-TUNED: same test set, same metrics
        tuned_metrics = report(predict(test), 'tuned')
        import pandas as pd
        print(pd.DataFrame({'base': base_metrics, 'fine-tuned': tuned_metrics}).loc[['accuracy', 'macro_f1']])
        json.dump({'base': base_metrics, 'tuned': tuned_metrics, 'train_examples': len(train),
                   'test_examples': len(test), 'base_model': BASE, 'lora_r': 16, 'epochs': 2},
                  open(f'{WORK}/results.json', 'w'), indent=2)
        """),
        code("""
        # 12. Confusion matrix of the fine-tuned model (which categories still get mixed up)
        import matplotlib.pyplot as plt
        labels = tuned_metrics['labels'] + ['unparseable']
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(tuned_metrics['confusion'], cmap='Blues')
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha='right'); ax.set_yticks(range(len(labels)), labels)
        for i, row in enumerate(tuned_metrics['confusion']):
            for j, v in enumerate(row):
                if v: ax.text(j, i, v, ha='center', va='center', fontsize=8)
        ax.set_xlabel('predicted'); ax.set_ylabel('gold'); ax.set_title('Fine-tuned classifier, test set')
        plt.tight_layout(); plt.savefig(f'{WORK}/confusion_matrix.png', dpi=150); plt.show()
        """),
        md("""
        ### 13. Publish to the Hugging Face Hub (free, public repo)
        Create a **write** token at https://huggingface.co/settings/tokens and add it as a Colab secret named `HF_TOKEN`
        (key icon in the left sidebar). Then fill in your username below. Edit `MODEL_CARD.md` from the repo with the
        numbers printed above before uploading it (the cell uploads it if the repo was cloned).
        """),
        code("""
        from google.colab import userdata
        HF_USER = ''  # your Hugging Face username
        HF_REPO = f'{HF_USER}/logsage-log-classifier-qwen2.5-1.5b-lora'
        token = userdata.get('HF_TOKEN')
        model.push_to_hub(HF_REPO, token=token)
        tokenizer.push_to_hub(HF_REPO, token=token)
        if os.path.exists('/content/logsage/finetune/MODEL_CARD.md'):
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj='/content/logsage/finetune/MODEL_CARD.md', path_in_repo='README.md',
                                repo_id=HF_REPO, token=token)
        print('https://huggingface.co/' + HF_REPO)
        """),
        md("""
        ### 14. Export GGUF for Ollama (so LogSage's `classify_error` tool can call the fine-tuned model locally)
        Download the `.gguf` file into the repo's `finetune/` folder, then on your machine:
        ```
        ollama create logsage-classifier -f finetune/Modelfile
        ```
        and set `CLASSIFIER_OLLAMA_MODEL=logsage-classifier` in `.env`.
        """),
        code("""
        # The export needs ~8 GB of scratch space (16-bit merge + f16 GGUF + quant); a free Drive often has less.
        # Build on Colab's local disk, then copy only the final ~1 GB file to Drive.
        import shutil
        model.save_pretrained_gguf('/content/gguf', tokenizer, quantization_method='q4_k_m')
        found = [p for p in glob.glob('/content/**/*.gguf', recursive=True) if 'q4_k_m' in p.lower()]
        os.makedirs(f'{WORK}/gguf', exist_ok=True)
        dest = f'{WORK}/gguf/logsage-classifier.Q4_K_M.gguf'
        shutil.copy(found[0], dest)
        print('saved:', dest, round(os.path.getsize(dest) / 1e9, 2), 'GB')
        # optional: model.push_to_hub_gguf(HF_REPO + '-gguf', tokenizer, quantization_method='q4_k_m', token=token)
        """),
    ]


def main() -> None:
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
