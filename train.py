#!/usr/bin/env python3
"""LoRA SFT of Qwen2.5-0.5B-Instruct on the 500-example GSM8K slice — CPU run.

Design notes (why this size, why this compute):
  * Base model Qwen/Qwen2.5-0.5B-Instruct, Apache-2.0 (verified 2026-12-09).
    0.5B params in fp32 is ~2 GB of weights, which fits a 7 GB GitHub
    Actions runner together with activations when gradient checkpointing is
    on. A 1.5B model would need ~6 GB of weights alone and is too risky on
    that runner; a 7B/32B model is out of the question on free CPU.
  * LoRA (r=8) keeps optimizer state tiny: only ~0.7M trainable params.
  * 500 examples, 1 epoch, effective batch 8 -> 63 optimizer steps.
    Rough FLOP estimate: ~3.6e14 (incl. checkpointing recompute), i.e.
    roughly 1-3.5 h on 2-4 CPU cores. Not measured yet; the workflow has a
    300-minute timeout and the run log must record the real duration.
  * Honest scope: this is a proof-of-concept pipeline run. A 0.5B LoRA on
    500 examples is NOT expected to move GSM8K accuracy much; it proves the
    data -> train -> eval loop end to end and yields measured before/after
    numbers (see eval.py). Real capability gains need GPU (Kaggle/Colab)
    and a bigger model — that is a separate, explicit decision.

Usage (in the GitHub Actions workflow or locally with torch installed):
    python3 train.py --config config.json --data data/gsm8k_sft_500.jsonl \
        --out runs/sft-v1

Outputs:
    runs/sft-v1/adapter/  (LoRA adapter + tokenizer)
    runs/sft-v1/train_log.json
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import Dataset

SYSTEM_EOS = "<|im_end|>"


class SFTDataset(Dataset):
    def __init__(self, path, tokenizer, max_len):
        self.rows = []
        self.dropped = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                msgs = rec["messages"]
                prompt = tokenizer.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True
                )
                completion = msgs[-1]["content"] + SYSTEM_EOS
                p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
                input_ids = p_ids + c_ids
                if len(input_ids) > max_len:
                    self.dropped += 1
                    continue
                labels = [-100] * len(p_ids) + c_ids
                self.rows.append((input_ids, labels))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, labels = self.rows[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--data", default="data/gsm8k_sft_500.jsonl")
    ap.add_argument("--out", default="runs/sft-v1")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    torch.set_num_threads(os.cpu_count() or 2)
    t0 = time.time()
    print(f"CPUs: {os.cpu_count()}  torch {torch.__version__}", flush=True)

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model

    base = cfg["base_model"]
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    print(f"base params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M",
          flush=True)

    lora_cfg = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    # Gradient checkpointing + LoRA needs input grads enabled; peft does not
    # guarantee this on its own, so set it explicitly (harmless if already on).
    model.enable_input_require_grads()

    tr = cfg["training"]
    ds = SFTDataset(args.data, tok, tr["max_len"])
    print(f"train examples: {len(ds)}  dropped(>{tr['max_len']} tok): "
          f"{ds.dropped}", flush=True)

    # warmup_ratio is not accepted by the installed transformers
    # (runs #3/#4: TrainingArguments rejects it), so convert it to
    # warmup_steps, which every transformers version accepts.
    _eff = tr.get("effective_batch", tr["per_device_batch"] * tr["grad_accum"])
    _total_steps = max(1, (len(ds) * tr["epochs"] + _eff - 1) // _eff)
    warmup_steps = int(_total_steps * tr.get("warmup_ratio", 0.0))

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=tr["per_device_batch"],
        gradient_accumulation_steps=tr["grad_accum"],
        num_train_epochs=tr["epochs"],
        learning_rate=tr["lr"],
        lr_scheduler_type=tr["scheduler"],
        warmup_steps=warmup_steps,
        max_grad_norm=tr["max_grad_norm"],
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        seed=tr["seed"],
        dataloader_num_workers=0,
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )
    result = trainer.train()
    print(f"train loss: {result.training_loss:.4f}  "
          f"steps: {result.global_step}", flush=True)

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    log = {
        "run": cfg["run_name"],
        "base_model": base,
        "train_loss": result.training_loss,
        "global_step": result.global_step,
        "train_examples": len(ds),
        "dropped": ds.dropped,
        "seconds": round(time.time() - t0, 1),
        "cpus": os.cpu_count(),
        "config": cfg,
    }
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
