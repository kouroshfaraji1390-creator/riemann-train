#!/usr/bin/env python3
"""LoRA SFT for the Riemann 10k stage — Google Colab free-T4 run.

Adapted from v2/train.py (same pipeline, same LoRA, same eval contract).
Differences from the Actions-CPU scripts — all Colab-driven:

  * Device is automatic: CUDA when a GPU is attached (the notebook asserts
    this first), CPU otherwise (slow fallback, never used for the 10k run).
  * Precision is automatic: bf16 only when the GPU supports it
    (torch.cuda.is_bf16_supported()). A T4 (Turing, sm75) has NO native
    bf16 tensor cores, so on a free T4 this run uses fp16 mixed precision.
    Picking bf16 on a T4 would silently run slow or fail; the script prints
    exactly which dtype it chose and why.
  * Optimizer: adamw_torch_fused on CUDA, adamw_torch on CPU.
  * Checkpoints: every save_steps (config), FULL checkpoints (adapter +
    optimizer state) so a resume after a Colab disconnect is exact, not
    approximate. save_total_limit keeps the newest few on Drive.
  * Resume: --resume auto | <path> | none. "auto" picks the newest
    checkpoint-* under --out (the Drive run dir), so re-running the
    notebook cell after a disconnect continues the same run.
  * Output goes to the Drive run dir (the notebook passes a Drive path),
    so a deleted Colab VM loses nothing. The run log records device, GPU,
    dtype, throughput and the resume point.
  * Data format: accepts BOTH record shapes — v1/v2 {"messages": [...]}
    and the hard-10k {"question": ..., "answer": ...} shape. The converter
    (normalize_record, stdlib-only) builds the same chat messages with the
    same SYSTEM_PROMPT; answers are used verbatim, never rewritten.

Config: colab/config-10k.json (base Qwen2.5-1.5B-Instruct, LoRA r=16,
lr 1e-4, 1 epoch, effective batch 8, max_len 1024).

Usage (inside the Colab notebook; the notebook writes this file itself):
    python3 train_colab.py --config config-10k.json \
        --data data/sft_10k_combined.jsonl \
        --out /content/drive/MyDrive/riemann-train/runs/sft-10k-colab \
        --resume auto

Outputs (in --out, on Drive):
    adapter/  (final LoRA adapter + tokenizer)
    train_log.json
    checkpoint-*/  (full checkpoints, newest few kept)
"""
import argparse
import json
import os
import re
import sys
import time

import torch
from torch.utils.data import Dataset

SYSTEM_EOS = "<|im_end|>"
SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step "
    "and finish with: The answer is \\boxed{...}"
)


def normalize_record(rec, system_prompt=SYSTEM_PROMPT):
    """Return a chat-messages list for one SFT record, or None if unusable.

    Pure stdlib (no torch) so it can be unit-tested without a GPU box.
    Accepts both shapes used by this project:
      * {"messages": [{"role": ...}, ...]} — v1/v2 GSM8K + NuminaMath slice.
      * {"question": ..., "answer": ...} — hard_10k.jsonl (MATH L5, Lean
        proofs, miniF2F, NuminaMath-CoT, Kourosh's verified book items).
    The answer is used verbatim; nothing is rewritten or invented.
    """
    if not isinstance(rec, dict):
        return None
    msgs = rec.get("messages")
    if msgs:
        if (not isinstance(msgs, list) or len(msgs) < 2
                or msgs[-1].get("role") != "assistant"
                or not str(msgs[-1].get("content") or "").strip()):
            return None
        return msgs
    q = (rec.get("question") or "").strip()
    a = (rec.get("answer") or "").strip()
    if not q or not a:
        return None
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": q},
        {"role": "assistant", "content": a},
    ]


class SFTDataset(Dataset):
    def __init__(self, path, tokenizer, max_len):
        self.rows = []
        self.dropped = 0
        self.total_tokens = 0
        self.by_format = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fmt = "messages" if rec.get("messages") else "question/answer"
                msgs = normalize_record(rec)
                if msgs is None:
                    self.dropped += 1
                    continue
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
                self.total_tokens += len(input_ids)
                self.by_format[fmt] = self.by_format.get(fmt, 0) + 1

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


def pick_dtype():
    """Return (torch_dtype, bf16_flag, fp16_flag, device_note)."""
    if not torch.cuda.is_available():
        return torch.float32, False, False, "cpu (no CUDA — slow fallback)"
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, True, False, "cuda bf16 (native support)"
    # T4 (Turing) has no native bf16 tensor cores: fp16 is the fast path.
    return torch.float16, False, True, "cuda fp16 (T4: no native bf16)"


def latest_checkpoint(out_dir):
    best, best_step = None, -1
    if not os.path.isdir(out_dir):
        return None
    for name in os.listdir(out_dir):
        m = re.match(r"checkpoint-(\d+)$", name)
        if m and int(m.group(1)) > best_step:
            best_step = int(m.group(1))
            best = os.path.join(out_dir, name)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config-10k.json")
    ap.add_argument("--data", default="data/sft_10k_combined.jsonl")
    ap.add_argument("--out", default="runs/sft-10k-colab")
    ap.add_argument("--resume", default="auto",
                    help="'auto' = newest checkpoint under --out, "
                         "'none' = fresh run, or a checkpoint path")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    t0 = time.time()
    has_cuda = torch.cuda.is_available()
    dtype, use_bf16, use_fp16, device_note = pick_dtype()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "none"
    gpu_vram = (torch.cuda.get_device_properties(0).total_memory / 2**30
                if has_cuda else 0.0)
    print(f"device: {device_note} | gpu: {gpu_name} | vram: {gpu_vram:.1f} GB "
          f"| dtype: {dtype} | torch {torch.__version__}", flush=True)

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

    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=dtype,
        attn_implementation="sdpa" if has_cuda else "eager",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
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
    max_len = args.max_len or tr["max_len"]
    epochs = args.epochs if args.epochs is not None else tr["epochs"]
    ds = SFTDataset(args.data, tok, max_len)
    print(f"train examples: {len(ds)}  dropped(>{max_len} tok / unusable): "
          f"{ds.dropped}  by_format: {ds.by_format}", flush=True)
    if len(ds) == 0:
        print("ERROR: no usable training examples — check the data file.",
              flush=True)
        return 2

    resume_from = None
    if args.resume == "auto":
        resume_from = latest_checkpoint(args.out)
    elif args.resume not in ("none", ""):
        resume_from = args.resume
    if resume_from:
        print(f"resuming from checkpoint: {resume_from}", flush=True)
    else:
        print("fresh run (no checkpoint resume)", flush=True)

    # warmup_ratio is not accepted by the installed transformers
    # (v1 runs #3/#4: TrainingArguments rejects it), so convert it to
    # warmup_steps, which every transformers version accepts.
    _eff = tr.get("effective_batch", tr["per_device_batch"] * tr["grad_accum"])
    _total_steps = max(1, (len(ds) * epochs + _eff - 1) // _eff)
    warmup_steps = int(_total_steps * tr.get("warmup_ratio", 0.0))

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=tr["per_device_batch"],
        gradient_accumulation_steps=tr["grad_accum"],
        num_train_epochs=epochs,
        learning_rate=tr["lr"],
        lr_scheduler_type=tr["scheduler"],
        warmup_steps=warmup_steps,
        max_grad_norm=tr["max_grad_norm"],
        logging_steps=10,
        save_strategy=tr.get("save_strategy", "steps"),
        save_steps=tr.get("save_steps", 50),
        save_total_limit=tr.get("save_total_limit", 3),
        save_only_model=False,  # full checkpoints: exact resume after disconnect
        bf16=use_bf16,
        fp16=use_fp16,
        optim="adamw_torch_fused" if has_cuda else "adamw_torch",
        report_to=[],
        seed=tr["seed"],
        dataloader_num_workers=0,
        dataloader_pin_memory=has_cuda,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )
    result = trainer.train(resume_from_checkpoint=resume_from)
    print(f"train loss: {result.training_loss:.4f}  "
          f"steps: {result.global_step}", flush=True)

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    seconds = time.time() - t0
    log = {
        "run": cfg["run_name"],
        "base_model": base,
        "train_loss": result.training_loss,
        "global_step": result.global_step,
        "train_examples": len(ds),
        "train_tokens": ds.total_tokens,
        "dropped": ds.dropped,
        "by_format": ds.by_format,
        "seconds": round(seconds, 1),
        "examples_per_sec": round(len(ds) * epochs / max(seconds, 1), 2),
        "device": device_note,
        "gpu": gpu_name,
        "gpu_vram_gb": round(gpu_vram, 1),
        "dtype": str(dtype),
        "resumed_from": resume_from,
        "config": cfg,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
