#!/usr/bin/env python3
"""Before/after eval for the Riemann Colab 10k run.

Same contract as v2/eval.py — same files, same harness, same ship-gate:
  * 20 fixed GSM8K test items (data/gsm8k_eval_20.jsonl) -> exact-match
    accuracy on the \\boxed{} answer, base vs tuned. n=20 is small; the
    number is reported with its n, never inflated.
  * 3 fixed questions (data/fixed_questions.jsonl) -> verbatim outputs
    recorded; the two with numeric answers are auto-checked, the proof is
    for a human to read.
  * MATH-500-10 diagnostic (data/math500_eval_10.jsonl) ONLY if the file
    exists — it is not in the repo yet, so the notebook skips it with a
    clear note instead of failing. Diagnostic only, never the gate.

Colab differences from v2/eval.py:
  * Device/dtype are automatic (CUDA fp16 on a T4 — no native bf16 —
    or bf16 where supported, fp32 on CPU fallback).
  * --data-dir points at the cloned repo's data/ (eval files are
    byte-identical to v1/v2's).
  * Prints the ship-gate verdict: tuned GSM8K-20 must beat base GSM8K-20
    in THIS run, and the two numeric fixed questions must stay correct.
    The verdict also reminds the reader to compare against the previous
    stage's MEASURED GSM8K-20 in RUNLOG.md — a stage ships only if it
    beats the previous stage too.

Usage (inside the Colab notebook):
    python3 eval_colab.py --config config-10k.json \
        --adapter /content/drive/MyDrive/riemann-train/runs/sft-10k-colab/adapter \
        --out /content/drive/MyDrive/riemann-train/runs/sft-10k-colab/eval.json

If --adapter does not exist, only the base model is evaluated.
"""
import argparse
import json
import os
import re
import sys
import time

import torch

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step "
    "and finish with: The answer is \\boxed{...}"
)
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")


def norm(s):
    return s.strip().replace(",", "").replace(" ", "").replace("$", "")


def extract_boxed(text):
    m = BOXED_RE.findall(text)
    return norm(m[-1]) if m else None


def pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32, "cpu (no CUDA — slow fallback)"
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, "cuda bf16 (native support)"
    return torch.float16, "cuda fp16 (T4: no native bf16)"


@torch.no_grad()
def generate(model, tok, question, device, max_new=256):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    ids = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def run_pass(model, tok, items, fixed, math500, device):
    results = []
    correct = 0
    for it in items:
        t0 = time.time()
        text = generate(model, tok, it["question"], device)
        got = extract_boxed(text)
        ok = got is not None and got == norm(str(it["gold"]))
        correct += int(ok)
        results.append({
            "id": it["id"], "gold": it["gold"], "got": got,
            "correct": ok, "seconds": round(time.time() - t0, 1),
            "output": text,
        })
    fixed_out = []
    for q in fixed:
        text = generate(model, tok, q["question"], device)
        got = extract_boxed(text)
        check = None
        if q.get("check") == "exact-int" and q.get("expected") is not None:
            check = got == norm(str(q["expected"]))
        fixed_out.append({
            "id": q["id"], "expected": q.get("expected"), "got": got,
            "check": check, "output": text,
        })
    math_out, math_correct = [], 0
    for it in math500 or []:
        text = generate(model, tok, it["question"], device, max_new=384)
        got = extract_boxed(text)
        ok = got is not None and got == norm(str(it["gold"]))
        math_correct += int(ok)
        math_out.append({
            "id": it["id"], "gold": it["gold"], "got": got,
            "correct": ok, "output": text,
        })
    return {
        "gsm8k_n": len(items),
        "gsm8k_correct": correct,
        "gsm8k_accuracy": correct / max(len(items), 1),
        "items": results,
        "fixed": fixed_out,
        "math500_n": len(math500 or []),
        "math500_correct": math_correct,
        "math500_accuracy": (math_correct / max(len(math500 or []), 1)
                             if math500 else None),
        "math500_items": math_out,
    }


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config-10k.json")
    ap.add_argument("--adapter", default="runs/sft-10k-colab/adapter")
    ap.add_argument("--out", default="runs/sft-10k-colab/eval.json")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, device_note = pick_dtype()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"device: {device_note} | gpu: {gpu_name} | dtype: {dtype}",
          flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = cfg["base_model"]
    items = load_jsonl(os.path.join(args.data_dir, "gsm8k_eval_20.jsonl"))
    fixed = load_jsonl(os.path.join(args.data_dir, "fixed_questions.jsonl"))
    math500_path = os.path.join(args.data_dir, "math500_eval_10.jsonl")
    math500 = load_jsonl(math500_path) if os.path.exists(math500_path) else []
    if not math500:
        print("MATH-500-10 file not present — diagnostic skipped "
              "(ship-gate is GSM8K-20 only, unaffected).", flush=True)

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    report = {"base_model": base, "run": cfg["run_name"],
              "device": device_note, "gpu": gpu_name}
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=dtype,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
    ).to(device)
    model.eval()
    report["base"] = run_pass(model, tok, items, fixed, math500, device)
    print(f"BASE: {report['base']['gsm8k_correct']}/"
          f"{report['base']['gsm8k_n']} correct"
          + (f" | MATH-500 {report['base']['math500_correct']}/"
             f"{report['base']['math500_n']}" if math500 else ""),
          flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if os.path.isdir(args.adapter):
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=dtype,
            attn_implementation="sdpa" if device.type == "cuda" else "eager",
        ).to(device)
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        report["tuned"] = run_pass(model, tok, items, fixed, math500, device)
        print(f"TUNED: {report['tuned']['gsm8k_correct']}/"
              f"{report['tuned']['gsm8k_n']} correct"
              + (f" | MATH-500 {report['tuned']['math500_correct']}/"
                 f"{report['tuned']['math500_n']}" if math500 else ""),
              flush=True)
        del model
    else:
        report["tuned"] = None
        print("no adapter found; base-only eval", flush=True)

    report["eval_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"eval written -> {args.out} ({report['eval_seconds']}s)", flush=True)

    if report["tuned"] is not None:
        b = report["base"]["gsm8k_correct"]
        t = report["tuned"]["gsm8k_correct"]
        fixed_ok = all(
            q.get("check") in (True, None)
            for q in report["tuned"]["fixed"]
            if q.get("expected") is not None
        )
        verdict = ("SHIP (this run)" if t > b and fixed_ok
                   else "NO-SHIP (this run)")
        print(f"SHIP-GATE (this run): tuned {t}/20 vs base {b}/20, "
              f"fixed numeric correct: {fixed_ok} -> {verdict}", flush=True)
        print("Reminder: a stage ships only if it ALSO beats the previous "
              "stage's MEASURED GSM8K-20 in RUNLOG.md.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
