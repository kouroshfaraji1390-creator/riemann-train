#!/usr/bin/env python3
"""Before/after eval for the Riemann CPU training run.

Loads the base model and then the LoRA adapter (sequentially, to stay in
RAM) and greedily generates answers for:
  * 20 fixed GSM8K test items (data/gsm8k_eval_20.jsonl) -> exact-match
    accuracy on the \\boxed{} answer, before vs after. n=20 is small; the
    number is reported with its n, never inflated.
  * 3 fixed questions (data/fixed_questions.jsonl) -> verbatim outputs
    recorded; the two with numeric answers are auto-checked, the proof is
    for a human to read.

Usage:
    python3 eval.py --config config.json --adapter runs/sft-v1/adapter \
        --out runs/sft-v1/eval.json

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


@torch.no_grad()
def generate(model, tok, question, max_new=256):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    ids = tok(prompt, return_tensors="pt")
    out = model.generate(
        **ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def run_pass(model, tok, items, fixed):
    results = []
    correct = 0
    for it in items:
        t0 = time.time()
        text = generate(model, tok, it["question"])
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
        text = generate(model, tok, q["question"])
        got = extract_boxed(text)
        check = None
        if q.get("check") == "exact-int" and q.get("expected") is not None:
            check = got == norm(str(q["expected"]))
        fixed_out.append({
            "id": q["id"], "expected": q.get("expected"), "got": got,
            "check": check, "output": text,
        })
    return {
        "gsm8k_n": len(items),
        "gsm8k_correct": correct,
        "gsm8k_accuracy": correct / max(len(items), 1),
        "items": results,
        "fixed": fixed_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--adapter", default="runs/sft-v1/adapter")
    ap.add_argument("--out", default="runs/sft-v1/eval.json")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    torch.set_num_threads(os.cpu_count() or 2)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = cfg["base_model"]
    items = [json.loads(l) for l in open("data/gsm8k_eval_20.jsonl")]
    fixed = [json.loads(l) for l in open("data/fixed_questions.jsonl")]

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    report = {"base_model": base, "run": cfg["run_name"]}
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    model.eval()
    report["base"] = run_pass(model, tok, items, fixed)
    print(f"BASE: {report['base']['gsm8k_correct']}/"
          f"{report['base']['gsm8k_n']} correct", flush=True)
    del model

    if os.path.isdir(args.adapter):
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        report["tuned"] = run_pass(model, tok, items, fixed)
        print(f"TUNED: {report['tuned']['gsm8k_correct']}/"
              f"{report['tuned']['gsm8k_n']} correct", flush=True)
        del model
    else:
        report["tuned"] = None
        print("no adapter found; base-only eval", flush=True)

    report["eval_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"eval written -> {args.out} ({report['eval_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
