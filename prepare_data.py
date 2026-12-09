#!/usr/bin/env python3
"""Prepare the tiny SFT slice for the Riemann CPU training run.

Source: openai/gsm8k, "main" config, train split — MIT license (verified on the
Hugging Face dataset card, 2026-12-09). No other dataset is used by this run.

What it does:
  1. Loads GSM8K train (7,473 examples), shuffles with seed 42, takes 500.
  2. Cleans each solution: strips <<...>> calculator annotations and converts
     the final "#### N" line into "The answer is \\boxed{N}." so the trained
     model emits the same boxed format the Riemann orchestrator extracts.
  3. Writes chat-format JSONL (system/user/assistant) for SFT.
  4. Writes a fixed 20-item eval slice from the GSM8K *test* split (first 20,
     deterministic order, never used for training) plus 3 fixed questions.

Outputs (committed to the repo so the Actions run does not re-download):
  data/gsm8k_sft_500.jsonl
  data/gsm8k_eval_20.jsonl
  data/fixed_questions.jsonl
"""
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step "
    "and finish with: The answer is \\boxed{...}"
)
SEED = 42
N_TRAIN = 500
N_EVAL = 20

FIXED_QUESTIONS = [
    {
        "id": "fixed-mult",
        "question": "What is 1234 x 5678?",
        "expected": "7006652",
        "check": "exact-int",
    },
    {
        "id": "fixed-aime-sum",
        "question": (
            "Find the sum of all positive integers less than 1000 "
            "that are multiples of 3 or 5."
        ),
        "expected": "233168",
        "check": "exact-int",
    },
    {
        "id": "fixed-sqrt2-proof",
        "question": "Prove that the square root of 2 is irrational.",
        "expected": None,
        "check": "human-read",
    },
]


def clean_solution(raw: str):
    """Return (reasoning_text, gold_number_str)."""
    text = re.sub(r"<<[^>]*>>", "", raw)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    gold = None
    body = []
    for ln in lines:
        m = re.match(r"^####\s*(.+?)\s*$", ln)
        if m:
            gold = m.group(1).strip().replace(",", "")
        else:
            body.append(ln)
    if gold is None:
        return None, None
    solution = "\n".join(body)
    solution += f"\nThe answer is \\boxed{{{gold}}}."
    return solution, gold


def main():
    from datasets import load_dataset

    os.makedirs(DATA_DIR, exist_ok=True)

    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    idx = list(range(len(ds_train)))
    random.Random(SEED).shuffle(idx)
    chosen = idx[:N_TRAIN]

    out_path = os.path.join(DATA_DIR, "gsm8k_sft_500.jsonl")
    n_written = 0
    char_lens = []
    with open(out_path, "w", encoding="utf-8") as f:
        for i in chosen:
            ex = ds_train[i]
            solution, gold = clean_solution(ex["answer"])
            if solution is None:
                continue
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ex["question"].strip()},
                    {"role": "assistant", "content": solution},
                ],
                "gold": gold,
                "source": "gsm8k-train",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1
            char_lens.append(len(ex["question"]) + len(solution))
    print(f"SFT slice: {n_written} examples -> {out_path}")
    print(f"chars (q+solution): mean={sum(char_lens)/len(char_lens):.0f} "
          f"max={max(char_lens)}")

    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    eval_path = os.path.join(DATA_DIR, "gsm8k_eval_20.jsonl")
    with open(eval_path, "w", encoding="utf-8") as f:
        for i in range(N_EVAL):
            ex = ds_test[i]
            _, gold = clean_solution(ex["answer"])
            f.write(json.dumps({
                "id": f"gsm8k-test-{i}",
                "question": ex["question"].strip(),
                "gold": gold,
            }, ensure_ascii=False) + "\n")
    print(f"Eval slice: {N_EVAL} examples -> {eval_path}")

    fixed_path = os.path.join(DATA_DIR, "fixed_questions.jsonl")
    with open(fixed_path, "w", encoding="utf-8") as f:
        for q in FIXED_QUESTIONS:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Fixed questions: {len(FIXED_QUESTIONS)} -> {fixed_path}")


if __name__ == "__main__":
    sys.exit(main())
