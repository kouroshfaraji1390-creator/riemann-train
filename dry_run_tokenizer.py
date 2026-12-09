#!/usr/bin/env python3
"""Local dry-run: tokenize the SFT slice exactly like train.py does and
report length stats. Needs only transformers (tokenizer) — no torch, no
model weights. Used to validate the data path and pick max_len before the
real run on GitHub Actions CPU.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    lens = []
    n = 0
    with open(os.path.join(HERE, "data", "gsm8k_sft_500.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            msgs = rec["messages"]
            prompt = tok.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            completion = msgs[-1]["content"] + "<|im_end|>"
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            c = tok(completion, add_special_tokens=False)["input_ids"]
            lens.append(len(p) + len(c))
            n += 1
    lens.sort()
    mean = sum(lens) / len(lens)
    p50 = lens[len(lens) // 2]
    p95 = lens[int(len(lens) * 0.95)]
    mx = lens[-1]
    over512 = sum(1 for x in lens if x > 512)
    over384 = sum(1 for x in lens if x > 384)
    print(f"examples: {n}")
    print(f"tokens (prompt+completion): mean={mean:.0f} p50={p50} p95={p95} max={mx}")
    print(f"over 512 tokens: {over512} ({100*over512/n:.1f}%)")
    print(f"over 384 tokens: {over384} ({100*over384/n:.1f}%)")
    # Show one full rendered prompt for eyeball check.
    with open(os.path.join(HERE, "data", "gsm8k_sft_500.jsonl")) as f:
        rec = json.loads(f.readline())
    print("--- sample prompt (rendered) ---")
    print(tok.apply_chat_template(
        rec["messages"][:-1], tokenize=False, add_generation_prompt=True))
    print("--- sample completion ---")
    print(rec["messages"][-1]["content"][:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
