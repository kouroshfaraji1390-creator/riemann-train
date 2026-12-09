# riemann-train — free-CPU training for «ریمان»

A real, small, honest training attempt for Riemann (Kourosh's free math
solver): LoRA SFT of **Qwen2.5-0.5B-Instruct** on a **500-example slice of
GSM8K**, run on **GitHub Actions CPU** in this public repo (public repos
get free Actions minutes — no card, no paid compute, no secrets).

**This is a proof-of-concept pipeline run, not a capability jump.** A 0.5B
LoRA on 500 examples is not expected to move GSM8K accuracy much. It
proves the data → train → eval loop end to end and yields *measured*
before/after numbers. Real capability gains need GPU (Kaggle/Colab) and a
bigger model — a separate, explicit decision by Kourosh.

## What runs

1. `prepare_data.py` — GSM8K (MIT) train → 500-example chat JSONL, plus a
   fixed 20-item test slice and 3 fixed questions.
2. `train.py` — LoRA SFT (r=8), 1 epoch, effective batch 8, lr 2e-4,
   fp32 + gradient checkpointing. ~63 optimizer steps; rough estimate
   1–3.5 h on 2–4 CPU cores (not measured yet).
3. `eval.py` — greedy generation, base vs tuned: GSM8K test accuracy
   (n=20, reported with its n) + 3 fixed questions with verbatim outputs.

## Trigger

Push to `main` touching the training files, or Actions → `riemann-train` →
Run workflow. Results land as the `sft-v1` artifact (adapter +
`train_log.json` + `eval.json`) and, if the push-back step works, as
committed files under `runs/sft-v1/`. The run log is `RUNLOG.md`.

## Verified licenses (checked 2026-12-09)

| Item | License | Source |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (base model) | Apache-2.0 | HF model card + independent licence audit (0.5B is Apache-2.0; note: Qwen2.5-**3B** is research-only, deliberately avoided) |
| `openai/gsm8k` (train + eval data) | MIT | HF dataset card |
| `project-numina/NuminaMath-CoT` (not used in v1; candidate for v2) | Apache-2.0 | HF dataset card |
| `project-numina/NuminaMath-LEAN` (not used in v1; candidate for v2) | Apache-2.0 | HF dataset card |
| `internlm/Lean-Workbook` (not used in v1; candidate for v2) | Apache-2.0 | HF dataset card |

No copyrighted material is used. No dataset whose license could not be
confirmed is used.

## Why this size, why this compute

- 0.5B fp32 weights are ~2 GB: they fit a 7 GB Actions runner with
  gradient checkpointing. 1.5B would need ~6 GB of weights alone (too
  risky); 7B/32B are out of the question on free CPU.
- LoRA keeps optimizer state tiny (~0.7M trainable params).
- Kaggle GPU (30 h/week) needs phone verification — Iranian numbers did
  not receive SMS in the Blue Soul experience, so it is unreliable.
  Colab free disconnects often. GitHub Actions CPU is slow but it
  actually runs, and it is free for public repos.

## Files

- `config.json` — the full run config (single source of truth for train.py)
- `prepare_data.py`, `train.py`, `eval.py` — the pipeline
- `data/` — committed slices (small, reproducible, seed 42)
- `RUNLOG.md` — what ran, what didn't, measured numbers
- `.github/workflows/train.yml` — the Actions workflow

## What this is NOT

- Not a trained frontier model, not a replacement for the orchestrator.
- The live Riemann site keeps working off the multi-model orchestrator
  regardless of this run's outcome. If the tuned adapter does not beat
  the base on the eval, it does not ship — the eval decides.
