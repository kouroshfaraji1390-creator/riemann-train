# colab/ — Google Colab free-T4 path for the 100k stage

Kourosh's decision (2026-12-09): the big training runs go on **Google
Colab FREE GPU (T4)**, not GitHub Actions CPU — the 100k stage is ~70 days
on free CPU but ~9–18 h of pure compute on a free T4, so we are not
waiting weeks. Actions CPU stays only for the small v1/v2 proof runs.

## Files

| File | What it is |
|---|---|
| `riemann-train-colab.ipynb` | The launch artifact (13 cells). GENERATED — see below. |
| `build_notebook.py` | Builds the notebook from the real source files (stdlib only). |
| `train_colab.py` | LoRA SFT, Colab-adapted (auto device/dtype, fp16 on T4, full checkpoints, `--resume auto`, dual record format). |
| `eval_colab.py` | Before/after eval, same contract as v2 (GSM8K-20 + fixed-3; MATH-500-10 diagnostic, optional). |
| `config-100k.json` | 100k-stage config (1.5B, LoRA r=16, lr 1e-4, max_len 1024, save every 50 steps). |
| `validate_colab.py` | 17 stdlib checks (py_compile, notebook validity, payload identity, record-format tests, repo fetch). Run it after any change. |
| `LAUNCH.md` | How to launch, watch, resume, and decide the ship-gate. Read it before launching. |

## Regenerating the notebook

Never hand-edit the notebook's `%%writefile` cells — they are
byte-identical to the source files by construction. Edit the `.py` /
`.json` files, then:

```bash
python3 build_notebook.py     # rebuilds riemann-train-colab.ipynb
python3 validate_colab.py     # must print 17/17 checks passed
```

## Status (2026-12-09)

- Notebook built and validated 17/17 (see RUNLOG.md for the record).
- **Dataset ready and verified:** `data/hard_100k.jsonl`, 100,000 lines,
  0 bad JSON, schema + counts + no-leakage checked by Mozi (see
  `data/hard_100k_stats.json`). It is 202 MB, so it is stored in the
  repo as 12 chunks (`data/hard_100k.chunk01..chunk12.jsonl`, max
  ~21.8 MB each — GitHub's web upload caps at 25 MB/file); the
  notebook reassembles them and asserts 100,000 lines.
- **v1 result (Actions CPU, run #5, 2026-12-09):** pipeline proven,
  train_loss 0.5369, but BASE 3/20 = TUNED 3/20 — v1 does NOT ship.
  The 100k stage is where a real accuracy jump is expected.
- The torch training loop and the Colab session itself were NOT
  validated locally (no torch on this VM, ~150 MB free RAM) — the first
  real execution is in Colab; failures go in RUNLOG.md.
