# Launch guide — Riemann 100k training run (Google Colab, free T4)

**Status: READY TO LAUNCH. Nothing has run yet — no training, no numbers.**

This is the 100k stage: LoRA SFT of Qwen2.5-1.5B-Instruct on ~100,500
examples (the hard-100k dataset + 500 GSM8K replay), 1 epoch, on a free
Colab T4. Same LoRA config and same ship-gate as v2 — the stage isolates
the DATA scaling effect. The v1 Actions-CPU run proved the pipeline
(train_loss 0.5369) but did NOT improve accuracy (BASE 3/20, TUNED 3/20 —
v1 does not ship); this stage is where a real accuracy jump is expected.

## 0. What must be true before launch

- [ ] All 12 dataset chunks are pushed to the public repo
      `kouroshfaraji1390-creator/riemann-train` (branch `main`):
      `data/hard_100k.chunk01.jsonl` … `chunk12.jsonl` (8,334 lines
      each, last 8,326; max ~21.8 MB; total 100,000 lines). The merged
      file is 202 MB — GitHub's web upload caps at 25 MB/file (git push
      allows 100 MB) — so it is NEVER pushed whole; the notebook
      reassembles the 12 chunks and asserts 100,000 lines, failing
      fast if a chunk is missing.
- [ ] This notebook (`riemann-train-colab.ipynb`) is in the repo under
      `colab/` (pushed by the same browser route as the v1 files), OR
      uploaded to Google Drive and opened with Colab.
- [ ] The Google account has ~10 GB free Drive space. Full checkpoints
      of a 1.5B model are ~3 GB each and 3 are kept
      (`save_total_limit: 3`); the adapter + logs are small beside that.
      (Estimate — the run records the real sizes in train_log.json.)
- [ ] Nothing is paid: no Colab Pro, no compute units, no card.

## 1. Launch (browser, ~5 minutes of clicking)

1. Open the notebook in Colab:
   `https://colab.research.google.com/github/kouroshfaraji1390-creator/riemann-train/blob/main/colab/riemann-train-colab.ipynb`
   (or open the uploaded copy from Drive).
2. **Runtime → Change runtime type → Hardware accelerator = T4 GPU**
   → Save. (If the menu offers only "GPU" without a type, take it and
   confirm the attached GPU with the env-check cell — it prints the name.)
3. **Runtime → Run all.** Then watch the cells in order:
   - CONFIG: prints the run dir on Drive.
   - Env check: prints the GPU name/VRAM and asserts a GPU is attached.
     If it fails, see §4 (no GPU).
   - Mount Drive: approve the Google Drive permission prompt.
   - Install: ~2–5 min (transformers/peft/datasets/accelerate/jinja2).
     Do NOT install torch — Colab already ships a CUDA build.
   - Fetch data: clones/pulls the repo, reassembles the 3 parts into
     `hard_100k.jsonl` (asserts 100,000 lines), combines it with the
     500 GSM8K replay examples, prints counts.
   - Train: ~9–18 h pure compute, across MULTIPLE sessions (12 h cap).
     Checkpoints land in Drive every 50 steps.
   - Eval: ~15 min on GPU. Base vs tuned on the same GSM8K-20 + fixed-3.
   - Summary: prints train loss, both GSM8K-20 numbers, the ship-gate
     verdict, and the Drive paths.
4. **Keep the browser tab open while a session runs.** The free tier has
   NO background execution: closing the tab stops the run (the VM is
   deleted; the Drive files survive, so the run is resumable — see §3).

## 2. Honest time estimate (100k run)

- Data: ~100,500 examples × ~500 tokens ≈ 52M tokens (estimate — the
  real token count is recorded in `train_log.json` by the run itself).
- FLOPs ≈ 8 × 1.54e9 × 5.2e7 ≈ 6.4e17. On a free T4 in fp16 at a
  realistic 10–20 TFLOPS effective for small-model LoRA with gradient
  checkpointing: **~9–18 h pure training compute**, +~15 min GPU eval,
  +~10 min setup per session → **MULTIPLE Colab sessions over a few
  days** (12 h session cap; checkpoints on Google Drive every 50 steps,
  resume auto on re-run). If Colab assigns no GPU, see §4 — retry later,
  do not silently fall back to CPU (the CPU path for this data is
  ~70 days and Kourosh explicitly rejected waiting a week).

## 3. Progress check + disconnect / resume

**Progress:** the train cell prints loss every 10 steps plus an ETA;
checkpoints `checkpoint-50`, `checkpoint-100`, … appear in Drive at
`MyDrive/riemann-train/runs/sft-100k-colab/`.

**If the session disconnects (idle timeout, 12 h cap, browser closed,
GPU reclaimed):**
1. Reopen the notebook (same Google account, same Drive).
2. Runtime → Change runtime type → T4 GPU again.
3. Runtime → **Run all**. The train cell finds the newest
   `checkpoint-*` in the Drive run folder and continues from there
   (`--resume auto`, full checkpoints = exact resume, optimizer state
   included). Completed steps are NOT repeated.
4. If the eval cell already ran once, it simply re-runs (a few minutes).

**When it finishes:** copy `train_loss`, the two GSM8K-20 numbers, the
fixed-question checks and the real token count from
`MyDrive/riemann-train/runs/sft-100k-colab/{train_log.json, eval.json}`
into `training/RUNLOG.md`. Then apply the ship-gate (§5) before
deciding whether the adapter ships.

## 4. Troubleshooting

| Symptom | What it means | What to do |
|---|---|---|
| Env-check cell fails: "NO GPU ATTACHED" | Colab gave a CPU-only runtime | Runtime → Change runtime type → T4 GPU, Run all again. If it still fails, the free GPU pool is busy — retry in a few hours / early morning UTC. |
| "You cannot currently connect to a GPU due to usage limits" | Free GPU allowance used up for now | Wait. Google does not say how long (users report a day to a few days). Do NOT use extra accounts to work around limits — the Colab FAQ forbids it. Fallback if this persists for days: report back; do NOT start a CPU run without a new decision. |
| Reassembly assert fails (not 100,000 lines) | A dataset chunk is missing or truncated in the repo | Check the 12 chunk files are all present in the repo (`data/hard_100k.chunk01..chunk12.jsonl`); re-push the bad chunk and Run all again. |
| `drive.mount()` times out | Drive hiccup / too many items in My Drive root | Retry the cell; keep the run folder small (few files, not thousands). |
| Pip install fails | Transient network / version clash | Re-run the install cell; if a package pins a bad version, report the exact error. |
| CUDA out of memory | Batch too big for this GPU | In CONFIG set `MAX_LEN = 768` (drops the longest items — the log reports how many) or edit `config-100k.json` per_device_batch 4 → 2, rebuild the notebook, relaunch. |
| Session hits the 12 h cap mid-run | Free-tier max lifetime | Resume via §3 — checkpoints make this a non-event for a multi-session run. |
| Train loss is NaN / explodes | fp16 instability (rare at lr 1e-4) | Stop, report the log. Do not silently re-run with a different lr — that changes the stage. |

## 5. Ship-gate (decides whether the adapter ships)

The stage ships **only if ALL of these hold** (numbers from `eval.json`):
1. Tuned GSM8K-20 **>** base GSM8K-20 in this run, AND
2. Tuned GSM8K-20 **>** the previous stage's MEASURED GSM8K-20 in
   `RUNLOG.md` (v1 measured 3/20 — not hopes), AND
3. Both numeric fixed questions still correct.
MATH-500-10 is diagnostic only (n=10, file optional). If the gate
fails, the adapter does NOT ship — the log says why, and the next
stage is redesigned instead of declared a win.

## 6. What this launch does NOT do

- No payment, no Colab Pro, no compute units, no card.
- No multi-account tricks, no SSH/remote-control of the runtime, no
  background-execution workarounds (all forbidden by the Colab FAQ).
- No training run is launched from this repo/VM — the run starts only
  when the notebook is opened in Colab and Run all is pressed.
- No silent fallback to Actions CPU for the 100k run (that would be
  ~70 days). The v1 Actions-CPU run stays the pipeline proof.
