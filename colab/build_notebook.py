#!/usr/bin/env python3
"""Build riemann-train-colab.ipynb from the real source files.

The notebook is GENERATED — never hand-edit its %%writefile cells. Edit
train_colab.py / eval_colab.py / config-100k.json and re-run this script:
    python3 build_notebook.py
The %%writefile payloads in the notebook are byte-identical to the source
files by construction (validate_colab.py checks this independently).

Stdlib only.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def md(lines):
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in lines]}


def code(lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l + "\n" for l in lines]}


def writefile_cell(path, content):
    src = ["%%writefile " + path] + content.splitlines()
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l + "\n" for l in src]}


def build():
    train_py = read("train_colab.py")
    eval_py = read("eval_colab.py")
    config_json = read("config-100k.json")

    cells = [
        md([
            "# Riemann — 100k training run (Google Colab, free T4)",
            "",
            "**What this is:** LoRA SFT of Qwen2.5-1.5B-Instruct on ~100,500",
            "examples (the hard-100k dataset + 500 GSM8K replay), 1 epoch, on a",
            "free Colab T4. Same LoRA config and same ship-gate as v2 — this",
            "stage isolates the DATA scaling effect.",
            "",
            "**How to run:** Runtime → Change runtime type → Hardware",
            "accelerator = **T4 GPU** → Runtime → **Run all**. Then watch the",
            "train cell. Everything (checkpoints, adapter, logs) is written",
            "straight to Google Drive, so a disconnect loses nothing: just",
            "open the notebook again and Run all — training auto-resumes",
            "from the newest checkpoint.",
            "",
            "**Honest limits (Colab's own FAQ, read 2026-12-09):** free",
            "resources are NOT guaranteed — GPU types vary, usage limits",
            "fluctuate and are not published, a notebook runs at most 12 h,",
            "runtimes time out when idle, and closing the browser stops",
            "execution (no background runs on the free tier). If Colab",
            "assigns no GPU, wait and retry at off-peak hours; do NOT use",
            "extra accounts to work around limits (the FAQ forbids it).",
            "Expected time: ~9–18 h pure training compute + ~15 min eval,",
            "i.e. MULTIPLE Colab sessions over a few days (12 h session cap);",
            "checkpoints on Drive every 50 steps make a disconnect recoverable.",
            "",
            "**The only cell you normally edit is the CONFIG cell below.**",
            "Full instructions: LAUNCH.md in this folder.",
        ]),
        code([
            "# ======= CONFIG — the ONLY cell you normally edit =======",
            'MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # must match config-100k.json',
            'DATA_MODE = "hard100k"  # "hard100k" = the 100k stage; "v2" = 500-example smoke test',
            'RUN_NAME = "sft-100k-colab"',
            'REPO_URL = "https://github.com/kouroshfaraji1390-creator/riemann-train.git"',
            'WORK_DIR = "/content/riemann-train"',
            'DRIVE_BASE = "/content/drive/MyDrive/riemann-train"',
            'DRIVE_RUN_DIR = f"{DRIVE_BASE}/runs/{RUN_NAME}"',
            "MAX_LEN = 1024  # hard solutions are long; v2 used 768 for short data",
            "EPOCHS = 1",
            "# =======================================================",
            "import os",
            "os.makedirs(DRIVE_BASE, exist_ok=True)",
            'print("config ok:", MODEL, "| data mode:", DATA_MODE)',
            'print("run dir (Drive):", DRIVE_RUN_DIR)',
        ]),
        code([
            "# ---- Environment check: fail fast if there is no GPU ----",
            "import subprocess, torch",
            'print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",',
            '                     "--format=csv"], capture_output=True,',
            '                     text=True).stdout)',
            'print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())',
            "if torch.cuda.is_available():",
            '    print("gpu:", torch.cuda.get_device_name(0))',
            '    print("bf16 supported:", torch.cuda.is_bf16_supported(),',
            '          "(T4: False -> the training script uses fp16)")',
            "assert torch.cuda.is_available(), (",
            '    "NO GPU ATTACHED. Runtime > Change runtime type > Hardware "',
            '    "accelerator = T4 GPU, then Runtime > Run all again. If Colab "',
            '    "says no GPU is available right now, wait and retry at off-peak "',
            '    "hours (see LAUNCH.md). Do NOT use extra accounts to work around "',
            '    "limits — the Colab FAQ forbids it.")',
        ]),
        code([
            "# ---- Mount Google Drive (checkpoints + results live here) ----",
            "from google.colab import drive",
            "drive.mount('/content/drive')",
            "print('Drive mounted')",
        ]),
        code([
            "# ---- Install dependencies (do NOT pip-install torch: Colab already",
            "# ships a CUDA build; reinstalling torch would break GPU support) ----",
            "%pip install -q transformers peft datasets accelerate jinja2",
            "import transformers, peft, datasets, accelerate",
            'print("transformers:", transformers.__version__)',
            'print("peft:", peft.__version__)',
            'print("datasets:", datasets.__version__)',
            'print("accelerate:", accelerate.__version__)',
        ]),
        code([
            "# ---- Fetch the training package + data from the public repo ----",
            "import json, os, random, subprocess, sys",
            "if os.path.isdir(os.path.join(WORK_DIR, '.git')):",
            '    subprocess.run(["git", "-C", WORK_DIR, "pull", "--ff-only"], check=True)',
            '    print("repo updated (pull)")',
            "else:",
            '    subprocess.run(["git", "clone", REPO_URL, WORK_DIR], check=True)',
            '    print("repo cloned")',
            "os.chdir(WORK_DIR)",
            "os.makedirs('data', exist_ok=True)",
            "",
            "# Eval files are byte-identical to v1/v2's and live in the repo.",
            "for _f in ['gsm8k_eval_20.jsonl', 'fixed_questions.jsonl']:",
            "    _src = os.path.join(WORK_DIR, 'data', _f)",
            "    assert os.path.exists(_src), f'missing in repo: data/{_f}'",
            "    print('eval file ok:', _f)",
            "_m = os.path.join(WORK_DIR, 'data', 'math500_eval_10.jsonl')",
            "if os.path.exists(_m):",
            "    print('MATH-500-10 diagnostic file present')",
            "else:",
            "    print('MATH-500-10 file not in repo yet — diagnostic will be skipped')",
            "",
            "if DATA_MODE == 'hard100k':",
            "    # The 100k file is 202 MB — over GitHub's 100 MB/file limit — so",
            "    # it is stored as 3 line-aligned parts and reassembled here.",
            "    _parts = [os.path.join(WORK_DIR, 'data', f'hard_100k.part{k}.jsonl')",
            "              for k in (1, 2, 3)]",
            "    for _p in _parts:",
            "        if not os.path.exists(_p):",
            "            raise RuntimeError(",
            "                f'data/{os.path.basename(_p)} is NOT in the repo yet — '",
            "                'the 100k dataset parts are still being pushed. Wait '",
            "                'until all 3 parts are pushed, then Runtime > Run all '",
            "                'again. (Or set DATA_MODE = \"v2\" for a 500-example '",
            "                'smoke test.)')",
            "    _hard = os.path.join(WORK_DIR, 'data', 'hard_100k.jsonl')",
            "    with open(_hard, 'w', encoding='utf-8') as _out:",
            "        _n = 0",
            "        for _p in _parts:",
            "            with open(_p, encoding='utf-8') as _f:",
            "                for _line in _f:",
            "                    _out.write(_line)",
            "                    _n += 1",
            "    assert _n == 100000, f'reassembled hard_100k.jsonl has {_n} lines, want 100000'",
            "    print(f'reassembled hard_100k.jsonl: {_n} lines from 3 parts')",
            "    _recs, _by_src = [], {}",
            "    for _path in [_hard, os.path.join(WORK_DIR, 'data', 'gsm8k_sft_500.jsonl')]:",
            "        with open(_path, encoding='utf-8') as _f:",
            "            for _line in _f:",
            "                if _line.strip():",
            "                    _r = json.loads(_line)",
            "                    _recs.append(_r)",
            "                    _s = _r.get('source', 'gsm8k-train')",
            "                    _by_src[_s] = _by_src.get(_s, 0) + 1",
            "    random.Random(42).shuffle(_recs)",
            "    with open('data/sft_100k_combined.jsonl', 'w', encoding='utf-8') as _f:",
            "        for _r in _recs:",
            "            _f.write(json.dumps(_r, ensure_ascii=False) + '\\n')",
            "    print(f'training set: {len(_recs)} records -> data/sft_100k_combined.jsonl')",
            "    print('by source:', _by_src)",
            "elif DATA_MODE == 'v2':",
            "    print('SMOKE-TEST mode: 500 GSM8K examples only (NOT the 100k run)')",
            "    import shutil",
            "    shutil.copy(os.path.join(WORK_DIR, 'data', 'gsm8k_sft_500.jsonl'),",
            "                'data/sft_100k_combined.jsonl')",
            "else:",
            "    raise ValueError(f'unknown DATA_MODE: {DATA_MODE}')",
        ]),
        writefile_cell("/content/riemann-train/train_colab.py", train_py),
        writefile_cell("/content/riemann-train/eval_colab.py", eval_py),
        writefile_cell("/content/riemann-train/config-100k.json", config_json),
        code([
            "# ---- Train (checkpoints go straight to Drive; re-running this",
            "# cell after a disconnect auto-resumes from the newest one) ----",
            "!python3 /content/riemann-train/train_colab.py \\",
            "    --config /content/riemann-train/config-100k.json \\",
            "    --data /content/riemann-train/data/sft_100k_combined.jsonl \\",
            '    --out "$DRIVE_RUN_DIR" --resume auto \\',
            "    --max-len $MAX_LEN --epochs $EPOCHS",
        ]),
        code([
            "# ---- Eval: base vs tuned on the same GSM8K-20 + fixed-3 ----",
            "!python3 /content/riemann-train/eval_colab.py \\",
            "    --config /content/riemann-train/config-100k.json \\",
            '    --adapter "$DRIVE_RUN_DIR/adapter" \\',
            '    --out "$DRIVE_RUN_DIR/eval.json" \\',
            "    --data-dir /content/riemann-train/data",
        ]),
        code([
            "# ---- Results summary + ship-gate verdict ----",
            "import json, os",
            "_log = json.load(open(os.path.join(DRIVE_RUN_DIR, 'train_log.json')))",
            "_ev = json.load(open(os.path.join(DRIVE_RUN_DIR, 'eval.json')))",
            "print('run:', _log['run'], '| base:', _log['base_model'])",
            "print(f\"train loss: {_log['train_loss']:.4f} | steps: {_log['global_step']} | \"",
            "      f\"train examples: {_log['train_examples']} (dropped {_log['dropped']}) | \"",
            "      f\"time: {_log['seconds']/60:.1f} min | device: {_log['device']}\")",
            "print(f\"BASE  GSM8K-20: {_ev['base']['gsm8k_correct']}/{_ev['base']['gsm8k_n']}\")",
            "print(f\"TUNED GSM8K-20: {_ev['tuned']['gsm8k_correct']}/{_ev['tuned']['gsm8k_n']}\")",
            "if _ev['base']['math500_n']:",
            "    print(f\"MATH-500-10 (diagnostic): base {_ev['base']['math500_correct']}/10, \"",
            "          f\"tuned {_ev['tuned']['math500_correct']}/10\")",
            "print('adapter :', os.path.join(DRIVE_RUN_DIR, 'adapter'))",
            "print('train log:', os.path.join(DRIVE_RUN_DIR, 'train_log.json'))",
            "print('eval    :', os.path.join(DRIVE_RUN_DIR, 'eval.json'))",
            "print()",
            "print('SHIP RULE: this stage ships only if TUNED GSM8K-20 beats BOTH '",
            "      'the base number above AND the previous stage\\'s MEASURED '",
            "      'GSM8K-20 in RUNLOG.md, with the 2 numeric fixed questions '",
            "      'still correct. Report the numbers — do not round them up.')",
        ]),
        md([
            "## If the session disconnects",
            "",
            "1. Reopen this notebook in Colab (same Google account, same",
            "   Drive).",
            "2. Runtime → Change runtime type → T4 GPU again.",
            "3. Runtime → **Run all**. The train cell finds the newest",
            "   `checkpoint-*` in your Drive run folder and continues from",
            "   there (`--resume auto`) — completed steps are not repeated.",
            "4. If Colab says no GPU is available, wait and retry at",
            "   off-peak hours (early morning UTC is usually quieter).",
            "",
            "## When it finishes",
            "",
            "Copy `train_loss`, the two GSM8K-20 numbers and the fixed-question",
            "checks into `training/RUNLOG.md` (train_log.json + eval.json have",
            "them all). Then compare against the previous stage before deciding",
            "whether this adapter ships. See LAUNCH.md for the full checklist.",
        ]),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {"provenance": []},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out = os.path.join(HERE, "riemann-train-colab.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {out} ({len(cells)} cells)")
    return out


if __name__ == "__main__":
    build()
