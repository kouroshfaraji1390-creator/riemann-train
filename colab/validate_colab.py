#!/usr/bin/env python3
"""Validate the Colab training path — stdlib only, no torch, no GPU.

Checks:
  1. py_compile passes on train_colab.py, eval_colab.py, build_notebook.py.
  2. The notebook is valid nbformat-4 JSON; every code cell is non-empty.
  3. The %%writefile payloads inside the notebook are byte-identical to
     train_colab.py / eval_colab.py / config-100k.json (no drift).
  4. normalize_record (ast-extracted from train_colab.py, run standalone)
     handles both record shapes + rejects bad records.
  5. config-100k.json parses; LoRA matches v2; run name / base model sane.
  6. The repo fetch path works: raw gsm8k_eval_20.jsonl downloads (20
     lines); the 3 hard_100k part files are expected ABSENT until pushed.

NOT validated here (stated plainly): the torch training loop, the CUDA
path, the Colab session itself. torch is not installed on this VM and the
box has ~150 MB free RAM — installing it risks OOM-killing the shared
environment. First real execution is in Colab; failures go in RUNLOG.md.

Exit code 0 = all checks passed, 1 = any failure.
Usage: python3 validate_colab.py
"""
import ast
import json
import os
import py_compile
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
REPO_RAW = ("https://raw.githubusercontent.com/kouroshfaraji1390-creator/"
            "riemann-train/main")

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))


def main():
    # 1. py_compile ------------------------------------------------------
    for f in ["train_colab.py", "eval_colab.py", "build_notebook.py"]:
        try:
            py_compile.compile(os.path.join(HERE, f), doraise=True)
            check(f"py_compile {f}", True)
        except Exception as e:  # noqa: BLE001
            check(f"py_compile {f}", False, str(e))

    # 2. notebook JSON validity ------------------------------------------
    nb_path = os.path.join(HERE, "riemann-train-colab.ipynb")
    try:
        with open(nb_path, encoding="utf-8") as f:
            nb = json.load(f)
        ok = nb.get("nbformat") == 4 and isinstance(nb.get("cells"), list)
        n_code = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")
        n_md = sum(1 for c in nb["cells"] if c.get("cell_type") == "markdown")
        nonempty = all("".join(c.get("source", [])).strip()
                       for c in nb["cells"])
        check("notebook JSON valid nbformat-4", ok and nonempty,
              f"{len(nb['cells'])} cells ({n_code} code, {n_md} markdown)")
    except Exception as e:  # noqa: BLE001
        check("notebook JSON valid nbformat-4", False, str(e))
        nb = {"cells": []}

    # 3. %%writefile payloads byte-identical to sources ------------------
    payloads = {}
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if src.startswith("%%writefile "):
            first, _, rest = src.partition("\n")
            payloads[first.split(None, 1)[1].strip()] = rest
    expected = {
        "/content/riemann-train/train_colab.py": "train_colab.py",
        "/content/riemann-train/eval_colab.py": "eval_colab.py",
        "/content/riemann-train/config-100k.json": "config-100k.json",
    }
    for nb_path_key, src_name in expected.items():
        with open(os.path.join(HERE, src_name), encoding="utf-8") as f:
            want = f.read()
        got = payloads.get(nb_path_key)
        # notebook builder stores each line with a trailing newline; the
        # last line of the file has none — normalize only the final newline.
        check(f"notebook payload == {src_name}",
              got is not None and got.rstrip("\n") == want.rstrip("\n"),
              "missing from notebook" if got is None else "")

    # 4. normalize_record behaviour (ast-extracted, torch-free) ----------
    try:
        with open(os.path.join(HERE, "train_colab.py"), encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        ns = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "normalize_record":
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             "<normalize_record>", "exec"), ns)
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT"
                    for t in node.targets):
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             "<SYSTEM_PROMPT>", "exec"), ns)
        norm = ns["normalize_record"]
        sp = ns["SYSTEM_PROMPT"]

        # (a) real v1 messages record
        with open(os.path.join(TRAINING, "data", "gsm8k_sft_500.jsonl"),
                  encoding="utf-8") as f:
            real = json.loads(f.readline())
        m = norm(real, sp)
        check("normalize: v1 messages record",
              m is not None and len(m) == 3 and m[-1]["role"] == "assistant")

        # (b) synthetic hard_100k CoT record
        cot = {"question": "Find x if x^2 = 49.",
               "answer": "x = 7 or x = -7.\nThe answer is \\boxed{7}.",
               "source": "olympiad/test", "dataset": "numina-cot"}
        m = norm(cot, sp)
        check("normalize: hard_100k CoT record",
              m is not None and m[1]["content"].startswith("Find x")
              and "boxed{7}" in m[-1]["content"])

        # (c) synthetic Lean record (no boxed answer — used verbatim)
        lean = {"question": "theorem foo : 1 + 1 = 2",
                "answer": "theorem foo : 1 + 1 = 2 := by rfl",
                "source": "formal/lean"}
        m = norm(lean, sp)
        check("normalize: Lean record (verbatim, no boxed invented)",
              m is not None and m[-1]["content"].startswith("theorem foo"))

        # (d) bad records rejected
        bad = [None, {}, {"question": "", "answer": "x"},
               {"question": "q", "answer": ""},
               {"messages": [{"role": "user", "content": "q"}]}]
        check("normalize: bad records -> None",
              all(norm(b, sp) is None for b in bad))
    except Exception as e:  # noqa: BLE001
        check("normalize_record behaviour", False, f"{type(e).__name__}: {e}")

    # 5. config-100k.json sanity -------------------------------------------
    try:
        with open(os.path.join(HERE, "config-100k.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        with open(os.path.join(TRAINING, "v2", "config.json"),
                  encoding="utf-8") as f:
            v2 = json.load(f)
        check("config-100k parses; LoRA matches v2 (r=16/a=32)",
              cfg["lora"] == v2["lora"] and cfg["lora"]["r"] == 16)
        check("config-100k base model is Qwen2.5-1.5B-Instruct",
              cfg["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct")
        check("config-100k run_name", cfg["run_name"] == "riemann-sft-100k-colab",
              cfg["run_name"])
        check("config-100k max_len 1024 (hard data is long)",
              cfg["training"]["max_len"] == 1024)
    except Exception as e:  # noqa: BLE001
        check("config-100k.json sanity", False, str(e))

    # 6. repo fetch path ----------------------------------------------------
    try:
        with urllib.request.urlopen(
                REPO_RAW + "/data/gsm8k_eval_20.jsonl", timeout=20) as r:
            body = r.read().decode()
        check("repo fetch: gsm8k_eval_20.jsonl (20 lines)",
              body.count("\n") == 20, f"{len(body)} bytes")
    except Exception as e:  # noqa: BLE001
        check("repo fetch: gsm8k_eval_20.jsonl", False, str(e))
    # The 100k dataset is stored as 3 parts (the merged file is 202 MB,
    # over GitHub's 100 MB/file limit). Pass when all 3 are present
    # ("already pushed!") or all 3 are 404 ("absent (expected)").
    _part_status = []
    for _k in (1, 2, 3):
        try:
            urllib.request.urlopen(
                REPO_RAW + f"/data/hard_100k.part{_k}.jsonl", timeout=20)
            _part_status.append("present")
        except urllib.error.HTTPError as e:
            _part_status.append("absent" if e.code == 404 else f"HTTP {e.code}")
        except Exception as e:  # noqa: BLE001
            _part_status.append(f"error: {e}")
    if all(x == "present" for x in _part_status):
        check("repo fetch: 3 hard_100k parts present", True, "already pushed!")
    elif all(x == "absent" for x in _part_status):
        check("repo fetch: 3 hard_100k parts absent (expected — dataset pending)",
              True)
    else:
        check("repo fetch: hard_100k parts (want all present or all absent)",
              False, ", ".join(_part_status))

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED:", ", ".join(failed))
    print("NOT validated here: torch training loop, CUDA path, Colab session "
          "(no torch on this VM; ~150 MB free RAM). First real run is Colab.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
