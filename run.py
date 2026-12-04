"""Run a batch of experiments: quantize -> evaluate on GSM8K -> delete the model.

Each finished run is a row in results/results.csv (accuracy) and results/quant_log.csv
(self-check). Runs already in results.csv are skipped, so a stopped batch can simply be
started again.

Example (Day 2):
    python run.py --methods rtn --bits 3 4
    python run.py --methods gptq awq --bits 3 --sources S1 S2 --seeds 0
"""
import argparse, csv, os, shutil, subprocess, sys

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def done_runs(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["method"], r["bits"], r["source"], r["seed"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--bits", nargs="+", default=["3"])
    ap.add_argument("--sources", nargs="+", default=["S1"])
    ap.add_argument("--seeds", nargs="+", default=["0"])
    ap.add_argument("--pool_dir", default="pools", help="folder with S3.jsonl and S4.jsonl")
    ap.add_argument("--limit", default="0", help="evaluate on the first N problems (0 = all)")
    ap.add_argument("--out", default=None, help="results folder (default: results)")
    ap.add_argument("--tmp", default="/kaggle/tmp/qmodel" if os.path.isdir("/kaggle") else "/tmp/qmodel")
    a = ap.parse_args()

    runs = []
    for m in a.methods:
        for b in a.bits:
            if m == "rtn":  # no calibration data
                runs.append((m, b, "-", "-"))
                continue
            for s in a.sources:
                for seed in a.seeds:
                    runs.append((m, b, s, seed))

    out = a.out or ("results" if a.limit == "0" else f"results_limit{a.limit}")
    for i, (m, b, s, seed) in enumerate(runs, 1):
        if (m, b, s, seed) in done_runs(os.path.join(out, "results.csv")):
            print(f"[{i}/{len(runs)}] {m} {b}-bit {s} seed {seed}: already done, skipping")
            continue
        print(f"\n[{i}/{len(runs)}] {m} {b}-bit, source {s}, seed {seed}", flush=True)
        q = [sys.executable, "quantize.py", "--model", a.model, "--method", m, "--bits", b,
             "--out", a.tmp, "--log", os.path.join(out, "quant_log.csv")]
        if m != "rtn":
            q += ["--source", s, "--seed", seed]
            if s in ("S3", "S4"):
                q += ["--pool", os.path.join(a.pool_dir, f"{s}.jsonl")]
        subprocess.run(q, check=True)
        subprocess.run([sys.executable, "eval_gsm8k.py", "--model", a.tmp, "--name", a.model,
                        "--method", m, "--bits", b, "--source", s, "--seed", seed,
                        "--limit", a.limit, "--out", out], check=True)
        shutil.rmtree(a.tmp, ignore_errors=True)  # a 1.5B model is ~3 GB; keep the disk free


if __name__ == "__main__":
    main()
