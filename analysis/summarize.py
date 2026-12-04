"""Recompute the paper's tables from the result logs.

Usage:  python analysis/summarize.py   (from the repository root)
Prints mean ± sd per source, gains over WikiText2 (S1), and the paired
S3 − S4 differences with 95% t-intervals.
"""
import csv, glob, math, os, statistics as st
from collections import defaultdict

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
ROOT = os.path.join(os.path.dirname(__file__), "..", "results")

for folder in sorted(glob.glob(os.path.join(ROOT, "*"))):
    path = os.path.join(folder, "results.csv")
    if not os.path.exists(path):
        continue
    rows = list(csv.DictReader(open(path)))
    print(f"\n=== {os.path.basename(folder)} ===")
    for r in rows:
        if r["method"] in ("fp16", "rtn"):
            print(f"{r['method']:5s} {r['bits']:>2s}-bit  {float(r['accuracy']):.2f}%  (n = {r['n']})")
    acc = defaultdict(dict)  # (method, bits, source) -> {seed: accuracy}
    for r in rows:
        if r["method"] in ("gptq", "awq"):
            acc[(r["method"], r["bits"], r["source"])][r["seed"]] = float(r["accuracy"])
    for (m, b, s), d in sorted(acc.items()):
        v = list(d.values())
        sd = f" ± {st.stdev(v):.2f}" if len(v) > 1 else ""
        print(f"{m:4s} {b}-bit {s}: {st.mean(v):.2f}{sd}  (draws: {len(v)})")
    for m in ("gptq", "awq"):
        for b in sorted({k[1] for k in acc}):
            if (m, b, "S1") in acc:
                base = st.mean(acc[(m, b, "S1")].values())
                for s in ("S2", "S3", "S4"):
                    if (m, b, s) in acc:
                        print(f"{m:4s} {b}-bit {s} − S1: {st.mean(acc[(m, b, s)].values()) - base:+.2f}")
            if (m, b, "S3") in acc and (m, b, "S4") in acc:
                seeds = sorted(set(acc[(m, b, "S3")]) & set(acc[(m, b, "S4")]), key=int)
                diff = [acc[(m, b, "S3")][k] - acc[(m, b, "S4")][k] for k in seeds]
                if len(diff) > 1:
                    mu, sd = st.mean(diff), st.stdev(diff)
                    h = T95[len(diff)] * sd / math.sqrt(len(diff))
                    print(f"{m:4s} {b}-bit S3 − S4 by draw {[round(x, 2) for x in diff]}: "
                          f"mean {mu:+.2f}, 95% CI ({mu - h:+.2f}, {mu + h:+.2f})")
