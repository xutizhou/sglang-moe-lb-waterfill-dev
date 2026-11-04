"""python3 summarize.py <out dir> <arm> [<arm> ...]
ms/step per arm (best of the 2 measured repeats per batch, mean over rounds) and the two demo deltas."""
import glob
import json
import os
import sys
from collections import defaultdict

out, arms = sys.argv[1], sys.argv[2:]
tab = {}
for arm in arms:
    per_b = defaultdict(list)
    for log in sorted(glob.glob(os.path.join(out, f"{arm}_r*", "bench.log"))):
        best = {}
        for line in open(log):
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if r["warmup"] or not r["window"]:
                continue
            b = r["batch"] // 8
            best[b] = min(best.get(b, 1e9), r["window"]["equivalent_step_ms"])
        for b, v in best.items():
            per_b[b].append(v)
    if per_b:
        tab[arm] = {b: sum(v) / len(v) for b, v in per_b.items()}
if not tab:
    sys.exit("no results")
bs = sorted({b for t in tab.values() for b in t})
fmt = lambda xs: " | ".join(xs)
print("ms/step (decode, DSv3 FP8, H20 EP8), requests per rank:", bs)
print(f"| arm | {fmt(str(b) for b in bs)} |")
print("|---" * (len(bs) + 1) + "|")
for arm, t in tab.items():
    print(f"| {arm} | {fmt(f'{t[b]:.2f}' if b in t else '-' for b in bs)} |")
for a, base in (("twf_fix", "static_fix"), ("eplb_twf_fix", "eplb_static_fix"), ("eplb_twf_fix", "eplb_static_orig")):
    if a in tab and base in tab:
        print(f"| {a} - {base} | {fmt(f'{tab[a][b] - tab[base][b]:+.2f}' if b in tab[a] and b in tab[base] else '-' for b in bs)} |")
