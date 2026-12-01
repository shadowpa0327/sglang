#!/usr/bin/env python3
"""Inkling-2-Mini: Hibana's W3 checkpoint against the release checkpoint (inkling_w3_sweep.sbatch), paired by problem.

For each task and W3 arm: per-run accuracy (mean and seeds), capped answers, the accuracy of the answers that finished,
mean output tokens, mean accept length, and the difference from the release arm (same drafter, relax, sharing, cap) with a
95% interval from resampling problems (numpy default_rng(0), 4000 resamples: a rerun reproduces the file).

Usage: python inkling_w3_paired.py [OUT_DIR]   (numpy: the sglang-main env). Writes OUT_DIR/w3_paired.csv (default
runs_inkling/summary) and prints the table.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

R = "/ddn/scratch/cornell/cchang/sharar_port/runs_inkling"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{R}/summary"
N = {"lcb_v6_2408_2505": 454, "gpqa": 198}
LABEL = {"bf16": "release (NVFP4/MXFP8 experts, BF16 attention)", "w3": "W3 (3-bit experts + attention)",
         "w3exp": "W3 experts only", "w3attn": "W3 attention only"}
TAG = re.compile(r"ik-(?P<dr>[a-z0-9]+)-(?P<rel>[^-]+)-(?P<moe>[^-]+)-(?P<w3>bf16|w3|w3exp|w3attn)-(?P<task>.+)-g(?P<cap>\d+)k-s(?P<seed>\d+)$")


def runs():  # (task, drafter, relax, moe, cap, w3) -> [(seed, {problem id: item})], complete runs only
    out = defaultdict(list)
    for d in sorted(glob.glob(f"{R}/sweep_w3_*/ik-*")):
        m = TAG.match(os.path.basename(d))
        if not m:
            continue
        task = m["task"]
        items = {x["id"]: x for f in glob.glob(f"{d}/{task}/s*.json") for x in json.load(open(f))["items"]}
        if len(items) != N[task]:
            print(f"incomplete: {os.path.basename(d)} ({len(items)}/{N[task]})", file=sys.stderr)
            continue
        out[(task, m["dr"], m["rel"], m["moe"], int(m["cap"]), m["w3"])].append((int(m["seed"]), items))
    return out


def accept():  # (task, drafter, relax, moe, seed, w3) -> mean accept length
    a = {}
    for f in glob.glob(f"{R}/sweep_w3_*/accept.tsv"):
        task = f.split("sweep_w3_")[1].split("/")[0]
        for line in open(f):
            job, dr, rel, moe, seed, acc, n, w3 = line.rstrip("\n").split("\t")
            a[(task, dr, rel, moe, seed, w3)] = float(acc)
    return a


def raw_relax(code):  # the run tag's relax code -> accept.tsv's K:M:s
    m = re.fullmatch(r"k(.+)m(.+)s(.+)", code)
    return "exact" if code == "exact" else f"1000000:inf:{code[1:]}" if code.startswith("u") else f"{m[1]}:{m[2]}:{m[3]}"


def raw_moe(code):  # m4_12_48 -> 4:12:48, noshare -> none
    return "none" if code == "noshare" else code[1:].replace("_", ":")


def paired(rs, ref, q, rng):  # (diff pts, lo, hi) of rs against ref, paired by problem
    P = np.array([np.mean([r[i]["correct"] for _, r in rs]) for i in q])
    B0 = np.array([np.mean([r[i]["correct"] for _, r in ref]) for i in q])
    d = P - B0
    boot = [100 * d[rng.integers(0, len(q), len(q))].mean() for _ in range(4000)]
    return f"{100 * d.mean():.2f}", f"{np.percentile(boot, 2.5):.2f}", f"{np.percentile(boot, 97.5):.2f}"


def main():
    A, acc = runs(), accept()
    rng = np.random.default_rng(0)
    rows = []
    for key in sorted(A):
        task, dr, rel, moe, cap, w3 = key
        rs = sorted(A[key], key=lambda r: r[0])
        q = sorted(rs[0][1])
        per_run = [100 * np.mean([r[i]["correct"] for i in q]) for _, r in rs]
        capped = [x["capped"] for _, r in rs for x in r.values()]
        fin = [x["correct"] for _, r in rs for x in r.values() if not x["capped"]]
        toks = [x.get("completion_tokens") or 0 for _, r in rs for x in r.values()]
        relax_code = {"exact": "exact"}.get(rel, rel)
        acc_runs = [acc.get((task, dr, raw_relax(rel), raw_moe(moe), str(s),
                             {"bf16": "none", "w3": "all", "w3exp": "experts", "w3attn": "attn"}[w3])) for s, _ in rs]
        acc_runs = [a for a in acc_runs if a is not None]
        row = {"model": "Inkling-2-Mini", "task": task, "cap_k": cap, "drafter": dr, "relax": relax_code, "moe": moe,
               "arm": w3, "arm_label": LABEL[w3], "runs": len(rs), "seeds": " ".join(str(s) for s, _ in rs),
               "accuracy": f"{np.mean(per_run):.2f}", "acc_sd": f"{np.std(per_run, ddof=1):.2f}" if len(rs) > 1 else "",
               "acc_per_run": " / ".join(f"{p:.1f}" for p in per_run),
               "capped_pct": f"{100 * np.mean(capped):.2f}", "finished_acc": f"{100 * np.mean(fin):.2f}" if fin else "",
               "mean_tokens": f"{np.mean(toks):.0f}", "accept_len": f"{np.mean(acc_runs):.3f}" if acc_runs else "",
               "vs_release_pts": "", "lo": "", "hi": "", "release_runs": "",
               "vs_release_exact_pts": "", "exact_lo": "", "exact_hi": ""}
        ref = A.get((task, dr, rel, moe, cap, "bf16"))  # the release with the same relax and sharing
        if w3 != "bf16" and ref:
            d, lo, hi = paired(rs, ref, q, rng)
            row.update({"vs_release_pts": d, "lo": lo, "hi": hi, "release_runs": len(ref)})
        ref0 = A.get((task, dr, "exact", "noshare", cap, "bf16"))  # the release, exact, no sharing
        if ref0 and (w3, rel, moe) != ("bf16", "exact", "noshare"):
            d, lo, hi = paired(rs, ref0, q, rng)
            row.update({"vs_release_exact_pts": d, "exact_lo": lo, "exact_hi": hi})
        rows.append(row)
    if not rows:
        print("no complete runs")
        return
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/w3_paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT}/w3_paired.csv: {len(rows)} rows\n")
    print("Inkling-2-Mini (T 1.0, effort xhigh, 16 live). vs rel: the release with the same relax and sharing; "
          "vs rel exact: the release, exact, no sharing")
    print(f"{'task':18} {'cap':>5} {'drafter':8} {'relax':12} {'moe':9} {'arm':7} {'runs':>4} {'acc':>6} {'per run':>20} "
          f"{'vs rel [95% CI]':>24} {'vs rel exact [95% CI]':>24} "
          f"{'capped%':>8} {'fin acc':>8} {'tokens':>7} {'accept':>7}")
    for r in rows:
        ci = f"{r['vs_release_pts']} [{r['lo']}, {r['hi']}]" if r["vs_release_pts"] else "-"
        ce = f"{r['vs_release_exact_pts']} [{r['exact_lo']}, {r['exact_hi']}]" if r["vs_release_exact_pts"] else "-"
        print(f"{r['task']:18} {r['cap_k']:>4}K {r['drafter']:8} {r['relax']:12} {r['moe']:9} {r['arm']:7} {r['runs']:>4} {r['accuracy']:>6} "
              f"{r['acc_per_run']:>20} {ci:>24} {ce:>24} {r['capped_pct']:>8} {r['finished_acc']:>8} {r['mean_tokens']:>7} {r['accept_len']:>7}")


if __name__ == "__main__":
    main()
