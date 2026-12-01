#!/usr/bin/env python3
"""Inkling-2-Mini: every lossy technique we evaluated, one row per (study, task, drafter, setting), from each study's own
paired CSV. Each row's difference is against THAT study's same-build exact reference (paired by problem, 95% bootstrap
interval where the study computed one); caps and builds differ between studies, so compare differences, not accuracies,
across studies.

Columns: study, task, cap_k, drafter, weights (release | W3 | W3 experts only | W3 attention only | release + FP8 attention),
relax (exact | gated K:M sS | ungated sS | twist K:M sS | greedy K:M), sharing (none | keep:per_request:budget),
far_pages, reference (what the difference is against), runs, accuracy, delta_pts, lo, hi, capped_pct, accept_len.

Usage: python inkling_all_lossy.py [OUT_DIR]  -> OUT_DIR/all_lossy.csv (default runs_inkling/summary). Run
inkling_paired.py, inkling_summarize.py, inkling_w3_paired.py and far_pages_paired.py first.
"""
import csv
import os
import sys

R = "/ddn/scratch/cornell/cchang/sharar_port/runs_inkling/summary"
FAR = "/ddn/scratch/cornell/cchang/sglang-far-pages/sharar_port/results/far_pages_paired.csv"
OUT = sys.argv[1] if len(sys.argv) > 1 else R
TASK = {"lcb": "LiveCodeBench", "lcb_v6_2408_2505": "LiveCodeBench", "lcb_v6": "LiveCodeBench", "gpqa": "GPQA",
        "ruler2-64k": "RULER 64K"}
DR = {"dspark": "DSpark", "dflash2": "DFlash2", "DSpark": "DSpark", "DFlash2": "DFlash2"}
rows = []


def add(**kw):
    base = {"study": "", "task": "", "cap_k": "", "drafter": "", "weights": "release", "relax": "exact", "sharing": "none",
            "far_pages": "off", "reference": "", "runs": "", "accuracy": "", "delta_pts": "", "lo": "", "hi": "",
            "capped_pct": "", "accept_len": ""}
    base.update({k: ("" if v is None else v) for k, v in kw.items()})
    rows.append(base)


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


# 1. soft-rule sweep (relax alone): GPQA 120K, LiveCodeBench 192K, against the sweep's exact arm (inkling-fast build)
for r in read(f"{R}/tradeoff.csv"):
    if r["rule"] == "exact":
        continue
    rule = r["rule"].replace(" (Hibana)", "")
    relax = f"{rule} s{r['s']}" if r["s"] else rule
    add(study="soft-rule sweep", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=r["drafter"], relax=relax,
        reference="sweep's exact arm", runs=r["seeds"], accuracy=r["accuracy"], delta_pts=r["delta_pts"],
        capped_pct=r["capped_pct"], accept_len=r["accept_len"])

# 2. expert sharing sweep (sharing alone, exact): GPQA 120K, LiveCodeBench 192K (inkling-moe build), no intervals
for r in read(f"{R}/inkling_summary.csv"):
    if r["sweep"] != "expert sharing":
        continue
    add(study="sharing sweep", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=r["drafter"], sharing=r["setting"],
        reference="sweep's exact arm", runs=r["seeds_complete"], accuracy=r["acc_mean"], delta_pts=r["delta_vs_exact_pts"],
        capped_pct=r["capped_rate_pct"], accept_len=r["accept_len"])

# 3. stacks: relax + sharing, alone and together (LiveCodeBench 256K, GPQA 120K; combo build)
for r in read(f"{R}/stacks_paired.csv"):
    if r["arm"] == "exact":
        continue
    arm = r["arm"]
    relax = "exact" if arm.startswith("sharing") else "gated " + arm.split(" + ")[0].replace(" alone", "")
    sharing = "4:12:48" if "sharing" in arm else "none"
    add(study="stacks", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=r["drafter"], relax=relax, sharing=sharing,
        reference="combo exact (same build)", runs=r["runs"], accuracy=r["accuracy"], delta_pts=r["delta_pts"],
        lo=r["delta_lo"], hi=r["delta_hi"], capped_pct=r["capped_pct"], accept_len=r["accept_len"])

# 4. FP8 attention (sharar's FP8 trunk), alone and with the stack
for r in read(f"{R}/fp8_paired.csv"):
    if "FP8" not in r["arm"]:
        continue
    stack = "+" in r["arm"]
    add(study="FP8 attention", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=r["drafter"], weights="release + FP8 attention",
        relax="gated 3:2.0 s0.25" if stack else "exact", sharing="4:12:48" if stack else "none",
        reference="combo exact (same build)", runs=r["runs"], accuracy=r["accuracy"], delta_pts=r["vs_exact_pts"],
        lo=r["vs_exact_lo"], hi=r["vs_exact_hi"], capped_pct=r["capped_pct"], accept_len=r["accept_len"])

# 5. pre-softmax twist (GPQA 120K), against the combo exact arm
for r in read(f"{R}/twist_paired.csv"):
    if r["rule"] != "twist":
        continue
    add(study="twist", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=r["drafter"], relax=f"twist {r['gate']} s{r['s']}",
        reference="combo exact (same build)", runs=r["runs"], accuracy=r["accuracy"], delta_pts=r["acc_diff_pts"],
        lo=r["acc_lo"], hi=r["acc_hi"], capped_pct=r["capped_pct"], accept_len=r["accept_len"])

# 6. greedy relaxed verification (GSM8K, MMLU-Pro; one deterministic run each)
for r in read(f"{R}/greedy_paired.csv"):
    if r["rule"] == "exact":
        continue
    rule = "greedy " + r["rule"].replace("k", "").replace("m", ":")
    for t in ("gsm8k", "mmlupro"):
        add(study=f"greedy ({r['mode']})", task={"gsm8k": "GSM8K", "mmlupro": "MMLU-Pro"}[t], cap_k=r["cap"], drafter=r["drafter"],
            relax=rule, reference="same drafter exact, same mode", runs=1, accuracy=r.get(f"{t}_accuracy", ""),
            delta_pts=r[f"{t}_delta_pts"], lo=r[f"{t}_delta_lo"], hi=r[f"{t}_delta_hi"], accept_len="")

# 7. far pages (on vs off under the same settings; Inkling rows only)
for r in read(FAR):
    if not r["model"].startswith("Inkling"):
        continue
    stack = "sharing" in r["model"]
    add(study="far pages", task=TASK.get(r["task"], r["task"]), drafter="DFlash2",
        weights="release + FP8 attention" if "FP8" in r["model"] else "release", relax=r["rule"],
        sharing="4:12:48" if stack else "none", far_pages="on (8)", reference="same settings, pages off",
        runs=r["runs_on"], accuracy=r["score_on"], delta_pts=r["diff_pts"], lo=r["diff_lo"], hi=r["diff_hi"],
        capped_pct=r["capped_on_pct"], accept_len=r["accept_on"])

# 8. W3 (and the W3 x relax x sharing factorial): against the release exact of the same build (192K)
W = {"bf16": "release", "w3": "W3", "w3exp": "W3 experts only", "w3attn": "W3 attention only"}
for r in read(f"{R}/w3_paired.csv"):
    if r["arm"] == "bf16" and r["relax"] == "exact" and r["moe"] == "noshare":
        continue
    rel = r["relax"]
    relax = "exact" if rel == "exact" else (f"ungated s{rel[1:]}" if rel.startswith("u") else
                                             "gated " + rel[1:].replace("m", ":", 1).replace("s", " s", 1))
    add(study="W3", task=TASK[r["task"]], cap_k=r["cap_k"], drafter=DR[r["drafter"]], weights=W[r["arm"]], relax=relax,
        sharing="none" if r["moe"] == "noshare" else r["moe"][1:].replace("_", ":"),
        reference="release exact (same build)", runs=r["runs"], accuracy=r["accuracy"],
        delta_pts=r.get("vs_release_exact_pts", r["vs_release_pts"]), lo=r.get("exact_lo", r["lo"]), hi=r.get("exact_hi", r["hi"]),
        capped_pct=r["capped_pct"], accept_len=r["accept_len"])

os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/all_lossy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{OUT}/all_lossy.csv: {len(rows)} rows")
for study in dict.fromkeys(r["study"] for r in rows):
    print(f"  {study}: {sum(r['study'] == study for r in rows)}")
