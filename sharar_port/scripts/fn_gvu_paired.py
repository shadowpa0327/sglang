#!/usr/bin/env python3
"""Flash-Next gated vs ungated soft rule (fn-gvu sweep, 2026-11-27): every rule arm against the same drafter's exact arm on
the same task, paired by problem.

Rules, per drafter (fastqad stack: 3-bit QAD copies + expert sharing 4:12:64):
  ungated      Hibana's sampled rule, every draft's coin scaled by e^-s     fastqadmtpu<s> / fastqadu<s>
  gated 3:2.0  the soft coin only on drafts in the target's top 3 within 2  fastqadmtp32soft<s> / fastqad32soft<s>
  gated 2:1.0  the same on top 2 within 1 (the paper's rule)                fastqadmtpsoft<s> / fastqadsoft<s>
  exact                                                                    fastqadmtpexact / fastqadexact
Only runs of one build lineage (any commit whose sglang/ tree is identical to e751b1b's, checked with git) on the pinned
harness (evals tree ..551de0c9) count; others are listed as skipped. Tasks: GPQA x3, IFBench x5, LiveCodeBench v6 (175) x2. Each problem's pass rate is
averaged over a setting's runs and compared with the same problem under exact; 95% intervals resample problems
(numpy default_rng(0), 4000 draws). Accepted length = the mean of the server log's "accept len" lines over the arm's
servers for that task.

Usage: python fn_gvu_paired.py [OUT_CSV]   (needs numpy)
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

PORT = "/ddn/scratch/cornell/cchang/sglang-fn-soft/sharar_port"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{PORT}/results/fn_gvu_paired.csv"
REF = "e751b1b816"  # the references' build; a run counts when its commit has the same sglang/ tree
_same = {}


def same_build(commit):
    if commit not in _same:
        _same[commit] = subprocess.run(["git", "-C", PORT, "diff", "--quiet", commit, REF, "--", "../sglang"]).returncode == 0
    return _same[commit]
TREE = "551de0c9"
N = {"gpqa": 198, "ifbench": 300, "lcb_v6": 175}
DRAFTERS = {"MTP": ("fastqadmtpexact", "fastqadmtpu", "fastqadmtp32soft", "fastqadmtpsoft"),
            "DFlash2": ("fastqadexact", "fastqadu", "fastqad32soft", "fastqadsoft")}
S = ("0.1", "0.25", "0.5", "1", "2")
FORCED = {"MTP": "fastqadmtp21"}  # gated 2:1.0 at s = inf (every gated draft accepted); DFlash2's (fastqad) is another build


def runs(arm, task):  # [{problem id: item}] of the arm's complete same-lineage runs, and the skipped run names
    good, skipped = [], []
    for d in sorted(glob.glob(f"{PORT}/runs/fn-{arm}{'' if task == 'gpqa' else '-' + task}-g248k-s[0-9]*")):
        try:
            meta = json.load(open(f"{d}/run.json"))
        except (OSError, ValueError):
            continue
        commit = re.search(r"@([0-9a-f]{10})", meta.get("engine", ""))
        items = {x["id"]: x for f in glob.glob(f"{d}/{task}/s*.json") for x in json.load(open(f))["items"]}
        if not commit or not same_build(commit.group(1)) or not meta.get("evals_tree", "").endswith(TREE) or len(items) != N[task]:
            skipped.append(os.path.basename(d))
            continue
        good.append(items)
    return good, skipped


def accept(arm, task):  # mean of the arm's server-log "accept len" values for this task, over all its jobs
    vals = []
    for f in glob.glob(f"{PORT}/logs/{task}_{arm}_*.log"):
        vals += [float(v) for v in re.findall(r"accept len: ([0-9.]+)", open(f, errors="ignore").read())]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    rng, out, skipped_all = np.random.default_rng(0), [], []
    for drafter, (exact, u, g32, g21) in DRAFTERS.items():
        for task in ("gpqa", "ifbench", "lcb_v6"):
            ex, sk = runs(exact, task)
            skipped_all += sk
            if not ex:
                continue
            q = sorted(ex[0])
            A_e = np.array([np.mean([float(r[i]["correct"]) for r in ex]) for i in q])
            T_e = np.array([np.mean([r[i]["completion_tokens"] for r in ex]) for i in q])
            cap_e = 100 * np.mean([bool(r[i].get("capped")) for r in ex for i in q])
            acc_e = accept(exact, task)
            B = [rng.integers(0, len(q), len(q)) for _ in range(4000)]
            arms = [(exact, "exact", "")] + [(f"{p}{s}", rule, s) for p, rule in ((u, "ungated"), (g32, "gated 3:2.0"), (g21, "gated 2:1.0")) for s in S]
            arms += [(FORCED[drafter], "gated 2:1.0", "inf")] if drafter in FORCED else []
            for arm, rule, s in arms:
                rs, sk = runs(arm, task)
                skipped_all += sk
                if not rs:
                    continue
                A = np.array([np.mean([float(r[i]["correct"]) for r in rs]) for i in q])
                T = np.array([np.mean([r[i]["completion_tokens"] for r in rs]) for i in q])
                d = A - A_e
                boot = np.array([100 * d[ix].mean() for ix in B])
                lboot = np.array([T[ix].sum() / T_e[ix].sum() for ix in B])
                a = accept(arm, task)
                out.append({"config": f"{drafter} {task} {rule}{' s' + s if s else ''}", "model": "Flash-Next (3-bit QAD + sharing 4:12:64)",
                            "drafter": drafter, "task": task, "rule": rule, "s": s, "arm": arm, "runs": len(rs), "exact_runs": len(ex),
                            "accuracy": f"{100 * A.mean():.2f}", "exact_accuracy": f"{100 * A_e.mean():.2f}",
                            "acc_diff_pts": f"{100 * d.mean():.2f}", "acc_lo": f"{np.percentile(boot, 2.5):.2f}", "acc_hi": f"{np.percentile(boot, 97.5):.2f}",
                            "accept_len": f"{a:.3f}", "exact_accept_len": f"{acc_e:.3f}", "accept_ratio": f"{a / acc_e:.3f}",
                            "length_ratio": f"{T.sum() / T_e.sum():.3f}", "length_lo": f"{np.percentile(lboot, 2.5):.3f}", "length_hi": f"{np.percentile(lboot, 97.5):.3f}",
                            "est_speedup_per_answer": f"{(a / acc_e) / (T.sum() / T_e.sum()):.3f}",
                            "capped_pct": f"{100 * np.mean([bool(r[i].get('capped')) for r in rs for i in q]):.2f}", "exact_capped_pct": f"{cap_e:.2f}"})
    for r in out:
        for k in r:
            if r[k] in ("-0.00", "-0.000"):
                r[k] = r[k][1:]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{OUT}: {len(out)} rows")
    if skipped_all:
        print(f"skipped (other build, other harness, or incomplete): {len(set(skipped_all))}: {', '.join(sorted(set(skipped_all)))[:600]}")


if __name__ == "__main__":
    main()
