#!/usr/bin/env python3
"""Far pages (sharar PR #336, dflash_far_pages.py) x relaxed verification (2026-11-28): each model's upstream Hibana rule with
the DFlash2 draft reading 8 far pages against the same rule without them, paired by problem.

  Flash-Next (3-bit QAD + sharing 4:12:64, TP2)      sampled: ungated s = 0.5 (fastqadu0.5)   greedy: 2:1.0 (fastqad)
  Inkling-2-Mini (FP8 trunk + sharing 4:12:48, TP1)  sampled: gated 3:2.0 s = 0.25            greedy: 2:0.5
Tasks: GPQA Diamond (Flash-Next 248K cap x3 seeds, Inkling 120K x3), LiveCodeBench v6 (Flash-Next its 175 problems at 248K
x2, Inkling the 454 of 2408-2505 at 256K x3), RULER v2 64K (the first 240 items, greedy, thinking off, one run each). The
pages-off GPQA / LCB runs are the earlier sweeps' (fn-gvu, the Inkling combo sweep), reused; RULER runs both arms new. A run
counts only on its build lineage (a commit whose source tree is identical to the named one, checked with git) and harness
(evals tree), complete; others are listed as skipped. A problem's score is averaged over an arm's runs; the difference
(pages on - off) has a 95% interval from resampling problems (numpy default_rng(0), 4000 draws). Accepted length = the mean
of the arm's server logs' "accept len" lines; far-page share = packed draft rounds / all draft rounds (each pages server's
last "DFLASH far pages" line, logged every 200 packed rounds); relaxed share = the servers' relaxed accepts (their
SGLANG_DFLASH_RELAXED_STATS counters, where a run kept them) per accepted draft. RULER also runs each stack exact and Inkling
at a tighter greedy margin (2:0.25), pages off and on; an Inkling RULER arm pools its replicate runs (-r<n>).

Usage: python far_pages_paired.py [OUT_DIR]   (needs numpy)
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

S = "/ddn/scratch/cornell/cchang"
FN_OFF, FN_ON = f"{S}/sglang-fn-soft/sharar_port", f"{S}/sglang-far-pages/sharar_port"
IK, IK_RUNS = f"{S}/sglang-inkling-far-pages", f"{S}/sharar_port/runs_inkling"
IK_LOGS = (f"{IK}/sharar_port/logs", "/mnt/home/cchang/sglang/sharar_port/logs")  # the new runs', the reused references'
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{FN_ON}/results"
# lineage: (repo, source dir, commit); a run counts when its engine's commit has the same source tree
BUILDS = {"fn-ref": (f"{S}/sglang-fn-soft", "sglang", "88fa4e75c9"), "fn-pages": (f"{S}/sglang-far-pages", "sglang", "d9cd4f2c5d"),
          "ik-ref": (IK, "python", "57c2580811"), "ik-pages": (IK, "python", "53bcd5246b")}
TREES = {"fn": "551de0c9", "ik": "a5167db32c8", "ik-ruler": "79394cd6360"}  # evals trees: sharar-eval-fn, -ik, -effort
N = {"gpqa": 198, "lcb_v6": 175, "lcb_v6_2408_2505": 454, "ruler2-64k": 240}
FN_MODEL, IK_MODEL = "Flash-Next (3-bit QAD + sharing 4:12:64)", "Inkling-2-Mini (FP8 trunk + sharing 4:12:48)"
IK_PLAIN = "Inkling-2-Mini (BF16 trunk, no sharing)"
IKG = "ik-dflash2-k3m2.0s0.25-m4_12_48-fp8"  # Inkling's sampled fast stack; greedy: k2m0.5sinf


def fn(arm, task, port, build, log_arm=None):  # a Flash-Next arm: (run dirs, build, tree, server logs)
    stem = f"fn-{arm}" + ("" if task == "gpqa" else f"-{task}")
    runs = f"{port}/runs/{stem}-l240*" if task.startswith("ruler") else f"{port}/runs/{stem}-g248k-s[0-9]*"  # RULER: + -r<n>
    return runs, build, TREES["fn"], [f"{port}/logs/{task}_{log_arm or arm}_*.log"], []


def ik(tag, task, build):  # an Inkling arm: its tag minus the seed (GPQA / LCB) or the full RULER tag
    tree = TREES["ik-ruler" if task.startswith("ruler") else "ik"]
    runs = f"{IK_RUNS}/sweep_combo_{task}/{tag}" + ("*" if task.startswith("ruler") else "-s[0-9]*")  # RULER: + replicates -r<n>
    name = os.path.basename(runs)
    return (runs, build, tree, [f"{d}/inkling_combo_server_{name}_*.log" for d in IK_LOGS],
            [f"{d}/relaxed_stats_{name}_*.json" for d in IK_LOGS])


COMPARE = [  # model, task, rule, (pages off), (pages on)
    (FN_MODEL, "gpqa", "ungated s0.5", fn("fastqadu0.5", "gpqa", FN_OFF, "fn-ref"), fn("fastqadu0.5pg8", "gpqa", FN_ON, "fn-pages")),
    # pages off pools the reference seeds (0, 1) with seeds run on this branch with pages off (2, 3: its hooks stay idle)
    (FN_MODEL, "lcb_v6", "ungated s0.5", [fn("fastqadu0.5", "lcb_v6", FN_OFF, "fn-ref"), fn("fastqadu0.5", "lcb_v6", FN_ON, "fn-pages")],
     fn("fastqadu0.5pg8", "lcb_v6", FN_ON, "fn-pages")),
    # the sweet-spot candidates after the LCB gap at s0.5 (2026-11-28): a lower s, and the gate
    (FN_MODEL, "lcb_v6", "ungated s0.25", fn("fastqadu0.25", "lcb_v6", FN_OFF, "fn-ref"), fn("fastqadu0.25pg8", "lcb_v6", FN_ON, "fn-pages")),
    (FN_MODEL, "lcb_v6", "gated 3:2.0 s0.5", fn("fastqad32soft0.5", "lcb_v6", FN_OFF, "fn-ref"), fn("fastqad32soft0.5pg8", "lcb_v6", FN_ON, "fn-pages")),
    (FN_MODEL, "gpqa", "ungated s0.25", fn("fastqadu0.25", "gpqa", FN_OFF, "fn-ref"), fn("fastqadu0.25pg8", "gpqa", FN_ON, "fn-pages")),
    (FN_MODEL, "gpqa", "gated 3:2.0 s0.5", fn("fastqad32soft0.5", "gpqa", FN_OFF, "fn-ref"), fn("fastqad32soft0.5pg8", "gpqa", FN_ON, "fn-pages")),
    (FN_MODEL, "ruler2-64k", "greedy 2:1.0", fn("fastqad", "ruler2-64k", FN_ON, "fn-pages"), fn("fastqadpg8", "ruler2-64k", FN_ON, "fn-pages")),
    (IK_MODEL, "gpqa", "gated 3:2.0 s0.25", ik(f"{IKG}-gpqa-g120k", "gpqa", "ik-ref"), ik(f"{IKG}-pg8-gpqa-g120k", "gpqa", "ik-pages")),
    (IK_MODEL, "lcb_v6_2408_2505", "gated 3:2.0 s0.25", ik(f"{IKG}-lcb_v6_2408_2505-g256k", "lcb_v6_2408_2505", "ik-ref"),
     ik(f"{IKG}-pg8-lcb_v6_2408_2505-g256k", "lcb_v6_2408_2505", "ik-pages")),
    (IK_MODEL, "ruler2-64k", "greedy 2:0.5", ik("ik-dflash2-k2m0.5sinf-m4_12_48-fp8-ruler2-64k-l240", "ruler2-64k", "ik-pages"),
     ik("ik-dflash2-k2m0.5sinf-m4_12_48-fp8-pg8-ruler2-64k-l240", "ruler2-64k", "ik-pages")),
    (IK_MODEL, "ruler2-64k", "greedy 2:0.25", ik("ik-dflash2-k2m0.25sinf-m4_12_48-fp8-ruler2-64k-l240", "ruler2-64k", "ik-pages"),
     ik("ik-dflash2-k2m0.25sinf-m4_12_48-fp8-pg8-ruler2-64k-l240", "ruler2-64k", "ik-pages")),
    (IK_MODEL, "ruler2-64k", "exact", ik("ik-dflash2-exact-m4_12_48-fp8-ruler2-64k-l240", "ruler2-64k", "ik-pages"),
     ik("ik-dflash2-exact-m4_12_48-fp8-pg8-ruler2-64k-l240", "ruler2-64k", "ik-pages")),
    (IK_PLAIN, "ruler2-64k", "exact", ik("ik-dflash2-exact-noshare-ruler2-64k-l240", "ruler2-64k", "ik-pages"),
     ik("ik-dflash2-exact-noshare-pg8-ruler2-64k-l240", "ruler2-64k", "ik-pages")),
    (FN_MODEL, "ruler2-64k", "exact", fn("fastqadexact", "ruler2-64k", FN_ON, "fn-pages"), fn("fastqadexactpg8", "ruler2-64k", FN_ON, "fn-pages")),
]
_same = {}


def same_build(commit, build):
    repo, src, ref = BUILDS[build]
    if (commit, build) not in _same:
        _same[commit, build] = subprocess.run(["git", "-C", repo, "diff", "--quiet", commit, ref, "--", src, ":(exclude)*.pyc"],
                                              capture_output=True).returncode == 0
    return _same[commit, build]


def runs(pattern, build, tree, task):  # [{problem id: item}] of the complete same-lineage runs, and the skipped names
    good, skipped = [], []
    for d in sorted(glob.glob(pattern)):
        try:
            meta = json.load(open(f"{d}/run.json"))
        except (OSError, ValueError):
            continue
        commit = re.search(r"@([0-9a-f]{10})", meta.get("engine", ""))
        items = {x["id"]: x for f in glob.glob(f"{d}/{task}/s*.json") for x in json.load(open(f))["items"]}
        if not commit or not same_build(commit.group(1), build) or not meta.get("evals_tree", "").endswith(tree) or len(items) != N[task]:
            skipped.append(os.path.basename(d))
            continue
        good.append(items)
    return good, skipped


def logs(patterns):
    return sorted({f for p in patterns for f in glob.glob(p)})


def accept(files):
    vals = [float(v) for f in files for v in re.findall(r"accept len: ([0-9.]+)", open(f, errors="ignore").read())]
    return float(np.mean(vals)) if vals else float("nan")


def far_share(files):  # packed / all draft rounds over the servers, from each one's last activity line
    packed = rounds = 0
    for f in files:
        last = re.findall(r"DFLASH far pages: packed (\d+) of (\d+) draft rounds", open(f, errors="ignore").read())
        if last:
            packed, rounds = packed + int(last[-1][0]), rounds + int(last[-1][1])
    return 100 * packed / rounds if rounds else float("nan")


def relaxed_share(files):  # relaxed accepts per accepted draft, % (the servers' SGLANG_DFLASH_RELAXED_STATS counters)
    rx = acc = 0
    for f in files:
        try:
            rules = json.load(open(f))["rules"]
        except (OSError, ValueError, KeyError):
            continue
        rx += sum(r["relaxed_accepts"] for r in rules.values())
        acc += sum(r["accepted_drafts"] for r in rules.values())
    return 100 * rx / acc if acc else float("nan")


def score(x):  # RULER: its 0-100 score; GPQA / LCB: correct
    return x["score"] / 100 if "score" in x else float(x["correct"])


def main():
    rng, out, fam, skipped_all = np.random.default_rng(0), [], [], []
    B = {n: [rng.integers(0, n, n) for _ in range(4000)] for n in sorted(set(N.values()))}
    for model, task, rule, off, on in COMPARE:
        offs, ons = (s if isinstance(s, list) else [s] for s in (off, on))  # an arm may pool runs from several sources
        r0, r1 = [], []
        for specs, rs in ((offs, r0), (ons, r1)):
            for spec in specs:
                got, sk = runs(spec[0], spec[1], spec[2], task)
                rs += got
                skipped_all += sk
        if not r0 or not r1:
            print(f"{model} {task}: runs off {len(r0)}, on {len(r1)}: not yet")
            continue
        q = sorted(r0[0])
        if any(sorted(r) != q for r in r0 + r1):
            print(f"{model} {task}: the arms' problem sets differ; skipped")
            continue
        A0, A1 = (np.array([np.mean([score(r[i]) for r in rs]) for i in q]) for rs in (r0, r1))
        T0, T1 = (np.array([np.mean([r[i]["completion_tokens"] for r in rs]) for i in q]) for rs in (r0, r1))
        d = A1 - A0
        boot = np.array([100 * d[ix].mean() for ix in B[len(q)]])
        lboot = np.array([T1[ix].sum() / T0[ix].sum() for ix in B[len(q)]])
        l0, l1 = logs([p for s in offs for p in s[3]]), logs([p for s in ons for p in s[3]])
        a0, a1 = accept(l0), accept(l1)
        rel = [relaxed_share(logs([p for s in specs for p in s[4]])) for specs in (offs, ons)]  # nan without counters
        out.append({"model": model, "task": task, "rule": rule, "runs_off": len(r0), "runs_on": len(r1), "problems": len(q),
                    "score_off": f"{100 * A0.mean():.2f}", "score_on": f"{100 * A1.mean():.2f}", "diff_pts": f"{100 * d.mean():.2f}",
                    "diff_lo": f"{np.percentile(boot, 2.5):.2f}", "diff_hi": f"{np.percentile(boot, 97.5):.2f}",
                    "problems_up": int((d > 0).sum()), "problems_down": int((d < 0).sum()),
                    "accept_off": f"{a0:.3f}", "accept_on": f"{a1:.3f}", "accept_ratio": f"{a1 / a0:.3f}",
                    "length_ratio": f"{T1.sum() / T0.sum():.3f}", "length_lo": f"{np.percentile(lboot, 2.5):.3f}",
                    "length_hi": f"{np.percentile(lboot, 97.5):.3f}",
                    "capped_off_pct": f"{100 * np.mean([bool(r[i].get('capped')) for r in r0 for i in q]):.2f}",
                    "capped_on_pct": f"{100 * np.mean([bool(r[i].get('capped')) for r in r1 for i in q]):.2f}",
                    "relaxed_share_off_pct": f"{rel[0]:.2f}", "relaxed_share_on_pct": f"{rel[1]:.2f}",
                    "answers_over_10k_on_pct": f"{100 * np.mean([r[i]['completion_tokens'] > 10240 for r in r1 for i in q]):.1f}",
                    "far_rounds_on_pct": f"{far_share(l1):.1f}", "server_logs": f"{len(l0)} / {len(l1)}"})
        if task.startswith("ruler"):
            for g in sorted({r0[0][i]["group"] for i in q}):
                ids = [i for i in q if r0[0][i]["group"] == g]
                fam.append({"model": model, "rule": rule, "family": g, "items": len(ids),
                            "capped_off": sum(bool(r0[0][i]["capped"]) for i in ids), "capped_on": sum(bool(r1[0][i]["capped"]) for i in ids),
                            "score_off": f"{100 * np.mean([A0[q.index(i)] for i in ids]):.1f}",
                            "score_on": f"{100 * np.mean([A1[q.index(i)] for i in ids]):.1f}"})
    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("far_pages_paired", out), ("far_pages_ruler_family", fam)):
        if not rows:
            continue
        for r in rows:
            for k in r:
                if r[k] in ("-0.00", "-0.000", "-0.0"):
                    r[k] = r[k][1:]
        with open(f"{OUT}/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{OUT}/{name}.csv: {len(rows)} rows")
    for r in out:
        print(f"{r['model'].split(' (')[0]:15s} {r['task']:17s} {r['rule']:18s} off {r['score_off']:>6s} on {r['score_on']:>6s} "
              f"diff {r['diff_pts']:>6s} [{r['diff_lo']}, {r['diff_hi']}]  accept {r['accept_off']} -> {r['accept_on']}  "
              f"length x{r['length_ratio']}  far rounds {r['far_rounds_on_pct']}%")
    if skipped_all:
        print(f"skipped (other build, other harness, or incomplete): {', '.join(sorted(set(skipped_all)))[:800]}")


if __name__ == "__main__":
    main()
