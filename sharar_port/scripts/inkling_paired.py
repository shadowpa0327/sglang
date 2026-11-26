#!/usr/bin/env python3
"""Paired analyses of the Inkling-2-Mini sweeps, as CSVs: the dashboard's datasets.

Every accuracy comparison is paired by problem: each problem's pass rate is averaged over a setting's runs and compared with
the same problem under the reference arm's runs, and 95% intervals come from resampling problems with numpy's default_rng(0),
so a rerun reproduces the files exactly. Reads inkling_summarize.py's CSVs (run it first) and the run folders.

  stacks      gated soft rule + sharing 4:12:48 stacks and their parts, against the combined sweep's own exact arm
              (LiveCodeBench at 256K, GPQA at 120K); speedup per answer is estimated: rounds per answer x sharing's 1.176
  lcb256      LiveCodeBench at 256K: exact, gated 3:2.0 s0.5, sharing 4:12:48 and both; the cap-hit split; how far "both"
              lands from the sum of the two alone
  headtohead  each gated setting against Hibana's ungated rule at s 0.5 on the same problems (LiveCodeBench 192K, GPQA 120K)
  tradeoff    every soft-rule setting's speedups per token, per answer and per correct answer (LiveCodeBench 192K, GPQA 120K)
  verbosity   output length against exact: total (with interval), median per problem, hidden reasoning vs visible answer,
              and the tail (answers past 100K tokens, capped answers, visible answers over 4K tokens)
  greedy      greedy relaxed verification (inkling_greedy_sweep.sbatch): each K:M against the same drafter's exact run at the same
              cap and thinking mode, on GSM8K and MMLU-Pro (one run each: greedy is deterministic), with acceptance and length
  fp8         sharar's FP8 trunk (combined sweep, TRUNK=fp8): FP8 alone and FP8 + 3:2.0 s0.25 + sharing 4:12:48, each against
              exact and against its BF16 twin (exact; the BF16 stack), LiveCodeBench at 256K and GPQA at 120K
  twist       the pre-softmax twist (sharar #373; combined sweep, TWIST=1) against the soft coin at the same gates on GPQA at
              120K: each against its own build's exact arm (the twist: the combined sweep's; the coin: the soft sweep's), with
              acceptance, length and the estimated speedup per answer

Usage: python inkling_paired.py [stacks|lcb256|headtohead|tradeoff|verbosity|greedy|fp8|twist|all] [OUT_DIR]   (needs numpy: the sglang-main env)
Writes <name>.csv to OUT_DIR (default: runs_inkling/summary).
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

R = "/ddn/scratch/cornell/cchang/sharar_port/runs_inkling"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{R}/summary"
SHARE_ROUND = 1.176  # sharing 4:12:48 at 16 live: experts per verify call 68.4-68.9 of 89.5-90.2 (replay), expert-read estimate
CAP = {"lcb_v6_2408_2505": 256, "gpqa": 120}
N = {"lcb_v6_2408_2505": 454, "gpqa": 198}
SHORT = {"lcb_v6_2408_2505": "lcb", "gpqa": "gpqa"}


def write(name, rows):
    for r in rows:
        for k in r:
            if r[k] in ("-0.00", "-0.0"):
                r[k] = r[k][1:]
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT}/{name}.csv: {len(rows)} rows")


def combo_runs(task, dr, rel, moe):  # the combined sweep's complete runs of one arm: a list of {problem id: item}
    rs = []
    for d in sorted(glob.glob(f"{R}/sweep_combo_{task}/ik-{dr}-{rel}-{moe}-{task}-g{CAP[task]}k-s*")):
        it = {x["id"]: x for f in glob.glob(f"{d}/{task}/s*.json") for x in json.load(open(f))["items"]}
        if len(it) == N[task]:
            rs.append(it)
    return rs


def stacks():
    summ = {(r["task"], r["drafter"], r["setting"]): r for r in csv.DictReader(open(f"{R}/summary/inkling_summary.csv")) if r["sweep"] == "combo"}
    st = [("k3m2.0s0.25", "m4_12_48", "3:2.0 s0.25 + sharing", "k3m2.0s0.25+moe4:12:48"), ("k2m1.0s0.5", "m4_12_48", "2:1.0 s0.5 + sharing", "k2m1.0s0.5+moe4:12:48"),
          ("k3m2.0s0.5", "m4_12_48", "3:2.0 s0.5 + sharing", "k3m2.0s0.5+moe4:12:48")]
    arms = {"lcb_v6_2408_2505": [("exact", "noshare", "exact", "exact")] + st + [("k3m2.0s0.5", "noshare", "3:2.0 s0.5 alone", "k3m2.0s0.5"),
                                 ("k2m1.0s0.5", "noshare", "2:1.0 s0.5 alone", "k2m1.0s0.5"), ("exact", "m4_12_48", "sharing alone", "moe4:12:48")],
            "gpqa": [("exact", "noshare", "exact", "exact")] + st}
    rng, out = np.random.default_rng(0), []
    for task, task_arms in arms.items():
        for dr, Dr in (("dspark", "DSpark"), ("dflash2", "DFlash2")):
            ex = combo_runs(task, dr, "exact", "noshare")
            q = sorted(ex[0])
            B = [rng.integers(0, len(q), len(q)) for _ in range(4000)]
            E = np.array([np.mean([r[k]["correct"] for r in ex]) for k in q])
            ecap = np.mean([r[k]["capped"] for r in ex for k in q])
            efin = np.mean([r[k]["correct"] for r in ex for k in q if not r[k]["capped"]])
            for rel, moe, label, code in task_arms:
                rs, s = combo_runs(task, dr, rel, moe), summ[(task, Dr, code)]
                assert int(s["seeds_complete"]) == len(rs), (task, Dr, code)
                P = np.array([np.mean([r[k]["correct"] for r in rs]) for k in q])
                cap = np.mean([r[k]["capped"] for r in rs for k in q])
                fin = np.mean([r[k]["correct"] for r in rs for k in q if not r[k]["capped"]])
                row = {"config": f"{SHORT[task]} {Dr} {label}", "task": SHORT[task], "cap_k": CAP[task], "drafter": Dr, "arm": label,
                       "kind": "exact" if label == "exact" else ("stack" if "+ sharing" in label else "alone"), "runs": len(rs),
                       "accuracy": s["acc_mean"], "acc_std": s["acc_std"], "capped_pct": f"{100 * cap:.2f}", "pass_uncapped": f"{100 * fin:.2f}",
                       "tokens_growth_pct": s["tokens_growth_pct"] or "0", "accept_len": s["accept_len"]}
                if label == "exact":
                    row.update(delta_pts="0.00", delta_lo="", delta_hi="", from_cap_pts="", rounds_per_answer="1.000", est_speedup_per_answer="1.00")
                else:
                    d = P - E
                    b = [100 * d[ix].mean() for ix in B]
                    rounds = float(s["verify_steps_ratio"])
                    row.update(delta_pts=f"{100 * d.mean():.2f}", delta_lo=f"{np.percentile(b, 2.5):.2f}", delta_hi=f"{np.percentile(b, 97.5):.2f}",
                               from_cap_pts=f"{-100 * (cap - ecap) * efin:.2f}", rounds_per_answer=f"{rounds:.3f}",
                               est_speedup_per_answer=f"{(1 / rounds) * (SHARE_ROUND if moe != 'noshare' else 1):.2f}")
                out.append(row)
    write("stacks_paired", out)


def lcb256():
    task = "lcb_v6_2408_2505"
    summ = {(r["drafter"], r["setting"]): r for r in csv.DictReader(open(f"{R}/summary/inkling_summary.csv")) if r["cap_k"] == "256" and r["sweep"] == "combo"}
    arms = [("exact", "noshare", "exact", "exact", "", ""), ("k3m2.0s0.5", "noshare", "gated 3:2.0 s0.5", "k3m2.0s0.5", "3:2.0:0.5", ""),
            ("exact", "m4_12_48", "sharing 4:12:48", "moe4:12:48", "", "4:12:48"), ("k3m2.0s0.5", "m4_12_48", "both", "k3m2.0s0.5+moe4:12:48", "3:2.0:0.5", "4:12:48")]
    rng, rows = np.random.default_rng(0), []
    for dr, Dr in (("dspark", "DSpark"), ("dflash2", "DFlash2")):
        A = {a[2]: combo_runs(task, dr, a[0], a[1]) for a in arms}
        assert all(len(v) == 3 for v in A.values()), (dr, {k: len(v) for k, v in A.items()})
        q = sorted(next(iter(A["exact"])))
        P = {k: np.array([np.mean([r[i]["correct"] for r in v]) for i in q]) for k, v in A.items()}
        B = [rng.integers(0, len(q), len(q)) for _ in range(4000)]
        exact_cap = np.mean([r[i]["capped"] for r in A["exact"] for i in q])
        exact_pass_fin = np.mean([r[i]["correct"] for r in A["exact"] for i in q if not r[i]["capped"]])
        inter = P["both"] - P["gated 3:2.0 s0.5"] - P["sharing 4:12:48"] + P["exact"]
        for rel, moe, label, code, relax, moe_s in arms:
            v, srow = A[label], summ[(Dr, code)]
            cap = np.mean([r[i]["capped"] for r in v for i in q])
            pass_fin = np.mean([r[i]["correct"] for r in v for i in q if not r[i]["capped"]])
            r = {"config": f"{Dr} {label}", "drafter": Dr, "arm": label, "relax": relax or "exact", "moe": moe_s or "none",
                 "pass_at_1": srow["acc_mean"], "acc_std": srow["acc_std"], "capped_pct": f"{100 * cap:.2f}", "pass_uncapped": f"{100 * pass_fin:.2f}",
                 "tokens_growth_pct": srow["tokens_growth_pct"] or "0", "accept_len": srow["accept_len"], "seeds": "3"}
            if label == "exact":
                r.update(delta_pts="0.00", delta_lo="", delta_hi="", from_cap_pts="", from_finished_pts="", additive_pts="", interaction_pts="", interaction_lo="", interaction_hi="")
            else:
                dd = P[label] - P["exact"]
                b = [100 * dd[ix].mean() for ix in B]
                fc = -100 * (cap - exact_cap) * exact_pass_fin
                r.update(delta_pts=f"{100 * dd.mean():.2f}", delta_lo=f"{np.percentile(b, 2.5):.2f}", delta_hi=f"{np.percentile(b, 97.5):.2f}",
                         from_cap_pts=f"{fc:.2f}", from_finished_pts=f"{100 * dd.mean() - fc:.2f}", additive_pts="", interaction_pts="", interaction_lo="", interaction_hi="")
                if label == "both":
                    add = 100 * ((P["gated 3:2.0 s0.5"] - P["exact"]).mean() + (P["sharing 4:12:48"] - P["exact"]).mean())
                    bi = [100 * inter[ix].mean() for ix in B]
                    r.update(additive_pts=f"{add:.2f}", interaction_pts=f"{100 * inter.mean():.2f}", interaction_lo=f"{np.percentile(bi, 2.5):.2f}",
                             interaction_hi=f"{np.percentile(bi, 97.5):.2f}")
            rows.append(r)
    write("lcb256_paired", rows)


def soft_sweep_runs():  # (task, drafter, setting) -> {problem id: [correct, ...], tokens: [...]} from the 192K / 120K soft sweeps
    runs = [r for r in csv.DictReader(open(f"{R}/summary/inkling_runs.csv")) if r["sweep"] in ("soft rule", "baseline") and r["complete"] == "True"]
    def load(task, d, setting):
        acc, tok = {}, {}
        for r in runs:
            if r["task"] == task and r["drafter"] == d and r["setting"] == setting:
                for f in glob.glob(f"{r['dir']}/{task}/s*.json"):
                    for x in json.load(open(f))["items"]:
                        acc.setdefault(x["id"], []).append(float(x["correct"]))
                        tok.setdefault(x["id"], []).append(x["completion_tokens"])
        assert all(len(v) == 3 for v in acc.values()), (task, d, setting)
        return acc, tok
    return load


def headtohead():
    summ = {(r["task"], r["drafter"], r["setting"], r["cap_k"]): r for r in csv.DictReader(open(f"{R}/summary/inkling_summary.csv"))}
    cap = {"lcb_v6_2408_2505": "192", "gpqa": "120"}
    load, rng, out = soft_sweep_runs(), np.random.default_rng(0), []
    variants = [("k3m2.0s0.5", "gated 3:2.0", "0.5", "3:2.0 s0.5"), ("k2m1.0s0.5", "gated 2:1.0", "0.5", "2:1.0 s0.5"), ("k2m1.0s1.0", "gated 2:1.0", "1.0", "2:1.0 s1")]
    for task, short in (("lcb_v6_2408_2505", "lcb"), ("gpqa", "gpqa")):
        for d in ("DSpark", "DFlash2"):
            au, tu = load(task, d, "u0.5")
            for code, rule, s, label in variants:
                ag, tg = load(task, d, code)
                q = sorted(set(au) & set(ag))
                assert len(q) == len(au) == len(ag)
                A_u = np.array([np.mean(au[k]) for k in q]); A_g = np.array([np.mean(ag[k]) for k in q])
                T_u = np.array([np.mean(tu[k]) for k in q]); T_g = np.array([np.mean(tg[k]) for k in q])
                tokr = float(summ[(task, d, code, cap[task])]["accept_len"]) / float(summ[(task, d, "u0.5", cap[task])]["accept_len"])

                def stats(ix):
                    lr = T_g[ix].sum() / T_u[ix].sum()
                    ans = tokr / lr
                    return 100 * (A_g[ix].mean() - A_u[ix].mean()), lr, ans, ans * A_g[ix].mean() / A_u[ix].mean()
                p = stats(np.arange(len(q)))
                boot = np.array([stats(rng.integers(0, len(q), len(q))) for _ in range(4000)])
                lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
                out.append({"config": f"{short} {d} {label}", "task": short, "drafter": d, "gated": label, "rule": rule, "s": s,
                            "token_ratio": f"{tokr:.3f}", "answer_ratio": f"{p[2]:.3f}", "answer_lo": f"{lo[2]:.3f}", "answer_hi": f"{hi[2]:.3f}",
                            "acc_diff_pts": f"{p[0]:.2f}", "acc_lo": f"{lo[0]:.2f}", "acc_hi": f"{hi[0]:.2f}",
                            "correct_ratio": f"{p[3]:.3f}", "correct_lo": f"{lo[3]:.3f}", "correct_hi": f"{hi[3]:.3f}",
                            "length_ratio": f"{p[1]:.3f}", "length_lo": f"{lo[1]:.3f}", "length_hi": f"{hi[1]:.3f}", "problems": str(len(q))})
    for r in out:
        for k in r:
            if r[k] == "-0.000":
                r[k] = r[k][1:]
    write("headtohead", out)


def tradeoff():
    rows = list(csv.DictReader(open(f"{R}/summary/inkling_summary.csv")))
    pick = {("gpqa", "120"): ("baseline", "soft rule"), ("lcb_v6_2408_2505", "192"): ("soft rule",)}

    def rule_s(code):
        if code == "exact":
            return "exact", ""
        m = re.fullmatch(r"u([0-9.]+)", code)
        if m:
            return "ungated (Hibana)", m.group(1)
        m = re.fullmatch(r"k(\d+)m([0-9.]+)s([0-9.]+)", code)
        return f"gated {m.group(1)}:{m.group(2)}", m.group(3)
    out = []
    for (task, cap), sweeps in pick.items():
        short = "gpqa" if task == "gpqa" else "lcb"
        sel = [r for r in rows if r["task"] == task and r["cap_k"] == cap and r["sweep"] in sweeps and r["seeds_complete"] == "3"]
        for d in ("DSpark", "DFlash2"):
            ex = next(r for r in sel if r["drafter"] == d and r["setting"] == "exact")
            e_al, e_acc = f"{float(ex['accept_len']):.3f}", f"{float(ex['acc_mean']):.2f}"
            for r in sel:
                if r["drafter"] != d:
                    continue
                rule, s = rule_s(r["setting"])
                al, acc = f"{float(r['accept_len']):.3f}", f"{float(r['acc_mean']):.2f}"
                growth = r["tokens_growth_pct"] or "0"
                label = "exact" if rule == "exact" else (f"ungated s{s}" if rule.startswith("ungated") else f"{rule.split()[1]} s{s}")
                tok = float(al) / float(e_al)
                ans = tok / (1 + float(growth) / 100)
                out.append({"config": f"{short} {d} {label}", "task": short, "drafter": d, "rule": rule, "s": s, "accuracy": acc,
                            "delta_pts": f"{float(acc) - float(e_acc):.2f}", "accept_len": al, "speedup_per_token": f"{tok:.2f}", "tokens_growth_pct": growth,
                            "rounds_per_answer": f"{float(r['verify_steps_ratio'] or 1):.3f}", "speedup_per_answer": f"{ans:.2f}",
                            "speedup_per_correct": f"{ans * float(acc) / float(e_acc):.2f}", "capped_pct": r["capped_rate_pct"], "cap_k": cap, "seeds": r["seeds_complete"]})
    out.sort(key=lambda r: (r["task"] != "gpqa", r["drafter"] != "DSpark", r["rule"] != "exact", r["rule"], float(r["s"] or 0)))
    write("tradeoff", out)


def verbosity():
    arms = {"lcb_v6_2408_2505": [("exact-noshare", "exact"), ("exact-m4_12_48", "sharing alone"), ("k3m2.0s0.25-m4_12_48", "3:2.0 s0.25 + sharing"),
                                 ("k2m1.0s0.5-noshare", "2:1.0 s0.5 alone"), ("k2m1.0s0.5-m4_12_48", "2:1.0 s0.5 + sharing"),
                                 ("k3m2.0s0.5-noshare", "3:2.0 s0.5 alone"), ("k3m2.0s0.5-m4_12_48", "3:2.0 s0.5 + sharing")],
            "gpqa": [("exact-noshare", "exact"), ("k3m2.0s0.25-m4_12_48", "3:2.0 s0.25 + sharing"), ("k2m1.0s0.5-m4_12_48", "2:1.0 s0.5 + sharing"),
                     ("k3m2.0s0.5-m4_12_48", "3:2.0 s0.5 + sharing")]}
    tok = lambda x: x["completion_tokens"] or 0
    rea = lambda x: x.get("reasoning_tokens") or 0
    rng, out = np.random.default_rng(0), []
    for task, task_arms in arms.items():
        for dr, Dr in (("dspark", "DSpark"), ("dflash2", "DFlash2")):
            ex = combo_runs(task, dr, *task_arms[0][0].split("-"))
            q = sorted(ex[0])
            B = [rng.integers(0, len(q), len(q)) for _ in range(3000)]
            per = lambda rs, f: np.array([np.mean([f(r[k]) for r in rs]) for k in q])
            E, Er, Ea = per(ex, tok), per(ex, rea), per(ex, lambda x: tok(x) - rea(x))
            for tag, label in task_arms:
                rs = combo_runs(task, dr, *tag.split("-"))
                T, Tr, Ta = per(rs, tok), per(rs, rea), per(rs, lambda x: tok(x) - rea(x))
                xs = [r[k] for r in rs for k in q]
                t = np.array([tok(x) for x in xs]); a = np.array([tok(x) - rea(x) for x in xs]); capped = np.array([x["capped"] for x in xs])
                row = {"config": f"{SHORT[task]} {Dr} {label}", "task": SHORT[task], "cap_k": CAP[task], "drafter": Dr, "arm": label, "runs": len(rs),
                       "mean_tokens": f"{T.mean():.0f}", "growth_pct": "", "growth_lo": "", "growth_hi": "", "median_ratio": f"{np.median(T / np.maximum(E, 1)):.3f}",
                       "reasoning_growth_pct": "", "answer_growth_pct": "", "answer_median_tokens": f"{np.median(a):.0f}", "answers_over_4k": int((a > 4000).sum()),
                       "answers": len(xs), "p90_tokens": f"{np.percentile(t, 90):.0f}", "over_100k_pct": f"{100 * np.mean(t > 100000):.1f}",
                       "capped_pct": f"{100 * capped.mean():.1f}", "capped_token_share_pct": f"{100 * t[capped].sum() / t.sum():.1f}",
                       "tokens_past_128k_pct": f"{100 * np.maximum(0, t - 131072).sum() / t.sum():.1f}"}
                if label != "exact":
                    b = [T[ix].sum() / E[ix].sum() for ix in B]
                    row.update(growth_pct=f"{100 * (T.sum() / E.sum() - 1):.1f}", growth_lo=f"{100 * (np.percentile(b, 2.5) - 1):.1f}",
                               growth_hi=f"{100 * (np.percentile(b, 97.5) - 1):.1f}", reasoning_growth_pct=f"{100 * (Tr.sum() / Er.sum() - 1):.1f}",
                               answer_growth_pct=f"{100 * (Ta.sum() / Ea.sum() - 1):.1f}")
                out.append(row)
    write("verbosity", out)


def greedy():
    G = f"{R}/sweep_greedy"
    caps = {"nothink-c8k": 8192, "nothink": None, "think-medium": 32768}  # None: the tasks' own (640 / 4,096)
    task_cap = {"gsm8k": 640, "mmlupro": 4096}
    accept = {}
    for line in open(f"{G}/accept.tsv"):
        job, drafter, rule, mode, mean, n = line.rstrip("\n").split("\t")
        if mean != "nan":
            accept[(drafter, "exact" if rule == "exact" else "k{}m{}".format(*rule.split(":")), mode)] = float(mean)
    runs = {}
    for d in glob.glob(f"{G}/ik-*-greedy-*"):
        m = re.fullmatch(r"ik-(dspark|dflash2)-(exact|k\d+m[0-9.]+)-greedy-(nothink(?:-c\d+k)?|think-\w+)", os.path.basename(d))
        if m:
            runs[m.groups()] = d
    rng, out = np.random.default_rng(0), []
    for mode in caps:
        for dr, Dr in (("dspark", "DSpark"), ("dflash2", "DFlash2")):
            if (dr, "exact", mode) not in runs:
                continue
            acc_mode = mode.replace("-c8k", "")  # accept.tsv records the mode without the cap tag
            for (d2, code, m2), path in sorted(runs.items()):
                if d2 != dr or m2 != mode:
                    continue
                row = {"config": f"{Dr} {code} {mode}", "drafter": Dr, "rule": code, "mode": mode,
                       "cap": caps[mode] or "task default", "accept_len": f"{accept.get((dr, code, acc_mode), float('nan')):.3f}"}
                e_acc = accept.get((dr, "exact", acc_mode))
                row["accept_gain_pct"] = f"{100 * (accept.get((dr, code, acc_mode), float('nan')) / e_acc - 1):.1f}" if e_acc else ""
                complete = True
                for task in ("gsm8k", "mmlupro"):
                    load = lambda p: {x["index"]: x for f in glob.glob(f"{p}/{task}/s*.json") for x in json.load(open(f))["items"]}
                    ex, r = load(runs[(dr, "exact", mode)]), load(path)
                    q = sorted(set(ex) & set(r))
                    complete &= bool(q) and len(q) == len(ex) == len(r)
                    cap = caps[mode] or task_cap[task]
                    capped = lambda x: bool(x.get("capped", (x.get("completion_tokens") or 0) >= cap - 1))
                    d = np.array([float(r[k]["correct"]) - float(ex[k]["correct"]) for k in q])
                    row[f"{task}_accuracy"] = f"{100 * np.mean([r[k]['correct'] for k in q]):.2f}" if q else ""
                    if code == "exact" or not q:
                        row.update({f"{task}_delta_pts": "0.00" if q else "", f"{task}_delta_lo": "", f"{task}_delta_hi": "", f"{task}_length_ratio": "1.000" if q else ""})
                    else:
                        b = [100 * d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
                        row.update({f"{task}_delta_pts": f"{100 * d.mean():.2f}", f"{task}_delta_lo": f"{np.percentile(b, 2.5):.2f}",
                                    f"{task}_delta_hi": f"{np.percentile(b, 97.5):.2f}",
                                    f"{task}_length_ratio": f"{sum(r[k]['completion_tokens'] or 0 for k in q) / sum(ex[k]['completion_tokens'] or 0 for k in q):.3f}"})
                    row[f"{task}_capped"] = sum(capped(r[k]) for k in q)
                row["complete"] = complete
                out.append(row)
    write("greedy_paired", out)


def fp8():
    summ = {(r["task"], r["drafter"], r["setting"]): r for r in csv.DictReader(open(f"{R}/summary/inkling_summary.csv")) if r["sweep"] == "combo"}
    arms = [("exact", "noshare", "exact", "exact", None), ("exact", "noshare-fp8", "FP8 trunk", "fp8trunk", "exact"),
            ("k3m2.0s0.25", "m4_12_48", "3:2.0 s0.25 + sharing", "k3m2.0s0.25+moe4:12:48", None),
            ("k3m2.0s0.25", "m4_12_48-fp8", "FP8 trunk + 3:2.0 s0.25 + sharing", "k3m2.0s0.25+moe4:12:48+fp8trunk", "3:2.0 s0.25 + sharing")]
    rng, out = np.random.default_rng(0), []
    for task in ("lcb_v6_2408_2505", "gpqa"):
        for dr, Dr in (("dspark", "DSpark"), ("dflash2", "DFlash2")):
            A = {label: combo_runs(task, dr, rel, moe) for rel, moe, label, code, twin in arms}
            if not A["exact"]:
                continue
            q = sorted(A["exact"][0])
            B = [rng.integers(0, len(q), len(q)) for _ in range(4000)]
            P = {k: np.array([np.mean([r[i]["correct"] for r in v]) for i in q]) for k, v in A.items() if v}
            for rel, moe, label, code, twin in arms:
                rs, s = A[label], summ.get((task, Dr, code), {})
                row = {"config": f"{SHORT[task]} {Dr} {label}", "task": SHORT[task], "cap_k": CAP[task], "drafter": Dr, "arm": label,
                       "trunk": "fp8" if "fp8" in code else "bf16", "runs": len(rs), "accuracy": s.get("acc_mean", ""),
                       "capped_pct": f"{100 * np.mean([r[i]['capped'] for r in rs for i in q]):.2f}" if rs else "",
                       "tokens_growth_pct": s.get("tokens_growth_pct", "") or ("0" if label == "exact" else ""), "accept_len": s.get("accept_len", "")}
                for name, ref in (("vs_exact", "exact"), ("vs_bf16", twin)):
                    if label == "exact" or ref is None or label not in P or ref not in P:
                        row.update({f"{name}_pts": "", f"{name}_lo": "", f"{name}_hi": ""})
                        continue
                    d = P[label] - P[ref]
                    b = [100 * d[ix].mean() for ix in B]
                    row.update({f"{name}_pts": f"{100 * d.mean():.2f}", f"{name}_lo": f"{np.percentile(b, 2.5):.2f}", f"{name}_hi": f"{np.percentile(b, 97.5):.2f}"})
                out.append(row)
    write("fp8_paired", out)


def twist():
    runs = [r for r in csv.DictReader(open(f"{R}/summary/inkling_runs.csv")) if r["task"] == "gpqa" and r["cap_k"] == "120" and r["complete"] == "True"]

    def arm(sweeps, d, setting):  # {problem id: [correct per run]}, {problem id: [tokens per run]}, capped items, runs, accept lens
        acc, tok, cap, n, al = {}, {}, [], 0, []
        for r in runs:
            if r["sweep"] in sweeps and r["drafter"] == d and r["setting"] == setting:
                n += 1
                al.append(float(r["accept_len"]))
                for f in glob.glob(f"{r['dir']}/gpqa/s*.json"):
                    for x in json.load(open(f))["items"]:
                        acc.setdefault(x["id"], []).append(float(x["correct"]))
                        tok.setdefault(x["id"], []).append(x["completion_tokens"])
                        cap.append(bool(x.get("capped")))
        return acc, tok, cap, n, al
    rules = [("twist", ("combo",), "w", ("1", "2", "4")), ("soft coin", ("soft rule", "baseline"), "k", ("0.25", "0.5", "1.0", "2.0"))]
    rng, out = np.random.default_rng(0), []
    for d in ("DSpark", "DFlash2"):
        for rule, sweeps, letter, ss in rules:
            ea, et, ec, en, eal = arm(sweeps, d, "exact")
            if en != 3:
                continue
            for gate in ("3:2.0", "2:1.0"):
                k, m = gate.split(":")
                for s in ss:
                    aa, at, ac, an, aal = arm(sweeps, d, f"{letter}{k}m{m}s{s}")
                    if an == 0:
                        continue
                    q = sorted(set(ea) & set(aa))
                    assert len(q) == N["gpqa"] == len(ea) == len(aa), (d, rule, gate, s, len(q))
                    A_e = np.array([np.mean(ea[i]) for i in q]); A_a = np.array([np.mean(aa[i]) for i in q])
                    T_e = np.array([np.mean(et[i]) for i in q]); T_a = np.array([np.mean(at[i]) for i in q])
                    tokr = np.mean(aal) / np.mean(eal)

                    def stats(ix):
                        lr = T_a[ix].sum() / T_e[ix].sum()
                        return 100 * (A_a[ix].mean() - A_e[ix].mean()), lr, tokr / lr
                    p = stats(np.arange(len(q)))
                    boot = np.array([stats(rng.integers(0, len(q), len(q))) for _ in range(4000)])
                    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
                    out.append({"config": f"gpqa {d} {rule} {gate} s{s}", "task": "gpqa", "cap_k": 120, "drafter": d, "rule": rule, "gate": gate,
                                "s": s, "runs": an, "exact_runs": en, "accept_len": f"{np.mean(aal):.3f}", "exact_accept_len": f"{np.mean(eal):.3f}",
                                "speedup_per_token": f"{tokr:.3f}", "acc_diff_pts": f"{p[0]:.2f}", "acc_lo": f"{lo[0]:.2f}", "acc_hi": f"{hi[0]:.2f}",
                                "accuracy": f"{100 * A_a.mean():.2f}", "exact_accuracy": f"{100 * A_e.mean():.2f}",
                                "length_ratio": f"{p[1]:.3f}", "length_lo": f"{lo[1]:.3f}", "length_hi": f"{hi[1]:.3f}",
                                "speedup_per_answer": f"{p[2]:.3f}", "answer_lo": f"{lo[2]:.3f}", "answer_hi": f"{hi[2]:.3f}",
                                "capped_pct": f"{100 * np.mean(ac):.2f}", "exact_capped_pct": f"{100 * np.mean(ec):.2f}"})
    write("twist_paired", out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = {"stacks": stacks, "lcb256": lcb256, "headtohead": headtohead, "tradeoff": tradeoff, "verbosity": verbosity, "greedy": greedy, "fp8": fp8,
            "twist": twist}
    os.makedirs(OUT, exist_ok=True)
    for name, fn in jobs.items():
        if which in (name, "all"):
            fn()
