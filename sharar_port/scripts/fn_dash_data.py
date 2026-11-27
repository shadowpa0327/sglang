#!/usr/bin/env python3
"""The Flash-Next sweeps dashboard's datasets, in the Inkling-2-Mini Sweeps dashboard's shapes (same ids and columns, so
its charts draw them unchanged): soft_gpqa, lcb_soft, tradeoff and headtohead, from the gated-vs-ungated sweep's runs.

Stack: Qwen3.8-Flash-Next with 3-bit QAD copies + expert sharing 4:12:64, 248K output cap, thinking on, T 1.0, top-p 0.95,
top-k 20. Drafters: MTP (the checkpoint's own layer, 3 top-1 drafts a round) and DFlash2 (block 8, sampled drafts). Rules:
exact; ungated (Hibana's sampled rule) and gated 3:2.0 / 2:1.0 at s = 0.25, 0.5, 1, 2. GPQA Diamond (198) x3 seeds,
LiveCodeBench v6 (175) x2. Only runs of the references' build lineage on the pinned harness count (fn_gvu_paired.runs).
Accepted length is per arm (the seeds of an arm share its server): the mean of its server logs' "accept len" lines.
Paired comparisons resample problems with numpy default_rng(0), 4000 draws.

Usage: python fn_dash_data.py [OUT_DIR]   (needs numpy; default sharar_port/results/dash)
"""
import csv
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fn_gvu_paired import PORT, accept, runs  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else f"{PORT}/results/dash"
DRAFTERS = {"MTP": {"exact": "fastqadmtpexact", "ungated (Hibana)": "fastqadmtpu", "gated 3:2.0": "fastqadmtp32soft", "gated 2:1.0": "fastqadmtpsoft"},
            "DFlash2": {"exact": "fastqadexact", "ungated (Hibana)": "fastqadu", "gated 3:2.0": "fastqad32soft", "gated 2:1.0": "fastqadsoft"}}
S = {"0.25": "0.25", "0.5": "0.5", "1": "1.0", "2": "2.0"}  # arm suffix -> the dashboard's s label
RELAX = {"ungated (Hibana)": "1000000:inf", "gated 3:2.0": "3:2.0", "gated 2:1.0": "2:1.0"}
TASKS = {"gpqa": ("gpqa", 248), "lcb_v6": ("lcb", 248)}


def settings(drafter):  # (rule, s label, arm) in the dashboard's order: exact, then each rule by s
    d = DRAFTERS[drafter]
    yield "exact", "", d["exact"]
    for rule in ("ungated (Hibana)", "gated 3:2.0", "gated 2:1.0"):
        for suf, lab in S.items():
            yield rule, lab, f"{d[rule]}{suf}"


def label(rule, s):  # the setting's short name, as the Inkling configs spell it
    return "exact" if rule == "exact" else (f"ungated s{s}" if rule.startswith("ungated") else f"{rule.split()[1]} s{s}")


def arm_stats(rs, q):  # per-run accuracy, per-problem pass rate and mean length, capped share, pooled tokens
    accs = [100 * np.mean([float(r[i]["correct"]) for i in q]) for r in rs]
    A = np.array([np.mean([float(r[i]["correct"]) for r in rs]) for i in q])
    T = np.array([np.mean([r[i]["completion_tokens"] for r in rs]) for i in q])
    cap = np.mean([bool(r[i].get("capped")) for r in rs for i in q])
    capped = sum(bool(r[i].get("capped")) for r in rs for i in q)
    fin = [float(r[i]["correct"]) for r in rs for i in q if not r[i].get("capped")]
    return accs, A, T, cap, capped, (np.mean(fin) if fin else float("nan"))


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    for r in rows:
        for k in r:
            if r[k] in ("-0.00", "-0.000", "-0.0"):
                r[k] = r[k][1:]
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT}/{name}.csv: {len(rows)} rows")


def main():
    rng = np.random.default_rng(0)
    soft, lcb, trade, h2h = [], [], [], []
    for task, (short, cap_k) in TASKS.items():
        for drafter in DRAFTERS:
            ex_runs, _ = runs(DRAFTERS[drafter]["exact"], task)
            if not ex_runs:
                continue
            q = sorted(ex_runs[0])
            e_accs, A_e, T_e, e_cap, e_capped, e_fin = arm_stats(ex_runs, q)
            e_al = accept(DRAFTERS[drafter]["exact"], task)
            e_acc = statistics.mean(e_accs)
            per = {}
            for rule, s, arm in settings(drafter):
                rs, _ = runs(arm, task)
                if not rs:
                    continue
                accs, A, T, cap, capped, fin = arm_stats(rs, q)
                al = accept(arm, task)
                acc = statistics.mean(accs)
                growth = 100 * (T.mean() / T_e.mean() - 1)
                paired = float(np.median(T / T_e))
                rounds = (T.mean() / al) / (T_e.mean() / e_al)
                tok = al / e_al
                per[(rule, s)] = (rs, A, T, al)
                common = {"rule": rule, "s": s, "relax": f"{RELAX[rule]}:{s}" if rule != "exact" else ""}
                ex = rule == "exact"
                if task == "gpqa":
                    soft.append({"config": f"{drafter} {label(rule, s)}", "drafter": drafter, **common,
                                 "accuracy": f"{acc:.2f}", "acc_std": f"{statistics.stdev(accs):.2f}" if len(accs) > 1 else "",
                                 "acc_seeds": " / ".join(f"{a:.2f}" for a in accs), "delta_pts": "0" if ex else f"{acc - e_acc:.2f}",
                                 "accept_len": f"{al:.3f}", "tokens_mean": f"{T.mean():.0f}", "tokens_growth_pct": "0" if ex else f"{growth:.1f}",
                                 "paired_length_ratio": "1" if ex else f"{paired:.3f}", "rounds_per_answer": "1" if ex else f"{rounds:.3f}",
                                 "capped": str(capped), "seeds": str(len(rs))})
                else:
                    d = A - A_e
                    fc = -100 * (cap - e_cap) * e_fin
                    lcb.append({"config": f"{drafter} {label(rule, s)}", "drafter": drafter, **common,
                                "pass_at_1": f"{acc:.2f}", "acc_std": f"{statistics.stdev(accs):.2f}" if len(accs) > 1 else "",
                                "delta_pts": "0.00" if ex else f"{acc - e_acc:.2f}", "capped_pct": f"{100 * cap:.2f}", "capped": str(capped),
                                "pass_uncapped": f"{100 * fin:.2f}", "from_cap_pts": "0.00" if ex else f"{fc:.2f}",
                                "from_finished_pts": "0.00" if ex else f"{100 * d.mean() - fc:.2f}", "accept_len": f"{al:.3f}",
                                "tokens_mean": f"{T.mean():.0f}", "tokens_growth_pct": "0" if ex else f"{growth:.1f}",
                                "paired_length_ratio": "1" if ex else f"{paired:.3f}", "rounds_per_answer": "1" if ex else f"{rounds:.3f}",
                                "seeds": str(len(rs))})
                ans = tok / (1 + (0 if ex else growth) / 100)
                trade.append({"config": f"{short} {drafter} {label(rule, s)}", "task": short, "drafter": drafter, "rule": rule, "s": s,
                              "accuracy": f"{acc:.2f}", "delta_pts": f"{acc - e_acc:.2f}", "accept_len": f"{al:.3f}",
                              "speedup_per_token": f"{tok:.2f}", "tokens_growth_pct": "0" if ex else f"{growth:.1f}",
                              "rounds_per_answer": "1.000" if ex else f"{rounds:.3f}", "speedup_per_answer": f"{ans:.2f}",
                              "speedup_per_correct": f"{ans * acc / e_acc:.2f}", "capped_pct": f"{100 * cap:.2f}", "cap_k": str(cap_k),
                              "seeds": str(len(rs))})
            # each gated setting against the ungated rule at s 0.5 on the same problems
            if ("ungated (Hibana)", "0.5") not in per:
                continue
            _, A_u, T_u, al_u = per[("ungated (Hibana)", "0.5")]
            for rule, s, lab in (("gated 3:2.0", "0.5", "3:2.0 s0.5"), ("gated 3:2.0", "1.0", "3:2.0 s1"), ("gated 2:1.0", "0.5", "2:1.0 s0.5"), ("gated 2:1.0", "1.0", "2:1.0 s1")):
                if (rule, s) not in per:
                    continue
                _, A_g, T_g, al_g = per[(rule, s)]
                tokr = al_g / al_u

                def stats(ix):
                    lr = T_g[ix].sum() / T_u[ix].sum()
                    a = tokr / lr
                    return 100 * (A_g[ix].mean() - A_u[ix].mean()), lr, a, a * A_g[ix].mean() / A_u[ix].mean()
                p = stats(np.arange(len(q)))
                boot = np.array([stats(rng.integers(0, len(q), len(q))) for _ in range(4000)])
                lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
                h2h.append({"config": f"{short} {drafter} {lab}", "task": short, "drafter": drafter, "gated": lab, "rule": rule, "s": s,
                            "token_ratio": f"{tokr:.3f}", "answer_ratio": f"{p[2]:.3f}", "answer_lo": f"{lo[2]:.3f}", "answer_hi": f"{hi[2]:.3f}",
                            "acc_diff_pts": f"{p[0]:.2f}", "acc_lo": f"{lo[0]:.2f}", "acc_hi": f"{hi[0]:.2f}",
                            "correct_ratio": f"{p[3]:.3f}", "correct_lo": f"{lo[3]:.3f}", "correct_hi": f"{hi[3]:.3f}",
                            "length_ratio": f"{p[1]:.3f}", "length_lo": f"{lo[1]:.3f}", "length_hi": f"{hi[1]:.3f}", "problems": str(len(q))})
    trade.sort(key=lambda r: (r["task"] != "gpqa", r["drafter"] != "MTP", r["rule"] != "exact", r["rule"], float(r["s"] or 0)))
    for name, rows in (("soft_gpqa", soft), ("lcb_soft", lcb), ("tradeoff", trade), ("headtohead", h2h)):
        if rows:
            write(name, rows)
        else:
            print(f"{name}: no rows yet")


if __name__ == "__main__":
    main()
