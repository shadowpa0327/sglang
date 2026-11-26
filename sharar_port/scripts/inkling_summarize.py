"""Summarize the Inkling-2-Mini GPQA Diamond sweeps into CSVs.

Reads the exact DSpark baseline (runs_inkling/ik-dspark-g120k-s*), the soft-rule sweep (runs_inkling/sweep_soft) and the
expert-sharing sweep (runs_inkling/sweep_moe), their acceptance logs (accept.tsv) and the sharing gain estimates
(summary/moe_replay.csv from inkling_moe_replay.py with REPLAY_CSV), and writes summary/inkling_runs.csv (one row per
run) and summary/inkling_summary.csv (one row per configuration: mean and std over complete seeds, the change against
the same drafter's exact runs). A seed counts as complete with all 198 items.
usage: inkling_summarize.py [RUNS_DIR]"""
import csv, glob, json, os, re, statistics, sys
from collections import defaultdict

RUNS = sys.argv[1] if len(sys.argv) > 1 else "/ddn/scratch/cornell/cchang/sharar_port/runs_inkling"
OUT = f"{RUNS}/summary"; os.makedirs(OUT, exist_ok=True)
N_ITEMS = {"gpqa": 198, "lcb_v6_2408_2505": 454}  # a seed is complete with all of its task's items
DRAFTER = {"dspark": "DSpark", "dflash2": "DFlash2"}


def sweep_dirs(kind):  # sweep_<kind> and sweep_<kind>_<task> for known tasks only: never a quarantined folder. The soft and
    # sharing sweeps keep GPQA in sweep_<kind>; the combined sweep writes sweep_combo_gpqa
    return [f"{RUNS}/sweep_{kind}"] + [f"{RUNS}/sweep_{kind}_{t}" for t in N_ITEMS]


def task_of(run_dir):
    tasks = [os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{run_dir}/*/s*.json")]
    return tasks[0] if tasks else "gpqa"


def items(run_dir):
    out = {}
    for f in glob.glob(f"{run_dir}/{task_of(run_dir)}/s*.json"):
        j = json.load(open(f))
        for x in (j["items"] if isinstance(j, dict) else j):
            out[x["id"]] = x
    return list(out.values())


def accept_soft():  # (sweep directory, drafter, code) -> accept length, averaged over the config's servers
    acc = defaultdict(list)
    for p in [f"{d}/accept.tsv" for d in sweep_dirs("soft") if os.path.exists(f"{d}/accept.tsv")]:
        for line in open(p):
            job, drafter, rule, code, mean, n = line.rstrip("\n").split("\t")
            if mean != "nan":
                acc[(os.path.basename(os.path.dirname(p)), drafter, code)].append(float(mean))
    return {k: round(statistics.mean(v), 3) for k, v in acc.items()}


def accept_moe():  # (sweep directory, drafter, moe, batch, seed) -> mean accept length
    acc = {}
    for p in [f"{d}/accept.tsv" for d in sweep_dirs("moe") if os.path.exists(f"{d}/accept.tsv")]:
        for line in open(p):
            job, drafter, moe, b, seed, mean, n = line.rstrip("\n").split("\t")
            if mean != "nan":
                acc[(os.path.basename(os.path.dirname(p)), drafter, moe, b, seed)] = float(mean)
    return acc


def soft_rule(code):
    if code == "exact":
        return "exact", "", ""
    m = re.fullmatch(r"u([0-9.]+)", code)
    if m:
        return "ungated (Hibana)", "", m.group(1)
    m = re.fullmatch(r"([kw])(\d+)m([0-9.]+)s([0-9.]+)", code)  # k: the soft coin; w: the pre-softmax twist (sharar #373)
    return f"{'gated' if m.group(1) == 'k' else 'twist'} {m.group(2)}:{m.group(3)}", f"{m.group(2)}:{m.group(3)}", m.group(4)


runs = []
# the exact DSpark baseline (sglang-main tree, 16 live requests a seed)
def log_accept(path):  # mean of a server log's "accept len" lines
    v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(path, errors="ignore").read())] if os.path.exists(path) else []
    return round(statistics.mean(v), 3) if v else ""


BASE_LOGS = os.path.expanduser("~/sglang/sharar_port/logs/inkling_gpqa_server_g{seed}_237591.log")  # one server a seed
for d in sorted(glob.glob(f"{RUNS}/ik-dspark-g120k-s[0-9]")):
    runs.append(dict(sweep="baseline", drafter="DSpark", setting="exact", rule="exact", gate="", s="", keep="", per_request="",
                     budget="", batch=16, cap_k=120, seed=int(d[-1]), dir=d, accept_len=log_accept(BASE_LOGS.format(seed=d[-1]))))
sa = accept_soft()
for d in sorted(x for sd in sweep_dirs("soft") for x in glob.glob(f"{sd}/ik-*-g*k-s[0-9]")):
    m = re.fullmatch(r"ik-(dspark|dflash2)-(.+?)(-lcb_v6_2408_2505)?-g(\d+)k-s(\d)", os.path.basename(d))
    drafter, code, _, cap_k, seed = m.groups()
    rule, gate, s = soft_rule(code)
    runs.append(dict(sweep="soft rule", drafter=DRAFTER[drafter], setting=code, rule=rule, gate=gate, s=s, keep="", per_request="",
                     budget="", batch=16, cap_k=int(cap_k), seed=int(seed), dir=d,
                     accept_len=sa.get((os.path.basename(os.path.dirname(d)), drafter, code), "")))
ma = accept_moe()
for d in sorted(x for sd in sweep_dirs("moe") for x in glob.glob(f"{sd}/ik-*-b*-g*k-s[0-9]")):
    m = re.fullmatch(r"ik-(dspark|dflash2)-m(\d+)_(\d+)_(\d+)-b(\d+)(-lcb_v6_2408_2505)?-g(\d+)k-s(\d)", os.path.basename(d))
    drafter, keep, per, budget, b, _, cap_k, seed = m.groups()
    moe = f"{keep}:{per}:{budget}"
    runs.append(dict(sweep="expert sharing", drafter=DRAFTER[drafter], setting=moe, rule="exact", gate="", s="", keep=int(keep),
                     per_request=int(per), budget=int(budget), batch=int(b), cap_k=int(cap_k), seed=int(seed), dir=d,
                     accept_len=ma.get((os.path.basename(os.path.dirname(d)), drafter, moe, b, seed), "")))

LOGS = os.path.expanduser("~/sglang/sharar_port/logs")


def sharing_valid(tag, batch=16):
    """A sharing run's own server log: no expert sharing inside the prefill CUDA-graph capture (fixed 9f5d962) and a
    decode graph at every batch size up to its batch (no padded rows). '' when the log is missing."""
    logs = sorted(glob.glob(f"{LOGS}/inkling_moe_server_{tag}_*.log") + glob.glob(f"{LOGS}/inkling_combo_server_{tag}_*.log"),
                  key=os.path.getmtime)
    if not logs:
        return ""
    text = open(logs[-1], errors="ignore").read().replace("\r", "\n")
    a, b = text.find("Capture target prefill CUDA graph begin"), text.find("Capture target prefill CUDA graph end")
    leak = a >= 0 and "expert sharing in decode/verify" in text[a:b if b > a else len(text)]
    sizes = len(set(re.findall(r"Capturing batches \(bs=(\d+)", text)))
    return (not leak) and sizes >= batch


# relaxed verification and expert sharing alone and together (inkling_combo_sweep.sbatch), one seed a server at 16 live
def accept_combo():  # (task, drafter, relax, moe, seed, trunk) -> accept length; the task is the sweep folder's (sweep_combo_<task>)
    acc = {}
    for d in sweep_dirs("combo"):
        p = f"{d}/accept.tsv"
        if not os.path.exists(p) or not os.path.basename(d).startswith("sweep_combo_"):
            continue
        task = os.path.basename(d)[len("sweep_combo_"):]
        for line in open(p):
            f = line.rstrip("\n").split("\t")  # 7 columns before the trunk column (bf16), 8 since
            job, drafter, relax, moe, seed, mean, n = f[:7]
            if mean != "nan":
                acc[(task, drafter, relax, moe, seed, f[7] if len(f) > 7 else "bf16")] = float(mean)
    return acc


def relax_of(code):  # the RELAX string of a relax code
    if code == "exact":
        return "exact"
    m = re.fullmatch(r"u([0-9.]+)", code)
    if m:
        return f"1000000:inf:{m.group(1)}"
    m = re.fullmatch(r"([kw])(\d+)m([0-9.]+)s([0-9.]+)", code)
    return f"{m.group(2)}:{m.group(3)}:{m.group(4)}" + ("+twist" if m.group(1) == "w" else "")


ca = accept_combo()
for d in sorted(x for sd in sweep_dirs("combo") for x in glob.glob(f"{sd}/ik-*-g*k-s[0-9]")):
    m = re.fullmatch(r"ik-(dspark|dflash2)-(exact|u[0-9.]+|[kw]\d+m[0-9.]+s[0-9.]+)-(noshare|m(\d+)_(\d+)_(\d+))(-fp8)?-(lcb_v6_2408_2505|gpqa)-g(\d+)k-s(\d)",
                     os.path.basename(d))
    drafter, rcode, mcode, keep, per, budget, fp8, task, cap_k, seed = m.groups()
    rule, gate, s_ = soft_rule(rcode)
    moe = f"{keep}:{per}:{budget}" if keep else "none"
    # exact, a relax code, moe<keep:per:budget>, or several joined by "+"; "fp8trunk" for sharar's FP8 trunk (never "exact")
    setting = "+".join([p for p in (rcode if rcode != "exact" else "", f"moe{moe}" if keep else "", "fp8trunk" if fp8 else "") if p]) or "exact"
    runs.append(dict(sweep="combo", drafter=DRAFTER[drafter], setting=setting, rule=rule, gate=gate, s=s_,
                     keep=int(keep) if keep else "", per_request=int(per) if per else "", budget=int(budget) if budget else "",
                     batch=16, cap_k=int(cap_k), seed=int(seed), dir=d, accept_len=ca.get((task, drafter, relax_of(rcode), moe, seed, "fp8" if fp8 else "bf16"), "")))

for r in runs:
    it = items(r["dir"])
    r["_items"] = it
    r["task"] = task_of(r["dir"])
    toks = [x.get("completion_tokens") or 0 for x in it]
    r.update(model="Inkling-2-Mini", items=len(it), complete=len(it) == N_ITEMS.get(r["task"], -1), correct=sum(bool(x.get("correct")) for x in it),
             accuracy=round(100 * sum(bool(x.get("correct")) for x in it) / len(it), 2) if it else "",
             capped=sum(bool(x.get("capped")) for x in it), median_tokens=int(statistics.median(toks)) if toks else "",
             unparsed=sum(1 for x in it if not x.get("capped") and not x.get("pred")),  # answer regex found no letter
             mean_reasoning_tokens=int(statistics.mean(x.get("reasoning_tokens") or 0 for x in it)) if it else "",
             valid=(sharing_valid(os.path.basename(r["dir"]), r["batch"]) if r["sweep"] == "expert sharing" or (r["sweep"] == "combo" and r["keep"] != "")
                    else True),
             mean_tokens=int(statistics.mean(toks)) if toks else "")

cols = ["model", "task", "cap_k", "sweep", "drafter", "setting", "rule", "gate", "s", "keep", "per_request", "budget", "batch", "seed", "items",
        "complete", "valid", "correct", "accuracy", "capped", "unparsed", "median_tokens", "mean_tokens", "mean_reasoning_tokens",
        "accept_len", "dir"]
with open(f"{OUT}/inkling_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows({k: r.get(k, "") for k in cols} for r in runs)

# per configuration
groups = defaultdict(list)
for r in runs:
    groups[(r["task"], r["cap_k"], r["sweep"], r["drafter"], r["setting"], r["batch"])].append(r)
exact, exact_len = {}, {}
# a combined-sweep arm is compared with that sweep's own exact arm (same build, run alongside); every other sweep keeps
# the exact runs outside it
ref_group = lambda sweep: "combo" if sweep == "combo" else "other"


def per_question_tokens(rs):  # question id -> mean completion tokens over the given runs
    acc = defaultdict(list)
    for r in rs:
        for x in r["_items"]:
            acc[x["id"]].append(x.get("completion_tokens") or 0)
    return {q: statistics.mean(v) for q, v in acc.items()}


for (task, cap_k, sweep, drafter, setting, b), rs in groups.items():
    if setting == "exact":
        done = [r for r in rs if r["complete"]]
        if done:
            exact.setdefault((task, cap_k, drafter, ref_group(sweep)), []).extend(r["accuracy"] for r in done)
            exact_len.setdefault((task, cap_k, drafter, ref_group(sweep)), []).extend(done)
replay = {}
p = f"{OUT}/moe_replay.csv"
for row in csv.DictReader(open(p)) if os.path.exists(p) else []:
    replay[(row["dump"], row["moe"])] = row
summary = []
for (task, cap_k, sweep, drafter, setting, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], str(kv[0][4]), kv[0][5])):
    done = [r for r in rs if r["complete"] and r["valid"] is not False]
    accs = [r["accuracy"] for r in done]
    ref = (task, cap_k, drafter, ref_group(sweep))
    ex = statistics.mean(exact[ref]) if exact.get(ref) else None
    est = replay.get((f"{drafter.lower()}_b{b}", setting), {}) if sweep == "expert sharing" else {}
    al = [float(r["accept_len"]) for r in rs if r["accept_len"] != ""]
    first = rs[0]
    # output-length growth against the same drafter's exact runs: mean tokens, and the median over questions of each
    # question's mean length (over seeds) relative to its exact mean length
    tok = [x.get("completion_tokens") or 0 for r in done for x in r["_items"]]
    ex_runs = exact_len.get(ref, [])
    ex_tok = [x.get("completion_tokens") or 0 for r in ex_runs for x in r["_items"]]
    growth = round(100 * (statistics.mean(tok) / statistics.mean(ex_tok) - 1), 1) if tok and ex_tok and setting != "exact" else ""
    pq, pe = per_question_tokens(done), per_question_tokens(ex_runs)
    ratios = [pq[q] / pe[q] for q in pq if q in pe and pe[q] > 0]
    paired = round(statistics.median(ratios), 3) if ratios and setting != "exact" else ""
    # verify rounds an answer takes (tokens / accept length) against the exact runs': below 1, fewer rounds per answer
    ex_al = [float(r["accept_len"]) for r in ex_runs if r["accept_len"] != ""]
    steps = (round((statistics.mean(tok) / statistics.mean(al)) / (statistics.mean(ex_tok) / statistics.mean(ex_al)), 3)
             if tok and al and ex_tok and ex_al and setting != "exact" else "")
    summary.append(dict(
        model="Inkling-2-Mini", task=task, cap_k=cap_k, sweep=sweep, drafter=drafter, setting=setting, rule=first["rule"], gate=first["gate"], s=first["s"],
        keep=first["keep"], per_request=first["per_request"], budget=first["budget"],
        call_cap=min(first["budget"], first["per_request"] * b) if sweep == "expert sharing" else "", batch=b,
        seeds_complete=len(done), seeds_started=len(rs),
        acc_mean=round(statistics.mean(accs), 2) if accs else "", acc_std=round(statistics.stdev(accs), 2) if len(accs) > 1 else "",
        acc_by_seed=" / ".join(f"{r['accuracy']}" for r in sorted(done, key=lambda r: r["seed"])),
        delta_vs_exact_pts=round(statistics.mean(accs) - ex, 2) if accs and ex is not None and setting != "exact" else "",
        capped_total=sum(r["capped"] for r in done), unparsed_total=sum(r["unparsed"] for r in done),
        capped_rate_pct=round(100 * sum(r["capped"] for r in done) / sum(r["items"] for r in done), 2) if done else "",
        median_tokens=int(statistics.median(tok)) if tok else "", tokens_growth_pct=growth, paired_length_ratio=paired,
        verify_steps_ratio=steps,
        mean_reasoning_tokens=int(statistics.mean(r["mean_reasoning_tokens"] for r in done)) if done else "",
        invalid_runs=sum(1 for r in rs if r["valid"] is False), mean_tokens=int(statistics.mean(r["mean_tokens"] for r in done)) if done else "",
        accept_len=round(statistics.mean(al), 3) if al else "",
        est_speedup_bw_bound=est.get("est_step_speedup_bw_bound", ""), experts_per_call=est.get("experts_per_call", ""),
        experts_per_call_noshare=est.get("experts_per_call_noshare", ""), weight_kept_per_token=est.get("weight_kept_per_token", "")))
with open(f"{OUT}/inkling_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print(f"{len(runs)} runs ({sum(r['complete'] for r in runs)} complete), {len(summary)} configurations -> {OUT}/inkling_summary.csv")
for s in summary:
    print(f"{s['task'][:4]:4s} {s['cap_k']}k {s['sweep']:15s} {s['drafter']:8s} {str(s['setting']):18s} b{s['batch']:<3} seeds {s['seeds_complete']}/{s['seeds_started']} "
          f"acc {s['acc_mean']!s:>6} ±{s['acc_std']!s:<5} Δ {s['delta_vs_exact_pts']!s:>6} capped {s['capped_total']:>3} accept {s['accept_len']!s:>6} "
          f"tokens {s['mean_tokens']!s:>6} ({s['tokens_growth_pct']!s:>5}%, paired x{s['paired_length_ratio']!s:<5})")
