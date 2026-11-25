"""Replay dumped Inkling-2-Mini router logits (inkling_moe_dump.sbatch) through expert-sharing settings, offline.

For each sampled verify forward (all 48 MoE calls) and each setting keep:per_request:budget: the distinct experts each
call reads (without sharing: the union of every row's top 8 by sigmoid + bias), the share of each token's routing weight
that survives (its kept top-8 weights before renormalization), and a bandwidth-bound step estimate: the bytes a step
reads (expert weights per distinct expert, the rest of each layer visit, the vocabulary head, the drafter, and the
requests' KV at their dumped lengths) against the step without sharing. That is the regime of a DGX Spark, where
Hibana's sharing gains come from; a GB200 step is further from bandwidth-bound, so its gain is smaller.
usage: inkling_moe_replay.py DUMP_DIR [DUMP_DIR ...]   (REPLAY_CSV=path appends one row per dump x setting)"""
import csv, glob, importlib.util, os, statistics, sys
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "attach", Path(__file__).resolve().parents[2] / "python/sglang/srt/layers/quantization/sharar_w3/attach.py")
attach = importlib.util.module_from_spec(spec); spec.loader.exec_module(attach)

MIB, GIB = 2**20, 2**30
EXPERT = 546.8 * MIB / 128           # one expert of one layer (checkpoint: 14.6 GiB of experts over 24 layers x 128)
VISIT = (60.5 + 19.4 + 0.6) * MIB    # a layer visit's attention, norms / loop gates and router
HEAD = 1.73 * GIB / 2                # the vocabulary head (embedding and head: 1.73 GiB)
DRAFT = 1.0 * GIB                    # the drafter's weights, read once a step (DSpark MTP 1.00 GB, DFlash2 0.99 GB)
FULL_VISITS, SWA_VISITS, WINDOW, KV_TOKEN = 8, 40, 1024, 4 * 1024  # 48 visits; bf16 K + V of 8 x 128 heads
K, E = 8, 128
GRID = [(keep, cap // 4, cap) for keep in (2, 4, 6) for cap in (24, 32, 48, 64, 96)] + [(4, 64, 128)]


def kv_bytes(seq_lens):
    return sum(FULL_VISITS * KV_TOKEN * n + SWA_VISITS * KV_TOKEN * min(n, WINDOW) for n in seq_lens)


def load(d):
    calls, fwd_seq, bias = [], {}, {}
    for f in sorted(glob.glob(f"{d}/dump_*.pt")):
        blob = torch.load(f, weights_only=False)
        bias.update({k: v for k, v in blob["bias"].items() if v is not None})
        for c in blob["calls"]:
            if "seq_lens" in c:
                fwd_seq[(f.split("_")[-2], c["fwd"])] = [int(x) for x in c["seq_lens"]] if c["seq_lens"] is not None else []
            else:
                calls.append((f.split("_")[-2], c))
    return calls, fwd_seq, bias


def replay(d):
    calls, fwd_seq, bias = load(d)
    fwds = {}
    for pid, c in calls:
        fwds.setdefault((pid, c["fwd"]), []).append(c)
    fwds = {k: v for k, v in fwds.items() if len(v) == 48}  # whole forwards only
    if not fwds:
        print(f"{d}: no whole forwards"); return
    reqs = [v[0]["rows"] // v[0]["steps"] for v in fwds.values()]
    seq = [n for k in fwds for n in fwd_seq.get(k, [])]
    print(f"\n== {Path(d).name}: {len(fwds)} forwards, live requests {statistics.mean(reqs):.1f} "
          f"(min {min(reqs)}, max {max(reqs)}), rows per request {fwds[next(iter(fwds))][0]['steps']}, "
          f"context median {statistics.median(seq) if seq else 0:.0f}")
    base_bytes, out = 0.0, {s: [0.0, [], [], []] for s in GRID}  # bytes, distinct, kept weight, rows losing experts
    d0_all = []
    for key, v in fwds.items():
        kv = kv_bytes(fwd_seq.get(key, []))
        fixed = 48 * VISIT + HEAD + DRAFT + kv
        d0 = []
        per_set = {s: [] for s in GRID}
        for c in v:
            lg = c["logits"].float(); b = bias.get(c["layer"])
            s_ = torch.sigmoid(lg); choice = s_ + b if b is not None else s_
            top = torch.sort(-choice, dim=1, stable=True).indices[:, :K]
            d0.append(int(torch.unique(top).numel()))
            w_top = s_.gather(1, top); w_top = w_top / w_top.sum(1, keepdim=True)
            for st in GRID:
                keep, per_req, budget = st
                ids, w = attach.route_budget_sigmoid(lg, b, K, keep, budget, None, c["steps"], per_request=per_req, repeat=True)
                # the kept (row, expert) pairs; a slot left at weight 0 names the row's top expert again, so route
                # those to a dummy column rather than let them overwrite a kept entry
                idx = torch.where(w > 0, ids.long(), E)
                kept = torch.zeros(lg.shape[0], E + 1, dtype=torch.bool).scatter_(1, idx, True)[:, :E]
                per_set[st].append(int(kept.any(0).sum()))
                kw = (w_top * kept.gather(1, top)).sum(1)
                out[st][2].append(kw.mean().item()); out[st][3].append((kw < 1 - 1e-6).float().mean().item())
        d0_all.append(statistics.mean(d0))
        base_bytes += fixed + EXPERT * sum(d0)
        for st in GRID:
            out[st][0] += fixed + EXPERT * sum(per_set[st]); out[st][1].append(statistics.mean(per_set[st]))
    print(f"no sharing: {statistics.mean(d0_all):.1f} distinct experts a call (of {E}); experts are "
          f"{EXPERT * 48 * statistics.mean(d0_all) * len(fwds) / base_bytes:.0%} of a step's bytes")
    print(f"{'MOE keep:per_req:budget':>24} {'experts/call':>13} {'expert reads':>13} {'est. step speedup':>18} "
          f"{'weight kept/token':>18} {'tokens losing an expert':>24}")
    rows_csv = []
    for st in GRID:
        by, dist, kw, lose = out[st]
        rows_csv.append({"dump": Path(d).name, "moe": ":".join(map(str, st)), "forwards": len(fwds),
                         "live_requests": round(statistics.mean(reqs), 1), "experts_per_call_noshare": round(statistics.mean(d0_all), 1),
                         "experts_per_call": round(statistics.mean(dist), 1),
                         "expert_reads_change": round(statistics.mean(dist) / statistics.mean(d0_all) - 1, 3),
                         "est_step_speedup_bw_bound": round(base_bytes / by, 3), "weight_kept_per_token": round(statistics.mean(kw), 4),
                         "tokens_losing_an_expert": round(statistics.mean(lose), 3)})
        print(f"{':'.join(map(str, st)):>24} {statistics.mean(dist):>13.1f} {statistics.mean(dist) / statistics.mean(d0_all) - 1:>+13.0%} "
              f"{base_bytes / by:>17.2f}x {statistics.mean(kw):>18.1%} {statistics.mean(lose):>24.0%}")
    if os.environ.get("REPLAY_CSV"):
        new = not os.path.exists(os.environ["REPLAY_CSV"])
        with open(os.environ["REPLAY_CSV"], "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0])); new and w.writeheader(); w.writerows(rows_csv)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        replay(d)
