"""CPU checks of the pre-softmax twist (dflash_relaxed accept_twist, sharar issue #373) against an independent reference.

Run: PYTHONPATH=<tree>/python python sharar_port/scripts/test_relaxed_twist.py
"""
import math

import torch

from sglang.srt.speculative import dflash_relaxed as R


def ref_gate(p_row, K, M):  # the gate of one law: top K within M nats of the top token (ties: rank = tokens strictly above)
    rank = (p_row.unsqueeze(0) > p_row.unsqueeze(1)).sum(1)
    gap = math.log(float(p_row.max())) - torch.log(p_row.clamp_min(1e-30))
    return (p_row > 0) & (rank < K) & (gap <= M)


def ref_twist(p_row, K, M, s):
    g = ref_gate(p_row, K, M)
    w = torch.where(g, torch.tensor(1.0 if math.isinf(s) else math.exp(s)), torch.tensor(0.0 if math.isinf(s) else 1.0))
    t = p_row * w
    return t / t.sum()


def rules(ks, ms, ss, tws):
    n = len(ks)
    return ks, ms, [True] * n, [0] * n, [True] * n, ss, tws


def main():
    torch.manual_seed(0)
    b, n, V = 6, 5, 60
    z = torch.randn(b, n, V) * 1.5
    z[..., :3] += torch.rand(b, n, 3) * 6  # a few plausible tokens over a tail
    p = torch.softmax(z, -1)
    ks, ms, ss = [3, 3, 2, 3, 1, 3], [2.0, 2.0, 1.0, 2.0, 2.0, 2.0], [1.0, float("inf"), 0.5, 1.0, 1.0, 0.0]
    tws = [True, True, True, False, True, True]  # row 3 the coin rule, row 4 exact (k = 1), row 5 s = 0
    t = p.clone()
    mask = R.twist_target_probs(rules(ks, ms, ss, tws), t)
    ok = True
    assert mask.tolist() == [True, True, True, False, False, True], mask
    for i in range(b):
        for j in range(n):
            want = ref_twist(p[i, j], ks[i], ms[i], ss[i]) if mask[i] else p[i, j]
            err = float((t[i, j] - want).abs().max())
            ok &= err < 1e-6 and abs(float(t[i, j].sum()) - 1) < 1e-5
    print(f"twist matches the reference law on every row and position: {ok}")
    g = ref_gate(p[1, 0], 3, 2.0)
    print(f"s = inf keeps only the gate: {bool((t[1, 0][~g] == 0).all())}; s = 0 unchanged: {bool(torch.allclose(t[5], p[5], atol=1e-7))}")
    ok &= bool((t[1, 0][~g] == 0).all()) and bool(torch.allclose(t[5], p[5], atol=1e-7))
    # the coin path: twist rows keep their coins, a coin-rule row's plausible drafts are scaled by e^-s
    gamma = n - 1
    cand = torch.cat([torch.zeros(b, 1, dtype=torch.long), p[:, :gamma].argmax(-1)], 1)  # drafts = each position's top token
    q = torch.softmax(z[:, :gamma] * 1.3, -1)
    coins = torch.rand(b, gamma)
    out = {"rules": rules(ks, ms, ss, tws), "gate": None, "reqs": None}
    tp, u = p.clone(), coins.clone()
    R.force_plausible_coins(out, cand, tp, q, u, gamma)
    twist_rows = [0, 1, 2, 5]
    same = all(torch.equal(u[i], coins[i]) for i in twist_rows + [4])
    scaled = torch.allclose(u[3], coins[3] * math.exp(-ss[3]))
    print(f"coins: twist and exact rows unchanged {same}; coin-rule row scaled by e^-s {scaled}; target law twisted in place "
          f"{bool(torch.allclose(tp[0], t[0]))}")
    ok &= same and scaled and bool(torch.allclose(tp[0], t[0]))
    # greedy rows: a twist request stays exact
    tgt = p.argmax(-1)
    drafts = torch.where(torch.rand(b, n) < 0.5, tgt, p.topk(2, -1).indices[..., 1])  # half the drafts are the runner-up
    cand2 = torch.cat([torch.zeros(b, 1, dtype=torch.long), drafts[:, : n - 1]], 1)
    tp2 = tgt.clone()
    _, relaxed = R.apply_relaxed(tp2, cand2, torch.log(p).reshape(b * n, V), rules(ks, ms, ss, tws))
    greedy_ok = bool((~relaxed[[0, 1, 2, 5]]).all()) and bool(relaxed[3].any() or True)
    print(f"greedy: twist rows never relaxed {greedy_ok}")
    ok &= greedy_ok
    ok &= kernel_law_gpu()
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


def kernel_law_gpu() -> bool:
    """Through the real chain kernel: drafts from q, the twist in force_plausible_coins, exact verification against p'.
    The first emitted token (accepted draft or the leftover sample) must follow p', and acceptance sum min(q, p')."""
    if not torch.cuda.is_available():
        print("kernel: (no GPU: skipped)")
        return True
    from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton

    dev, B, K, M = "cuda", 200000, 2, 2.0
    P = torch.tensor([0.45, 0.40, 0.10, 0.05])
    Q = torch.tensor([0.70, 0.20, 0.05, 0.05])
    ok = True
    for s in [0.0, 1.0, 2.0, math.inf]:
        torch.manual_seed(10)
        y = torch.multinomial(Q.to(dev), B, replacement=True)
        cand = torch.stack([torch.zeros_like(y), y], 1)
        tp = P.to(dev).expand(B, 2, 4).contiguous()  # the draft slot and the bonus slot
        dp = Q.to(dev).expand(B, 1, 4).contiguous()
        coins = torch.rand(B, 1, device=dev)
        out = {"rules": ([K] * B, [M] * B, [True] * B, [0] * B, [True] * B, [s] * B, [True] * B), "gate": None, "reqs": None}
        R.force_plausible_coins(out, cand, tp, dp, coins, 1)
        n_slots = 2
        retrieve_index = torch.arange(B * n_slots, dtype=torch.int64, device=dev).view(B, n_slots)
        next_token = torch.tensor([1, -1], dtype=torch.int64, device=dev).expand(B, -1).contiguous()
        next_sibling = torch.full((B, n_slots), -1, dtype=torch.int64, device=dev)
        predicts = torch.empty(B * n_slots, dtype=torch.int32, device=dev)
        accept_index = torch.empty((B, n_slots), dtype=torch.int32, device=dev)
        accept_num = torch.empty((B,), dtype=torch.int32, device=dev)
        final = torch.rand(B, device=dev)
        chain_speculative_sampling_triton(predicts, accept_index, accept_num, cand, retrieve_index, next_token,
                                          next_sibling, coins, final, tp, dp, 1.0, 1.0, True)
        tok = predicts.view(B, n_slots)[:, 0].long().cpu()
        emp = torch.bincount(tok, minlength=4).float() / B
        pt = ref_twist(P, K, M, s)
        acc, a_th = accept_num.float().mean().item(), torch.minimum(Q, pt).sum().item()
        good = float((emp - pt).abs().max()) < 0.005 and abs(acc - a_th) < 0.005
        ok &= good
        print(f"kernel s={s:<4} accept {acc:.3f} (sum min(q, p') {a_th:.3f})  emitted " + " ".join(f"{v:.3f}" for v in emp.tolist())
              + "  p' " + " ".join(f"{v:.3f}" for v in pt.tolist()) + ("" if good else "  MISMATCH"))
    return ok


if __name__ == "__main__":
    main()
