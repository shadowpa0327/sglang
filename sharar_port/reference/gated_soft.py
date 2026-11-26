"""Gated soft acceptance for speculative decoding (sampled requests): a reference implementation and a Monte Carlo check.

A draft y ~ q is accepted when u * q(y) < e^{s_y} * p(y), where s_y = s for drafts in the target's top K within M nats of its
top token and 0 otherwise; at a rejection the replacement comes from (p - q)+. s = 0 is exact speculative sampling, and
K = vocabulary, M = inf is the ungated rule. gated_soft.tex has the definitions and the proof that the emitted token's law
pi(y) = min(q, e^{s_y} p)(y) + c * r(y) is a distribution with pi <= e^s p in the gate and pi <= p outside it.
Run this file (needs torch) to check that law by simulation, and that the batched coin form used in the SGLang fork
(dflash_relaxed.force_plausible_coins + the chain kernel's coin * q < p test) accepts exactly the drafts the reference does.
"""
import math
import torch


def in_gate(p_row: torch.Tensor, y: int, K: int = 3, M: float = 2.0) -> bool:
    """Is draft token y among the target's top K and within M nats of its top token?"""
    p_y = p_row[y]
    if p_y <= 0:
        return False
    rank = int((p_row > p_y).sum())                      # tokens strictly more likely than y
    gap = math.log(float(p_row.max())) - math.log(float(p_y))
    return rank < K and gap <= M


def gated_soft_verify(p, q, drafts, K=3, M=2.0, s=0.5, generator=None):
    """Verify one request's draft chain with the gated soft rule.

    p:      [gamma + 1, V] target probabilities (after temperature) at each draft position and the bonus position
    q:      [gamma, V]     drafter probabilities the drafts were sampled from
    drafts: [gamma]        draft token ids
    Returns (number of drafts accepted, the token emitted after them).
    s = 0 is exact speculative sampling; K = V, M = inf is the ungated rule.
    """
    gamma = drafts.shape[0]
    for j in range(gamma):
        y = int(drafts[j])
        s_y = s if in_gate(p[j], y, K, M) else 0.0
        u = torch.rand((), generator=generator)
        if q[j, y] > 0 and u * q[j, y] < math.exp(s_y) * p[j, y]:
            continue                                     # accept y and verify the next draft
        residual = torch.clamp(p[j] - q[j], min=0)       # first rejection: resample from (p - q)+
        z = torch.multinomial(residual / residual.sum(), 1, generator=generator)
        return j, int(z)
    z = torch.multinomial(p[gamma], 1, generator=generator)   # every draft accepted: bonus token from p
    return gamma, int(z)


def gated_soft_coins(coins, drafts, p, K=3, M=2.0, s=0.5):
    """Batched form used in the SGLang fork: scale each gated draft's uniform by e^-s, then run the standard chain
    kernel, which accepts draft j when coin_j * q_j(y_j) < p_j(y_j).

    coins:  [B, gamma] uniforms for drafts 1..gamma
    drafts: [B, gamma] draft token ids
    p:      [B, gamma, V] target probabilities at the draft positions
    """
    p_y = p.gather(-1, drafts.long().unsqueeze(-1)).squeeze(-1)
    rank = (p > p_y.unsqueeze(-1)).sum(-1)
    gap = torch.log(p.max(-1).values.clamp_min(1e-30)) - torch.log(p_y.clamp_min(1e-30))
    gated = (p_y > 0) & (rank < K) & (gap <= M)
    return torch.where(gated, coins * math.exp(-s), coins)


def closed_form(p, q, K, M, s):  # the emitted token's law for one draft position
    sy = torch.tensor([s if in_gate(p, v, K, M) else 0.0 for v in range(p.numel())])
    acc = torch.minimum(q, torch.exp(sy) * p)
    res = torch.clamp(p - q, min=0)
    return acc + (1 - acc.sum()) * res / res.sum(), sy


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.1, 0.1]); q = torch.tensor([0.3, 0.2, 0.4, 0.1])
    ok = True
    for K, M, s, name in ((3, 2.0, 0.5, "gated 3:2.0 s0.5"), (4, float("inf"), 0.5, "ungated s0.5"), (3, 2.0, 0.0, "exact")):
        pi, sy = closed_form(p, q, K, M, s)
        n, counts = 100000, torch.zeros(4)
        P, Q = torch.stack([p, p]), q[None]
        for _ in range(n):
            y = torch.multinomial(q, 1, generator=g)
            j, z = gated_soft_verify(P, Q, y, K, M, s, g)
            counts[int(y) if j == 1 else z] += 1
        diff = float((counts / n - pi).abs().max())
        bound = bool((pi <= torch.exp(sy) * p + 1e-9).all())
        ok &= diff < 0.005 and bound and abs(float(pi.sum()) - 1) < 1e-6
        print(f"{name:18s} closed form {[round(x, 4) for x in pi.tolist()]} | simulated, max |diff| {diff:.4f} | pi <= e^s_y p: {bound}")
    torch.manual_seed(1)
    B, gam, V = 64, 7, 50
    Pb = torch.softmax(torch.randn(B, gam, V) * 2, -1); Qb = torch.softmax(torch.randn(B, gam, V) * 2, -1)
    d = torch.multinomial(Qb.reshape(-1, V), 1).reshape(B, gam); coins = torch.rand(B, gam)
    qy = Qb.gather(-1, d[..., None]).squeeze(-1); py = Pb.gather(-1, d[..., None]).squeeze(-1)
    batched = gated_soft_coins(coins, d, Pb) * qy < py
    ref = torch.tensor([[float(coins[b, j]) * float(qy[b, j]) < math.exp(0.5 if in_gate(Pb[b, j], int(d[b, j])) else 0.0) * float(py[b, j])
                         for j in range(gam)] for b in range(B)])
    same = bool((batched == ref).all()); ok &= same
    print(f"batched coin form agrees with the reference on {B * gam} drafts: {same}")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
