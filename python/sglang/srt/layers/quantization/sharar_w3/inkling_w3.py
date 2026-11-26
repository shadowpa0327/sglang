"""Inkling-2-Mini (inkling2_loop) in the sharar W3 format: routed experts and attention projections.

Experts: per layer 128 experts, fc1 = gate_up [2 * 1152, 2304] (the checkpoint's rows: gate, then up), fc2 = down
[2304, 1152]; h = 4 tanh(g / 4) * sigmoid(g) * 25 tanh(u / 25). The W3 kernel's fc1 wants [up; gate] rows in
`w3_moe.fc1_order` blocks; `fc1_rows` maps checkpoint rows to that order. Activations are E4M3 per (row, 32-group)
for x and h, as for Flash-Next.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization.sharar_w3 import w3, w3_moe

HIDDEN, INTER, TOPK, EXPERTS = 2304, 1152, 8, 128
GATE_CAP, UP_CAP = 4.0, 25.0


def fc1_rows(device=None) -> torch.Tensor:
    """Indices into the checkpoint's gate_up rows ([gate; up]) giving the kernel's fc1 order ([up; gate] in blocks)."""
    order = w3_moe.fc1_order(INTER, device)            # indices into [up; gate]
    up_gate_to_ckpt = torch.cat([torch.arange(INTER, 2 * INTER, device=device), torch.arange(INTER, device=device)])
    return up_gate_to_ckpt[order]


def act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g, u = gate.float(), up.float()
    return GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g) * (UP_CAP * torch.tanh(u / UP_CAP))


def experts_from_codes(fc1: w3.W3Weight, fc2: w3.W3Weight, experts: int = EXPERTS) -> w3_moe.W3Experts:
    """Stacked W3 matrices (fc1 rows already in the kernel order, E * 2I rows; fc2 E * H rows) -> W3Experts."""
    return w3_moe.W3Experts.from_stacked(fc1, fc2, experts)


@torch.no_grad()
def pack_nearest(w13: torch.Tensor, w2: torch.Tensor, codebook="lloyd") -> w3_moe.W3Experts:
    """float [E, 2I, H] (checkpoint rows) and [E, H, I] -> W3Experts by nearest rounding (tests and baselines)."""
    e = w13.shape[0]
    perm = fc1_rows(w13.device)
    a = w3.pack(w13[:, perm].reshape(e * 2 * INTER, HIDDEN).float(), codebook, fit_scales=True)
    b = w3.pack(w2.reshape(e * HIDDEN, INTER).float(), codebook, fit_scales=True)
    return experts_from_codes(a, b, e)


@torch.no_grad()
def reference(experts: w3_moe.W3Experts, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The kernel's math in torch: E4M3 x, fc1 in FP32 rounded to BF16, Inkling's activation (FP32 -> BF16), E4M3 h,
    fc2 in FP32, weighted sum in selection order -> BF16."""
    xd = w3_moe.quant_e4m3(x, "x")
    inverse = torch.argsort(w3_moe.fc1_order(INTER, x.device))  # kernel rows -> [up; gate]
    out = torch.zeros((x.shape[0], HIDDEN), dtype=torch.float32, device=x.device)
    cache = {}
    for r in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[r, k])
            if e not in cache:
                cache[e] = (w3.dequantize(experts.matrix(e, True))[inverse], w3.dequantize(experts.matrix(e, False)))
            w13, w2 = cache[e]
            h1 = (xd[r:r + 1] @ w13.T).to(torch.bfloat16).float()
            h = act(h1[:, INTER:], h1[:, :INTER]).to(torch.bfloat16)
            out[r] += float(weights[r, k]) * (w3_moe.quant_e4m3(h, "h") @ w2.T)[0]
    return out.to(torch.bfloat16)


@torch.no_grad()
def bf16_reference(w13: torch.Tensor, w2: torch.Tensor, x, ids, weights) -> torch.Tensor:
    """HF Inkling2LoopExperts math on float weights (no activation rounding)."""
    out = torch.zeros((x.shape[0], HIDDEN), dtype=torch.float32, device=x.device)
    for r in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[r, k])
            gu = x[r:r + 1].float() @ w13[e].float().T
            h = act(gu[:, :INTER], gu[:, INTER:]).to(torch.bfloat16).float()
            out[r] += float(weights[r, k]) * (h @ w2[e].float().T)[0]
    return out.to(torch.bfloat16)
