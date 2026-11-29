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
    """Indices into the checkpoint's w13 rows giving the kernel's fc1 order ([up; gate] in `fc1_order` blocks). The
    checkpoint interleaves them: row 2j is gate j, row 2j + 1 is up j (HF de-interleaves on load, `Interleave(dim=1)`)."""
    order = w3_moe.fc1_order(INTER, device)            # indices into [up; gate]
    j = torch.arange(INTER, device=device)
    up_gate_to_ckpt = torch.cat([2 * j + 1, 2 * j])
    return up_gate_to_ckpt[order]


def act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g, u = gate.float(), up.float()
    return GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g) * (UP_CAP * torch.tanh(u / UP_CAP))


def experts_from_codes(fc1: w3.W3Weight, fc2: w3.W3Weight, experts: int = EXPERTS) -> w3_moe.W3Experts:
    """Stacked W3 matrices (fc1 rows already in the kernel order, E * 2I rows; fc2 E * H rows) -> W3Experts."""
    return w3_moe.W3Experts.from_stacked(fc1, fc2, experts)


@torch.no_grad()
def pack_nearest(w13: torch.Tensor, w2: torch.Tensor, codebook="lloyd") -> w3_moe.W3Experts:
    """float [E, 2I, H] (checkpoint rows, gate / up interleaved) and [E, H, I] -> W3Experts by nearest rounding."""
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
            gu = x[r:r + 1].float() @ w13[e].float().T  # checkpoint rows: gate 2j, up 2j + 1
            h = act(gu[:, 0::2], gu[:, 1::2]).to(torch.bfloat16).float()
            out[r] += float(weights[r, k]) * (h @ w2[e].float().T)[0]
    return out.to(torch.bfloat16)


# ------------------------------------------------------------------ serving: attach a W3 checkpoint to SGLang's Inkling2

QKVG_ROWS = 8192  # q 3072 | k 1024 | v 1024 | gate 3072 (the checkpoint's attn.qkvg)
Q, K_, V_, R, G, S = 3072, 1024, 1024, 384, 3072, 24  # SGLang's qkvr segments (+ pad to a multiple of 8)


class W3InklingExperts(torch.nn.Module):
    """Replaces Inkling2Experts: every call (any row count) runs the 3-bit experts, as sharar serves its W3 experts;
    the NVFP4 / MXFP8 experts are released."""

    def __init__(self, experts: w3_moe.W3Experts):
        super().__init__()
        self.w3 = experts

    def mega_local_input_rows(self, tokens):
        return None

    def _forward_mega(self, *args, **kwargs):
        raise RuntimeError("Inkling W3 experts: the MegaMoE path is not supported")

    def forward(self, x, weights, ids, combine=True):
        from sglang.srt.layers.quantization.sharar_w3 import attach as at
        if x.shape[0] == 0:
            return x
        # combine=False (the decoder's routed epilogue) takes combined rows too: it wraps a tensor as RoutedOutput(rows, None, 0)
        at._note("3-bit routed experts (Inkling)")
        return w3_moe.w3_moe(self.w3, x.contiguous(), ids.to(torch.int32), weights.float())


class W3QKVRMethod:
    """Wraps qkvr's quant method: decode / verify calls (or at most `rows` rows) compute q|k|v|gate from the 3-bit copy
    and the relative-position and sink rows from the BF16 weight, in SGLang's segment order."""

    def __init__(self, base, qkvg: w3.W3Weight, keep: torch.Tensor, rows: int = 128):
        self.base, self.w3, self.keep, self.rows = base, qkvg, keep, rows  # keep: [R + S + pad, K] bf16 rows

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply(self, layer, x, bias=None, *args, **kwargs):
        from sglang.srt.layers.quantization.sharar_w3 import attach as at
        m = x.numel() // x.shape[-1]
        if x.dtype == torch.bfloat16 and m > 0 and (at._ACTIVE or m <= self.rows):
            at._note("3-bit qkvr (Inkling)")
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            a = torch.cat([w3.w3_linear(x2[i:i + w3.MAX_ROWS], self.w3) for i in range(0, m, w3.MAX_ROWS)]) \
                if m > w3.MAX_ROWS else w3.w3_linear(x2, self.w3)
            b = F.linear(x2, self.keep)
            y = torch.cat([a[:, :Q + K_ + V_], b[:, :R], a[:, Q + K_ + V_:], b[:, R:]], dim=-1)
            y = y.view(*x.shape[:-1], y.shape[-1])
            return y + bias if bias is not None else y
        return self.base.apply(layer, x, bias, *args, **kwargs)


import os as _os
_FP8_DECODE_ONLY = _os.environ.get("SGLANG_INKLING_FP8_DECODE_ONLY") == "1"  # attention: FP8 in decode / verify (and <= 128 rows), BF16 prefill


def fp8_linear(x2: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
    """W8A8: x [M, K] bf16 rounded to E4M3 per token (amax / 448), w [N, K] E4M3 with an FP32 scale per row."""
    m = x2.shape[0]
    pad = (-m) % 16
    xs = (x2.float().abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
    xq = (x2.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if pad:
        xq = torch.cat([xq, xq.new_zeros(pad, xq.shape[1])])
        xs = torch.cat([xs, xs.new_ones(pad, 1)])
    y = torch._scaled_mm(xq, w.t(), scale_a=xs, scale_b=scale.view(1, -1), out_dtype=out_dtype)
    return y[:m] if pad else y


class FP8QKVRMethod:
    """qkvr with q|k|v|gate in FP8 (every call size) and the rel / sink rows from BF16, in SGLang's segment order."""

    def __init__(self, base, w, scale, keep):
        self.base, self.w, self.scale, self.keep = base, w, scale, keep

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply(self, layer, x, bias=None, *args, **kwargs):
        from sglang.srt.layers.quantization.sharar_w3 import attach as at
        if _FP8_DECODE_ONLY and not (at._ACTIVE or x.numel() // x.shape[-1] <= 128):
            return self.base.apply(layer, x, bias, *args, **kwargs)
        at._note("FP8 qkvr (Inkling)")
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        a = fp8_linear(x2, self.w, self.scale)
        b = F.linear(x2, self.keep)
        y = torch.cat([a[:, :Q + K_ + V_], b[:, :R], a[:, Q + K_ + V_:], b[:, R:]], dim=-1).view(*x.shape[:-1], -1)
        return y + bias if bias is not None else y


class FP8Method:
    """A linear (or the head) in FP8 W8A8 at every call size."""

    def __init__(self, base, w, scale, out_dtype=torch.bfloat16, note="FP8 linear (Inkling)"):
        self.base, self.w, self.scale, self.out_dtype, self.note = base, w, scale, out_dtype, note

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply(self, layer, x, bias=None, *args, **kwargs):
        from sglang.srt.layers.quantization.sharar_w3 import attach as at
        if _FP8_DECODE_ONLY and self.note != "FP8 head (Inkling)" and not (at._ACTIVE or x.numel() // x.shape[-1] <= 128):
            return self.base.apply(layer, x, bias, *args, **kwargs)
        at._note(self.note)
        y = fp8_linear(x.reshape(-1, x.shape[-1]).contiguous(), self.w, self.scale, self.out_dtype).view(*x.shape[:-1], -1)
        return y + bias if bias is not None else y


def _load_fp8(ckpt, name, device, rows=None):
    from safetensors.torch import load_file
    t = load_file(str(ckpt.directory / ckpt.weights[name]["file"]))
    w, s = t["weight"].to(device), t["scale"].float().to(device)
    if rows is not None and rows != w.shape[0]:  # the head: pad to SGLang's padded vocabulary
        w = torch.cat([w, w.new_zeros(rows - w.shape[0], w.shape[1])])
        s = torch.cat([s, s.new_ones(rows - s.shape[0])])
    return w.contiguous(), s.contiguous()


def _load_w3(ckpt, name, device) -> w3.W3Weight:
    t, cb = ckpt.load(name)
    levels = w3._codebook(cb)
    e = ckpt.weights[name]
    return w3.W3Weight(*(t[k].contiguous().to(device) for k in ("planes", "scales", "row_scale")),
                       e["out_features"], e["in_features"], levels, w3.lut_of(levels))


@torch.no_grad()
def _rel(a, b) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


@torch.no_grad()
def attach(model, directory: str, revision: str | None = None, attention: bool = True, experts: bool = True) -> dict:
    """Attach the checkpoint's 3-bit experts (every call) and attention copies (decode / verify, or <= 128 rows) to
    SGLang's Inkling2 model; wrap its forward so decode / verify forwards switch the attention to the copies."""
    import logging
    import os
    import re
    from sglang.srt.layers.quantization.sharar_w3 import attach as at
    log = logging.getLogger(__name__)
    ckpt = at.Checkpoint(directory, revision)
    device = next(model.parameters()).device
    check = os.environ.get("SGLANG_SHARAR_W3_CHECK") == "1"
    used, checks, n_attn, n_exp, gib = set(), [], 0, 0, 0.0
    for name, module in list(model.named_modules()):
        if "mtp" in name or "visual" in name or "draft" in name:
            continue
        hit = re.search(r"layers\.(\d+)\.", name + ".")
        if hit is None:
            continue
        i = int(hit.group(1))
        cls = type(module).__name__
        if experts and cls == "Inkling2MoE" and f"layers.{i}.experts.w13" in ckpt.weights:
            fc1, fc2 = _load_w3(ckpt, f"layers.{i}.experts.w13", device), _load_w3(ckpt, f"layers.{i}.experts.w2", device)
            ex = w3_moe.W3Experts.from_stacked(fc1, fc2, EXPERTS)
            new = W3InklingExperts(ex)
            if os.environ.get("SGLANG_SHARAR_W3_DEBUG") == "1" and i in (0, 20):
                g = torch.Generator(device=device).manual_seed(7)
                x = torch.randn(4, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
                outs_new, outs_base = [], []
                for e in range(EXPERTS):
                    ids_e = ((torch.arange(8, device=device) + e) % EXPERTS).int()[None].repeat(4, 1)
                    w_e = torch.zeros(4, 8, device=device); w_e[:, 0] = 1.0
                    outs_new.append(new(x, w_e, ids_e).float().flatten())
                    outs_base.append(module.experts(x, w_e, ids_e.to(torch.int32)).float().flatten())
                A = torch.nn.functional.normalize(torch.stack(outs_new), dim=1)
                B = torch.nn.functional.normalize(torch.stack(outs_base), dim=1)
                C = A @ B.T
                log.info("debug layer %d: diag cos mean %.4f, best match of new e -> base %s (cos %s)", i, C.diagonal().mean().item(),
                         C.argmax(1)[:16].tolist(), [round(v, 3) for v in C.max(1).values[:16].tolist()])
                wts, ids = module.gate(x)
                log.info("debug gate: ids %s %s weights %s sum %s", ids.dtype, ids[0].tolist(), [round(v, 3) for v in wts[0].float().tolist()], wts.float().sum(-1).tolist())
            if check:
                g = torch.Generator(device=device).manual_seed(1234 + i)
                x = torch.randn(16, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
                wts, ids = module.gate(x)
                a_, b_ = new(x, wts, ids), module.experts(x, wts, ids)
                checks.append((f"{name}.experts", _rel(a_, b_)))
                log.info("check %s: rel %.4f norm ratio %.4f cos %.4f", name, checks[-1][1], (a_.float().norm() / b_.float().norm()).item(),
                         torch.nn.functional.cosine_similarity(a_.float().flatten(), b_.float().flatten(), 0).item())
            module.experts = new  # the NVFP4 / MXFP8 experts (and their Marlin copies) are freed with the old module
            used.update({f"layers.{i}.experts.w13", f"layers.{i}.experts.w2"})
            n_exp += 1
            gib += (fc1.bytes + fc2.bytes) / 2**30
        if attention and cls == "Inkling2Attention" and f"layers.{i}.attn.qkvg_fp8" in ckpt.weights:
            qkvr, wo = module.qkvr, module.wo_ud
            wq = qkvr.weight
            keep = torch.cat([wq[Q + K_ + V_:Q + K_ + V_ + R], wq[Q + K_ + V_ + R + G:]]).contiguous()
            wf, sf = _load_fp8(ckpt, f"layers.{i}.attn.qkvg_fp8", device)
            wo8, so8 = _load_fp8(ckpt, f"layers.{i}.attn.o_fp8", device)
            m_q, m_o = FP8QKVRMethod(qkvr.quant_method, wf, sf, keep), FP8Method(wo.quant_method, wo8, so8)
            if check:
                g = torch.Generator(device=device).manual_seed(4321 + i)
                x = torch.randn(8, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
                xo = torch.randn(8, wo8.shape[1], device=device, dtype=torch.bfloat16, generator=g)
                checks.append((f"{name}.qkvr_fp8", _rel(m_q.apply(qkvr, x), qkvr.quant_method.apply(qkvr, x))))
                checks.append((f"{name}.wo_fp8", _rel(m_o.apply(wo, xo), wo.quant_method.apply(wo, xo))))
            qkvr.quant_method, wo.quant_method = m_q, m_o
            used.update({f"layers.{i}.attn.qkvg_fp8", f"layers.{i}.attn.o_fp8"})
            n_attn += 1
            gib += (wf.numel() + wo8.numel()) / 2**30
        if attention and cls == "Inkling2Attention" and f"layers.{i}.attn.qkvg" in ckpt.weights:
            qkvr, wo = module.qkvr, module.wo_ud
            if getattr(qkvr, "tp_size", 1) != 1:
                raise RuntimeError("Inkling W3 attention: TP > 1 is not supported")
            wq = qkvr.weight
            keep = torch.cat([wq[Q + K_ + V_:Q + K_ + V_ + R], wq[Q + K_ + V_ + R + G:]]).contiguous()
            qkvg = _load_w3(ckpt, f"layers.{i}.attn.qkvg", device)
            o = _load_w3(ckpt, f"layers.{i}.attn.o", device)
            if qkvg.out_features != QKVG_ROWS or wq.shape[0] != Q + K_ + V_ + R + G + keep.shape[0] - R:
                raise ValueError(f"{name}: qkvr {tuple(wq.shape)} against the checkpoint's qkvg {qkvg.out_features}")
            rows = 1 << 30 if os.environ.get("SGLANG_SHARAR_W3_ALLROWS") == "1" else 128  # every call size (scoring)
            m_q = W3QKVRMethod(qkvr.quant_method, qkvg, keep, rows)
            m_o = at.W3Method(wo.quant_method, o, None, rows)
            if check:
                g = torch.Generator(device=device).manual_seed(4321 + i)
                x = torch.randn(8, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
                xo = torch.randn(8, o.in_features, device=device, dtype=torch.bfloat16, generator=g)
                checks.append((f"{name}.qkvr", _rel(m_q.apply(qkvr, x), qkvr.quant_method.apply(qkvr, x))))
                checks.append((f"{name}.wo_ud", _rel(m_o.apply(wo, xo), wo.quant_method.apply(wo, xo))))
                log.info("check %s: qkvr %.4f wo %.4f", name, checks[-2][1], checks[-1][1])
            qkvr.quant_method, wo.quant_method = m_q, m_o
            used.update({f"layers.{i}.attn.qkvg", f"layers.{i}.attn.o"})
            n_attn += 1
            gib += (qkvg.bytes + o.bytes) / 2**30
    if "lm_head_fp8" in ckpt.weights:
        owner = next(m for n, m in model.named_modules() if hasattr(m, "lm_head") and "mtp" not in n and "draft" not in n)
        head = owner.lm_head
        hw, hs = _load_fp8(ckpt, "lm_head_fp8", device, rows=head.weight.shape[0])
        lp = getattr(owner, "logits_processor", None)
        out_dtype = torch.float32 if getattr(lp, "use_fp32_lm_head", False) else torch.bfloat16
        m_h = FP8Method(head.quant_method, hw, hs, out_dtype, note="FP8 head (Inkling)")
        if check:
            g = torch.Generator(device=device).manual_seed(99)
            x = torch.randn(4, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
            ref = F.linear(x, head.weight)
            checks.append(("lm_head_fp8", _rel(m_h.apply(head, x), ref)))
        head.quant_method = m_h
        used.add("lm_head_fp8")
        gib += hw.numel() / 2**30
    missing = set(ckpt.weights) - used
    if missing and (experts and attention):
        raise ValueError(f"{len(missing)} checkpoint matrices not attached, e.g. {sorted(missing)[:4]}")
    if checks:
        worst = max(checks, key=lambda c: c[1])
        log.info("sharar W3 check (Inkling): %d modules, mean rel %.4f, worst %s %.4f", len(checks),
                 sum(c[1] for c in checks) / len(checks), *worst)
        if worst[1] > 0.6:
            raise RuntimeError(f"sharar W3 check failed: {worst}")
    at._COVERAGE["total"] = 0
    forward = model.forward

    def forward_with_mode(*args, **kwargs):
        fb = kwargs.get("forward_batch")
        if fb is None:
            fb = next((a for a in args if hasattr(a, "forward_mode")), None)
        at.set_mode(fb)
        try:
            return forward(*args, **kwargs)
        finally:
            at._ACTIVE = False

    model.forward = forward_with_mode
    w3._workspace(device, 16 * w3.MAX_ROWS * 34816, 1 << 16)
    w3._module()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    info = {"experts_layers": n_exp, "attention_layers": n_attn, "gib": round(gib, 2), "dir": str(directory),
            "method": ckpt.manifest.get("method")}
    log.info("sharar W3 attached (Inkling): %s", info)
    return info
