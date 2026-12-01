"""Serve SGLang's decode and verify forwards from sharar's calibrated 3-bit (W3) copies (research port, lossy).

sharar (abdelfattah-lab/sharar, `docs/w3-calibration.md`) keeps the NVFP4/FP8 checkpoint for prefill and reads a
calibrated 3-bit copy of each trunk projection for decode-sized calls. This module loads that published checkpoint
(`SGLANG_SHARAR_W3=<dir>`: a sharar w3-checkpoint directory with `manifest.json`), shards it like the SGLang linear it
replaces, and wraps the linear's quant method: a forward in decode or target-verify mode (or any call of at most
`w3.MAX_ROWS` rows, sharar's own rule) runs `w3.w3_linear`, everything else the original weights.

Activations follow sharar: inputs of FP8 static-scale linears are quantized with the layer's input scale
(`clamp(x / s, +-448)` to E4M3, sharar `kernels/fp8_quant.py`) and the scale passed to the kernel; inputs of the
other linears (NVFP4 MLPs) are quantized per row and 32-group inside `w3_linear` (`quant_groups`).

Calls of more than `w3.MAX_ROWS` rows in decode / verify mode (sharar's `fast` profile never makes them) run the same
kernels on `MAX_ROWS`-row pieces.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

_ACTIVE = False
_COVERAGE = {"seen": set(), "total": 0}


def w3_active() -> bool:
    return _ACTIVE


_SLOTS = None  # the forward's request slots (req_pool_indices; 0 is the dummy slot graph padding uses)

# measurement (SGLANG_SHARAR_MOE_DUMP=dir, eager runs only): every SGLANG_SHARAR_MOE_DUMP_EVERY-th decode / verify
# forward, the router logits of each sharing gate call and the requests' lengths, for replaying sharing settings offline
_DUMP_DIR = os.environ.get("SGLANG_SHARAR_MOE_DUMP")
_DUMP_EVERY = int(os.environ.get("SGLANG_SHARAR_MOE_DUMP_EVERY", "50"))
_DUMP = {"fwd": 0, "call": 0, "buf": [], "chunk": 0, "bias": {}, "on": False}

# measurement (SGLANG_SHARAR_MOE_STATS=1): every sharing gate call adds, on the GPU (so CUDA-graph replays count too), the
# distinct experts it used, the distinct experts its rows' own top k would have used, its rows, and the rows' mean routing
# weight kept; `stats_poll` logs the running totals at most once a minute ("sharar MoE stats")
_STATS = os.environ.get("SGLANG_SHARAR_MOE_STATS") == "1"
_STATS_GATES: list = []
_STATS_LAST = [0.0]


def stats_poll() -> None:
    """Called after each wrapped target forward, on the main thread: reads the counters (a device sync) at most once a
    minute and never while a CUDA graph is being captured (a sync inside a capture breaks it)."""
    import time
    if not _STATS or not _STATS_GATES or torch.cuda.is_current_stream_capturing() or time.time() - _STATS_LAST[0] < 60:
        return
    _STATS_LAST[0] = time.time()
    t = sum(gt._stats for gt in _STATS_GATES).tolist()
    if t[0]:
        logger.info("sharar MoE stats: %d calls, experts a call used %.1f (without sharing %.1f), rows a call %.1f, "
                    "routing weight kept a token %.3f", t[0], t[1] / t[0], t[2] / t[0], t[3] / t[0], t[4] / t[0])


def _dump_flush() -> None:
    if _DUMP["buf"]:
        Path(_DUMP_DIR).mkdir(parents=True, exist_ok=True)
        torch.save({"calls": _DUMP["buf"], "bias": _DUMP["bias"]}, f"{_DUMP_DIR}/dump_{os.getpid()}_{_DUMP['chunk']:05d}.pt")
        _DUMP["buf"], _DUMP["chunk"] = [], _DUMP["chunk"] + 1


if _DUMP_DIR:  # the last few sampled forwards, on a clean exit
    import atexit
    atexit.register(_dump_flush)


def set_mode(forward_batch) -> None:
    """Called at the top of the target model's forward: decode and target-verify forwards read the 3-bit copies
    (and, with expert sharing, route under the budget)."""
    global _ACTIVE, _SLOTS
    mode = getattr(forward_batch, "forward_mode", None)
    _ACTIVE = mode is not None and (mode.is_decode() or mode.is_target_verify())
    _SLOTS = getattr(forward_batch, "req_pool_indices", None) if _ACTIVE else None
    if _DUMP_DIR and _ACTIVE and not torch.cuda.is_current_stream_capturing():
        _DUMP["fwd"] += 1
        _DUMP["call"] = 0
        _DUMP["on"] = _DUMP["fwd"] % _DUMP_EVERY == 0
        if _DUMP["on"]:
            seq = getattr(forward_batch, "seq_lens", None)
            _DUMP["buf"].append({"fwd": _DUMP["fwd"], "seq_lens": None if seq is None else seq.cpu()})
            if sum(1 for c in _DUMP["buf"] if "seq_lens" in c) >= 5:
                _dump_flush()


class Checkpoint:
    def __init__(self, directory: str | Path, revision: str | None = None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("format") != 1:
            raise ValueError(f"{directory}: unsupported sharar W3 checkpoint format {self.manifest.get('format')}")
        if revision is not None and self.manifest.get("target_revision") != revision:
            raise ValueError(f"{directory}: calibrated for target revision {self.manifest.get('target_revision')}, "
                             f"serving {revision}")
        self.weights = self.manifest["weights"]

    def load(self, name: str):
        """[planes, scales, row_scale] of `name` on the CPU, checked against the manifest's shapes."""
        e = self.weights[name]
        t = load_file(str(self.directory / e["file"]))
        n, k = e["out_features"], e["in_features"]
        expect = {"planes": (n // 32, k // 128, 3, 32, 4), "scales": (n // 32, k // 128, 4, 32), "row_scale": (n,)}
        for key, shape in expect.items():
            if tuple(t[key].shape) != shape:
                raise ValueError(f"{name}.{key}: shape {tuple(t[key].shape)}, expected {shape}")
        return t, tuple(e["codebook"])


def _rows(t: dict, lo: int, hi: int) -> dict:
    """Output rows [lo, hi) (multiples of 32) of a packed matrix."""
    assert lo % 32 == 0 and hi % 32 == 0, (lo, hi)
    return {"planes": t["planes"][lo // 32:hi // 32], "scales": t["scales"][lo // 32:hi // 32],
            "row_scale": t["row_scale"][lo:hi]}


def _cols(t: dict, lo: int, hi: int) -> dict:
    """Input columns [lo, hi) (multiples of 128) of a packed matrix."""
    assert lo % 128 == 0 and hi % 128 == 0, (lo, hi)
    return {"planes": t["planes"][:, lo // 128:hi // 128], "scales": t["scales"][:, lo // 128:hi // 128],
            "row_scale": t["row_scale"]}


def _cat(parts: list[dict]) -> dict:
    return {key: torch.cat([p[key] for p in parts]) for key in ("planes", "scales", "row_scale")}


def build(ckpt: Checkpoint, names: list[str], linear, column: bool, device) -> "w3.W3Weight":
    """The W3 copy of `linear` (this rank's shard) from the checkpoint matrices `names`, stacked by rows."""
    from sglang.srt.layers.quantization.sharar_w3 import w3

    loaded = [ckpt.load(name) for name in names]
    codebooks = {cb for _, cb in loaded}
    if len(codebooks) != 1:
        raise ValueError(f"{names}: mixed codebooks {codebooks}")
    whole = _cat([t for t, _ in loaded])
    tp, rank = getattr(linear, "tp_size", 1), getattr(linear, "tp_rank", 0)
    if type(linear).__name__ == "ReplicatedLinear":
        tp, rank = 1, 0
    n_total = whole["row_scale"].shape[0]
    indices = getattr(linear, "shard_indices", None)
    if indices is not None:  # a vocab-parallel lm_head: this rank's vocabulary rows
        lo, hi = indices.org_vocab_start_index, indices.org_vocab_end_index
        if indices.num_elements_padded != hi - lo or getattr(indices, "added_vocab_end_index", 0) != getattr(indices, "added_vocab_start_index", 0):
            raise ValueError(f"{names}: padded or extended vocabulary shards are not supported")
        shard = _rows(whole, lo, hi)
    elif column:
        sizes = list(getattr(linear, "output_sizes", None) or [n_total])
        if sum(sizes) != n_total:
            raise ValueError(f"{names}: {n_total} rows, the linear's segments {sizes}")
        parts, off = [], 0
        for size in sizes:  # each merged segment is split across ranks on its own (MergedColumnParallelLinear)
            per = size // tp
            parts.append(_rows(whole, off + rank * per, off + (rank + 1) * per))
            off += size
        shard = _cat(parts)
    else:
        k = whole["planes"].shape[1] * 128
        per = k // tp
        if per % 128:  # e.g. Flash-Next's shared down (K 640) at TP2: the kernel's 128-k chunks cannot be split
            levels = codebooks.pop()
            full = w3.W3Weight(*(whole[key].contiguous().to(device) for key in ("planes", "scales", "row_scale")),
                               n_total, k, w3._codebook(levels), w3.lut_of(w3._codebook(levels)))
            return DenseW3(w3.dequantize(full)[:, rank * per:(rank + 1) * per].contiguous())
        shard = _cols(whole, rank * per, (rank + 1) * per)
    levels = codebooks.pop()
    planes, scales, row_scale = (shard[key].contiguous().to(device) for key in ("planes", "scales", "row_scale"))
    weight = w3.W3Weight(planes, scales, row_scale, row_scale.shape[0], planes.shape[1] * 128, w3._codebook(levels),
                         w3.lut_of(w3._codebook(levels)))
    return weight


_NOTED: set = set()


def _note(what: str) -> None:
    """Log each kind of call once (at graph capture for the graphed modes): evidence of which path a run served."""
    if what not in _NOTED:
        _NOTED.add(what)
        logger.info("sharar W3: %s", what)


@torch.no_grad()
def _check_linear(module) -> float:
    """Relative error of the 3-bit copy against the original weights on random activations (this rank's shard).
    Quantization noise alone gives about 0.2-0.3; a wrong name, row order or shard gives 1 or more."""
    method = module.quant_method
    k = method.w3.in_features
    x = torch.randn(16, k, device=method.w3.planes.device, dtype=torch.bfloat16)
    if method.static_scale is not None:  # inside the FP8 input range the layer was calibrated for
        x = x * float(method.static_scale) * 64
    ref = method.base.apply(module, x, None).float()
    got = method._w3(x).float()
    return ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def _report(what: str, checks) -> None:
    errs = [e for _, e in checks]
    worst = sorted(checks, key=lambda c: -c[1])[:5]
    logger.info("sharar W3 check (%s, rank shard): %d linears, rel err mean %.3f max %.3f; worst %s", what, len(errs),
                sum(errs) / len(errs), max(errs), [(n, round(e, 3)) for n, e in worst])
    bad = [(n, e) for n, e in checks if not e < 0.6]
    if bad:
        raise ValueError(f"sharar W3 check failed for {len(bad)} {what} entries, e.g. {bad[:4]}")


class DenseW3:
    """A 3-bit copy kept dequantized (FP32), for shards the kernel cannot serve: sharar's arithmetic (E4M3 activations
    per 32-group, FP32 products) in a torch matmul. The weights are the same bits; only the FP32 summation order differs."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight  # [N, K] float32, row scale applied
        self.out_features, self.in_features = weight.shape
        self.planes, self.scales, self.row_scale = weight, weight.new_empty(0), weight.new_empty(0)  # for byte counts

    def __call__(self, x: torch.Tensor, x_scale: torch.Tensor | None = None) -> torch.Tensor:
        from sglang.srt.layers.quantization.sharar_w3 import w3
        if x.dtype == torch.float8_e4m3fn:
            xd = x.float() * x_scale.float().reshape(-1)[0]
        else:
            q, s = w3.quant_groups(x.contiguous())
            xd = (q.float().reshape(x.shape[0], -1, 32) * s.reshape(x.shape[0], -1, 1)).reshape(x.shape)
        return (xd @ self.weight.T).to(torch.bfloat16)


class W3Method:
    """Wraps a linear's quant method: decode / verify calls read the 3-bit copy."""

    def __init__(self, base, weight, static_scale: torch.Tensor | None, rows: int = 128):
        self.base = base
        self.w3 = weight
        self.rows = rows  # sharar's call-size rule: calls of at most this many rows read the copy in any mode
        self.static_scale = static_scale  # FP8 static-scale linears: the input scale (sharar `fp8_linear`)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _w3(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.quantization.sharar_w3 import w3
        if isinstance(self.w3, DenseW3):
            if self.static_scale is not None:
                xq = (x.float() / self.static_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                return self.w3(xq, self.static_scale)
            return self.w3(x)
        if self.static_scale is not None:
            xq = (x.float() / self.static_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return w3.w3_linear(xq, self.w3, x_scale=self.static_scale)
        return w3.w3_linear(x.contiguous(), self.w3)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None, *args, **kwargs):
        from sglang.srt.layers.quantization.sharar_w3 import w3
        m = x.shape[0] if x.dim() == 2 else x.numel() // x.shape[-1]
        if x.dtype != torch.bfloat16 and _ACTIVE:
            _note(f"input {x.dtype}: original weights")  # a prequantized input cannot take the 3-bit path
        if x.dtype == torch.bfloat16 and (_ACTIVE or m <= self.rows) and m > 0:
            if _ACTIVE:
                _note(f"3-bit path in decode/verify ({'fp8-static' if self.static_scale is not None else 'groups'})")
                if id(self) not in _COVERAGE["seen"]:
                    _COVERAGE["seen"].add(id(self))
                    n, total = len(_COVERAGE["seen"]), _COVERAGE["total"]
                    if n == total:
                        logger.info("sharar W3: decode coverage %d/%d (every 3-bit linear served a decode/verify call)", n, total)
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
            if m <= w3.MAX_ROWS:
                y = self._w3(x2)
            else:
                y = torch.cat([self._w3(x2[i:i + w3.MAX_ROWS]) for i in range(0, m, w3.MAX_ROWS)])
            y = y.view(*lead, y.shape[-1])
            return y + bias if bias is not None else y
        return self.base.apply(layer, x, bias, *args, **kwargs)


# sharar's W3 call-size limit per target: the 27B's wide kernel serves up to 128 rows, Flash-Next's trunk the narrow
# kernel's 64 (model/flashnext/linear.py `_uses_w3`).
ROWS = {"qwen3_5": 128, "qwen4_exp": 64}

# Per architecture: SGLang linear suffix -> (sharar checkpoint names for layer N, column-parallel?)
MAPS = {
    # Qwen3.8-27B (sharar `w3_checkpoint.model_linears`): MLP gate|up and down; GDN in_qkv + in_z (SGLang merges them
    # into in_proj_qkvz, segments q, k, v, z), out; attention q(gate)|k|v and o.
    "qwen3_5": {
        r"linear_attn\.in_proj_qkvz": (["layers.{i}.mixer.in_qkv", "layers.{i}.mixer.in_z"], True),
        r"linear_attn\.out_proj": (["layers.{i}.mixer.out"], False),
        r"(?:self_attn\.)?qkv_proj": (["layers.{i}.mixer.qkv"], True),
        r"(?:self_attn\.)?o_proj": (["layers.{i}.mixer.o"], False),
        r"mlp\.gate_up_proj": (["layers.{i}.mlp.gate_up"], True),
        r"mlp\.down_proj": (["layers.{i}.mlp.down"], False),
    },
    # Qwen3.8-Flash-Next (sharar `FlashNext.linears()`, the published checkpoint's trunk entries): GDN and attention as
    # the 27B, the shared expert, layer 1's PLE projections and the lm_head. The routed experts: `attach_moe`.
    "qwen4_exp": {
        r"linear_attn\.in_proj_qkvz": (["layers.{i}.mixer.in_qkv", "layers.{i}.mixer.in_z"], True),
        r"linear_attn\.out_proj": (["layers.{i}.mixer.out"], False),
        r"(?:self_attn\.)?qkv_proj": (["layers.{i}.mixer.qkv"], True),
        r"(?:self_attn\.)?o_proj": (["layers.{i}.mixer.o"], False),
        r"mlp\.shared_expert\.gate_up_proj": (["layers.{i}.mlp.shared_gate_up"], True),
        r"mlp\.shared_expert\.down_proj": (["layers.{i}.mlp.shared_down"], False),
        r"ple\.key_proj": (["layers.{i}.ple.key_proj"], True),
        r"ple\.value_proj": (["layers.{i}.ple.value_proj"], True),
    },
}
# Unlayered linears: SGLang module name -> checkpoint name.
GLOBAL = {"qwen4_exp": {"lm_head": "lm_head"}}


def _static_scale(linear) -> torch.Tensor | None:
    """The input scale of an FP8 static-scale linear, None for anything else."""
    w = getattr(linear, "weight", None)
    s = getattr(linear, "input_scale", None)
    if w is None or s is None or w.dtype != torch.float8_e4m3fn:
        return None
    s = s.detach().float().reshape(-1)
    if s.numel() != 1:  # a merged linear's per-shard scales: SGLang requantizes to their max
        s = s.max().reshape(1)
    return s.contiguous()


def attach(model, arch: str, directory: str | None = None, revision: str | None = None) -> dict:
    """Attach the W3 copies to `model`'s covered linears; wrap its forward so the mode switch follows each batch."""
    from sglang.srt.layers.quantization.sharar_w3 import w3

    directory = directory or os.environ.get("SGLANG_SHARAR_W3")
    if not directory:
        return {}
    ckpt = Checkpoint(directory, revision)
    patterns = [(re.compile(r"(?:^|\.)layers\.(\d+)\." + suffix + r"$"), names, column)
                for suffix, (names, column) in MAPS[arch].items()]
    device = next(model.parameters()).device
    used, count, total, kinds = set(), 0, 0, {"fp8-static": 0, "groups": 0}
    checks = []
    for name, module in model.named_modules():
        if getattr(module, "_enable_silu_fp4_quant_fusion", False):
            module._enable_silu_fp4_quant_fusion = False  # down_proj must see BF16 activations (W3 quant_groups)
        if "visual" in name or "mtp" in name or not hasattr(module, "quant_method"):
            continue
        targets = [(None, [GLOBAL.get(arch, {})[name]], True)] if name in GLOBAL.get(arch, {}) else patterns
        for pattern, names, column in targets:
            hit = pattern.search(name) if pattern is not None else None
            if pattern is not None and hit is None:
                continue
            ck_names = [n.format(i=int(hit.group(1))) for n in names] if hit is not None else names
            weight = build(ckpt, ck_names, module, column, device)
            k_local = getattr(module, "input_size_per_partition", None)
            n_local = sum(getattr(module, "output_partition_sizes", None) or [getattr(module, "output_size_per_partition", weight.out_features)])
            if (k_local and k_local != weight.in_features) or n_local != weight.out_features:
                raise ValueError(f"{name}: W3 copy {weight.out_features}x{weight.in_features}, linear {n_local}x{k_local}")
            scale = _static_scale(module)
            kinds["fp8-static" if scale is not None else "groups"] += 1
            module.quant_method = W3Method(module.quant_method, weight, scale, ROWS[arch])
            if os.environ.get("SGLANG_SHARAR_W3_CHECK") == "1":
                checks.append((name, _check_linear(module)))
            used.update(ck_names)
            count += 1
            total += weight.planes.numel() * 4 + weight.scales.numel() + weight.row_scale.numel() * 4
            break
    if checks:
        _report("trunk", checks)
    unfused = _unfuse_gdn_in_proj(model)
    _COVERAGE["total"] = count
    missing = {n for n in ckpt.weights if ".experts." not in n} - used  # routed experts: `attach_moe`
    if missing:
        raise ValueError(f"{len(missing)} checkpoint matrices not attached, e.g. {sorted(missing)[:4]}")
    # the split-K workspace before graph capture: the largest partials buffer any call can ask for
    w3._workspace(device, 16 * w3.MAX_ROWS * 34816, 1 << 16)
    w3._module()
    torch.cuda.synchronize()
    info = {"matrices": count, "gib": total / 2**30, "kinds": kinds, "unfused_gdn_in_proj": unfused, "dir": str(directory),
            "target_revision": ckpt.manifest.get("target_revision")}
    logger.info("sharar W3: %s", info)
    return info


# ------------------------------------------------------------------ Flash-Next routed experts

SHARE_MIN = 8  # sharar model/nemotron/moe.py: under a binding cap each token keeps at least its top SHARE_MIN


def _route_fill(cand, p, core, cap, real, r: int, e: int, k: int, repeat: bool, slots, budget: int):
    """route_budget_sigmoid's tail: fill the call's set past `core` by summed routing weight up to `cap`, then each
    real row takes its top-k experts in the set, in rank order (see route_budget_sigmoid)."""
    dev = cand.device
    dense = torch.zeros(r, e, dtype=torch.float32, device=dev).scatter_(1, cand, p)
    dense = torch.where(real[:, None], dense / dense.sum(1, keepdim=True).clamp_min(1e-30), 0.0)
    score = dense.sum(0)
    key = torch.where(core | (score <= 0), -1.0, score)
    order = torch.sort(-key, stable=True).indices  # highest score first, ties to the lower expert
    rank = torch.empty_like(order).scatter_(0, order, torch.arange(e, device=dev))
    need = (cap - core.sum()).clamp_min(0) if budget else torch.zeros((), dtype=torch.int64, device=dev)
    chosen_set = core | ((key > 0) & (rank < need))
    pull = chosen_set[cand] & real[:, None]
    slot = torch.cumsum(pull.to(torch.int64), 1) - 1
    dest = torch.where(pull, slot, k)  # column k collects what is not kept
    w_kept = torch.where(pull, p, 0.0)
    w_kept = w_kept / (w_kept.sum(1, keepdim=True) + 1e-20)
    fill = cand[:, :1].expand(r, k) if repeat else torch.full((r, k), e, dtype=cand.dtype, device=dev)
    if repeat and slots is not None:  # a padded row: row 0's top expert, weight 0
        fill = torch.where(real[:, None], fill, cand[:1, :1].expand(r, k))
    ids = torch.cat([fill, fill[:, :1]], 1).scatter_(1, dest, cand)[:, :k]
    w = torch.zeros(r, k + 1, dtype=torch.float32, device=dev).scatter_(1, dest, w_kept)[:, :k]
    return ids.to(torch.int32).contiguous(), w.contiguous()  # [:, :k] slices: the expert kernels index rows by k


def route_budget_sigmoid(logits: torch.Tensor, bias: torch.Tensor | None, k: int, keep: int, budget: int,
                         slots: torch.Tensor | None = None, steps: int = 1, per_request: int = 0, repeat: bool = True,
                         rule: str = "keep"):
    """sharar's Nemotron budgeted routing (model/nemotron/moe.py `route_budget`) for sigmoid routers: logits [R, E] ->
    (int32 ids [R, k], fp32 weights [R, k], renormalized, without the routed scaling factor). A row ranks experts by
    sigmoid + bias (equal scores: the lower expert) and its weights are its plain sigmoid scores. The call's set is every
    real row's top `keep` (when that union exceeds the cap, each row's top `fallback` only: cap / rows within
    [SHARE_MIN, keep), from the call's shape), then the experts with the most routing weight over the real rows' top k
    (each row's top-k sigmoid scores normalized), up to the cap min(budget, per_request x real requests) (or `budget`
    without `per_request`). Each real row takes those of its top k in the set, in rank order; its other slots and a
    padded row's (slots[r // steps] == 0) name its top expert at weight 0 with `repeat`, else no expert (id E).
    rule "flashnext" takes sharar's Flash-Next floor instead (model/flashnext/moe.py `route`, `BudgetTopK.guarantee`):
    the cap is min(budget, max(16, per_request x real requests)) and each row is guaranteed only its top
    max(min(2, keep), min(keep, 2 x cap / rows)), from the call's shape, so the cap binds in wide calls (the default
    "keep" guarantees every row its top `keep`, beyond the cap if need be).
    Plain tensor ops at static shapes, no host sync: CUDA-graph capturable (speed is not the point; sharar's own is Triton)."""
    r, e = logits.shape
    dev = logits.device
    s = torch.sigmoid(logits.float())
    choice = s + bias.float() if bias is not None else s
    cand = torch.sort(-choice, dim=1, stable=True).indices[:, :k]  # rank order, ties to the lower expert
    p = s.gather(1, cand)
    if slots is None:
        real = torch.ones(r, dtype=torch.bool, device=dev)
    else:
        real = (slots != 0).repeat_interleave(steps)[:r]
    reqs = real.view(-1, steps)[:, 0].sum() if r % steps == 0 else real.sum()

    def union(top: int) -> torch.Tensor:  # the real rows' top `top`, as a mask over E (padded rows add nothing)
        ids = torch.where(real[:, None], cand[:, :top], e)
        return torch.zeros(e + 1, dtype=torch.bool, device=dev).scatter_(0, ids.reshape(-1), True)[:e]

    if rule == "flashnext":
        cap = torch.full((), budget, dtype=torch.int64, device=dev)
        if per_request > 0:
            cap = torch.minimum(cap, torch.clamp(per_request * reqs, min=BudgetTopK.MIN_CAP))
        cap_shape = min(budget, max(BudgetTopK.MIN_CAP, per_request * (r // steps))) if per_request else budget
        core = union(max(min(BudgetTopK.MIN_GUARANTEE, keep), min(keep, 2 * cap_shape // r)))
        return _route_fill(cand, p, core, cap, real, r, e, k, repeat, slots, budget)
    core = union(keep)
    cap = torch.full((), budget, dtype=torch.int64, device=dev)
    if per_request > 0:
        cap = torch.minimum(cap, per_request * reqs)
    cap_shape = min(budget, per_request * (r // steps)) if per_request else budget  # sharar's fallback rule: the call's shape
    g = max(min(SHARE_MIN, keep), min(keep, cap_shape // r)) if budget else keep
    if budget and g < keep:
        core = torch.where(core.sum() > cap, union(g), core)
    return _route_fill(cand, p, core, cap, real, r, e, k, repeat, slots, budget)


class BudgetSigmoidGate(torch.nn.Module):
    """Expert sharing for a router that returns (weights, ids) itself (Inkling-2's `Inkling2Gate`: sigmoid + bias choice,
    logsigmoid-renormalized top-k weights times route_scale and the global scale): in decode and verify forwards the
    call's experts come from `route_budget_sigmoid` (the same rule as Nemotron's); other forwards use the gate as is."""

    def __init__(self, base, keep: int, per_request: int, budget: int, name: str = "", repeat: bool = True):
        super().__init__()
        self.base, self.keep, self.per_request, self.budget, self.name = base, keep, per_request, budget, name
        # repeat: a row's unfilled slots name its top expert at weight 0 (the release's routed kernels need a real id);
        # with the 3-bit experts (InklingW3Experts) they name no expert (id E), which w3_moe skips: repeats would give
        # one expert up to rows x k pairs, past the <= 16-row kernel's one row tile (illegal access at 16 rows)
        self.repeat = repeat
        self.rule = os.environ.get("SGLANG_SHARAR_MOE_RULE", "keep")  # "flashnext": sharar's Flash-Next floor
        if self.rule not in ("keep", "flashnext"):
            raise ValueError(f"SGLANG_SHARAR_MOE_RULE must be keep or flashnext, got {self.rule!r}")
        if _STATS:  # allocated here, outside any graph capture, so replays add into it
            self._stats = torch.zeros(5, dtype=torch.float64, device=base.weight.device)
            _STATS_GATES.append(self)

    def forward(self, x):
        if not _ACTIVE or _SLOTS is None or x.shape[0] == 0:
            return self.base(x)
        from sglang.kernels.ops.moe.inkling2_route import route_topk
        from sglang.kernels.ops.gemm.inkling2_linear import linear, linear_k_group_partials, uses_k_groups
        g = self.base
        rows, reqs = x.shape[0], _SLOTS.numel()
        # a verify call holds reqs x steps rows (any other split: a row subset, at one step). Every row counts as real:
        # the slot values are not read, since a CUDA graph's replay need not refresh the tensor its capture saw (graph
        # padding rows then join the call's set, which sharar's padding-free calls never have)
        steps, slots = (rows // reqs if rows % reqs == 0 else 1), None
        _note(f"expert sharing in decode/verify (rows {rows}, steps {steps})")
        if uses_k_groups(x, g.weight):
            partials = linear_k_group_partials(x.contiguous(), g.weight)
        else:
            partials = linear(x, g.weight, out_dtype=torch.float32)[None]
        logits, _ = route_topk(partials, g.bias, g.topk)  # the router logits, summed as the gate sums them
        if _DUMP_DIR and _DUMP["on"] and not torch.cuda.is_current_stream_capturing():
            _DUMP["bias"].setdefault(self.name, None if g.bias is None else g.bias.detach().float().cpu())
            _DUMP["buf"].append({"fwd": _DUMP["fwd"], "call": _DUMP["call"], "layer": self.name, "rows": rows,
                                 "steps": steps, "logits": logits.detach().half().cpu()})
            _DUMP["call"] += 1
        ids, w = route_budget_sigmoid(logits, g.bias, g.topk, self.keep, self.budget, slots, steps,
                                      per_request=self.per_request, repeat=self.repeat, rule=self.rule)
        if _STATS:
            self._stats += _sharing_stats(logits, g.bias, g.topk, ids, w)
        return (w * g.route_scale * g._one).contiguous(), ids


def _sharing_stats(logits, bias, k: int, ids, w) -> torch.Tensor:
    """[1, distinct experts used, distinct experts the rows' own top k use, rows, rows' mean routing weight kept]: device
    ops at static shapes only (graph-capturable, no host sync)."""
    r, e = logits.shape
    dev = logits.device
    s = torch.sigmoid(logits.float())
    top = torch.topk(s + bias.float() if bias is not None else s, k, dim=1).indices
    kept = torch.zeros(r, e + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where(w > 0, ids.long(), e), True)[:, :e]
    unshared = torch.zeros(e, dtype=torch.bool, device=dev).scatter_(0, top.reshape(-1), True)
    wt = s.gather(1, top)
    wt = wt / wt.sum(1, keepdim=True)
    return torch.stack([torch.ones((), dtype=torch.float64, device=dev), kept.any(0).sum().double(), unshared.sum().double(),
                        torch.full((), r, dtype=torch.float64, device=dev), (wt * kept.gather(1, top)).sum(1).mean().double()])


class BudgetTopK:
    """sharar's expert sharing (`SHARAR_MOE_KEEP` / `SHARAR_MOE_BUDGET`, model/flashnext/moe.py `route`): in decode and
    verify forwards a call reads at most a budget of distinct experts chosen for all its rows (`route.route_budget`);
    every row keeps its top `guarantee` experts. Other forwards use SGLang's TopK unchanged."""

    MIN_GUARANTEE = 2  # sharar moe.py
    MIN_CAP = 16

    def __init__(self, base, k: int, keep: int, per_request: int, budget: int, repeat: bool):
        self.base, self.k, self.keep, self.per_request, self.budget, self.repeat = base, k, keep, per_request, budget, repeat

    def __getattr__(self, name):
        return getattr(self.base, name)

    def guarantee(self, rows: int, steps: int) -> int:
        cap = min(self.budget, max(self.MIN_CAP, self.per_request * (rows // steps))) if self.per_request else self.budget
        return max(min(self.MIN_GUARANTEE, self.keep), min(self.keep, 2 * cap // rows))

    def __call__(self, hidden_states, router_logits, *args, **kwargs):
        if not _ACTIVE or _SLOTS is None or router_logits.shape[0] == 0:
            return self.base(hidden_states, router_logits, *args, **kwargs)
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.sharar_w3.route import route_budget
        rows, reqs = router_logits.shape[0], _SLOTS.numel()
        if rows % reqs:
            raise ValueError(f"expert sharing: {rows} rows over {reqs} requests")
        steps = rows // reqs
        _note(f"expert sharing in decode/verify (rows {rows}, steps {steps})")
        ids, w = route_budget(router_logits.to(torch.bfloat16).contiguous(), self.k, self.guarantee(rows, steps), self.budget,
                              _SLOTS.to(torch.int32), steps, repeat=self.repeat, per_request=self.per_request,
                              min_cap=self.MIN_CAP)
        return StandardTopKOutput(topk_weights=w, topk_ids=ids, router_logits=router_logits)


class W3ExpertsForward(torch.nn.Module):
    """Replaces a FusedMoE's routed computation with sharar's 3-bit experts (`w3_moe`) at every call size, as sharar
    serves them (the NVFP4 experts are then released). This rank holds a contiguous range of whole experts (sharar's
    expert-parallel split) and returns their partial sum, which the block's all-reduce adds like FusedMoE's TP partials."""

    def __init__(self, base, experts):
        super().__init__()
        self.base = base
        self.w3 = experts

    def forward(self, hidden_states, topk_output, *args, **kwargs):
        from sglang.srt.layers.moe.topk import TopKOutputFormat
        from sglang.srt.layers.quantization.sharar_w3.w3_moe import w3_moe
        if topk_output.format == TopKOutputFormat.BYPASSED:  # SM100's flashinfer_trtllm runner routes in its kernel
            topk_output = topk_output.to_standard()
        ids, w = topk_output.topk_ids, topk_output.topk_weights
        if hidden_states.shape[0] == 0:
            return hidden_states.clone()
        _note("3-bit routed experts")
        out = w3_moe(self.w3, hidden_states, ids, w)
        if getattr(self.base, "reduce_results", False):
            from sglang.srt.distributed import tensor_model_parallel_all_reduce
            out = tensor_model_parallel_all_reduce(out)
        return out


def _swap_child(parent, name: str, value) -> None:
    """Replace submodule `name` of `parent` with `value` (a module or a plain proxy object)."""
    if isinstance(value, torch.nn.Module):
        setattr(parent, name, value)
    else:
        parent._modules.pop(name, None)
        object.__setattr__(parent, name, value)


@torch.no_grad()
def _check_experts(ckpt, layer, fused, tp, rank, device) -> float:
    """The 3-bit experts against the NVFP4 FusedMoE on random rows and routing (this rank's partial sum)."""
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.sharar_w3.w3_moe import w3_moe
    g = torch.Generator(device=device).manual_seed(1234 + layer)  # the same rows and routing on every rank
    x = torch.randn(16, 2560, device=device, dtype=torch.bfloat16, generator=g)
    ids = torch.stack([torch.randperm(512, device=device, generator=g)[:10] for _ in range(16)]).int()
    w = torch.softmax(torch.randn(16, 10, device=device, generator=g), -1)
    ref = fused(x, StandardTopKOutput(topk_weights=w, topk_ids=ids, router_logits=torch.zeros(16, 512, device=device)))
    ref = ref if getattr(fused, "reduce_results", False) else tensor_model_parallel_all_reduce(ref.clone())
    experts = load_experts(ckpt, layer, getattr(fused, "num_experts", 512), tp, rank, device)
    got = tensor_model_parallel_all_reduce(w3_moe(experts, x, ids, w))
    del experts
    return ((got.float() - ref.float()).norm() / ref.float().norm()).item()


def load_experts(ckpt: Checkpoint, layer: int, experts: int, tp: int, rank: int, device):
    """Layer `layer`'s 3-bit experts for this rank: whole experts lo .. hi - 1 (sharar `expert_range`)."""
    from sglang.srt.layers.quantization.sharar_w3 import w3
    from sglang.srt.layers.quantization.sharar_w3.w3_moe import W3Experts
    lo, hi = experts * rank // tp, experts * (rank + 1) // tp
    mats = []
    for name in (f"layers.{layer}.experts.w13", f"layers.{layer}.experts.w2"):
        t, cb = ckpt.load(name)
        per = t["row_scale"].shape[0] // experts
        part = _rows(t, lo * per, hi * per)
        levels = w3._codebook(cb)
        mats.append(w3.W3Weight(*(part[k].contiguous().to(device) for k in ("planes", "scales", "row_scale")),
                                (hi - lo) * per, t["planes"].shape[1] * 128, levels, w3.lut_of(levels)))
    return W3Experts.from_stacked(mats[0], mats[1], hi - lo, base=lo)


def attach_moe(model, directory: str | None, sharing: tuple[int, int, int] | None, tp: int, rank: int) -> dict:
    """Expert sharing (`sharing` = (keep, per_request, budget), sharar fast: (4, 12, 64)) and/or the checkpoint's 3-bit
    routed experts (`directory` with layers.N.experts.*) on every sparse MoE block of `model`."""
    ckpt = Checkpoint(directory) if directory else None
    device = next(model.parameters()).device
    blocks = 0
    echecks = []
    for name, block in model.named_modules():
        if sharing is not None and "mtp" not in name and type(getattr(block, "gate", None)).__name__ == "Inkling2Gate":
            if ckpt is not None:
                raise ValueError("3-bit routed experts are not ported for Inkling-2")
            keep, per_request, budget = sharing
            w3_experts = type(getattr(block, "experts", None)).__name__ == "InklingW3Experts"  # attach_inkling ran first
            block.gate = BudgetSigmoidGate(block.gate, keep, per_request, budget, name, repeat=not w3_experts)
            blocks += 1
            continue
        if "mtp" in name or not (hasattr(block, "topk") and hasattr(block, "experts")):
            continue
        hit = re.search(r"layers\.(\d+)\.", name + ".")
        if hit is None:
            continue
        layer = int(hit.group(1))
        if ckpt is not None:
            if getattr(block, "enable_shared_expert_fusion", False):
                raise ValueError("3-bit experts need the shared expert outside the routed experts "
                                 "(--disable-shared-experts-fusion)")
            fused = block.experts
            if os.environ.get("SGLANG_SHARAR_W3_CHECK") == "1":
                echecks.append((name, _check_experts(ckpt, layer, fused, tp, rank, device)))
            for p in fused.parameters(recurse=True):  # the NVFP4 experts are not read again: release them first
                p.data = torch.empty(0, dtype=p.dtype, device=p.device)
            torch.cuda.empty_cache()
            experts = load_experts(ckpt, layer, getattr(fused, "num_experts", 512), tp, rank, device)
            _swap_child(block, "experts", W3ExpertsForward(fused, experts))
        if sharing is not None:
            keep, per_request, budget = sharing
            k = block.topk.topk_config.top_k
            _swap_child(block, "topk", BudgetTopK(block.topk, k, keep, per_request, budget, repeat=ckpt is None))
        blocks += 1
    torch.cuda.empty_cache()
    if echecks:
        _report("routed experts", echecks)
    info = {"moe_blocks": blocks, "w3_experts": ckpt is not None, "sharing": sharing,
            "rule": os.environ.get("SGLANG_SHARAR_MOE_RULE", "keep") if sharing else None}
    logger.info("sharar MoE: %s", info)
    return info


# ------------------------------------------------------------------ calibration capture (re-fitting the 3-bit copies)

class _Capture:
    """Activations for GPTQ, in sharar's formats: x^T x of every covered trunk linear's full input (row-parallel inputs
    all-gathered over TP; rank 0 accumulates in FP32) and every MoE block's input rows (rank 0, bf16 `layerNN.bin`, as
    sharar `flashnext_w3_experts capture` writes them). Saved when `<dir>/SAVE` appears."""

    def __init__(self, directory: str, rank: int):
        self.dir, self.rank = Path(directory), rank
        self.dir.mkdir(parents=True, exist_ok=True)
        self.H, self.rows, self.names = {}, {}, {}
        self.files, self.moe_rows = {}, {}
        self.saved = False

    def linear(self, key: str, x: torch.Tensor, row_parallel: bool) -> None:
        from sglang.srt.distributed import tensor_model_parallel_all_gather
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] == 0 or self.saved:
            return
        if row_parallel:
            flat = tensor_model_parallel_all_gather(flat.contiguous(), dim=-1)
        if self.rank != 0:
            return
        f = flat.float()
        if key not in self.H:
            self.H[key] = torch.zeros((f.shape[1], f.shape[1]), dtype=torch.float32, device=f.device)
            self.rows[key] = 0
        self.H[key].addmm_(f.T, f)
        self.rows[key] += f.shape[0]

    def moe(self, layer: int, x: torch.Tensor) -> None:
        if self.rank != 0 or x.shape[0] == 0 or self.saved:
            return
        if layer not in self.files:
            self.files[layer] = open(self.dir / f"layer{layer:02d}.bin", "wb")
            self.moe_rows[layer] = 0
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        self.files[layer].write(flat.view(torch.int16).cpu().numpy().tobytes())
        self.moe_rows[layer] += flat.shape[0]

    def poll(self) -> None:
        if self.saved or not (self.dir / "SAVE").exists():
            return
        self.saved = True
        if self.rank != 0:
            return
        for f in self.files.values():
            f.close()
        for key, h in self.H.items():
            torch.save({"H": h.cpu(), "rows": self.rows[key], "names": self.names[key]}, self.dir / f"cov_{key}.pt")
        rows = set(self.moe_rows.values())
        meta = {"rows": rows.pop() if len(rows) == 1 else sorted(rows), "hidden": 2560, "dtype": "bfloat16",
                "layers": sorted(self.moe_rows), "trunk": "bf16 (SGLang exact)", "experts": "nvfp4 (Marlin W4A16)",
                "linears": {k: self.rows[k] for k in self.H}}
        (self.dir / "capture.json").write_text(json.dumps(meta, indent=1))
        (self.dir / "SAVED").write_text("ok\n")
        logger.info("sharar capture saved: %d covariances, MoE rows %s", len(self.H), meta["rows"])


_CAPTURE: "_Capture | None" = None


class CaptureMethod:
    """Records a linear's input for the capture, then runs the original method."""

    def __init__(self, base, key: str, row_parallel: bool):
        self.base, self.key, self.row_parallel = base, key, row_parallel

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply(self, layer, x, bias=None, *args, **kwargs):
        if _CAPTURE is not None:
            _CAPTURE.linear(self.key, x, self.row_parallel)
        return self.base.apply(layer, x, bias, *args, **kwargs)


def capture_poll() -> None:
    if _CAPTURE is not None:
        _CAPTURE.poll()


def attach_capture(model, arch: str, directory: str, rank: int) -> dict:
    """Wrap every linear the arch's W3 map covers and every sparse MoE block for the capture."""
    global _CAPTURE
    _CAPTURE = cap = _Capture(directory, rank)
    patterns = [(re.compile(r"(?:^|\.)layers\.(\d+)\." + suffix + r"$"), names, column)
                for suffix, (names, column) in MAPS[arch].items()]
    n_lin = n_moe = 0
    for name, module in list(model.named_modules()):
        if "visual" in name or "mtp" in name:
            continue
        if hasattr(module, "topk") and hasattr(module, "experts"):
            hit = re.search(r"layers\.(\d+)\.", name + ".")
            if hit is not None:
                layer = int(hit.group(1))
                module.register_forward_pre_hook(lambda m, args, kwargs, layer=layer: cap.moe(layer, args[0] if args else kwargs["hidden_states"]),
                                                 with_kwargs=True)
                n_moe += 1
        if not hasattr(module, "quant_method"):
            continue
        targets = [(None, [GLOBAL.get(arch, {})[name]], True)] if name in GLOBAL.get(arch, {}) else patterns
        for pattern, names, column in targets:
            hit = pattern.search(name) if pattern is not None else None
            if pattern is not None and hit is None:
                continue
            ck_names = [n.format(i=int(hit.group(1))) for n in names] if hit is not None else names
            key = ck_names[0].replace(".", "_")
            cap.names[key] = ck_names  # every checkpoint matrix that takes this input
            module.quant_method = CaptureMethod(module.quant_method, key, row_parallel=not column)
            n_lin += 1
            break
    info = {"capture_linears": n_lin, "capture_moe_blocks": n_moe, "unfused_gdn_in_proj": _unfuse_gdn_in_proj(model), "dir": directory}
    logger.info("sharar capture: %s", info)
    return info


def _unfuse_gdn_in_proj(model) -> int:
    """SGLang fuses a BF16 GDN layer's in_proj_qkvz and in_proj_ba into one GEMM for calls of up to 1,024 rows
    (qwen3_5.py `_fused_in_proj_weight`), which never calls in_proj_qkvz's quant method: drop the fused weight where the
    port wraps it, so decode, verify and capture go through the wrapper (the two weights stay as they are)."""
    n = 0
    for m in model.modules():
        qkvz = getattr(m, "in_proj_qkvz", None)
        if getattr(m, "_fused_in_proj_weight", None) is not None and isinstance(getattr(qkvz, "quant_method", None), (W3Method, CaptureMethod)):
            m._fused_in_proj_weight = None
            m._fused_in_proj_qkvz_width = 0
            n += 1
    return n


# sharar's FP8 trunk (hibana TrunkLinear.from_bf16, precision "fp8"): a BF16 trunk projection becomes FP8 E4M3 at load with
# one scale for the whole matrix (amax / 448), and each call quantizes its input with a dynamic per-tensor scale. Inkling-2's
# trunk is its attention projections (the checkpoint's routed experts are already NVFP4; the router, embedding and LM head
# stay BF16, as sharar keeps Flash-Next's head). Under tensor parallelism each rank scales its own shard (sharar scales the
# whole matrix first); the sweeps run TP1.
FP8_TRUNK = r"(^|\.)(qkvr|wo_ud)$"


class Fp8TrunkMethod:
    def __init__(self, layer):
        w = layer.weight.data
        self.n, k = w.shape
        self.scale = (w.float().abs().amax() / 448.0).clamp_min(1e-12).reshape(1).to(torch.float32)
        q = (w.float() / self.scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # FP8 GEMMs need both dimensions divisible by 16 (Inkling-2's qkvr is 8600 wide): zero rows / columns here, the
        # input padded and the output sliced back per call (zero bytes are +0.0 in E4M3)
        self.pad_k, pad_n = -k % 16, -self.n % 16
        if self.pad_k or pad_n:
            q = torch.nn.functional.pad(q.view(torch.uint8), (0, self.pad_k, 0, pad_n)).view(torch.float8_e4m3fn)
        self.weight_t = q.t()  # [K, N] view of the row-major [N, K] copy: the layout apply_fp8_linear takes

    def apply(self, layer, x, bias=None):
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        if self.pad_k:
            x = torch.nn.functional.pad(x, (0, self.pad_k))
        y = apply_fp8_linear(x, self.weight_t, self.scale)  # no input scale: dynamic, per tensor
        if y.shape[-1] != self.n:
            y = y[..., : self.n].contiguous()  # packed rows, as the BF16 output the attention kernels read
        return y if bias is None else y + bias


def attach_fp8_trunk(model, keep: str | None = None, check: bool = False) -> dict:
    """Swap the BF16 trunk projections (names matching FP8_TRUNK, unquantized) to Fp8TrunkMethod; `keep` (a regex on the
    module name) keeps some BF16. With `check`, each swapped projection is compared with its BF16 matmul on random inputs
    (fails above 10% relative error). The BF16 weights stay resident (nothing reads them once swapped)."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    swapped, kept, saved, worst = 0, 0, 0, 0.0
    for name, m in model.named_modules():
        if not (isinstance(m, LinearBase) and type(m.quant_method) is UnquantizedLinearMethod and re.search(FP8_TRUNK, name)):
            continue
        if keep and re.search(keep, name):
            kept += 1
            continue
        method = Fp8TrunkMethod(m)
        if check:
            g = torch.Generator(device=m.weight.device).manual_seed(0)
            x = torch.randn(64, m.weight.shape[1], device=m.weight.device, dtype=m.weight.dtype, generator=g)
            ref = torch.nn.functional.linear(x, m.weight, m.bias).float()
            err = float((method.apply(m, x, m.bias).float() - ref).norm() / ref.norm().clamp_min(1e-12))
            worst = max(worst, err)
            if err > 0.1:
                raise RuntimeError(f"FP8 trunk {name}: relative error {err:.3f} against BF16")
        m.quant_method = method
        swapped += 1
        saved += m.weight.numel()  # bytes read per call drop from 2 to 1 per weight
    if not swapped:
        raise RuntimeError(f"SGLANG_SHARAR_TRUNK=fp8: no unquantized projection matches {FP8_TRUNK}")
    info = {"fp8_projections": swapped, "kept_bf16": kept, "bytes_saved_per_call_set": saved}
    if check:
        info["worst_rel_error"] = round(worst, 4)
    logger.info("sharar FP8 trunk: %s", info)
    return info


# ------------------------------------------------------------------ Inkling-2-Mini (Hibana's W3 checkpoint)
# yemara/Inkling-2-Mini-hibana-w3 (format 1, target revision c9d0283): per layer `attn.qkvg` [8192, 2304] = wq_du (3072)
# . wk_dv (1024) . wv_dv (1024) . gate_attn (3072), `attn.o` [2304, 3072] = wo_ud, and the 128 routed experts
# `experts.w13` [128 * 2304, 2304] (rows in the kernel's 16 up / 16 gate blocks) and `experts.w2` [128 * 2304, 1152].
# As the checkpoint's README serves them: the experts read their 3-bit copies at every call (prefill too: the NVFP4 /
# MXFP8 experts are released), the attention copies serve decode and verification calls only (prefill keeps BF16). The
# relative-position (wr_du) and sink (attn_sink_proj) rows of SGLang's fused qkvr stay BF16. Activations: E4M3 per row
# and 32-group (`w3.quant_groups`, inside the kernels). TP1 / EP1 only.

INKLING_QKVR = ("q", "k", "v", "r", "gate", "sinks")  # SGLang's qkvr segments (inkling2_attn.split_sizes), pad after
INKLING_W3_SEGMENTS = ("q", "k", "v", "gate")         # the checkpoint's qkvg rows, in order


def _whole(ckpt: Checkpoint, name: str, device) -> "w3.W3Weight":
    """Checkpoint matrix `name` as one W3Weight (TP1: no shard)."""
    from sglang.srt.layers.quantization.sharar_w3 import w3
    t, cb = ckpt.load(name)
    levels = w3._codebook(cb)
    planes, scales, row_scale = (t[k].contiguous().to(device) for k in ("planes", "scales", "row_scale"))
    return w3.W3Weight(planes, scales, row_scale, row_scale.shape[0], planes.shape[1] * 128, levels, w3.lut_of(levels))


class InklingQkvrW3:
    """qkvr's quant method in decode / verify: the 3-bit qkvg rows (one W3 matrix) and the BF16 rows of the relative
    projection, the sinks and any pad (one small matrix), joined in SGLang's segment order."""

    def __init__(self, base, layer, weight, split_sizes):
        self.base = base
        self.w3 = weight
        self.static_scale = None
        sizes = dict(zip(INKLING_QKVR, split_sizes[:6]))
        pad = sum(split_sizes[6:])
        offs, o = {}, 0
        for name in INKLING_QKVR:
            offs[name] = (o, o + sizes[name])
            o += sizes[name]
        if o + pad != layer.weight.shape[0] or sum(sizes[n] for n in INKLING_W3_SEGMENTS) != weight.out_features:
            raise ValueError(f"qkvr segments {split_sizes} against weight {tuple(layer.weight.shape)} and W3 {weight.out_features} rows")
        rows = [torch.arange(*offs["r"]), torch.arange(*offs["sinks"]), torch.arange(o, o + pad)]
        self.extra = layer.weight.detach()[torch.cat(rows).to(layer.weight.device)].contiguous()  # [r + sinks + pad, K] BF16
        q, k, v, r, g, s = (sizes[n] for n in INKLING_QKVR)
        self.cut = (q + k + v, r, r + s)  # W3 output [q k v | gate], extra [r | sinks pad]

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _w3(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.quantization.sharar_w3 import w3
        y = w3.w3_linear(x.contiguous(), self.w3)
        e = torch.nn.functional.linear(x, self.extra)
        qkv, r, rs = self.cut
        return torch.cat([y[:, :qkv], e[:, :r], y[:, qkv:], e[:, r:]], dim=1)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None, *args, **kwargs):
        from sglang.srt.layers.quantization.sharar_w3 import w3
        m = x.shape[0] if x.dim() == 2 else x.numel() // x.shape[-1]
        if _ACTIVE and x.dtype != torch.bfloat16:
            _note(f"qkvr input {x.dtype}: original weights")
        if not (_ACTIVE and x.dtype == torch.bfloat16 and m > 0):
            return self.base.apply(layer, x, bias, *args, **kwargs)
        _note("3-bit qkvr (q k v gate) in decode/verify")
        if id(self) not in _COVERAGE["seen"]:
            _COVERAGE["seen"].add(id(self))
            if len(_COVERAGE["seen"]) == _COVERAGE["total"]:
                logger.info("sharar W3: decode coverage %d/%d (every 3-bit linear served a decode/verify call)",
                            len(_COVERAGE["seen"]), _COVERAGE["total"])
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        y = self._w3(x2) if m <= w3.MAX_ROWS else torch.cat([self._w3(x2[i:i + w3.MAX_ROWS]) for i in range(0, m, w3.MAX_ROWS)])
        y = y.view(*lead, y.shape[-1])
        return y + bias if bias is not None else y


class InklingW3Experts(torch.nn.Module):
    """Inkling2Experts' forward on the checkpoint's 3-bit experts (`w3_moe`, InklingShape): every call, prefill included.
    Returns the routed weighted sum (combine) or, for combine=False, that sum as a RoutedOutput with top_k 0."""

    def __init__(self, base, experts):
        super().__init__()
        object.__setattr__(self, "base", base)  # not a child: its released NVFP4 parameters stay out of the module tree
        self.w3 = experts
        self.mega = None

    def mega_local_input_rows(self, tokens):
        return None

    def _forward_mega(self, *args, **kwargs):
        raise RuntimeError("Inkling W3 experts: MegaMoE is not supported")

    def forward(self, x, weights, ids, combine=True):
        from sglang.srt.layers.quantization.sharar_w3.w3_moe import w3_moe
        from sglang.srt.models.inkling_common.inkling2_moe import RoutedOutput
        if x.shape[0] == 0:
            return x if combine else RoutedOutput(x, None, 0)
        _note(f"3-bit routed experts ({'decode/verify' if _ACTIVE else 'other forwards'})")
        out = w3_moe(self.w3, x.to(torch.bfloat16).contiguous(), ids, weights)
        return out if combine else RoutedOutput(out, None, 0)


@torch.no_grad()
def _check_inkling_experts(base, experts, layer: int, device) -> tuple[float, float]:
    """(kernel vs its torch reference on the dequantized 3-bit weights, kernel vs the checkpoint's NVFP4 / MXFP8
    experts) relative errors on random rows and routing. The first is arithmetic only (about 1e-2: E4M3 rounding of h
    in a different order); the second is the 3-bit fit (a wrong row order or activation gives about 1 or more)."""
    from sglang.srt.layers.quantization.sharar_w3.w3_moe import w3_moe, reference, inkling_act
    g = torch.Generator(device=device).manual_seed(4321 + layer)
    e, h = experts.experts, experts.planes13.shape[2] * 128
    x = torch.randn(12, h, device=device, dtype=torch.bfloat16, generator=g)
    ids = torch.stack([torch.randperm(e, device=device, generator=g)[:8] for _ in range(12)]).int()
    w = torch.sigmoid(torch.randn(12, 8, device=device, generator=g)) * 2.0
    got = w3_moe(experts, x, ids, w).float()
    ref = reference(experts, x, ids, w, act=inkling_act).float()
    base_out = base(x, w, ids).float()
    rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    return rel(got, ref), rel(got, base_out)


def attach_inkling(model, directory: str, attention: bool, experts: bool, revision: str | None = None,
                   check: bool = False) -> dict:
    """The checkpoint's 3-bit attention projections (decode / verify) and / or routed experts (every call)."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.quantization.sharar_w3 import w3
    par = get_parallel()
    if par.tp_size != 1 or par.moe_ep_size != 1:
        raise ValueError("Inkling W3: TP1 / EP1 only")
    ckpt = Checkpoint(directory, revision)
    device = next(model.parameters()).device
    used, n_attn, n_exp, gib = set(), 0, 0, 0.0
    lin_checks, exp_checks = [], []
    for name, module in list(model.named_modules()):
        if "visual" in name or "vision" in name or "mtp" in name:
            continue
        hit = re.search(r"(?:^|\.)layers\.(\d+)\.(attn\.qkvr|attn\.wo_ud|mlp\.experts)$", name)
        if hit is None:
            continue
        i, kind = int(hit.group(1)), hit.group(2)
        if kind == "attn.qkvr" and attention:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            weight = _whole(ckpt, f"layers.{i}.attn.qkvg", device)
            if type(module.quant_method).__name__ != "UnquantizedLinearMethod":
                raise ValueError(f"{name}: expected the BF16 qkvr, got {type(module.quant_method).__name__} (SGLANG_SHARAR_TRUNK=fp8?)")
            module.quant_method = InklingQkvrW3(module.quant_method, module, weight, parent.split_sizes)
            used.add(f"layers.{i}.attn.qkvg")
        elif kind == "attn.wo_ud" and attention:
            weight = _whole(ckpt, f"layers.{i}.attn.o", device)
            if type(module.quant_method).__name__ != "UnquantizedLinearMethod":
                raise ValueError(f"{name}: expected the BF16 wo_ud, got {type(module.quant_method).__name__}")
            if weight.out_features != module.weight.shape[0] or weight.in_features != module.weight.shape[1]:
                raise ValueError(f"{name}: W3 {weight.out_features}x{weight.in_features}, linear {tuple(module.weight.shape)}")
            module.quant_method = W3Method(module.quant_method, weight, None, rows=0)  # decode / verify only
            used.add(f"layers.{i}.attn.o")
        elif kind == "mlp.experts" and experts:
            from sglang.srt.layers.quantization.sharar_w3.w3_moe import W3Experts  # noqa: F401
            block = model.get_submodule(name.rsplit(".", 1)[0])
            if type(module).__name__ != "Inkling2Experts":
                raise ValueError(f"{name}: expected Inkling2Experts, got {type(module).__name__}")
            if module.mega is not None:
                raise ValueError(f"{name}: MegaMoE is on; the W3 experts replace the routed computation")
            ex = load_experts(ckpt, i, module.num_global_experts, 1, 0, device)
            if check:
                exp_checks.append((name, _check_inkling_experts(module, ex, i, device)))
            for p in module.parameters(recurse=True):  # the NVFP4 / MXFP8 experts are not read again
                p.data = torch.empty(0, dtype=p.dtype, device=p.device)
            block.experts = InklingW3Experts(module, ex)
            used.update({f"layers.{i}.experts.w13", f"layers.{i}.experts.w2"})
            n_exp += 1
            gib += ex.bytes / 2**30
            continue
        else:
            continue
        n_attn += 1
        q = module.quant_method.w3
        gib += (q.planes.numel() * 4 + q.scales.numel() + q.row_scale.numel() * 4) / 2**30
        if check:
            lin_checks.append((name, _check_inkling_linear(module)))
    torch.cuda.empty_cache()
    want = {n for n in ckpt.weights if (attention and ".attn." in n) or (experts and ".experts." in n)}
    if want - used:
        raise ValueError(f"{len(want - used)} checkpoint matrices not attached, e.g. {sorted(want - used)[:4]}")
    if lin_checks:
        _report("Inkling attention", lin_checks)
    if exp_checks:
        ka = [(n, a) for n, (a, _) in exp_checks]
        kb = [(n, b) for n, (_, b) in exp_checks]
        logger.info("sharar W3 check (Inkling experts, kernel vs torch reference of the 3-bit weights): mean %.4f max %.4f",
                    sum(e for _, e in ka) / len(ka), max(e for _, e in ka))
        if not max(e for _, e in ka) < 0.03:
            raise ValueError(f"sharar W3 check failed: the expert kernel disagrees with its reference, {ka[:4]}")
        _report("Inkling experts vs the checkpoint's NVFP4/MXFP8", kb)
    _COVERAGE["total"] = n_attn
    if attention:
        w3._workspace(device, 16 * w3.MAX_ROWS * 34816, 1 << 16)
    w3._module()
    torch.cuda.synchronize()
    info = {"attention_matrices": n_attn, "expert_layers": n_exp, "gib": round(gib, 2), "dir": str(directory),
            "target_revision": ckpt.manifest.get("target_revision")}
    logger.info("sharar W3 (Inkling): %s", info)
    return info


@torch.no_grad()
def _check_inkling_linear(module) -> float:
    """The 3-bit rows of an Inkling attention linear against its BF16 weights on random activations (qkvr: only its
    q k v gate rows; the relative / sink rows are the BF16 weights themselves and must match exactly)."""
    method = module.quant_method
    k = module.weight.shape[1]
    x = torch.randn(16, k, device=module.weight.device, dtype=torch.bfloat16)
    ref = method.base.apply(module, x, None).float()
    got = method._w3(x).float()
    if isinstance(method, InklingQkvrW3):
        qkv, r, rs = method.cut
        bf16 = torch.zeros(ref.shape[1], dtype=torch.bool, device=ref.device)  # [q k v | r | gate | sinks pad]
        bf16[qkv:qkv + r] = True
        bf16[qkv + r + (method.w3.out_features - qkv):] = True
        if not torch.allclose(got[:, bf16], ref[:, bf16], rtol=2e-2, atol=2e-2):
            raise ValueError(f"qkvr BF16 rows differ: {(got[:, bf16] - ref[:, bf16]).abs().max().item()}")
        got, ref = got[:, ~bf16], ref[:, ~bf16]
    return ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
