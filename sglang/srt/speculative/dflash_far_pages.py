"""Far pages for a sliding-window DFlash draft: a port of sharar PR #336 (abdelfattah-lab/sharar, head 935d613).

A DFlash2 draft reads only its last `window` context tokens. Past SGLANG_DFLASH_DRAFT_PAGES_FROM tokens of context, the
oldest `pages` x 64 tokens of that window give way to the `pages` far pages of 64 tokens the draft itself attends to
most, so the draft still reads one trained-size window, of better tokens:

    window:     [            last W - 1 tokens             ][ block ]
    far pages:  [ pages picked ][ band: last W - 1 - 64 n  ][ block ]

Picking: the scan layer's queries from the request's last draft round score every held key of that layer, up to
SGLANG_DFLASH_DRAFT_CONTEXT tokens back, both without RoPE (by content, not distance); a page's mass is its share of
the softmax over all held keys, summed over query heads and block rows, and the `pages` whole pages before the band
with the most mass win. Placing: their K/V (every draft layer) are copied into the request's scratch slots, keys
re-rotated from their true positions to the n positions right before the band's start, so packed pages, band and
block are one softmax at distances the draft was trained on. The band starts on a boundary of both the 64-token page
and the KV page size (64 on Flash-Next, 128 on Inkling).

This SGLang port keeps the draft's K/V for every committed position in the draft KV pool already (the compact draft
cache only narrows what the draft attends to), so no extra history ring is needed: the scan reads the scan layer's
cached keys and un-rotates them, and the draft-local req->token rows of a request with far pages are rewritten to
[scratch slots][band slots][block slots]. Needs --speculative-draft-window-size equal to the draft's window, a draft
whose every layer is sliding-window attention with default RoPE, and pages x 64 filling whole KV pages. Selection syncs each
round's sequence lengths to the host and runs one request at a time in torch (correctness first).

Env: SGLANG_DFLASH_DRAFT_PAGES (far pages a draft reads; 0, the default: off, the draft runs exactly as before),
SGLANG_DFLASH_DRAFT_PAGES_FROM (10240), SGLANG_DFLASH_DRAFT_CONTEXT (32768), SGLANG_DFLASH_DRAFT_SCAN_LAYER (3).
"""

import logging
import math
import os
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

PAGE = 64  # tokens per far page


def rotate(x: torch.Tensor, pos: torch.Tensor, cos_sin_cache: torch.Tensor, neox: bool, sign: float = 1.0) -> torch.Tensor:
    """x [n, heads, d] rotated by RoPE at positions pos [n] (sign -1: by -pos, undoing a rotation at pos). Float32 out;
    rotations compose for default RoPE: rotate(rotate(x, a), b) = rotate(x, a + b)."""
    x = x.float()
    cs = cos_sin_cache.index_select(0, pos).float()
    cos, sin = cs.chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sign * sin[:, None, :]
    rot = cs.shape[-1]
    head, tail = x[..., :rot], x[..., rot:]
    if neox:
        x1, x2 = head.chunk(2, dim=-1)
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    else:
        x1, x2 = head[..., 0::2], head[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)
    return torch.cat([out, tail], dim=-1) if tail.numel() else out


def band_start(end: int, window: int, n: int, align: int = PAGE) -> int:
    """First band position with n far pages: the window's last W - 1 - 64 n tokens, its start rounded up to `align` (a
    multiple of the page), so every older token lies in a whole candidate page and the band starts a KV page."""
    return -(-(end - window + 1 + n * PAGE) // align) * align


def page_mass(q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """q [rows, heads, d] and keys [n, kv_heads, d], both without RoPE: each key's softmax mass over all n keys, summed
    over query heads and rows. Returns [n] float32."""
    rows, heads, d = q.shape
    kv = keys.shape[1]
    group = heads // kv
    qg = q.view(rows, kv, group, d).transpose(0, 1).reshape(kv, rows * group, d).float()
    logits = torch.bmm(qg, keys.permute(1, 2, 0).float()).mul_(d ** -0.5)
    return logits.softmax(-1).sum((0, 1))


def pick_pages(mass: torch.Tensor, low: int, first: int, last: int, n: int) -> torch.Tensor:
    """Positions [n * 64] of the n whole pages first .. last - 1 with the most mass, in increasing order; mass [m] is per
    held position from `low`."""
    per_page = mass[first * PAGE - low:last * PAGE - low].view(-1, PAGE).sum(-1)
    chosen = torch.topk(per_page, n).indices.sort().values + first
    return (chosen[:, None] * PAGE + torch.arange(PAGE, device=chosen.device)).reshape(-1)


class DraftFarPages:
    """Far-page state for one DFlash worker (one TP rank): scratch slots, the scan layer's captured queries, and the
    per-request queries the next round picks with."""

    @classmethod
    def from_env(cls, worker) -> Optional["DraftFarPages"]:
        pages = int(os.environ.get("SGLANG_DFLASH_DRAFT_PAGES", "0") or 0)
        return cls(worker, pages) if pages > 0 else None

    def __init__(self, worker, pages: int):
        from sglang.srt.models.dflash import DFlashAttention

        self.pages = pages
        self.pages_from = int(os.environ.get("SGLANG_DFLASH_DRAFT_PAGES_FROM", "10240"))
        self.context = int(os.environ.get("SGLANG_DFLASH_DRAFT_CONTEXT", "32768"))
        self.scan_layer = int(os.environ.get("SGLANG_DFLASH_DRAFT_SCAN_LAYER", "3"))
        attns = sorted((m for m in worker.draft_model.modules() if isinstance(m, DFlashAttention)), key=lambda m: m.attn.layer_id)
        windows = {int(a.sliding_window_size) for a in attns}
        if len(windows) != 1 or min(windows) <= 0:
            raise ValueError("SGLANG_DFLASH_DRAFT_PAGES needs a draft whose every layer is sliding-window attention, one window")
        self.window = windows.pop() + 1  # SGLang keeps window_left; the trained window W (HF sliding_window) is one more
        if not worker.use_compact_draft_cache or int(worker.draft_window_size) != self.window:
            raise ValueError(f"SGLANG_DFLASH_DRAFT_PAGES needs --speculative-draft-window-size {self.window} (the draft's window)")
        rope = getattr(worker.draft_model_runner.model_config.hf_config, "rope_scaling", None) or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))  # transformers fills it from rope_parameters
        rot = attns[0].rotary_emb
        if rope_type != "default" or type(rot).__name__ != "RotaryEmbedding":
            # composing rotations R(c - j) R(j) = R(c) is exact only for default RoPE (scaled RoPE rescales cos/sin)
            raise ValueError("SGLANG_DFLASH_DRAFT_PAGES needs a draft with default RoPE")
        if self.pages * PAGE >= self.window:
            raise ValueError(f"SGLANG_DFLASH_DRAFT_PAGES={self.pages} leaves no band of the draft's {self.window}-token window")
        # the band starts a KV page and the packed pages fill whole KV pages: n drops in steps that keep that
        self.align = math.lcm(PAGE, max(1, int(worker.page_size)))
        self.step = self.align // PAGE
        if self.pages % self.step != 0:
            raise ValueError(f"SGLANG_DFLASH_DRAFT_PAGES={self.pages}: pages x {PAGE} must fill whole KV pages of {worker.page_size}")
        if not 0 <= self.scan_layer < len(attns):
            raise ValueError(f"SGLANG_DFLASH_DRAFT_SCAN_LAYER must name one of the draft's {len(attns)} layers")
        self.layer_ids = [a.attn.layer_id for a in attns]
        self.cos_sin = rot.cos_sin_cache
        self.neox = bool(getattr(rot, "is_neox_style", True))
        scan = attns[self.scan_layer]
        self.heads, self.head_dim = scan.num_heads, scan.head_dim
        self.block = int(worker.block_size)
        self.device = worker.device
        self.kv_pool = worker.draft_model_runner.token_to_kv_pool
        self.target_req_to_token = worker.model_runner.req_to_token_pool.req_to_token
        self.draft_req_to_token = worker.draft_model_runner.req_to_token_pool.req_to_token
        k0 = self.kv_pool._get_key_buffer(self.layer_ids[0])
        if k0.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"SGLANG_DFLASH_DRAFT_PAGES re-rotates cached keys; the draft KV cache is {k0.dtype}")
        if k0.dim() != 3:  # [token slots, kv heads, head dim]: no page-major layout
            raise NotImplementedError(f"SGLANG_DFLASH_DRAFT_PAGES needs a token-major draft KV pool, got {type(self.kv_pool).__name__}")
        self.tp = getattr(worker.draft_model_runner, "tp_group", None)
        slots = int(self.target_req_to_token.shape[0])
        n = self.pages * PAGE
        if getattr(worker.model_runner.token_to_kv_pool, "post_capture_active", False):
            raise NotImplementedError("SGLANG_DFLASH_DRAFT_PAGES: a post-capture KV resize would hand the scratch pages back")
        loc = self._reserve(worker.draft_model_runner.token_to_kv_pool_allocator, slots * n, worker.model_runner)
        self.scratch = loc.view(slots, n).to(self.draft_req_to_token.dtype)
        # The scan layer copies its (post-RoPE) queries here inside the draft forward, CUDA graphs included
        rows = slots * self.block
        scan.scan_q = torch.empty((rows, scan.q_size), dtype=torch.bfloat16, device=self.device)
        self.scan_q = scan.scan_q
        self.q_store = torch.zeros((slots, self.block, self.heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.pos_store = torch.zeros((slots, self.block), dtype=torch.int64, device=self.device)
        self.rounds = self.packed_rounds = 0
        logger.info("DFLASH far pages: %d pages of %d from %d tokens, %d back, scan layer %d, window %d, %d scratch slots",
                    self.pages, PAGE, self.pages_from, self.context, self.scan_layer, self.window, slots * n)

    @staticmethod
    def _reserve(alloc, tokens: int, target_runner=None) -> torch.Tensor:
        """Take the pool's top pages out of the allocator for good (its size shrinks with them, so the idle leak check
        stays balanced and a clear() cannot hand them back), and return their token slots. A hybrid sliding-window
        allocator (Inkling's) gives them from its full-attention side, whose ids index the draft pool; that tree's idle
        check reads the full capacity off the target runner after the graphs are captured, so it shrinks there too."""
        sub = getattr(alloc, "full_attn_allocator", None) or alloc
        if not all(hasattr(sub, a) for a in ("num_pages", "free_pages", "size", "page_size")):
            raise NotImplementedError(f"SGLANG_DFLASH_DRAFT_PAGES: cannot reserve scratch slots from {type(alloc).__name__}")
        ps = int(sub.page_size)
        need = -(-tokens // ps)
        if hasattr(sub, "merge_and_sort_free"):
            sub.merge_and_sort_free()
        top = torch.arange(sub.num_pages - need + 1, sub.num_pages + 1, dtype=torch.int64, device=sub.free_pages.device)
        free = torch.isin(sub.free_pages, top)
        if int(free.sum()) != need:
            raise RuntimeError("SGLANG_DFLASH_DRAFT_PAGES: the pool's top pages are already in use")
        sub.free_pages = sub.free_pages[~free]
        sub.num_pages -= need
        sub.size -= need * ps
        if sub is not alloc:
            if not hasattr(alloc, "_size_full") or getattr(target_runner, "full_max_total_num_tokens", None) is None:
                raise NotImplementedError(f"SGLANG_DFLASH_DRAFT_PAGES: cannot rebalance {type(alloc).__name__}")
            alloc._size_full -= need * ps
            target_runner.full_max_total_num_tokens -= need * ps
        return (top[:, None] * ps + torch.arange(ps, device=top.device)).reshape(-1)[:tokens]

    def plan(self, reqs, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor,
             draft_prefix_lens: torch.Tensor) -> List[Tuple[int, int]]:
        """Pick and pack each long request's far pages before the draft forward; shortens draft_prefix_lens (in place)
        to packed + band. Returns (row, packed tokens) for write_scratch_rows."""
        self.rounds += 1
        rows = [i for i, r in enumerate(reqs) if getattr(r, "_dflash_far_q", False)]
        if not rows:
            return []
        ends = prefix_lens.tolist()
        rows = [i for i in rows if ends[i] >= self.pages_from]
        if not rows:
            return []
        idx = req_pool_indices.tolist()
        out = []
        for i in rows:
            end, slot = int(ends[i]), int(idx[i])
            low = max(0, end - self.context)
            first = -(-low // PAGE)
            n = self.pages
            while n and band_start(end, self.window, n, self.align) // PAGE - first < n:  # fewer pages, a shorter band
                n -= self.step
            if not n:
                continue
            start = band_start(end, self.window, n, self.align)
            held = torch.arange(low, end, device=self.device)
            locs = self.target_req_to_token[slot, low:end].to(torch.int64)
            keys = rotate(self.kv_pool._get_key_buffer(self.layer_ids[self.scan_layer])[locs], held, self.cos_sin, self.neox, -1.0)
            q = rotate(self.q_store[slot], self.pos_store[slot], self.cos_sin, self.neox, -1.0)
            mass = page_mass(q, keys)
            if self.tp is not None and self.tp.world_size > 1:  # each rank holds its heads: one pick for all
                mass = self.tp.all_reduce(mass)
            positions = pick_pages(mass, low, first, start // PAGE, n)
            self._pack(slot, positions, start)
            draft_prefix_lens[i] = n * PAGE + end - start
            out.append((i, n * PAGE))
        if out:
            self.packed_rounds += 1
            if self.packed_rounds % 200 == 1:
                logger.info("DFLASH far pages: packed %d of %d draft rounds (this round %d of %d requests)",
                            self.packed_rounds, self.rounds, len(out), len(reqs))
        return out

    def _pack(self, slot: int, positions: torch.Tensor, start: int) -> None:
        """Copy the far pages' K/V into the request's scratch slots, keys re-rotated from their true positions to the n
        positions right before the band's start."""
        n = positions.numel()
        src = self.target_req_to_token[slot, positions].to(torch.int64)
        dst = self.scratch[slot, :n].to(torch.int64)
        # delta >= 0: the i-th of n sorted positions below the band's start is at most its i-th packed position
        delta = start - n + torch.arange(n, device=self.device) - positions
        for layer in self.layer_ids:
            k = self.kv_pool._get_key_buffer(layer)
            v = self.kv_pool._get_value_buffer(layer)
            k[dst] = rotate(k[src], delta, self.cos_sin, self.neox).to(k.dtype)
            v[dst] = v[src]

    def write_scratch_rows(self, req_pool_indices: torch.Tensor, packed: List[Tuple[int, int]]) -> None:
        """After the compact rebuild: point a packed request's first rows at its scratch slots (the rebuild wrote the
        target's slots there)."""
        idx = req_pool_indices.tolist()
        for i, n in packed:
            self.draft_req_to_token[int(idx[i]), :n] = self.scratch[int(idx[i]), :n]

    def store_queries(self, reqs, req_pool_indices: torch.Tensor, positions_2d: torch.Tensor, bs: int) -> None:
        """After the draft forward: keep each request's scan-layer block queries and their positions for its next
        round's pick."""
        q = self.scan_q[: bs * self.block].view(bs, self.block, self.heads, self.head_dim)
        self.q_store[req_pool_indices[:bs].to(torch.int64)] = q
        self.pos_store[req_pool_indices[:bs].to(torch.int64)] = positions_2d[:bs].to(torch.int64)
        for r in reqs[:bs]:
            r._dflash_far_q = True
