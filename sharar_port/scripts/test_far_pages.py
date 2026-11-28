"""CPU checks of the far-page math (sglang/srt/speculative/dflash_far_pages.py, port of sharar PR #336).

Run: PYTHONPATH=<tree> python sharar_port/scripts/test_far_pages.py
"""
import math

import torch

from sglang.srt.speculative.dflash_far_pages import PAGE, DraftFarPages, band_start, page_mass, pick_pages, rotate


def cos_sin(max_pos, rot, theta=10000.0):
    inv = 1.0 / theta ** (torch.arange(0, rot, 2).float() / rot)
    f = torch.arange(max_pos).float()[:, None] * inv[None, :]
    return torch.cat([f.cos(), f.sin()], dim=-1)


def main():
    torch.manual_seed(0)
    ok = True
    cs = cos_sin(70000, 128)
    for neox in (True, False):
        x = torch.randn(50, 8, 128)
        a = torch.randint(0, 30000, (50,))
        b = torch.randint(0, 30000, (50,))
        # rotations compose, and sign -1 undoes one
        two = rotate(rotate(x, a, cs, neox), b, cs, neox)
        one = rotate(x, a + b, cs, neox)
        back = rotate(rotate(x, a, cs, neox), a, cs, neox, -1.0)
        e1, e2 = (two - one).abs().max().item(), (back - x).abs().max().item()
        print(f"rope neox={neox}: compose err {e1:.2e}, undo err {e2:.2e}")
        ok &= e1 < 1e-2 and e2 < 1e-4  # float32 cos/sin at angles of ~1e4 rad: bf16-level rounding
    # the band: page-aligned start, packed + band within W - 1, every older position in a whole page
    W = 2048
    band_ok = True
    for align in (64, 128):  # Flash-Next's KV page, Inkling's
        for end in (10240, 10241, 10300, 32767, 65537):
            for n in ((1, 4, 8) if align == 64 else (2, 4, 8)):
                s = band_start(end, W, n, align)
                fit = n * PAGE + end - s
                band_ok &= s % align == 0 and fit <= W - 1 and fit > W - 1 - align and (n * PAGE) % align == 0
    print(f"band: aligned, packed + band within W - 1 and within a page of it: {band_ok}")
    ok &= band_ok
    # page mass and the pick against a brute-force softmax
    rows, heads, kv, d, low, end, n = 8, 32, 8, 128, 1000, 13000, 8
    q = torch.randn(rows, heads, d)
    keys = torch.randn(end - low, kv, d)
    keys[5000 - low:5064 - low] += 0.6 * q.mean((0, 1))  # a far page the queries like
    mass = page_mass(q, keys)
    ref = torch.zeros(end - low)
    for h in range(heads):
        g = h // (heads // kv)
        ref += torch.softmax(q[:, h] @ keys[:, g].T / math.sqrt(d), -1).sum(0)
    e = (mass - ref).abs().max().item()
    s = band_start(end, W, n)
    first = -(-low // PAGE)
    pos = pick_pages(mass, low, first, s // PAGE, n)
    per_page = {p: ref[p * PAGE - low:(p + 1) * PAGE - low].sum().item() for p in range(first, s // PAGE)}
    want = sorted(sorted(per_page, key=per_page.get, reverse=True)[:n])
    got = sorted(set((pos // PAGE).tolist()))
    print(f"mass err {e:.2e}; picked pages {got} (planted page {5000 // PAGE}); brute force agrees: {got == want}")
    ok &= e < 1e-3 and got == want and 5000 // PAGE in got and len(pos) == n * PAGE and bool((pos[1:] > pos[:-1]).all())
    # packing: re-rotating a key cached at its true position gives the key rotated at its packed position
    raw = torch.randn(n * PAGE, kv, d)
    cached = rotate(raw, pos, cs, True)
    packed_pos = s - n * PAGE + torch.arange(n * PAGE)
    delta = packed_pos - pos
    e = (rotate(cached, delta, cs, True) - rotate(raw, packed_pos, cs, True)).abs().max().item()
    print(f"pack: delta >= 0 {bool((delta >= 0).all())}, re-rotated == rotated at packed positions (err {e:.2e})")
    ok &= bool((delta >= 0).all()) and e < 1e-2
    # scratch reservation: the top pages leave a plain paged allocator, and a hybrid sliding-window one's full side
    # (with the target runner's full capacity, which Inkling's idle leak check reads)
    class Paged:
        def __init__(self, size, ps):
            self.size, self.page_size, self.num_pages = size, ps, size // ps
            self.free_pages = torch.arange(1, self.num_pages + 1)

        def merge_and_sort_free(self):
            pass

    class Hybrid:
        def __init__(self, size, ps):
            self.full_attn_allocator, self._size_full, self.page_size, self.free_pages = Paged(size, ps), size, ps, None

    class Runner:
        full_max_total_num_tokens = 128 * 100

    plain = Paged(64 * 100, 64)
    loc = DraftFarPages._reserve(plain, 1000)
    res_ok = (len(loc) == 1000 and int(loc.min()) == 85 * 64 and plain.num_pages == 84 and plain.size == 84 * 64
              and torch.equal(plain.free_pages, torch.arange(1, 85)))
    hybrid, runner = Hybrid(128 * 100, 128), Runner()
    loc = DraftFarPages._reserve(hybrid, 17 * 8 * PAGE, runner)
    full = hybrid.full_attn_allocator
    res_ok &= (len(loc) == 17 * 8 * PAGE and int(loc.min()) == 33 * 128 and full.num_pages == 32 and full.size == 32 * 128
               and hybrid._size_full == 32 * 128 and runner.full_max_total_num_tokens == 32 * 128)
    busy = Paged(64 * 100, 64)
    busy.free_pages = busy.free_pages[:-1]  # the top page is in use
    try:
        DraftFarPages._reserve(busy, 64)
        res_ok = False
    except RuntimeError:
        pass
    print(f"reserve: top pages out, sizes and full capacity shrink with them, a used top page refused: {res_ok}")
    ok &= res_ok
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
