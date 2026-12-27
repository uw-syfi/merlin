"""Context parallelism for the global (full-attention, NoPE) layers over the attention-DP groups (engine2; DESIGN.md
"Engine v1 data flow", INTERFACES "Attention kernel API").

Layout: `global_cp_over_dp` with cp = attn_dp groups. The CP group of a rank is the cp ranks with the same TP position
in every DP group (`global_cp` = the `attn_dp` mesh: stride attn_tp). A sequence's logical global page j is allocated
from stripe j % cp (`ergo.service.kvcache.GlobalPool`): page id G lives on the ranks of DP group G % cp at local page
G // cp of their global pools. So every rank holds the pages j = g (mod cp) of EVERY sequence, and its valid keys of a
sequence up to position p are the first `attn_cp.n_local(p, g, cp)` slots of its local page list (a prefix).

Per global layer and attention launch (every rank runs the same launches: `NeuronOps.begin` uses maxima over groups):
  decode   q / new k, v of the group's rows -> all-gather over global_cp -> the owner of each new token's page writes
           it (others write the scratch slot) -> partial attention (o unnormalised, m, l) of all cp*B queries over the
           rank's own pages -> all-to-all over global_cp (each group gets the partials of its queries from every
           stripe) -> LSE merge -> o-proj partial -> all-reduce over attn_tp.
  prefill  the same with the chunk rows of the k-th prefill sequence of every group; partials per source group over
           the rank's local keys up to the chunk end with per-query bounds [0, n_local(position)).
Kernels on device: `attn_decode_long.decode_gather_kernel` (+ a 2-program LSE combine) and
`kv_pages.page_gather_kernel` + `attn_prefill_cp.prefill_cp_flat_kernel`; on CPU (tests) torch twins with the same
(o, m, l) convention: m = max of the scaled logits (natural exp), l = sum of exp(s - m), o = sum exp(s - m) v; a row
without keys has l = 0.
"""

from __future__ import annotations

import os

import torch

from .stripes import tokens_upto

PAGE = 128
M_EMPTY = -1.0e4  # running-max floor of a partial without keys (decode_gather's M_INIT)
FLAT_PAGES = int(os.environ.get("ERGO_CP_FLAT_PAGES", "256") or 256)
BLOCK_SP_C = 0
FLAT_DQ = False
# cp_prefill_flat=2: per-chunk all-groups SP regions activate at >= 192 local pages/rank
# (j787: 19k-84k contexts <= ~164 pages regressed, 101k+ >= ~197 pages saved 170-340 ms/SP step).
SPCB_MIN_PAGES = 192
KV8_STORE = "f8"
SPL_MERGE = True
SHARED_S = int(os.environ.get("ERGO_CP_SHARED_S", "0") or 0)
SHARED_LOOP = os.environ.get("ERGO_CP_SHARED_LOOP", "rows")
CP_DYN = True
# Flat CP decode work list (default 1 = on, R=1, verified j621/j623; 0 = decode_gather_dyn; Br=1 keeps dyn).
DYN_FLAT = int(os.environ.get("ERGO_CP_DYN_FLAT", "1") or 0)
# With DYN_FLAT, SHARED_S verify groups' parts too (default 1 = on, verified j624/j637; 0 = decode_gather_dyn S).
DYN_FLAT_SHARED = int(os.environ.get("ERGO_CP_DYN_FLAT_SHARED", "1") or 0)
FLAT_LOG: list = []  # (CPU, ERGO_FLAT_CHECK=1) rel error of each flat call vs kslot math on the same inputs
_KLOG: set = set()


def _log_kernel(kind: str, Br: int, n: int, S: int = 1):
    """Once per (kernel, Br, n, S) on rank 0: log which CP decode kernel a part shape runs."""
    key = (kind, Br, n, S)
    if key in _KLOG:
        return
    _KLOG.add(key)
    try:
        import torch.distributed as dist
        if dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:  # noqa: BLE001
        pass
    print(f"[cp_attn] CP decode part Br {Br} n {n} S {S}: {kind}", flush=True)


_K: dict = {}


def kernels() -> dict:
    """wrap_nki(nki.jit(...)) of the CP attention kernels, built once outside any traced region."""
    if not _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
        from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC
        from merlin.serving.ergo.neuron.ops import kv_pages as KP
        _K["gather"] = wrap_nki(nki.jit(DL.decode_gather_kernel))
        _K["gather_dyn"] = wrap_nki(nki.jit(DL.decode_gather_dyn_kernel))
        _K["gather_flat"] = wrap_nki(nki.jit(DL.decode_gather_flat_kernel))
        _K["flat"] = wrap_nki(nki.jit(PC.prefill_cp_flat_kernel))
        _K["flat_fp8"] = wrap_nki(nki.jit(PC.prefill_cp_flat_fp8_kernel))
        _K["pages"] = wrap_nki(nki.jit(KP.page_gather_kernel))
        _K["pages_dq"] = wrap_nki(nki.jit(KP.page_gather_dq_kernel))
    return _K


def pow2_at_least(n: int, lo: int) -> int:
    b = lo
    while b < n:
        b *= 2
    return b


# ------------------------------------------------------------------------------------------------ host-side indices
def _owner_slot(smap, s, pos: int, g: int, u: int, scratch: int) -> int:
    j = pos // PAGE
    G = s.gpages[j]
    smap.check_page(j, G)
    l = smap.local_on(G, g, u)
    return l * PAGE + pos % PAGE if l is not None else scratch


def _part_count(smap, end: int, g: int, u: int, part: str) -> tuple[int, int]:
    """(pages, keys) of a sequence's positions < end held by rank (g, u) in part "rep" / "spl" (closed form of
    StripeMap.rank_pages + tokens_upto: only the page holding the last position can be partial)."""
    if part == "mrg":  # SPL_MERGE: rank u's parity half of stripe g's replicated pages + its split pages
        nr, kr = _part_count(smap, end, g, u, "rep")
        nu = len(range(u, nr, 2))
        ku = nu * PAGE
        if nr and kr < nr * PAGE and (nr - 1) % 2 == u:  # the sequence's partial last page is this rank's rep page
            ku -= nr * PAGE - kr
        ns_, ks_ = _part_count(smap, end, g, u, "spl")
        return nu + ns_, ku + ks_
    last = (end - 1) // PAGE
    if part == "rep":
        first, stop, step = g, min(last + 1, smap.j0), smap.cp
    else:
        s = g + smap.cp * u
        first = max(smap.j0, 0)
        first += (s - first) % smap.ns
        stop, step = last + 1, smap.ns
    n = len(range(first, stop, step))
    if n == 0:
        return 0, 0
    keys = n * PAGE
    if first + (n - 1) * step == last:
        keys -= PAGE - ((end - 1) % PAGE + 1)
    return n, keys


def _part_keys(smap, ends: list, g: int, u: int, part: str) -> list:
    """[_part_count(smap, e, g, u, part)[1] for e in ends] in closed form over all rows at once (BEGIN_FAST2; Python
    ints, the same values)."""
    import numpy as np
    e = np.asarray(ends, dtype=np.int64)
    if part == "mrg":
        nr, kr = _part_nk(smap, e, g, u, "rep")
        nu = np.maximum(0, (nr - u + 1) // 2)
        ku = nu * PAGE
        own = (nr > 0) & (kr < nr * PAGE) & ((nr - 1) % 2 == u)
        ku = np.where(own, ku - (nr * PAGE - kr), ku)
        ns_, ks_ = _part_nk(smap, e, g, u, "spl")
        return (ku + ks_).tolist()
    return _part_nk(smap, e, g, u, part)[1].tolist()


def _part_nk(smap, e, g: int, u: int, part: str):
    """(pages, keys) arrays of _part_count's 'rep' / 'spl' for the ends e (int64 array)."""
    import numpy as np
    last = (e - 1) // PAGE
    if part == "rep":
        first, stop, step = g, np.minimum(last + 1, smap.j0), smap.cp
    else:
        s_ = g + smap.cp * u
        first = max(smap.j0, 0)
        first += (s_ - first) % smap.ns
        stop, step = last + 1, smap.ns
    n = np.maximum(0, (stop - first + step - 1) // step)
    keys = n * PAGE
    part_last = (n > 0) & (first + (n - 1) * step == last)
    keys = np.where(part_last, keys - (PAGE - ((e - 1) % PAGE + 1)), keys)
    return n, keys


def _part_shape(seqs: list, part: str, smap, Bt: int, device: bool, fixed_pages: int,
                spec: bool = False) -> tuple[int, int, bool]:
    """The part's index shape and kernel, the SAME on every rank of the region (Br rows, n pages per row, dyn): every
    rank runs the same launches, so a rank must never switch graph alone (a mid-serve graph change on one rank hangs
    the region's collectives: j202, nrta status=5 at the first decode reaching page 1). Br = 1 for a lone row, else
    Bt; n = the bucket of the most pages of any rank; dyn iff decode_gather_dyn's cost on the
    slowest rank beats the static kernel's (the same on every rank at (Br, n))."""
    ranks = [(g, u) for g in range(smap.cp) for u in range(smap.sp if part in ("spl", "mrg") else 1)]
    if BEGIN_FAST and fixed_pages and len(seqs) > 1:  # same (Br, n, dyn) without rank x row loop (j964/8ecfea7)
        flat = DYN_FLAT and (not device or CP_DYN)
        Br = Bt if not (spec and not flat) else min(Bt, pow2_at_least(len(seqs), 1))
        top = max(seqs, key=lambda s: s.end)
        n = pow2_at_least(max(1, max(_part_count(smap, top.end, g, u, part)[0] for g, u in ranks)),
                          128 if device else 4)
        assert n <= fixed_pages, f"a row needs {n} pages > cp_fixed_pages {fixed_pages}"
        return Br, fixed_pages, device and CP_DYN
    per = [[_part_count(smap, s.end, g, u, part) for s in seqs] for g, u in ranks]
    real = max(sum(1 for _, k in c if k > 0) for c in per)
    # Br in {1, Bt}: a lone row (C1) attends 1 row; any other step attends all Bt (padding rows l = 0). Intermediate
    # powers of two would be one more decode graph each (j2 uc-c32: warm-up NEFFs exhausted HBM, Allocation Failure)
    Br = 1 if (real <= 1 and len(seqs) <= 1) else Bt
    flat = DYN_FLAT and (not device or (fixed_pages and CP_DYN))  # (the flat work list will take Br > 1 rows)
    if spec and Br > 1 and not flat:  # dspark verify block: its S <= dp pieces, not every padded row. On the flat
        #   work list padding rows add no items, so keep Bt (the warmed shape: shape_key is 1 or Bt, j672 fix).
        Br = min(Bt, pow2_at_least(len(seqs), 1))
    n = pow2_at_least(max(1, max((p for c in per for p, _ in c), default=1)), 128 if device else 4)
    if fixed_pages:  # fixed-shape index (whole-step decode regions: one graph per batch bucket, not per page bucket)
        assert n <= fixed_pages, f"a row needs {n} pages > cp_fixed_pages {fixed_pages}"
        return Br, fixed_pages, device and CP_DYN
    if not device or not CP_DYN:
        return Br, n, False
    from merlin.serving.ergo.neuron.ops.attn_decode_long import decode_gather_cost_ms
    worst_dyn = static = 0.0
    for c in per:
        lens = sorted((k for _, k in c if k > 0), reverse=True)[:Br]
        st, dy = decode_gather_cost_ms(lens + [0] * (Br - len(lens)), n)
        static, worst_dyn = max(static, st), max(worst_dyn, dy)
    return Br, n, worst_dyn < static


def _decode_part(rows: list, locs: list, lens: list, Bt: int, gp: int, device: bool, shape: tuple) -> dict:
    """One attention part (replicated / split pages) of the decode rows: the rows with keys in it (`ridx`, padded to
    Br rows with distinct rows whose results are dropped: l == 0), their local page tables and key counts; shape =
    (Br, n, dyn) from _part_shape (rank-uniform)."""
    Br, n, dyn = shape
    real = [r for r in rows if lens[r] > 0]
    assert len(real) <= Br and all(len(locs[r]) <= n for r in real), (len(real), Br, n)
    if BEGIN_FAST2:
        rs = set(real)  # one set, not one per row
        rest = [r for r in range(Bt) if r not in rs]
    else:
        rest = [r for r in range(Bt) if r not in set(real)]
    sel = (real + rest)[:Br]
    ridx = torch.tensor(sel, dtype=torch.long)
    lens_s = torch.tensor([float(lens[r]) for r in sel])
    locs_s = [locs[r] if lens[r] > 0 else [] for r in sel]
    out = dict(ridx=ridx, lens=lens_s)
    if DYN_FLAT and Br > 1 and (dyn or not device):  # flat work list (Br=1 keeps dyn to split folds across LNC2)
        from merlin.serving.ergo.neuron.ops.attn_decode_long import flat_index
        out.update(flat_index(locs_s, [lens[r] if lens[r] > 0 else 0 for r in sel], Br, n, DYN_FLAT))
        if device:
            _log_kernel(f"flat R{DYN_FLAT}", Br, n)
            return out
    pages = torch.full((Br, n), -1, dtype=torch.int32)
    for r, x in enumerate(locs_s):
        if x:
            pages[r, :len(x)] = torch.tensor(x, dtype=torch.int32)
    if device:
        _log_kernel("dyn" if dyn else "static", Br, n)
        nf = n // PAGE
        out["lensT"] = lens_s.reshape(1, Br).expand(PAGE, Br).contiguous()
        if dyn:  # per-row fold counts on chip (attn: mixed lengths, padded / long C1 rows)
            nf2 = -(-nf // 2) * 2  # even fold rows per row (the LNC2 programs run equal trip counts)
            pr = torch.full((Br, nf2, PAGE), -1, dtype=torch.int32)
            pr[:, :nf] = pages.reshape(Br, nf, PAGE)
            out["pagesR"] = pr.reshape(Br * nf2, PAGE).contiguous()
        else:
            out["pagesT"] = pages.reshape(Br, nf, PAGE).permute(2, 0, 1).reshape(PAGE, Br * nf).contiguous()
    else:
        pg = torch.where(pages < 0, torch.full_like(pages, gp - 1), pages).long()
        out["kslot"] = (pg[:, :, None] * PAGE + torch.arange(PAGE)).reshape(Br, n * PAGE)
    return out


RP_MEMO = True  # decode_index: one rank_pages walk per (page table, last page) per step
BEGIN_FAST = True  # j964 / 8ecfea7: fast host decode index build (device-equal, HBM +0, -7 ms at 32-row verify)
BEGIN_FAST2 = True  # a85b7f4: decode_index / flat_index whole-array host ops (begin -35..-45%, bit-identical)


def decode_index(per_group: list[list], B: int, smap, g: int, u: int, gp: int, device: bool,
                 fixed_pages: int = 0, spec: bool = False, shape_seqs: list | None = None,
                 force_spl: bool | None = None, shared: bool | None = None) -> dict:
    """per_group[g'] = decode SeqRows of DP group g' (<= B each); rows (g', b) -> gathered row g' * B + b. For rank
    (g, u): wslot [cp*B] (the new token's slot if this rank holds its page, else scratch) and the attention parts
    "rep" (replicated pages: this rank's heads) and "spl" (split pages: both pair members' heads; only when some row
    has split pages: a short-context step runs no pair collectives), each a _decode_part dict. Every shape and kernel
    choice is a function of the step's rows only (the same on every rank: _part_shape). dspark ahead verify (k-variants
    of one step, stacked): shape_seqs = the largest variant's rows (one shape for all), force_spl = the split part's
    gate over all variants. shared: None = the SHARED_S read when the step has a verify block; False = never; True =
    also without one (C1's wide steps: one graph whatever the rows are)."""
    Bt = len(per_group) * B
    scratch = (gp - 1) * PAGE
    wslot = torch.full((Bt,), scratch, dtype=torch.long)
    rows, rloc, rlen, sloc, slen = [], [[]] * Bt, [0] * Bt, [[]] * Bt, [0] * Bt
    seqs_all = [s for seqs in per_group for s in seqs]
    memo: dict = {}

    def rank_pages(s):  # a verify block's n + 1 rows share one page table; the split pass below asks again
        if not RP_MEMO:
            return smap.rank_pages(s.gpages, s.end, g, u)
        k = (id(s.gpages), (s.end - 1) // PAGE)
        v = memo.get(k)
        if v is None:
            v = memo[k] = smap.rank_pages(s.gpages, s.end, g, u)
        return v

    fast2 = BEGIN_FAST2 and RP_MEMO
    # the gate must be the same on every rank (the split part carries collectives): any row reaching a split page
    spl_on = smap.sp > 1 and (any((s.end - 1) // PAGE >= smap.j0 for s in seqs_all) if force_spl is None
                              else force_spl)
    spl_merge = spl_on and SPL_MERGE
    if fast2:  # BEGIN_FAST2: wslot in one write, key counts over all rows at once
        ws, ends = [], []
        for gg, seqs in enumerate(per_group):
            for b, s in enumerate(seqs):
                r = gg * B + b
                e = s.end
                rows.append(r)
                ends.append(e)
                ws.append(_owner_slot(smap, s, e - 1, g, u, scratch))
                rj, rl, sj, sl = rank_pages(s)
                rloc[r], sloc[r] = rl, sl
        if rows:
            wslot[torch.tensor(rows, dtype=torch.long)] = torch.tensor(ws, dtype=torch.long)
            if not spl_merge:  # merged part computes its own counts below
                for r, k in zip(rows, _part_keys(smap, ends, g, u, "rep")):
                    rlen[r] = k
                if smap.sp > 1:
                    for r, k in zip(rows, _part_keys(smap, ends, g, u, "spl")):
                        slen[r] = k
    else:
        for gg, seqs in enumerate(per_group):
            for b, s in enumerate(seqs):
                r = gg * B + b
                p = s.end - 1
                rows.append(r)
                wslot[r] = _owner_slot(smap, s, p, g, u, scratch)
                rj, rl, sj, sl = rank_pages(s)
                rloc[r], rlen[r] = rl, _part_count(smap, s.end, g, u, "rep")[1]  # (keys: O(1), == tokens_upto(rj, p))
                sloc[r], slen[r] = sl, (_part_count(smap, s.end, g, u, "spl")[1] if smap.sp > 1 else 0)
    out = dict(wslot=wslot)
    shp = seqs_all if shape_seqs is None else shape_seqs
    # (not for the stacked ahead-verify variants, shape_seqs given: the shared / plain choice would differ per variant)
    runs = _runs(per_group, B, SHARED_S) if SHARED_S > 1 and shape_seqs is None and shared is not False else None
    if runs is not None and not shared and all(len(x) == 1 for x in runs):
        runs = None  # no verify block this step: the plain graphs

    def part(locs, lens, shape):
        if runs is not None and shape[0] > 1 and (shape[2] or not device) and \
                len(runs) <= Bt // SHARED_S + len(per_group) * (SHARED_S - 1):  # (more runs, e.g. many plain rows
            #   next to one verify block (dspark: rids near their budget decode plain): the plain index, not a crash)
            return _decode_part_shared(runs, locs, lens, Bt, gp, device, shape, SHARED_S, len(per_group))
        return _decode_part(rows, locs, lens, Bt, gp, device, shape)

    if spl_on and SPL_MERGE:  # one part (attn): H 8 over the parity half of the rep pages + the split pages
        mloc, mlen = [[]] * Bt, [0] * Bt
        if fast2 and rows:  # each (page table, last page)'s merged list built once, shared by its rows
            mm: dict = {}
            for gg, seqs in enumerate(per_group):
                for b, s in enumerate(seqs):
                    r = gg * B + b
                    k = (id(s.gpages), (s.end - 1) // PAGE)
                    v = mm.get(k)
                    if v is None:
                        rj, rl, sj, sl = rank_pages(s)
                        v = mm[k] = rl[u::2] + sl
                    mloc[r] = v
            for r, k in zip(rows, _part_keys(smap, ends, g, u, "mrg")):
                mlen[r] = k
        else:
            for gg, seqs in enumerate(per_group):
                for b, s in enumerate(seqs):
                    r = gg * B + b
                    rj, rl, sj, sl = rank_pages(s)
                    mloc[r], mlen[r] = rl[u::2] + sl, _part_count(smap, s.end, g, u, "mrg")[1]
        out["spl"] = part(mloc, mlen, _part_shape(shp, "mrg", smap, Bt, device, fixed_pages, spec))
        return out
    if smap.R > 0:
        out["rep"] = part(rloc, rlen, _part_shape(shp, "rep", smap, Bt, device, fixed_pages, spec))
    if spl_on:
        out["spl"] = part(sloc, slen, _part_shape(shp, "spl", smap, Bt, device, fixed_pages, spec))
    return out


def prefill_index(per_group: list, Tq: int, smap, g: int, u: int, gp: int, device: bool,
                  batch_sp: int = 0) -> dict:
    """per_group[g'] = the launch's prefill SeqRows of group g', or None; rows (g', i) -> gathered row g' * Tq + i.
    -> wslot [cp*Tq] (write slots) and `chunks`: [(part, g', pages [C] int32, bmax [Tq] fp32)]: this rank's local keys
    of group g''s sequence up to the chunk end in part "rep" / "spl", C pages per chunk (C = min(power of two >= the
    part's longest list, FLAT_PAGES), >= 4: L multiple of 512; padded with the scratch page); bmax = the row's valid
    keys in the part minus the chunk's first key, clamped to [0, C*128] (0 on padding rows). `spl` = whether any split
    keys exist (the pair collectives run only then). One fixed-shape chunk region per (Tq, C, heads): the NEFF count
    and its DMA rings stay bounded however long the context (j153 / j157)."""
    scratch = (gp - 1) * PAGE
    ng = len(per_group)
    wslot = torch.full((ng * Tq,), scratch, dtype=torch.long)
    parts = {"rep": ([[] for _ in range(ng)], [None] * ng), "spl": ([[] for _ in range(ng)], [None] * ng)}
    for gg, s in enumerate(per_group):
        if s is None:
            continue
        pos = torch.arange(s.start, s.end)
        for i in range(s.n):
            wslot[gg * Tq + i] = _owner_slot(smap, s, s.start + i, g, u, scratch)
        rj, rl, sj, sl = smap.rank_pages(s.gpages, s.end, g, u)
        for name, js, ls in (("rep", rj, rl), ("spl", sj, sl)):
            b = torch.zeros(Tq)
            b[:s.n] = tokens_upto(js, pos)
            parts[name][0][gg], parts[name][1][gg] = ls, b
    # Rank-uniform chunk plan: C and the chunk count per source group come from the LONGEST page list over all
    # ranks (g', u'), not this rank's (a block region traces the chunk loop with its collectives: per-rank counts gave
    # different graphs -> 'replica group signature mismatch', j249's warm-up at a 16-token prompt where 3 of 4
    # stripes hold no page); missing chunks are padding (scratch page, bmax 0: no keys, l = 0).
    span = {"rep": [0] * ng, "spl": [0] * ng}
    for gg, s in enumerate(per_group):
        if s is None:
            continue
        for gx in range(smap.cp):  # (page counts per rank in O(1): _part_count, not the page lists)
            for ux in range(max(1, smap.sp)):
                span["rep"][gg] = max(span["rep"][gg], _part_count(smap, s.end, gx, ux, "rep")[0])
                if smap.sp > 1:
                    span["spl"][gg] = max(span["spl"][gg], _part_count(smap, s.end, gx, ux, "spl")[0])
    chunks = []
    for name, (locs, nl) in parts.items():
        if not any(span[name]):
            continue
        C = min(pow2_at_least(max(span[name]), 4), FLAT_PAGES)
        if BLOCK_SP_C and sum(x is not None for x in per_group) > 1 and len({x.rid for x in per_group if x is not None}) == 1:
            C = BLOCK_SP_C  # (an SP step's pieces: one request over the groups)
        for gg in range(ng):
            x = locs[gg]
            for c in range(-(-span[name][gg] // C)):
                pg = torch.full((C,), gp - 1, dtype=torch.int32)
                part = x[c * C:(c + 1) * C]
                if part:
                    pg[:len(part)] = torch.tensor(part, dtype=torch.int32)
                bm = torch.clamp(nl[gg] - c * C * PAGE, 0, C * PAGE) if nl[gg] is not None else torch.zeros(Tq)
                chunks.append((name, gg, pg, bm))
    spl = smap.sp > 1 and any(s is not None and (s.end - 1) // PAGE >= smap.j0 for s in per_group)  # same on all ranks
    out = dict(wslot=wslot, chunks=chunks, spl=spl, rep=smap.R > 0)
    if batch_sp == 2 and sum(x is not None for x in per_group) > 1 and len({x.rid for x in per_group if x is not None}) == 1:
        spcb = _sp_chunks(parts, span, per_group, Tq, gp, only="rep", exact=True, min_pages=SPCB_MIN_PAGES)
        if spcb:
            out["spcb"] = [(name, [(pg[c], bm[c]) for c in range(pg.shape[0])]) for name, pg, bm in spcb]
    return out


def _sp_chunks(parts, span, per_group, Tq: int, gp: int, only: str | None = None, exact: bool = False,
               min_pages: int = 0) -> list:
    """Build per-chunk all-groups key plans for an SP prefill step (cp_prefill_flat=2).

    Because every DP group processes a contiguous piece of the same sequence, the groups' local page
    lists are prefixes of the longest list. For `only="rep"` at full chunk size `FLAT_PAGES` and
    span >= `min_pages`, returns `[(part, pages [NC, C] int32, bmax [NC, ng*Tq] fp32)]`."""
    ng = len(per_group)
    out = []
    for name, (locs, nl) in parts.items():
        if not any(span[name]) or (only is not None and name != only):
            continue
        C = min(pow2_at_least(max(span[name]), 4), FLAT_PAGES)
        if BLOCK_SP_C:
            C = BLOCK_SP_C
        if only is not None and (C != FLAT_PAGES or max(span[name]) < min_pages):
            continue
        NC = -(-max(span[name]) // C) if exact else pow2_at_least(-(-max(span[name]) // C), 1)
        x = max(locs, key=len)
        pg = torch.full((NC, C), gp - 1, dtype=torch.int32)
        bm = torch.zeros(NC, ng * Tq)
        for c in range(NC):
            part = x[c * C:(c + 1) * C]
            if part:
                pg[c, :len(part)] = torch.tensor(part, dtype=torch.int32)
            for gg in range(ng):
                if nl[gg] is not None:
                    bm[c, gg * Tq:(gg + 1) * Tq] = torch.clamp(nl[gg] - c * C * PAGE, 0, C * PAGE)
        out.append((name, pg, bm))
    return out


# ------------------------------------------------------------------------------------------------ partials
def _twin_partial(q, K, V, valid):
    """q [N, h, D] (scaled), K / V [N, S, D] fp32, valid [N, S] bool -> o [N, h, D], m [N, h], l [N, h]."""
    s = torch.einsum("nhd,nsd->nhs", q.float(), K)
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    m = s.max(-1).values
    has = valid.any(-1)[:, None].expand_as(m)
    m = torch.where(has, m, torch.full_like(m, M_EMPTY))
    p = torch.exp(s - m[..., None]) * valid[:, None, :].float()
    return torch.einsum("nhs,nsd->nhd", p, V), m, p.sum(-1)


def lse_combine(o, m, l, dim: int = 0):
    """Combine partials along `dim` keeping the statistics: -> (o, m, l) (unnormalised). Rows with l == 0 drop out."""
    ok = l > 0
    mm = torch.where(ok, m, torch.full_like(m, -1.0e30))
    M = mm.max(dim, keepdim=True).values
    w = torch.exp(mm - M) * ok.float()
    wo = torch.where(w[..., None] > 0, w[..., None] * o.float(), torch.zeros_like(o, dtype=torch.float32))
    return wo.sum(dim), M.squeeze(dim), (w * l).sum(dim)


def lse_merge(o, m, l, dim: int = 0):
    """Normalised merge of partials along `dim` (rows without any key -> 0)."""
    O, _, L = lse_combine(o, m, l, dim)
    return O / torch.where(L > 0, L, torch.ones_like(L))[..., None]


def _f32(t, sc):
    """Pool rows -> fp32: FP8 pools hold E4M3 bytes (sc given; float8_e4m3fn or uint8 storage), else bf16 / fp32."""
    if sc is not None:
        return t.view(torch.float8_e4m3fn).float()
    return t.float()


def _pv(P_):
    """A pool [slots, 1, D] as kernel pages [slots / PAGE, PAGE, D]."""
    return P_.view(-1, PAGE, P_.shape[-1])


def _put8(P_, slot, x8):
    """FP8 rows x8 (float8_e4m3fn) into an FP8 pool at `slot`: an fp8 pool on device takes them as they are (KV8_STORE
    "f8", j393); a uint8 pool, or any pool on CPU (torch has no CPU fp8 index_copy), through uint8 views."""
    if P_.dtype == x8.dtype and P_.device.type != "cpu":
        P_.index_copy_(0, slot, x8)
    else:
        P_.view(torch.uint8).index_copy_(0, slot, x8.view(torch.uint8))


def _runs(per_group: list, B: int, S: int) -> list:
    """Gathered-row runs of the step (SHARED_S): rows of one rid at consecutive positions (a verify block's pieces),
    at most S per run, in row order; every other row is a run of one. Rank-independent (rows only). A piece joins its
    rid's open run when it starts where the run ends — covering both batched verify (adjacent rows of one group) and
    C1 verify (one piece per DP group, avoiding 4x redundant KV reads at long context, j773)."""
    out, open_ = [], {}  # open_[rid] = (run index, position after its last piece)
    for gg, seqs in enumerate(per_group):
        for b, sq in enumerate(seqs):
            r = gg * B + b
            j, end = open_.get(sq.rid, (None, None))
            if j is not None and sq.start == end and len(out[j]) < S:
                out[j].append(r)
            else:
                j = len(out)
                out.append([r])
            open_[sq.rid] = (j, sq.start + sq.n)
    return out


def _decode_part_shared(runs: list, locs: list, lens: list, Bt: int, gp: int, device: bool, shape: tuple,
                        S: int, ng: int) -> dict:
    """As _decode_part, rows grouped (SHARED_S): G groups of S kernel rows, G = Bt / S when the runs fit, else
    Bt / S + ng (S - 1) (room for every DP group's full blocks plus up to S - 1 plain rows each; a step with more runs,
    e.g. many plain rows next to one block, takes the plain index: decode_index; two buckets, rank-uniform: runs come
    from rows; j422: 12 padded groups cost ~0.4 ms per layer); group j = runs[j] then padding rows (0 keys), over its run's longest row's local pages. ridx = query rows
    (padding: row 0), rdst = scatter rows (padding: Bt + j, distinct, dropped). Device tensors as _decode_part's dyn
    part, pagesR per GROUP [G * nf2, 128], plus `sgrp` (a [S] tensor: its shape carries the group size into the
    region) and, for G = Bt / S with SHARED_LOOP "merged", `sloop` (decode_gather_dyn loop="merged")."""
    _, n, dyn = shape
    G = Bt // S if len(runs) <= Bt // S else Bt // S + ng * (S - 1)
    assert len(runs) <= G, (len(runs), G)
    sel, dst, lens_s = [], [], []
    fast = BEGIN_FAST and device and DYN_FLAT and DYN_FLAT_SHARED and dyn  # device flat path: skip [G, n] pages tensor
    pages = None if fast else torch.full((G, n), -1, dtype=torch.int32)
    glead = []  # each group's lead page list (BEGIN_FAST builds flat work list directly from it)
    for j, run in enumerate(runs + [[]] * (G - len(runs))):
        glead.append([])
        if run:
            lead = max(run, key=lambda r: (lens[r], r))
            if lens[lead] > 0:
                assert len(locs[lead]) <= n, (len(locs[lead]), n)
                glead[j] = locs[lead]
                if pages is not None:
                    pages[j, :len(locs[lead])] = torch.tensor(locs[lead], dtype=torch.int32)
        for i in range(S):
            real = i < len(run)
            sel.append(run[i] if real else 0)
            dst.append(run[i] if real else Bt + len(dst))
            lens_s.append(float(lens[run[i]]) if real else 0.0)
    Br = G * S
    out = dict(ridx=torch.tensor(sel, dtype=torch.long), rdst=torch.tensor(dst, dtype=torch.long),
               lens=torch.tensor(lens_s))
    if DYN_FLAT and DYN_FLAT_SHARED and (dyn or not device):  # flat work list over SHARED_S verify groups
        from merlin.serving.ergo.neuron.ops.attn_decode_long import flat_index
        glocs = ((glead if BEGIN_FAST2 else [[int(x) for x in gl] for gl in glead]) if fast else
                 [[int(x) for x in pages[j].tolist() if x >= 0] for j in range(G)])
        out.update(flat_index(glocs, lens_s, Br, n, 1, S=S))
        if device:
            _log_kernel("flat-shared", Br, n, S)
            return out
    if device:
        nf = n // PAGE
        nf2 = -(-nf // 2) * 2
        out["lensT"] = out["lens"].reshape(1, Br).expand(PAGE, Br).contiguous()
        pr = torch.full((G, nf2, PAGE), -1, dtype=torch.int32)
        pr[:, :nf] = pages.reshape(G, nf, PAGE)
        out["pagesR"] = pr.reshape(G * nf2, PAGE).contiguous()
        out["sgrp"] = torch.zeros(S, dtype=torch.int32)
        if SHARED_LOOP == "merged" and G == Bt // S:
            out["sloop"] = torch.zeros(1, dtype=torch.int32)
    else:
        pg = torch.where(pages < 0, torch.full_like(pages, gp - 1), pages).long().repeat_interleave(S, 0)
        out["kslot"] = (pg[:, :, None] * PAGE + torch.arange(PAGE)).reshape(Br, n * PAGE)
    return out


def decode_partial(q, Kp, Vp, ix: dict, impl: str, sc=None):
    """q [Bt, h, D] scaled; pools [slots, 1, D] (bf16, or FP8 with sc = (Ks, Vs) per-slot fp32 scales) -> (o [Bt, h, D]
    fp32, m, l [Bt, h])."""
    Bt, h, D = q.shape
    if "pagesI" in ix and (impl != "torch" or "kslot" not in ix or os.environ.get("ERGO_FLAT_CHECK") == "1"):
        return _flat_partial(q, Kp, Vp, ix, impl, sc)
    if impl == "torch":
        S = ix["kslot"].shape[1]
        sl = ix["kslot"].reshape(-1)
        K = _f32(Kp.index_select(0, sl), sc).view(Bt, S, D)
        V = _f32(Vp.index_select(0, sl), sc).view(Bt, S, D)
        if sc is not None:
            K = K * sc[0].index_select(0, sl).view(Bt, S, 1)
            V = V * sc[1].index_select(0, sl).view(Bt, S, 1)
        valid = torch.arange(S, device=q.device)[None, :] < ix["lens"][:, None]
        return _twin_partial(q, K, V, valid)
    k = kernels()
    qT = q.reshape(Bt * h, D).t().contiguous().to(torch.bfloat16)
    extra = {} if sc is None else dict(Ks=sc[0].view(-1, PAGE), Vs=sc[1].view(-1, PAGE))  # FP8 pages (attn)
    if "pagesR" in ix:  # decode_gather_dyn (attn_decode_long.prefer_dyn picked it for this batch)
        if "sgrp" in ix:  # SHARED_S: groups of S rows read their pages once per fold
            S_ = ix["sgrp"].shape[0]
            extra.update(S=S_, TOK=512 // (S_ * h), loop="merged" if "sloop" in ix else "rows")
        o, m, l = k["gather_dyn"][2](qT=qT, K=_pv(Kp), V=_pv(Vp), pagesR=ix["pagesR"],
                                     lens=ix["lensT"], **extra)
    else:
        o, m, l = k["gather"][2](qT=qT, K=_pv(Kp), V=_pv(Vp), pagesT=ix["pagesT"],
                                 lens=ix["lensT"], **extra)
    npg = o.shape[0]
    return lse_combine(o.float().view(npg, Bt, h, D), m.view(npg, Bt, h), l.view(npg, Bt, h), 0)


FLAT_BANKS = int(os.environ.get("ERGO_CP_FLAT_BANKS", "1") or 1)  # flat kernel scores over 2 PSUM banks (SHARED_S 6/7 at TOK=32)


def flat_tok(R: int, Sg: int, h: int, banks: int | None = None) -> int:
    """Power-of-2 TOK for decode_gather_flat_kernel (divisor of PAGE, multiple of TRB=8; S=6/7 -> 16 at 1 bank, 32 at 2)."""
    b = FLAT_BANKS if banks is None else banks
    t = min(64 * b, 512 * b // (R * Sg * h), 64 if b == 1 else PAGE // 2)
    return 1 << (t.bit_length() - 1)


def _flat_partial(q, Kp, Vp, ix: dict, impl: str, sc=None):
    """decode_partial through decode_gather_flat_kernel (per-row [o | m | l], empty rows masked by flat_finish)."""
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    Br, h, D = q.shape
    R = ix["rowsI"].shape[1]
    Sg = ix["lensI"].shape[1] // R
    TOK = flat_tok(R, Sg, h)
    qR = torch.cat([q, q[:1].expand(Sg, h, D) * 0], 0).transpose(1, 2).contiguous().to(torch.bfloat16)
    K3, V3 = _pv(Kp), _pv(Vp)
    extra = {} if sc is None else dict(Ks=sc[0].view(-1, PAGE), Vs=sc[1].view(-1, PAGE))
    args = dict(qR=qR, pagesI=ix["pagesI"], lensI=ix["lensI"], rowsI=ix["rowsI"], firstI=ix["firstI"],
                storeI=ix["storeI"], trips=ix["trips"])
    if q.device.type != "cpu":
        out = kernels()["gather_flat"][2](K=K3, V=V3, TOK=TOK, **args, **extra,
                                          **(dict(banks=FLAT_BANKS) if FLAT_BANKS > 1 else {}))
    else:
        if sc is not None:
            K3, V3 = K3.view(torch.float8_e4m3fn), V3.view(torch.float8_e4m3fn)
        if os.environ.get("ERGO_FLAT_SIM") == "1":
            import nki
            import numpy as np

            from merlin.serving.ergo.neuron.ops.attn_decode import to_numpy
            out = torch.from_numpy(np.asarray(nki.simulate(nki.jit(DL.decode_gather_flat_kernel))[2](
                **to_numpy(dict(K=K3, V=V3, **args, **extra)), TOK=TOK,
                **(dict(banks=FLAT_BANKS) if FLAT_BANKS > 1 else {})), dtype=np.float32))
        else:
            out = DL.flat_ref(K=K3, V=V3, **args, **extra)
    res = DL.flat_finish(out, ix["has"])
    if q.device.type == "cpu" and os.environ.get("ERGO_FLAT_CHECK") == "1" and "kslot" in ix:
        ref = decode_partial(q, Kp, Vp, {k: v for k, v in ix.items() if k != "pagesI"}, "torch", sc)
        a = res[0] / res[2].clamp_min(1e-30)[..., None]
        b = ref[0] / ref[2].clamp_min(1e-30)[..., None]
        FLAT_LOG.append(float((a - b).norm() / b.norm().clamp_min(1e-30)))
        if os.environ.get("ERGO_FLAT_LOG"):
            with open(f"{os.environ['ERGO_FLAT_LOG']}.{os.getpid()}", "a") as fh:
                fh.write(f"{FLAT_LOG[-1]:.6f} {tuple(q.shape)} {int(ix['trips'][0, 0])}\n")
    return res


def _use_flat_fp8_fused(q, pages, impl: str, sc) -> bool:
    Tq, _, D = q.shape
    C = pages.shape[0]
    return impl != "torch" and sc is not None and FLAT_DQ and D == PAGE and Tq % PAGE == 0 and C % 4 == 0


def _flat_fp8_partials(q, Kp, Vp, pages, bmax, sc):
    """Run fused FP8 paged gather + dequant + CP prefill attention -> (o [N, h, Tq, D] bf16, m, l [N, h, Tq] fp32)."""
    Tq, h, D = q.shape
    C = pages.shape[0]
    G = Tq // PAGE
    qs = q.permute(1, 0, 2).contiguous().to(torch.bfloat16)
    o, nm, ss = kernels()["flat_fp8"][2](
        q=qs,
        K_pool=_pv(Kp),
        V_pool=_pv(Vp),
        K_scales=sc[0].view(-1, PAGE),
        V_scales=sc[1].view(-1, PAGE),
        pages=pages.reshape(C, 1),
        bound_max=bmax.reshape(Tq, 1).contiguous(),
    )
    N = o.shape[0]
    m = (-nm.float()).reshape(N, PAGE, h, G).permute(0, 2, 3, 1).reshape(N, h, Tq)
    l = ss.float().reshape(N, PAGE, h, G).permute(0, 2, 3, 1).reshape(N, h, Tq)
    return o, m, l


def chunk_partial(q, Kp, Vp, pages, bmax, impl: str, sc=None):
    """q [Tq, h, D] scaled; pages [C] local page ids; bmax [Tq] valid keys of the chunk per row -> (o [Tq, h, D],
    m, l [Tq, h])."""
    Tq, h, D = q.shape
    C = pages.shape[0]
    L = C * PAGE
    if impl == "torch":
        sl = (pages.long()[:, None] * PAGE + torch.arange(PAGE, device=q.device)).reshape(-1)
        K = _f32(Kp.index_select(0, sl), sc).view(1, L, D)
        V = _f32(Vp.index_select(0, sl), sc).view(1, L, D)
        if sc is not None:
            K = K * sc[0].index_select(0, sl).view(1, L, 1)
            V = V * sc[1].index_select(0, sl).view(1, L, 1)
        K, V = K.expand(Tq, L, D), V.expand(Tq, L, D)
        valid = torch.arange(L, device=q.device)[None, :] < bmax[:, None]
        return _twin_partial(q, K, V, valid)
    if _use_flat_fp8_fused(q, pages, impl, sc):
        o, m, l = _flat_fp8_partials(q, Kp, Vp, pages, bmax, sc)
        oc, mc, lc = lse_combine(o, m, l, 0)
        return oc.permute(1, 0, 2), mc.t(), lc.t()
    k = kernels()
    pg = pages.reshape(C, 1)
    if sc is not None and FLAT_DQ:  # attn: FP8 pages + per-token scales gathered and dequantized in-kernel (bf16)
        kf = k["pages_dq"][2](pool=_pv(Kp), scales=sc[0].view(-1, PAGE), ids=pg).reshape(1, L, D)
        vf = k["pages_dq"][2](pool=_pv(Vp), scales=sc[1].view(-1, PAGE), ids=pg).reshape(1, L, D)
        sc = None
    else:
        kf = k["pages"][2](_pv(Kp), pg).reshape(1, L, D)
        vf = k["pages"][2](_pv(Vp), pg).reshape(1, L, D)
    if sc is not None:  # FP8 pages: dequantize the gathered chunk to bf16 here (the flat kernel stays bf16)
        ks = sc[0].view(-1, PAGE).index_select(0, pages.long()).reshape(1, L, 1)
        vs = sc[1].view(-1, PAGE).index_select(0, pages.long()).reshape(1, L, 1)
        kf = (_f32(kf, sc) * ks).to(torch.bfloat16)
        vf = (_f32(vf, sc) * vs).to(torch.bfloat16)
    qs = q.permute(1, 0, 2).contiguous().to(torch.bfloat16)  # [h, Tq, D]
    bm = bmax.reshape(1, Tq, 1).expand(h, Tq, 1).contiguous()
    o, nm, ss = k["flat"][2](qs, kf, vf, torch.zeros_like(bm), bm)
    m = (-nm.float()).permute(0, 2, 1).reshape(h, -1)[:, :Tq].t()
    l = ss.float().permute(0, 2, 1).reshape(h, -1)[:, :Tq].t()
    return o.float().permute(1, 0, 2), m, l


# ------------------------------------------------------------------------------------------------ region bodies
def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _qkv(x, rows, w_norm, wqkv, q_norm, k_norm, tq, D, eps, mm):
    h = _rms(x.index_select(0, rows), w_norm, eps).to(mm)
    qkv = (h @ wqkv.T).float()
    n = h.shape[0]
    q = _rms(qkv[:, :tq * D].view(n, tq, D), q_norm, eps)
    k = _rms(qkv[:, tq * D:(tq + 1) * D].view(n, 1, D), k_norm, eps)
    v = qkv[:, (tq + 1) * D:(tq + 2) * D].view(n, 1, D)
    return q, k, v


def _exchange(o, m, l, cp: int, n: int, a2a):
    """o [cp*n, h, D], m / l [cp*n, h] (block g = partials of group g's queries) -> all-to-all over global_cp ->
    [cp (source rank), n, h, D + 2] = this rank's group's partials from every CP rank."""
    h, D = o.shape[1], o.shape[2]
    pack = torch.cat([o.float(), m.float()[..., None], l.float()[..., None]], -1).reshape(cp * n, h * (D + 2))
    return a2a(pack.contiguous(), "global_cp").view(cp, n, h, D + 2)


def _pair_mine(recv, ag, hsel):
    """Split partials [cp, n, 2 tq, D+2] (both pair members' heads over this rank's stripes) -> all-gather over the
    pair -> this rank's heads over all 2 x cp split stripes: [2 cp, n, tq, D+2]."""
    cp, n, h, D2 = recv.shape
    both = ag(recv.contiguous(), "kv_split").view(2, cp, n, h, D2)
    return both.index_select(3, hsel).reshape(2 * cp, n, hsel.shape[0], D2)


def _exchange_split(parts, cp: int, n: int, a2a, ag, hsel):
    """attn (QKV1 on split steps): the replicated part's partials (tq heads; absent when no pages are replicated) and
    the split part's (2 tq heads), each (o [cp*n, h, D], m, l [cp*n, h]), in ONE all-to-all over global_cp (heads
    concatenated), then ONE pair all-gather of the whole received tensor (it reads all of the all-to-all's output
    before any later collective) -> the _merge sources: rep = this rank's [cp, n, tq, D+2] (its own half of the
    gather), spl = this rank's heads over all 2 cp split stripes [2 cp, n, tq, D+2] (as _pair_mine)."""
    recv = _exchange(torch.cat([p_[0] for p_ in parts], 1), torch.cat([p_[1] for p_ in parts], 1),
                     torch.cat([p_[2] for p_ in parts], 1), cp, n, a2a)
    H, D2 = recv.shape[2], recv.shape[3]
    tq = hsel.shape[0]
    both = ag(recv.contiguous(), "kv_split").view(2, cp, n, H, D2)
    srcs = []
    if len(parts) == 2:  # this rank's own replicated partials: its pair index u = hsel[0] // tq (a tensor: rank-uniform)
        u = torch.div(hsel[:1], tq, rounding_mode="floor")
        srcs.append(both[:, :, :, :tq].index_select(0, u).reshape(cp, n, tq, D2))
    srcs.append(both[:, :, :, H - 2 * tq:].index_select(3, hsel).reshape(2 * cp, n, tq, D2))
    return srcs


def _merge(srcs):
    r = torch.cat(srcs, 0)
    D = r.shape[-1] - 2
    return lse_merge(r[..., :D], r[..., D], r[..., D + 1], 0)


def _scatter(o, m, l, ridx, Bt):
    o = torch.zeros(Bt, o.shape[1], o.shape[2], device=o.device).index_copy(0, ridx, o)
    m = torch.full((Bt, m.shape[1]), M_EMPTY, device=m.device).index_copy(0, ridx, m)
    l = torch.zeros(Bt, l.shape[1], device=l.device).index_copy(0, ridx, l)
    return o, m, l


def _part_partial(q, Kp, Vp, P_, impl, sc, Bt: int):
    """One decode part's partials scattered to the Bt gathered rows: queries ridx -> kernel rows -> rows ridx (a shared
    part, SHARED_S: padding kernel rows take query row 0 and land past Bt via rdst, then dropped)."""
    res = decode_partial(q.index_select(0, P_["ridx"]), Kp, Vp, P_, impl, sc)
    if "rdst" in P_:
        o, m, l = _scatter(*res, P_["rdst"], Bt + P_["rdst"].shape[0])
        return o[:Bt], m[:Bt], l[:Bt]
    return _scatter(*res, P_["ridx"], Bt)


def _pair_heads(q, ag):
    """q [n, tq, D] of this rank -> [n, 2 tq, D]: the queries of both pair members (rank order), which share the KV
    head whose split pages the pair holds."""
    n, tq, D = q.shape
    return ag(q.contiguous(), "kv_split").view(2, n, tq, D).permute(1, 0, 2, 3).reshape(n, 2 * tq, D)


def _qkv1_split(q, k, v, scale, Kp, Vp, wslot, sc, mm, ag, hsel):
    """attn (QKV1 on split steps): one global_cp all-gather of [q | k | v] (fp32 for FP8 pools, else the pool dtype),
    k / v written at once, then the pair all-gather of the gathered queries -> (qa [cp*n, tq, D], qa8 [cp*n, 2 tq, D])
    = _gather_q's (global_cp groups hold the same pair position u, kv_split pairs are rank-ordered: the same rows and
    head order) in 2 collectives instead of 4 (pair q, global q, k, v). qa is read from the pair all-gather's output
    (this rank's heads, as _gather_q), not from g_: no collective output is read after a later collective."""
    n_ = q.shape[0]
    wdt = torch.float32 if sc is not None else Kp.dtype
    qf = (q * scale).to(wdt).reshape(n_, -1)
    g_ = ag(torch.cat([qf, k.to(wdt).reshape(n_, -1), v.to(wdt).reshape(n_, -1)], dim=1).contiguous(), "global_cp")
    a_, b_ = qf.shape[1], qf.shape[1] + k[0].numel()
    kg, vg = g_[:, a_:b_].reshape(-1, *k.shape[1:]), g_[:, b_:].reshape(-1, *v.shape[1:])
    if sc is None:
        Kp.index_copy_(0, wslot, kg)
        Vp.index_copy_(0, wslot, vg)
    else:
        from .kvquant import quantize
        k8, ks = quantize(kg)
        v8, vs = quantize(vg)
        _put8(Kp, wslot, k8)
        _put8(Vp, wslot, v8)
        sc[0].index_copy_(0, wslot, ks.reshape(-1))
        sc[1].index_copy_(0, wslot, vs.reshape(-1))
    qa8 = _pair_heads(g_[:, :a_].to(Kp.dtype if sc is None else mm).reshape(-1, *q.shape[1:]), ag)
    return qa8.index_select(1, hsel), qa8


def _write_kv(k, v, Kp, Vp, wslot, ag, sc=None):
    """The step's new K / V rows (all-gathered over global_cp) into this rank's pools at `wslot` (owner slots or
    scratch): bf16 as is; FP8 pools (sc = (Ks, Vs)) quantized per token (kvquant.quantize) with their scales."""
    if sc is None:
        Kp.index_copy_(0, wslot, ag(k.to(Kp.dtype).contiguous(), "global_cp"))
        Vp.index_copy_(0, wslot, ag(v.to(Vp.dtype).contiguous(), "global_cp"))
        return
    from .kvquant import quantize
    # each collective's output consumed (quantized + written) before the next collective (j364: K's all-gather read
    # after V's was issued -> the multi-row bug's signature; FP8 decode / prefill wrong on device)
    k8, ks = quantize(ag(k.float().contiguous(), "global_cp"))
    _put8(Kp, wslot, k8)
    sc[0].index_copy_(0, wslot, ks.reshape(-1))
    v8, vs = quantize(ag(v.float().contiguous(), "global_cp"))
    _put8(Vp, wslot, v8)
    sc[1].index_copy_(0, wslot, vs.reshape(-1))


def _gather_q(q, scale, dtype, spl: bool, hsel, ag):
    """-> (qa_own [cp*n, tq, D], qa8 [cp*n, 2 tq, D] or None): the CP group's queries for the replicated part (this
    rank's heads) and, when split pages exist, for the split part (both pair members' heads)."""
    q = (q * scale).to(dtype)
    if not spl:
        return ag(q.contiguous(), "global_cp"), None
    qa8 = ag(_pair_heads(q, ag).contiguous(), "global_cp")
    return qa8.index_select(1, hsel), qa8


def cp_decode_body(x, rows, orows, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp, a_out, ix, *, B: int, tq: int, D: int,
                   cp: int, eps: float, scale: float, impl: str, mm, ar, ag, a2a, sp: int = 1, sc=None):
    """One global layer, the step's decode rows (B per group, padded): see the module docstring. ix["rep"] / ix["spl"]
    select the parts (stripes.StripeMap); a part attends only its rows with keys (`ridx`)."""
    q, k, v = _qkv(x, rows, w_norm, wqkv, q_norm, k_norm, tq, D, eps, mm)
    spl = "spl" in ix
    if not spl and sc is not None:  # FP8 pools: one fp32 all-gather of [q | k | v], consumed at once
        from .kvquant import quantize
        n_ = q.shape[0]
        qf = (q * scale).float().reshape(n_, -1)
        g_ = ag(torch.cat([qf, k.float().reshape(n_, -1), v.float().reshape(n_, -1)], dim=1).contiguous(),
                "global_cp")
        a_, b_ = qf.shape[1], qf.shape[1] + k[0].numel()
        qa, qa8 = g_[:, :a_].to(mm).reshape(-1, *q.shape[1:]), None
        k8, ks = quantize(g_[:, a_:b_].reshape(-1, *k.shape[1:]))
        v8, vs = quantize(g_[:, b_:].reshape(-1, *v.shape[1:]))
        _put8(Kp, ix["wslot"], k8)
        _put8(Vp, ix["wslot"], v8)
        sc[0].index_copy_(0, ix["wslot"], ks.reshape(-1))
        sc[1].index_copy_(0, ix["wslot"], vs.reshape(-1))
    elif not spl:  # BF16 pools: one all-gather of [q | k | v]
        n_ = q.shape[0]
        qf = (q * scale).to(Kp.dtype).reshape(n_, -1)
        kf, vf = k.to(Kp.dtype).reshape(n_, -1), v.to(Kp.dtype).reshape(n_, -1)
        g_ = ag(torch.cat([qf, kf, vf], dim=1).contiguous(), "global_cp")
        a_, b_ = qf.shape[1], qf.shape[1] + kf.shape[1]
        qa, qa8 = g_[:, :a_].reshape(-1, *q.shape[1:]), None
        Kp.index_copy_(0, ix["wslot"], g_[:, a_:b_].reshape(-1, *k.shape[1:]))
        Vp.index_copy_(0, ix["wslot"], g_[:, b_:].reshape(-1, *v.shape[1:]))
    else:  # split steps: 2 collectives for q / k / v
        qa, qa8 = _qkv1_split(q, k, v, scale, Kp, Vp, ix["wslot"], sc, mm, ag, ix["hsel"])
    Bt = qa.shape[0]
    srcs = []
    if spl:
        parts = []
        for name, qq in (("rep", qa), ("spl", qa8)):
            if name in ix:
                parts.append(_part_partial(qq, Kp, Vp, ix[name], impl, sc, Bt))
        srcs = _exchange_split(parts, cp, B, a2a, ag, ix["hsel"])
    elif "rep" in ix:
        o, m, l = _part_partial(qa, Kp, Vp, ix["rep"], impl, sc, Bt)
        srcs.append(_exchange(o, m, l, cp, B, a2a))
    att = _merge(srcs)
    part = (att.reshape(B, tq * D).to(mm) @ wo_T).float()
    a_out.index_copy_(0, orows, ar(part, "attn_tp"))
    return a_out


def cp_pre_qkv_body(x, rows, w_norm, wqkv, q_norm, k_norm, Kp, Vp, wslot, hsel=None, *, Tq: int, tq: int, D: int,
                    cp: int, eps: float, scale: float, mm, ag, spl: bool = False, sc=None):
    """Prefill, part 1 (region): QKV of the group's chunk rows, Q / K / V all-gathered over global_cp (Q also over the
    pair when split keys exist), the owners write the chunk's K / V. -> qa [cp, Tq, tq or 2 tq, D] (scaled)."""
    q, k, v = _qkv(x, rows, w_norm, wqkv, q_norm, k_norm, tq, D, eps, mm)
    qa, qa8 = _gather_q(q, scale, Kp.dtype if sc is None else mm, spl, hsel, ag)
    _write_kv(k, v, Kp, Vp, wslot, ag, sc)
    q_ = qa8 if spl else qa
    return q_.view(cp, Tq, q_.shape[1], D)


def cp_pre_chunk_body(qa, gi, hs, Kp, Vp, pages, bmax, O, M, L, sc=None, *, impl: str):
    """Prefill, part 2 (region, no collectives: ranks may run different counts): group gi's queries (heads hs) over
    one chunk of this rank's local keys, LSE-combined into the running (O, M, L) of that group and part."""
    q = qa.index_select(0, gi)[0].index_select(1, hs)
    if _use_flat_fp8_fused(q, pages, impl, sc):
        # Fuse the kernel's N section/program partials directly with running (O, M, L) in one lse_combine pass
        o, m, l = _flat_fp8_partials(q, Kp, Vp, pages, bmax, sc)
        oc, mc, lc = lse_combine(
            torch.cat([O.permute(1, 0, 2).unsqueeze(0), o.float()], 0),
            torch.cat([M.t().unsqueeze(0), m], 0),
            torch.cat([L.t().unsqueeze(0), l], 0),
            0,
        )
        return oc.permute(1, 0, 2), mc.t(), lc.t()
    o, m, l = chunk_partial(q, Kp, Vp, pages, bmax, impl, sc)
    return lse_combine(torch.stack([O, o]), torch.stack([M, m]), torch.stack([L, l]), 0)


def _lse_into(O, M, L, o, m, l):
    """In-place two-term LSE combine into persistent `(O, M, L)`, returning a fresh [1] wait target."""
    okA, okB = L > 0, l > 0
    mA = torch.where(okA, M, torch.full_like(M, -1.0e30))
    mB = torch.where(okB, m, torch.full_like(m, -1.0e30))
    Mx = torch.maximum(mA, mB)
    wA = torch.exp(mA - Mx) * okA.float()
    wB = torch.exp(mB - Mx) * okB.float()
    On = (torch.where(wA[..., None] > 0, wA[..., None] * O, torch.zeros_like(O))
          + torch.where(wB[..., None] > 0, wB[..., None] * o.float(), torch.zeros_like(O)))
    Ln = wA * L + wB * l
    O.copy_(On)
    M.copy_(Mx)
    L.copy_(Ln)
    return Ln[:1, 0].clone()


def cp_pre_chunkb_body(qa, hs, Kp, Vp, pages, bmax, O, M, L, sc=None, *, impl: str, first: bool = False):
    """Batched SP prefill chunk region (`cp_prefill_flat=2`): all DP groups' queries (`cp * Tq` rows)
    over one key chunk (`pages [C]`, `bmax [cp * Tq]`), LSE-combined in place into persistent `(O, M, L)`."""
    cp, Tq = qa.shape[0], qa.shape[1]
    q = qa.index_select(2, hs).reshape(cp * Tq, hs.shape[0], qa.shape[3])
    o, m, l = chunk_partial(q, Kp, Vp, pages, bmax, impl, sc)
    if first:
        O.zero_()
        M.fill_(M_EMPTY)
        L.zero_()
    return _lse_into(O, M, L, o, m, l)


def cp_pre_chunkb0_body(qa, hs, Kp, Vp, pages, bmax, O, M, L, sc=None, *, impl: str):
    """`cp_pre_chunkb_body` for a part's first chunk (resets persistent `(O, M, L)` in-region)."""
    return cp_pre_chunkb_body(qa, hs, Kp, Vp, pages, bmax, O, M, L, sc, impl=impl, first=True)


_SPCB_BUF: dict = {}


def _spcb_buf(n: int, h: int, D: int, dev) -> tuple:
    """Persistent running `(O [n, h, D], M, L [n, h])` fp32 buffers for `cp_pre_chunkb_body`."""
    k = (n, h, D, str(dev))
    if k not in _SPCB_BUF:
        _SPCB_BUF[k] = (
            torch.zeros(n, h, D, device=dev),
            torch.full((n, h), M_EMPTY, device=dev),
            torch.zeros(n, h, device=dev),
        )
    return _SPCB_BUF[k]


def cp_pre_out_body(R, S, orows, wo_T, a_out, hsel=None, *, Tq: int, tq: int, D: int, cp: int, mm, ar, a2a,
                    ag=None):
    """Prefill, part 3 (region): the replicated part's partials R = (Os, Ms, Ls) and the split part's S (or None) of
    every group's queries -> all-to-all over global_cp (+ pair all-gather for S) -> LSE merge -> o-proj partial ->
    all-reduce over attn_tp -> the group's rows of a_out."""
    srcs = []
    if R is not None:
        srcs.append(_exchange(torch.cat(list(R[0])), torch.cat(list(R[1])), torch.cat(list(R[2])), cp, Tq, a2a))
    if S is not None:
        srcs.append(_pair_mine(_exchange(torch.cat(list(S[0])), torch.cat(list(S[1])), torch.cat(list(S[2])), cp,
                                         Tq, a2a), ag, hsel))
    att = _merge(srcs)
    part = (att.reshape(Tq, tq * D).to(mm) @ wo_T).float()
    a_out.index_copy_(0, orows, ar(part, "attn_tp"))
    return a_out


def cp_prefill(x, rows, orows, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp, a_out, ix, *, Tq: int, tq: int, D: int,
               cp: int, eps: float, scale: float, impl: str, mm, ar, ag, a2a, run=None, sp: int = 1, sc=None):
    """One global layer, the launch's prefill chunk of every group (Tq rows each, padded), as 2 + (chunks) regions.
    `run(name, fn, *args, **kw)` launches a region (NeuronOps._timed with the compiled bodies); None = eager calls."""
    run = run or (lambda name, fn, *a, **k: fn(*a, **k))
    bodies = ix.get("bodies") or dict(qkv=cp_pre_qkv_body, chunk=cp_pre_chunk_body, out=cp_pre_out_body,
                                      chunkb=cp_pre_chunkb_body, chunkb0=cp_pre_chunkb0_body)
    spl, hsel = bool(ix.get("spl")), ix.get("hsel")
    qa = run("cp_pre_qkv", bodies["qkv"], x, rows, w_norm, wqkv, q_norm, k_norm, Kp, Vp, ix["wslot"], hsel, Tq=Tq,
             tq=tq, D=D, cp=cp, eps=eps, scale=scale, mm=mm, ag=ag, spl=spl, sc=sc)
    dev = x.device

    def init(h):
        return [[torch.zeros(Tq, h, D, device=dev), torch.full((Tq, h), M_EMPTY, device=dev),
                 torch.zeros(Tq, h, device=dev)] for _ in range(cp)]

    st = {"rep": init(tq) if ix.get("rep") else None, "spl": init(2 * tq) if spl else None}
    hs = {"rep": hsel if spl else ix["hs_own"], "spl": ix.get("hs_all")}
    pack = lambda v: None if v is None else ([x_[0] for x_ in v], [x_[1] for x_ in v], [x_[2] for x_ in v])  # noqa
    done = {}
    for name, chs in ix.get("spcb") or []:  # cp_prefill_flat=2: all groups' rows per key chunk
        h = tq if name == "rep" else 2 * tq
        buf = _spcb_buf(cp * Tq, h, D, dev)
        for i, (pg, bm) in enumerate(chs):
            run("cp_pre_chunkb", bodies["chunkb0" if i == 0 else "chunkb"], qa, hs[name], Kp, Vp, pg, bm, *buf, sc,
                impl=impl)
        done[name] = ([buf[0]], [buf[1]], [buf[2]])
    for name, g, pg, bm, gi in ix["chunks"]:
        if name in done:
            continue
        st[name][g] = list(run("cp_pre_chunk", bodies["chunk"], qa, gi, hs[name], Kp, Vp, pg, bm, *st[name][g], sc,
                               impl=impl))
    R_, S_ = (done.get(n_) or pack(st[n_]) for n_ in ("rep", "spl"))
    return run("cp_pre_out", bodies["out"], R_, S_, orows, wo_T, a_out, hsel, Tq=Tq,
               tq=tq, D=D, cp=cp, mm=mm, ar=ar, a2a=a2a, ag=ag)
