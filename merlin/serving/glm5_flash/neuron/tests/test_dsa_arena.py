"""CPU tests (no device) of the AgentX stage-0 DSA arena path (`dsa.arena_forward`, `dsa_prefill_long_nki`): the NKI
kernels run through their production `wrap_nki` callers under the NKI CPU simulator (NKI_SIMULATOR=1).

(a) the loop-form prefill attention kernel `dsa_prefill_attn_arena` against an fp32 softmax reference over the token
    mask it must build (selected pools x4 | the open pool's tail <= pos), at several chunk starts / bases / buckets,
    rows whose early superblocks are fully dropped, a trip count that stops at the arena's end, padded rows;
(b) `arena_forward` on real layer-3 weights (TP rank 0): a prefill chunk, a second chunk at start 2048 (context over
    two superblocks, selection active: > 512 visible pools), then decode rows one per request and four per request
    (the MTP verify grouping), against `arena_reference` (fp32, the same stored caches): selection equal on every row
    (up to near ties), y close; caches as the reference writes them (latent, pooled keys of complete pools, ring);
(c) the trip counts and the decode kernel arguments (arena row ids, the open pool, the bias tail);
(d) the kernel's DMA forms: only HWDGE scalar-offset reads of 2-D HBM views with indirect_dim 0 are dynamic.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _kernel_inputs(T, C, start, base, ntok, Hl=8, seed=0, kind="random"):
    g = torch.Generator().manual_seed(seed)
    P = C // 4
    q = (torch.randn(T, Hl, 512, generator=g) * 0.05).to(torch.bfloat16)
    lat = torch.randn(ntok, 512, generator=g).to(torch.bfloat16)
    pos = start + torch.arange(T)
    nvis = (pos + 1) // 4
    j = torch.arange(P)
    sel = (torch.rand(T, P, generator=g) < 0.2) & (j[None] < nvis[:, None])
    if kind == "late":  # no pool below 512 (the first superblock fully dropped for rows that see later pools)
        sel &= j[None] >= 512
    # the selection rule's guarantees: a row with <= 512 visible pools keeps all of them; a row always keeps a key
    small = nvis <= 512
    sel = torch.where(small[:, None] & (kind != "late"), j[None] < nvis[:, None], sel)
    sel[:, 0] |= (nvis > 0) & ~sel.any(1)
    return q, lat, sel, pos


def _reference(q, lat, sel, pos, base, C):
    """fp32 attention over the request's tokens [0, C) with the token mask (selected pools x4 | open-pool tail)."""
    T = q.shape[0]
    tm = dsa.token_mask(sel.view(1, T, -1), pos.view(1, T).to(torch.int32), C)[0]
    ctx = lat[base:base + C].float()
    lg = torch.einsum("thr,sr->ths", q.float(), ctx).masked_fill(~tm[:, None, :], float("-inf"))
    return torch.einsum("ths,sr->thr", torch.softmax(lg, -1), ctx)


def _run_kernel(q, lat, sel, pos, start, base, C):
    T = q.shape[0]
    ntok = lat.shape[0]
    nsb = C // dsa.ARENA_PAGE
    st = torch.tensor([start], dtype=torch.int32)
    bs = torch.tensor([base], dtype=torch.int32)
    trips = dsa.arena_prefill_trips(st, T, C, bs, ntok)
    aux = dsa.prefill_select_aux(pos.view(1, T).to(torch.int32))[0].contiguous()
    args = (q.contiguous(), lat.view(ntok // dsa.ARENA_PAGE, dsa.ARENA_PAGE * 512),
            sel.to(torch.bfloat16).contiguous().view(T * nsb, 512), aux, trips,
            torch.tensor([[base // dsa.ARENA_PAGE]], dtype=torch.int32))
    assert dsa._ARENA_PREFILL is not None
    return dsa._ARENA_PREFILL[dsa.PREFILL_PROGS](*args, n_sb=nsb), trips


# --------------------------------------------------------------------------------------------- (a) the kernel
@pytest.mark.parametrize("T,C,start,base,ntok,kind", [
    (256, 4096, 0, 2048, 8192, "random"),
    (256, 8192, 2048, 4096, 16384, "random"),
    (128, 8192, 6016, 2048, 10240, "late"),
    (256, 8192, 5888, 2048, 8192, "random"),  # the bucket (4 superblocks) reaches past the arena's end (3 from base)
])
def test_kernel_matches_fp32_reference(T, C, start, base, ntok, kind):
    q, lat, sel, pos = _kernel_inputs(T, C, start, base, ntok, kind=kind, seed=T + start)
    o, trips = _run_kernel(q, lat, sel, pos, start, base, C)
    o = o.float()
    room = ntok - base
    ref = _reference(q, lat if base + C <= ntok else torch.cat([lat, lat.new_zeros(base + C - ntok, 512)]), sel, pos,
                     base, C)
    valid = pos < room  # rows whose keys all lie inside the arena
    assert torch.isfinite(o).all()
    r = _rel(o[valid], ref[valid])
    assert r <= 4e-3, (r, trips.view(-1).tolist())
    o2, _ = _run_kernel(q, lat, sel, pos, start, base, C)
    assert torch.equal(o.to(torch.bfloat16), o2), "not bitwise repeatable"


def test_trips():
    st = torch.tensor([2048], dtype=torch.int32)
    tr = dsa.arena_prefill_trips(st, 2048, 8192, torch.tensor([4096], dtype=torch.int32), 1 << 20)
    assert tr.view(-1).tolist() == [2] * 16  # rows 2048..4095 all end in superblock 1
    st = torch.tensor([3968], dtype=torch.int32)
    tr = dsa.arena_prefill_trips(st, 256, 8192, torch.tensor([4096], dtype=torch.int32), 1 << 20)
    assert tr.view(-1).tolist() == [3, 3]  # AgentX stage 1: every block runs the chunk's last row's count (3)
    old = dsa.TRIPS_UNIFORM
    dsa.TRIPS_UNIFORM = False
    try:
        tr = dsa.arena_prefill_trips(st, 256, 8192, torch.tensor([4096], dtype=torch.int32), 1 << 20)
    finally:
        dsa.TRIPS_UNIFORM = old
    assert tr.view(-1).tolist() == [2, 3]  # per block: rows 3968..4095 | 4096..4223
    tr = dsa.arena_prefill_trips(torch.tensor([0], dtype=torch.int32), 2048, 262144,
                                 torch.tensor([8192], dtype=torch.int32), 8192 + 2048)
    assert tr.view(-1).tolist() == [1] * 16  # the arena's end clamps


@pytest.mark.parametrize("T,C,start,base,ntok", [(256, 8192, 3968, 2048, 16384), (512, 8192, 3712, 4096, 16384)])
def test_uniform_trips_bitwise_per_block(T, C, start, base, ntok):
    """AgentX stage 1: a chunk off the 2048 grid (its blocks end in different superblocks) gives the same output, bit
    for bit, with every block running the chunk's last row's trip count as with per-block counts (the extra
    superblocks are masked: exp(-1e30 - m) == 0, the correction exp(0) == 1)."""
    q, lat, sel, pos = _kernel_inputs(T, C, start, base, ntok, seed=start)
    o_u, tr_u = _run_kernel(q, lat, sel, pos, start, base, C)
    old = dsa.TRIPS_UNIFORM
    dsa.TRIPS_UNIFORM = False
    try:
        o_b, tr_b = _run_kernel(q, lat, sel, pos, start, base, C)
    finally:
        dsa.TRIPS_UNIFORM = old
    assert len(set(tr_b.view(-1).tolist())) > 1 and len(set(tr_u.view(-1).tolist())) == 1
    assert torch.equal(o_u, o_b)


# ---------------------------------------------------------- (a3) the pool-union form (issue #16; served since plan 7)
def _union_inputs(T, C, start, seed, row_tp=1):
    """Correlated selection (a hot pool set shared by the rows, plus a sparse random one) in the kernel's mask order."""
    g = torch.Generator().manual_seed(seed)
    P = C // 4
    pos = (start + torch.arange(T)).to(torch.int32)
    nvis = (pos + 1) // 4
    j = torch.arange(P)
    hot = torch.rand(P, generator=g) < 0.3
    sel = ((hot[None] & (torch.rand(T, P, generator=g) < 0.7)) | (torch.rand(T, P, generator=g) < 0.003)) \
        & (j[None] < nvis[:, None])
    sel[:, 0] |= (nvis > 0) & ~sel.any(1)
    nblk = T // 128
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
    selg = torch.zeros_like(sel)
    for b in range(nblk):
        selg[gof[b] * 128:(gof[b] + 1) * 128] = sel[b * 128:(b + 1) * 128]
    return sel, selg, pos


@pytest.mark.parametrize("T,C,start,row_tp", [(256, 16384, 12000, 1), (512, 8192, 6000, 2), (256, 8192, 6013, 1),
                                              (1024, 8192, 6000, 2), (2048, 16384, 12000, 2)])  # gof != bof for nblk >= 8
@pytest.mark.parametrize("packed", [False, True])
def test_union_prep_reconstructs_selection(T, C, start, row_tp, packed):
    """The union representation (ids_t, mc, aux) names exactly each row's selected pools plus its open tail keys, the
    union is ascending, padded slots are masked, and the tile count is the largest block's ceil(|U| / 512)."""
    sel, selg, pos = _union_inputs(T, C, start, seed=T + start, row_tp=row_tp)
    base = 2048
    ids_t, mc, aux, trips = dsa.arena_union_prep(dsa.pack_pools(selg) if packed else selg, pos,
                                                 torch.tensor([base], dtype=torch.int32), C, row_tp)
    UT, nblk = C // 2048, T // 128
    assert ids_t.shape == (nblk * UT, 512) and mc.shape == (T * UT, 64) and trips.shape == (nblk, 1)
    P = C // 4
    bits = dsa.unpack_pools(mc.view(T, UT * 64)).view(T, UT * 512)
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
    tiles = 0
    for b in range(nblk):
        g = gof[b]
        slot_pool = (ids_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(UT * 512).long() - base // 4)
        for i in (0, 7, 127):
            r, rg = b * 128 + i, g * 128 + i
            got = torch.zeros(P, dtype=torch.bool)
            got[slot_pool[bits[rg]]] = True
            assert torch.equal(got, sel[r]), (b, i)
            cn = int(aux[r, 1])
            assert cn == (int(pos[r]) + 1) % 4
            if cn:
                assert int(slot_pool[int(aux[r, 0])]) == (int(pos[r]) + 1) // 4
        u = bits[g * 128:(g + 1) * 128].any(0).nonzero().flatten()
        assert (slot_pool[u].diff() > 0).all()  # ascending
        pg = pos.view(nblk, 128)[b]
        open_pools = (pg[(pg + 1) % 4 > 0] + 1) // 4
        tiles = max(tiles, -(-int(torch.unique(torch.cat([slot_pool[u], open_pools])).numel()) // 512))
    assert int(trips[0, 0]) == max(tiles, 1) and (trips == trips[0]).all()


@pytest.mark.parametrize("T,C,start,row_tp", [(256, 8192, 6016, 1), (512, 8192, 6000, 2), (1024, 8192, 6000, 2)])
def test_union_kernel_matches_reference(T, C, start, row_tp):
    """The pool-union kernel (the NKI CPU simulator, numpy in / out) matches the fp32 reference to 4e-3 and itself
    bitwise, on a correlated selection whose union needs fewer tiles than the bucket has superblocks."""
    import ml_dtypes
    import nki

    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import dsa_prefill_attn_union

    def nb(x):
        return (x.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16) if x.dtype == torch.bfloat16
                else x.numpy())

    sel, selg, pos = _union_inputs(T, C, start, seed=T + start, row_tp=row_tp)
    base, ntok = 2048, 2048 + C + 2048
    q, lat, _, _ = _kernel_inputs(T, C, start, base, ntok, seed=T)
    ids_t, mc, aux, trips = dsa.arena_union_prep(selg, pos, torch.tensor([base], dtype=torch.int32), C, row_tp)
    nsb = C // dsa.ARENA_PAGE
    f = nki.simulate(nki.jit(dsa_prefill_attn_union))[2]
    args = (nb(q), nb(lat.view(ntok // dsa.ARENA_PAGE, dsa.ARENA_PAGE * 512)), nb(mc), aux.numpy(), trips.numpy(),
            ids_t.numpy())
    o = torch.from_numpy(f(*args, n_sb=nsb, row_tp=row_tp).astype("float32"))
    o2 = torch.from_numpy(f(*args, n_sb=nsb, row_tp=row_tp).astype("float32"))
    ref = _reference(q, lat, sel, pos, base, C)
    assert torch.isfinite(o).all() and _rel(o, ref) <= 4e-3, _rel(o, ref)
    assert torch.equal(o, o2)
    assert int(trips[0, 0]) < nsb


def _np_kernel(fn, lse=True):
    """`fn` (a `dsa_prefill_long_nki` entry) under the NKI CPU simulator as a torch-in / torch-out override."""
    import ml_dtypes
    import nki

    f = nki.simulate(nki.jit(fn))[2]

    def nb(x):
        x = x.contiguous()
        return x.view(torch.int16).numpy().view(ml_dtypes.bfloat16) if x.dtype == torch.bfloat16 else x.numpy()

    def run(*args, n_sb, row_tp=1):
        out = f(*[nb(a) for a in args], n_sb=n_sb, row_tp=row_tp)
        if lse:
            return torch.from_numpy(out[0].astype("float32")).to(torch.bfloat16), torch.from_numpy(out[1])
        return torch.from_numpy(out.astype("float32")).to(torch.bfloat16)
    return run


def _seg_inputs(T, C, start, row_tp, seed):
    """A correlated selection (`_union_inputs`) plus rows / blocks with no selected pool in the later segments: the
    first 128-row block selects only pools of the first quarter of its visible context (an empty union in later
    segments: a keyless block), and rows 0-3 of the second block select nothing in the second half."""
    sel, selg, pos = _union_inputs(T, C, start, seed=seed, row_tp=row_tp)
    P = C // 4
    j = torch.arange(P)
    nvis = (pos.long() + 1) // 4
    sel[:128] &= j[None] < (nvis[:128, None] // 4)
    sel[128:132] &= j[None] < P // 2
    sel[:, 0] |= (nvis > 0) & ~sel.any(1)
    nblk = T // 128
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
    for b in range(nblk):
        selg[gof[b] * 128:(gof[b] + 1) * 128] = sel[b * 128:(b + 1) * 128]
    return sel, selg, pos


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 2), (512, 16384, 11999, 2, 3),
                                                  (256, 16384, 6142, 1, 4)])
def test_union_prep_segment(T, C, start, row_tp, seg):
    """Issue #74: `arena_union_prep` on one context segment (positions relative to it, possibly before / past it):
    each row's selected pools of the segment, its open tail only when the open pool lies in the segment (else slot -1),
    no pad slot set, and trips >= 1 also for an empty union."""
    sel, selg, pos = _seg_inputs(T, C, start, row_tp, seed=T + start)
    nsb, nblk = C // 2048, T // 128
    pk = dsa.pack_pools(selg).view(T, nsb, 64)
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
    for a in range(0, nsb, seg):
        ns = min(seg, nsb - a)
        Ps = ns * 512
        ids_t, mc, aux, trips = dsa.arena_union_prep(pk[:, a:a + ns].reshape(T, ns * 64), pos - a * 2048,
                                                     torch.zeros(1, dtype=torch.int32), ns * 2048, row_tp)
        bits = dsa.unpack_pools(mc.view(T, ns * 64)).view(T, ns * 512)
        tiles = 1
        for b in range(nblk):
            g = gof[b]
            slot_pool = ids_t.view(nblk, ns, 128, 4)[g].permute(0, 2, 1).reshape(ns * 512).long()
            for i in (0, 3, 64, 127):
                r, rg = b * 128 + i, g * 128 + i
                got = torch.zeros(Ps, dtype=torch.bool)
                got[slot_pool[bits[rg]]] = True
                assert torch.equal(got, sel[r, a * 512:a * 512 + Ps]), (a, b, i)
                nv, cn = (int(pos[r]) + 1) // 4 - a * 512, (int(pos[r]) + 1) % 4
                if cn and 0 <= nv < Ps:
                    assert int(slot_pool[int(aux[r, 0])]) == nv
                else:
                    assert int(aux[r, 0]) == -1 or cn == 0
            pg = pos.view(nblk, 128)[b].long() + 1
            opn = pg[(pg % 4 > 0)] // 4 - a * 512
            u = torch.cat([sel[b * 128:(b + 1) * 128, a * 512:a * 512 + Ps].any(0).nonzero().flatten(),
                           opn[(opn >= 0) & (opn < Ps)]])
            tiles = max(tiles, -(-int(torch.unique(u).numel()) // 512))
        assert int(trips[0, 0]) == tiles and (trips == trips[0]).all()


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 2), (512, 16384, 11999, 2, 3)])
def test_segmented_union_matches_reference(T, C, start, row_tp, seg):
    """Issue #74: the segmented CP prefill attention (`cp_segmented_attn`) with the pool-union LSE kernel (NKI CPU
    simulator) against the fp32 reference over the whole context: rel <= 5e-3 (the issue's bar), bitwise repeatable,
    on segments where whole blocks / rows keep nothing (keyless: weight 0), an open tail (start % 4 != 3), row_tp 2;
    the scan LSE kernel on the same inputs as the control."""
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import (dsa_prefill_attn_arena_lse,
                                                                            dsa_prefill_attn_union_lse)
    sel, selg, pos = _seg_inputs(T, C, start, row_tp, seed=T + start)
    q, lat, _, _ = _kernel_inputs(T, C, start, 0, C, seed=T)
    packed = dsa.pack_pools(selg)
    st = torch.tensor([start], dtype=torch.int32)

    def run():
        return dsa.cp_segmented_attn(q, packed, pos, st, C, seg, row_tp, lambda a, ns: lat[a * 2048:(a + ns) * 2048])

    ref = _reference(q, lat, sel, pos, 0, C)
    prev = dsa.use_arena_prefill_lse_kernel(_np_kernel(dsa_prefill_attn_arena_lse))
    try:
        o_scan = run()
        prev_u = dsa.use_arena_union_lse_kernel(_np_kernel(dsa_prefill_attn_union_lse))
        min_c, dsa.PREFILL_UNION_MIN_C = dsa.PREFILL_UNION_MIN_C, 8192
        try:
            o = run()
            o2 = run()
        finally:
            dsa.PREFILL_UNION_MIN_C = min_c
            dsa.use_arena_union_lse_kernel(prev_u)
    finally:
        dsa.use_arena_prefill_lse_kernel(prev)
    assert torch.isfinite(o).all() and torch.isfinite(o_scan).all()
    e, e_scan = _rel(o, ref), _rel(o_scan, ref)
    assert e <= 5e-3, (e, e_scan)
    assert torch.equal(o, o2), "not bitwise repeatable"


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 8), (2048, 16384, 12000, 2, 8),
                                                  (512, 16384, 11999, 2, 3), (256, 16384, 6142, 1, 4)])
@pytest.mark.parametrize("compact", ["scatter", "nonzero"])
def test_union_prep_t_equals_prep(T, C, start, row_tp, seg, compact, monkeypatch):
    """Issue #74: the row-packed prep (`arena_union_prep_t`, vectorized) names the same union as `arena_union_prep`
    on every segment: ids_t equal, the slot bits read through mid_t equal mc's (pad slots on the zero row), the open
    pool's slot where the row has one in the segment, the largest trip count equal (PR #67's prep runs it on every
    block; the row-packed one each block's own, paired: issue #126); `pack_rows_t` round-trips. compact "nonzero": the
    nkilib find_nonzero_indices compaction (simulator; needs the lite runtime)."""
    if compact == "nonzero" and dsa._NONZERO is None:
        pytest.skip("nkilib find_nonzero_indices caller not available (libtorch_neuronx_lite)")
    if compact == "scatter":
        monkeypatch.setattr(dsa, "_NONZERO", None)
        monkeypatch.setattr(dsa, "_COMPACT_OVERRIDE", None)
    sel, selg, pos = _seg_inputs(T, C, start, row_tp, seed=T + start)
    nsb, nblk = C // 2048, T // 128
    st_full = dsa.pack_rows_t(selg)
    assert st_full.shape == (nblk * C // 4, 16) and torch.equal(dsa.unpack_rows_t(st_full, C // 4), selg)
    pk = dsa.pack_pools(selg).view(T, nsb, 64)
    z = torch.zeros(1, dtype=torch.int32)
    base = torch.tensor([4096], dtype=torch.int32)
    for a in range(0, nsb, seg):
        ns = min(seg, nsb - a)
        Ps = ns * 512
        b0 = base if seg >= nsb else z
        ids_t, mc, aux, trips = dsa.arena_union_prep(pk[:, a:a + ns].reshape(T, ns * 64), pos - a * 2048, b0,
                                                     ns * 2048, row_tp)
        st_s = st_full.view(nblk, C // 4, 16)[:, a * 512:a * 512 + Ps].reshape(nblk * Ps, 16)
        sel_p, ids2, mid2, aux2, trips2 = dsa.arena_union_prep_t(st_s, pos - a * 2048, b0, ns * 2048, row_tp)
        assert torch.equal(ids_t, ids2) and torch.equal(aux[:, 1:], aux2[:, 1:])
        assert torch.equal(trips, trips2.max().expand_as(trips)) and (trips2 <= trips).all()
        has = aux[:, 1] > 0
        assert torch.equal(aux[has, 0], aux2[has, 0])
        assert sel_p.shape == (nblk * Ps + 1, 16) and not sel_p[-1].any()
        bits = dsa.unpack_pools(mc.view(T, ns * 64)).view(nblk, 128, ns, 512)  # [mask block, row, tile, slot]
        rows_t = torch.cat([dsa.unpack_rows_t(st_s, Ps), torch.zeros(T, 1, dtype=torch.bool)], 1)  # pad: col Ps
        m = mid2.view(nblk, ns, 128, 4).permute(0, 1, 3, 2).reshape(nblk, ns, 512).long()  # [mask block, tile, slot]
        mi = torch.where(m == nblk * Ps, torch.full_like(m, Ps), m % Ps)
        assert ((m == nblk * Ps) | (m // Ps == torch.arange(nblk)[:, None, None])).all()
        for g in range(nblk):
            got = rows_t[g * 128:(g + 1) * 128][:, mi[g].reshape(-1)].view(128, ns, 512)
            assert torch.equal(got, bits[g]), (a, g)


@pytest.mark.parametrize("T,C,start,row_tp", [(256, 8192, 6016, 1), (512, 8192, 6001, 2), (512, 8192, 6001, 1)])
def test_union_t_kernel_bitwise_union(T, C, start, row_tp):
    """The row-packed union kernel (simulator) gathers the same keys and the same mask as the PR #67 union kernel: its
    output is bit for bit the union kernel's, and within 4e-3 of the fp32 reference."""
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import (dsa_prefill_attn_union,
                                                                            dsa_prefill_attn_union_t)
    sel, selg, pos = _union_inputs(T, C, start, seed=T + start, row_tp=row_tp)
    base, ntok = 2048, 2048 + C + 2048
    q, lat, _, _ = _kernel_inputs(T, C, start, base, ntok, seed=T)
    bs = torch.tensor([base], dtype=torch.int32)
    lat_sb = lat.view(ntok // dsa.ARENA_PAGE, dsa.ARENA_PAGE * 512)
    ids_t, mc, aux, trips = dsa.arena_union_prep(selg, pos, bs, C, row_tp)
    o_u = _np_kernel(dsa_prefill_attn_union, lse=False)(q, lat_sb, mc, aux, trips, ids_t, n_sb=C // 2048,
                                                        row_tp=row_tp)
    sel_p, ids2, mid2, aux2, trips2 = dsa.arena_union_prep_t(dsa.pack_rows_t(selg), pos, bs, C, row_tp)
    o_t = _np_kernel(dsa_prefill_attn_union_t, lse=False)(q, lat_sb, sel_p, aux2, trips2, ids2, mid2,
                                                          n_sb=C // 2048, row_tp=row_tp)
    assert torch.equal(o_t, o_u)
    assert _rel(o_t.float(), _reference(q, lat, sel, pos, base, C)) <= 4e-3


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 2), (512, 16384, 11999, 2, 3)])
def test_segmented_union_t_matches_reference(T, C, start, row_tp, seg):
    """Issue #74 production form: `cp_segmented_attn` with the row-packed mask (`pack_rows_t`) and the row-packed
    union LSE kernel (simulator) against the fp32 reference (rel <= 5e-3), bitwise repeatable, keyless segments /
    blocks, open tail, row_tp 2."""
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import dsa_prefill_attn_union_t_lse
    sel, selg, pos = _seg_inputs(T, C, start, row_tp, seed=T + start)
    q, lat, _, _ = _kernel_inputs(T, C, start, 0, C, seed=T)
    st = torch.tensor([start], dtype=torch.int32)
    k = _np_kernel(dsa_prefill_attn_union_t_lse)

    def kern(*args, n_sb, row_tp, lse):
        assert lse
        return k(*args, n_sb=n_sb, row_tp=row_tp)

    prev = dsa.use_arena_union_t_kernel(kern)
    try:
        def run():
            return dsa.cp_segmented_attn(q, None, pos, st, C, seg, row_tp,
                                         lambda a, ns: lat[a * 2048:(a + ns) * 2048], sel_t=dsa.pack_rows_t(selg))
        o, o2 = run(), run()
    finally:
        dsa.use_arena_union_t_kernel(prev)
    ref = _reference(q, lat, sel, pos, 0, C)
    assert torch.isfinite(o).all() and _rel(o, ref) <= 5e-3, _rel(o, ref)
    assert torch.equal(o, o2)


@pytest.mark.parametrize("T,C,start,seg", [(512, 16384, 11999, 4), (512, 16384, 15872, 3)])
def test_segmented_union_t_bitwise_union_t512(T, C, start, seg):
    """glm-agentx-uc-c32 plan 1: a 512-row chunk's segmented attention (nblk 4, row_tp 1: the whole-block layout's
    chunk order) in the row-packed form (`pack_rows_t` + `arena_union_prep_t` + `dsa_prefill_attn_union_t_lse`, NKI
    simulator) is bit for bit PR #67's form (`pack_pools` + `arena_union_prep` + `dsa_prefill_attn_union_lse`) that
    the strided row split ran, and within 5e-3 of the fp32 reference; keyless segments / blocks, open tails."""
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import (dsa_prefill_attn_union_lse,
                                                                            dsa_prefill_attn_union_t_lse)
    sel, selg, pos = _seg_inputs(T, C, start, 1, seed=T + start)
    q, lat, _, _ = _kernel_inputs(T, C, start, 0, C, seed=T)
    st = torch.tensor([start], dtype=torch.int32)
    k_t = _np_kernel(dsa_prefill_attn_union_t_lse)

    def kern_t(*args, n_sb, row_tp, lse):
        assert lse and row_tp == 1
        return k_t(*args, n_sb=n_sb, row_tp=row_tp)

    def seg_lat(a, ns):
        return lat[a * 2048:(a + ns) * 2048]

    prev_u = dsa.use_arena_union_lse_kernel(_np_kernel(dsa_prefill_attn_union_lse))
    min_c, dsa.PREFILL_UNION_MIN_C = dsa.PREFILL_UNION_MIN_C, 8192
    try:
        o_u = dsa.cp_segmented_attn(q, dsa.pack_pools(sel), pos, st, C, seg, 1, seg_lat)
        prev_t = dsa.use_arena_union_t_kernel(kern_t)
        try:
            o_t = dsa.cp_segmented_attn(q, None, pos, st, C, seg, 1, seg_lat, sel_t=dsa.pack_rows_t(sel))
        finally:
            dsa.use_arena_union_t_kernel(prev_t)
    finally:
        dsa.PREFILL_UNION_MIN_C = min_c
        dsa.use_arena_union_lse_kernel(prev_u)
    assert torch.isfinite(o_t).all() and torch.equal(o_t, o_u)
    assert _rel(o_t, _reference(q, lat, sel, pos, 0, C)) <= 5e-3


def test_union_default_on(monkeypatch):
    """Plan 7: the union form is the served path at C >= PREFILL_UNION_MIN_C without a flag (no GLM_DSA_PREFILL_UNION
    read); its kernels are registered by `prefill_long_kernels` (an arena engine's init), never at import; the scan is
    reachable only through PREFILL_UNION False (tests and benches)."""
    import inspect

    assert dsa.PREFILL_UNION and "os.environ" not in inspect.getsource(dsa)  # (no environment switch)
    assert dsa.union_t_on(65536) and dsa.union_t_on(1 << 20) and not dsa.union_t_on(32768)
    for name in ("_ARENA_UNION", "_PREFILL_FRONT_LONG", "_ARENA_UNION_T", "_ARENA_UNION_T_LSE", "_ARENA_UNION_LSE"):
        monkeypatch.setattr(dsa, name, None)
    built = dsa.prefill_long_kernels()  # (monkeypatch restores the globals: later tests see no kernel)
    try:
        import libtorch_neuronx_lite.nki.nki_hop  # noqa: F401
        import nki  # noqa: F401
    except ImportError:
        assert not built
    else:
        assert built and None not in (dsa._ARENA_UNION, dsa._PREFILL_FRONT_LONG, dsa._ARENA_UNION_T,
                                      dsa._ARENA_UNION_T_LSE, dsa._ARENA_UNION_LSE)
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)
    assert not dsa.union_t_on(1 << 20)


# --------------------------------------------------------------------------------------------- issue #126
def _het_inputs(T, C, start, row_tp, seed):
    """Heterogeneous block unions: block b selects inside its own window of the visible context (a random fraction
    1/16 .. 1 at a random offset, density 0.1 .. 0.6) plus each row's last 8 visible pools; block 0 only in the first
    eighth (empty unions in the later segments); rows keep >= 1 pool. Returns (sel, selg (mask block order), pos)."""
    g = torch.Generator().manual_seed(seed)
    P = C // 4
    pos = (start + torch.arange(T)).to(torch.int32)
    nvis = (pos.long() + 1) // 4
    j = torch.arange(P)
    nblk = T // 128
    sel = torch.zeros(T, P, dtype=torch.bool)
    for b in range(nblk):
        V = int(nvis[b * 128 + 127])
        frac = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0][int(torch.randint(0, 5, (1,), generator=g))]
        w = max(8, int(V * frac))
        lo = 0 if b == 0 else int(torch.randint(0, max(1, V - w), (1,), generator=g))
        if b == 0:
            w = max(8, V // 8)
        dens = 0.1 + 0.5 * float(torch.rand(1, generator=g))
        r = slice(b * 128, (b + 1) * 128)
        inw = (j[None] >= lo) & (j[None] < lo + w)
        sel[r] = inw & (torch.rand(128, P, generator=g) < dens)
        if b:
            sel[r] |= (j[None] >= nvis[r, None] - 8)
        sel[r] &= j[None] < nvis[r, None]
    sel[:, 0] |= (nvis > 0) & ~sel.any(1)
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
    selg = torch.zeros_like(sel)
    for b in range(nblk):
        selg[gof[b] * 128:(gof[b] + 1) * 128] = sel[b * 128:(b + 1) * 128]
    return sel, selg, pos


def _block_tiles(sel, pos, P0, P1):
    """per chunk block: ceil(|union of its rows' pools in [P0, P1) incl. open pools| / 512)."""
    out = []
    for b in range(sel.shape[0] // 128):
        u = sel[b * 128:(b + 1) * 128, P0:P1].any(0).clone()
        pg = pos[b * 128:(b + 1) * 128].long() + 1
        op = pg[pg % 4 > 0] // 4 - P0
        u[op[(op >= 0) & (op < P1 - P0)]] = True
        out.append(-(-int(u.sum()) // 512))
    return out


@pytest.mark.parametrize("T,row_tp", [(512, 1), (1024, 2), (2048, 2)])
def test_union_block_trips(T, row_tp):
    """trips[b] = the larger of the two LNC2 programs' blocks of the step (chunk blocks 2 i, 2 i + 1) of
    ceil(|U_b| / 512) clamped to [1, UT], in `arena_union_prep_t` and per segment in `arena_union_prep_t_seg`."""
    C, start, seg = 16384, 16384 - T, 2
    sel, selg, pos = _het_inputs(T, C, start, row_tp, seed=T + 7)
    st = dsa.pack_rows_t(selg)
    z = torch.zeros(1, dtype=torch.int32)
    nsb, nblk = C // 2048, T // 128
    tr = dsa.arena_union_prep_t(st, pos, z, C, row_tp)[4].view(-1).tolist()
    tb = [min(max(t, 1), nsb) for t in _block_tiles(sel, pos, 0, C // 4)]
    want = [max(tb[2 * (b // 2)], tb[2 * (b // 2) + 1]) for b in range(nblk)]
    assert tr == want and len(set(tr)) > 1, (tr, tb)
    _, segs = dsa.arena_union_prep_t_seg(st, pos, C, seg, row_tp)
    for i, a in enumerate(range(0, nsb, seg)):
        tb = [min(max(t, 1), seg) for t in _block_tiles(sel, pos, a * 512, (a + seg) * 512)]
        assert segs[i][3].view(-1).tolist() == [max(tb[2 * (b // 2)], tb[2 * (b // 2) + 1]) for b in range(nblk)]


@pytest.mark.parametrize("T,C,start,row_tp,lse", [(512, 16384, 16000, 1, False), (1024, 16384, 15359, 2, True),
                                                  (2048, 16384, 14335, 2, False), (512, 16384, 12286, 2, True)])
def test_union_t_block_trips_bitwise(T, C, start, row_tp, lse):
    """The row-packed union kernel (simulator; its cross-tile prefetch) with the per-block trips of
    `arena_union_prep_t` is bit for bit the same kernel at the uniform count (the largest block's) and PR #67's union
    kernel (gather then compute in every tile, `arena_union_prep`'s uniform trips), on heterogeneous block unions (a
    block with a single tile, others with the bucket's), open-pool tails, row_tp 2; the LSE statistics too."""
    import ml_dtypes
    import nki

    from merlin.serving.glm5_flash.neuron.ops import dsa_prefill_long_nki as kn

    sel, selg, pos = _het_inputs(T, C, start, row_tp, seed=T + start)
    base, ntok = 2048, 2048 + C + 2048
    q, lat, _, _ = _kernel_inputs(T, C, start, base, ntok, seed=T)
    bs = torch.tensor([base], dtype=torch.int32)
    lat_sb = lat.view(ntok // dsa.ARENA_PAGE, dsa.ARENA_PAGE * 512)
    sel_p, ids_t, mid_t, aux, trips = dsa.arena_union_prep_t(dsa.pack_rows_t(selg), pos, bs, C, row_tp)
    ids_u, mc, aux_u, tr_u = dsa.arena_union_prep(selg, pos, bs, C, row_tp)
    assert int(trips.min()) < int(trips.max()) and torch.equal(tr_u, trips.max().expand_as(tr_u)), trips.view(-1)

    def nb(x):
        x = x.contiguous()
        return x.view(torch.int16).numpy().view(ml_dtypes.bfloat16) if x.dtype == torch.bfloat16 else x.numpy()

    k_u = kn.dsa_prefill_attn_union_lse if lse else kn.dsa_prefill_attn_union
    k_t = kn.dsa_prefill_attn_union_t_lse if lse else kn.dsa_prefill_attn_union_t
    outs = []
    for fn, args in [(k_u, (q, lat_sb, mc, aux_u, tr_u, ids_u)), (k_t, (q, lat_sb, sel_p, aux, tr_u, ids_t, mid_t)),
                     (k_t, (q, lat_sb, sel_p, aux, trips, ids_t, mid_t))]:
        f = nki.simulate(nki.jit(fn))[2]
        o = f(*[nb(x) for x in args], n_sb=C // 2048, row_tp=row_tp)
        outs.append([o[0].view("uint16"), o[1].view("uint32")] if lse else [o.view("uint16")])
    for o in outs[1:]:
        assert all((x == y).all() for x, y in zip(o, outs[0]))
    o_f = torch.from_numpy(outs[0][0].view(ml_dtypes.bfloat16).astype("float32"))
    if not lse:
        assert _rel(o_f, _reference(q, lat, sel, pos, base, C)) <= 4e-3


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 2), (512, 16384, 11999, 2, 3),
                                                  (1024, 24576, 22527, 1, 4), (2048, 16384, 14335, 2, 2),
                                                  (512, 16384, 8191, 1, 4), (512, 20480, 20000, 2, 4)])
@pytest.mark.parametrize("compact", ["scatter", "nonzero"])
def test_union_prep_t_seg_equals_per_segment(T, C, start, row_tp, seg, compact, monkeypatch):
    """Issue #126: `arena_union_prep_t_seg` (every segment in one pass) gives each segment the per-segment
    `arena_union_prep_t`'s ids_t / aux / trips exactly and, through mid_t into the whole mask, the same 16 mask values
    per slot (the kernel's inputs bitwise): heterogeneous and empty segment unions, a shorter last segment (C 20480,
    24576), open pools at a segment boundary (start 8191: pos + 1 = 8192 = segment 1's first pool's first key)."""
    if compact == "nonzero" and dsa._NONZERO is None:
        pytest.skip("nkilib find_nonzero_indices caller not available (libtorch_neuronx_lite)")
    if compact == "scatter":
        monkeypatch.setattr(dsa, "_NONZERO", None)
        monkeypatch.setattr(dsa, "_COMPACT_OVERRIDE", None)
    sel, selg, pos = _het_inputs(T, C, start, row_tp, seed=T + start)
    nsb, nblk = C // 2048, T // 128
    st = dsa.pack_rows_t(selg)
    z = torch.zeros(1, dtype=torch.int32)
    sel_all, segs = dsa.arena_union_prep_t_seg(st, pos, C, seg, row_tp)
    assert sel_all.shape == (nblk * C // 4 + 1, 16) and not sel_all[-1].any() and len(segs) == -(-nsb // seg)
    empty = 0
    for i, a in enumerate(range(0, nsb, seg)):
        ns = min(seg, nsb - a)
        st_s = st.view(nblk, C // 4, 16)[:, a * 512:(a + ns) * 512].reshape(nblk * ns * 512, 16)
        sel_p, ids_t, mid_t, aux, trips = dsa.arena_union_prep_t(st_s, pos - a * 2048, z, ns * 2048, row_tp)
        ids_b, mid_b, aux_b, tr_b = segs[i]
        assert torch.equal(ids_t, ids_b) and torch.equal(aux, aux_b) and torch.equal(trips, tr_b), (i, a)
        assert mid_b.shape == mid_t.shape and torch.equal(sel_p[mid_t.long()], sel_all[mid_b.long()]), (i, a)
        empty += sum(t == 0 for t in _block_tiles(sel, pos, a * 512, (a + ns) * 512))
    if nsb // seg >= 3:  # block 0 keeps nothing past the first eighth of its context (but its open pools)
        assert empty > 0


@pytest.mark.parametrize("T,C,start,row_tp,seg", [(256, 16384, 12001, 1, 2), (512, 16384, 11999, 2, 3)])
def test_segmented_union_t_batched_bitwise(T, C, start, row_tp, seg, monkeypatch):
    """`cp_segmented_attn`'s row-packed form (one `arena_union_prep_t_seg` for every segment, per-block trips, the
    prefetching LSE kernel; simulator) is bit for bit PR #67's per-segment form (`arena_union_prep` +
    `dsa_prefill_attn_union_lse`, uniform trips) on heterogeneous block unions, keyless segments and blocks included,
    row_tp 2, and within 5e-3 of the fp32 reference."""
    import functools

    from merlin.serving.glm5_flash.neuron.ops import dsa_prefill_long_nki as kn

    sel, selg, pos = _het_inputs(T, C, start, row_tp, seed=T + start)
    q, lat, _, _ = _kernel_inputs(T, C, start, 0, C, seed=T)
    st = torch.tensor([start], dtype=torch.int32)
    k_t = _np_kernel(kn.dsa_prefill_attn_union_t_lse)

    def kern_t(*args, n_sb, row_tp, lse):
        assert lse
        return k_t(*args, n_sb=n_sb, row_tp=row_tp)

    def seg_lat(a, ns):
        return lat[a * 2048:(a + ns) * 2048]

    calls = []
    for name in ("arena_union_prep", "arena_union_prep_t", "arena_union_prep_t_seg"):
        monkeypatch.setattr(dsa, name, functools.partial(lambda f, n, *a, **kw: calls.append(n) or f(*a, **kw),
                                                         getattr(dsa, name), name))
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 8192)
    prev = dsa.use_arena_union_lse_kernel(_np_kernel(kn.dsa_prefill_attn_union_lse))
    try:
        o_u = dsa.cp_segmented_attn(q, dsa.pack_pools(selg), pos, st, C, seg, row_tp, seg_lat)
    finally:
        dsa.use_arena_union_lse_kernel(prev)
    nseg = -(-(C // 2048) // seg)
    assert calls == ["arena_union_prep"] * nseg, calls
    calls.clear()
    prev = dsa.use_arena_union_t_kernel(kern_t)
    try:
        o_t = dsa.cp_segmented_attn(q, None, pos, st, C, seg, row_tp, seg_lat, sel_t=dsa.pack_rows_t(selg))
    finally:
        dsa.use_arena_union_t_kernel(prev)
    assert calls == ["arena_union_prep_t_seg"], calls
    assert torch.isfinite(o_t).all() and torch.equal(o_t, o_u)
    assert _rel(o_t, _reference(q, lat, sel, pos, 0, C)) <= 5e-3


@pytest.mark.parametrize("T", [512, 1024, 2048])
def test_union_block_trips_equal_per_program_served(T, monkeypatch):
    """j21's hang condition, on every AgentX UC bucket (32k-1M) at the served chunks T 512 / 1024 / 2048: the trip
    counts the row-packed union kernel gets from its prep (`arena_union_prep_t` flat, `arena_union_prep_t_seg` per
    CP-8 segment past CP_SEG_FROM_TOKENS; row_tp 1 and the TP split's 8) give the kernel's two LNC2 programs
    (`split_blocks_even`) equal counts at every block step, cover each block's own union (no slot of it skipped: the
    count of its slots that are not pads) and differ between steps (heterogeneous unions: block g keeps a window of
    its visible pools, of width 1/16 .. 1 by g). Below PREFILL_UNION_MIN_C (32k: the scan) every block runs the
    same count (TRIPS_UNIFORM)."""
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import split_blocks_even
    from merlin.serving.glm5_flash.service import settings as S

    monkeypatch.setattr(dsa, "_NONZERO", None)  # (the scatter compaction: the same union, CPU speed)
    monkeypatch.setattr(dsa, "_COMPACT_OVERRIDE", None)
    assert dsa.PREFILL_PROGS == 2
    nblk = T // 128
    progs = split_blocks_even(nblk, dsa.PREFILL_PROGS)
    z = torch.zeros(1, dtype=torch.int32)
    seg = dsa.cp_seg_pages(S.AGENTX_UC_ARENA_CP)
    seen = 0
    for C in S.AGENTX_UC_CONTEXT_BUCKETS:
        start = C - T - 1  # the bucket's deepest chunk (the last row's pool open)
        if not dsa.union_t_on(C):
            assert C < dsa.PREFILL_UNION_MIN_C and dsa.TRIPS_UNIFORM, C
            tr = dsa.arena_prefill_trips(torch.tensor([start], dtype=torch.int32), T, C, z, C).view(-1)
            assert (tr == tr[0]).all(), (C, tr)
            continue
        P = C // 4
        pos = (start + torch.arange(T)).to(torch.int32)
        for row_tp in (1, 8):
            if nblk % row_tp:
                continue
            st = torch.zeros(nblk, P, 16, dtype=torch.bfloat16)
            for g in range(nblk):  # mask block g: every 3rd pool of a window of width V / 2^(g % 5) at g / nblk
                V = (start + 1 + 128 * g) // 4
                w = max(64, V >> (g % 5))
                lo = (V - w) * g // nblk
                st[g, lo:lo + w:3, g % 16] = 1.0
            gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]
            if C <= dsa.CP_SEG_FROM_TOKENS:
                _, _, mid_t, _, trips = dsa.arena_union_prep_t(st.view(nblk * P, 16), pos, z, C, row_tp)
                parts = [(mid_t, trips, C // 2048)]
            else:
                _, segs = dsa.arena_union_prep_t_seg(st.view(nblk * P, 16), pos, C, seg, row_tp)
                assert len(segs) == -(-(C // 2048) // seg) > 1, C
                parts = [(mid_t, trips, mid_t.shape[0] // nblk) for _, mid_t, _, trips in segs]
            for mid_t, trips, UT in parts:
                tr = trips.view(-1).tolist()
                assert len(tr) == nblk and all(1 <= t <= UT for t in tr), (C, row_tp, tr)
                steps = [[tr[b] for b in p] for p in progs]
                assert all(s == steps[0] for s in steps), (C, row_tp, T, steps)  # equal at every block step
                slots = (mid_t.view(nblk, UT * 512) != nblk * P).sum(1)  # [mask block] union slots (not pads)
                need = [-(-int(slots[gof[b]]) // 512) for b in range(nblk)]
                assert all(t >= n for t, n in zip(tr, need)), (C, row_tp, tr, need)
                seen += len(set(tr)) > 1
    assert seen, "no chunk with unequal block counts: the pairing is untested"


# --------------------------------------------------------------------------------------------- (d) DMA forms
def test_kernel_dma_forms():
    import nki.isa as nisa

    q, lat, sel, pos = _kernel_inputs(128, 4096, 0, 2048, 8192, seed=3)
    seen, bad = [], []
    real = nisa.dma_copy

    def spy(dst, src, *a, **kw):
        for t in (src, dst):
            so, vo = getattr(t, "_scalar_offset", None), getattr(t, "_vector_offset", None)
            if vo is not None:
                bad.append("vector offset")
            if so is not None:
                seen.append(t)
                if t is dst or getattr(t, "_indirect_dim", 0) != 0 or kw.get("dge_mode") != nisa.dge_mode.hwdge:
                    bad.append("scalar offset form")
        return real(dst, src, *a, **kw)

    try:
        nisa.dma_copy = spy
        _run_kernel(q, lat, sel, pos, 0, 2048, 4096)
    finally:
        nisa.dma_copy = real
    assert seen and not bad, bad


# --------------------------------------------------------------------------------------------- (b) arena_forward
@pytest.fixture(scope="module")
def shard():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return dsa.shard_dsa(Checkpoint(MODEL_DIR), 3, 0, 8)


def _i32(v):
    return torch.tensor(v, dtype=torch.int32)


def _x(g, B, T):
    x = torch.randn(B, T, dsa.HIDDEN, generator=g)
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)


def _ref_attn_kernel(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp=1):
    """fp32 torch stand-in of dsa_prefill_attn_arena (same token set), for the slower emulations."""
    T = q_lat.shape[0]
    if sel.shape[-1] == 64:  # packed (`dsa.pack_pools`)
        sel = dsa.unpack_pools(sel.view(T, -1)).to(torch.bfloat16)
    if row_tp > 1:
        sel = dsa.split_unpermute(sel.view(T, -1), row_tp)
    C = n_sb * dsa.ARENA_PAGE
    lat = lat_sb.view(-1, 512)
    b0 = int(sb0[0, 0]) * dsa.ARENA_PAGE
    ctx = lat[b0:b0 + C].float()
    if ctx.shape[0] < C:
        ctx = torch.cat([ctx, ctx.new_zeros(C - ctx.shape[0], 512)])
    nvis, cnt = aux[:, 0], aux[:, 1]
    selp = sel.view(T, -1) > 0
    j = torch.arange(C // 4)
    code = selp.float() * 4 + torch.where(j[None] == nvis[:, None], cnt[:, None], torch.zeros(()))
    keep = (code[:, :, None] > torch.arange(4)[None, None]).reshape(T, C)
    lim = (trips.view(-1).repeat_interleave(128) * dsa.ARENA_PAGE)[:, None]
    keep &= torch.arange(C)[None] < lim
    lg = torch.einsum("thr,sr->ths", q_lat.float(), ctx).masked_fill(~keep[:, None, :], float("-inf"))
    return torch.einsum("ths,sr->thr", torch.softmax(lg, -1), ctx).to(torch.bfloat16)


def _check_step(w, ar, x, slots, base, start, nv, C, n, ik_all, ig_all, pos_rows, tag):
    """Run arena_forward (debug) and compare its valid rows with arena_reference on the post-step caches."""
    out = dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], slots, base, start, nv, C, n=n,
                            debug=True)
    B, T = x.shape[:2]
    ok = []
    for b in range(B):
        for t in range(T):
            if t < int(nv[b]):
                ok.append((b, t))
    bs = int(base[ok[0][0]])
    # the reference projects every row of the step (CPU GEMM rounding depends on the row count), then keeps the valid
    rows = x.reshape(B * T, -1)
    pos = torch.tensor([int(start[b]) + t for b in range(B) for t in range(T)], dtype=torch.int32)
    ref_y, ref_s, ref_sel = dsa.arena_reference(rows, w, ar["lat"][bs:bs + C], ar["pk"][bs // 4:bs // 4 + C // 4], pos,
                                                C)
    keep = [b * T + t for b, t in ok]
    ref_y, ref_s, ref_sel = ref_y[keep], ref_s[keep], ref_sel[keep]
    y = torch.stack([out["y"][b, t] for b, t in ok])
    if T == 1:
        sel = torch.stack([out["poolsel"][b, 0] for b, t in ok]).bool()
        s = torch.stack([out["scores"][b, 0] for b, t in ok])
    else:
        sel = out["poolsel"][0, :len(ok)].bool()
        s = out["scores"].reshape(T, -1)[:len(ok)]
    srel = _rel(s, ref_s)
    diff = (sel != ref_sel).any(-1).nonzero().view(-1).tolist()
    yrel = _rel(y, ref_y)
    print(tag, dict(rows=len(ok), y_rel=yrel, s_rel=srel, sel_diff_rows=len(diff)), flush=True)
    assert srel <= 1e-5, (tag, srel)
    assert len(diff) <= max(1, len(ok) // 200), (tag, diff[:10])  # near ties only (fp32 sum order)
    assert yrel <= 1.2e-2, (tag, yrel)
    return out


def test_arena_forward_prefill_decode(shard):
    w = shard
    g = torch.Generator().manual_seed(4242)
    ntok, slots = 16384, 3
    ar = {k: v for k, v in dsa.new_arena(ntok, slots).items()}
    ar["lat"].normal_(generator=g)  # garbage everywhere (stale contents must never be read)
    ar["pk"].normal_(generator=g)
    ar["rik"].normal_(generator=g)
    ar["rig"].normal_(generator=g)
    base, slot = 4096, 1
    ik_all, ig_all = [], []
    # prefill chunk 0 (2048 rows) and chunk 1 (1498 valid rows: the last pool stays open), bucket C 4096
    for start, nv in ((0, 2048), (2048, 1498)):
        x = _x(g, 1, 2048)
        _, latent, _, k_i, g_i, _ = dsa.project(x.view(2048, -1), w)
        _check_step(w, ar, x, _i32([slot]), _i32([base]), _i32([start]), _i32([nv]), 4096, 1, ik_all, ig_all, None,
                    f"prefill@{start}")
        assert torch.equal(ar["lat"][base + start:base + start + nv], latent[:nv])  # the latent rows, bitwise
        ik_all.append(k_i[:nv])
        ig_all.append(g_i[:nv])
    ik = torch.cat(ik_all)
    ig = torch.cat(ig_all)
    L = ik.shape[0]  # 3546
    full = L // 4
    want = dsa.pool_keys(ik[:full * 4].view(1, full * 4, 128), ig[:full * 4].view(1, full * 4, 128), w["idx_ape"])
    assert torch.equal(ar["pk"][base // 4:base // 4 + full], want[0].to(torch.bfloat16))  # complete pools, bitwise
    for p in range(L - dsa.RING, L):  # the ring holds the last RING prompt positions
        assert torch.equal(ar["rik"][slot, p % dsa.RING], ik[p]) and torch.equal(ar["rig"][slot, p % dsa.RING], ig[p])
    # decode, one row per request: the request at L (completes nothing: pool 886 = 3544..3547) + a padded row
    x = _x(g, 2, 1)
    _check_step(w, ar, x, _i32([slot, 0]), _i32([base, 0]), _i32([L, 0]), _i32([1, 0]), 4096, 1, None, None, None,
                "decode n1")
    _, _, _, k1, g1, _ = dsa.project(x[0].view(1, -1), w)
    ik = torch.cat([ik, k1])
    ig = torch.cat([ig, g1])
    # the MTP verify grouping: 4 rows of the request at L + 1 .. L + 4 (pool 886 completes at row 0) + a padded block
    x = _x(g, 8, 1)
    _check_step(w, ar, x, _i32([slot] * 4 + [0] * 4), _i32([base] * 4 + [0] * 4), _i32([L + 1 + r for r in range(4)]
                + [0] * 4), _i32([1] * 4 + [0] * 4), 4096, 4, None, None, None, "verify n4")
    _, _, _, k4, g4, _ = dsa.project(x[:4].view(4, -1), w)
    ik = torch.cat([ik, k4])
    ig = torch.cat([ig, g4])
    assert ik.shape[0] == 3551
    want = dsa.pool_keys(ik[3544:3548].view(1, 4, 128), ig[3544:3548].view(1, 4, 128), w["idx_ape"])[0]
    assert torch.equal(ar["pk"][base // 4 + 886], want[0].to(torch.bfloat16))  # pool 886: 2 prompt + 2 decode tokens
    for p in range(3551 - dsa.RING, 3551):  # the ring after the verify
        assert torch.equal(ar["rik"][slot, p % dsa.RING], ik[p])


# --------------------------------------------------------------------------------------------- (e) exact pieces
@pytest.mark.parametrize("B,P,ties", [(4, 2048, 0), (8, 4096, 9), (3, 1536, 600), (2, 8192, 1), (5, 1000, 40)])
def test_lift_tie_rule_equals_cumsum(B, P, ties):
    """`_topk_exact_lift` selects the same set as `_topk_exact` (designed exact ties around the 512-th, -0.0 / +0.0,
    -inf invisible pools, rows with few visible pools)."""
    g = torch.Generator().manual_seed(B * P + ties)
    for rep in range(6):
        sc = torch.randn(B, 1, P, generator=g)
        if ties:
            kth_val = torch.sort(sc[..., :], dim=-1, descending=True).values[..., 505:506]
            idx = torch.randint(0, P, (B, 1, ties), generator=g)
            sc.scatter_(-1, idx, kth_val.expand(B, 1, ties))
        sc[..., :7] = 0.0
        sc[..., 7:9] = -0.0
        pos = torch.randint(0, 4 * P, (B, 1), generator=g).to(torch.int32)
        pos[0, 0] = 4 * P - 1
        a = dsa.select_pools(sc, pos)
        b = dsa.select_pools(sc, pos, tie="lift")
        assert torch.equal(a, b), (rep, (a != b).sum())


def test_page_gather_equals_row_gather():
    g = torch.Generator().manual_seed(5)
    pk = torch.randn(8192 // 4 * 8, 128, generator=g).to(torch.bfloat16)  # 8 pages of 512 pools
    base = torch.tensor([2048, 6 * 2048], dtype=torch.int32)
    for P in (512, 1024, 2048, 300):
        got = dsa.arena_pk_ctx(pk, base, P)
        idx = torch.clamp((base // 4).long()[:, None] + torch.arange(P)[None], max=pk.shape[0] - 1)
        want = pk[idx]
        # rows inside the arena are exact; past its end the page gather repeats the last page (garbage, invisible)
        inside = (base // 4).long()[:, None] + torch.arange(P)[None] < pk.shape[0]
        assert torch.equal(got[inside], want[inside]), P


def test_kernel_reads_gathered_u8_mask_in_place():
    """row_tp > 1: the mask in the TP split's gathered (rank, block, row) order, uint8, read in place = the chunk-order
    bf16 mask's output, bit for bit."""
    T, C, start, base, ntok = 512, 8192, 2048, 2048, 16384
    q, lat, sel, pos = _kernel_inputs(T, C, start, base, ntok, seed=77)
    o_ref, trips = _run_kernel(q, lat, sel, pos, start, base, C)
    tp = 4  # 4 blocks: rank r owns block r
    nsb = C // dsa.ARENA_PAGE
    rows = [r for rk in range(tp) for r in dsa.split_rows(T, tp, rk)]  # gathered order
    g = sel[torch.tensor(rows)].to(torch.uint8).contiguous()
    aux = dsa.prefill_select_aux(pos.view(1, T).to(torch.int32))[0].contiguous()
    o = dsa._ARENA_PREFILL[dsa.PREFILL_PROGS](q.contiguous(), lat.view(ntok // dsa.ARENA_PAGE, -1), g.view(T * nsb, 512),
                                              aux, trips, torch.tensor([[base // dsa.ARENA_PAGE]], dtype=torch.int32),
                                              n_sb=nsb, row_tp=tp)
    assert torch.equal(o, o_ref)


@pytest.mark.parametrize("T,start,nv", [(256, 6144, 200), (512, 6144 + 1536, 512)])
def test_arena_forward_row_split_emulated(shard, T, start, nv, monkeypatch):
    """AgentX stage 1b: a small chunk (T < 128 tp rows, the small prefill buckets) splits the front by rows (rank r:
    rows r, r + tp, ...); the gathered rank-major mask is put back in chunk order: y and the mask bitwise the unsplit
    forward's, the caches equal. (The own rows' q_idx is taken from the all-row projection here: a CPU bf16 GEMM over
    a row subset rounds differently, which would move near-tie selections; this test checks the bookkeeping.)"""
    proj = dsa.project

    def project_all_rows(x2, w_, idx_rows=None):
        q, lat, q_idx, ik, ig, wts = proj(x2, w_)
        return q, lat, (q_idx if idx_rows is None else q_idx.index_select(0, idx_rows)), ik, ig, wts

    monkeypatch.setattr(dsa, "project", project_all_rows)
    w = shard
    g = torch.Generator().manual_seed(T)
    tp, C, base, slot = 8, 8192, 2048, 1
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(torch.bfloat16)
    x = _x(g, 1, T)
    args = (_i32([slot]), _i32([base]), _i32([start]), _i32([nv]), C)

    def run(own=None, gather=None):
        ar = {k: v.clone() for k, v in ar0.items()}
        out = dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                mask_gather=gather, debug=True)
        return out, ar

    payloads = []

    def record(t):
        payloads.append(t.clone())
        return torch.cat([t] * tp)

    for r in range(tp):
        run(torch.arange(r, T, tp, dtype=torch.int32), record)
    full = torch.cat(payloads)
    out_s, ar_s = run(torch.arange(0, T, tp, dtype=torch.int32), lambda t: full)
    out_u, ar_u = run()
    assert torch.equal(out_s["poolsel"][0].bool()[:nv], out_u["poolsel"][0].bool()[:nv])
    assert torch.equal(out_s["y"][0, :nv], out_u["y"][0, :nv])
    for k in ar_u:
        assert torch.equal(ar_s[k], ar_u[k]), k


def test_arena_forward_tp_split_emulated(shard):
    """The engine's TP split of the prefill front (own interleaved rows, the bf16 0 / 1 mask all-gathered and read by
    the kernel in the gathered order) on 8 emulated ranks (fresh copies of the same caches; the all-gather answered by
    the concatenation of every rank's payload): y bitwise the unsplit forward's, the same mask."""
    w = shard
    g = torch.Generator().manual_seed(99)
    T, tp, C, start, nv, base, slot = 1024, 8, 8192, 6144, 1000, 2048, 1
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(torch.bfloat16)
    x = _x(g, 1, T)
    args = (_i32([slot]), _i32([base]), _i32([start]), _i32([nv]), C)

    def run(own=None, gather=None):
        ar = {k: v.clone() for k, v in ar0.items()}
        out = dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                mask_gather=gather, debug=True)
        return out, ar

    payloads = []

    def record(t):
        payloads.append(t.clone())
        return torch.cat([t] * tp)  # a placeholder (this pass only collects the payload)

    for r in range(tp):
        run(torch.tensor(dsa.split_rows(T, tp, r), dtype=torch.int32), record)
    full = torch.cat(payloads)
    out_s, ar_s = run(torch.tensor(dsa.split_rows(T, tp, 0), dtype=torch.int32), lambda t: full)
    out_u, ar_u = run()
    assert torch.equal(out_s["poolsel"][0].bool()[:nv], out_u["poolsel"][0].bool()[:nv])
    assert torch.equal(out_s["y"][0, :nv], out_u["y"][0, :nv])
    for k in ar_u:
        assert torch.equal(ar_s[k], ar_u[k]), k


@pytest.mark.parametrize("tp", [1, 4])
def test_kernel_reads_packed_mask(tp):
    """The bit-packed mask (`pack_pools`: 64 bf16 values per row and superblock, unpacked in the kernel), in chunk or
    gathered order = the chunk-order bf16 mask's output, bit for bit; pack / unpack round trip."""
    T, C, start, base, ntok = 512, 8192, 2048, 2048, 16384
    q, lat, sel, pos = _kernel_inputs(T, C, start, base, ntok, seed=78)
    o_ref, trips = _run_kernel(q, lat, sel, pos, start, base, C)
    assert torch.equal(dsa.unpack_pools(dsa.pack_pools(sel)), sel)
    nsb = C // dsa.ARENA_PAGE
    rows = [r for rk in range(tp) for r in dsa.split_rows(T, tp, rk)] if tp > 1 else list(range(T))
    pk = dsa.pack_pools(sel[torch.tensor(rows)]).contiguous()
    aux = dsa.prefill_select_aux(pos.view(1, T).to(torch.int32))[0].contiguous()
    o = dsa._ARENA_PREFILL[dsa.PREFILL_PROGS](q.contiguous(), lat.view(ntok // dsa.ARENA_PAGE, -1),
                                              pk.view(T * nsb, 64), aux, trips,
                                              torch.tensor([[base // dsa.ARENA_PAGE]], dtype=torch.int32),
                                              n_sb=nsb, row_tp=tp)
    assert torch.equal(o, o_ref)
