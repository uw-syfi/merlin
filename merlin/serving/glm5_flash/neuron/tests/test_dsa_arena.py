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
