"""CPU tests (no device) of the AgentX stage-3a CP-striped DSA arena (`dsa` section "the CP-striped arena").

(a) `cp_merge_select` is exact: over random score sets with heavy exact ties (integer-valued scores), split over W
    stripes by the arena's pool interleave, the local top-512 (`cp_local_select`) + merge equals `select_pools` on the
    whole row, at W 8 and 4, rows with <= 512 visible pools, rows whose visible pools sit on one stripe;
(b) an 8-rank emulation (threads with barrier collectives) of `arena_forward` with coll: a decode step (B 8 = 2
    requests x 4 rows) and a prefill chunk on a striped arena equal the replicated arena's (`arena_forward` without
    coll on the logical arena): pool selections identical (designed exact ties around the 512th score included), o_proj
    partials close (rel <= 1e-2), caches written to the owning rank's pages only (the striped arena equals the striped
    replicated arena), and every rank's result is identical across two runs (determinism);
(c) the 64-head kernel with statistics (`dsa_decode_nki.dsa_decode_tkg_lse`) under the NKI simulator against
    `decode_lse_reference` (skipped without nki).
Kernels in (b) run through their reference overrides (`decode_lse_reference`, a torch prefill attention, torch
compaction)."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

W = 8


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# ------------------------------------------------------------------------------------------------ (a) exact merge
def _split_select(sc, pos, cp):
    """Global selection of sc [B, P] through the CP path: per stripe the local top-512, then the merge."""
    B, P = sc.shape
    n_loc = -(-P // (dsa.PK_PAGE * cp))
    Pl = n_loc * dsa.PK_PAGE
    nvis = torch.div(pos + 1, dsa.KPOOL, rounding_mode="floor")
    cs, cj = [], []
    for r in range(cp):
        gidx = dsa.cp_local_pool_index(n_loc, torch.full((B,), r, dtype=torch.int32), cp)
        loc = torch.where(gidx < P, sc.gather(1, gidx.clamp(max=P - 1).long()), torch.zeros(B, Pl))
        lsel = dsa.cp_local_select(loc, gidx, nvis)
        sel, _ = dsa.compact_reference(lsel)
        si = sel.clamp(min=0).long()
        cs.append(torch.where(sel >= 0, loc.gather(1, si), torch.full((B, 512), float("-inf"))))
        cj.append(torch.where(sel >= 0, gidx.gather(1, si).float(), torch.full((B, 512), dsa._CP_BIG)))
    gs, gj = torch.cat(cs, 1), torch.cat(cj, 1)
    keep = dsa.cp_merge_select(gs, gj)
    out = torch.zeros(B, P, dtype=torch.bool)
    for b in range(B):
        idx = gj[b][keep[b]].long()
        out[b, idx] = True
    return out


@pytest.mark.parametrize("cp", [8, 4])
@pytest.mark.parametrize("levels", [3, 40, 0])
def test_merge_exact_ties(cp, levels):
    g = torch.Generator().manual_seed(cp * 100 + levels)
    B, P = 12, 16384
    if levels:  # integer scores from a few levels: thousands of exact ties at the k-th value
        sc = torch.randint(0, levels, (B, P), generator=g).float() * 0.25 - 1.0
    else:
        sc = torch.randn(B, P, generator=g)
        sc[:, ::7] = 0.5  # one heavily tied value
        sc[:, 5::11] = -0.0
    pos = torch.tensor([4 * P - 1, 4 * P - 2, 4096, 2047, 2043, 3 * P, 4 * 600, 4 * 513 + 1, 4 * 512 - 1, 9000, 4 * P - 4,
                        4 * 2048 + 3], dtype=torch.int32)
    ref = dsa.select_pools(sc.view(B, 1, P), pos.view(B, 1))[:, 0]
    got = _split_select(sc, pos, cp)
    assert torch.equal(got, ref), [(b, int((got[b] ^ ref[b]).sum())) for b in range(B)]
    assert int(ref.sum(1).max()) <= 512


def test_merge_one_stripe():
    """Every high score on one stripe (the local top-512 of that rank = the global top-512)."""
    B, P = 4, 8192
    sc = torch.randn(B, P) - 10.0
    j = torch.arange(P)
    on2 = ((j // 512) % W) == 2
    sc[:, on2] = 5.0 + torch.randn(B, int(on2.sum())) * 0.0  # all tied, all on rank 2
    pos = torch.full((B,), 4 * P - 1, dtype=torch.int32)
    ref = dsa.select_pools(sc.view(B, 1, P), pos.view(B, 1))[:, 0]
    assert torch.equal(_split_select(sc, pos, W), ref)


# ------------------------------------------------------------------------------------------------ (b) emulation
class _Coll:
    """Barrier collectives for `world` threads: all-gather / reduce-scatter (sum, fixed rank order) along dim 0."""

    def __init__(self, world):
        self.world, self.bar, self.buf = world, threading.Barrier(world), [None] * world

    def ag(self, r):
        def f(x):
            self.bar.wait()
            self.buf[r] = x.clone()
            self.bar.wait()
            out = torch.cat(self.buf, 0)
            self.bar.wait()
            return out
        return f

    def rs(self, r):
        def f(x):
            self.bar.wait()
            self.buf[r] = x.clone()
            self.bar.wait()
            n = x.shape[0] // self.world
            tot = self.buf[0][r * n:(r + 1) * n].clone()
            for k in range(1, self.world):
                tot = tot + self.buf[k][r * n:(r + 1) * n]
            self.bar.wait()
            return tot
        return f


def _weights(Hl, rank, g_seed=7):
    """Random DSA weights with the real shapes (all 64 heads drawn once; rank's heads sliced)."""
    g = torch.Generator().manual_seed(g_seed)
    bf = torch.bfloat16
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(bf)  # noqa: E731
    full = {"q_a": r(1536, 4096), "q_a_norm": (1 + r(1536, sc=0.1).float()).to(bf), "q_b": r(64 * 256, 1536, sc=0.03),
            "kv_a": r(512, 4096), "kv_a_norm": (1 + r(512, sc=0.1).float()).to(bf), "kv_b": r(64, 512, 512, sc=0.05),
            "o": r(4096, 64 * 256), "idx_wq": r(4096, 1536, sc=0.03), "idx_kg": r(256, 4096),
            "idx_wp": r(32, 4096, sc=0.05), "idx_kn_w": (1 + r(128, sc=0.1).float()).to(bf), "idx_kn_b": r(128, sc=0.1),
            "idx_ape": torch.randn(4, 128, generator=g) * 0.1}
    h0 = rank * Hl
    w = {k: full[k] for k in ("q_a", "q_a_norm", "kv_a", "kv_a_norm", "idx_wq", "idx_kg", "idx_wp", "idx_kn_w",
                              "idx_kn_b", "idx_ape")}
    w["q_b"] = full["q_b"][h0 * 256:(h0 + Hl) * 256].contiguous()
    w["w_uk"] = full["kv_b"][h0:h0 + Hl, :256].contiguous()
    w["w_uv"] = full["kv_b"][h0:h0 + Hl, 256:].contiguous()
    w["o"] = full["o"][:, h0 * 256:(h0 + Hl) * 256].contiguous()
    return w


def _stripe(t, cp, page):
    """A logical arena tensor [N, D] -> per rank its physical stripe [N / cp, D] (logical page p -> rank p % cp)."""
    n = t.shape[0] // page
    v = t.view(n // cp, cp, page, *t.shape[1:])
    return [v[:, r].reshape(-1, *t.shape[1:]).clone() for r in range(cp)]


def _prefill_ref_kernel(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp=1):
    T, Hl, R = q_lat.shape
    C = n_sb * dsa.ARENA_PAGE
    s0 = int(sb0.view(-1)[0])
    lat = lat_sb[s0:s0 + n_sb].reshape(C, R).float()
    m = dsa.unpack_pools(sel.view(T, -1)) if sel.shape[1] * 8 == dsa.PK_PAGE else sel.view(T, -1) > 0
    if row_tp > 1:
        m = dsa.split_unpermute(m, row_tp)
    nvis = aux[:, 0].long()
    cnt = aux[:, 1].long()
    pos = nvis * 4 + cnt - 1
    tm = dsa.token_mask(m.view(1, T, -1), pos.view(1, T).to(torch.int32), C)[0]
    lg = torch.einsum("thr,sr->ths", q_lat.float(), lat).masked_fill(~tm[:, None, :], float("-inf"))
    return torch.einsum("ths,sr->thr", torch.softmax(lg, -1), lat).to(q_lat.dtype)


@pytest.fixture
def overrides():
    prev = (dsa.use_decode_kernel(lambda *a: dsa.decode_lse_reference(*a)[0]),
            dsa.use_decode_lse_kernel(dsa.decode_lse_reference), dsa.use_compact(dsa.compact_reference),
            dsa.use_arena_prefill_kernel(_prefill_ref_kernel), dsa.use_cp_select(dsa.CP_SELECT_REF))
    cp0 = dsa.ARENA_CP
    dsa.ARENA_CP = W
    yield
    dsa.use_decode_kernel(prev[0])
    dsa.use_decode_lse_kernel(prev[1])
    dsa.use_compact(prev[2])
    dsa.use_arena_prefill_kernel(prev[3])
    dsa.use_cp_select(prev[4])
    dsa.ARENA_CP = cp0


def _run_ranks(fn):
    out = [None] * W
    err = []

    def go(r):
        try:
            torch.set_num_threads(2)
            out[r] = fn(r)
        except BaseException as e:  # noqa: BLE001
            err.append((r, e))
            raise

    th = [threading.Thread(target=go, args=(r,)) for r in range(W)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not err, err
    return out


def _arena(ntok_logical, seed, ties=None):
    g = torch.Generator().manual_seed(seed)
    ar = dsa.new_arena(ntok_logical, 5)
    ar["lat"] = (torch.randn(ar["lat"].shape, generator=g) * 0.5).to(torch.bfloat16)
    ar["pk"] = torch.randn(ar["pk"].shape, generator=g).to(torch.bfloat16)
    ar["rik"] = torch.randn(ar["rik"].shape, generator=g).to(torch.bfloat16)
    ar["rig"] = torch.randn(ar["rig"].shape, generator=g).to(torch.bfloat16)
    return ar


def _case(kind, seed=3):
    Hl = 64 // W
    S = dsa.stripe(W)
    C = 65536
    NL = 2 * S + 2 * C  # logical arena: scratch stripe, request A at S, request B at S + C (+ room)
    NL = -(-NL // S) * S
    ar = _arena(NL, seed)
    g = torch.Generator().manual_seed(seed + 1)
    if kind == "decode":
        bases = [S] * 4 + [S + C] * 4
        posA, posB = C - 7, C // 2 + 5
        start = [posA + i for i in range(4)] + [posB + i for i in range(4)]
        slots = [1] * 4 + [3] * 4
        nv = [1] * 8
        B, T = 8, 1
        # designed exact ties: copy one pooled key over 64 pools of request A spread over every stripe
        P = (posA + 1) // 4
        src = S // 4 + 1234
        tgt = S // 4 + torch.linspace(5, P - 50, 64).long()
        ar["pk"][tgt] = ar["pk"][src].clone()
    else:
        bases, start, slots, nv = [S + C], [C - 4096], [2], [2000]
        B, T = 1, 2048
    x = torch.randn(B, T, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return dict(Hl=Hl, C=C, ar=ar, x=x, base=i32(bases), start=i32(start), slots=i32(slots), nv=i32(nv), B=B, T=T,
                n=4 if kind == "decode" else 1)


def _replicated(c):
    def one(r):
        w = _weights(c["Hl"], r)
        ar = {k: v.clone() for k, v in c["ar"].items()}
        out = dsa.arena_forward(c["x"], w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], c["slots"], c["base"],
                                c["start"], c["nv"], c["C"], n=c["n"], debug=True)
        return out, ar
    return [one(r) for r in range(W)]


def _striped(c):
    coll = _Coll(W)
    stripes = {k: _stripe(c["ar"][k], W, dsa.ARENA_PAGE if k == "lat" else dsa.PK_PAGE) for k in ("lat", "pk")}

    def one(r):
        w = _weights(c["Hl"], r)
        lat, pk = stripes["lat"][r].clone(), stripes["pk"][r].clone()
        rik, rig = c["ar"]["rik"].clone(), c["ar"]["rig"].clone()
        out = dsa.arena_forward(c["x"], w, lat, pk, rik, rig, c["slots"], c["base"] + r, c["start"], c["nv"], c["C"],
                                n=c["n"], debug=True, coll=(coll.ag(r), coll.rs(r)))
        return out, {"lat": lat, "pk": pk, "rik": rik, "rig": rig}
    return _run_ranks(one)


def test_cp_decode_equals_replicated(overrides):
    c = _case("decode")
    rep = _replicated(c)
    cps = _striped(c)
    cps2 = _striped(c)
    P = c["C"] // 4
    for r in range(W):
        (o_r, ar_r), (o_c, ar_c) = rep[r], cps[r]
        # selection: the CP merge's kept candidates of row b (global indices) == the replicated mask
        keep, gj = o_c["keep_all"], o_c["gj"]
        for b in range(c["B"]):
            got = torch.zeros(P, dtype=torch.bool)
            got[gj[b][keep[b]].long()] = True
            assert torch.equal(got, o_r["poolsel"][b, 0]), (r, b, int((got ^ o_r["poolsel"][b, 0]).sum()))
        e = _rel(o_c["y"], o_r["y"])
        assert e <= 1e-2, (r, e)
        # caches: the striped arena after the step == the stripes of the replicated arena after the step
        for k, page in (("lat", dsa.ARENA_PAGE), ("pk", dsa.PK_PAGE)):
            assert torch.equal(ar_c[k][page:], _stripe(ar_r[k], W, page)[r][page:]), (r, k)  # (page 0: scratch)
        assert torch.equal(ar_c["rik"], ar_r["rik"]) and torch.equal(ar_c["rig"], ar_r["rig"])
        assert torch.equal(o_c["y"], cps2[r][0]["y"]), r  # determinism
    print("cp decode rel max", max(_rel(cps[r][0]["y"], rep[r][0]["y"]) for r in range(W)))


def test_cp_decode_select_kernel_route_equals_torch(overrides, monkeypatch):
    """uc-c1 plan 5: `cp_decode` with CP_SELECT "nki" (the select kernels' contract, through the reference hook) and
    "torch" (the reference functions inline): the same selections, outputs and caches, bit for bit, on every rank."""
    c = _case("decode")
    assert dsa.cp_select_uses_kernel(c["B"], dsa.cp_local_pages(c["C"], W) * dsa.PK_PAGE, W)
    nki = _striped(c)
    monkeypatch.setattr(dsa, "CP_SELECT", "torch")
    ref = _striped(c)
    for r in range(W):
        (o_k, ar_k), (o_t, ar_t) = nki[r], ref[r]
        for k in ("lsel", "keep_all", "y", "o_lat"):
            assert torch.equal(o_k[k], o_t[k]), (r, k)
        for k in ar_k:
            assert torch.equal(ar_k[k], ar_t[k]), (r, k)


def test_cp_prefill_equals_replicated(overrides):
    c = _case("prefill")
    rep = _replicated(c)
    cps = _striped(c)
    for r in range(W):
        (o_r, ar_r), (o_c, ar_c) = rep[r], cps[r]
        assert torch.equal(o_c["poolsel"], o_r["poolsel"]), r
        e = _rel(o_c["y"], o_r["y"])
        assert e <= 1e-3, (r, e)
        for k, page in (("lat", dsa.ARENA_PAGE), ("pk", dsa.PK_PAGE)):
            assert torch.equal(ar_c[k][page:], _stripe(ar_r[k], W, page)[r][page:]), (r, k)  # (page 0: scratch)


def _prefill_lse_ref_kernel(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp=1):
    """`dsa_prefill_attn_arena_lse`'s semantics in fp32 (one context segment of n_sb superblocks)."""
    T, Hl, R = q_lat.shape
    C = n_sb * dsa.ARENA_PAGE
    lat = lat_sb[:n_sb].reshape(C, R).float()
    m = dsa.unpack_pools(sel.view(T, -1)) if sel.shape[1] * 8 == dsa.PK_PAGE else sel.view(T, -1) > 0
    if row_tp > 1:
        m = dsa.split_unpermute(m, row_tp)
    nv = aux[:, 0].long()
    cnt = aux[:, 1].long()
    j = torch.arange(C // 4)
    tail = (j[None, :] == nv[:, None])  # the open pool, relative to the segment
    i4 = torch.arange(4)
    tm = (m[:, :, None] | (tail[:, :, None] & (i4[None, None, :] < cnt[:, None, None]))).reshape(T, C)
    tr = trips.view(-1).repeat_interleave(128)[:T]
    tm &= torch.arange(C)[None, :] < (tr[:, None] * dsa.ARENA_PAGE)
    lg = torch.einsum("thr,sr->ths", q_lat.float(), lat).masked_fill(~tm[:, None, :], float("-inf"))
    has = tm.any(1)
    mx = torch.where(has[:, None], lg.max(-1).values, torch.full((T, Hl), -1e30))
    e = torch.exp(lg - mx[..., None]).nan_to_num(0.0)
    den = torch.where(has[:, None], e.sum(-1), torch.ones(T, Hl))
    o = torch.einsum("ths,sr->thr", e, lat) / den[..., None]
    return o.to(q_lat.dtype), torch.stack([mx, den], 1)


def test_cp_prefill_segmented_equals_replicated(overrides):
    """Segments of 16,384 logical tokens from 32,768: the 64k context in 4 segments, combined by log-sum-exp."""
    prev = dsa.use_arena_prefill_lse_kernel(_prefill_lse_ref_kernel)
    seg0 = (dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS)
    dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = 32768, 16384
    try:
        c = _case("prefill")
        rep = _replicated(c)
        cps = _striped(c)
    finally:
        dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = seg0
        dsa.use_arena_prefill_lse_kernel(prev)
    for r in range(W):
        (o_r, ar_r), (o_c, ar_c) = rep[r], cps[r]
        assert torch.equal(o_c["poolsel"], o_r["poolsel"]), r
        e = _rel(o_c["y"], o_r["y"])
        assert e <= 1e-2, (r, e)
        for k, page in (("lat", dsa.ARENA_PAGE), ("pk", dsa.PK_PAGE)):
            assert torch.equal(ar_c[k][page:], _stripe(ar_r[k], W, page)[r][page:]), (r, k)


def _union_t_ref_kernel(q_lat, lat_sb, sel_p, aux, trips, ids_t, mid_t, n_sb, row_tp=1, lse=True):
    """`dsa_prefill_attn_union_t(_lse)`'s semantics in fp32: per 128-row block the tiles' slots (pool rows ids_t, mask
    rows mid_t of the row-packed mask), the open-tail keys of the row's open slot, up to trips[b] tiles."""
    T, Hl, R = q_lat.shape
    nblk, UT = T // 128, n_sb
    rows = lat_sb.reshape(-1, 4 * R).float()
    o = torch.zeros(T, Hl, R)
    st = torch.zeros(T, 2, Hl)
    for b in range(nblk):
        g = (b % row_tp) * (nblk // row_tp) + b // row_tp
        ids = ids_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(-1).long()
        mid = mid_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(-1).long()
        v = sel_p[mid].to(torch.int32)  # [S, 16]
        bits = torch.stack([(v >> j) & 1 for j in range(8)], -1).reshape(-1, 128).t() > 0  # [128 rows, S]
        S = ids.shape[0]
        rr = slice(b * 128, (b + 1) * 128)
        slot = torch.arange(S)
        tail = (slot[None, :] == aux[rr, 0].long()[:, None])[:, :, None] & \
            (torch.arange(4)[None, None, :] < aux[rr, 1].long()[:, None, None])
        keep = (bits[:, :, None] | tail) & (slot < int(trips[b, 0]) * 512)[None, :, None]
        keys = rows[ids].view(S * 4, R)
        lg = torch.einsum("thr,sr->ths", q_lat[rr].float(), keys).masked_fill(~keep.reshape(128, 1, S * 4),
                                                                              float("-inf"))
        has = keep.reshape(128, -1).any(1)
        mx = torch.where(has[:, None], lg.max(-1).values, torch.full((128, Hl), -1e30))
        e = torch.exp(lg - mx[..., None]).nan_to_num(0.0)
        den = torch.where(has[:, None], e.sum(-1), torch.ones(128, Hl))
        o[rr] = torch.einsum("ths,sr->thr", e, keys) / den[..., None]
        st[rr] = torch.stack([mx, den], 1)
    o = o.to(q_lat.dtype)
    return (o, st) if lse else o


def test_cp_prefill_segmented_union_t_equals_scan(overrides, monkeypatch):
    """Issue #74: the segmented CP prefill (8 emulated ranks, the TP-split front) with GLM_DSA_PREFILL_UNION's
    row-packed form (`pack_rows_t` all-gathered, per segment `arena_union_prep_t` + the union LSE kernel's fp32
    semantics) equals the scan form on every rank: the same mask (debug unpack), y within 1e-2 (rel), deterministic."""
    prev = dsa.use_arena_prefill_lse_kernel(_prefill_lse_ref_kernel)
    seg0 = (dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS)
    dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = 32768, 16384
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    try:
        c = _case("prefill")
        scan = _striped(c)
        prev_u = dsa.use_arena_union_t_kernel(_union_t_ref_kernel)
        try:
            uni = _striped(c)
            uni2 = _striped(c)
        finally:
            dsa.use_arena_union_t_kernel(prev_u)
    finally:
        dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = seg0
        dsa.use_arena_prefill_lse_kernel(prev)
    for r in range(W):
        (o_s, _), (o_u, _) = scan[r], uni[r]
        assert torch.equal(o_u["poolsel"], o_s["poolsel"]), r
        e = _rel(o_u["y"], o_s["y"])
        assert e <= 1e-2, (r, e)
        assert torch.equal(o_u["y"], uni2[r][0]["y"]), r


# ------------------------------------------------------------------------------------------------ (c) the kernel
def _has_nki():
    try:
        import nki  # noqa: F401
        return dsa._DECODE_LSE is not None
    except ImportError:
        return False


@pytest.mark.skipif(not _has_nki(), reason="nki simulator not available")
@pytest.mark.parametrize("B,H", [(4, 64), (16, 8), (2, 64)])
def test_lse_kernel_sim(B, H):
    g = torch.Generator().manual_seed(B * 7 + H)
    ntok = 8 * 2048
    lat = (torch.randn(ntok, 512, generator=g) * 0.5).to(torch.bfloat16)
    q = (torch.randn(B, H, 512, generator=g) * 0.05).to(torch.bfloat16)
    sel = torch.full((B, 512), -1, dtype=torch.int32)
    keep = torch.zeros(B, 512, dtype=torch.bool)
    for b in range(B):
        k = [0, 37, 512, 200][b % 4]
        sel[b, :k] = torch.randperm(ntok // 4 - 10, generator=g)[:k].sort().values.int()
        keep[b, :k] = torch.rand(k, generator=g) < 0.8
    pb = torch.zeros(B)
    trow = torch.tensor([float(7 + b) for b in range(B)])
    tcnt = torch.tensor([float([0, 1, 2, 3][b % 4]) for b in range(B)])
    tcnt[0] = 2.0  # row 0 has no selected key: its tail
    args = dsa.decode_kernel_args_cp(q, lat, pb, sel, keep, trow, tcnt)
    o, st = dsa._DECODE_LSE[dsa.DECODE_PROGS](*args)
    o_ref, st_ref = dsa.decode_lse_reference(*args)
    has = (keep & (sel >= 0)).any(1) | (tcnt > 0)  # a row without any key: garbage o, lse ~ -1e30 (weight 0)
    assert bool(torch.isfinite(o.float()).all())
    assert _rel(o.float()[has], o_ref.float()[has]) <= 1e-2, _rel(o.float()[has], o_ref.float()[has])
    lse = (torch.log(st[1]) - st[0]).view(B, H)
    lse_ref = (torch.log(st_ref[1]) - st_ref[0]).view(B, H)
    assert float((lse - lse_ref)[has].abs().max()) <= 1e-3, float((lse - lse_ref)[has].abs().max())
    assert bool((lse[~has] < -1e29).all())


_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.ops.dsa_decode_nki import dsa_decode_tkg_lse
B, H = int(sys.argv[2]), int(sys.argv[3])
g = torch.Generator().manual_seed(B * 7 + H)
ntok = 64 * 2048
lat = (torch.randn(ntok, 512, generator=g) * 0.5).to(torch.bfloat16)
q = (torch.randn(B, H, 512, generator=g) * 0.05).to(torch.bfloat16)
sel = torch.full((B, 512), -1, dtype=torch.int32)
keep = torch.zeros(B, 512, dtype=torch.bool)
for b in range(B):
    k = [512, 37, 300, 200][b % 4]
    sel[b, :k] = torch.randperm(ntok // 4 - 10, generator=g)[:k].sort().values.int()
    keep[b, :k] = torch.rand(k, generator=g) < 0.8
args = dsa.decode_kernel_args_cp(q, lat, torch.zeros(B), sel, keep, torch.arange(B).float() + 7,
                                 torch.tensor([float(b % 4) for b in range(B)]))
art = tempfile.mkdtemp(prefix=f"dsa_lse_B{B}_H{H}_")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {"q_lat": bf(args[0]), "lat_rows": bf(args[1]), "idxT": args[2].numpy(), "orow": args[3].numpy(),
       "bias": args[4].numpy()}
k = CompileKernel(func=dsa_decode_tkg_lse, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)
o_ref, st_ref = dsa.decode_lse_reference(*args)
bo = compiled.birsim_outputs[0]
o = torch.from_numpy(np.frombuffer(bo.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(bo.shape))
st = torch.from_numpy(np.array(compiled.birsim_outputs[1], dtype=np.float32).reshape(2, -1))
err = float((o - o_ref.float()).norm() / o_ref.float().norm())
lerr = float(((torch.log(st[1]) - st[0]) - (torch.log(st_ref[1]) - st_ref[0])).abs().max())
spans = {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    spans[os.path.basename(f).split(".")[1].split("_")[0]] = round((t1 - t0) / 1e3, 2)
print("RESULT", json.dumps(dict(B=B, H=H, rel_err=err, lse_err=lerr, neff_bytes=os.path.getsize(opts.output_path),
                                perf_sim_span_us=spans)))
"""


@pytest.mark.parametrize("B,H", [(4, 64)])
def test_lse_neff_compile_and_birsim(B, H, tmp_path):
    """The 64-head statistics kernel compiled by neuronx-cc (trn2, LNC2) and run by BIRSim against the reference."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("neuronxcc")
    root = Path(__file__).resolve().parents[5]
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(root), str(B), str(H)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=1500)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads(res[0][len("RESULT "):])
    print(r)
    assert r["rel_err"] <= 5e-3 and r["lse_err"] <= 1e-3, r


@pytest.mark.skipif(not _has_nki() or dsa._ARENA_PREFILL_LSE is None, reason="nki simulator not available")
@pytest.mark.parametrize("nv_shift", [0, -1024, 700])
def test_prefill_lse_kernel_sim(nv_shift):
    """`dsa_prefill_attn_arena_lse` (NKI simulator) on one segment of 2 superblocks against the fp32 reference: a
    segment holding the rows' open pools (shift 0), one wholly before them (-1024: no tail), rows partly past it."""
    g = torch.Generator().manual_seed(11 + nv_shift)
    T, Hl, nsb = 256, 8, 2
    C = nsb * dsa.ARENA_PAGE
    q = (torch.randn(T, Hl, 512, generator=g) * 0.05).to(torch.bfloat16)
    lat = (torch.randn(nsb, dsa.ARENA_PAGE * 512, generator=g) * 0.5).to(torch.bfloat16)
    m = torch.rand(T, C // 4, generator=g) < 0.1
    m[:8] = False  # rows without a selected pool in the segment
    sel = dsa.pack_pools(m).contiguous().view(T * nsb, 64)
    pos = torch.arange(T) * 13 + 1500 + nv_shift * 4
    aux = dsa.prefill_select_aux(pos.view(1, T).to(torch.int32))[0].contiguous()
    trips = torch.full((T // 128, 1), nsb, dtype=torch.int32)
    sb0 = torch.zeros(1, 1, dtype=torch.int32)
    o, st = dsa._ARENA_PREFILL_LSE[dsa.PREFILL_PROGS](q, lat, sel, aux, trips, sb0, n_sb=nsb, row_tp=1)
    o_r, st_r = _prefill_lse_ref_kernel(q, lat, sel, aux, trips, sb0, nsb)
    lse = st[:, 0] + torch.log(st[:, 1])
    lse_r = st_r[:, 0] + torch.log(st_r[:, 1])
    has = st_r[:, 0, 0] > -1e29  # rows with a key in the segment (keyless rows: NaN out of the kernel, masked by
    #   `_cp_prefill_segmented`)
    assert bool(torch.isfinite(o.float()[has]).all())
    assert _rel(o.float()[has], o_r.float()[has]) <= 1e-2
    assert float((lse - lse_r)[has].abs().max()) <= 1e-3
    ok = (lse == lse) & (st[:, 0] > -1e29)
    assert torch.equal(ok, has[:, None].expand_as(ok)), "the driver's keyless-row test must match the reference"
