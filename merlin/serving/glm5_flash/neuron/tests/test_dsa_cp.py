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
    `decode_lse_reference` (skipped without nki);
(d) glm-agentx-uc-c32 plan 1: a 512-row chunk at TP 8 in the whole-block layout (`block_dup_rows`, the row-packed
    union form) equals the strided row split (PR #67's union form) bit for bit on 8 emulated ranks, flat and segmented,
    torch and (simulated) fused front; the engine's `_own_rows`; flags off the row split equals the unsplit chunk.
Kernels in (b) run through their reference overrides (`decode_lse_reference`, a torch prefill attention, torch
compaction)."""

from __future__ import annotations

import contextlib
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
        # (a timeout: a rank thread that raised breaks the barrier instead of hanging the others)
        self.world, self.bar, self.buf = world, threading.Barrier(world, timeout=1800), [None] * world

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


REF_ROWS = 32  # rows of one block of `_prefill_ref_kernel` (8 emulated ranks hold a block's logits each)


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
    out = torch.empty_like(q_lat)
    for i in range(0, T, REF_ROWS):  # (row blocks: the whole chunk's fp32 logits are 2 GiB a tensor at 2048 x 32768)
        lg = torch.einsum("thr,sr->ths", q_lat[i:i + REF_ROWS].float(), lat)
        lg.masked_fill_(~tm[i:i + REF_ROWS, None, :], float("-inf"))
        out[i:i + REF_ROWS] = torch.einsum("ths,sr->thr", torch.softmax(lg, -1), lat).to(q_lat.dtype)
    return out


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


RANK_THREADS = 2  # CPU threads of one emulated rank (`_run_ranks`)


@contextlib.contextmanager
def _rank_threads():
    """The caller at an emulated rank's CPU thread count: a bf16 GEMM (`dsa.project`'s q_idx) rounds differently at
    another count, which moves near-tie selections (1 against 2 threads: 52 of the prefill case's 2,048 rows)."""
    prev = torch.get_num_threads()
    torch.set_num_threads(RANK_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _run_ranks(fn):
    out = [None] * W
    err = []

    def go(r):
        try:
            torch.set_num_threads(RANK_THREADS)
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


def test_cp_prefill_equals_replicated(overrides, monkeypatch):
    """The scan's CP-striped prefill equals the replicated arena's (PREFILL_UNION False: the scan reference, since plan 7
    not the served form at C 65,536; the union's CP route: test_cp_prefill_segmented_union_t_equals_scan)."""
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)
    c = _case("prefill")
    with _rank_threads():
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


def test_cp_prefill_segmented_equals_replicated(overrides, monkeypatch):
    """Segments of 16,384 logical tokens from 32,768: the 64k context in 4 segments, combined by log-sum-exp (the scan:
    PREFILL_UNION False, as test_cp_prefill_equals_replicated)."""
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)
    prev = dsa.use_arena_prefill_lse_kernel(_prefill_lse_ref_kernel)
    seg0 = (dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS)
    dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = 32768, 16384
    try:
        c = _case("prefill")
        with _rank_threads():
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


def _union_blocks_ref(q_lat, lat_sb, aux, trips, n_sb, row_tp, lse, block):
    """The pool-union kernels' semantics in fp32, either mask form: block(g) -> (ids [S] the tiles' pool rows in slot
    order, bits [128, S] mask block g's rows' slot bits); per 128-row block the slots' keys, the open-tail keys of the
    row's open slot, up to trips[b] tiles."""
    T, Hl, R = q_lat.shape
    nblk = T // 128
    rows = lat_sb.reshape(-1, 4 * R).float()
    o = torch.zeros(T, Hl, R)
    st = torch.zeros(T, 2, Hl)
    for b in range(nblk):
        ids, bits = block((b % row_tp) * (nblk // row_tp) + b // row_tp)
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


def _union_t_ref_kernel(q_lat, lat_sb, sel_p, aux, trips, ids_t, mid_t, n_sb, row_tp=1, lse=True):
    """`dsa_prefill_attn_union_t(_lse)`'s semantics in fp32: per 128-row block the tiles' slots (pool rows ids_t, mask
    rows mid_t of the row-packed mask), the open-tail keys of the row's open slot, up to trips[b] tiles."""
    nblk, UT = q_lat.shape[0] // 128, n_sb

    def block(g):
        ids = ids_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(-1).long()
        mid = mid_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(-1).long()
        v = sel_p[mid].to(torch.int32)  # [S, 16]
        return ids, torch.stack([(v >> j) & 1 for j in range(8)], -1).reshape(-1, 128).t() > 0  # [128 rows, S]

    return _union_blocks_ref(q_lat, lat_sb, aux, trips, n_sb, row_tp, lse, block)


def _union_ref_kernel(q_lat, lat_sb, mc, aux, trips, ids_t, n_sb, row_tp=1, lse=False):
    """PR #67's `dsa_prefill_attn_union(_lse)` (the `arena_union_prep` form: mc [T UT, 64] each row's slot bits) in
    the same fp32 semantics as `_union_t_ref_kernel`: the same keys and mask give the same bits."""
    nblk, UT = q_lat.shape[0] // 128, n_sb

    def block(g):
        ids = ids_t.view(nblk, UT, 128, 4)[g].permute(0, 2, 1).reshape(-1).long()
        return ids, dsa.unpack_pools(mc[g * 128 * UT:(g + 1) * 128 * UT].reshape(128, UT * 64))

    return _union_blocks_ref(q_lat, lat_sb, aux, trips, n_sb, row_tp, lse, block)


def test_cp_prefill_segmented_union_t_equals_scan(overrides, monkeypatch):
    """Issue #74: the segmented CP prefill (8 emulated ranks, the TP-split front) with the union's (served since plan 7)
    row-packed form (`pack_rows_t` all-gathered, per segment `arena_union_prep_t` + the union LSE kernel's fp32
    semantics) equals the scan form on every rank: the same mask (debug unpack), y within 1e-2 (rel), deterministic."""
    prev = dsa.use_arena_prefill_lse_kernel(_prefill_lse_ref_kernel)
    seg0 = (dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS)
    dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = 32768, 16384
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    try:
        c = _case("prefill")
        monkeypatch.setattr(dsa, "PREFILL_UNION", False)  # the reference: the scan
        scan = _striped(c)
        monkeypatch.setattr(dsa, "PREFILL_UNION", True)
        prev_u = dsa.use_arena_union_t_kernel(_union_t_ref_kernel)
        try:
            uni = _striped(c)
            uni2 = _striped(c)
        finally:
            dsa.use_arena_union_t_kernel(prev_u)
    finally:
        dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = seg0
        dsa.use_arena_prefill_lse_kernel(prev)
    nv = int(c["nv"][0])  # (the valid rows: the scan leaves the padded rows' positions growing, c64 plan 15)
    for r in range(W):
        (o_s, _), (o_u, _) = scan[r], uni[r]
        assert torch.equal(o_u["poolsel"][:, :nv], o_s["poolsel"][:, :nv]), r
        e = _rel(o_u["y"][:, :nv], o_s["y"][:, :nv])
        assert e <= 1e-2, (r, e)
        assert torch.equal(o_u["y"], uni2[r][0]["y"]), r


def test_t2048_tp8_flags_on_takes_row_packed_union(overrides, monkeypatch):
    """With the union form and the fused front (the served defaults since plan 7, formerly GLM_DSA_PREFILL_UNION=1 and
    GLM_DSA_PREFILL_FRONT_NKI=1) on AGENTX_UC_C32 (TP 8, the CP-8 striped arena) a 2048-row chunk takes PR #117's
    row-packed union path at 65k / 131k / 196k, not only T 512: the engine's own rows
    are `split_rows` (nr 256: 2 blocks per rank, `split_ok`, no whole-block duplication), the fused front runs with
    `rows_t` (`front_long_t_ok(256, C)`), the flat path (C <= CP_SEG_FROM_TOKENS), `arena_union_prep_t` + the
    row-packed union attention with row_tp 8, never PR #67's `arena_union_prep`. Predicates at the real buckets; the
    route itself on 8 emulated ranks at C 65,536 (the deepest-but-one 2048 chunk, 2000 valid rows; the front a
    recording torch equivalent of the kernel), against the reference scan of the same split (PREFILL_UNION /
    PREFILL_FRONT_LONG False): the same pool mask, y within 1e-2 (scan and union sum in different orders)."""
    import functools
    import types

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    monkeypatch.setattr(dsa, "PREFILL_UNION", True)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    for C in (65536, 131072, 196608):
        assert dsa.split_ok(2048, W) and not dsa.block_dup_ok(2048, W), C
        assert dsa.union_t_on(C) and dsa.front_long_t_ok(2048 // W, C) and C <= dsa.CP_SEG_FROM_TOKENS, C
        for r in range(W):
            eng = E.Engine.__new__(E.Engine)
            eng.tp, eng.tp_rank, eng.dev, eng._stage = W, r, torch.device("cpu"), {}
            eng.ecfg = types.SimpleNamespace(arena_tokens=184320)
            assert eng._own_rows(2048, C).tolist() == dsa.split_rows(2048, W, r)
    calls = []

    def front(q_rows, w_rows, pk, base, pos_rows, P, debug=False, rows_t=False):
        nr = q_rows.shape[0]
        calls.append(("front", nr, bool(rows_t)))
        sc = dsa.arena_scores(q_rows.view(nr, dsa.IDX_HEADS, dsa.IDX_DIM), w_rows, pk, base.expand(nr), P, nr)
        sel = dsa.select_pools(sc.view(1, nr, P), pos_rows.view(1, nr), tie="lift").view(nr, P)
        return (dsa.pack_rows_t(sel) if rows_t else dsa.pack_pools(sel)), (sc.view(nr, P) if debug else None)

    monkeypatch.setattr(dsa, "prefill_front_long", front)
    for name in ("arena_union_prep", "arena_union_prep_t"):
        monkeypatch.setattr(dsa, name, functools.partial(lambda f, n, *a, **kw: calls.append((n, a[-1])) or f(*a, **kw),
                                                         getattr(dsa, name), name))
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    c = _case("prefill")
    assert (c["T"], c["C"]) == (2048, 65536)
    coll = _Coll(W)
    stripes = {k: _stripe(c["ar"][k], W, dsa.ARENA_PAGE if k == "lat" else dsa.PK_PAGE) for k in ("lat", "pk")}

    def one(r):
        own = torch.tensor(dsa.split_rows(2048, W, r), dtype=torch.int32)
        return dsa.arena_forward(c["x"], _weights(c["Hl"], r), stripes["lat"][r].clone(), stripes["pk"][r].clone(),
                                 c["ar"]["rik"].clone(), c["ar"]["rig"].clone(), c["slots"], c["base"] + r, c["start"],
                                 c["nv"], c["C"], debug=True, coll=(coll.ag(r), coll.rs(r)), own_rows=own,
                                 mask_gather=coll.ag(r))

    on = _run_ranks(one)
    assert sorted(x for x in calls if x[0] == "front") == [("front", 256, True)] * W, calls
    assert [x for x in calls if x[0].startswith("arena_union")] == [("arena_union_prep_t", W)] * W, calls
    calls[:] = []
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", False)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", None)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", None)  # (a test override alone turns PR #67's form on)
    off = _run_ranks(one)
    assert calls == [], calls  # the flags off: the torch front + the scan
    nv = int(c["nv"][0])  # (the valid rows: the scan leaves the padded rows' positions growing, c64 plan 15)
    for r in range(W):
        assert torch.equal(on[r]["poolsel"][:, :nv], off[r]["poolsel"][:, :nv]), r
        e = _rel(on[r]["y"][:, :nv], off[r]["y"][:, :nv])
        assert e <= 1e-2, (r, e)


# ------------------------------------------------------------------------------------------------ (d) T 512 blocks
# glm-agentx-uc-c32 plan 1: a 512-row chunk at TP 8 (fewer than tp whole blocks) with the row-packed union form gives
# each rank one whole block (`dsa.block_dup_rows`) instead of the strided row split.
def test_block_dup_rows(monkeypatch):
    for r in range(W):
        rows = dsa.block_dup_rows(512, W, r)
        assert rows == list(range((r % 4) * 128, (r % 4 + 1) * 128)) == dsa.split_rows(512, 4, r % 4)
    assert sorted(x for r in range(4) for x in dsa.block_dup_rows(512, W, r)) == list(range(512))
    assert dsa.block_dup_ok(512, 8) and dsa.block_dup_ok(256, 8) and dsa.block_dup_ok(128, 8)
    for T, tp in ((1024, 8), (2048, 8), (512, 4), (512, 1), (384, 8), (500, 8), (0, 8)):
        assert not dsa.block_dup_ok(T, tp), (T, tp)
    monkeypatch.setattr(dsa, "PREFILL_BLOCK_DUP", False)
    assert not dsa.block_dup_ok(512, 8)


def test_gather_own_slices_only_a_longer_gather():
    t = torch.arange(6).view(3, 2)
    g, dup = dsa._gather_own(t, lambda u: torch.cat([u] * 4), 12)
    assert not dup and g.shape == (12, 2)  # exactly the chunk: as gathered
    g, dup = dsa._gather_own(t, lambda u: torch.cat([u + 10 * k for k in range(4)]), 6)
    assert dup and torch.equal(g, torch.cat([t, t + 10]))  # the first ranks' slabs


def test_engine_own_rows_t512(monkeypatch):
    """`Engine._own_rows(T, C)`: whole blocks only for a small chunk whose bucket takes the row-packed union form (the
    served default since plan 7); the strided rows with the union off (PREFILL_UNION False: the tests' / benches'
    reference), without C, below PREFILL_UNION_MIN_C or with PREFILL_BLOCK_DUP off; T 1024 / 2048 keep `split_rows`."""
    import types

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    def own(r, T, C):
        eng = E.Engine.__new__(E.Engine)
        eng.tp, eng.tp_rank, eng.dev, eng._stage = W, r, torch.device("cpu"), {}
        eng.ecfg = types.SimpleNamespace(arena_tokens=184320)
        return eng._own_rows(T, C).tolist()

    big = 1 << 20
    assert dsa.union_t_on(big)  # plan 7: the union form is served without a flag
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)  # the reference: the union off
    for r in range(W):
        assert own(r, 512, big) == list(range(r, 512, W))
        for T in (1024, 2048):
            assert own(r, T, big) == dsa.split_rows(T, W, r)
    monkeypatch.setattr(dsa, "PREFILL_UNION", True)
    for r in range(W):
        assert own(r, 512, big) == own(r, 512, 131072) == dsa.block_dup_rows(512, W, r)
        assert own(r, 512, None) == own(r, 512, dsa.PREFILL_UNION_MIN_C // 2) == list(range(r, 512, W))
        for T in (1024, 2048):
            assert own(r, T, big) == dsa.split_rows(T, W, r)
    monkeypatch.setattr(dsa, "PREFILL_BLOCK_DUP", False)
    assert own(5, 512, big) == list(range(5, 512, W))


def _project_all_rows(monkeypatch):
    """The own rows' q_idx taken from the all-row projection: a CPU bf16 GEMM over a row subset rounds differently per
    subset, and the two layouts project different subsets (64 strided / 128 block rows); the device's per-row bits are
    checked on device. Everything else runs as served."""
    proj = dsa.project

    def f(x2, w_, idx_rows=None):
        q, lat, q_idx, ik, ig, wts = proj(x2, w_)
        return q, lat, (q_idx if idx_rows is None else q_idx.index_select(0, idx_rows)), ik, ig, wts

    monkeypatch.setattr(dsa, "project", f)


def _t512_case(C, start, seed=41):
    S = dsa.stripe(W)
    NL = -(-(2 * S + 2 * C) // S) * S
    ar = _arena(NL, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(1, 512, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    # 450 valid rows (padding rows past them), the last pool open
    return dict(Hl=64 // W, C=C, ar=ar, x=x, base=i32([S + C]), start=i32([start]), slots=i32([2]), nv=i32([450]))


def _t512_striped(c, own_fn):
    """The 512-row chunk on 8 emulated ranks of the CP-8 striped arena; own_fn(rank) -> own rows (None: unsplit)."""
    coll = _Coll(W)
    stripes = {k: _stripe(c["ar"][k], W, dsa.ARENA_PAGE if k == "lat" else dsa.PK_PAGE) for k in ("lat", "pk")}

    def one(r):
        w = _weights(c["Hl"], r)
        own = own_fn(r)
        kw = {} if own is None else dict(own_rows=torch.tensor(own, dtype=torch.int32), mask_gather=coll.ag(r))
        return dsa.arena_forward(c["x"], w, stripes["lat"][r].clone(), stripes["pk"][r].clone(),
                                 c["ar"]["rik"].clone(), c["ar"]["rig"].clone(), c["slots"], c["base"] + r, c["start"],
                                 c["nv"], c["C"], debug=True, coll=(coll.ag(r), coll.rs(r)), **kw)
    return _run_ranks(one)


@pytest.mark.parametrize("path,start", [("flat", 32768 - 512), ("flat", 16384 + 1028), ("segmented", 32768 - 512),
                                        ("segmented", 16384 + 1028)])
@pytest.mark.parametrize("front", ["torch", "fused"])
def test_t512_blocks_equal_row_split(overrides, monkeypatch, path, start, front):
    """Plan 1: a 512-row chunk (8 emulated ranks, the CP-8 striped arena, barrier collectives, the row-packed union
    form on) in the whole-block layout (`block_dup_rows`: nr 128 per rank, the fused front's `rows_t` output or the
    torch front + `pack_rows_t`, the first 4 of 8 gathered slabs, `arena_union_prep_t` (segmented: one
    `arena_union_prep_t_seg` for every segment) + the row-packed union kernel) equals the strided row split (nr 64, the pool-packed mask, the row permute, PR #67's `arena_union_prep` + union
    kernel) bit for bit on every rank: the chunk-order pool mask and y. Flat: C <= CP_SEG_FROM_TOKENS (the 131k-262k
    buckets' path); segmented: past it (2 segments, the 393k-1M path). The deepest chunk and a mid-bucket start. Union
    kernels: their fp32 semantics (`_union_ref_kernel` / `_union_t_ref_kernel`: the same keys and mask give the same
    bits); fused front: the kernel under the NKI simulator. The selection is the exact top-512 of each rank's own
    scores on its own block."""
    import functools

    C = 32768
    if path == "segmented":
        monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", C // 2)
        monkeypatch.setattr(dsa, "CP_SEG_TOKENS", dsa.stripe(W))
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    _project_all_rows(monkeypatch)
    calls = []
    if front == "fused":
        F = pytest.importorskip("merlin.serving.glm5_flash.neuron.tests.test_dsa_front_long_nki")
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
        lock = threading.Lock()

        def sim(q, *a, **kw):
            calls.append(("front", q.shape[0], kw.get("rows_t", 0)))
            with lock:  # the NKI simulator's backend is process-global: one simulated call at a time (concurrent
                return F.sim_front(q, *a, **kw)  # calls from the rank threads raised "No backend set")

        monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", sim)
    for name in ("arena_union_prep", "arena_union_prep_t", "arena_union_prep_t_seg"):
        monkeypatch.setattr(dsa, name, functools.partial(lambda f, n, *a, **kw: calls.append((n,)) or f(*a, **kw),
                                                         getattr(dsa, name), name))
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_LSE_OVERRIDE", functools.partial(_union_ref_kernel, lse=True))
    c = _t512_case(C, start)
    assert dsa.union_t_on(C) and dsa.block_dup_ok(512, W) and not dsa.split_ok(512, W)
    new = _t512_striped(c, lambda r: dsa.block_dup_rows(512, W, r))
    got_new, calls[:] = list(calls), []
    old = _t512_striped(c, lambda r: list(range(r, 512, W)))
    got_old = list(calls)
    nseg = 2 if path == "segmented" else 1
    prep_t = ("arena_union_prep_t_seg",) if path == "segmented" else ("arena_union_prep_t",)  # one per rank and chunk
    assert [x for x in got_new if x[0].startswith("arena_union")] == [prep_t] * W, got_new
    assert [x for x in got_old if x[0].startswith("arena_union")] == [("arena_union_prep",)] * (W * nseg), got_old
    if front == "fused":
        assert sorted(x for x in got_new if x[0] == "front") == [("front", 128, 1)] * W
        assert sorted(x for x in got_old if x[0] == "front") == [("front", 64, 0)] * W
    P = C // 4
    pos = (start + torch.arange(512, dtype=torch.int32)).view(1, 512).clamp(max=start + 449)  # (plan 15: padded rows)
    for r in range(W):
        assert torch.equal(new[r]["poolsel"], old[r]["poolsel"]), (r, int((new[r]["poolsel"] ^ old[r]["poolsel"]).sum()))
        assert torch.equal(new[r]["y"], old[r]["y"]), r
        own = torch.tensor(dsa.block_dup_rows(512, W, r))
        sel = dsa.select_pools(new[r]["scores"].view(1, 128, P), pos[:, own], tie="lift")[0]
        assert torch.equal(sel, new[r]["poolsel"][0, own]), r
        assert int(new[r]["poolsel"][0, :450].sum(1).max()) == 512
    assert torch.equal(new[1]["poolsel"], new[6]["poolsel"])


def test_t512_flags_off_row_split_equals_unsplit(overrides, monkeypatch):
    """Plan 1, flags off: the engine keeps the strided rows (`test_engine_own_rows_t512`) and that row split (the
    torch front, the scan) still gives the unsplit chunk's pool mask and y bit for bit on every rank, segmented path."""
    prev = dsa.use_arena_prefill_lse_kernel(_prefill_lse_ref_kernel)
    monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", 16384)
    monkeypatch.setattr(dsa, "CP_SEG_TOKENS", dsa.stripe(W))
    _project_all_rows(monkeypatch)
    try:
        assert not dsa.union_t_on(32768)
        c = _t512_case(32768, 32768 - 512)
        split = _t512_striped(c, lambda r: list(range(r, 512, W)))
        whole = _t512_striped(c, lambda r: None)
    finally:
        dsa.use_arena_prefill_lse_kernel(prev)
    for r in range(W):
        assert torch.equal(split[r]["poolsel"], whole[r]["poolsel"]), r
        assert torch.equal(split[r]["y"], whole[r]["y"]), r


@pytest.mark.parametrize("fault", [None, "rotated"])
def test_selftest_t512_union_case(overrides, monkeypatch, fault):
    """Plan 1's startup case (`selftest.t512_union_case_run`: its region / inputs / layouts / `t512_union_check`) on 8
    emulated ranks with barrier collectives (the device all-gather / reduce-scatter and the CPU gather / sum of the TP
    group) at C 32768 (flat; the union form on through the test kernels; each rank projects its own rows, as served):
    both layouts pass the fp32 reference gate (exact selection on the own rows, y / scores / latent writes within TOL;
    new vs old reported, not gated); a whole-block path whose kept slabs are in the wrong block order (rotated by one
    block) FAILs it on every rank (the own rows' mask is not the top-512 of their own scores: inf)."""
    from merlin.serving.glm5_flash.service import selftest

    C = 32768
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    if fault == "rotated":
        def bad(t, mask_gather, n_keep):
            g = mask_gather(t)
            dup = g.shape[0] > n_keep
            return (torch.roll(g[:n_keep], n_keep // 4, 0) if dup else g), dup
        monkeypatch.setattr(dsa, "_gather_own", bad)
    assert dsa.union_t_on(C) and dsa.block_dup_ok(512, W)
    coll, cpu = _Coll(W), _Coll(W)
    logs = [[] for _ in range(W)]

    def one(r):
        w = _weights(64 // W, r)
        gather = lambda t: list(cpu.ag(r)(t.unsqueeze(0)).unbind(0))  # noqa: E731
        total = lambda t: cpu.ag(r)(t.unsqueeze(0)).sum(0)  # noqa: E731
        return selftest.t512_union_case_run(C, W, r, w, w, lambda f: f, torch.device("cpu"), logs[r].append,
                                            coll.ag(r), coll.rs(r), gather, total)

    errs = _run_ranks(one)
    print(errs, *logs[0], sep="\n")
    if fault is None:
        assert all(e <= selftest.TOL for e in errs), (errs, logs[0])
        for lg in logs:
            assert sum("selection exact on its own scores True, finite True" in ln for ln in lg) == 2, lg
            assert any("new vs old (reported, not gated)" in ln for ln in lg), lg
    else:
        assert all(e == float("inf") for e in errs), errs
        assert all(any("blocks FAIL rank" in ln for ln in lg) for lg in logs), logs[0]
        assert all(any("rowsplit (flat" in ln and "exact on its own scores True" in ln for ln in lg)
                   for lg in logs), logs[0]


UNION_T_PROFILES = ("AGENTX_UC_C32", "AGENTX_UC_C16", "AGENTX_UC_C1", "AGENTX_C1", "AGENTX_C22")


class _ThreadWorld:
    """`selftest._world_gather` for emulated ranks: every thread's value, in rank order (a barrier exchange)."""

    def __init__(self, world):
        self.box, self.bar = [None] * world, threading.Barrier(world, timeout=1800)

    def __call__(self, r, value):
        self.box[r] = value
        self.bar.wait()
        out = list(self.box)
        self.bar.wait()
        return out


@pytest.mark.parametrize("T,debug", [(2048, True), (1024, True), (2048, False), (1024, False)])
def test_union_t_case_takes_the_engine_route(overrides, monkeypatch, T, debug):
    """Integration plan 7: dsa_union_t's case runs the engine's route for its shape. On every AgentX profile its cases
    are (2048, 196608) and (1024, 262144) (`union_t_cases`: warmed shapes the TP split takes, the largest flat bucket
    with the union form), at which the served predicates hold: `Engine._own_rows` is `split_rows` (nr T / 8, no
    whole-block duplication), the fused front with rows_t (`front_long_t_ok(nr, C)`), the flat path. Then on 8 emulated
    ranks at C 32768 (PREFILL_UNION_MIN_C lowered; a recording torch equivalent of the fused front; the reference union
    kernel) the case (`union_t_case_run`, own rows from `Engine._own_rows`) and the engine's own prefill DSA call
    (`engine._attn_dsa` with the case's inputs and the TP collectives) record the same route (the front at nr T / 8 with
    rows_t, `arena_union_prep_t` and the row-packed union attention at row_tp 8, never PR #67's prep), the case's
    served y equals the engine's partial bit for bit, and the case passes TOL.
    Plan 30 (debug False, every profile's route): the case is the served run (that route) plus the front-only run, which
    records the front alone (no prep, no union attention), and passes main's strict check (the selection exact on its
    own scores, y over the device's selection, post-write caches bitwise the served run's, the digests agreeing over
    the TP positions); debug True: plan 15's debug sub-runs (Profile.union_debug), unchanged."""
    import types

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.service import selftest
    from merlin.serving.glm5_flash.service import settings as S

    C_real = {2048: 196608, 1024: 262144}[T]
    for name in UNION_T_PROFILES:
        e = S.engine_config(prof=S.PROFILES[name])
        cases = selftest.union_t_cases(e, e.tp)
        assert cases == {"dsa_union_t_t2048_c196608": (2048, 196608), "dsa_union_t_t1024_c262144": (1024, 262144)}, name
        assert ("prefill", T, C_real) in S.warm_shapes(e), name
    nr = T // W
    assert dsa.split_ok(T, W) and not dsa.block_dup_ok(T, W) and C_real <= dsa.CP_SEG_FROM_TOKENS
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    assert dsa.union_t_on(C_real) and dsa.front_long_t_ok(nr, C_real)

    def own_rows(r, C):
        eng = E.Engine.__new__(E.Engine)
        eng.tp, eng.tp_rank, eng.dev, eng._stage = W, r, torch.device("cpu"), {}
        eng.ecfg = types.SimpleNamespace(arena_tokens=184320)
        return eng._own_rows(T, C)

    for r in range(W):
        assert own_rows(r, C_real).tolist() == dsa.split_rows(T, W, r)
    C = 32768
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    rec = [[] for _ in range(W)]
    tl = threading.local()

    def front(q_rows, w_rows, pk, base, pos_rows, P, debug=False, rows_t=False):
        n = q_rows.shape[0]
        rec[tl.r].append(("front", n, bool(rows_t)))
        sc = dsa.arena_scores(q_rows.view(n, dsa.IDX_HEADS, dsa.IDX_DIM), w_rows, pk, base.expand(n), P, n)
        sel = dsa.select_pools(sc.view(1, n, P), pos_rows.view(1, n), tie="lift").view(n, P)
        return (dsa.pack_rows_t(sel) if rows_t else dsa.pack_pools(sel)), (sc.view(n, P) if debug else None)

    def union_t(*a, **k):
        rec[tl.r].append(("union_t", k["n_sb"], k["row_tp"], k["lse"]))
        return _union_t_ref_kernel(*a, **k)

    monkeypatch.setattr(dsa, "prefill_front_long", front)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", union_t)
    for fn_name in ("arena_union_prep", "arena_union_prep_t"):
        real = getattr(dsa, fn_name)
        monkeypatch.setattr(dsa, fn_name, lambda *a, _f=real, _n=fn_name, **kw: rec[tl.r].append((_n, a[-1])) or _f(*a, **kw))
    coll, cpu = _Coll(W), _Coll(W)
    monkeypatch.setattr(E, "_ag", lambda t, g: t)  # (the engine's hidden all-gather: x is every rank's whole chunk)
    monkeypatch.setattr(E, "_rs", lambda t, g: t)
    monkeypatch.setattr(E, "_tp_gather", lambda t: coll.ag(tl.r)(t))
    monkeypatch.setattr(E, "_cp_coll", lambda: (coll.ag(tl.r), coll.rs(tl.r)))
    world = _ThreadWorld(W)
    monkeypatch.setattr(selftest, "_world_gather", lambda v: world(tl.r, v))  # (the replica's gloo world on device)
    logs = [[] for _ in range(W)]

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        own = own_rows(r, C)
        gather = lambda t: list(cpu.ag(r)(t.unsqueeze(0)).unbind(0))  # noqa: E731
        total = lambda t: cpu.ag(r)(t.unsqueeze(0)).sum(0)  # noqa: E731
        err = selftest.union_t_case_run(T, C, W, r, own.tolist(), w, w, lambda f: f, torch.device("cpu"),
                                        logs[r].append, coll.ag(r), coll.rs(r), gather, total,
                                        debug=debug)  # (plan 15: the debug sub-runs are Profile.union_debug's)
        case_rec = list(rec[r])
        rec[r].clear()
        x, c, slots, base, start, nv = selftest.t512_union_case_inputs(C, W, r, 36000 + C + T, n_valid=T - 14, T=T)
        part, _ = E._attn_dsa(None, {"attn": w}, c["lat"].clone(), c["rik"].clone(), c["rig"].clone(), c["pk"].clone(),
                              slots, start, nv, 1, T, C, torch.bfloat16, 1e-6, own_rows=own, hc=(x.view(T, -1), None),
                              base=base)
        x2, c2 = selftest.t512_union_case_inputs(C, W, r, 36000 + C + T, n_valid=T - 14, T=T)[:2]
        y_case = selftest._t512_union_region(x2, w, c2["lat"], c2["pk"], c2["rik"], c2["rig"], slots, base, start, nv,
                                             own, C, coll.ag(r), coll.rs(r))
        return err, case_rec, list(rec[r]), part, y_case

    res = _run_ranks(one)
    for r, (err, case_rec, eng_rec, part, y_case) in enumerate(res):
        served = [("front", nr, True), ("arena_union_prep_t", W), ("union_t", C // dsa.ARENA_PAGE, W, False)]
        # the case: its debug run, then its served run (plan 30: its served run, then its front-only run: the front
        # alone); the engine's call, then the case's served region alone
        want = served * 2 if debug else served + [("front", nr, True)]
        assert case_rec == want and eng_rec == served * 2, (r, case_rec, eng_rec)
        assert torch.equal(part.view(T, -1), y_case.view(T, -1)), r
        assert err <= selftest.TOL, (r, err, logs[r])
        if debug:
            assert any("bitwise the debug run's y True" in ln for ln in logs[r]), logs[r]
        else:
            assert any("strict, the front-only run's selection" in ln and "selection exact on its own scores True, "
                       "finite True" in ln and "post-write caches bitwise the served run's True" in ln and
                       "across 1 DP groups at every TP position True" in ln for ln in logs[r]), logs[r]


# ------------------------------------------------------------------------------------------- plan 30: front-only check
@pytest.mark.parametrize("path", ["flat", "segmented"])
@pytest.mark.parametrize("T", [2048, 1024])
def test_front_only_is_the_steps_selection(overrides, monkeypatch, path, T):
    """Plan 30 (a): `dsa.arena_forward(front_only=True)` (the self-test's front-only selection graph) on 8 emulated
    ranks of the CP-8 striped arena returns the row-packed mask as the TP all-gather leaves it and the front's own-row
    scores, bitwise the full step's own (its debug dict: the chunk-order mask and the scores), on the flat and the
    segmented CP paths, at nr 256 (T 2048) and nr 128 (T 1024: a block shared by the two LNC2 programs); row_tp is
    8; the host unpack of every chunk row (`selftest.union_seg_rows`) is the step's whole-chunk unpack; its post-write
    caches are the full step's bit for bit; it runs no union prep and no union attention. The fused front is the
    kernel under the NKI simulator: its debug 0 instantiation packs the same mask as debug 1 (the scores alone move to
    an output)."""
    from merlin.serving.glm5_flash.service import selftest

    F = pytest.importorskip("merlin.serving.glm5_flash.neuron.tests.test_dsa_front_long_nki")
    C = 32768
    nr, P = T // W, C // dsa.KPOOL
    if path == "segmented":
        monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", C // 2)
        monkeypatch.setattr(dsa, "CP_SEG_TOKENS", dsa.stripe(W))
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    lock, tl = threading.Lock(), threading.local()
    rec = [[] for _ in range(W)]

    def sim(q, *a, **kw):
        rec[tl.r].append(("front", tl.phase, q.shape[0], kw.get("debug", 0), kw.get("rows_t", 0)))
        with lock:  # (the NKI simulator's backend is process-global: one simulated call at a time)
            return F.sim_front(q, *a, **kw)

    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", sim)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE",
                        lambda *a, **k: rec[tl.r].append(("union_t", tl.phase)) or _union_t_ref_kernel(*a, **k))
    for name in ("arena_union_prep_t", "arena_union_prep_t_seg"):
        real = getattr(dsa, name)
        monkeypatch.setattr(dsa, name, lambda *a, _f=real, _n=name, **k: rec[tl.r].append((_n, tl.phase)) or _f(*a, **k))
    assert dsa.split_ok(T, W) and not dsa.block_dup_ok(T, W) and dsa.union_t_on(C) and dsa.front_long_t_ok(nr, C)
    assert (C > dsa.CP_SEG_FROM_TOKENS) == (path == "segmented")
    coll = _Coll(W)

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        own = torch.tensor(dsa.split_rows(T, W, r), dtype=torch.int32)
        x, c, slots, base, start, nv = selftest.t512_union_case_inputs(C, W, r, 4321 + T, n_valid=T - 14, T=T)

        def step(phase, **kw):
            tl.phase = phase
            cc = {k: v.clone() for k, v in c.items()}
            out = dsa.arena_forward(x, w, cc["lat"], cc["pk"], cc["rik"], cc["rig"], slots, base, start, nv, C,
                                    own_rows=own, mask_gather=coll.ag(r), coll=(coll.ag(r), coll.rs(r)), **kw)
            return out, cc

        return step("full", debug=True), step("front", debug=True, front_only=True), \
            step("front0", debug=False, front_only=True)

    res = _run_ranks(one)
    for r, ((full, c_full), (fo, c_fo), (fo0, c_fo0)) in enumerate(res):
        prep = "arena_union_prep_t_seg" if path == "segmented" else "arena_union_prep_t"
        assert [x for x in rec[r] if x[1] != "full"] == [("front", "front", nr, 1, 1), ("front", "front0", nr, 0, 1)]
        assert ("front", "full", nr, 1, 1) in rec[r] and (prep, "full") in rec[r], rec[r]
        assert fo["row_tp"] == fo0["row_tp"] == W and fo0["scores"] is None, (r, fo["row_tp"])
        assert fo["sel_t"].shape == (T // 128 * P, 16) and fo["sel_t"].dtype == torch.bfloat16
        assert selftest.bits_equal(fo0["sel_t"], fo["sel_t"]), r  # the kernel's debug 0 and 1: the same mask
        mask = full["poolsel"][0]  # the step's chunk-order mask (`unpack_rows_t` + `split_unpermute` in its graph)
        assert torch.equal(selftest.union_seg_rows(fo["sel_t"], list(range(T)), P, W), mask), r
        assert torch.equal(dsa.split_unpermute(dsa.unpack_rows_t(fo["sel_t"], P), W), mask), r
        assert selftest.bits_equal(fo["scores"].reshape(nr, P), full["scores"].reshape(nr, P)), r
        for k in ("lat", "pk", "rik", "rig"):
            assert selftest.bits_equal(c_fo[k], c_full[k]) and selftest.bits_equal(c_fo0[k], c_full[k]), (r, k)


def _device_front(eps: float, seed: int):
    """`dsa.prefill_front_long`'s contract with the device's index-score error emulated (plan 30's control): the bf16
    q_idx and the head weights perturbed by a fixed uniform relative noise of +-eps (seeded by the rows' first
    position: the served and the front-only run of a rank draw the same), as bench/union_select_emulation.py does
    (eps 0.004: j55's device scores sit 3.4e-3 .. 5.0e-3 rel off fp32); the mask the exact top-512 of those scores
    (`select_pools`, tie lift), packed as the kernel packs it; the scores out when debug."""
    import torch.nn.functional as Fn

    def front(q_rows, w_rows, pk, base, pos_rows, P, debug=False, rows_t=False):
        n = q_rows.shape[0]
        g = torch.Generator().manual_seed(seed + int(pos_rows.view(-1)[0]))
        q = q_rows.reshape(n, dsa.IDX_HEADS, dsa.IDX_DIM).to(torch.bfloat16).float()
        q = q * (1 + eps * (2 * torch.rand(q.shape, generator=g) - 1))
        wv = w_rows.reshape(n, dsa.IDX_HEADS).float()
        wv = wv * (1 + eps * (2 * torch.rand(wv.shape, generator=g) - 1))
        pkt = dsa.arena_pk_ctx(pk, base.reshape(-1)[:1], P)[0].float().t()
        s = torch.cat([(Fn.relu(torch.matmul(q[i:i + 32], pkt) * dsa.IDX_DIM ** -0.5) * wv[i:i + 32, :, None]).sum(1)
                       for i in range(0, n, 32)])
        sel = dsa.select_pools(s.view(1, n, P), pos_rows.view(1, n), tie="lift").view(n, P)
        return (dsa.pack_rows_t(sel) if rows_t else dsa.pack_pools(sel)), (s if debug else None)

    return front


@pytest.mark.parametrize("path", ["flat", "segmented"])
def test_union_strict_check_and_controls(overrides, monkeypatch, path):
    """Plan 30: the strict route of a 2048-row union case end to end on 8 emulated ranks (the CP-8 striped arena at C
    32768; the segmented path with CP_SEG_FROM_TOKENS lowered) with a front that emulates the device's index-score
    error (`_device_front`, eps 0.004) and the reference union kernel: every rank passes (`union_strict_case`: the own
    rows' masks the exact top-512 of the device's own scores, scores and latent writes vs fp32, the served y vs fp32
    over the device's selection on 32 rows, post-write caches equal, digests agreeing). eps 0.004 is the device's error
    on these inputs too (calibration over the 32 checked rows, the fp32 reference's math: the emulated scores sit
    3.5e-3 median, 4.9e-3 max rel off fp32, j55's device 3.4e-3 .. 5.0e-3; 29 of 32 rows then select other pools than
    the reference, each moving y by 0.03 .. 0.08: none past 0.17). Host-side controls on the same outputs (the
    probe's), each on every rank:
      (i) the fp32 reference's OWN selection in the device's place (plan 15's mode, `union_ref_selection`) fails TOL on
          at least 28 of the 32 checked rows (j75: 28-32 on the device);
      (ii) y x 1.03 (a systematic error every group shares) fails the strict check, and plan 15's gate
          (`union_served_check`) passes it;
      (iii) a front-only selection that is not the served one (the front's noise drawn anew) fails: rows past TOL;
      (iv) a non-finite row, a second DP group whose digest differs: inf; two agreeing groups: the case's value;
          post-write caches that differ by one bit: the case's value (information only, the lead's ruling after j81),
          post_diff naming the cache."""
    import functools

    from merlin.serving.glm5_flash.service import selftest

    C, T = 32768, 2048
    nv = T - selftest.UNION_T_PAD
    if path == "segmented":
        monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", C // 2)
        monkeypatch.setattr(dsa, "CP_SEG_TOKENS", dsa.stripe(W))
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    monkeypatch.setattr(dsa, "prefill_front_long", _device_front(0.004, 11))
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    assert dsa.front_long_t_ok(T // W, C) and (C > dsa.CP_SEG_FROM_TOKENS) == (path == "segmented")
    coll, cpu, world, tl = _Coll(W), _Coll(W), _ThreadWorld(W), threading.local()
    monkeypatch.setattr(selftest, "_world_gather", lambda v: world(tl.r, v))
    logs = [[] for _ in range(W)]
    dev = torch.device("cpu")

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        own = dsa.split_rows(T, W, r)
        gather = lambda t: list(cpu.ag(r)(t.unsqueeze(0)).unbind(0))  # noqa: E731
        total = lambda t: cpu.ag(r)(t.unsqueeze(0)).sum(0)  # noqa: E731
        rows, oi = selftest.union_t_case_rows(T, own)
        inputs = selftest.t512_union_case_inputs(C, W, r, 36000 + C + T, n_valid=nv, T=T)
        reg = functools.partial(selftest._t512_union_region, C=C, ag=coll.ag(r), rs=coll.rs(r))
        front = functools.partial(selftest._union_front_region, C=C, ag=coll.ag(r), rs=coll.rs(r), own_idx=oi)
        value = selftest.union_strict_case("case", reg, front, w, w, lambda f: f, dev, logs[r].append, inputs, own,
                                           oi, rows, C, W, r, gather, total)
        y, post = selftest.t512_union_run_layout(reg, w, inputs, own, dev)  # (the case's runs again: deterministic)
        fo, post_f = selftest.t512_union_run_layout(front, w, inputs, own, dev)

        def ev(y_, fo_=fo, post_f_=post_f, wg=None):
            return selftest.union_strict_eval(inputs, w, y_, post, fo_, post_f_, own, oi, rows, C, W, r, gather, total,
                                              wg)

        again = ev(y)
        ref = selftest.union_ref_selection(inputs, w, post, own, oi, rows, C, W, gather)
        ctl_i = selftest.t512_union_check(inputs, w, (y.float().reshape(T, -1),) + ref, post, own, oi, rows, C, W, r,
                                          gather, total)
        ctl_ii = ev(y * 1.03)
        gate_ii = selftest.union_served_check("case", inputs, w, (y * 1.03).float().reshape(T, -1), post, own, oi, rows,
                                              C, W, r, gather, total, logs[r].append)
        front11 = dsa.prefill_front_long
        dsa.prefill_front_long = _device_front(0.004, 977)  # (shared by the threads: every rank sets the same front)
        world(r, None)  # (a barrier: every rank's front calls above drew seed 11)
        fo_x, post_x = selftest.t512_union_run_layout(front, w, inputs, own, dev)
        world(r, None)
        dsa.prefill_front_long = front11
        ctl_iii = ev(y, fo_x, post_x)
        y_nan = y.clone()
        y_nan.reshape(T, -1)[rows[3], 0] = float("nan")
        post_bit = {k: v.clone() for k, v in post_f.items()}
        post_bit["lat"].reshape(-1).view(torch.int16)[-1] ^= 1
        pbit = ev(y, post_f_=post_bit)
        bad = [ev(y_nan)["value"], ev(y, wg=lambda d: [d] * W + ["other"] * W)["value"]]
        two = ev(y, wg=lambda d: [d] * (2 * W))["value"]
        return value, again, ctl_i, ctl_ii, gate_ii, ctl_iii, bad, two, pbit

    res = _run_ranks(one)
    for r, (value, again, ctl_i, ctl_ii, gate_ii, ctl_iii, bad, two, pbit) in enumerate(res):
        print(r, f"value {value:.3e}", "i:", sum(v > selftest.TOL for v in ctl_i["y"].values()), "of", len(ctl_i["y"]),
              f"max {max(ctl_i['y'].values()):.3f}", "ii:", f"{ctl_ii['value']:.3e} gate {gate_ii:.3e}",
              "iii:", sum(v > selftest.TOL for v in ctl_iii["y"].values()))
        assert value <= selftest.TOL and again["value"] == value and again["exact"] and again["post_equal"], (r, logs[r])
        assert 2e-3 <= again["scores"] <= 6e-3, (r, again["scores"])  # (the emulation: the device's score error)
        assert any("strict, the front-only run's selection" in ln and "selection exact on its own scores True, finite "
                   "True" in ln and "post-write caches bitwise the served run's True" in ln for ln in logs[r]), logs[r]
        assert len(ctl_i["y"]) == 32 and sum(v > selftest.TOL for v in ctl_i["y"].values()) >= 28, (r, ctl_i["y"])
        assert not ctl_ii["value"] <= selftest.TOL and ctl_ii["exact"] and ctl_ii["post_equal"], (r, ctl_ii)
        assert gate_ii <= selftest.TOL, (r, gate_ii, logs[r])
        assert not ctl_iii["value"] <= selftest.TOL and any(v > selftest.TOL for v in ctl_iii["y"].values()), r
        assert all(v == float("inf") for v in bad) and two == value, (r, bad, two)
        assert pbit["value"] == value and not pbit["post_equal"] and pbit["post_diff"] == {"lat": 1, "pk": 0}, pbit


@pytest.mark.parametrize("inject", ["post", "selection", "scale", "nan"])
def test_union_t_1024_startup_case_post_write_is_information(overrides, monkeypatch, inject):
    """Plan 30 step 2 (the lead's ruling after j81, where 1024 x 262,144 scored inf on every rank on a post-write
    difference alone): the colocated 1024-row startup case (`union_t_case_run`, T 1024, nr 128: one block per rank,
    shared by the two LNC2 programs; the flat CP path at C 32768 standing for 262,144) on 8 emulated ranks with the
    emulated device front (`_device_front`):
      post       the front-only run's post-write caches differ from the served run's (one latent element flipped after
                 its writes, as separately compiled graphs may round them): every rank PASSES, and the line reports the
                 difference as information (lat 1 element, pk 0);
      selection  the front-only run's selection is not the served run's (the front's noise drawn anew for that run: its
                 own top-512 is exact, the served y was computed over the other): every rank FAILS (rows past TOL);
      scale      the served y x 1.03 (a systematic error every group shares): every rank FAILS;
      nan        a non-finite row of the served y: every rank FAILS (inf)."""
    from merlin.serving.glm5_flash.service import selftest

    C, T = 32768, 1024
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    front11, front977 = _device_front(0.004, 11), _device_front(0.004, 977)
    monkeypatch.setattr(dsa, "prefill_front_long", front11)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    assert dsa.split_ok(T, W) and not dsa.block_dup_ok(T, W) and dsa.front_long_t_ok(T // W, C)
    assert dsa.union_t_on(C) and C <= dsa.CP_SEG_FROM_TOKENS
    coll, cpu, world, tl = _Coll(W), _Coll(W), _ThreadWorld(W), threading.local()
    monkeypatch.setattr(selftest, "_world_gather", lambda v: world(tl.r, v))
    real_front, real_served = selftest._union_front_region, selftest._t512_union_region

    def front_region(*a, **k):  # (args: x, w, lat, pk, ...: the run's fresh copies of the caches)
        if inject == "selection":  # (every rank's served front call is done: the served mask gather needs them all)
            dsa.prefill_front_long = front977
        try:
            out = real_front(*a, **k)
        finally:  # (every rank's front-only front call is done: its mask gather needs them all)
            dsa.prefill_front_long = front11
        if inject == "post":
            a[2].reshape(-1).view(torch.int16)[-1] ^= 1
        return out

    def served_region(*a, **k):
        y = real_served(*a, **k)
        if inject == "scale":
            return y * 1.03
        if inject == "nan":
            y = y.clone()
            y.reshape(T, -1)[0, 0] = float("nan")
        return y

    monkeypatch.setattr(selftest, "_union_front_region", front_region)
    monkeypatch.setattr(selftest, "_t512_union_region", served_region)
    logs = [[] for _ in range(W)]

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        gather = lambda t: list(cpu.ag(r)(t.unsqueeze(0)).unbind(0))  # noqa: E731
        total = lambda t: cpu.ag(r)(t.unsqueeze(0)).sum(0)  # noqa: E731
        return selftest.union_t_case_run(T, C, W, r, dsa.split_rows(T, W, r), w, w, lambda f: f, torch.device("cpu"),
                                         logs[r].append, coll.ag(r), coll.rs(r), gather, total)

    errs = _run_ranks(one)
    print(inject, errs, *logs[0][:1], sep="\n")
    for r, e in enumerate(errs):
        line = next(ln for ln in logs[r] if "strict, the front-only run's selection" in ln)
        if inject == "post":
            assert e <= selftest.TOL, (r, e, line)
            assert "post-write caches bitwise the served run's False (information, not gated: elements differing " \
                   "lat 1 of " in line and ", pk 0 of " in line, line
        else:
            assert not e <= selftest.TOL and any("FAIL rank" in ln for ln in logs[r]), (r, e, line)
            assert "post-write caches bitwise the served run's True" in line, line
        if inject == "nan":
            assert e == float("inf") and "finite False" in line, line
        if inject == "selection":
            assert "selection exact on its own scores True" in line, line


def test_bench_logical_inverts_stripe():
    """The rung-2 bench's reference reassembles the logical arena from the ranks' stripes (`_stripe`'s inverse)."""
    from merlin.serving.glm5_flash.bench import t512_union as B

    t = torch.arange(4 * W * 6 * 3, dtype=torch.float32).view(-1, 3)
    st = _stripe(t, W, 4)
    assert torch.equal(B._logical([st[r] for r in range(W)], 4, W), t)


def test_bench_case_record(overrides, monkeypatch, tmp_path, capsys):
    """The rung-2 bench's checks on 8 emulated ranks (C 32768, flat, the deepest chunk; the union form on through the
    test kernels): `case_record` (both layouts' y bitwise, the debug selection exact on the own scores, `_reference_rows`'
    fp32 reference with the device's selection and the post-write stripes reassembled close to y) and
    `_selftest_verdict` on its records; `_gather_stripe` over a gloo group; the core list parses
    NEURON_RT_VISIBLE_CORES."""
    import functools
    import json

    import torch.distributed as dist

    from merlin.serving.glm5_flash.bench import t512_union as B
    from merlin.serving.glm5_flash.service import selftest

    C, nv = 32768, 498
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    _project_all_rows(monkeypatch)
    coll = _Coll(W)

    def one(r):
        w = _weights(64 // W, r)
        inputs = selftest.t512_union_case_inputs(C, W, r, 7 + C, C - 512, nv)
        lay = selftest.t512_union_layouts(W, r)
        reg = functools.partial(selftest._t512_union_region, C=C, ag=coll.ag(r), rs=coll.rs(r))
        run = lambda f, k: selftest.t512_union_run_layout(f, w, inputs, lay[k], torch.device("cpu"))  # noqa: E731
        (y_n, _), (y_o, _) = run(reg, "blocks"), run(reg, "rowsplit")
        dbg, post = run(functools.partial(reg, rows=B.ROWS), "blocks")
        return w, inputs, y_n, y_o, dbg, post

    res = _run_ranks(one)
    post_all = {k: [res[r][5][k] for r in range(W)] for k in ("lat", "pk")}
    recs = []
    for r in range(W):
        w, inputs, y_n, y_o, dbg, _ = res[r]
        rec = B.case_record(C, C - 512, nv, r, W, inputs[0], w, y_n, y_n, y_o, dbg, post_all)
        assert rec["bitwise_new_old"] and rec["deterministic"] and rec["debug_equals_prod"] and rec["finite"], rec
        assert rec["exact_own"] and set(rec["selected"]) == {512} and not rec["segmented"], rec
        assert sorted(rec["y_new_ref_rel"]) == [t for t in B.ROWS if t < nv]
        assert rec["y_new_ref_rel_max"] < 1e-2 and rec["y_old_ref_rel_max"] < 1e-2 and rec["scores_rel_max"] < 1e-2, rec
        recs.append(dict(rec, layer_ms_blocks=1.0, layer_ms_rowsplit=2.0))
    recs.append(dict(C=C, start=C - 1024, n_valid=512, rank=0, error="RuntimeError: x"))
    (tmp_path / "selftest.json").write_text(json.dumps(recs))
    assert B._selftest_verdict(tmp_path) == 3  # (incomplete: 2 of 10 cases, one of them an error)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"RESULT 512x{C} start {C - 512} (8 ranks, flat): bitwise new==old True"), lines
    assert "ERROR on rank(s) [0]" in lines[1] and lines[-1] == "VERDICT selftest: FAIL", lines
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        t = torch.randn(64, 8).to(torch.bfloat16)
        assert torch.equal(B._gather_stripe(t, 1)[0], t)
    finally:
        dist.destroy_process_group()
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "8,9,10-15")
    assert B._cores(8) == list(range(8, 16))
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-31")
    assert B._cores(32) == list(range(32))


def test_bench_comm_ports_outside_ephemeral():
    """The bench's NEURON_RT_ROOT_COMM_ID ports (j13: roots inside the ephemeral range failed the 32-rank bootstrap):
    the service's, alternating between sequential runs, outside the host's ephemeral range."""
    from merlin.serving.glm5_flash.bench import t512_union as B
    from merlin.serving.glm5_flash.service import settings as S

    lo, hi = B.ephemeral_ports()
    ports = B.comm_ports(3)
    assert ports == [S.COMM_PORTS[0], S.COMM_PORTS[1], S.COMM_PORTS[0]], ports
    assert all(not lo <= p <= hi for p in ports) and lo <= 32768 and hi >= 60999 - 1, (lo, hi)


def test_bench_arms_select_in_process(monkeypatch):
    """Plan 7: the bench's arms set dsa's reference selectors in the rank process (no environment flag; the union /
    fused front are the served defaults): "off" the scan + torch front, "old" the strided T 512 rows, "new" the
    served path."""
    import inspect

    from merlin.serving.glm5_flash.bench import t512_union as B

    for name in ("PREFILL_UNION", "PREFILL_FRONT_LONG", "PREFILL_BLOCK_DUP"):
        monkeypatch.setattr(dsa, name, getattr(dsa, name))  # (restored after the test)
    assert "GLM_DSA_PREFILL" not in inspect.getsource(B)
    for arm, want in B.ARMS.items():
        assert B.select_arm(arm) == want, arm
    assert B.select_arm("new") == dict(union=True, front_nki=True, block_dup=True)
    assert (dsa.PREFILL_UNION, dsa.PREFILL_FRONT_LONG, dsa.PREFILL_BLOCK_DUP) == (True, True, True)
    assert B.select_arm("off") == dict(union=False, front_nki=False, block_dup=True) and not dsa.union_t_on(1 << 20)


def test_bench_selftest_case(overrides, monkeypatch):
    """The rung-2 bench's whole per-case body (`_selftest_case`: both layouts, the debug region, the stripe gather,
    `case_record`, the timing loop with its CPU barrier) on 8 emulated ranks (CPU regions, the gloo collectives
    replaced by the threads' barrier collectives): every check passes and both layer times are recorded."""
    import functools
    import types

    import torch.distributed as dist

    from merlin.serving.glm5_flash.bench import t512_union as B
    from merlin.serving.glm5_flash.service import selftest

    C = 32768
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", _union_ref_kernel)
    _project_all_rows(monkeypatch)
    coll, gcoll, tl = _Coll(W), _Coll(W), threading.local()
    monkeypatch.setattr(B, "_gather_stripe", lambda t, world: list(gcoll.ag(tl.r)(t.unsqueeze(0)).unbind(0)))
    monkeypatch.setattr(dist, "all_reduce", lambda t: [gcoll.ag(tl.r)(t.view(1, -1))] and None)
    a = types.SimpleNamespace(seed=7, reps=1)
    logs = [[] for _ in range(W)]

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        reg = functools.partial(selftest._t512_union_region, C=C, ag=coll.ag(r), rs=coll.rs(r))
        return B._selftest_case(a, C, C - 512, 498, W, r, (w, w), {"blocks": reg, "rowsplit": reg},
                                functools.partial(reg, rows=B.ROWS), selftest.t512_union_layouts(W, r),
                                torch.device("cpu"), logs[r].append, 0.0)

    recs = _run_ranks(one)
    for r, rec in enumerate(recs):
        assert "timing_error" not in rec and rec["layer_ms_blocks"] > 0 and rec["layer_ms_rowsplit"] > 0, rec.get("timing_error")
        assert rec["bitwise_new_old"] and rec["deterministic"] and rec["exact_own"], rec
        assert rec["y_new_ref_rel_max"] < 1e-2 and rec["y_old_ref_rel_max"] < 1e-2, rec
        assert any("layer ms new" in ln for ln in logs[r]), logs[r]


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
