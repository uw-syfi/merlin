"""CPU tests (NKI simulator) of issue #75 part 1: the fused long-context prefill indexer front
`dsa_prefill_front_long_nki.dsa_prefill_front_long` (opt-in `GLM_DSA_PREFILL_FRONT_NKI=1`).

(a) the layout helper: Ppad >= P, the phase-1 / phase-2 partition tilings, every bucket 32k .. 1M at nr 64 / 128 / 256;
(b) the kernel (simulated, LNC2 grid) through `dsa.prefill_front_long`: the packed mask equals
    `pack_pools(select_pools(s, pos, tie="lift"))` of its own scores s bit for bit (designed exact ties straddling
    the 512th score, rows with <= 512 / exactly 512 / 513 visible pools, scattered positions, a bucket whose P is not a
    power of two, an arena base > 0, nr 64 / 128 / 256), and s equals torch `arena_scores` to fp32 rounding;
(c) the wiring: `arena_forward` (random weights, torch attention override) with the flag on vs off: the same pool
    selection on every row (or on all but near ties), y equal where the selections are equal, and the flag-on
    selection exact on the kernel's own scores; the flag is default off and leaves the torch front untouched;
(d) the row-packed output (`rows_t=1`, for issue #74's `GLM_DSA_PREFILL_UNION`): `pack_rows_t(select_pools(s, pos,
    tie="lift"))` of the kernel's own scores bit for bit (open tails, small / 512 / 513-visible rows, padding rows past
    the context, ties, Ppad > P, a phase-3 tail chunk, fewer than 8 rows per phase-2 group), and its wiring into
    `arena_forward` and `_cp_prefill_segmented`, with and without the TP row split, against the torch front's
    row-packed mask; units smaller than a block (nr 16 .. 128: one contiguous unit per LNC2 program, issue #125);
(e) issue #125, T 512 at TP 8: `rows_t_blocks`, `split_contig`, `arena_forward` and `_cp_prefill_segmented` on 8
    emulated ranks with the half-block split (bitwise the unsplit forward), and the rowsplit guard.
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
K = pytest.importorskip("merlin.serving.glm5_flash.neuron.ops.dsa_prefill_front_long_nki")


def _np(t):
    import numpy as np

    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy() if t.dtype != torch.int32 else t.contiguous().numpy().astype(np.int32)


CALLS = []  # (nr, rows_t) of every simulated call (the wiring tests check which form ran)


def sim_front(q, wts, pkc, aux2, n_pools, debug=0, rows_t=0):
    """The kernel under the NKI CPU simulator on the LNC2 grid (the `use_prefill_front_long` override signature)."""
    import numpy as np

    CALLS.append((q.shape[0], rows_t))
    f = nki.simulate(nki.jit(K.dsa_prefill_front_long))[dsa.PREFILL_PROGS]
    kw = {"rows_t": rows_t} if rows_t else {}
    out = f(q=_np(q), wts=_np(wts), pkc=_np(pkc), aux2=_np(aux2), n_pools=n_pools, debug=debug, **kw)
    outs = out if isinstance(out, (tuple, list)) else (out,)
    packed = torch.from_numpy(np.asarray(outs[0]).astype(np.float32)).to(torch.bfloat16)
    if debug:
        return packed, torch.from_numpy(np.asarray(outs[1], dtype=np.float32))
    return packed


@pytest.fixture
def sim_kernel():
    prev = dsa.use_prefill_front_long(sim_front)
    yield
    dsa.use_prefill_front_long(prev)


# ------------------------------------------------------------------------------------------------ (a) layout
@pytest.mark.parametrize("nr", [64, 128, 256, 512])
@pytest.mark.parametrize("C", [32768, 65536, 131072, 135168, 229376, 262144, 524288, 1048576])
def test_layout(nr, C):
    P = C // 4
    lay = K.front_long_layout(P, nr, 2)
    assert lay["Ppad"] >= P and lay["Ppad"] == lay["s2"] * lay["W"] and lay["W"] % 64 == 0
    assert lay["R1"] * lay["s1"] == 128 and lay["R2"] * lay["s2"] == 128
    assert lay["nr_p"] % lay["R2"] == 0 and lay["nr_p"] % lay["R1"] == 0
    assert lay["Ppad"] % (lay["s1"] * K.SC) == 0 and lay["W"] <= K.WMAX + 1024
    assert lay["Ppad"] - P < max(1024 * lay["s1"], P // 4)


# ------------------------------------------------------------------------------------------------ (b) the kernel
def _case(nr, P, base, kind, seed):
    g = torch.Generator().manual_seed(seed)
    ntok = base + 4 * P + 8192  # pools past P exist in the arena (garbage, invisible)
    pk = torch.randn(ntok // 4, 128, generator=g).to(torch.bfloat16)
    q = (torch.randn(nr, 32, 128, generator=g) * 0.3).to(torch.bfloat16)
    w = torch.randn(nr, 32, generator=g) * 0.2
    start = 4 * P - nr - 1
    pos = (start + torch.arange(nr)).to(torch.int32)
    if kind == "ties":  # 600 equal pools (the same key) with positive weights: exact ties straddle the 512th score
        b0 = base // 4
        pk[b0 + 100:b0 + 700] = pk[b0 + 3]
        w = w.abs()
        q[:, :, :] = q[0:1]
    if kind == "mixed":  # scattered positions: small rows, the 512 / 513 visible-pool edges, pos 0, the last one
        pos = torch.randint(0, 4 * P, (nr,), generator=g).to(torch.int32)
        pos[:6] = torch.tensor([0, 2046, 2047, 2051, 2052, 4 * P - 1], dtype=torch.int32)
    if kind == "zeros":  # many exact 0.0 / -0.0 scores (relu): the k-th value is often 0 with ties
        w[:, 1:] = 0.0
        w[: nr // 2, 0] = -w[: nr // 2, 0].abs()
    return q, w, pk, pos


@pytest.mark.parametrize("nr,P,base,kind", [
    (256, 2048, 0, "rand"), (256, 8192, 4096, "ties"), (128, 4096, 2048, "mixed"), (64, 8192, 0, "rand"),
    (64, 4096, 6144, "zeros"), (256, 2560, 2048, "mixed"), (128, 9728, 0, "rand"),
])
def test_kernel_exact_on_own_scores(sim_kernel, nr, P, base, kind):
    q, w, pk, pos = _case(nr, P, base, kind, seed=nr + P + base)
    bs = torch.tensor([base], dtype=torch.int32)
    packed, sc = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=True)
    assert packed.shape == (nr, P // 8) and packed.dtype == torch.bfloat16 and sc.shape == (nr, P)
    sel = dsa.select_pools(sc.view(1, nr, P), pos.view(1, nr), tie="lift").view(nr, P)
    assert torch.equal(packed.float(), dsa.pack_pools(sel).float())
    assert torch.equal(dsa.unpack_pools(packed), sel)
    ref = dsa.arena_scores(q, w, pk, bs.expand(nr), P, nr)
    rel = float((sc - ref).norm() / ref.norm().clamp_min(1e-30))
    assert rel <= 1e-6, rel
    ref_sel = dsa.select_pools(ref.view(1, nr, P), pos.view(1, nr), tie="lift").view(nr, P)
    assert int((ref_sel != sel).any(1).sum()) <= max(1, nr // 64)  # near ties only (fp32 rounding of q . k)
    # production call (no scores out): the same mask
    packed2, sc2 = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=False)
    assert sc2 is None and torch.equal(packed2.float(), packed.float())


# ------------------------------------------------------------------------------------------------ (c) the wiring
def _weights():
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights as w

    return w(8, 0)


def _ref_attn():
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _prefill_ref_kernel

    return _prefill_ref_kernel


def test_flag_default_off():
    assert os.environ.get("GLM_DSA_PREFILL_FRONT_NKI", "0") == "1" or not dsa.PREFILL_FRONT_LONG
    assert not dsa.front_long_ok(256, 1 << 20) or dsa.PREFILL_FRONT_LONG


def test_front_long_ok_bounds(sim_kernel, monkeypatch):
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    assert dsa.front_long_ok(256, 32768)
    assert dsa.front_long_ok(256, 1 << 20)
    assert dsa.front_long_ok(256, 1 << 21)
    assert not dsa.front_long_ok(256, (1 << 21) + 32)  # exceeds s2 <= 128 (2M tokens)
    assert not dsa.front_long_ok(256, 32768 + 4)  # P not a multiple of 8


def test_padding_rows_clamp_past_n_pools(sim_kernel):
    """When Ppad > P, padding rows with pos >= 4 * P + 3 must keep pad pools [P, Ppad) invisible (matching select_pools)."""
    nr, P, base = 256, 2560, 2048  # Ppad = 3072 > P = 2560
    q, w, pk, pos = _case(nr, P, base, "mixed", seed=99)
    pos[-8:] = torch.tensor([4 * P + 4 * k for k in range(8)], dtype=torch.int32)
    bs = torch.tensor([base], dtype=torch.int32)
    packed, sc = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=True)
    sel = dsa.select_pools(sc.view(1, nr, P), pos.view(1, nr), tie="lift").view(nr, P)
    assert torch.equal(packed.float(), dsa.pack_pools(sel).float())


@pytest.mark.parametrize("split", [False, True])
def test_arena_forward_flag_on_equals_torch_front(sim_kernel, monkeypatch, split):
    w = _weights()
    g = torch.Generator().manual_seed(17)
    T, tp, C, start, nv, base, slot = 512, 2, 8192, 6144, 512, 2048, 1
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(ar0[k].dtype)
    x = (torch.randn(1, T, dsa.HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    args = (i32([slot]), i32([base]), i32([start]), i32([nv]), C)
    prev = dsa.use_arena_prefill_kernel(_ref_attn())

    def run(on):
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", on)
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
        ar = {k: v.clone() for k, v in ar0.items()}
        if not split:
            return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, debug=True)
        payloads = []

        def record(t):
            payloads.append(t.clone())
            return torch.cat([t] * tp)

        for r in range(tp):
            own = torch.tensor(dsa.split_rows(T, tp, r), dtype=torch.int32)
            arr = {k: v.clone() for k, v in ar0.items()}
            dsa.arena_forward(x, w, arr["lat"], arr["pk"], arr["rik"], arr["rig"], *args, own_rows=own,
                              mask_gather=record, debug=True)
        full = torch.cat(payloads)
        own = torch.tensor(dsa.split_rows(T, tp, 0), dtype=torch.int32)
        return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                 mask_gather=lambda t: full, debug=True)

    try:
        on, off = run(True), run(False)
    finally:
        dsa.use_arena_prefill_kernel(prev)
    P = C // 4
    sel_on, sel_off = on["poolsel"][0].bool()[:nv], off["poolsel"][0].bool()[:nv]
    diff = (sel_on != sel_off).any(1)
    assert int(diff.sum()) <= max(1, nv // 64), int(diff.sum())
    same = ~diff
    assert torch.equal(on["y"][0, :nv][same], off["y"][0, :nv][same])
    rel = float((on["scores"] - off["scores"]).norm() / off["scores"].norm())
    assert rel <= 1e-6, rel
    if not split:  # the kernel's selection is select_pools of its own scores
        pos = (start + torch.arange(T, dtype=torch.int32)).view(1, T)
        sel = dsa.select_pools(on["scores"].view(1, T, P), pos, tie="lift")[0]
        assert torch.equal(sel[:nv], sel_on)


# ------------------------------------------------------------------------------------------------ (d) row-packed output
@pytest.mark.parametrize("nr,P,base,kind", [
    (256, 2048, 0, "rand"), (256, 8192, 4096, "ties"), (256, 2560, 2048, "mixed"), (512, 9728, 0, "mixed"),
    (256, 4096, 6144, "zeros"), (128, 4096, 2048, "mixed"), (128, 9728, 0, "ties"),
    (64, 4096, 2048, "mixed"), (64, 8192, 4096, "ties"), (64, 9728, 0, "zeros"), (32, 4096, 0, "mixed"),
    (16, 2048, 2048, "ties"),
])
def test_kernel_rows_t_exact_on_own_scores(sim_kernel, nr, P, base, kind):
    """nr 128: two 64-row units per block (one per LNC2 program, contiguous writes: issue #125), interleaved by
    `prefill_front_long`; nr < 128 (issue #125's half-block split): the unit form [2 P, nr / 16]."""
    q, w, pk, pos = _case(nr, P, base, kind, seed=nr + P + base + 1)
    if kind == "mixed":  # padding rows past the context (every pool visible; the pad pools [P, Ppad) are not)
        pos[-5:] = torch.tensor([4 * P, 4 * P + 3, 4 * P + 4, 4 * P + 4096, 8 * P], dtype=torch.int32)
    bs = torch.tensor([base], dtype=torch.int32)
    st, sc = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=True, rows_t=True)
    sel = dsa.select_pools(sc.view(1, nr, P), pos.view(1, nr), tie="lift").view(nr, P)
    if nr % 128 == 0:
        assert st.shape == (nr // 128 * P, 16) and st.dtype == torch.bfloat16 and sc.shape == (nr, P)
        assert torch.equal(st.float(), dsa.pack_rows_t(sel).float())
    else:  # one unit per program: pack_rows_t of each program's rows
        h = nr // 2
        assert st.shape == (2 * P, nr // 16) and st.dtype == torch.bfloat16
        assert torch.equal(st.float(), torch.cat([dsa.pack_rows_t(sel[:h]), dsa.pack_rows_t(sel[h:])]).float())
    assert torch.equal(dsa.unpack_rows_t(st, P), sel)
    # the pool-packed form of the same inputs (same scores, same selection) and the production call (no scores out)
    packed, sc1 = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=True)
    assert torch.equal(sc1, sc) and torch.equal(dsa.unpack_pools(packed), sel)
    st2, sc2 = dsa.prefill_front_long(q, w, pk, bs, pos, P, debug=False, rows_t=True)
    assert sc2 is None and torch.equal(st2.float(), st.float())


@pytest.mark.skipif(os.environ.get("GLM_TEST_SLOW", "0") != "1", reason="minutes under the simulator (GLM_TEST_SLOW=1)")
def test_kernel_rows_t_few_rows_per_group(sim_kernel):
    """P 131072 (s2 32): 4 rows per phase-2 group, so each 8-row value of a block spans two groups."""
    nr, P = 256, 131072
    q, w, pk, pos = _case(nr, P, 0, "mixed", seed=5)
    st, sc = dsa.prefill_front_long(q, w, pk, torch.zeros(1, dtype=torch.int32), pos, P, debug=True, rows_t=True)
    sel = dsa.select_pools(sc.view(1, nr, P), pos.view(1, nr), tie="lift").view(nr, P)
    assert torch.equal(st.float(), dsa.pack_rows_t(sel).float())


def test_front_long_t_ok(sim_kernel, monkeypatch):
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    assert dsa.front_long_t_ok(256, 65536) and dsa.front_long_t_ok(2048, 1 << 20)
    assert dsa.front_long_t_ok(128, 65536)  # 64 rows per program: half a block each
    assert dsa.front_long_t_ok(64, 65536) and dsa.front_long_t_ok(16, 65536)  # issue #125: parts of a block
    assert not dsa.front_long_t_ok(8, 65536)  # fewer than 8 rows per program
    assert not dsa.front_long_ok(96, 65536) and not dsa.front_long_t_ok(96, 65536)  # 48 rows per program
    assert dsa.front_long_ok(256, 65536 + 32) and not dsa.front_long_t_ok(256, 65536 + 32)  # P % 128 != 0
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", False)
    assert not dsa.front_long_t_ok(256, 65536)


def _union_on(monkeypatch):
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _union_t_ref_kernel

    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    return dsa.use_arena_union_t_kernel(_union_t_ref_kernel)


def _compare_on_off(on, off, nv, T, start, P, split):
    """The fused front's row-packed mask vs the torch front's: the same selection but for near ties, y equal when the
    selections are, and (no split: the scores are every row's) exact on the kernel's own scores."""
    sel_on, sel_off = on["poolsel"][0].bool(), off["poolsel"][0].bool()
    diff = (sel_on[:nv] != sel_off[:nv]).any(1)
    assert int(diff.sum()) <= max(1, nv // 64), int(diff.sum())
    if torch.equal(sel_on, sel_off):
        assert torch.equal(on["y"], off["y"])
    rel = float((on["scores"] - off["scores"]).norm() / off["scores"].norm())
    assert rel <= 1e-6, rel
    if not split:
        pos = (start + torch.arange(T, dtype=torch.int32)).view(1, T)
        sel = dsa.select_pools(on["scores"].view(1, T, P), pos, tie="lift")[0]
        assert torch.equal(sel, sel_on)  # every row, the padding rows past n_valid included


@pytest.mark.parametrize("split,tp", [(False, 1), (True, 2), (True, 4)])
def test_arena_forward_union_rows_t(sim_kernel, monkeypatch, split, tp):
    """`arena_forward` with the row-packed union form (#74): the fused front (rows_t) vs the torch front; tp 4: 128 own
    rows, one block shared by the two LNC2 programs."""
    w = _weights()
    g = torch.Generator().manual_seed(23)
    T, C, start, nv, base, slot = 512, 8192, 7168, 400, 2048, 1  # rows past 400: padding
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(ar0[k].dtype)
    x = (torch.randn(1, T, dsa.HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    args = (i32([slot]), i32([base]), i32([start]), i32([nv]), C)
    prev = _union_on(monkeypatch)

    def run(on):
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", on)
        ar = {k: v.clone() for k, v in ar0.items()}
        if not split:
            return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, debug=True)
        payloads = []

        def record(t):
            payloads.append(t.clone())
            return torch.cat([t] * tp)

        for r in range(tp):
            own = torch.tensor(dsa.split_rows(T, tp, r), dtype=torch.int32)
            arr = {k: v.clone() for k, v in ar0.items()}
            dsa.arena_forward(x, w, arr["lat"], arr["pk"], arr["rik"], arr["rig"], *args, own_rows=own,
                              mask_gather=record, debug=True)
        full = torch.cat(payloads)
        own = torch.tensor(dsa.split_rows(T, tp, 0), dtype=torch.int32)
        return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                 mask_gather=lambda t: full, debug=True)

    try:
        CALLS.clear()
        on = run(True)
        assert CALLS and all(rt == 1 and n == T // (tp if split else 1) for n, rt in CALLS), CALLS
        CALLS.clear()
        off = run(False)
        assert not CALLS
    finally:
        dsa.use_arena_union_t_kernel(prev)
    _compare_on_off(on, off, nv, T, start, C // 4, split)


@pytest.mark.parametrize("split", [False, True])
def test_cp_prefill_segmented_union_rows_t(sim_kernel, monkeypatch, split):
    """`_cp_prefill_segmented` (2 emulated CP ranks, segments of 4096 tokens) with the row-packed union form: the fused
    front (rows_t, on the all-gathered keys) vs the torch front, on every rank."""
    import threading

    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _arena, _Coll, _stripe
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights as cp_weights

    cpw, T, C = 2, 512, 8192
    monkeypatch.setattr(dsa, "ARENA_CP", cpw)
    monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", 4096)
    monkeypatch.setattr(dsa, "CP_SEG_TOKENS", 4096)
    S = dsa.stripe(cpw)
    ar = _arena(2 * S + 2 * C, 11)
    g = torch.Generator().manual_seed(12)
    x = torch.randn(1, T, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    base, start, nv = S + C, C - T, 450
    stripes = {k: _stripe(ar[k], cpw, dsa.ARENA_PAGE if k == "lat" else dsa.PK_PAGE) for k in ("lat", "pk")}
    prev = _union_on(monkeypatch)

    def run(on):
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", on)
        coll = _Coll(cpw)
        out, err = [None] * cpw, []

        def one(r):
            try:
                torch.set_num_threads(2)
                w = cp_weights(64 // 8, r)
                lat, pk = stripes["lat"][r].clone(), stripes["pk"][r].clone()
                rik, rig = ar["rik"].clone(), ar["rig"].clone()
                kw = {}
                if split:
                    kw = dict(own_rows=torch.tensor(dsa.split_rows(T, cpw, r), dtype=torch.int32),
                              mask_gather=coll.ag(r))
                out[r] = dsa.arena_forward(x, w, lat, pk, rik, rig, i32([2]), i32([base + r]), i32([start]),
                                           i32([nv]), C, debug=True, coll=(coll.ag(r), coll.rs(r)), **kw)
            except BaseException as e:  # noqa: BLE001
                err.append((r, e))
                coll.bar.abort()
                raise

        th = [threading.Thread(target=one, args=(r,)) for r in range(cpw)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert not err, err
        return out

    try:
        CALLS.clear()
        on = run(True)
        assert len(CALLS) == cpw and all(rt == 1 and n == T // (cpw if split else 1) for n, rt in CALLS), CALLS
        CALLS.clear()
        off = run(False)
        assert not CALLS
    finally:
        dsa.use_arena_union_t_kernel(prev)
    for r in range(cpw):
        _compare_on_off(on[r], off[r], nv, T, start, C // 4, split)


# ------------------------------------------------------------------------------------------------ (e) T 512 at TP 8
# Issue #125: the small-chunk row split (T 512 at TP 8: 64 own rows, not whole 128-row blocks) as contiguous halves of a
# block (`split_contig`, union on): each rank's front emits the unit form, the all-gather lays the units out in row
# order, `rows_t_blocks` interleaves them into `pack_rows_t`'s rows and the row-packed union form serves the chunk.
@pytest.mark.parametrize("un", [8, 16, 32, 64, 128])
def test_rows_t_blocks(un):
    g = torch.Generator().manual_seed(un)
    N, P = 512, 1152
    sel = torch.rand(N, P, generator=g) < 0.3
    sel[:, :7] = True
    sel[-3:] = False  # (empty rows)
    units = torch.cat([dsa.pack_rows_t(sel[u:u + un]) for u in range(0, N, un)])
    assert units.shape == (N // un * P, min(un, 128) // 8)
    st = dsa.rows_t_blocks(units, P)
    assert torch.equal(st.float(), dsa.pack_rows_t(sel).float())
    assert torch.equal(dsa.unpack_rows_t(units, P), sel) and torch.equal(dsa.unpack_rows_t(st, P), sel)


def test_split_contig(monkeypatch):
    monkeypatch.setattr(dsa, "PREFILL_UNION", False)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", None)
    assert not dsa.split_contig(512, 8)  # default (union off): the interleaved row split, unchanged
    monkeypatch.setattr(dsa, "PREFILL_UNION", True)
    assert dsa.split_contig(512, 8) and dsa.split_contig(256, 8) and dsa.split_contig(512, 16)
    assert dsa.split_contig_rows(512, 8, 3) == list(range(192, 256))
    assert not dsa.split_contig(1024, 8)  # the 128-row block split (split_ok)
    assert not dsa.split_contig(384, 8) and not dsa.split_contig(512, 1) and not dsa.split_contig(1024, 256)  # 4 rows


def _project_all_rows(monkeypatch):
    """The own rows' q_idx from the all-row projection (a CPU bf16 GEMM over a row subset rounds differently, which
    would move near-tie selections; these tests check the bookkeeping, as test_arena_forward_row_split_emulated)."""
    proj = dsa.project

    def f(x2, w_, idx_rows=None):
        q, lat, q_idx, ik, ig, wts = proj(x2, w_)
        return q, lat, (q_idx if idx_rows is None else q_idx.index_select(0, idx_rows)), ik, ig, wts

    monkeypatch.setattr(dsa, "project", f)


@pytest.mark.parametrize("fused", [True, False])
def test_arena_forward_t512_tp8_contig(sim_kernel, monkeypatch, fused):
    """T 512 on 8 emulated TP ranks (64 contiguous own rows each, the all-gather the concatenation of every rank's
    payload), the row-packed union form: the mask and y bitwise the unsplit forward's (row-packed union, the same
    front) on every row (exact key ties across the 512th, open tails, padding rows past n_valid), and the same mask
    as the flags-off forward (interleaved row split, torch front, scan) with y within its fp32 tolerance."""
    _project_all_rows(monkeypatch)
    w = _weights()
    g = torch.Generator().manual_seed(125)
    T, tp, C, start, nv, base, slot = 512, 8, 8192, 7680 - 4, 450, 2048, 1  # start % 2048 != 0: two superblocks
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(ar0[k].dtype)
    b0 = base // 4
    ar0["pk"][b0 + 100:b0 + 700] = ar0["pk"][b0 + 3]  # 600 equal keys: exact score ties
    x = (torch.randn(1, T, dsa.HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    args = (i32([slot]), i32([base]), i32([start]), i32([nv]), C)
    P = C // 4

    def fwd(own=None, gather=None):
        ar = {k: v.clone() for k, v in ar0.items()}
        return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                 mask_gather=gather, debug=True)

    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", fused)
    prev_s = dsa.use_arena_prefill_kernel(_ref_attn())
    prev = _union_on(monkeypatch)
    try:
        assert dsa.split_contig(T, tp)
        payloads = []

        def record(t):
            payloads.append(t.clone())
            return torch.cat([t] * tp)

        CALLS.clear()
        for r in range(tp):
            fwd(torch.tensor(dsa.split_contig_rows(T, tp, r), dtype=torch.int32), record)
        assert all(p.shape == ((2 * P, 4) if fused else (P, 8)) for p in payloads), [p.shape for p in payloads]
        if fused:
            assert CALLS and all(c == (T // tp, 1) for c in CALLS), CALLS
        full = torch.cat(payloads)
        sp = fwd(torch.tensor(dsa.split_contig_rows(T, tp, 0), dtype=torch.int32), lambda t: full)
        un = fwd()
        dsa.use_arena_union_t_kernel(None)
        monkeypatch.setattr(dsa, "PREFILL_UNION", False)
        monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", False)
        assert not dsa.split_contig(T, tp)
        payloads.clear()
        for r in range(tp):
            fwd(torch.arange(r, T, tp, dtype=torch.int32), record)
        full = torch.cat(payloads)
        off = fwd(torch.arange(0, T, tp, dtype=torch.int32), lambda t: full)
    finally:
        dsa.use_arena_union_t_kernel(prev)
        dsa.use_arena_prefill_kernel(prev_s)
    assert torch.equal(sp["poolsel"], un["poolsel"])
    assert torch.equal(sp["y"], un["y"])
    pos = (start + torch.arange(T, dtype=torch.int32)).view(1, T)
    if fused:  # the kernel's selection is select_pools of its own scores (every row, the padding rows included)
        sel = dsa.select_pools(un["scores"].view(1, T, P), pos, tie="lift")[0]
        assert torch.equal(sel, un["poolsel"][0].bool())
    ties = un["poolsel"][0, :, 100:700].sum(1)
    assert int(((ties > 0) & (ties < 600)).sum()) > 0  # some rows keep part of the tied pools
    diff = (sp["poolsel"][0].bool() != off["poolsel"][0].bool()).any(1)
    assert int(diff.sum()) <= (max(1, T // 64) if fused else 0), int(diff.sum())
    same = ~diff[:nv]
    rel = float((sp["y"][0, :nv][same] - off["y"][0, :nv][same]).norm() / off["y"][0, :nv][same].norm())
    assert rel <= 1e-2, rel


def test_cp_prefill_segmented_t512_tp8_contig(sim_kernel, monkeypatch):
    """`_cp_prefill_segmented` (8 emulated CP = TP ranks, segments of 4096 tokens) at T 512 with the half-block split
    and the fused front's unit form: y and the mask bitwise the unsplit segmented forward's on every rank."""
    import threading

    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _arena, _Coll, _stripe
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights as cp_weights

    _project_all_rows(monkeypatch)
    cpw, T, C = 8, 512, 16384
    monkeypatch.setattr(dsa, "ARENA_CP", cpw)
    monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", 4096)
    monkeypatch.setattr(dsa, "CP_SEG_TOKENS", 4096)
    S = dsa.stripe(cpw)
    ar = _arena(S + C, 31)
    g = torch.Generator().manual_seed(32)
    x = torch.randn(1, T, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    base, start, nv = S, C - T - 2048, 480
    stripes = {k: _stripe(ar[k], cpw, dsa.ARENA_PAGE if k == "lat" else dsa.PK_PAGE) for k in ("lat", "pk")}
    prev = _union_on(monkeypatch)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)

    def run(split):
        coll = _Coll(cpw)
        out, err = [None] * cpw, []

        def one(r):
            try:
                torch.set_num_threads(1)
                w = cp_weights(64 // cpw, r)
                lat, pk = stripes["lat"][r].clone(), stripes["pk"][r].clone()
                rik, rig = ar["rik"].clone(), ar["rig"].clone()
                kw = {}
                if split:
                    kw = dict(own_rows=torch.tensor(dsa.split_contig_rows(T, cpw, r), dtype=torch.int32),
                              mask_gather=coll.ag(r))
                out[r] = dsa.arena_forward(x, w, lat, pk, rik, rig, i32([2]), i32([base + r]), i32([start]),
                                           i32([nv]), C, debug=True, coll=(coll.ag(r), coll.rs(r)), **kw)
            except BaseException as e:  # noqa: BLE001
                err.append((r, e))
                coll.bar.abort()
                raise

        th = [threading.Thread(target=one, args=(r,)) for r in range(cpw)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert not err, err
        return out

    try:
        CALLS.clear()
        sp = run(True)
        assert len(CALLS) == cpw and all(c == (T // cpw, 1) for c in CALLS), CALLS
        un = run(False)
    finally:
        dsa.use_arena_union_t_kernel(prev)
    for r in range(cpw):
        assert torch.equal(sp[r]["poolsel"], un[r]["poolsel"]), r
        assert torch.equal(sp[r]["y"], un[r]["y"]), r


def test_rowsplit_union_guard(monkeypatch):
    """A row split `split_contig` does not take (T 384 at TP 8: 48 own rows) with the union on never reaches PR #67's
    `arena_union_prep`: the gathered pool-packed mask is re-packed by rows and the row-packed union form runs; the
    mask and y bitwise the unsplit row-packed forward's."""
    _project_all_rows(monkeypatch)
    w = _weights()
    g = torch.Generator().manual_seed(7)
    T, tp, C, start, nv, base, slot = 384, 8, 8192, 4096, 300, 2048, 1
    ar0 = dsa.new_arena(16384, 3)
    for k in ar0:
        ar0[k] = (torch.randn(ar0[k].shape, generator=g) * 0.5).to(ar0[k].dtype)
    x = (torch.randn(1, T, dsa.HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    args = (i32([slot]), i32([base]), i32([start]), i32([nv]), C)

    def fwd(own=None, gather=None):
        ar = {k: v.clone() for k, v in ar0.items()}
        return dsa.arena_forward(x, w, ar["lat"], ar["pk"], ar["rik"], ar["rig"], *args, own_rows=own,
                                 mask_gather=gather, debug=True)

    def no_prep(*a, **k):
        raise AssertionError("arena_union_prep reached")

    prev = _union_on(monkeypatch)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", False)
    monkeypatch.setattr(dsa, "arena_union_prep", no_prep)
    try:
        assert not dsa.split_contig(T, tp)
        payloads = []

        def record(t):
            payloads.append(t.clone())
            return torch.cat([t] * tp)

        for r in range(tp):
            fwd(torch.arange(r, T, tp, dtype=torch.int32), record)
        full = torch.cat(payloads)
        sp = fwd(torch.arange(0, T, tp, dtype=torch.int32), lambda t: full)
        un = fwd()
    finally:
        dsa.use_arena_union_t_kernel(prev)
    assert torch.equal(sp["poolsel"], un["poolsel"]) and torch.equal(sp["y"], un["y"])
