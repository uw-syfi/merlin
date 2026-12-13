"""CPU tests (no device) of issue #21's CP decode site fusion (`dsa.CP_FUSE`, the profile's `dsa_cp_fuse`).

(a) `cp_local_select_cand_tkg` (NKI simulator): sel bitwise the reference and the merge candidates [B, 2, 512]
    bitwise `dsa.cp_candidates` (`cp_decode`'s cs / cj gathers + stack; a zero score's sign aside, which the merge
    reads as +0.0): random scores, few-level ties, +-0.0, rows with few / no visible pools, every Pl regime;
(b) `cp_local_select_qk_tkg` (the scores in the kernel, level 2): scores within 1e-6 rel of `arena_scores`' expression,
    sel / candidates exact on the kernel's own scores (the reference select run on the kernel's scores), exact ties;
(c) `dsa_decode_tkg_lse_cp` (the 64-head attention with its arguments built in-kernel): bitwise `dsa_decode_tkg_lse`
    on `decode_kernel_args_cp`'s arguments, rows whose open pool another rank owns, tail counts 0-3, kept / dropped /
    padded entries, row ids clamped at the arena end;
(d) `cp_decode` in an 8-rank emulation (threads, barrier collectives; `test_dsa_cp`'s case) with the kernels'
    contracts (reference hooks): on the solo block (B 4 = n) fuse 1 is bitwise fuse 0 on every rank and fuse 2 equals
    the replicated arena's selection, y within 1e-2 (test_dsa_cp's bar); two requests per call (B 8, n 4) never take
    the fused path (bitwise fuse 0 at every level);
(e) the same with the real kernels under the NKI simulator, one solo verify block (B 4, n 4, C 32768: Pl 1024) on
    every rank: fuse 1 bitwise fuse 0; fuse 2 bitwise too on these inputs (equal selections);
(f) the wiring: the fusion level gate (`_fuse_level`, `_qk_ok`), `set_cp_fuse` (CP_FUSE 0 by default, kernels built
    only at a level >= 1) and the startup self-test `cp_decode_fuse_case_run` in the 8-rank emulation at levels 1 / 2.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_dsa_cp_fuse.py   (through runpytest.py / run2.sh)
"""

from __future__ import annotations

import os
import threading

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

K = 512
HAS_NKI = dsa._CP_SELECT is not None and dsa.cp_fuse_kernels() is not None
nki_only = pytest.mark.skipif(not HAS_NKI, reason="nki / libtorch_neuronx_lite not importable")


def bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


def _pz(c):
    """-0.0 -> +0.0 (the merge's view of a candidate score)."""
    return torch.where(c == 0, torch.zeros_like(c), c)


def _rows(B, Pl, cp, rank, g, few=True):
    """(base_r, start) [B] int32: deep rows at every pool phase, and (few) rows with 0 / ~300 / 513 visible pools."""
    base_r = (torch.arange(B, dtype=torch.int32) * 3 + 1) * dsa.stripe(cp) + rank
    P = Pl * cp
    start = torch.randint(P * 2, P * 4 - 1, (B,), generator=g).to(torch.int32)
    if few:
        for b, nv in zip(range(1, B), (0, 300, 513 + 512 * rank)):
            start[b] = 4 * nv + b % 4 - (1 if nv else -1)
    return base_r, start


# ------------------------------------------------------------------------------------------------ (a) candidates


@nki_only
@pytest.mark.parametrize("cp,Pl,B,kind", [(8, 1024, 4, "rand"), (8, 12288, 4, "rand"), (8, 12288, 4, "ties"),
                                          (8, 2048, 2, "zero"), (8, 4096, 3, "rand"), (8, 1024, 8, "ties"),
                                          (4, 8192, 8, "rand"), (8, 32768, 4, "ties")])
def test_local_candidates(cp, Pl, B, kind):
    g = torch.Generator().manual_seed(Pl + B + cp)
    if kind == "ties":
        sc = torch.randint(0, 5, (B, Pl), generator=g).float() * 0.25 - 0.5
    else:
        sc = torch.randn(B, Pl, generator=g)
    if kind == "zero":
        sc[:, ::3] = -0.0
        sc[:, 1::3] = 0.0
    for rank in (0, cp - 1):
        base_r, start = _rows(B, Pl, cp, rank, g)
        sel, cand = dsa._cp_select_call(0, sc, base_r, start, cp=cp, debug=0, cand=1)
        e_sel, e_cand = dsa.cp_local_select_ref(sc, base_r, start, cp, cand=1)
        assert bits_equal(sel, e_sel), (kind, rank)
        assert bits_equal(_pz(cand), _pz(e_cand)), (kind, rank, int((_pz(cand) != _pz(e_cand)).sum()))
        assert bool((cand[:, 1] < dsa._CP_BIG).sum(1).le(K).all())


# ------------------------------------------------------------------------------------------------ (b) scores in-kernel


@nki_only
@pytest.mark.parametrize("Pl,B", [(1024, 4), (12288, 4), (2048, 2), (4096, 3), (1024, 1), (32768, 4)])
def test_local_qk(Pl, B):
    cp = 8
    g = torch.Generator().manual_seed(Pl * 3 + B)
    q = torch.randn(B, 32, 128, generator=g).to(torch.bfloat16)
    wts = torch.rand(B, 32, generator=g) * 0.2 - 0.05
    pkc = torch.randn(1, Pl, 128, generator=g).to(torch.bfloat16)
    pkc[0, 100:160] = pkc[0, 7]  # exact ties among the top scores
    q[min(1, B - 1)] = 0  # a row of zero scores
    for rank in (0, 5):
        base_r, start = _rows(B, Pl, cp, rank, g)
        sel, cand, sc, pick = dsa._cp_select_call(2, q, wts, pkc, base_r, start, cp=cp, debug=1)
        _, _, e_sc, _ = dsa.cp_local_select_qk_ref(q, wts, pkc, base_r, start, cp, debug=1)
        den = e_sc.norm(dim=1).clamp_min(1e-30)
        assert float(((sc - e_sc).norm(dim=1) / den).max()) <= 1e-6
        o_sel, o_cand, o_pick = dsa.cp_local_select_ref(sc, base_r, start, cp, debug=1, cand=1)
        assert bits_equal(sel, o_sel) and bits_equal(pick, o_pick), rank
        assert bits_equal(_pz(cand), _pz(o_cand)), rank


# ------------------------------------------------------------------------------------------------ (c) attention args


@nki_only
@pytest.mark.parametrize("B,cp,rank", [(4, 8, 3), (4, 8, 0), (2, 8, 7), (4, 4, 1)])
def test_decode_lse_cp_bitwise(B, cp, rank):
    g = torch.Generator().manual_seed(B * 31 + cp + rank)
    H = 64
    npg = 12
    ntok = npg * dsa.ARENA_PAGE
    lat = (torch.randn(ntok, 512, generator=g) * 0.5).to(torch.bfloat16)
    q_lat = (torch.randn(B, H, 512, generator=g) * 0.05).to(torch.bfloat16)
    sel = torch.full((B, K), -1, dtype=torch.int32)
    for b in range(B):
        k = [512, 37, 300, 0][b % 4]
        sel[b, :k] = torch.randperm(5 * K, generator=g)[:k].sort().values.int()
    keep = (torch.rand(B, K, generator=g) < 0.7).float()
    # extents at stripes 1 / 2 (the second one's last local pages run past the arena: ids clamped)
    base_r = torch.tensor([dsa.stripe(cp) * (1 + b % 2) + rank for b in range(B)], dtype=torch.int32)
    start = torch.zeros(B, dtype=torch.int32)
    for b in range(B):  # open pools on this rank's page or another's, every phase (start + 1) % 4
        page = rank + cp * (b % 2) if b % 3 != 2 else (rank + 1) % cp
        start[b] = page * dsa.ARENA_PAGE + 4 * (11 + 5 * b) + (b % 4) - 1
    sel[B - 1, :40] = torch.arange(npg * K - 20, npg * K + 20, dtype=torch.int32)  # past the arena: clamped
    lat_rows = lat.view(ntok // 4, 2048)
    o, st = dsa.cp_fuse_kernels()[2][2](q_lat, lat_rows, sel, keep, base_r, start, cp=cp)
    args = dsa.decode_lse_cp_args(q_lat, lat, sel, keep, base_r, start, cp)
    e_o, e_st = dsa._DECODE_LSE[2](*args)
    trow, tcnt = dsa.decode_cp_tail(*dsa.cp_split_base(base_r, cp), start, cp)
    assert set(tcnt.tolist()) - {0.0}, tcnt  # some tails are this rank's
    assert bits_equal(o, e_o) and bits_equal(st, e_st), (B, cp, rank)


def test_decode_lse_cp_args_match_cp_decode():
    """The reference hook's argument builder is `cp_decode`'s own (the tail ops + `decode_kernel_args_cp`)."""
    g = torch.Generator().manual_seed(5)
    cp, B = 8, 4
    lat = torch.randn(16 * dsa.ARENA_PAGE, 512, generator=g).to(torch.bfloat16)
    q_lat = torch.randn(B, 64, 512, generator=g).to(torch.bfloat16)
    sel = torch.randint(-1, 2000, (B, K), generator=g).to(torch.int32)
    keep = (torch.rand(B, K, generator=g) < 0.5).float()
    for rank in range(cp):
        base_r = torch.full((B,), dsa.stripe(cp) + rank, dtype=torch.int32)
        start = torch.tensor([4 * 2048 * r + 4 * 7 + r % 4 for r in range(B)], dtype=torch.int32) + rank * 2048
        a = dsa.decode_lse_cp_args(q_lat, lat, sel, keep, base_r, start, cp)
        base, rk = dsa.cp_split_base(base_r, cp)
        op = torch.div(start + 1, 4, rounding_mode="floor")
        t_own, t_tok = dsa.cp_phys(base + op * 4, cp)
        tcnt = torch.where(t_own == rk, (start + 1 - op * 4).float(), torch.zeros(B))
        trow = torch.where(t_own == rk, torch.div(t_tok, 4, rounding_mode="floor"), torch.zeros_like(t_tok)).float()
        pb = torch.div(torch.div(base, dsa.stripe(cp), rounding_mode="floor") * dsa.ARENA_PAGE, 4,
                       rounding_mode="floor").float()
        e = dsa.decode_kernel_args_cp(q_lat, lat, pb, sel, keep > 0, trow, tcnt)
        assert all(bits_equal(x, y) for x, y in zip(a, e)), rank


# ------------------------------------------------------------------------------------------------ (d) 8-rank emulation


def _fuse_overrides(real: bool, fused: list | None = None):
    """(restore fn): CP select / attention routed to the kernels' contracts (real=False) or to the simulated kernels
    one call at a time (real=True); the torch-route pieces to their references. `fused` collects a tag per fused-kernel
    call (the local kernel with cand / scores, the fused attention)."""
    lock = threading.Lock()
    tag = (lambda t: fused.append(t)) if fused is not None else (lambda t: None)

    def sim(i):
        def f(*args, cp, debug, cand=0):
            B = args[1].shape[0]
            with lock:
                return dsa._cp_select_kernel(i, cand)[2 if B % 2 == 0 else 1](*args, cp=cp, debug=debug)
        return f

    def tagged(i, fn):
        def f(*args, **kw):
            if i == 2 or kw.get("cand"):
                tag(("select", i))
            return fn(*args, **kw)
        return f

    def lse_sim(*args):
        with lock:
            return dsa._DECODE_LSE[dsa.DECODE_PROGS](*args)

    def lse_cp(*args, cp):
        tag("attn")
        if not real:
            return dsa.decode_lse_cp_reference(*args, cp=cp)
        with lock:
            return dsa.cp_fuse_kernels()[2][dsa.DECODE_PROGS](*args, cp=cp)

    sel = (sim(0), sim(1), sim(2)) if real else dsa.CP_SELECT_REF
    prev = (dsa.use_decode_kernel(lambda *a: dsa.decode_lse_reference(*a)[0]),
            dsa.use_decode_lse_kernel(lse_sim if real else dsa.decode_lse_reference),
            dsa.use_decode_lse_cp_kernel(lse_cp),
            dsa.use_compact(dsa.compact_reference),
            dsa.use_cp_select(tuple(tagged(i, f) for i, f in enumerate(sel))))
    cp0 = dsa.ARENA_CP

    def restore():
        dsa.use_decode_kernel(prev[0])
        dsa.use_decode_lse_kernel(prev[1])
        dsa.use_decode_lse_cp_kernel(prev[2])
        dsa.use_compact(prev[3])
        dsa.use_cp_select(prev[4])
        dsa.ARENA_CP = cp0
    return restore


def _run_level(c, level, monkeypatch):
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    monkeypatch.setattr(dsa, "CP_FUSE", level)
    return T._striped(c)


def _solo(c):
    """test_dsa_cp's decode case cut to its first request (the solo verify block: B 4 = n)."""
    d = dict(c)
    for k in ("x", "base", "start", "slots", "nv"):
        d[k] = c[k][:4]
    d["B"] = 4
    return d


@pytest.mark.parametrize("solo", [False, True])
def test_cp_decode_fuse_emulated(solo, monkeypatch):
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    monkeypatch.setattr(dsa, "CP_FUSE_SCORES_MIN_POOLS", 0)  # (the case's Pl 2048: level 2 is gated off by default)
    fused = []
    restore = _fuse_overrides(real=False, fused=fused)
    dsa.ARENA_CP = T.W
    try:
        c = T._case("decode")
        if solo:
            c = _solo(c)
        base = _run_level(c, 0, monkeypatch)
        n_base = len(fused)
        f1 = _run_level(c, 1, monkeypatch)
        f2 = _run_level(c, 2, monkeypatch)
        rep = T._replicated(c)
    finally:
        restore()
    assert n_base == 0 and bool(fused) == solo, (n_base, len(fused))  # B 8 = 2 requests: the unfused site
    if solo:  # per site: level 1 the local + candidates kernel and the attention, level 2 the scores kernel instead
        n1 = fused.count(("select", 0))
        assert n1 >= T.W and fused.count(("select", 2)) == n1 and fused.count("attn") == 2 * n1, fused
    P = c["C"] // 4
    for r in range(T.W):
        assert bits_equal(f1[r][0]["y"], base[r][0]["y"]), r
        for k in ("lat", "pk", "rik", "rig"):
            assert torch.equal(f1[r][1][k], base[r][1][k]), (r, k)
        assert torch.equal(f1[r][0]["keep_all"], base[r][0]["keep_all"]), r
        if not solo:
            assert bits_equal(f2[r][0]["y"], base[r][0]["y"]), r
            continue
        # level 2: the selection is the replicated arena's (the kernel contract's scores are torch's expression)
        keep, gj = f2[r][0]["keep_all"], f2[r][0]["gj"]
        for b in range(c["B"]):
            got = torch.zeros(P, dtype=torch.bool)
            got[gj[b][keep[b]].long()] = True
            assert torch.equal(got, rep[r][0]["poolsel"][b, 0]), (r, b)
        assert T._rel(f2[r][0]["y"], rep[r][0]["y"]) <= 1e-2, r


def test_fuse_gates():
    """The fusion runs only on one-request calls on the select kernels (`_fuse_level`); level 2's scores only at
    CP_FUSE_SCORES_MIN_POOLS <= Pl <= CP_FUSE_SCORES_MAX_POOLS (`_qk_ok`)."""
    assert dsa._fuse_level(2, True, 4, 4) == 2 and dsa._fuse_level(1, True, 1, 1) == 1
    assert dsa._fuse_level(2, True, 8, 4) == 0 and dsa._fuse_level(2, True, 16, 4) == 0  # 2 / 4 requests per call
    assert dsa._fuse_level(2, False, 4, 4) == 0  # the torch route
    assert dsa._qk_ok(4, 4, 12288) and dsa._qk_ok(4, 4, 8192) and dsa._qk_ok(4, 4, 32768)
    assert not dsa._qk_ok(4, 4, 4096) and not dsa._qk_ok(8, 4, 12288) and not dsa._qk_ok(16, 16, 12288)


def test_set_cp_fuse(monkeypatch):
    """CP_FUSE is 0 until the engine sets the profile's level; only a level >= 1 builds the fused kernels."""
    assert dsa.CP_FUSE == 0
    built = []
    monkeypatch.setattr(dsa, "cp_fuse_kernels", lambda: built.append(1))
    monkeypatch.setattr(dsa, "CP_FUSE", 0)
    dsa.set_cp_fuse(0)
    assert dsa.CP_FUSE == 0 and not built
    for level in (1, 2):
        dsa.set_cp_fuse(level)
        assert dsa.CP_FUSE == level and len(built) == level
    with pytest.raises(AssertionError):
        dsa.set_cp_fuse(3)


@pytest.mark.parametrize("level", [1, 2])
def test_cp_decode_fuse_selftest(level, monkeypatch):
    """The startup self-test `selftest.cp_decode_fuse_case_run` in the 8-rank emulation (kernels' contracts as the
    hooks): every rank passes at Pl 1024 (both start sets, bitwise) and, at level 2, at Pl 8192 (the scores in the
    kernel contract: rel)."""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import W, _Coll, _run_ranks, _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    coll = _Coll(W)
    coll.bar = threading.Barrier(W, timeout=900)
    logs = []
    restore = _fuse_overrides(real=False)
    dsa.ARENA_CP = W
    try:
        for C in (ST.CP_DECODE_SELECT_C,) + ((262144,) if level == 2 else ()):
            res = _run_ranks(lambda r: ST.cp_decode_fuse_case_run(W, r, _weights(64 // W, r), lambda f: f, "cpu",
                                                                  logs.append, coll.ag(r), coll.rs(r), C, level))
            exact = C == ST.CP_DECODE_SELECT_C
            assert all((e == 0.0) if exact else (e <= ST.TOL) for e in res), (C, res)
    finally:
        restore()
    assert len(logs) == W * (1 + (level == 2)) and all(f"fuse {level} vs 0" in m for m in logs), logs[:2]


# ------------------------------------------------------------------------------------------------ (e) simulated kernels


@nki_only
def test_cp_decode_fuse_simulated_kernels(monkeypatch):
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    monkeypatch.setattr(dsa, "CP_FUSE_SCORES_MIN_POOLS", 0)  # (Pl 1024: level 2 is gated off by default)
    restore = _fuse_overrides(real=True)
    dsa.ARENA_CP = T.W
    try:
        c = _solo(T._case("decode"))
        c["C"] = 32768
        c["start"] = torch.tensor([32768 - 1999 + i for i in range(4)], dtype=torch.int32)
        assert dsa.cp_select_uses_kernel(4, dsa.cp_local_pages(c["C"], T.W) * K, T.W)
        assert dsa._qk_ok(4, 4, dsa.cp_local_pages(c["C"], T.W) * K)
        base = _run_level(c, 0, monkeypatch)
        f1 = _run_level(c, 1, monkeypatch)
        f2 = _run_level(c, 2, monkeypatch)
    finally:
        restore()
    for r in range(T.W):
        assert bits_equal(f1[r][0]["y"], base[r][0]["y"]), r
        assert torch.equal(f2[r][0]["keep_all"], base[r][0]["keep_all"]), r
        assert bits_equal(f2[r][0]["y"], base[r][0]["y"]), r
