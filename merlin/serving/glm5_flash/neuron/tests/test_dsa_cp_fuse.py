"""CPU tests (no device) of issue #21's CP decode site fusion (`dsa.CP_FUSE`, the profile's `dsa_cp_fuse`).

(a) `cp_local_select_cand_tkg` (NKI simulator): sel bitwise the reference and the merge candidates [B, 2, 512]
    bitwise `dsa.cp_candidates` (`cp_decode`'s cs / cj gathers + stack; a zero score's sign aside, which the merge
    reads as +0.0): random scores, few-level ties, +-0.0, rows with few / no visible pools, every Pl regime;
(b) `cp_local_select_qk_tkg` (the scores in the kernel, level 2): scores within 1e-6 rel of `arena_scores`' expression,
    sel / candidates exact on the kernel's own scores (the reference select run on the kernel's scores), exact ties;
    glm-agentx-uc-c32 plan 9: R requests per call (pkc [R, Pl, 128], n = B / R rows each: the B 16 verify block of 4
    requests at Pl 8192 / 32768, a request's rows split over the two programs, one-row requests);
(c) `dsa_decode_tkg_lse_cp` (the 64-head attention with its arguments built in-kernel): bitwise `dsa_decode_tkg_lse`
    on `decode_kernel_args_cp`'s arguments, rows whose open pool another rank owns, tail counts 0-3, kept / dropped /
    padded entries, row ids clamped at the arena end;
(d) `cp_decode` in an 8-rank emulation (threads, barrier collectives; `test_dsa_cp`'s case) with the kernels'
    contracts (reference hooks): on the solo block (B 4 = n) fuse 1 is bitwise fuse 0 on every rank; on it and on the
    multi-request blocks a profile fuses (plan 9 step 3: `dsa.CP_FUSE_ROWS`; two requests (B 8), four (B 16) and six
    (B 24: two select calls, 16 + 8 rows)) fuse 2 equals the replicated arena's selection, y within 1e-2 (test_dsa_cp's
    bar), and a multi-request block outside CP_FUSE_ROWS runs the unfused site;
(e) the same with the real kernels under the NKI simulator, C 32768 (Pl 1024): the solo block, the B 16 block of 4
    requests and the B 24 block of 6 on every rank: fuse 2 bitwise fuse 0 on these inputs (equal selections), fuse 1
    too on the solo block;
(f) the wiring: the fusion level gate (`_fuse_level`: one-request blocks at the level, multi-request ones only from
    CP_FUSE_ROWS at level 2 with `_qk_ok`), `set_cp_fuse` (CP_FUSE 0 and no rows by default, kernels built only at a
    level >= 1) and the startup self-test `cp_decode_fuse_case_run` in the 8-rank emulation (B 4 at levels 1 / 2;
    B 16 / 24 at level 2, and a block the profile fuses that the gate would not run fused fails it).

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
                                          (4, 8192, 8, "rand"), (8, 32768, 4, "ties"), (8, 32768, 16, "rand"),
                                          (8, 12288, 16, "ties")])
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
@pytest.mark.parametrize("Pl,B,R", [(1024, 4, 1), (12288, 4, 1), (2048, 2, 1), (4096, 3, 1), (1024, 1, 1),
                                    (32768, 4, 1), (8192, 16, 4), (32768, 16, 4), (12288, 8, 2), (2048, 6, 3),
                                    (8192, 12, 3), (4096, 8, 8), (8192, 8, 2), (32768, 8, 2)])
def test_local_qk(Pl, B, R):
    """R requests of n = B / R rows (plan 9: R > 1; (2048, 6, 3) and (8192, 12, 3) split a request's rows over the two
    programs, (4096, 8, 8) has one-row requests). Every request has its own keys, ties and a zero row."""
    cp = 8
    g = torch.Generator().manual_seed(Pl * 3 + B + 1000 * (R - 1))
    q = torch.randn(B, 32, 128, generator=g).to(torch.bfloat16)
    wts = torch.rand(B, 32, generator=g) * 0.2 - 0.05
    pkc = torch.randn(R, Pl, 128, generator=g).to(torch.bfloat16)
    pkc[:, 100:160] = pkc[:, 7:8]  # exact ties among the top scores
    q[min(1, B - 1)] = 0  # a row of zero scores
    for rank in (0, 5):
        base_r, start = _rows(B, Pl, cp, rank, g)
        sel, cand, sc, pick = dsa._cp_select_call(2, q, wts, pkc, base_r, start, cp=cp, debug=1)
        _, _, e_sc, _ = dsa.cp_local_select_qk_ref(q, wts, pkc, base_r, start, cp, debug=1)
        den = e_sc.norm(dim=1).clamp_min(1e-30)
        assert float(((sc - e_sc).norm(dim=1) / den).max()) <= 1e-6
        n = B // R
        for j in range(R):  # each request's rows against its own keys (the one-request contract on pkc[j])
            rows = slice(j * n, (j + 1) * n)
            _, _, e_j, _ = dsa.cp_local_select_qk_ref(q[rows], wts[rows], pkc[j:j + 1], base_r[rows], start[rows], cp,
                                                      debug=1)
            assert torch.equal(e_sc[rows], e_j) or float(((e_sc[rows] - e_j).norm(dim=1) / e_j.norm(
                dim=1).clamp_min(1e-30)).max()) <= 1e-7, j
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


def _quad(C=65536, seed=3, R=4, n=4):
    """glm-agentx-uc-c32 plan 9: the B 16 verify block of AGENTX_UC_C32 in test_dsa_cp's decode form: 4 requests x 4
    rows (n 4), request j at base S + j C on its own pages and slot, at its own depth in C; exact ties among request 0's
    top pools (64 copies of one pooled key spread over every stripe, as test_dsa_cp's case). R (plan 9 step 3): R
    requests (R 6: the P/D decode pool's B 24 block, two select calls of 16 + 8 rows); n (glm-agentx-uc-c64 plan 1):
    rows per request (2: the k 1 verify, R 12 at B 24)."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    B = n * R
    S = dsa.stripe(T.W)
    NL = -(-(2 * S + R * C) // S) * S  # scratch stripe, the R extents (+ room)
    ar = T._arena(NL, seed)
    if R + 1 > ar["rik"].shape[0]:  # (test_dsa_cp's arena rings hold 5 slots: slot 0 + 4 requests)
        gr = torch.Generator().manual_seed(seed + 2)
        shp = (R + 1,) + tuple(ar["rik"].shape[1:])
        ar["rik"] = torch.randn(shp, generator=gr).to(torch.bfloat16)
        ar["rig"] = torch.randn(shp, generator=gr).to(torch.bfloat16)
    g = torch.Generator().manual_seed(seed + 1)
    pos = ([C - 7, C // 2 + 5, C - 2001, C // 3 + 2] + [C - 4 - 777 * j for j in range(4, R)])[:R]
    P = (pos[0] + 1) // 4
    tgt = S // 4 + torch.linspace(5, P - 50, 64).long()
    ar["pk"][tgt] = ar["pk"][S // 4 + 1234].clone()
    x = torch.randn(B, 1, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return dict(Hl=64 // T.W, C=C, ar=ar, x=x, base=i32([S + (b // n) * C for b in range(B)]),
                start=i32([pos[b // n] + b % n for b in range(B)]), slots=i32([1 + b // n for b in range(B)]),
                nv=i32([1] * B), B=B, T=1, n=n)


@pytest.mark.parametrize("reqs,n", [(1, 4), (2, 4), (4, 4), (6, 4), (8, 2), (12, 2)])
def test_cp_decode_fuse_emulated(reqs, n, monkeypatch):
    """reqs requests of n rows per call (n 2: the k 1 verify, glm-agentx-uc-c64 plan 1; at 4 rows: 1 the C1 solo
    block (B 4: levels 1 and 2), 2 test_dsa_cp's decode case (B 8), 4 the colocated verify
    block (B 16) and 6 the P/D decode pool's (B 24: two select calls, 16 + 8 rows)); a multi-request block runs level 2
    only as one of the profile's (`dsa.CP_FUSE_ROWS`, plan 9 step 3), the unfused site otherwise."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    monkeypatch.setattr(dsa, "CP_FUSE_SCORES_MIN_POOLS", 0)  # (the cases' Pl 2048: level 2 is gated off by default)
    fused = []
    restore = _fuse_overrides(real=False, fused=fused)
    dsa.ARENA_CP = T.W
    try:
        c = {1: lambda: _solo(T._case("decode")), 2: lambda: T._case("decode"), 4: _quad,
             6: lambda: _quad(R=6)}.get(reqs, lambda: _quad(R=reqs, n=n))()
        assert c["B"] == n * reqs and dsa._qk_ok(c["B"], n, dsa.cp_local_pages(c["C"], T.W) * K)
        base = _run_level(c, 0, monkeypatch)
        n_base = len(fused)
        if reqs > 1:  # not one of the profile's blocks: unfused at every level
            monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset())
            off = _run_level(c, 2, monkeypatch)
            assert len(fused) == n_base and all(bits_equal(off[r][0]["y"], base[r][0]["y"]) for r in range(T.W))
            monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(c["B"], n)}))
            f1 = None
        else:
            f1 = _run_level(c, 1, monkeypatch)
        n1 = len(fused)
        f2 = _run_level(c, 2, monkeypatch)
        f2_tags = fused[n1:]
        if len(dsa.cp_select_row_chunks(c["B"])) > 1:  # glm-agentx-uc-c64 plan 1: a key gather per select call
            assert dsa.set_cp_pk_split(True) is False
            try:
                sp = _run_level(c, 2, monkeypatch)
            finally:
                dsa.set_cp_pk_split(False)
            assert all(bits_equal(sp[r][0]["y"], f2[r][0]["y"]) for r in range(T.W))
            assert sorted(map(str, fused[n1 + len(f2_tags):])) == sorted(map(str, f2_tags))  # the same kernel calls
        rep = T._replicated(c)
    finally:
        restore()
    # per site: level 1 the local + candidates kernel and one attention call per 4 rows; level 2 the scores kernel once
    # per select row chunk (B 24: 2) and one attention call per 4 rows
    assert n_base == 0, n_base
    calls = len(dsa.cp_select_row_chunks(c["B"]))
    if f1 is not None:
        m = fused[:n1].count(("select", 0))
        assert m >= T.W and fused[:n1].count("attn") == m * reqs, fused[:n1]
    m2 = f2_tags.count(("select", 2))
    assert m2 >= T.W * calls and m2 % calls == 0 and f2_tags.count("attn") == m2 // calls * (c["B"] // 4), f2_tags
    P = c["C"] // 4
    for r in range(T.W):
        if f1 is not None:
            assert bits_equal(f1[r][0]["y"], base[r][0]["y"]), r
            for k in ("lat", "pk", "rik", "rig"):
                assert torch.equal(f1[r][1][k], base[r][1][k]), (r, k)
            assert torch.equal(f1[r][0]["keep_all"], base[r][0]["keep_all"]), r
        # level 2: the selection is the replicated arena's (the kernel contract's scores are torch's expression)
        keep, gj = f2[r][0]["keep_all"], f2[r][0]["gj"]
        for b in range(c["B"]):
            got = torch.zeros(P, dtype=torch.bool)
            got[gj[b][keep[b]].long()] = True
            assert torch.equal(got, rep[r][0]["poolsel"][b, 0]), (r, b)
        assert T._rel(f2[r][0]["y"], rep[r][0]["y"]) <= 1e-2, r


def test_fuse_gates(monkeypatch):
    """One request's rows (B == n) fuse at the level on the select kernels, as issue #21; several requests' (B = R n,
    R > 1) only as one of the profile's blocks (`CP_FUSE_ROWS`, plan 9 step 3) at level 2 with the scores in the kernel
    (`_qk_ok`: <= 4 rows of one request per program, CP_FUSE_SCORES_MIN_POOLS <= Pl <= CP_FUSE_SCORES_MAX_POOLS), the
    unfused site otherwise (no level 1 there)."""
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset())
    assert dsa._fuse_level(2, True, 4, 4) == 2 and dsa._fuse_level(1, True, 1, 1) == 1
    assert dsa._fuse_level(2, True, 8, 8) == 2 and dsa._fuse_level(2, True, 4, 4, 1024) == 2  # (B == n: no Pl gate)
    assert dsa._fuse_level(1, True, 4, 4, 32768) == 1
    for B, n in ((8, 4), (16, 4), (24, 4), (8, 1), (16, 2)):  # no profile rows: every multi-request block unfused
        assert dsa._fuse_level(2, True, B, n, 32768) == 0 and dsa._fuse_level(1, True, B, n, 32768) == 0, (B, n)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(16, 4), (24, 4)}))  # AGENTX_UC_C32_PD_D's
    for Pl in (8192, 12288, 32768):
        assert dsa._fuse_level(2, True, 16, 4, Pl) == 2 and dsa._fuse_level(2, True, 24, 4, Pl) == 2, Pl
        assert dsa._fuse_level(None, True, 16, 4, Pl) == dsa.CP_FUSE * (dsa.CP_FUSE >= 2), Pl  # (plan 40: 3 too)
    for B, n, Pl in ((16, 4, 4096), (24, 4, 1024), (16, 4, 65536), (8, 4, 32768), (32, 4, 32768), (8, 1, 32768)):
        assert dsa._fuse_level(2, True, B, n, Pl) == 0, (B, n, Pl)  # below / above the scores' range; not D's rows
    assert dsa._fuse_level(1, True, 16, 4, 32768) == 0 and dsa._fuse_level(2, False, 16, 4, 32768) == 0
    # glm-agentx-uc-c32 plan 40 step 2: level 3 runs the one-program site exactly where level 2 runs (D's blocks, the
    # scores in the kernel); a solo block runs level 2; nothing else changes (level 0 below Pl 8192)
    for Pl in (8192, 12288, 24576, 32768):
        assert dsa._fuse_level(3, True, 16, 4, Pl) == 3 and dsa._fuse_level(3, True, 24, 4, Pl) == 3, Pl
    assert dsa._fuse_level(3, True, 4, 4, 32768) == 2 and dsa._fuse_level(3, True, 4, 4, 1024) == 2
    for B, n, Pl in ((16, 4, 4096), (24, 4, 1024), (16, 4, 65536), (8, 4, 32768), (32, 4, 32768)):
        assert dsa._fuse_level(3, True, B, n, Pl) == 0, (B, n, Pl)
    assert dsa._fuse_level(3, False, 16, 4, 32768) == 0
    assert dsa._site_ok(16, 4, 8192) and dsa._site_ok(24, 4, 32768) and not dsa._site_ok(4, 4, 8192)
    assert not dsa._site_ok(12, 4, 8192) and not dsa._site_ok(16, 4, 10240) and not dsa._site_ok(16, 2, 8192)
    assert dsa._fuse_level(2, False, 4, 4) == 0 and dsa._fuse_level(2, True, 6, 4, 32768) == 0  # torch route; B % n
    assert dsa._qk_ok(4, 4, 12288) and dsa._qk_ok(4, 4, 8192) and dsa._qk_ok(4, 4, 32768)
    assert dsa._qk_ok(16, 4, 8192) and dsa._qk_ok(16, 4, 32768) and dsa._qk_ok(8, 4, 12288)  # 2 / 4 requests
    assert dsa._qk_ok(24, 4, 8192) and dsa._qk_ok(24, 4, 32768)  # 6 requests (per call: 16 + 8 rows)
    assert dsa._qk_ok(12, 3, 8192) and dsa._qk_ok(6, 3, 8192) and dsa._qk_ok(3, 3, 8192)  # requests split by programs
    assert not dsa._qk_ok(4, 4, 4096) and not dsa._qk_ok(16, 4, 4096) and not dsa._qk_ok(16, 4, 65536)
    assert not dsa._qk_ok(16, 16, 12288) and not dsa._qk_ok(16, 8, 12288)  # 8 rows of one request in a program
    assert not dsa._qk_ok(10, 5, 8192) and not dsa._qk_ok(5, 5, 8192) and not dsa._qk_ok(6, 4, 8192)
    assert all(i % 4 == 0 and j % 4 == 0 for B in (16, 24) for i, j in dsa.cp_select_row_chunks(B))  # whole requests


def test_set_cp_fuse(monkeypatch):
    """CP_FUSE is 0 and CP_FUSE_ROWS empty until the engine sets the profile's; only a level >= 1 builds the fused
    kernels."""
    assert dsa.CP_FUSE == 0 and dsa.CP_FUSE_ROWS == frozenset()
    built = []
    monkeypatch.setattr(dsa, "cp_fuse_kernels", lambda: built.append(1))
    monkeypatch.setattr(dsa, "CP_FUSE", 0)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset())
    dsa.set_cp_fuse(0)
    assert dsa.CP_FUSE == 0 and not built and dsa.CP_FUSE_ROWS == frozenset()
    for level in (1, 2):
        dsa.set_cp_fuse(level)
        assert dsa.CP_FUSE == level and len(built) == level and dsa.CP_FUSE_ROWS == frozenset()
    dsa.set_cp_fuse(2, rows=((16, 4), (24, 4)))
    assert dsa.CP_FUSE == 2 and dsa.CP_FUSE_ROWS == frozenset({(16, 4), (24, 4)})
    dsa.set_cp_fuse(0)
    assert dsa.CP_FUSE == 0 and dsa.CP_FUSE_ROWS == frozenset()
    # glm-agentx-uc-c32 plan 40 step 2: level 3 needs its all-gather's world (an argument, else CP_SITE_WORLD: the
    # engine's launch world, set before this call); only level 3 builds the one-program site
    site, site2 = [], []
    monkeypatch.setattr(dsa, "cp_site_kernel", lambda: site.append(1))
    monkeypatch.setattr(dsa, "cp_site_kernel_r2", lambda: site2.append(1))  # plan 53: level 4's site
    monkeypatch.setattr(dsa, "CP_SITE_WORLD", 0)
    with pytest.raises(AssertionError):
        dsa.set_cp_fuse(3)
    with pytest.raises(AssertionError):
        dsa.set_cp_fuse(4)
    with pytest.raises(AssertionError):
        dsa.set_cp_fuse(5, world=32)
    dsa.set_cp_fuse(3, rows=((16, 4), (24, 4)), world=32)
    assert dsa.CP_FUSE == 3 and dsa.CP_SITE_WORLD == 32 and site == [1] and built[-1] == 1 and site2 == []
    dsa.set_cp_fuse(2, rows=((16, 4), (24, 4)))
    assert dsa.CP_FUSE == 2 and dsa.CP_SITE_WORLD == 32 and site == [1]  # the site only at level 3
    dsa.CP_SITE_WORLD = 16
    dsa.set_cp_fuse(3, rows=((16, 4), (24, 4)))  # the engine's form: the world set beside ARENA_CP
    assert dsa.CP_FUSE == 3 and dsa.CP_SITE_WORLD == 16 and site == [1, 1] and site2 == []
    # plan 53: level 4 builds level 3's site (the self-test's and the ladder's f3) and then the re-pipelined one
    dsa.set_cp_fuse(4, rows=((16, 4), (24, 4)), world=32)
    assert dsa.CP_FUSE == 4 and dsa.CP_SITE_WORLD == 32 and site == [1, 1, 1] and site2 == [1]
    dsa.set_cp_fuse(0)


@pytest.mark.parametrize("B,level,n", [(4, 1, 4), (4, 2, 4), (16, 2, 4), (24, 2, 4), (16, 2, 2), (24, 2, 2)])
def test_cp_decode_fuse_selftest(level, B, n, monkeypatch):
    """The startup self-test `selftest.cp_decode_fuse_case_run` in the 8-rank emulation (kernels' contracts as the
    hooks), on the solo block (B 4) and the P/D decode pool's blocks (B 16 / 24: 4 / 6 requests, plan 9 step 3, as one
    of the profile's rows): every rank passes at Pl 1024 (B 4: both start sets, bitwise) and at Pl 8192 (the scores in
    the kernel contract: rel); a multi-request block outside CP_FUSE_ROWS fails it (inf: the gate would not fuse it)."""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import W, _Coll, _run_ranks, _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    coll = _Coll(W)
    coll.bar = threading.Barrier(W, timeout=900)
    logs = []
    restore = _fuse_overrides(real=False)
    dsa.ARENA_CP = W
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(B, n)} if B > 4 else ()))
    try:
        Cs = ((ST.CP_DECODE_SELECT_C,) if B == 4 else ()) + ((262144,) if level == 2 else ())
        for C in Cs:
            res = _run_ranks(lambda r: ST.cp_decode_fuse_case_run(W, r, _weights(64 // W, r), lambda f: f, "cpu",
                                                                  logs.append, coll.ag(r), coll.rs(r), C, level, B=B,
                                                                  n=n))
            exact = C == ST.CP_DECODE_SELECT_C
            assert all((e == 0.0) if exact else (e <= ST.TOL) for e in res), (C, res)
        if B > 4:  # not one of the profile's blocks: the case fails before compiling anything
            monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset())
            res = [ST.cp_decode_fuse_case_run(W, r, _weights(64 // W, r), lambda f: f, "cpu", logs.append, None, None,
                                              262144, level, B=B, n=n) for r in range(2)]
            assert res == [float("inf")] * 2 and all("SETUP" in m for m in logs[-2:]), logs[-2:]
    finally:
        restore()
    n_ok = W * len(Cs)
    assert all(f"fuse {level} vs 0, B {B} n {n}" in m for m in logs[:n_ok]), logs[:2]
    assert all(m.startswith(f"selftest {ST.cp_decode_fuse_case_name(B, 0, n)[:-1]}") for m in logs), logs[:2]


# ------------------------------------------------------------------------------------------------ (e) simulated kernels


@nki_only
@pytest.mark.parametrize("reqs,n", [(1, 4), (4, 4), (6, 4), (8, 2), (12, 2)])
def test_cp_decode_fuse_simulated_kernels(reqs, n, monkeypatch):
    """The real kernels under the NKI simulator, C 32768 (Pl 1024): the solo block (B 4), the B 16 block (4 requests)
    and the P/D decode pool's B 24 block (6 requests: two scores-kernel calls, 16 + 8 rows; plan 9 step 3), the
    multi-request ones as the profile's rows (`CP_FUSE_ROWS`); n 2: the k 1 verify's 8 / 12 requests."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as T

    monkeypatch.setattr(dsa, "CP_FUSE_SCORES_MIN_POOLS", 0)  # (Pl 1024: level 2 is gated off by default)
    restore = _fuse_overrides(real=True)
    dsa.ARENA_CP = T.W
    try:
        if reqs == 1:
            c = _solo(T._case("decode"))
            c["C"] = 32768
            c["start"] = torch.tensor([32768 - 1999 + i for i in range(4)], dtype=torch.int32)
        else:
            c = _quad(C=32768, R=reqs, n=n)
        B = c["B"]
        monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(B, n)} if reqs > 1 else ()))
        Pl = dsa.cp_local_pages(c["C"], T.W) * K
        assert dsa.cp_select_uses_kernel(B, Pl, T.W) and dsa._qk_ok(B, n, Pl)
        assert dsa._fuse_level(2, True, B, n, Pl) == 2
        base = _run_level(c, 0, monkeypatch)
        f1 = _run_level(c, 1, monkeypatch) if reqs == 1 else None
        f2 = _run_level(c, 2, monkeypatch)
    finally:
        restore()
    for r in range(T.W):
        if f1 is not None:
            assert bits_equal(f1[r][0]["y"], base[r][0]["y"]), r
        assert torch.equal(f2[r][0]["keep_all"], base[r][0]["keep_all"]), r
        assert bits_equal(f2[r][0]["y"], base[r][0]["y"]), r
