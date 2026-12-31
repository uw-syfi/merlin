"""CPU tests (no device) of glm-agentx-uc-c32 plan 56's NKI CP decode combine (`dsa_cp_combine_nki.cp_combine_tkg`,
served on AGENTX_UC_C64_PD_D as Profile.dsa_cp_combine "nki"):

(a) the program under the NKI simulator (LNC2 grid, 2 programs) on inputs that mix the combine's input kinds by row
    (`inputs`: one live stripe per head, every stripe live, the site's stats form with dead cells, all-equal / paired
    ties, exp underflow to denormals, the short rows' single live stripe, +-0.0 and tiny values), its partials as one
    piece (levels 3 / 4: the site's o_lat) or as the decode calls' 4-row pieces (levels 0-2): bit for bit the XLA ops of
    `dsa._cp_combine` run in numpy float32 with the simulator's own exp / log (the same IEEE ops in the same order, the
    same layout), exactly torch's on the rows whose weights are 0 / 1, and close to torch's elsewhere (the CPU's exp /
    log differ from numpy's by ulps; the device's ScalarE tables are BIRSim's and the start-up self-test's business);
(b) `dsa._cp_combine` / `dsa.cp_decode` with the program routed to its torch contract (`dsa.cp_combine_reference`)
    bitwise the "xla" combine, for one piece and for the row pieces (the dispatch, the pieces, ret_lat), and the shape
    gate (`cp_combine_nki_ok`);
(c) the start-up self-test case (`selftest.cp_combine_case_run`, levels 0 / 3 / 4) on 8 rank threads with the TP
    collectives' contract, the kernels' contracts and a stand-in site: 0.0 on every rank; one flipped bit in the
    program's output fails it (inf) with both values logged; a shape outside the profile's fails it before compiling;
    the served choice runs the program at the gated buckets only (`dsa.CP_COMBINE_BUCKETS`);
(d) the profile plumbing (PD_D "nki" at its gated buckets, every other profile "xla"; `selftest.cp_combine_cases`) and
    the ladder's `--ab xnki` lines.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_dsa_cp_combine.py
"""

from __future__ import annotations

import dataclasses
import os
import threading

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

CP, HL, R = 8, 8, 512
H = CP * HL
KINDS = ("onehot", "random", "site", "ties", "underflow", "short", "zeros")


def _has_nki() -> bool:
    try:
        import nki  # noqa: F401

        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_combine_nki  # noqa: F401
    except ImportError:
        return False
    return True


nki_only = pytest.mark.skipif(not _has_nki(), reason="nki not importable")


@pytest.fixture(autouse=True)
def _restore_dsa(monkeypatch):
    """Every test gets dsa's module state back (CP_COMBINE, its buckets, the kernel and its override; CP_FUSE and its
    rows)."""
    for name in ("CP_COMBINE", "CP_COMBINE_BUCKETS", "_CP_COMBINE_OVERRIDE", "_CP_COMBINE_KERNEL", "CP_FUSE",
                 "CP_FUSE_ROWS", "CP_SITE_WORLD", "ARENA_CP", "CP_FUSE_SCORES_MIN_POOLS"):
        monkeypatch.setattr(dsa, name, getattr(dsa, name))


def bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8),
                                                                    b.contiguous().view(torch.uint8))


def inputs(B: int, seed: int, rank: int = 3):
    """(la [cp, B, H] fp32 with lse_r = la[rank], o [B, H, 512] bf16); row b of kind KINDS[b % 7]: onehot (one live
    stripe per head, the others -1e30: weights exactly 1 / 0), random (every stripe live), site (the site's stats: -max
    ~ N(0, 4), den 1 .. 2052, 40% dead cells at -max 1e30), ties (every stripe equal; pairs of equal stripes on the even
    heads), underflow (one stripe 70-120 nats above the others: their weights denormal or 0), short (stripe 0 alone
    live, the short rows' rank-0 page), zeros (+-0.0 and 1e-30 lse, +-0.0 and ~1e-38 partials)."""
    g = torch.Generator().manual_seed(seed)
    o = torch.randn(B, H, R, generator=g).to(torch.bfloat16)
    la = torch.empty(CP, B, H)
    ar = torch.arange(H)
    for b in range(B):
        k = KINDS[b % len(KINDS)]
        if k == "onehot":
            live = torch.randint(0, CP, (H,), generator=g)
            la[:, b] = -1e30
            la[live, b, ar] = torch.randn(H, generator=g) * 3 + 5
        elif k == "random":
            la[:, b] = torch.randn(CP, H, generator=g) * 3 + 5
        elif k == "site":
            negmax = torch.randn(CP, H, generator=g) * 4
            den = torch.randint(1, 2053, (CP, H), generator=g).float()
            dead = torch.rand(CP, H, generator=g) < 0.4
            negmax[dead], den[dead] = 1e30, 2052.0
            la[:, b] = torch.log(den) - negmax
        elif k == "ties":
            v = torch.randn(H, generator=g) * 2
            la[:, b] = v
            la[1::2, b, ::2] = v[::2] - 1.5
        elif k == "underflow":
            la[:, b] = torch.randn(CP, H, generator=g)
            top = torch.randint(0, CP, (H,), generator=g)
            la[top, b, ar] = la[top, b, ar] + 70 + 50 * torch.rand(H, generator=g)
        elif k == "short":
            la[:, b] = -1e30
            la[0, b] = torch.randn(H, generator=g) + 2
        else:  # zeros
            la[:, b] = torch.where(torch.rand(CP, H, generator=g) < 0.5, torch.tensor(0.0), torch.tensor(-0.0))
            la[::3, b] = torch.randn(len(range(0, CP, 3)), H, generator=g) * 1e-30
            o[b, ::2] = torch.where(torch.rand(H // 2, R, generator=g) < 0.5, torch.tensor(-0.0),
                                    torch.tensor(0.0)).to(torch.bfloat16)
            o[b, 1::4] = (torch.randn(len(range(1, H, 4)), R, generator=g) * 1e-38).to(torch.bfloat16)
    la = la.float()
    return la, la[rank].clone(), o


def _pieces(o, npieces: int):
    return [o] if npieces == 1 else list(o.split(o.shape[0] // npieces))


def numpy_xla_ops(la, lse_r, o):
    """`dsa._cp_combine`'s XLA ops in numpy float32 with numpy's exp / log (the NKI simulator's ScalarE functions: the
    activation's x * 1.0 + 0.0 included) -> contrib [cp, B, Hl, 512] fp32."""
    la32, lr = la.numpy().astype(np.float32), lse_r.numpy().astype(np.float32)
    one, zero = np.float32(1.0), np.float32(0.0)
    act = lambda f, x: f(x * one + zero)  # noqa: E731
    mx = la32.max(0)
    tot = act(np.exp, la32[0] - mx)
    for r in range(1, CP):
        tot = tot + act(np.exp, la32[r] - mx)
    lse = mx + act(np.log, tot)
    wgt = act(np.exp, lr - lse)
    B = la32.shape[1]
    c = (o.float().numpy() * wgt[..., None]).reshape(B, CP, HL, R).transpose(1, 0, 2, 3)
    return torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32))


def simulate(la, lse_r, pieces):
    import ml_dtypes
    import nki

    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_combine_nki as CK

    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    kern = nki.simulate(nki.jit(CK.cp_combine_tkg))[dsa.DECODE_PROGS]
    out = kern(la.numpy(), lse_r.numpy(), *[bf(p) for p in pieces])
    return torch.from_numpy(np.asarray(out, dtype=np.float32).copy())


def _ulps(a, b):
    ai, bi = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
    ai = torch.where(ai < 0, -(ai & 0x7FFFFFFF), ai)
    bi = torch.where(bi < 0, -(bi & 0x7FFFFFFF), bi)
    return (ai - bi).abs()


# ------------------------------------------------------------------------------------------- (a) the simulated program


@nki_only
@pytest.mark.parametrize("B,npieces", [(16, 1), (16, 4), (24, 1), (24, 6)])
@pytest.mark.parametrize("seed", [1, 2])
def test_program_simulated_bitwise_the_xla_ops(B, npieces, seed):
    la, lse_r, o = inputs(B, seed)
    got = simulate(la, lse_r, _pieces(o, npieces))
    ref = dsa.cp_combine_reference(la, lse_r, o)
    assert got.shape == ref.shape == (CP, B, HL, R)
    assert bits_equal(got, numpy_xla_ops(la, lse_r, o))  # the same ops in the same order, the same layout
    one = [b for b in range(B) if KINDS[b % len(KINDS)] in ("onehot", "short")]  # weights exactly 1 / 0
    assert bits_equal(got[:, one], ref[:, one])
    normal = ref.abs() > 1.2e-38
    assert int(_ulps(got, ref)[normal].max()) <= 64 and not bool(torch.isnan(got).any())  # numpy's vs torch's exp / log


@nki_only
def test_program_rejects_shapes_it_cannot_hold():
    la, lse_r, o = inputs(24, 3)
    with pytest.raises(Exception):  # 4 stripes x 40 rows > 128 partitions
        simulate(torch.cat([la, la[:, :16]], 1), torch.cat([lse_r, lse_r[:16]]), [torch.cat([o, o[:16]])])
    with pytest.raises(Exception):  # the pieces must hold the B rows
        simulate(la, lse_r, [o[:20]])


# -------------------------------------------------------------------------------- (b) the dispatch and the contract


def test_shape_gate_and_mode(monkeypatch):
    """The layout gate, and the served choice: CP_COMBINE "nki" runs the program only at a bucket (B, C) of
    CP_COMBINE_BUCKETS (the XLA ops at every other bucket, and everywhere under "xla"); an explicit impl at any
    bucket."""
    assert dsa.CP_COMBINE == "xla" and dsa.CP_COMBINES == ("xla", "nki") and dsa.CP_COMBINE_BUCKETS == frozenset()
    assert dsa.cp_combine_nki_ok(24, 8, 8) and dsa.cp_combine_nki_ok(16, 8, 8, 4) and dsa.cp_combine_nki_ok(32, 8, 8, 8)
    assert not dsa.cp_combine_nki_ok(40, 8, 8) and not dsa.cp_combine_nki_ok(24, 8, 8, 9)
    assert not dsa.cp_combine_nki_ok(24, 7, 8) and not dsa.cp_combine_nki_ok(24, 8, 3)
    assert not dsa._combine_nki(None, 24, 8, 8, 1, 786432) and dsa._combine_nki("nki", 24, 8, 8)
    assert not dsa._combine_nki("nki", 40, 8, 8)
    monkeypatch.setattr(dsa, "CP_COMBINE", "nki")
    monkeypatch.setattr(dsa, "CP_COMBINE_BUCKETS", frozenset({(24, 786432), (16, 262144)}))
    assert dsa._combine_nki(None, 24, 8, 8, 1, 786432) and dsa._combine_nki(None, 16, 8, 8, 4, 262144)
    assert not dsa._combine_nki(None, 24, 8, 8, 1, 262144) and not dsa._combine_nki(None, 16, 8, 8, 4, 786432)
    assert not dsa._combine_nki(None, 24, 8, 8) and not dsa._combine_nki(None, 40, 8, 8, 1, 786432)
    assert dsa._combine_nki("nki", 24, 8, 8, 1, 262144) and not dsa._combine_nki("xla", 24, 8, 8, 1, 786432)
    monkeypatch.setattr(dsa, "CP_COMBINE", "xla")
    assert not dsa._combine_nki(None, 24, 8, 8, 1, 786432)
    with pytest.raises(AssertionError):
        dsa._combine_nki("torch", 24, 8, 8)
    with pytest.raises(AssertionError):
        dsa.set_cp_combine("torch")
    dsa.set_cp_combine("xla", [(24.0, 524288), (16, 262144.0)])
    assert dsa.CP_COMBINE == "xla" and dsa.CP_COMBINE_BUCKETS == frozenset({(24, 524288), (16, 262144)})
    assert all(type(v) is int for bc in dsa.CP_COMBINE_BUCKETS for v in bc)
    dsa.set_cp_combine("xla")
    assert dsa.CP_COMBINE_BUCKETS == frozenset()


class _OneRank:
    """Rank `rank` of a TP group of cp whose other ranks hold `others` (the lse all-gather and the reduce-scatter's sum
    in rank order, as the XLA collectives)."""

    def __init__(self, rank: int, la, others_contrib):
        self.rank, self.la, self.others = rank, la, others_contrib

    def ag(self, x):
        assert torch.equal(x[0], self.la[self.rank])
        return self.la.clone()

    def rs(self, x):
        n = x.shape[0] // CP
        parts = [p.reshape(x.shape) for p in self.others]
        parts[self.rank] = x
        tot = parts[0][self.rank * n:(self.rank + 1) * n]
        for p in parts[1:]:
            tot = tot + p[self.rank * n:(self.rank + 1) * n]
        return tot


@pytest.mark.parametrize("B,npieces", [(16, 1), (16, 4), (24, 1), (24, 6)])
def test_cp_combine_nki_contract_bitwise_xla(B, npieces, monkeypatch):
    """`dsa._cp_combine` impl "nki" (routed to the program's torch contract) against "xla": (o, o_lat) bit for bit, for
    the site's one piece and for the decode calls' row pieces (the list `cp_decode` passes under "nki")."""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights

    rank = 3
    la, _, o = inputs(B, 11)
    st = torch.stack([torch.zeros(B, H), torch.exp(la[rank])])  # log(st[1]) - st[0] = la[rank] up to rounding
    lse_r = torch.log(st[1]) - st[0]
    la[rank] = lse_r
    g = torch.Generator().manual_seed(5)
    others = [torch.randn(CP, B, HL, R, generator=g) for _ in range(CP)]
    w = _weights(HL, rank)
    lat = torch.zeros(4, 512, dtype=torch.bfloat16)
    calls = []
    prev = dsa.use_cp_combine_kernel(lambda la_, lr_, *ps: calls.append(len(ps)) or dsa.cp_combine_reference(la_, lr_,
                                                                                                              *ps))
    try:
        c1 = _OneRank(rank, la, others)
        ref = dsa.cp_combine_fn("xla", B, HL, CP, 0)(o, st, w, lat, c1.ag, c1.rs, B, HL, CP)
        got = dsa.cp_combine_fn("nki", B, HL, CP, 0)(_pieces(o, npieces) if npieces > 1 else o, st, w, lat, c1.ag,
                                                    c1.rs, B, HL, CP)
    finally:
        dsa.use_cp_combine_kernel(prev)
    assert calls == [npieces]
    assert bits_equal(got[0], ref[0]) and bits_equal(got[1], ref[1])
    monkeypatch.setattr(dsa, "_CP_COMBINE_KERNEL", None)
    with pytest.raises(RuntimeError):  # no kernel and no override: an error, never silently the XLA ops
        dsa.cp_combine_fn("nki", B, HL, CP, 0)(o, st, w, lat, c1.ag, c1.rs, B, HL, CP)


# ----------------------------------------------------------------- (c) the start-up self-test case on 8 rank threads


def _stand_in_site(local):
    """A stand-in for the level-3 / 4 site kernel (`dsa.use_cp_site_kernel`): deterministic o_lat [B, 64, 512] bf16 from
    qa and stats [2, B * 64] of the site's form from the rows' positions on this rank's stripe: -max 1e30 (dead, den
    2052) where the rank holds none of the row's tokens (start < 2048 rank: the short rows), a live -max / den
    otherwise; ties: every live rank the same -max for a request's even heads."""

    def site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, rev=1, debug=0):
        B = qa.shape[0]
        r = local.rank
        o_lat = (qa.float() * (0.5 + 0.1 * r) + (r % 3) * 0.01).to(torch.bfloat16)
        live = (start.long() >= 2048 * r).view(B, 1).expand(B, H)
        g = torch.Generator().manual_seed(1000 * rev + r)
        negmax = torch.randn(B, H, generator=g) * 3
        negmax[:, ::2] = (start.float().view(B, 1) * 1e-4).expand(B, H)[:, ::2]  # equal across the live ranks
        den = 1.0 + (start.float().view(B, 1) % 2047 + torch.arange(H).float()) % 2051
        negmax = torch.where(live, negmax, torch.full_like(negmax, 1e30))
        den = torch.where(live, den, torch.full_like(den, 2052.0))
        stats = torch.stack([negmax.reshape(-1), den.reshape(-1)])
        sel = torch.full((B, 512), -1, dtype=torch.int32)
        keep = torch.zeros(B, 512)
        return o_lat, stats, sel, keep

    return site


def _eight_ranks(job, combine_fn, monkeypatch) -> list:
    """job(rank, ag, rs) on 8 rank threads (the TP collectives' contract, the select / decode kernels' contracts, a
    stand-in site, the program routed to combine_fn) -> each rank's result (or its exception)."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_fuse as TF
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _Coll

    W = CP
    coll = _Coll(W)
    local = threading.local()
    restore = TF._fuse_overrides(real=False)
    prev_site = dsa.use_cp_site_kernel(_stand_in_site(local))
    prev_c = dsa.use_cp_combine_kernel(combine_fn)
    monkeypatch.setattr(dsa, "ARENA_CP", W)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(16, 4), (24, 4)}))
    monkeypatch.setattr(dsa, "CP_SITE_WORLD", 32)
    monkeypatch.setattr(dsa, "CP_FUSE_SCORES_MIN_POOLS", 8192)
    res = [None] * W

    def rank_fn(r):
        local.rank = r
        try:
            torch.set_num_threads(2)
            res[r] = job(r, coll.ag(r), coll.rs(r))
        except BaseException as e:  # noqa: BLE001
            res[r] = e
            coll.bar.abort()

    th = [threading.Thread(target=rank_fn, args=(r,)) for r in range(W)]
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        restore()
        dsa.use_cp_site_kernel(prev_site)
        dsa.use_cp_combine_kernel(prev_c)
    return res


def _run_case_eight_ranks(B: int, level: int, C: int, combine_fn, monkeypatch):
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    logs = []
    res = _eight_ranks(lambda r, ag, rs: ST.cp_combine_case_run(CP, r, _weights(HL, r), lambda f: f, "cpu",
                                                                logs.append, ag, rs, C, B, level),
                       combine_fn, monkeypatch)
    return res, logs


@pytest.mark.parametrize("B,level", [(16, 0), (24, 4)])
def test_served_combine_only_at_the_gated_buckets(B, level, monkeypatch):
    """The served choice (`cp_decode(combine=None)`, 8 rank threads): under CP_COMBINE "nki" the program runs at a
    bucket of CP_COMBINE_BUCKETS only (level 0: the decode calls' 4-row pieces as produced, level 4: the site's one
    piece); at an ungated bucket, and under "xla", it is never called and the XLA ops trace. (o, o_lat) are bit for bit
    the explicit "xla" region's on every rank in every case."""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    C = 262144
    calls = []

    def contract(la, lse_r, *ps):
        calls.append(len(ps))
        return dsa.cp_combine_reference(la, lse_r, *ps)

    def job(r, ag, rs):
        ins = ST.cp_combine_case_inputs(CP, HL, r, 37000, C, B, "deep")
        args = list(ins[:3]) + [_weights(HL, r)] + list(ins[3:])
        ref = ST._cp_combine_region(*args, C=C, cp=CP, ag=ag, rs=rs, fuse=level, combine="xla")
        got = ST._cp_combine_region(*args, C=C, cp=CP, ag=ag, rs=rs, fuse=level, combine=None)
        return bits_equal(ref[0], got[0]) and bits_equal(ref[1], got[1])

    for mode, buckets, expect in (("nki", {(B, C)}, [B // 4 if level == 0 else 1] * CP),
                                  ("nki", {(B, 786432), (40 - B, C)}, []), ("xla", {(B, C)}, [])):
        calls.clear()
        monkeypatch.setattr(dsa, "CP_COMBINE", mode)
        monkeypatch.setattr(dsa, "CP_COMBINE_BUCKETS", frozenset(buckets))
        res = _eight_ranks(job, contract, monkeypatch)
        assert res == [True] * CP and calls == expect, (mode, buckets, res, calls)


@pytest.mark.parametrize("B,level,C", [(16, 0, 131072), (24, 0, 131072), (16, 3, 262144), (24, 4, 262144)])
def test_selftest_case_eight_ranks(B, level, C, monkeypatch):
    """`selftest.cp_combine_case_run` on 8 rank threads (the TP collectives' contract, the select / decode kernels'
    contracts, a stand-in site): with the program routed to its torch contract every rank passes (0.0) on every input
    kind; the program's contract gets the decode calls' 4-row pieces at level 0, one piece at levels 3 / 4."""
    from merlin.serving.glm5_flash.service import selftest as ST

    pieces = []

    def contract(la, lse_r, *ps):
        pieces.append(len(ps))
        return dsa.cp_combine_reference(la, lse_r, *ps)

    res, logs = _run_case_eight_ranks(B, level, C, contract, monkeypatch)
    print(*logs[-CP:], sep="\n", flush=True)
    assert res == [0.0] * CP, (res, logs[-4:])
    assert set(pieces) == {B // 4 if level == 0 else 1} and len(pieces) == CP * len(ST.CP_COMBINE_KINDS)
    assert all(f"cp_decode level {level}, B {B} n 4, C {C}" in m for m in logs[-CP:])


def test_selftest_case_fails_closed(monkeypatch):
    """One flipped bit of the program's output (bit 20 of rank 5's largest weighted partial only) fails the case on the
    rank whose o_lat it reaches, with both values logged; a shape the profile does not run fails before compiling."""
    from merlin.serving.glm5_flash.service import selftest as ST

    local_rank = threading.local()

    def flipped(la, lse_r, *ps):
        c = dsa.cp_combine_reference(la, lse_r, *ps)
        if getattr(local_rank, "r", None) == 5:  # bit 20 of its largest weighted partial: a 2^-3 relative change that
            i = int(c.abs().view(-1).argmax())  # survives the reduce-scatter's sum on the destination rank
            c.view(-1).view(torch.int32)[i] ^= 1 << 20
        return c

    import merlin.serving.glm5_flash.service.selftest as STm

    orig = STm.cp_combine_case_run

    def wrapped(cp, rank, *a, **k):
        local_rank.r = rank
        return orig(cp, rank, *a, **k)

    monkeypatch.setattr(STm, "cp_combine_case_run", wrapped)
    res, logs = _run_case_eight_ranks(16, 4, 262144, flipped, monkeypatch)
    assert any(r == float("inf") for r in res) and all(r in (0.0, float("inf")) for r in res), res
    mm = [m for m in logs if "MISMATCH" in m]
    assert mm and all("xla" in m and "nki" in m and "0x" in m for m in mm), mm[:2]
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset())
    logs2 = []
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights

    assert ST.cp_combine_case_run(CP, 0, _weights(HL, 0), None, "cpu", logs2.append, None, None, 262144, 16, 4) == \
        float("inf")
    assert "SETUP" in logs2[-1]


# ------------------------------------------------------------------------------------- (d) the profile and the ladder


# the CPU compile gate's spill-equal buckets (block_gate on E2 + plan 53, the lead's ruling of 2026-12-24) and the
# self-test cases they give
P56_SERVED = ((16, 131072), (16, 262144), (16, 393216), (16, 524288), (16, 655360), (16, 917504), (16, 1048576),
              (24, 131072), (24, 393216), (24, 524288), (24, 655360), (24, 786432), (24, 917504), (24, 1048576))
P56_CASES = ((16, 0, 131072), (16, 3, 262144), (16, 4, 262144), (24, 0, 131072), (24, 3, 393216), (24, 4, 393216))


def test_profile_plumbing(monkeypatch):
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S

    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the AgentX profiles' k)

    for name, prof in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        assert prof.dsa_cp_combine == ("nki" if name == "AGENTX_UC_C64_PD_D" else "xla"), name
        assert bool(prof.dsa_cp_combine_buckets) == (name == "AGENTX_UC_C64_PD_D"), name
    d = S.PROFILES["AGENTX_UC_C64_PD_D"]
    ecfg = dataclasses.replace(S.engine_config(prof=d), mtp_k=d.mtp_k)
    assert ecfg.dsa_cp_combine == "nki" and ecfg.dsa_cp_fuse == 4
    # the served buckets: D's (rows, context bucket) pairs that the compile gate found spill-equal; never the two it
    # found unequal (24 x 262k, 16 x 786k)
    served = ecfg.dsa_cp_combine_buckets
    assert served == S.AGENTX_UC_C64_PD_D_CP_COMBINE_BUCKETS == P56_SERVED and len(set(served)) == len(served)
    assert all(B in d.spec_rows and C in d.spec_context_buckets for B, C in served)
    assert (24, 262144) not in served and (16, 786432) not in served
    cases = ST.cp_combine_cases(ecfg)
    assert cases == P56_CASES, cases
    assert [ST.cp_combine_case_name(B, lv) for B, lv, _ in cases] == [
        "dsa_cp_combine_b16_l0", "dsa_cp_combine_b16_l3", "dsa_cp_combine_b16_l4", "dsa_cp_combine_b24_l0",
        "dsa_cp_combine_b24_l3", "dsa_cp_combine_b24_l4"]
    # every served bucket's form (its rows; level 0's pieces or the level-4 site's one piece) has a case
    pl = lambda C: dsa.cp_local_pages(C, 8) * dsa.PK_PAGE  # noqa: E731
    form = lambda B, C: 4 if dsa._qk_ok(B, 4, pl(C)) and dsa._site_ok(B, 4, pl(C)) else 0  # noqa: E731
    assert {(B, form(B, C)) for B, C in served} <= {(B, lv) for B, lv, _ in cases}
    # a case runs at a served bucket wherever its form has one
    for B, lv, C in cases:
        mine = [c for b, c in served if b == B and form(b, c) == (4 if lv >= 3 else 0)]
        assert (B, C) in served or not mine, (B, lv, C)
    assert ST.cp_combine_cases(dataclasses.replace(ecfg, dsa_cp_combine_buckets=())) == ()  # none served: no case
    for name in ("AGENTX_UC_C32", "AGENTX_UC_C32_PD_P", "AGENTX_UC_C1", "AGENTX_C1", "C32"):
        p = S.PROFILES[name]
        e = dataclasses.replace(S.engine_config(prof=p), mtp_k=p.mtp_k)
        assert e.dsa_cp_combine == "xla" and e.dsa_cp_combine_buckets == () and ST.cp_combine_cases(e) == (), name
    # without a striped arena the fields never reach the engine
    e1 = S.engine_config(prof=dataclasses.replace(d, arena_cp=1))
    assert e1.dsa_cp_combine == "xla" and e1.dsa_cp_combine_buckets == ()


def test_ladder_c64p5_mode():
    """glm-agentx-uc-c64 plan 5: `bench/pd_fuse_ladder.py --ab c64p5`: arms b (level 3, XLA combine) / n (the profile:
    level 4, NKI combine) on AGENTX_UC_C64_PD_D; the verdict reads 24 x 786k alone (GO >= 2.0 ms, KILL < 1.0 ms or any
    bitwise failure, PARTIAL between), whose ABBA order and A/A control run 4 times a round."""
    from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
    from merlin.serving.glm5_flash.bench import pd_fuse_ladder as L
    from merlin.serving.glm5_flash.service import settings as S

    eq = {"equal": True, "control_equal": True, "outputs_bitwise_all_ranks": True}
    saved = dsa.CP_FUSE, dsa.CP_COMBINE
    try:
        L.configure("c64p5")
        prof = S.PROFILES[L.PROFILE]
        assert L.PROFILE == "AGENTX_UC_C64_PD_D" and L.ARMS["n"] == (prof.dsa_cp_fuse, prof.dsa_cp_combine) == (4, "nki")
        assert L.ARMS["b"] == (3, "xla") and L.PRIMARY == ((24, 786432),) and L.PRIMARY[0] in prof.dsa_cp_combine_buckets
        orders = {k: o for _, _, o, k in L.visit_plan()}
        assert orders["24x786432"] == ("b", "n", "n", "b") * 4 and orders["24x786432_aa"] == ("b", "ba", "ba", "b") * 4
        assert all(orders[f"{B}x{C}"] == ("b", "n", "n", "b") for B, C in L.SHAPES[1:])
        for arm, want in (("n", (4, "nki")), ("b", (3, "xla")), ("n", (4, "nki")), ("ba", (3, "xla"))):
            L.set_arm(arm)
            assert (dsa.CP_FUSE, dsa.CP_COMBINE) == want

        def mk(d, aa=0.1, n=DP.MIN_ROUNDS, info=-1.0):
            gain = {"24x786432": d, "24x786432_aa": aa}
            visits = [dict(round=r, B=B, C=C, key=k, arm=a, chain_ms=70.0 - (gain.get(k, info) if a in ("n", "ba") else 0))
                      for r in range(n) for B, C, order, k in L.visit_plan() for a in order]
            return visits, [dict(round=r, counts=True) for r in range(n)]

        ids = {f"{B}x{C}": dict(eq) for B, C in L.SHAPES}
        s = L.summarize(*mk(2.1), ids)
        assert s["verdict"] == "GO" and abs(s["sum_ms"] - 2.1) < 1e-9 and s["primary"] == ["24x786432"]
        assert L.summarize(*mk(1.5), ids)["verdict"] == "PARTIAL"
        assert L.summarize(*mk(0.9), ids)["verdict"].startswith("KILL (S")
        assert L.summarize(*mk(3.0, aa=0.8), ids)["verdict"].startswith("NOT COMPARABLE (A/A")
        assert L.summarize(*mk(3.0, n=DP.MIN_ROUNDS - 1), ids)["verdict"] == "INVALID"
        bad = dict(ids, **{"16x786432": dict(eq, outputs_bitwise_all_ranks=False)})
        assert L.summarize(*mk(3.0), bad)["verdict"].startswith("KILL (a rank's g_all")
        assert L.verdict(L.summarize(*mk(3.0), ids), selftest_ok=False)[0].startswith("KILL (a startup")
    finally:
        dsa.CP_FUSE, dsa.CP_COMBINE = saved
        L.configure("uf2", 8.0)
    assert L.PROFILE == "AGENTX_UC_C32_PD_D" and L.PRIMARY == L.SHAPES


def test_ladder_xnki_mode():
    """Plan 56 step 2: `bench/pd_fuse_ladder.py --ab xnki`: arms xla / nki (dsa.CP_COMBINE) in ABBA order at the primary
    shapes (24 x 786k, 24 x 524k, 16 x 262k and the largest-context 16-row bucket the program serves) and the
    information shapes (24 x 262k, 16 x 786k: buckets that serve the XLA ops in both arms), then the A/A control at
    24 x 786k (xla / xlaa, both "xla"); S = the primary shapes' medians of mean(xla) - mean(nki) per counting round;
    the frozen lines as re-stated (GO S >= 2.5 ms with every primary shape > 0, the ids equal and every rank's outputs
    bitwise; KILL S < 1.5 ms, a self-test failure, ids that differ or a rank's g_all / streams differing between the
    arms; PARTIAL between; NOT COMPARABLE |A/A| > 0.75 ms or a reset control that disagrees; INVALID below
    DP.MIN_ROUNDS); the information shapes are reported outside the verdict; f3f4 keeps its lines."""
    from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
    from merlin.serving.glm5_flash.bench import moe_local_ladder as ML
    from merlin.serving.glm5_flash.bench import pd_fuse_ladder as L
    from merlin.serving.glm5_flash.service import settings as S

    eq = {"equal": True, "control_equal": True, "outputs_bitwise_all_ranks": True}
    served = set(S.AGENTX_UC_C64_PD_D_CP_COMBINE_BUCKETS)
    prim, info = L.P56_PRIMARY, L.P56_INFO
    # the re-stated primary set: three fixed shapes, then the 16-row rule (16 x 1M, else 16 x 524k, else 16 x 131k:
    # the first that the program serves)
    rule = [bc for bc in ((16, 1048576), (16, 524288), (16, 131072)) if bc in served][:1]
    assert prim == ((24, 786432), (24, 524288), (16, 262144), *rule) and info == ((24, 262144), (16, 786432))
    assert all(bc in served for bc in prim) and not any(bc in served for bc in info)
    try:
        L.configure("xnki")
        assert L.ARMS == {"xla": "xla", "nki": "nki"} and L.ABBA == ("xla", "nki", "nki", "xla")
        assert (L.BASE, L.NEW) == ("xla", "nki") and L.SHAPES == prim + info and L.PRIMARY == prim
        assert [k for _, _, _, k in L.visit_plan()] == [f"{B}x{C}" for B, C in prim + info] + ["24x786432_aa"]
        assert L.visit_plan()[-1][2] == ("xla", "xlaa", "xlaa", "xla") and L.PAIRED["xnki"]["extra"] == {"xlaa": "xla"}
        assert L.PAIRED["xnki"]["ids"] == ("xla", "nki", "xla")
        st = S.PROFILES["AGENTX_UC_C64_PD_D"].arena_tokens // dsa.ARENA_PAGE
        for B, C in L.SHAPES:  # the greedy ids' served-like layouts fit D's arena (24 x 524k: one deep + 5 shallow)
            lay = ML.layout(C, B // 4, CP, stripes=st)
            assert lay[-1][0] + lay[-1][1] <= st * dsa.stripe(CP), (B, C, lay)
        saved = dsa.CP_COMBINE
        try:
            L.set_arm("xlaa")
            assert dsa.CP_COMBINE == "xla"
            L.set_arm("nki")
            assert dsa.CP_COMBINE == "nki"
        finally:
            dsa.CP_COMBINE = saved
        n, npr = DP.MIN_ROUNDS, len(prim)

        def mk(per_shape, aa=0.1, rounds_n=n, info_d=(0.02, -0.03)):
            visits, rounds = [], []
            for r in range(rounds_n):
                rounds.append(dict(round=r, counts=True, pre=dict(outside_cores=2.6 + 0.01 * r),
                                   in_window=dict(outside_cores=2.7 - 0.02 * r)))
                a0, a1 = L.PAIRED[L.MODE]["aa"][1][:2]  # (the mode's arms: xla / nki, f3 / f4)
                for (B, C), d in zip(L.SHAPES, tuple(per_shape) + tuple(info_d)):
                    visits += [dict(round=r, B=B, C=C, key=f"{B}x{C}", arm=L.BASE, chain_ms=70.0),
                               dict(round=r, B=B, C=C, key=f"{B}x{C}", arm=L.NEW, chain_ms=70.0 - d - 0.01 * r)]
                visits += [dict(round=r, B=24, C=786432, key="24x786432_aa", arm=a0, chain_ms=70.0),
                           dict(round=r, B=24, C=786432, key="24x786432_aa", arm=a1, chain_ms=70.0 - aa)]
            return visits, rounds

        def pr(*v):  # per-primary-shape values (the 4th only when the rule gives one)
            return v[:npr]

        ids = {f"{B}x{C}": dict(eq) for B, C in L.SHAPES}
        s = L.summarize(*mk(pr(1.2, 1.0, 0.7, 0.7)), ids)
        want = sum(pr(1.2, 1.0, 0.7, 0.7)) + npr * 0.02
        assert s["verdict"] == "GO" and abs(s["sum_ms"] - want) < 1e-9, s
        assert s["primary"] == [f"{B}x{C}" for B, C in prim] and s["information"] == [f"{B}x{C}" for B, C in info]
        assert set(s["conditions"]["per_shape"]) == set(s["primary"])
        assert abs(s["conditions"]["information"]["24x262144"] - 0.04) < 1e-9
        assert s["conditions"]["outputs_bitwise_all_ranks"] is True
        assert abs(s["control"]["improve_ms"] - 0.1) < 1e-9 and s["shapes"]["24x786432"]["xla_ms"] == 70.0
        # the information shapes stay outside S and the verdict (a negative or a large one changes neither)
        s2 = L.summarize(*mk(pr(1.2, 1.0, 0.7, 0.7), info_d=(-0.6, 3.0)), ids)
        assert s2["verdict"] == "GO" and abs(s2["sum_ms"] - want) < 1e-9
        assert L.summarize(*mk(pr(0.6, 0.5, 0.4, 0.3)), ids)["verdict"] == "PARTIAL"
        assert L.summarize(*mk(pr(1.5, 1.5, -0.1, 1.0)), ids)["verdict"] == "PARTIAL"  # S >= 2.5, one shape <= 0
        assert L.summarize(*mk(pr(0.3, 0.3, 0.3, 0.3)), ids)["verdict"].startswith("KILL (S")
        assert L.summarize(*mk(pr(1.0, 1.0, 1.0, 1.0), aa=0.8), ids)["verdict"].startswith("NOT COMPARABLE (A/A")
        one = pr(1.0, 1.0, 1.0, 1.0)
        assert L.summarize(*mk(one), dict(ids, **{"16x262144": dict(eq, equal=False)}))["verdict"].startswith(
            "KILL (the arms' greedy ids")
        assert L.summarize(*mk(one), dict(ids, **{"24x262144": dict(eq, equal=False)}))["verdict"].startswith(
            "KILL (the arms' greedy ids")  # an information shape's ids count too
        assert L.summarize(*mk(one), dict(ids, **{"24x524288": dict(eq, outputs_bitwise_all_ranks=False)}))[
            "verdict"].startswith("KILL (a rank's g_all")
        assert L.summarize(*mk(one), dict(ids, **{"16x786432": dict(eq, equal=None, control_equal=False)}))[
            "verdict"].startswith("NOT COMPARABLE (the reset")
        assert L.summarize(*mk(one), {})["verdict"].startswith("NOT COMPARABLE")  # no ids compared
        assert L.summarize(*mk(one, rounds_n=n - 1), ids)["verdict"] == "INVALID"
        assert L.verdict(L.summarize(*mk(one), ids), selftest_ok=False)[0].startswith("KILL (a startup")
        # f3f4 keeps plan 53's lines (all its shapes primary; its outputs flag is reported, not a line)
        L.configure("f3f4")
        assert L.PAIRED["f3f4"]["go"] == 3.5 and not L.PAIRED["f3f4"]["outputs_kill"] and L.PRIMARY == L.SHAPES
        ids3 = {f"{B}x{C}": dict(eq, outputs_bitwise_all_ranks=False) for B, C in L.SHAPES}
        npr = len(L.SHAPES)
        s3 = L.summarize(*mk((1.9,) * 4, info_d=()), ids3)
        assert s3["verdict"] == "GO" and "outputs_bitwise_all_ranks" not in s3["conditions"], s3["verdict"]
        assert abs(s3["sum_ms"] - (4 * 1.9 + 4 * 0.02)) < 1e-9 and s3["information"] == []
    finally:
        L.configure("uf2", 8.0)
    assert L.ARMS == {"u": 0, "f2": 2} and L.BASE == "u" and L.PRIMARY == L.SHAPES
