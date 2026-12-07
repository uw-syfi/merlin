"""CPU tests (no device) of uc-c1 plan 5's CP select kernels (`ops/dsa_cp_select_nki`) against their torch contracts
(`dsa.cp_local_select_ref`, `dsa.cp_merge_select_ref`: the reference functions `cp_local_select` + `compact_pools` and
`cp_merge_select` + the rank slice). The kernels run through the production call (`dsa._cp_select_call`: `wrap_nki` on
the LNC2 grid, `[1]` for an odd row count) under the NKI CPU simulator (NKI_SIMULATOR=1).

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_cp_select_nki.py      (from a /tmp working directory)

(a) local select + compaction, cp 8 (and 4, 16), Pl 1024-32768, B 1-16: random scores; few-level integer scores
    (thousands of exact ties straddling the 512-th, and past 12288 pools across the compaction chunks); +-0.0 scores
    (q = 0 rows) and negative k-th values; rows with 0 / 511 / 512 / 513 visible pools, every rank, all pools visible:
    sel and the pick mask bitwise equal to the reference (Pl > 12288: the chunked compaction, issue #15);
(b) merge-select, cp 8 / 4, B 1-16: candidates built by the reference local select of every rank of a global score
    row (exact ties across ranks, +-0.0), rows with < 512, exactly 512, 513 valid candidates and none: keep (every
    rank's slice) and keep_all bitwise equal;
(c) the composition: a CP select of a whole row (every rank's local kernel, the gathered candidates, every rank's
    merge kernel) equals `select_pools` on the whole row;
(d) NEFF compile + BIRSim (+ perf-sim) of both kernels at the served shapes (B 4, Pl 12288 / cp 8 x 512; local also
    B 8 / 16 x 32768, the 1,048,576 bucket), against the references; the per-call span is recorded (not a gate);
(e) GLM_CP_SELECT_CHUNKED gates the routing past 12288 pools (default off)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
K = 512

pytestmark = pytest.mark.skipif(dsa._CP_SELECT is None, reason="nki / libtorch_neuronx_lite not importable")


def bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


def run_local(sc, base_r, start, cp):
    sel, pick = dsa._cp_select_call(0, sc, base_r, start, cp=cp, debug=1)
    return sel, pick


def run_merge(g, base_r, cp):
    keep, kall = dsa._cp_select_call(1, g, base_r, cp=cp, debug=1)
    return keep, kall


def check_local(sc, rows, cp, label=""):
    sel, pick = run_local(sc, *rows, cp)
    e_sel, e_pick = dsa.cp_local_select_ref(sc, *rows, cp, debug=1)
    ok = bits_equal(sel, e_sel) and bits_equal(pick, e_pick)
    assert ok, (label, [(b, int((pick[b] != e_pick[b]).sum()), int((sel[b] != e_sel[b]).sum()))
                        for b in range(sc.shape[0])])
    return sel, pick


def _base_r(rank, cp):
    """Arena keywords base + rank of rows of the given ranks (bases: distinct multiples of the stripe)."""
    rank = torch.as_tensor(rank, dtype=torch.int32)
    return (torch.arange(rank.shape[0], dtype=torch.int32) * 7 + 3) * dsa.stripe(cp) + rank


def _rows(nvis, rank, cp):
    """(base_r, start) [B] int32 of rows with nvis visible pools (start + 1 at every phase of its pool) on `rank`."""
    nvis = torch.as_tensor(nvis, dtype=torch.int32)
    b = torch.arange(nvis.shape[0], dtype=torch.int32)
    start = torch.where(nvis > 0, 4 * nvis - 1 + b % 4, b % 3)
    assert torch.equal(torch.div(start + 1, 4, rounding_mode="floor"), nvis)
    return _base_r(rank, cp), start.to(torch.int32)


def _nvis_for_local(nloc: int, rank: int, cp: int):
    """A row's nvis such that exactly nloc local pools of rank `rank` are visible (when possible)."""
    if nloc <= 0:
        return rank * K  # every pool of this rank starts at gidx >= 512 rank
    page, off = divmod(nloc - 1, K)
    return (page * cp + rank) * K + off + 1


# ------------------------------------------------------------------------------------------------ (a) local select


@pytest.mark.parametrize("cp,Pl,B", [(8, 12288, 4), (8, 4096, 4), (8, 1024, 2), (8, 12288, 8), (4, 8192, 16),
                                     (8, 2048, 3), (8, 12288, 1),
                                     # chunked compaction (Pl > 12288): 2 chunks of 8192 / 12288, 4 of 8192
                                     (8, 16384, 4), (16, 16384, 8), (8, 24576, 2), (8, 32768, 8), (8, 32768, 16),
                                     (8, 32768, 3), (8, 32768, 1)])
def test_local_random(cp, Pl, B):
    g = torch.Generator().manual_seed(Pl + B + cp)
    sc = torch.randn(B, Pl, generator=g) * 3.0
    ranks = [(b * 3) % cp for b in range(B)]
    nlocs = [Pl, 511, 512, 513, 0, Pl - 7, 600, 3000, Pl // 2, 1, Pl, 777, 4000, 9000, 5000, 12000][:B]
    if Pl > 12288:  # rows whose visible pools end inside / at the edge of a later compaction chunk
        nlocs = [Pl, 8193, 513, 24000, 8192, Pl - 1, 16385, 511, 12289, 0, 30000, 600, 20000, 8191, 1, Pl // 2][:B]
    nvis = [_nvis_for_local(min(n, Pl), r, cp) for n, r in zip(nlocs, ranks)]
    sel, pick = check_local(sc, _rows(nvis, ranks, cp), cp, f"random_cp{cp}_Pl{Pl}_B{B}")
    assert int(pick.sum(1).max()) <= K


@pytest.mark.parametrize("Pl", [12288, 32768])
@pytest.mark.parametrize("levels", [2, 5, 40])
def test_local_exact_ties(levels, Pl):
    cp, B = 8, 4
    g = torch.Generator().manual_seed(levels)
    sc = torch.randint(0, levels, (B, Pl), generator=g).float() * 0.5 - 1.0
    ranks = [0, 7, 3, 5]
    nvis = [_nvis_for_local(n, r, cp) for n, r in zip([Pl, 9000, 2000, 700] if Pl <= 12288 else
                                                       [Pl, 20000, 9000, 700], ranks)]
    check_local(sc, _rows(nvis, ranks, cp), cp, f"ties{levels}_Pl{Pl}")


def test_local_ties_across_chunks():
    """Pl 32768 (4 compaction chunks of 8192): the 512-th score's ties sit in every chunk, so the tie rank needs the
    earlier chunks' tie counts; the selected set's last pools fall in chunks 1-3 and the chunk lists merge."""
    cp, Pl, B = 8, 32768, 4
    sc = torch.full((B, Pl), -5.0)
    sc[0, 100:300] = 2.0  # row 0: 200 above, ties at 1.0 spread over all chunks -> 312 lowest-index ties
    sc[0, ::37] = 1.0
    sc[1, 8190:8195] = 3.0  # row 1: above-k pools straddling the chunk 0 / 1 edge, ties only in chunks 2 and 3
    sc[1, 16384::5] = 0.5
    sc[2, ::64] = 0.0  # row 2: 768 exact +-0.0 ties (512 +0.0, 256 -0.0) in every chunk: the 512 lowest-index
    sc[2, 1::128] = -0.0
    sc[3] = 0.25  # row 3: every pool tied: the first 512 visible
    nvis = [_nvis_for_local(n, r, cp) for n, r in zip([Pl, Pl, Pl, 30001], [0, 1, 2, 3])]
    sel, _ = check_local(sc, _rows(nvis, [0, 1, 2, 3], cp), cp, "ties_across_chunks")
    assert torch.equal(sel[3], torch.arange(K, dtype=torch.int32))
    assert int((sel[1] >= 16384).sum()) == K - 5


def test_local_zero_signs_and_negative_kth():
    cp, Pl, B = 8, 12288, 4
    g = torch.Generator().manual_seed(5)
    sc = torch.randn(B, Pl, generator=g)
    sc[0] = -0.0  # every score -0.0: the first 512 visible pools
    sc[1, ::2] = -0.0
    sc[1, 1::2] = 0.0
    sc[2] = -sc[2].abs()  # every score <= 0: a negative k-th value
    sc[3, ::3] = -0.0
    ranks = [1, 2, 6, 4]
    nvis = [_nvis_for_local(n, r, cp) for n, r in zip([Pl, 6000, Pl, 8000], ranks)]
    sel, pick = check_local(sc, _rows(nvis, ranks, cp), cp, "zeros")
    assert torch.equal(sel[0], torch.arange(K, dtype=torch.int32))


def test_local_tiny_and_huge_magnitudes():
    cp, Pl, B = 8, 12288, 4
    g = torch.Generator().manual_seed(6)
    sc = torch.randn(B, Pl, generator=g)
    sc[0] *= 1e-38
    sc[1] *= 1e30
    sc[2, :] = torch.finfo(torch.float32).tiny * torch.randint(0, 4, (Pl,), generator=g).float()
    ranks = [0, 1, 2, 3]
    nvis = [_nvis_for_local(Pl, r, cp) for r in ranks]
    check_local(sc, _rows(nvis, ranks, cp), cp, "magnitudes")


# ------------------------------------------------------------------------------------------------ (b) merge select


def _candidates(sc, nvis, cp):
    """Global scores sc [B, P] (P = cp * Pl) -> the all-gather g [cp, B, 2, 512] of every rank's reference candidates
    (as `cp_decode` builds them)."""
    B, P = sc.shape
    n_loc = P // (K * cp)
    out = []
    for r in range(cp):
        rank = torch.full((B,), r, dtype=torch.int32)
        gidx = dsa.cp_local_pool_index(n_loc, rank, cp)
        loc = sc.gather(1, gidx.long())
        sel = dsa.cp_local_select_ref(loc, *_rows(nvis, rank, cp), cp)
        si = sel.clamp(min=0).long()
        cs = torch.where(sel >= 0, loc.gather(1, si), torch.full((B, K), float("-inf")))
        cj = torch.where(sel >= 0, gidx.gather(1, si).float(), torch.full((B, K), dsa._CP_BIG))
        out.append(torch.stack([cs, cj], 1))
    return torch.stack(out)


def check_merge(g, cp, label=""):
    B = g.shape[1]
    flat = g.reshape(-1).contiguous()
    for r in range(cp):
        base_r = _base_r((torch.arange(B) + r) % cp, cp)  # a different rank per row
        keep, kall = run_merge(flat, base_r, cp)
        e_keep, e_all = dsa.cp_merge_select_ref(flat, base_r, cp, debug=1)
        assert bits_equal(kall, e_all), (label, r, [int((kall[b] != e_all[b]).sum()) for b in range(B)])
        assert bits_equal(keep, e_keep), (label, r)
    return e_all


@pytest.mark.parametrize("cp,B", [(8, 4), (8, 2), (4, 16), (8, 3), (8, 1)])
@pytest.mark.parametrize("kind", ["randn", "ties", "zeros"])
def test_merge(cp, B, kind):
    g = torch.Generator().manual_seed(cp * 7 + B)
    Pl = 4096 if cp == 8 else 2048
    P = cp * Pl
    if kind == "randn":
        sc = torch.randn(B, P, generator=g)
    elif kind == "ties":
        sc = torch.randint(0, 3, (B, P), generator=g).float() * 0.25
    else:
        sc = torch.randn(B, P, generator=g)
        sc[:, ::5] = -0.0
        sc[:, 1::5] = 0.0
    nvis = [P, 512, 511, 513, 0, P - 3, 2000, 700, 9000, 5, P, 1234, 515, 4096, 3000, 20000][:B]
    cands = _candidates(sc, nvis, cp)
    e_all = check_merge(cands, cp, f"merge_{kind}_cp{cp}_B{B}")
    # (c) the composition equals the replicated selection of the whole row
    ref = dsa.select_pools(sc.view(B, 1, P), torch.tensor(nvis, dtype=torch.int32).view(B, 1) * 4 - 1)[:, 0]
    gj = cands[:, :, 1].permute(1, 0, 2).reshape(B, -1)
    for b in range(B):
        got = torch.zeros(P, dtype=torch.bool)
        got[gj[b][e_all[b] > 0].long()] = True
        assert torch.equal(got, ref[b]), (kind, b)


FMAX = torch.finfo(torch.float32).max


@pytest.mark.parametrize("fill", [float("-inf"), -FMAX, -3e38, -1e30], ids=["-inf", "-FLT_MAX", "-3e38", "-1e30"])
@pytest.mark.parametrize("B", [4, 8, 1])
def test_merge_filler(fill, B):
    """j15: in a compiled graph `cp_decode`'s float("-inf") filler of the empty cs slots reaches the merge kernel as
    -FLT_MAX. With < 512 valid candidates (contexts below ~2k tokens: the oracle prompts) 69dc0a76's kernel counted the
    filler as valid and kept nothing. The kernel takes validity from the index (cj < 2^24): keep / keep_all for any
    finite or infinite filler equal the reference on the canonical (-inf) candidates. Rows: 1-12 visible pools (the
    oracle shapes: only rank 0 holds pools), 511 and 513 valid, and a full row (fillers absent)."""
    cp, Pl = 8, 1024
    P = cp * Pl
    g = torch.Generator().manual_seed(B + 11)
    sc = torch.randn(B, P, generator=g)
    sc[:, 2::9] = -0.0
    nvis = [7, 12, 511, 513, 1, P, 4, 300][:B]
    cands = _candidates(sc, nvis, cp)
    filled = cands.clone()
    gap = filled[:, :, 1] >= dsa._CP_BIG
    filled[:, :, 0][gap] = fill
    assert bool(gap.any())
    flat, fflat = cands.reshape(-1).contiguous(), filled.reshape(-1).contiguous()
    for r in range(cp):
        base_r = _base_r((torch.arange(B) + r) % cp, cp)
        keep, kall = run_merge(fflat, base_r, cp)
        e_keep, e_all = dsa.cp_merge_select_ref(flat, base_r, cp, debug=1)
        assert bits_equal(kall, e_all), (fill, r, kall.sum(1).tolist(), e_all.sum(1).tolist())
        assert bits_equal(keep, e_keep), (fill, r)
        # the torch route sees the same filler in-graph: its keep on valid candidates is the same
        t_keep = dsa.cp_merge_select_ref(fflat, base_r, cp)
        valid = fflat.view(cp, B, 2, K)[:, :, 1].permute(1, 0, 2).reshape(B, cp * K) < dsa._CP_BIG
        mine = valid.view(B, cp, K).gather(1, ((torch.arange(B) + r) % cp).view(B, 1, 1).expand(B, 1, K))[:, 0]
        assert torch.equal(t_keep * mine, e_keep), (fill, r)
    assert [int(v) for v in e_all.sum(1)] == [min(n, K) for n in nvis], e_all.sum(1).tolist()


def test_cp_decode_select_selftest():
    """The startup self-test `dsa_cp_decode_select` (`selftest.cp_decode_select_case_run`) on the CPU: 8 ranks as
    threads with barrier collectives, the select kernels under the NKI simulator (one call at a time; the LSE attention
    and the torch route's compaction through their torch references, as test_dsa_cp), `cp_decode` at Pl 1024 with short positions and a -FLT_MAX filler: NKI route ==
    torch route, o bitwise on every rank. (69dc0a76's merge kernel fails it: keep = 0, o differs on every rank.)"""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import W, _Coll, _run_ranks, _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    import threading

    coll = _Coll(W)
    coll.bar = threading.Barrier(W, timeout=900)  # a rank's exception breaks the barrier instead of hanging the rest
    logs = []
    lock = threading.Lock()  # the NKI simulator is not thread-safe: one kernel call at a time

    def kernel(i):
        def f(*args, cp, debug):
            B = args[1].shape[0]
            with lock:
                return dsa._CP_SELECT[i][2 if B % 2 == 0 else 1](*args, cp=cp, debug=debug)
        return f

    prev = (dsa.use_decode_lse_kernel(dsa.decode_lse_reference), dsa.use_cp_select((kernel(0), kernel(1))),
            dsa.use_compact(dsa.compact_reference))  # (the torch route's compaction: its reference, as test_dsa_cp)
    cp0 = dsa.ARENA_CP
    dsa.ARENA_CP = W
    try:
        res = _run_ranks(lambda r: ST.cp_decode_select_case_run(W, r, _weights(64 // W, r), lambda f: f, "cpu",
                                                                logs.append, coll.ag(r), coll.rs(r)))
    finally:
        dsa.use_decode_lse_kernel(prev[0])
        dsa.use_cp_select(prev[1])
        dsa.use_compact(prev[2])
        dsa.ARENA_CP = cp0
    assert res == [0.0] * W, (res, [m for m in logs if "MISMATCH" in m])
    assert dsa.CP_SELECT == "nki"


def test_composition_with_both_kernels():
    """(c) every rank's local kernel, then every rank's merge kernel, against `select_pools` on the whole row."""
    cp, Pl, B = 8, 4096, 4
    P = cp * Pl
    g = torch.Generator().manual_seed(11)
    sc = torch.randint(0, 6, (B, P), generator=g).float() * 0.125 - 0.25
    sc[:, ::9] = -0.0
    nvis = [P, 20000, 513, 3000]
    n_loc = Pl // K
    cands = []
    for r in range(cp):
        rank = torch.full((B,), r, dtype=torch.int32)
        gidx = dsa.cp_local_pool_index(n_loc, rank, cp)
        loc = sc.gather(1, gidx.long())
        sel, _ = check_local(loc, _rows(nvis, rank, cp), cp, f"comp_r{r}")
        si = sel.clamp(min=0).long()
        cs = torch.where(sel >= 0, loc.gather(1, si), torch.full((B, K), float("-inf")))
        cj = torch.where(sel >= 0, gidx.gather(1, si).float(), torch.full((B, K), dsa._CP_BIG))
        cands.append(torch.stack([cs, cj], 1))
    cands = torch.stack(cands)
    flat = cands.reshape(-1).contiguous()
    ref = dsa.select_pools(sc.view(B, 1, P), (torch.tensor(nvis, dtype=torch.int32) * 4 - 1).view(B, 1))[:, 0]
    for r in range(cp):
        keep, _ = run_merge(flat, _base_r([r] * B, cp), cp)
        for b in range(B):
            mine = torch.zeros(P, dtype=torch.bool)
            ids = cands[r, b, 1][keep[b] > 0].long()
            mine[ids] = True
            want = ref[b] & ((torch.arange(P) // K) % cp == r)
            assert torch.equal(mine, want), (r, b)


# ------------------------------------------------------------------------------------------------ (d) NEFF + BIRSim

_COMPILE = r"""
import json, os, sys, glob, tempfile
from dataclasses import replace
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import dsa
which, B, Pl, cp = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
g = torch.Generator().manual_seed(B + Pl)
art = tempfile.mkdtemp(prefix=f"cpsel_{which}_B{B}_Pl{Pl}_")
if which == "local":
    sc = torch.randint(0, 50, (B, Pl), generator=g).float() * 0.5 - 3.0
    sc[:, ::7] = -0.0
    nv = torch.tensor(([Pl * cp, 1212, 513 + 512 * 3, 3000] + [Pl * cp] * B)[:B], dtype=torch.int32)
    base_r = (torch.arange(B, dtype=torch.int32) + 1) * 2048 * cp + torch.tensor(([0, 1, 3, 5] * B)[:B], dtype=torch.int32)
    start = (4 * nv - 1 + torch.arange(B, dtype=torch.int32) % 4).to(torch.int32)
    ins = {"sc": sc.numpy(), "base_r": base_r.numpy(), "start": start.numpy()}
    body = (f"from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_local_select_tkg as F\n"
            f"def kern(sc, base_r, start):\n    return F(sc, base_r, start, cp={cp}, debug=1)\n")
else:
    P = cp * Pl
    sc = torch.randint(0, 50, (B, P), generator=g).float() * 0.5 - 3.0
    cands = []
    n_loc = Pl // 512
    for r in range(cp):
        rk = torch.full((B,), r, dtype=torch.int32)
        gidx = dsa.cp_local_pool_index(n_loc, rk, cp)
        loc = sc.gather(1, gidx.long())
        sel = dsa.cp_local_select_ref(loc, 2048 * cp + rk, torch.full((B,), 4 * P - 1, dtype=torch.int32), cp)
        si = sel.clamp(min=0).long()
        cs = torch.where(sel >= 0, loc.gather(1, si), torch.full((B, 512), float("-inf")))
        cj = torch.where(sel >= 0, gidx.gather(1, si).float(), torch.full((B, 512), dsa._CP_BIG))
        cands.append(torch.stack([cs, cj], 1))
    gflat = torch.stack(cands).reshape(-1).contiguous()
    base_r = (4096 * cp + torch.arange(B) % cp).to(torch.int32)
    ins = {"g": gflat.numpy(), "base_r": base_r.numpy()}
    body = (f"from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_merge_select_tkg as F\n"
            f"def kern(g, base_r):\n    return F(g, base_r, cp={cp}, debug=1)\n")
open(os.path.join(art, "kwrap.py"), "w").write(body)
sys.path.insert(0, art)
import kwrap
k = CompileKernel(func=kwrap.kern, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)
t = lambda a, dt: torch.from_numpy(np.frombuffer(np.asarray(a).tobytes(), dtype=dt).reshape(np.asarray(a).shape).copy())
if which == "local":
    sel, pick = t(compiled.birsim_outputs[0], np.int32), t(compiled.birsim_outputs[1], np.float32)
    e_sel, e_pick = dsa.cp_local_select_ref(sc, base_r, start, cp, debug=1)
    ok = bool(torch.equal(sel, e_sel)) and bool(torch.equal(pick, e_pick))
else:
    keep, kall = t(compiled.birsim_outputs[0], np.float32), t(compiled.birsim_outputs[1], np.float32)
    e_keep, e_all = dsa.cp_merge_select_ref(gflat, base_r, cp, debug=1)
    ok = bool(torch.equal(keep, e_keep)) and bool(torch.equal(kall, e_all))
spans = {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    spans[os.path.basename(f).split(".")[1].split("_")[0]] = round((t1 - t0) / 1e3, 2)
print("RESULT", json.dumps(dict(which=which, B=B, Pl=Pl, cp=cp, exact=ok, perf_sim_span_us=spans,
                                neff_bytes=os.path.getsize(opts.output_path))))
"""


def _compile(which, B, Pl, cp, tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), which, str(B), str(Pl), str(cp)], env=env,
                            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.parametrize("which,B,Pl", [("local", 4, 12288), ("local", 4, 4096), ("merge", 4, 4096),
                                         ("local", 8, 32768), ("local", 16, 32768)])
def test_neff_compile_and_birsim(which, B, Pl, tmp_path):
    pytest.importorskip("neuronxcc")
    p = _compile(which, B, Pl, 8, tmp_path)
    out, err = p.communicate(timeout=1800)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, out[-3000:] + err[-3000:]
    r = json.loads(res[0][len("RESULT "):])
    print(json.dumps(r), flush=True)
    assert r["exact"], r


# ------------------------------------------------------------------------------------------------ (e) routing gate


@pytest.mark.parametrize("flag,expect", [("0", 12288), ("1", 32768)])
def test_chunked_route_gate(flag, expect):
    """GLM_CP_SELECT_CHUNKED (read at import): off keeps the 393,216 bucket the largest the kernels serve (the 1M bucket
    on the torch route), on routes Pl <= 32768 to the kernel."""
    code = ("from merlin.serving.glm5_flash.neuron.ops import dsa\n"
            "print(dsa.CP_SELECT_MAX_POOLS, dsa.cp_select_uses_kernel(8, 32768, 8), dsa.cp_select_uses_kernel(16, 12288, 8),"
            " dsa.cp_select_uses_kernel(8, 65536, 8))")
    env = dict(os.environ, GLM_CP_SELECT_CHUNKED=flag)
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-4:] == [str(expect), str(expect == 32768), "True", "False"], out.stdout
