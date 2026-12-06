"""CPU tests (no device) of the round-14 NKI DSA decode front `ops/dsa_front_nki.dsa_front_tkg` and its production path
(`dsa.dsa_forward` at T == 1, front "nki", the default). The kernel runs through the production `dsa._FRONT[2]` call
(`wrap_nki` on the LNC2 grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests run neuronx-cc (NKI ->
BIR -> NEFF for trn2, LNC2) and BIRSim on the compiled program, without executing anything on a device.

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_front_nki.py      (from a /tmp working directory)

(a) synthetic edges (random pk / q / wts, B 2-32, P 512-2304): exact ties straddling the 512-th score at every partition
    / tile position, all-zero and -0.0 scores (q = 0 with negative weights), negative k-th scores, tiny and huge
    magnitudes, rows with 511 / 512 / 513 visible pools, the open pool at every pos % 4, pos 0 and the last position,
    padded rows (slot 0, pos 0), the slots 0 and S - 1: the selection is bitwise `select_pools` on the kernel's own
    scores, the scores are within 1e-6 rel of torch fp32 `scores`, and (idxT, orow, bias) are bitwise
    `decode_kernel_args` of the explicit ascending list of the selection;
(b) real layer-3 shards (TP ranks 0 and 7): `dsa_forward` front "nki" (default) against front "torch" on identical
    inputs, B 1 / 8 / 16 / 32 and every context bucket (C 2048-9216), stale random caches, garbage pk pools, rows at
    every pool phase, a padded row: the NKI selection is exact on its own scores; the selected sets are equal on every
    valid row whose torch scores have no near tie (DSA_FRONT_TIE_GAP; none expected); caches (lat, ik, ig, pk) bitwise
    equal; y rel <= 1.5e-3 (equal selections: the same attention kernel inputs); one JSON row per case in
    logs/dsa/front_nki.jsonl (or $GLM_DSA_FRONT_ROWS);
(c) NEFF compile + BIRSim (+ neuronx-cc perf-sim) of the kernel at B 8 / 16 and C 2048 / 9216 against the torch
    references (the BIRSim outputs: scores within 1e-6 rel, selection exact on its own scores, gather list bitwise), the
    per-call span recorded;
(d) the DMA rule (HANDOFF safeguard), recorded at trace time in the simulator: the only runtime-offset DMAs are the
    scalar-offset HWDGE reads of the 2-D [S, P4 * 128] pk view (two per row: [[NT * 128, 64], [1, NT * 128]], inside one
    slot row, a [1, 1] int32 SBUF offset tile written by a tensor_copy); no runtime-offset write, no compute instruction
    at a runtime offset, no dma_transpose, oob_mode default (error);
(e) activation and composition through the engine's own region body `engine._attn_dsa` (round 13's recorder: a
    one-rank `_rs`, identity `_ag`) at decode B 8 / 16 with the real layer-3 shard: the front kernel runs once per call
    and none of torch `scores`, `select_pools`, `_kth_radix`, `read_ctx`, `compact_pools` or `decode_kernel_args`;
    against
    the torch front through the same body: equal sets, bitwise caches, the reduce-scatter input (fp32 partial) within
    the limit; prefill (T > 1) keeps the torch front.
"""

from __future__ import annotations

import functools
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
from merlin.serving.glm5_flash.neuron.ops import dsa_front_nki as K  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_DSA_FRONT_ROWS", ROOT / "logs/dsa/front_nki.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
NEG = -1.0e30


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_dsa_front_nki", kernel="dsa_front_tkg")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# --------------------------------------------------------------------------------------------- references


def explicit_list(sel):
    """[B, P] bool -> [B, 512] int32: the selected pool ids in ascending order, -1 after the last (`compact_pools`)."""
    out = torch.full((sel.shape[0], dsa.TOPK_POOLS), -1, dtype=torch.int32)
    for b in range(sel.shape[0]):
        nz = torch.nonzero(sel[b]).flatten()[:dsa.TOPK_POOLS]
        out[b, :len(nz)] = nz.to(torch.int32)
    return out


def reference_args(slots, pos, sel, S: int, P4: int):
    """`decode_kernel_args` (idxT, orow, bias) of the explicit list of `sel` (a meta lat: only its shape is used)."""
    B = slots.shape[0]
    lat = torch.empty((S, P4 * dsa.KPOOL, dsa.KV_LORA), dtype=torch.bfloat16, device="meta")
    q_lat = torch.zeros(B, 8, dsa.KV_LORA, dtype=torch.bfloat16)
    _, _, idxT, orow, bias = dsa.decode_kernel_args(q_lat, lat, slots, explicit_list(sel), pos)
    return idxT, orow, bias


def run_front(q, wts, pk, slots, pos, P: int):
    """The production front call on CPU (the simulator) -> (idxT, orow, bias, scores [B, P], sel [B, P] bool)."""
    S = pk.shape[0]
    idxT, orow, bias, sc, sel = dsa._front(q, wts, pk.view(S, -1), slots, pos, P, True)  # the entry by pk's dtype
    return idxT, orow, bias, sc, sel > 0


def check_front(q, wts, pk, slots, pos, P: int, label: str = ""):
    """Run the kernel and check it against the torch references; returns a record."""
    B, S, P4 = q.shape[0], pk.shape[0], pk.shape[1]
    idxT, orow, bias, sc, sel = run_front(q, wts, pk, slots, pos, P)
    pkc = pk[slots.long()][:, :P]
    sc_ref = dsa.scores(q.view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(B, 1, dsa.IDX_HEADS), pkc)[:, 0]
    exact = dsa.select_pools(sc.view(B, 1, P), pos.view(B, 1))[:, 0]
    e_idx, e_orow, e_bias = reference_args(slots, pos, exact, S, P4)
    rowmax = sc_ref.abs().amax(-1)  # per row: tiny and huge magnitudes are judged on their own scale
    drow = (sc - sc_ref).abs().amax(-1)
    rec = dict(case=label, B=B, P=P, scores_rel=_rel(sc, sc_ref),
               scores_max=float(torch.where(rowmax > 0, drow / rowmax.clamp_min(1e-38), drow * 1e30).max()),
               sel_exact=bool(torch.equal(exact, sel)), idx=bool(torch.equal(idxT, e_idx)),
               orow=bool(torch.equal(orow, e_orow)), bias=bool(torch.equal(bias.view(torch.int32),
                                                                           e_bias.view(torch.int32))),
               n_sel=sel.sum(-1).tolist())
    assert rec["sel_exact"] and rec["idx"] and rec["orow"] and rec["bias"], rec
    assert rec["scores_max"] <= 1e-6, rec
    return rec, sc, sel


# --------------------------------------------------------------------------------------------- (a) synthetic edges


DTS = {"f32": torch.float32, "b16": torch.bfloat16}  # plan 6: the fp32 front (control) and the bf16 front


def _inputs(B, S, P4, seed, scale_q=0.3, dt="f32"):
    """Random pk / q / wts; dt "b16": pk and q in bf16 (the plan-6 front's operands), else fp32."""
    g = torch.Generator().manual_seed(seed)
    pk = torch.randn(S, P4, dsa.IDX_DIM, generator=g).to(DTS[dt])
    q = (torch.randn(B, dsa.IDX_HEADS, dsa.IDX_DIM, generator=g) * scale_q).to(DTS[dt])
    wts = torch.randn(B, dsa.IDX_HEADS, generator=g) * 0.2
    return g, pk, q, wts


def _i32(v):
    return torch.tensor(v, dtype=torch.int32)


@pytest.mark.parametrize("dt", ["f32", "b16"])
@pytest.mark.parametrize("B,P", [(2, 512), (8, 2304), (16, 2304), (8, 1664), (32, 2304), (16, 1024), (16, 2176)])
def test_random_rows_every_phase(B, P, dt):
    """Random scores; rows at every pos % 4 (the open pool), pos 0, the last position, 511 / 512 / 513 visible pools,
    padded rows, slots 0 and S - 1."""
    S, P4 = 17, 2304
    g, pk, q, wts = _inputs(B, S, P4, 100 + B + P, dt=dt)
    C = 4 * P
    pos = [0, C - 1, 2043, 2047, 2051, 3, 2, C - 2][:B]
    while len(pos) < B:
        pos.append(int(torch.randint(0, C, (1,), generator=g)))
    slots = [S - 1, 0] + [1 + b % (S - 1) for b in range(2, B)]
    rec, _, _ = check_front(q, wts, pk, _i32(slots), _i32(pos), P, f"random_B{B}_P{P}_{dt}")
    _record(dict(rec, kind="synthetic", dt=dt))


def _designed_ties(pk, q, wts, slot, pos, P, copies, spread):
    """Copy the pooled key at score rank 509 over `copies` low-ranked pools chosen `spread`-apart (every partition /
    tile position), so equal scores straddle the 512-th (exact ties: identical pk rows give identical scores)."""
    nvis = (pos + 1) // dsa.KPOOL
    sc = dsa.scores(q.view(1, 1, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(1, 1, dsa.IDX_HEADS),
                    pk[slot:slot + 1, :P])[0, 0]
    order = torch.argsort(sc[:nvis], descending=True, stable=True)
    src = int(order[508])
    low = order[nvis // 2:].tolist()
    dst = low[::spread][:copies]
    pk[slot, dst] = pk[slot, src].clone()
    return src, dst


@pytest.mark.parametrize("dt", ["f32", "b16"])
@pytest.mark.parametrize("spread", [1, 17, 128])
def test_exact_ties_straddle_the_boundary(spread, dt):
    """Exact ties at the 512-th score spread over partitions and tiles: the lowest-index ties are kept (the exact
    prefix counts: inclusive scan along t, strictly triangular ones matmul across partitions)."""
    B, S, P4, P = 8, 9, 2304, 2304
    g, pk, q, wts = _inputs(B, S, P4, 7 + spread, dt=dt)
    pos = [9215, 8000, 6001, 4099, 9214, 2051, 3000, 0]
    slots = list(range(1, B)) + [0]
    for b in range(B - 1):
        if (pos[b] + 1) // 4 > 600:
            _designed_ties(pk, q[b], wts[b], slots[b], pos[b], P, 12, spread)
    rec, sc, sel = check_front(q, wts, pk, _i32(slots), _i32(pos), P, f"ties_spread{spread}_{dt}")
    kth = torch.sort(sc[0, :(pos[0] + 1) // 4], descending=True).values[511]
    n_eq = int((sc[0, :(pos[0] + 1) // 4] == kth).sum())
    assert n_eq >= 2, n_eq  # the ties really sit at the boundary
    _record(dict(rec, kind="ties", spread=spread, ties_at_kth=n_eq))


@pytest.mark.parametrize("dt", ["f32", "b16"])
def test_zero_and_negative_zero_scores(dt):
    """q = 0 rows: every score is +-0 (negative weights make the head terms -0.0); one row of mixed zero signs; the
    selection keeps the first 512 visible pools (ties to the lower index), as `select_pools` after -0.0 -> +0.0."""
    B, S, P4, P = 8, 9, 2304, 2304
    g, pk, q, wts = _inputs(B, S, P4, 31, dt=dt)
    q[0] = 0.0
    wts[0] = -wts[0].abs() - 0.01  # every head term -0.0: the score is -0.0
    q[1] = 0.0
    wts[1, ::2] = -wts[1, ::2].abs()  # mixed signs: +0.0
    q[2, :, :] *= 1e-20  # tiny magnitudes
    q[3, :, :] *= 1e15  # huge magnitudes
    wts[4] = -wts[4].abs()  # every score <= 0: the k-th is negative
    pos = [9215, 6000, 8191, 7000, 9000, 2051, 5000, 0]
    slots = list(range(1, B)) + [0]
    rec, sc, sel = check_front(q, wts, pk, _i32(slots), _i32(pos), P, f"zeros_signs_magnitudes_{dt}")
    assert bool((sc[0] == 0).all()) and bool((sc[1] == 0).all())  # every score +-0
    assert torch.equal(sel[0], torch.arange(P) < 512) and torch.equal(sel[1], torch.arange(P) < 512)  # the first 512
    assert bool((sc[4, :(pos[4] + 1) // 4] <= 0).all())  # a negative k-th score
    _record(dict(rec, kind="zeros", negative_zero_scores=int(torch.signbit(sc[0]).sum())))


@pytest.mark.parametrize("dt", ["f32", "b16"])
def test_large_batches_rotate_buffers_and_nonzero_rounds(dt):
    """B 32 (16 rows per program): two nonzero_with_count rounds and rotating pk buffers."""
    B, S, P4, P = 32, 33, 2304, 2304
    g, pk, q, wts = _inputs(B, S, P4, 77, dt=dt)
    pos = [int(torch.randint(2052, 4 * P, (1,), generator=g)) for _ in range(B)]
    pos[5], pos[20] = 3, 2047
    slots = [1 + b for b in range(B)]
    rec, _, _ = check_front(q, wts, pk, _i32(slots), _i32(pos), P, f"B32_{dt}")
    _record(dict(rec, kind="synthetic"))


def test_radix_passes_cover_the_key():
    for bits in (1, 2, 3, 4, 5):
        p = K.radix_passes(bits)
        assert sum(m for m, _ in p) == 31 and p[-1][1] == 0 and all(1 <= m <= bits for m, _ in p)
    assert K.radix_bits(4) == 3 and K.radix_bits(8) == 2 and K.radix_bits(16) == 2


# --------------------------------------------------------------------------------------------- (b) real weights


@pytest.fixture(scope="module", params=[0, 7])
def shard(request):
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return request.param, dsa.shard_dsa(Checkpoint(MODEL_DIR), 3, request.param, 8)


def _x(n, seed):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, dsa.HIDDEN, generator=g)
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)


def _positions(B: int, C: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    if B == 1:
        return [C - 1 - (C // 1024) % 4]
    base = [(C // 1024) % 4, 3, C - 1, 2047 if C > 2048 else 1203, 2051 if C > 2052 else 1501]
    pos = base[:B]
    while len(pos) < B:
        p = int(torch.randint(4, C - 4, (1,), generator=g))
        pos.append(p - p % 4 + len(pos) % 4)
    return pos


def _forward_both(w, B, C, seed, S=None):
    S = S or B + 2
    Cmax = 9216
    g = torch.Generator().manual_seed(seed)
    cache = dsa.new_cache(S, Cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        cache[k] = (torch.randn(cache[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    cache["pk"] = torch.randn(cache["pk"].shape, generator=g) * 50.0
    pos = _positions(B, C, seed)
    slots = list(range(1, B + 1))
    nv = [1] * B
    if B >= 8:
        nv[-1], slots[-1], pos[-1] = 0, 0, 0
    for s, p in zip(slots, pos):
        nc = p // dsa.KPOOL
        if nc and s:
            cache["pk"][s, :nc] = dsa.pool_keys(cache["ik"][s:s + 1, :nc * 4], cache["ig"][s:s + 1, :nc * 4],
                                                w["idx_ape"])[0]
    x = _x(B, seed).view(B, 1, dsa.HIDDEN)
    outs, seen = {}, []
    real = dsa._FRONT[dsa.DECODE_PROGS]

    def record(*a, **kw):  # the production call's inputs and outputs, for the direct gather-list check
        res = real(*a, **kw)
        seen.append((a, res))
        return res

    prev = dsa.use_front_kernel(record)
    try:
        for front in ("nki", "torch"):
            cc = {k: v.clone() for k, v in cache.items()}
            o = dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], _i32(slots), _i32(pos), _i32(nv), C, debug=True,
                                pk=cc["pk"], front=front)
            outs[front] = (o, cc)
    finally:
        dsa.use_front_kernel(prev)
    assert len(seen) == 1  # one front call (B <= 32), from the NKI front only
    (q, wts, pk_rows, sl, ps), (idxT, orow, bias, sc, sel) = seen[0]
    assert q.dtype == wts.dtype == torch.float32 and pk_rows.data_ptr() == outs["nki"][1]["pk"].data_ptr()
    e_idx, e_orow, e_bias = reference_args(sl, ps, sel > 0, pk_rows.shape[0], pk_rows.shape[1] // dsa.IDX_DIM)
    assert torch.equal(idxT, e_idx) and torch.equal(orow, e_orow)  # the gather list: bitwise
    assert torch.equal(bias.view(torch.int32), e_bias.view(torch.int32))
    return outs, _i32(pos), _i32(nv)


@pytest.mark.parametrize("B", [1, 8, 16, 32])
@pytest.mark.parametrize("C", [2048, 4096, 6144, 6656, 7168, 7680, 8192, 8704, 9216])
def test_real_weights_nki_front_vs_torch_front(shard, B, C):
    rank, w = shard
    if B == 32 and C not in (2048, 9216):
        pytest.skip("B 32: the smallest and largest buckets")
    outs, start, n_valid = _forward_both(w, B, C, 1000 * B + C)
    (a, ca), (t, ct) = outs["nki"], outs["torch"]
    valid = n_valid > 0
    sa, st = a["poolsel"][:, 0], t["poolsel"][:, 0]
    exact = dsa.select_pools(a["scores"], start.view(-1, 1))[:, 0]
    assert torch.equal(exact[valid], sa[valid])  # exact on its own scores
    gaps = [selftest.near_tie_gap(t["scores"][b:b + 1, 0], start[b:b + 1], n_valid[b:b + 1]) for b in range(B)]
    clear = valid & torch.tensor([gp >= selftest.DSA_FRONT_TIE_GAP for gp in gaps])
    assert torch.equal(sa[clear], st[clear]), [b for b in range(B) if not torch.equal(sa[b], st[b])]
    for k in ca:
        assert selftest.bits_equal(ca[k], ct[k]), k  # the shared torch prefix: caches bitwise equal
    assert bool(a["y"].isfinite().all())
    vis = (torch.arange(C // 4)[None, :] < ((start + 1) // 4)[:, None]) & valid[:, None]
    dsc = float((a["scores"][:, 0] - t["scores"][:, 0])[vis].abs().max() / t["scores"][:, 0][vis].abs().max())
    e_y = _rel(a["y"].float()[valid], t["y"].float()[valid])
    rows_equal = bool(torch.equal(sa[valid], st[valid]))
    _record(dict(kind="real_weights", rank=rank, B=B, C=C, max_dscore=dsc, y_rel=e_y, sets_equal=rows_equal,
                 near_tie_rows=int((valid & ~clear).sum()), n_sel=sa.sum(-1).tolist()))
    assert dsc <= 1e-6, dsc
    assert e_y <= selftest.DSA_FRONT_Y_LIMIT and (not rows_equal or e_y == 0.0), e_y


# --------------------------------------------------------------------------------------------- (c) compile + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests.test_dsa_front_nki import reference_args
B, P, dt = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
S, P4 = 17, 2304
g = torch.Generator().manual_seed(7 * B + P)
tdt = torch.bfloat16 if dt == "b16" else torch.float32
pk = torch.randn(S, P4, 128, generator=g).to(tdt)
q = (torch.randn(B, 32, 128, generator=g) * 0.3).to(tdt)
wts = torch.randn(B, 32, generator=g) * 0.2
C = 4 * P
pos = [0, 3, min(2045, C - 1), min(2047, C - 1), min(2051, C - 1), C - 1]
pos += [int(torch.randint(min(2052, C - 2), C, (1,), generator=g)) for _ in range(B)]
pos = torch.tensor(pos[:B - 1] + [0], dtype=torch.int32)
slots = torch.tensor([1 + b % (S - 1) for b in range(B - 1)] + [0], dtype=torch.int32)
art = tempfile.mkdtemp(prefix=f"front_B{B}_P{P}_{dt}_")
kname = "dsa_front_tkg_b16" if dt == "b16" else "dsa_front_tkg"
open(os.path.join(art, "front_wrap.py"), "w").write(
    f"from merlin.serving.glm5_flash.neuron.ops.dsa_front_nki import {kname} as F\n"
    f"def front(q, wts, pk_rows, slots, pos):\n    return F(q, wts, pk_rows, slots, pos, n_pools={P}, debug=1)\n")
sys.path.insert(0, art)
import front_wrap
def npy(x):
    if x.dtype == torch.bfloat16:
        import ml_dtypes
        return x.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return x.numpy()
ins = {"q": npy(q), "wts": wts.numpy(), "pk_rows": npy(pk.view(S, -1)), "slots": slots.numpy(),
       "pos": pos.numpy()}
k = CompileKernel(func=front_wrap.front, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
assert os.path.getsize(opts.output_path) > 0
t = lambda a, dt: torch.from_numpy(np.frombuffer(np.asarray(a).tobytes(), dtype=dt).reshape(np.asarray(a).shape).copy())
idxT, orow, bias = t(compiled.birsim_outputs[0], np.int32), t(compiled.birsim_outputs[1], np.int32), \
    t(compiled.birsim_outputs[2], np.int32)
sc, sel = t(compiled.birsim_outputs[3], np.float32), t(compiled.birsim_outputs[4], np.float32) > 0
sc_ref = dsa.scores(q.view(B, 1, 32, 128), wts.view(B, 1, 32), pk[slots.long()][:, :P])[:, 0]
exact = dsa.select_pools(sc.view(B, 1, P), pos.view(B, 1))[:, 0]
e_idx, e_orow, e_bias = reference_args(slots, pos, exact, S, P4)
spans, engines = {}, {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    core = os.path.basename(f).split(".")[1].split("_")[0]
    spans[core] = round((t1 - t0) / 1e3, 2)
    engines[core] = {n: dict(n=len(l), busy_us=round(sum(e["duration_ns"] for e in l) / 1e3, 2)) for n, l in ev.items()}
print("RESULT", json.dumps(dict(
    B=B, P=P, dt=dt, scores_max=float((sc - sc_ref).abs().max() / sc_ref.abs().max()), sel_exact=bool(torch.equal(exact, sel)),
    idx=bool(torch.equal(idxT, e_idx)), orow=bool(torch.equal(orow, e_orow)),
    bias=bool(torch.equal(bias, e_bias.view(torch.int32))), neff_bytes=os.path.getsize(opts.output_path),
    perf_sim_span_us=spans, engines=engines.get("nc00"))))
"""


def _compile(B, P, tmp_path, dt="f32"):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(B), str(P), dt], env=env, cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(proc):
    out, err = proc.communicate(timeout=1500)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("dt", ["f32", "b16"])
@pytest.mark.parametrize("B", [8, 16])
def test_neff_compile_and_birsim(B, dt, tmp_path):
    """The kernel compiled by neuronx-cc and run by BIRSim at C 2048 (P 512, the static path) and C 9216 (P 2304), in
    parallel, against the torch references; the perf-sim per-call span is recorded (handoff guidance, not a gate:
    ~70 us at B 8, ~130 us at B 16 at C 9216)."""
    pytest.importorskip("neuronxcc")
    procs = {P: _compile(B, P, tmp_path, dt) for P in (512, 2304)}
    for P, p in procs.items():
        r = _result(p)
        span = max(r["perf_sim_span_us"].values())
        _record(dict(kind="neff_birsim", B=B, P=P, dt=dt, scores_max=r["scores_max"], sel_exact=r["sel_exact"], idx=r["idx"],
                     orow=r["orow"], bias=r["bias"], perf_sim_span_us=span, engines=r["engines"],
                     neff_bytes=r["neff_bytes"]))
        assert r["sel_exact"] and r["idx"] and r["orow"] and r["bias"], r
        assert r["scores_max"] <= 1e-6, r
        assert span <= (200.0 if B == 8 else 300.0), span  # a generous bound: the guidance is ~70 / ~130 us


# --------------------------------------------------------------------------------------------- (d) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


@pytest.mark.parametrize("dt", ["f32", "b16"])
@pytest.mark.parametrize("B,P", [(8, 2304), (16, 2304), (32, 1024)])
def test_runtime_offset_dmas_follow_the_device_proven_forms(B, P, dt):
    import nki.isa as nisa

    S, P4 = 17, 2304
    NT = P // 128
    g, pk, q, wts = _inputs(B, S, P4, 300 + B, dt=dt)
    pos = _i32([int(torch.randint(0, 4 * P, (1,), generator=g)) for _ in range(B)])
    slots = _i32([b % S for b in range(B)])
    dmas, bad, transposes = [], [], []
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "tensor_reduce", "scalar_tensor_tensor", "tensor_tensor_scan", "nonzero_with_count", "iota",
             "affine_select")
    real = {"dma_copy": K.nisa.dma_copy, "dma_transpose": K.nisa.dma_transpose}
    for nm in names:
        real[nm] = getattr(K.nisa, nm)

    def spy_dma(dst, src, *a, **kw):
        dmas.append(dict(dst=dst, src=src, dge=kw.get("dge_mode"), engine=kw.get("engine"), oob=kw.get("oob_mode"),
                         so=getattr(src, "_scalar_offset", None), vo=getattr(src, "_vector_offset", None)))
        return real["dma_copy"](dst, src, *a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(_dynamic(v) for v in list(a) + list(kw.values())):
                bad.append(name)
            return real[name](*a, **kw)
        return spy

    try:
        nisa.dma_copy = spy_dma
        nisa.dma_transpose = lambda *a, **kw: transposes.append(1) or real["dma_transpose"](*a, **kw)
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        idxT, orow, bias, sc, sel = run_front(q, wts, pk, slots, pos, P)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    exact = dsa.select_pools(sc.view(B, 1, P), pos.view(B, 1))[:, 0]
    assert torch.equal(exact, sel) and not bad and not transposes, (bad, transposes)
    dyn = [d for d in dmas if _dynamic(d["src"]) or _dynamic(d["dst"])]
    assert len(dyn) == 2 * B and all(d["vo"] is None for d in dyn)  # two halves per row, both programs
    for d in dyn:
        src, dst = d["src"], d["dst"]
        assert not _dynamic(dst) and _buf(dst) == "sbuf", "runtime offsets only on the HBM source"
        assert _buf(src) in HBM and tuple(src._storage_shape) == (S, P4 * 128), (_buf(src), src._storage_shape)
        assert src._indirect_dim == 0 and src._indirect_stride == P4 * 128, (src._indirect_dim, src._indirect_stride)
        pat = [list(p) for p in src.get_pattern()]
        assert pat == [[NT * 128, 64], [1, NT * 128]], pat  # contiguous per partition, partition step non-zero
        last = src.offset + (pat[0][1] - 1) * pat[0][0] + (pat[1][1] - 1) * pat[1][0]
        assert 0 <= src.offset and last < P4 * 128, (src.offset, pat)  # inside one slot row
        assert d["oob"] is None  # the default: oob_mode error
        off = d["so"]
        assert _buf(off) == "sbuf" and "int32" in str(off.dtype) and tuple(off.shape) == (1, 1), off
        assert d["dge"] == nisa.dge_mode.hwdge and d["engine"] in (nisa.engine.sync, nisa.engine.scalar)
    static = [d for d in dmas if not (_dynamic(d["src"]) or _dynamic(d["dst"]))]
    assert all(d["vo"] is None and d["so"] is None for d in static)
    _record(dict(kind="dma_rule_trace", B=B, P=P, dt=dt, pk_reads=len(dyn), static=len(static), ok=True))


# --------------------------------------------------------------------------------------------- (e) the engine body


@pytest.fixture(scope="module")
def body():
    """The engine module with a recording `_rs` / identity `_ag` (round 13's recorder) and layer 3's real shards (tp 8
    rank 0)."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    import merlin.serving.glm5_flash.neuron.engine.engine as E
    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    w = {"hc": mhc.shard_hc(ck, 3), "attn": dsa.shard_dsa(ck, 3, 0, 8)}
    return E, cfg, w


def _streams(N, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return s.to(torch.bfloat16)


@pytest.mark.parametrize("B", [8, 16])
def test_engine_body_activation_and_composition(body, monkeypatch, B):
    """`engine._attn_dsa` at decode (T == 1): the front kernel runs once per call and none of the torch front ops;
    against the torch front through the same body: equal pool sets (the same gather list: the reduce-scatter input is
    bitwise equal), bitwise caches; prefill (T > 1) keeps the torch front."""
    E, cfg, w = body
    rs = []
    monkeypatch.setattr(E, "_rs", lambda x, scope: rs.append(x.clone()) or x)
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    calls = []
    real_front = dsa._FRONT

    class Count:
        def __getitem__(self, grid):
            def run(*a, **kw):
                calls.append(("front", grid, kw.get("n_pools"), a[0].shape[0]))
                return real_front[grid](*a, **kw)
            return run

    monkeypatch.setattr(dsa, "_FRONT", Count())
    torch_ops = []
    for name in ("scores", "select_pools", "_kth_radix", "read_ctx", "compact_pools", "decode_kernel_args"):
        fn = getattr(dsa, name)
        monkeypatch.setattr(dsa, name, functools.partial(lambda f, n, *a, **kw: torch_ops.append(n) or f(*a, **kw),
                                                         fn, name))
    S, Cb = B + 2, 9216
    g = torch.Generator().manual_seed(B)
    c = dsa.new_cache(S, Cb, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    c["pk"] = torch.randn(c["pk"].shape, generator=g) * 50.0
    pos = [int(torch.randint(2100, Cb - 8, (1,), generator=g)) for _ in range(B - 1)] + [0]
    pos[1] = 4099
    for b in range(B - 1):
        nc = pos[b] // 4
        c["pk"][b + 1, :nc] = dsa.pool_keys(c["ik"][b + 1:b + 2, :nc * 4], c["ig"][b + 1:b + 2, :nc * 4],
                                            w["attn"]["idx_ape"])[0]
    slots, start, nv = _i32(list(range(1, B)) + [0]), _i32(pos), _i32([1] * (B - 1) + [0])
    streams = _streams(B, 40 + B)
    eps, mix = cfg.rms_norm_eps, "bf16"
    cn = {k: v.clone() for k, v in c.items()}
    out_n = E._attn_dsa(streams, w, cn["lat"], cn["ik"], cn["ig"], cn["pk"], slots, start, nv, B, 1, Cb, mix, eps)
    assert calls == [("front", 2, Cb // 4, B)] and torch_ops == [], (calls, torch_ops)
    part_n = rs.pop()
    real_forward = dsa.dsa_forward
    monkeypatch.setattr(dsa, "dsa_forward", functools.partial(real_forward, front="torch"))
    ct = {k: v.clone() for k, v in c.items()}
    out_t = E._attn_dsa(streams, w, ct["lat"], ct["ik"], ct["ig"], ct["pk"], slots, start, nv, B, 1, Cb, mix, eps)
    part_t = rs.pop()
    assert len(calls) == 1 and {"scores", "select_pools", "compact_pools", "decode_kernel_args"} <= set(torch_ops)
    for k in c:
        assert selftest.bits_equal(cn[k], ct[k]), k
    assert part_n.dtype == part_t.dtype == torch.float32 and part_n.shape == (B, 4096)
    e = _rel(part_n[:B - 1], part_t[:B - 1])
    # round 17: the attention body returns (its fp32 reduce-scatter sum, its mHC coefficients); the attention block's
    # hc_post runs fused with the FFN block's hc_pre in `engine._ffn` (tests/test_round17_static.py)
    assert e <= selftest.DSA_FRONT_Y_LIMIT and out_n[0].dtype == out_t[0].dtype == torch.float32
    assert out_n[0] is part_n or torch.equal(out_n[0], part_n)
    assert torch.equal(part_n, part_t), e  # equal selections: the same attention kernel inputs, the same partial
    # prefill keeps the torch front
    monkeypatch.setattr(dsa, "dsa_forward", real_forward)
    calls.clear(), torch_ops.clear()
    E._attn_dsa(_streams(64, 7), w, cn["lat"], cn["ik"], cn["ig"], cn["pk"], _i32([1]), _i32([0]), _i32([64]), 1, 64,
                2048, mix, eps)
    assert calls == [] and "scores" in torch_ops and "select_pools" in torch_ops
    _record(dict(kind="engine_body", B=B, partial_rel=e, front_calls=1, ok=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
