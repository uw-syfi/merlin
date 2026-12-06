"""CPU tests (no device): the FP8 prefill routed-expert kernel `ops/moe_fp8_prefill_nki.moe_fp8_prefill` (round 15's
kernel with a sliced 32 KiB panel, round 16) and its torch path `moe.prefill_tiles` / `moe.routed_fp8_prefill` /
`moe.ffn_fp8_prefill` / `moe.ffn_auto`. The kernels run through the production `moe._PREFILL[...][2]` calls
(`wrap_nki(nki.jit(...))` on the LNC2 grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests run
neuronx-cc (NKI -> BIR -> NEFF for trn2, LNC2), BIRSim on the compiled program and neuronx-cc's perf-sim, without
executing anything on a device. Run with a working directory under /tmp (neuronx-cc and the simulator write next to it):

    cd /tmp && TMPDIR=/tmp GLM_MOE_FP8_PREFILL_ROWS=/tmp/fp8_prefill.jsonl \
        python3 -m pytest -q -p no:cacheprovider /workspace/glmflash/neuron/tests/test_moe_fp8_prefill.py

(m) the mapping: `prefill_tiles` (nkilib find_nonzero_indices + indexed_flatten under the simulator) bitwise equal to a
    plain-Python construction (expert-contiguous 128-row tiles, ascending rows, -1 pads, one all -1 sentinel tile per
    slot, -1 after the last slot; active / tiles / first tile per slot), M in {1, 100, 1025, 2048, 4096, 8192, 16384}
    x routings {none, partial, all9, hot, full (every expert from every row: 8 of the 9 per row), random}
(a) the kernel under the simulator against the compiled torch routed-expert math (FP8 block-scaled weights bf16(fp8 x s),
    fp32 GEMM outputs, SwiGLU in fp32 x the routing weight with one bf16 rounding of h, fp32 down projection, fp32 sum
    onto the shared partial): rel err <= 1e-4, every unrouted row bitwise the shared partial; production shapes at M
    small / prefill-like / not a multiple of 128 x every routing class, and small shapes over a wider M sweep (M 1, 127,
    129, 1025: round 15's pad / plane edge cases)
(k) determinism: bitwise identical outputs on a repeat and for rows whose routing is unchanged while other rows' routing
    (and so the tile composition) changes
(e) the DMA forms and the stream-once mechanism, recorded at trace time in the simulator: every runtime-offset DMA is an
    HWDGE scalar-offset read of a `tok` row by a [1, 1] int32 SBUF counter or one of nkilib's vector-offset gathers /
    scatters (SWDGE, oob skip, a [128, 1] int32 offset tile); weights stream by static DMAs: each active expert's FP8
    bytes exactly once per call (every byte address of an active expert read exactly once over both LNC programs and
    all slices, 12.58 MB per program, 25.2 MB per expert at H 4096, I 2048; inactive experts nothing), every 128x128
    block dequantized once per program and call into the SBUF panel; no compute instruction at a runtime offset
(b) round 16's SBUF budget: the kernel's SBUF allocations (recorded at trace time in the simulator) are all made before
    its loops, equal `moe_fp8_prefill_nki.sbuf_plan`, sum to <= 96 KiB per partition (SBUF_BUDGET; ~72 KiB at the
    production shapes) and do not depend on M
(t) "rows are parameters": the kernel traces (NKI -> NIR) at every M the engine can route to it (1025, 2048, 4096, 8192,
    16384) and at odd M, and the torch wrapper runs at those M under the simulator
(d) NEFF compile + BIRSim against the reference at M 1025 / 4096 / 16384 (a critical-rank-like routing at the served
    M), neuronx-cc's perf-sim per-loop-body engine table and the per-call model (sum of trips x body span), the loop
    bodies' matmul counts; the compile time is recorded (`GLM_WARMUP_STALL_S` is 1200 s)
(c) dispatch: `ffn_auto` sends every MoE layer call with AUTO_DENSE_MAX_M < M <= 16384 (sampled M 1025 .. 16384) to
    `ffn_fp8_prefill` -> `routed_fp8_prefill` -> the NKI kernel, with no `dequant_blk` of w_gu / w_dn (only the shared
    shard is dequantized in-graph) and never `cte_hybrid`
(g) the prefill FFN (`ffn_auto` at M 1025 / 4096 / 16384) traces as ONE dynamo graph with fullgraph=True, as
    `runtime.compile` compiles every region (the three NKI calls stood in by pure-torch functions on CPU)
(s) static: no `vllm_neuron` import anywhere in `glmflash`
The production regions themselves (the FFN partial and the self-test region at M 4096 / 16384, the prefill layer
bodies) compile device-free in `scripts/region_compile_gate.py` (tests/test_round16_static.py runs a smoke case).
One JSON row per case is appended to logs/moe/fp8_prefill.jsonl (or $GLM_MOE_FP8_PREFILL_ROWS).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_MOE_FP8_PREFILL_ROWS", ROOT / "logs/moe/fp8_prefill.jsonl"))
EL, H, I = 9, 4096, 2048
ROUTINGS = ("none", "partial", "all9", "hot", "full", "random")
# a critical-rank-like routing (Tick 15b: layer 3 at M 16384, 5889 local rows over 9 experts, the hottest 1850)
CRIT_ROWS = (1850, 900, 700, 600, 500, 450, 400, 300, 189)


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_moe_fp8_prefill", kernel="moe_fp8_prefill")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# --------------------------------------------------------------------------------------------- inputs / references


def routing(M: int, kind: str, seed: int = 0, el: int = EL) -> torch.Tensor:
    """[M, el] fp32 affinities (0 = unselected, weights in [0.1, 1.1)): none; partial (5 experts); all9 (every expert
    from >= 1 row); hot (expert 4 from every row + 3 others); full (every row routed to 8 of the 9 local experts: every
    expert from (almost) every row, the most a top-8 router can put on one rank); random (1..8 local experts per row);
    crit (CRIT_ROWS scaled to M)."""
    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, el)
    if kind == "none":
        return aff
    if kind == "full":
        for t in range(M):
            cols = torch.randperm(el, generator=g)[:min(8, el)]
            aff[t, cols] = torch.rand(len(cols), generator=g) + 0.1
        return aff
    if kind == "random":
        for t in range(M):
            k = int(torch.randint(1, min(8, el) + 1, (1,), generator=g))
            cols = torch.randperm(el, generator=g)[:k]
            aff[t, cols] = torch.rand(k, generator=g) + 0.1
        return aff
    if kind == "crit":
        for e, n in enumerate(CRIT_ROWS[:el]):
            n = max(1, min(M, n * M // 16384))
            rows = torch.randperm(M, generator=g)[:n]
            aff[rows, e] = torch.rand(n, generator=g) + 0.1
        return aff
    active = {"partial": [1, 3, 5, 7, 8], "all9": list(range(el)), "hot": [0, 4, 6, 8]}[kind]
    for e in active:
        rows = torch.rand(M, generator=g) < 0.3
        rows[(3 * e) % M] = True
        if kind == "hot" and e == 4:
            rows[:] = True
        aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


def synthetic_weights(h: int = H, i: int = I, el: int = EL, seed: int = 0) -> dict:
    """FP8 experts in the shard layout (w_gu [E_L, H, 2I], w_dn [E_L, I, H], Trainium e4m3 range |w| <= 224) with
    positive fp32 128x128 block scales."""
    g = torch.Generator().manual_seed(seed)
    kb, ib = h // 128, i // 128
    wgu = (torch.randn(el, h, 2 * i, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn)
    wdn = (torch.randn(el, i, h, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn)
    sgu = torch.rand(el, kb, 2 * ib, generator=g) * 1e-3 + 1e-4
    sdn = torch.rand(el, ib, h // 128, generator=g) * 1e-3 + 1e-4
    return dict(w_gu=wgu, w_gu_s=sgu, w_dn=wdn, w_dn_s=sdn)


def inputs(M: int, h: int = H, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, h, generator=g).to(torch.bfloat16)
    sh = torch.randn(M, h, generator=g) * 0.01
    return x, sh


def routed_ref(x, aff, w, sh):
    """The compiled torch routed-expert math (Tick 10's rule: the GEMM outputs stay fp32), in fp32 on CPU: per local
    expert, gu = x @ bf16(fp8 x s) (exact products, fp32 sums), h = bf16(silu(min(g, 10)) * clamp(u, -10, 10) * aff),
    y = h @ bf16(fp8 x s); out = sh + sum over the experts of y (rows routed to the expert only)."""
    y = sh.clone().float()
    for e in range(w["w_gu"].shape[0]):
        rows = torch.nonzero(aff[:, e] != 0).view(-1)
        if len(rows) == 0:
            continue
        gu = moe.dequant_blk(w["w_gu"][e], w["w_gu_s"][e], torch.bfloat16).float()
        dn = moe.dequant_blk(w["w_dn"][e], w["w_dn_s"][e], torch.bfloat16).float()
        h = moe.swiglu(x[rows].float() @ gu) * aff[rows, e:e + 1]
        y[rows] += h.to(torch.bfloat16).float() @ dn
    return y


def tiles_reference(aff):
    """`prefill_tiles` built with plain Python (the specification)."""
    M, el = aff.shape
    NTr = moe.prefill_tile_capacity(M, el)
    tok = torch.full((NTr, 128), -1, dtype=torch.int32)
    trips = torch.zeros(3 * el, dtype=torch.int32)
    t = 0
    for e in range(el):
        rows = torch.nonzero(aff[:, e] != 0).view(-1)
        nt = -(-len(rows) // 128)
        trips[e], trips[el + e], trips[2 * el + e] = int(len(rows) > 0), nt, t
        tok[t:t + nt].view(-1)[:len(rows)] = rows.to(torch.int32)
        t += nt + 1  # + the slot's sentinel tile
    assert t <= NTr
    return tok, trips.view(3 * el, 1)


def _check_out(out, ref, sh, aff, tol=1e-4):
    assert out.dtype == torch.float32 and out.shape == ref.shape and bool(out.isfinite().all())
    n_routed = int((aff != 0).any(1).sum())
    err = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
    unrouted = (aff == 0).all(1)
    assert torch.equal(out[unrouted], sh[unrouted]), "unrouted rows must be the shared partial, bit for bit"
    if n_routed:
        dr = (ref - sh)[~unrouted]
        err_r = float((out - ref)[~unrouted].norm() / dr.norm().clamp_min(1e-30))
        assert err_r <= tol, err_r
    return err


# --------------------------------------------------------------------------------------------- (m) mapping

MAP_CASES = [(M, kind) for M in (1, 100, 1025, 2048, 4096) for kind in ROUTINGS] + \
            [(8192, "random"), (8192, "hot"), (16384, "full"), (16384, "crit"), (16384, "none")]


@pytest.mark.parametrize("M,kind", MAP_CASES)
def test_prefill_tiles_match_reference(M, kind):
    aff = routing(M, kind, seed=M + len(kind))
    tok, trips = moe.prefill_tiles(aff)
    rtok, rtrips = tiles_reference(aff)
    assert tok.dtype == torch.int32 and trips.dtype == torch.int32
    assert tok.shape == rtok.shape and trips.shape == rtrips.shape, (tok.shape, rtok.shape)
    assert torch.equal(trips, rtrips), (trips.view(-1).tolist(), rtrips.view(-1).tolist())
    assert torch.equal(tok, rtok)
    t = trips.view(-1)
    for e in range(EL):  # every slot's sentinel tile is all -1, and so is everything after the last slot
        assert bool((tok[int(t[2 * EL + e]) + int(t[EL + e])] == -1).all())
    end = int(t[3 * EL - 1]) + int(t[2 * EL - 1]) + 1
    assert bool((tok[end:] == -1).all())
    assert int((tok >= 0).sum()) == int((aff != 0).sum())  # every assignment once
    _record(dict(kind="prefill_tiles", M=M, routing=kind, tiles=int(t[EL:2 * EL].sum()), capacity=tok.shape[0],
                 bitwise_equal=True, ok=True))


def test_tile_capacity_holds_every_routing():
    """The capacity holds every affinity matrix: every slot routed from every row (more than a top-8 router can do)."""
    for M in (1, 7, 128, 129, 1025, 4096, 16384):
        cap = moe.prefill_tile_capacity(M, EL)
        assert EL * -(-M // 128) + EL <= cap, (M, cap)
    for M in (1, 129, 300):
        aff = torch.rand(M, EL) + 0.1  # all 9 local experts on every row
        tok, trips = moe.prefill_tiles(aff)
        rtok, rtrips = tiles_reference(aff)
        assert torch.equal(tok, rtok) and torch.equal(trips, rtrips)


# --------------------------------------------------------------------------------------------- (a) kernel


SIM_CASES = [(64, "all9"), (300, "hot"), (1025, "partial"), (1100, "full"), (2048, "all9"), (2048, "none"),
             (4096, "crit"), (1500, "random")]


@pytest.mark.parametrize("M,kind", SIM_CASES)
def test_kernel_matches_the_compiled_torch_math(M, kind):
    w = synthetic_weights(seed=M)
    x, sh = inputs(M, seed=M + 1)
    aff = routing(M, kind, seed=3 * M)
    t0 = time.time()
    out = moe.routed_fp8_prefill(x, aff, w, sh.clone())  # plan 4: the in-place kernel consumes sh
    secs = time.time() - t0
    err = _check_out(out, routed_ref(x, aff, w, sh), sh, aff)
    tok, trips = moe.prefill_tiles(aff)
    _record(dict(kind="sim", M=M, routing=kind, rel_err=err, tiles=int(trips[EL:2 * EL].sum()),
                 active=int(trips[:EL].sum()), sim_s=round(secs, 1), ok=True))


@pytest.mark.parametrize("M", [1, 127, 128, 129, 255, 640, 1025])
@pytest.mark.parametrize("kind", ["partial", "hot", "full", "none"])
def test_kernel_small_shapes_sweep(M, kind):
    """Small hidden / intermediate sizes (H 1024, I 512: one gate|up chunk, one down chunk per program) over row counts
    around the tile edges."""
    h, i = 1024, 512
    w = synthetic_weights(h, i, seed=7)
    x, sh = inputs(M, h, seed=M)
    aff = routing(M, kind, seed=M + 5)
    out = moe.routed_fp8_prefill(x, aff, w, sh.clone())
    err = _check_out(out, routed_ref(x, aff, w, sh), sh, aff)
    _record(dict(kind="sim_small", M=M, H=h, I=i, routing=kind, rel_err=err, ok=True))


def test_routed_part_alone_and_zero_rows():
    """sh None: the routed part alone (zeros elsewhere)."""
    M = 400
    w = synthetic_weights(1024, 512, seed=2)
    x, _ = inputs(M, 1024, seed=4)
    aff = routing(M, "partial", seed=9)
    out = moe.routed_fp8_prefill(x, aff, w)
    zero = torch.zeros(M, 1024)
    _check_out(out, routed_ref(x, aff, w, zero), zero, aff)


def test_guards():
    w = synthetic_weights(1024, 512, seed=2)
    with pytest.raises(ValueError):
        moe.routed_fp8_prefill(torch.zeros(moe.PREFILL_MAX_M + 1, 1024, dtype=torch.bfloat16),
                               torch.zeros(moe.PREFILL_MAX_M + 1, EL), w)
    with pytest.raises(ValueError):
        moe.routed_fp8_prefill(torch.zeros(0, 1024, dtype=torch.bfloat16), torch.zeros(0, EL), w)


def test_cte_hybrid_control_runs_on_nkilib_directly():
    """The non-default control (rounds 1-14's path: in-graph BF16 copy + nkilib moe_cte over 256-row blocks) still
    runs, now on nkilib's mapping kernels and moe_cte called directly (no vLLM-Neuron import): its bf16 block outputs and
    bf16 accumulation over the experts put it at ~5e-3 of the fp32 reference."""
    M, h, i = 300, 1024, 512
    w = synthetic_weights(h, i, seed=1)
    x, _ = inputs(M, h, seed=2)
    aff = routing(M, "partial", seed=3)
    y = moe.routed_cte_hybrid(x, aff, w)
    zero = torch.zeros(M, h)
    err = float((y - routed_ref(x, aff, w, zero)).norm() / routed_ref(x, aff, w, zero).norm())
    assert y.dtype == torch.float32 and err <= 2e-2, err
    _record(dict(kind="cte_hybrid_control", M=M, H=h, I=i, rel_err=err, ok=True))


# --------------------------------------------------------------------------------------------- (k) determinism


def test_in_place_kernel_equals_round18_and_consumes_only_its_sh():
    """Plan 4: every registry kernel (`moe.PREFILL_KERNELS`: the default "fp8_prefill_ipx", in place onto sh with static
    weight phases, a deferred h scatter and two weight-DMA queues, and the intermediate steps) is bitwise round 18's kernel ("fp8_prefill") on the same inputs, under the
    simulator, at production H / I with a critical-rank-like and a hot routing; the retained kernel leaves its sh
    untouched, and x is unchanged (each in-place kernel gets its own copy of sh: it consumes it)."""
    for M, kind in ((1100, "crit"), (700, "hot")):
        w = synthetic_weights(seed=21)
        x, sh = inputs(M, seed=22)
        aff = routing(M, kind, seed=23)
        x0 = x.clone()
        outs = {}
        old = moe.PREFILL_KERNEL
        try:
            for name in ("fp8_prefill",) + tuple(n for n in moe.PREFILL_KERNELS if n != "fp8_prefill"):
                moe.PREFILL_KERNEL = name
                mine = sh.clone()
                outs[name] = moe.routed_fp8_prefill(x, aff, w, mine).clone()
                if name == "fp8_prefill":
                    assert torch.equal(mine.view(torch.int32), sh.view(torch.int32))
        finally:
            moe.PREFILL_KERNEL = old
        ref = outs["fp8_prefill"]
        _check_out(ref, routed_ref(x, aff, w, sh), sh, aff)
        for name in moe.PREFILL_KERNELS:
            assert torch.equal(outs[name].view(torch.int32), ref.view(torch.int32)), name
        assert torch.equal(x.view(torch.int16), x0.view(torch.int16))
        _record(dict(kind="in_place_vs_round18", M=M, routing=kind, bitwise_equal=True, ok=True))


@pytest.mark.parametrize("M,kind,copy_active", [(1100, "crit", True), (700, "random", True), (600, "partial", False)])
def test_every_kernel_at_ten_prefill_slots(M, kind, copy_active):
    """Plan 15 (plan 4's kernels on plan 14's prefill copy slot): the production prefill path runs the kernel over 10
    slots (`moe.prefill_weights`, E_L 10). Every registry kernel at E_L 10, production H / I, is bitwise round 18's
    kernel and matches the compiled torch math, with the 10th slot holding a position-split part of a copied expert
    (copy_active) or no rows (an inactive slot: the static weight phases stream it for nothing); the SBUF plan at E_L 10
    fits the budget."""
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_prefill_nki as K

    el = 10
    for name in moe.PREFILL_KERNELS:  # plan 23: plan 16's kernels with their own plan terms and cap (sbuf_budget)
        dbuf = name in moe.PREFILL_DBUF
        plan = K.sbuf_plan(H, I, el, defer_h=name in moe.PREFILL_DEFER_H, dbuf=dbuf, xkeep=name in moe.PREFILL_XKEEP,
                           pair=("pad" if name in moe.PREFILL_PAD else name in moe.PREFILL_PAIR),
                           ring=moe.PREFILL_RING.get(name, K.RING), hkeep=name in moe.PREFILL_HKEEP)
        assert sum(plan.values()) <= K.sbuf_budget(dbuf), name
    w = synthetic_weights(el=el, seed=31)
    x, sh = inputs(M, seed=32)
    aff = routing(M, kind, seed=33, el=el)
    if copy_active:  # the copy slot keeps every other row of its expert's rows (its part of P = 2 holders)
        src = torch.nonzero(aff[:, 0] != 0).view(-1)
        aff[:, 9] = 0.0
        aff[src[::2], 9] = aff[src[::2], 0]
        aff[src[::2], 0] = 0.0
        assert bool((aff[:, 9] != 0).any())
    else:
        aff[:, 9] = 0.0
    outs = {}
    old = moe.PREFILL_KERNEL
    try:
        for name in ("fp8_prefill",) + tuple(n for n in moe.PREFILL_KERNELS if n != "fp8_prefill"):
            moe.PREFILL_KERNEL = name
            outs[name] = moe.routed_fp8_prefill(x, aff, w, sh.clone()).clone()
    finally:
        moe.PREFILL_KERNEL = old
    ref = outs["fp8_prefill"]
    err = _check_out(ref, routed_ref(x, aff, w, sh), sh, aff)
    for name in moe.PREFILL_KERNELS:
        assert torch.equal(outs[name].view(torch.int32), ref.view(torch.int32)), name
    _record(dict(kind="ten_slots_vs_round18", M=M, routing=kind, copy_active=copy_active, rel_err=err,
                 bitwise_equal=True, ok=True))


@pytest.mark.parametrize("el", [9, 10])
def test_double_buffered_kernels_equal_ipx(el):
    """Plan 16: the double-buffered kernels (`moe.PREFILL_DBUF`: two panels, the first row tile of every phase peeled
    out of its loop, the next phase's weights streamed under it) are bitwise plan 4's `fp8_prefill_ipx` at E_L 9 and
    10 (plan 14's copy slot), with a random routing (~5 tiles per slot at M 1100), a hot one, a partial one
    (inactive slots: the peeled tile runs on the sentinel) and one tile per slot; each kernel gets its own sh."""
    cases = [(1100, "random"), (700, "hot"), (300, "partial"), (100, "random")]
    for M, kind in cases:
        w = synthetic_weights(el=el, seed=31)
        x, sh = inputs(M, seed=32)
        aff = routing(M, kind, seed=33, el=el)
        outs = {}
        old = moe.PREFILL_KERNEL
        try:
            for name in ("fp8_prefill_ipx",) + moe.PREFILL_DBUF:
                moe.PREFILL_KERNEL = name
                outs[name] = moe.routed_fp8_prefill(x, aff, w, sh.clone()).clone()
        finally:
            moe.PREFILL_KERNEL = old
        ref = outs["fp8_prefill_ipx"]
        _check_out(ref, routed_ref(x, aff, w, sh), sh, aff)
        for name in moe.PREFILL_DBUF:
            assert torch.equal(outs[name].view(torch.int32), ref.view(torch.int32)), (name, el, M, kind)
        _record(dict(kind="dbuf_vs_ipx", EL=el, M=M, routing=kind, kernels=list(moe.PREFILL_DBUF), bitwise_equal=True,
                     ok=True))


PEEL_RING = ("fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips", "fp8_prefill_ipsq")


@pytest.mark.parametrize("el", [9, 10])
def test_two_tile_peel_equals_ipq_at_every_tile_count(el):
    """i15 plan 6: `fp8_prefill_ipr` / `_ipr12` (a two-tile pair peeled into every phase's static block, tile 1 the
    sentinel when a slot has <= 1 tile; 16- / 12-slot FP8 ring rotating over phases) are bitwise `fp8_prefill_ipq` with
    slots of 0 (inactive: the pair runs the slot's own sentinel twice, never the next slot's first tile), 1, 2, 3, 4
    and 5 tiles, inactive slots between active ones and an inactive last slot; each kernel gets its own sh. The
    follow-up `_ips` / `_ipsq` (weight DMAs two phases ahead, dequant one ahead) likewise."""
    M = 700
    counts = (0, 1, 128, 129, 300, 0, 520, 384, 700, 0)[:el - 1] + (0,)  # tiles 0 1 1 2 3 0 5 3 6 .. 0
    g = torch.Generator().manual_seed(61)
    aff = torch.zeros(M, el)
    for e, n in enumerate(counts):
        rows = torch.randperm(M, generator=g)[:n]
        aff[rows, e] = torch.rand(n, generator=g) + 0.1
    w = synthetic_weights(el=el, seed=31)
    x, sh = inputs(M, seed=62)
    outs = {}
    old = moe.PREFILL_KERNEL
    try:
        for name in ("fp8_prefill_ipq",) + PEEL_RING:
            moe.PREFILL_KERNEL = name
            outs[name] = moe.routed_fp8_prefill(x, aff, w, sh.clone()).clone()
    finally:
        moe.PREFILL_KERNEL = old
    ref = outs["fp8_prefill_ipq"]
    err = _check_out(ref, routed_ref(x, aff, w, sh), sh, aff)
    for name in PEEL_RING:
        assert torch.equal(outs[name].view(torch.int32), ref.view(torch.int32)), (name, el)
    _record(dict(kind="ipr_vs_ipq", EL=el, M=M, counts=list(counts), rel_err=err, bitwise_equal=True, ok=True))


@pytest.mark.parametrize("el", [10])
def test_bf16_partial_kernel_iprb(el):
    """i15 plan 30: `fp8_prefill_iprb` (ipr on a BF16 shared partial, in place; i15 plan 35: the served twin
    PREFILL_BF16["fp8_prefill_ipr"] is `fp8_prefill_iprbh`, bitwise iprb) equals, bit for bit, the model
    out = bf16(sh); per local slot e in slot order: out[rows_e] = bf16(fp32(out[rows_e]) + y_e[rows_e]), with y_e the
    ipr kernel's own fp32 down projection of slot e alone (ipr on a zero sh with only slot e routed: 0 + y exact);
    unrouted rows are bf16(sh) bitwise; rel vs ipr's fp32 output <= 1e-2. Slots of 0..6 tiles, inactive slots."""
    M = 700
    counts = (0, 1, 128, 129, 300, 0, 520, 384, 700, 0)[:el - 1] + (0,)
    g = torch.Generator().manual_seed(71)
    aff = torch.zeros(M, el)
    for e, n in enumerate(counts):
        rows = torch.randperm(M, generator=g)[:n]
        aff[rows, e] = torch.rand(n, generator=g) + 0.1
    w = synthetic_weights(el=el, seed=41)
    x, sh = inputs(M, seed=72)
    shb = sh.to(torch.bfloat16)
    old = moe.PREFILL_KERNEL
    try:
        moe.PREFILL_KERNEL = "fp8_prefill_ipr"
        ref32 = moe.routed_fp8_prefill(x, aff, w, sh.clone()).clone()
        ys = {}
        for e in range(el):
            if counts[e]:
                a1 = torch.zeros_like(aff)
                a1[:, e] = aff[:, e]
                ys[e] = moe.routed_fp8_prefill(x, a1, w, torch.zeros(M, H)).clone()
        # the bf16 twin is chosen from the fp32 kernel's name (PREFILL_BF16)
        outb = moe.routed_fp8_prefill(x, aff, w, shb.clone()).clone()
    finally:
        moe.PREFILL_KERNEL = old
    assert outb.dtype == torch.bfloat16 and bool(outb.float().isfinite().all())
    model = shb.clone()
    for e, y in ys.items():
        rows = torch.nonzero(aff[:, e] != 0).view(-1)
        model[rows] = (model[rows].float() + y[rows]).to(torch.bfloat16)
    unrouted = (aff == 0).all(1)
    assert torch.equal(outb[unrouted].view(torch.int16), shb[unrouted].view(torch.int16))
    neq = int((outb.view(torch.int16) != model.view(torch.int16)).sum())
    err = float((outb.float() - ref32).norm() / ref32.norm())
    _record(dict(kind="iprb_vs_model", EL=el, M=M, counts=list(counts), mismatches=neq, rel_vs_ipr=err, ok=neq == 0))
    assert neq == 0, neq
    assert err <= 1e-2, err


@pytest.mark.parametrize("el", [9, 10])
def test_hkeep_kernels_equal_their_parents(el):
    """i15 plan 35: `fp8_prefill_iprh` / `_iprbh` (the h exchange kept as h^T in HBM: gate|up stores each tile's h^T
    columns by tile index, the down slices read it back contiguously; no h rows gather, no down transposes) are bitwise
    `fp8_prefill_ipr` (fp32 sh) / `_iprb` (bf16 sh, in place) at E_L 9 and 10: slots of 0 (inactive), 1, 2, 3, 5, 6
    tiles (odd and even nt: the pair's sentinel half), inactive slots between active ones and last, a hot expert (every
    row), and a random routing at M 1025 (a partial last tile); each kernel gets its own sh."""
    cases = [(700, "counts"), (300, "hot"), (1025, "random")]
    for M, kind in cases:
        if kind == "counts":
            counts = (0, 1, 128, 129, 300, 0, 520, 384, 700, 0)[:el - 1] + (0,)  # tiles 0 1 1 2 3 0 5 3 6 .. 0
            g = torch.Generator().manual_seed(81 + el)
            aff = torch.zeros(M, el)
            for e, n in enumerate(counts):
                rows = torch.randperm(M, generator=g)[:n]
                aff[rows, e] = torch.rand(n, generator=g) + 0.1
        else:
            aff = routing(M, kind, seed=83, el=el)
        w = synthetic_weights(el=el, seed=41)
        x, sh = inputs(M, seed=82)
        shb = sh.to(torch.bfloat16)
        outs = {}
        old = moe.PREFILL_KERNEL
        try:
            for name in ("fp8_prefill_ipr", "fp8_prefill_iprh"):
                moe.PREFILL_KERNEL = name
                outs[name] = moe.routed_fp8_prefill(x, aff, w, sh.clone()).clone()  # fp32 sh: the fp32 kernel
            moe.PREFILL_KERNEL = "fp8_prefill_ipr"  # the M > 8192 kernel: its PREFILL_BF16 twin is the served one
            outs["served/bf16"] = moe.routed_fp8_prefill(x, aff, w, shb.clone()).clone()
        finally:
            moe.PREFILL_KERNEL = old
        tok, trips = moe.prefill_tiles(aff)
        for name in ("fp8_prefill_iprb", "fp8_prefill_iprbh"):  # the bf16 kernels by name
            args = moe.prefill_kernel_args(x, aff, w, shb.clone(), tok, trips)
            outs[name] = moe._prefill_kernel(name)[moe.KERNEL_PROGS](*args)[0].clone()
        _check_out(outs["fp8_prefill_ipr"], routed_ref(x, aff, w, sh), sh, aff)
        assert torch.equal(outs["fp8_prefill_iprh"].view(torch.int32), outs["fp8_prefill_ipr"].view(torch.int32)), \
            (el, M, kind)
        b0, b1, b2 = outs["fp8_prefill_iprb"], outs["fp8_prefill_iprbh"], outs["served/bf16"]
        assert b0.dtype == b1.dtype == b2.dtype == torch.bfloat16
        assert torch.equal(b1.view(torch.int16), b0.view(torch.int16)), (el, M, kind)
        assert torch.equal(b2.view(torch.int16), b0.view(torch.int16)), (el, M, kind)
        _record(dict(kind="hkeep_vs_parent", EL=el, M=M, routing=kind, kernels=["fp8_prefill_iprh", "fp8_prefill_iprbh"],
                     bitwise_equal=True, ok=True))


def test_bitwise_deterministic_and_independent_of_other_rows():
    M = 700
    w = synthetic_weights(seed=11)
    x, sh = inputs(M, seed=12)
    aff = routing(M, "random", seed=13)
    a = moe.routed_fp8_prefill(x, aff, w, sh.clone())
    b = moe.routed_fp8_prefill(x, aff, w, sh.clone())
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    # change the routing of the odd rows only: the even rows' tiles change composition, their bits must not
    aff2 = aff.clone()
    aff2[1::2] = routing(M, "full", seed=14)[1::2]
    c = moe.routed_fp8_prefill(x, aff2, w, sh.clone())
    assert torch.equal(a[0::2].view(torch.int32), c[0::2].view(torch.int32))
    assert not torch.equal(a[1::2], c[1::2])
    _record(dict(kind="determinism", M=M, ok=True))


# --------------------------------------------------------------------------------------------- (e) DMA forms + stream


HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


def _elems(t) -> int:
    n = 1
    for step, cnt in t.get_pattern():
        n *= cnt
    return n


def trace_kernel(M: int, kind: str, h: int = H, i: int = I):
    """Run `routed_fp8_prefill` once under the simulator, recording every nisa call: -> (dma records, dequant records,
    names of compute instructions given a runtime-offset operand, out, ref, sh, aff)."""
    import nki.isa as nisa

    dmas, deq, bad = [], [], []
    real = {}

    def spy_dma(dst, src, *a, **kw):
        dmas.append(dict(dst=dst, src=src, dge=kw.get("dge_mode"), engine=kw.get("engine"), oob=kw.get("oob_mode"),
                         so=getattr(src, "_scalar_offset", None), vo_src=getattr(src, "_vector_offset", None),
                         vo_dst=getattr(dst, "_vector_offset", None)))
        return real["dma_copy"](dst, src, *a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(_dynamic(v) for v in list(a) + list(kw.values()) if hasattr(v, "get_pattern")):
                bad.append(name)
            dst = kw.get("dst", a[0] if a else None)
            src = kw.get("data1", kw.get("data"))
            if name in ("tensor_tensor", "activation") and src is not None and "float8" in str(src.dtype):
                deq.append(dict(engine=name, elems=_elems(dst), dst_shape=tuple(dst._storage_shape)))
            return real[name](*a, **kw)
        return spy

    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "scalar_tensor_tensor", "nc_stream_shuffle")
    real["dma_copy"] = nisa.dma_copy
    for nm in names:
        real[nm] = getattr(nisa, nm)
    w = synthetic_weights(h, i, seed=5)
    x, sh = inputs(M, h, seed=6)
    aff = routing(M, kind, seed=7)
    try:
        nisa.dma_copy = spy_dma
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        out = moe.routed_fp8_prefill(x, aff, w, sh.clone())
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    return dmas, deq, bad, out, routed_ref(x, aff, w, sh), sh, aff, w


def _addresses(t):
    """Flat element addresses (int64 numpy) a static access pattern of `t` reads: offset + sum of index x step over
    every [step, count] pair of `get_pattern()` (the partition pair included)."""
    import numpy as np

    a = np.array([int(t.offset)], dtype=np.int64)
    for step, cnt in t.get_pattern():
        a = (a[:, None] + np.arange(cnt, dtype=np.int64)[None, :] * int(step)).reshape(-1)
    return a


@pytest.mark.parametrize("M,kind,kernel", [(600, "partial", None), (300, "hot", None), (200, "none", None),
                                           (600, "partial", "fp8_prefill_ipz"), (300, "hot", "fp8_prefill_ipz"),
                                           (300, "hot", "fp8_prefill_ipp"), (300, "hot", "fp8_prefill_ipq"),
                                           (300, "hot", "fp8_prefill_ipr"), (600, "partial", "fp8_prefill_ipr12"),
                                           (300, "hot", "fp8_prefill_ips"), (600, "partial", "fp8_prefill_ipsq"),
                                           (300, "hot", "fp8_prefill_iprh"), (600, "partial", "fp8_prefill_iprbh")])
def test_dma_forms_and_stream_once(M, kind, kernel):
    old = moe.PREFILL_KERNEL
    moe.PREFILL_KERNEL = kernel or moe.prefill_kernel_name(M)  # None: the default kernel at this M (plan 23)
    try:
        _dma_forms_and_stream_once(M, kind)
    finally:
        moe.PREFILL_KERNEL = old


def _dma_forms_and_stream_once(M, kind):
    import nki.isa as nisa
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_prefill_nki as K

    dmas, deq, bad, out, ref, sh, aff, w = trace_kernel(M, kind)
    _check_out(out, ref, sh, aff)
    assert not bad, bad  # no compute instruction takes a runtime offset
    # split the trace: the mapping kernels (find_nonzero_indices / indexed_flatten) run before the prefill kernel
    i0 = next(k for k, d in enumerate(dmas) if tuple(getattr(d["src"], "_storage_shape", ())) == (3 * EL, 1)
              and "int32" in str(d["src"].dtype))  # the prefill kernel's first DMA: a trip-count load (round 18)
    kd = dmas[i0:]
    I2, Ih, Hh = 2 * I, I // 2, H // 2
    gu_row, dn_row = H * I2, I * H
    stream = {}  # (expert, program, which) -> FP8 elements read
    reads = {}  # (expert, which) -> read count of every byte of the expert's row (both programs, every slice)
    n_scalar = n_vector = n_weight_dmas = 0
    for d in kd:
        src, dst = d["src"], d["dst"]
        st = tuple(getattr(src, "_storage_shape", ()))
        xso = getattr(dst, "_scalar_offset", None)
        if xso is not None or (d["so"] is not None and "bfloat16" in str(src.dtype)):
            # plan 16 (xkeep): x^T scratch write / read, an HWDGE scalar-offset DMA of one tile row [128 x (KB x 128)]
            # i15 plan 35 (hkeep): h^T scratch write (the slice's 2 ib blocks) / read (all IB) of one tile row
            hbm = dst if xso is not None else src
            ht = tuple(hbm._storage_shape)[1:] == (128 * I,)
            assert moe.PREFILL_KERNEL in (moe.PREFILL_HKEEP if ht else moe.PREFILL_XKEEP + moe.PREFILL_HKEEP)
            n_scalar += 1
            other = src if xso is not None else dst
            assert d["dge"] == nisa.dge_mode.hwdge and d["engine"] == nisa.engine.sync, (d["dge"], d["engine"])
            assert _buf(hbm) in HBM and _buf(other) == "sbuf" and not _dynamic(other) and hbm._indirect_dim == 0
            st = tuple(hbm._storage_shape)
            pat = [list(p) for p in hbm.get_pattern()]
            if ht:
                assert len(st) == 2 and st[0] == -(-M // 128) + 2 and "bfloat16" in str(hbm.dtype), st
                nib = 2 if xso is not None else I // 128  # write: the slice's SG / 128 blocks; read: every block
                assert pat == [[I, 128], [128, nib], [1, 128]], pat
                assert hbm.offset % (128 * I) + (nib - 1) * 128 + 128 <= I  # inside one row's partition span
            else:
                assert len(st) == 2 and st[1] == 128 * H and "bfloat16" in str(hbm.dtype), st
                assert pat == [[H, 128], [128, H // 128], [1, 128]], pat
            so = xso if xso is not None else d["so"]
            assert _buf(so) == "sbuf" and tuple(so.shape) == (1, 1) and "int32" in str(so.dtype)
        elif _dynamic(src) or _dynamic(dst):
            if d["so"] is not None:  # HWDGE scalar-offset read of one tok row by an SBUF counter
                n_scalar += 1
                assert d["dge"] == nisa.dge_mode.hwdge and d["engine"] == nisa.engine.sync, (d["dge"], d["engine"])
                assert _buf(src) in HBM and _buf(dst) == "sbuf" and not _dynamic(dst)
                assert len(st) == 2 and st[1] == 128 and src._indirect_dim == 0, st
                pat = [list(p) for p in src.get_pattern()]
                assert pat == [[1, 128], [1, 1]] and src.offset == 0, pat  # [[1, 128], [1, 1]] inside one row
                so = d["so"]
                assert _buf(so) == "sbuf" and tuple(so.shape) == (1, 1) and "int32" in str(so.dtype)
            else:  # nkilib's vector-offset gather / scatter: SWDGE (no dge_mode), oob skip, [128, 1] int32 offsets
                n_vector += 1
                v = d["vo_src"] if d["vo_src"] is not None else d["vo_dst"]
                hbm_side = src if d["vo_src"] is not None else dst
                assert d["dge"] is None and d["oob"] == nisa.oob_mode.skip, (d["dge"], d["oob"])
                assert _buf(v) == "sbuf" and tuple(v.shape) == (128, 1) and "int32" in str(v.dtype)
                assert hbm_side._indirect_dim == 0 and _buf(hbm_side) in HBM
                pat = [list(p) for p in hbm_side.get_pattern()]
                row = tuple(hbm_side._storage_shape)[1]
                assert pat[0] == [row, 128] and pat[1][0] == 1 and len(pat) == 2, pat  # rows of one tensor
                assert hbm_side.offset % row + pat[1][1] <= row  # inside one row (a column offset, never a row one)
        else:
            assert getattr(src, "_scalar_offset", None) is None
            if "float8" in str(src.dtype):  # a weight DMA: static, from the 2-D [E_L, row] view, into the SBUF ring
                n_weight_dmas += 1
                assert len(st) == 2 and st[0] == EL and st[1] in (gu_row, dn_row), st
                assert _buf(src) in HBM and _buf(dst) == "sbuf", (_buf(src), _buf(dst))
                e, col = divmod(src.offset, st[1])
                if st[1] == gu_row:  # plan 19: [128 x 4 KiB] tiles, program p's I-half is the row's half p
                    p = col // (gu_row // 2)
                    which = "gu"
                else:
                    p = (col % H) // Hh
                    which = "dn"
                key = (e, p, which)
                stream[key] = stream.get(key, 0) + _elems(src)
                addr = _addresses(src) - e * st[1]
                assert addr.min() >= 0 and addr.max() < st[1], (addr.min(), addr.max())  # inside expert e's row
                cnt = reads.setdefault((e, which), np.zeros(st[1], dtype=np.uint8))
                np.add.at(cnt, addr, 1)
    active = [e for e in range(EL) if bool((aff[:, e] != 0).any())]
    if moe.PREFILL_KERNEL in moe.PREFILL_STATIC_WEIGHTS + moe.PREFILL_HKEEP:  # plan 4: static weight phases stream
        # every slot's weights (i15 plan 35: the hkeep kernels are ipr's / iprb's static-weights form)
        active = list(range(EL))
    per_prog = {"gu": H * 2 * Ih, "dn": I * Hh}
    for e in range(EL):
        for p in range(2):
            for which in ("gu", "dn"):
                assert stream.get((e, p, which), 0) == (per_prog[which] if e in active else 0), (e, p, which, stream)
    for (e, which), cnt in reads.items():  # the slices partition each active expert's bytes: every byte read once
        assert e in active and int(cnt.min()) == 1 and int(cnt.max()) == 1, (e, which, int(cnt.min()), int(cnt.max()))
    assert sorted(reads) == sorted((e, wh) for e in active for wh in ("gu", "dn"))
    total = sum(stream.values())
    assert total == len(active) * 25_165_824  # 25.2 MB per active expert per call (12.58 MB per LNC program)
    blocks = sum(r["elems"] for r in deq) // (128 * 128)
    assert blocks == len(active) * 2 * (H // 128 * 2 * I // 128 // 2 + I // 128 * H // 128 // 2), blocks
    PL = K.shapes(H, I)["PL"]
    assert PL * 2 == K.PANEL_KIB * 1024  # the bf16 panel: 32 KiB per partition
    assert all(r["dst_shape"] == (128, PL) for r in deq)  # into the SBUF panel (no HBM copy)
    _record(dict(kind="dma_trace", M=M, routing=kind, active=len(active), fp8_bytes_streamed=total,
                 fp8_bytes_per_program_per_expert=total // max(1, 2 * len(active)), every_byte_read_once=True,
                 weight_dmas=n_weight_dmas, dequant_blocks=blocks, scalar_offset_reads=n_scalar,
                 vector_offset_dmas=n_vector, ok=True))


# --------------------------------------------------------------------------------------------- (b) SBUF budget


def trace_allocations(M: int, kind: str, h: int = H, i: int = I):
    """Run `routed_fp8_prefill` once under the simulator recording every `nl.ndarray` the prefill kernel allocates
    (calls from moe_fp8_prefill_nki.py): -> [(shape, dtype, buffer, in_loop, program)], in_loop = made while a fori_loop
    body runs in the allocating thread (the simulator runs the two LNC programs concurrently, one thread each: the core
    barriers need both), program = the allocating thread's index in order of first allocation."""
    import threading

    import nki.language as nl

    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_prefill_nki as K

    allocs, state = [], threading.local()
    real_nd, real_loop = nl.ndarray, nl.fori_loop
    kfile = os.path.realpath(K.__file__)

    threads = {}

    def spy_nd(shape, *a, **kw):
        if os.path.realpath(sys._getframe(1).f_code.co_filename) == kfile:
            prog = threads.setdefault(threading.get_ident(), len(threads))
            allocs.append((tuple(shape), str(kw.get("dtype", a[0] if a else None)),
                           str(kw.get("buffer", a[1] if len(a) > 1 else None)), getattr(state, "depth", 0) > 0, prog))
        return real_nd(shape, *a, **kw)

    def spy_loop(lo, hi, body, *a, **kw):
        def wrapped(i_):
            state.depth = getattr(state, "depth", 0) + 1
            try:
                return body(i_)
            finally:
                state.depth -= 1
        return real_loop(lo, hi, wrapped, *a, **kw)

    w = synthetic_weights(h, i, seed=5)
    x, sh = inputs(M, h, seed=6)
    aff = routing(M, kind, seed=7)
    try:
        nl.ndarray, nl.fori_loop = spy_nd, spy_loop
        out = moe.routed_fp8_prefill(x, aff, w, sh.clone())
    finally:
        nl.ndarray, nl.fori_loop = real_nd, real_loop
    _check_out(out, routed_ref(x, aff, w, sh), sh, aff)
    return allocs


def _bytes_per_partition(shape, dtype: str) -> int:
    size = 1 if "float8" in dtype or "int8" in dtype else 2 if ("bfloat16" in dtype or "float16" in dtype) else 4
    n = 1
    for d in shape[1:]:
        n *= d
    return n * size


@pytest.mark.parametrize("h,i,kernel", [(H, I, None), (1024, 512, None)]
                         + [(H, I, k) for k in ("fp8_prefill", "fp8_prefill_ipw", "fp8_prefill_ipd", "fp8_prefill_ipy",
                                                     "fp8_prefill_ipz", "fp8_prefill_ipp", "fp8_prefill_ipq",
                                                     "fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips",
                                                     "fp8_prefill_ipsq", "fp8_prefill_iprh")])
def test_sbuf_resident_budget(h, i, kernel):
    """Round 16: every SBUF buffer of the kernel is allocated before its loops (PSUM tiles only inside the bodies), the
    allocations equal `sbuf_plan`, their sum is <= SBUF_BUDGET (96 KiB) per partition and does not depend on M (the
    same allocations at M 64, 300 and 1025)."""
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_prefill_nki as K

    totals = {}
    old = moe.PREFILL_KERNEL
    moe.PREFILL_KERNEL = kernel or moe.prefill_kernel_name(1025)  # None: the default kernel at these M (plan 23)
    name = moe.PREFILL_KERNEL
    try:
        allocs_by_m = {(M, kind): trace_allocations(M, kind, h, i)
                       for M, kind in ((64, "all9"), (300, "partial"), (1025, "hot"))}
    finally:
        moe.PREFILL_KERNEL = old
    for (M, kind), allocs in allocs_by_m.items():
        assert all(not loop for _, _, buf, loop, _ in allocs if "sbuf" in buf), "an SBUF buffer allocated in a loop"
        if name in moe.PREFILL_DBUF:  # plan 16: + the peeled first tiles' matmul PSUM tiles (static code)
            Sh = K.shapes(h, i)
            ok_static = {(128, K.TG, 128), (128, Sh["GW"]), (128, Sh["DW"])}
            assert all(loop or tuple(sh_) in ok_static for sh_, dt, buf, loop, _ in allocs if "psum" in buf), \
                "a PSUM tile outside a row loop body / the peeled first tile"
        elif name in moe.PREFILL_STATIC_WEIGHTS:  # plan 4: the static weight phases' transpose PSUM tiles (no loop)
            assert all(loop or (tuple(sh_) == (128, K.TG, 128) and "bfloat16" in str(dt))
                       for sh_, dt, buf, loop, _ in allocs if "psum" in buf), "a PSUM tile outside a row loop body"
        else:
            assert all(loop for _, _, buf, loop, _ in allocs if "psum" in buf), "a PSUM tile allocated outside a loop body"
        assert {buf.split(".")[-1] for _, _, buf, _, _ in allocs} <= {"sbuf", "psum", "shared_hbm"}, allocs
        per_prog = {}
        for sh_, dt, buf, _, prog in allocs:
            if "sbuf" in buf:
                per_prog.setdefault(prog, []).append(_bytes_per_partition(sh_, dt))
        assert sorted(per_prog) == [0, 1], sorted(per_prog)  # both LNC programs, the same allocations
        sizes = sorted(per_prog[0])
        assert sorted(per_prog[1]) == sizes
        totals[M] = (sum(sizes), sizes)
    (total, sizes), *others = totals.values()
    assert all(t == (total, sizes) for t in others), totals  # independent of M
    dbuf = name in moe.PREFILL_DBUF
    ring = moe.PREFILL_RING.get(name, K.RING)
    plan = K.sbuf_plan(h, i, EL, defer_h=name in moe.PREFILL_DEFER_H, dbuf=dbuf, xkeep=name in moe.PREFILL_XKEEP,
                       pair=("pad" if name in moe.PREFILL_PAD else name in moe.PREFILL_PAIR), ring=ring,
                       hkeep=name in moe.PREFILL_HKEEP)
    # trips: 2 E_L [1, 1] int32 tiles (+ E_L max(nt - 1, 0) tiles: plan 16; + 2 E_L for the two-tile loops)
    ntrip = (4 if name in moe.PREFILL_PAD else 5 if name in moe.PREFILL_PAIR else 3 if dbuf else 2) * EL
    expect = sorted([v for k, v in plan.items() if k != "trips"] + [4] * ntrip)
    assert sizes == expect, (sizes, expect)
    assert sum(plan.values()) == total, (sum(plan.values()), total)
    assert total <= K.sbuf_budget(dbuf), total
    if (h, i) == (H, I):
        cap = (80 + (K.PANEL_KIB if dbuf else 0) + (12 if name in moe.PREFILL_PAIR else 0)
               + (ring - K.RING) * K.shapes(h, i)["RW"] // 1024) * 1024  # plan 16: one more 32 KiB panel (+ the
        # second x^T / h^T buffers); i15 plan 6: + the larger FP8 ring
        assert total <= cap and plan["panel"] == K.PANEL_KIB * 1024, (total, plan["panel"])
    _record(dict(kind="sbuf_budget", prefill_kernel=name, H=h, I=i, sbuf_bytes_per_partition=total, kib=round(total / 1024, 2),
                 budget_bytes=K.sbuf_budget(dbuf), panel_bytes=plan["panel"], ring_bytes=plan["ring"],
                 allocations=len(sizes), M_checked=sorted(totals), ok=True))


# --------------------------------------------------------------------------------------------- (t) rows are parameters

_TRACE = r"""
import os, sys, time, numpy as np, ml_dtypes, torch
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from dataclasses import replace
from merlin.serving.glm5_flash.neuron.ops.moe_fp8_prefill_nki import moe_fp8_prefill
from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.neuron.tests.test_moe_fp8_prefill import tiles_reference, routing, synthetic_weights, inputs, kernel_inputs
for M in [int(v) for v in sys.argv[2].split(",")]:
    aff = routing(M, "random" if M <= 4096 else "crit", seed=M)
    ins = kernel_inputs(M, aff)
    art = os.path.join(os.getcwd(), f"trace_M{M}")
    k = CompileKernel(func=moe_fp8_prefill, lnc=2, target="trn2", artifacts_dir=art)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    t = time.time()
    compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                          enable_cache=False)
    print("TRACED", M, round(time.time() - t, 1), flush=True)
"""

_W_CACHE = {}


def kernel_inputs(M: int, aff, seed: int = 3):
    """The kernel's numpy inputs (the dtypes neuronx-cc sees: bf16, trn2 float8_e4m3 bytes, fp32, int32)."""
    import ml_dtypes

    if seed not in _W_CACHE:
        _W_CACHE[seed] = synthetic_weights(seed=seed)
    w = _W_CACHE[seed]
    x, sh = inputs(M, seed=seed + 1)
    tok, trips = tiles_reference(aff)
    args = moe.prefill_kernel_args(x, aff, w, sh, tok, trips)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731
    np_ = lambda t: t.contiguous().numpy()  # noqa: E731
    names = ("x", "sh", "aff", "w_gu", "w_gu_s", "w_dn", "w_dn_s", "tok", "trips")
    conv = (bf, np_, np_, f8, np_, f8, np_, np_, np_)
    return {n: c(a) for n, c, a in zip(names, conv, args)}


def _sub_env(tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return env


def test_kernel_traces_at_every_served_and_odd_row_count(tmp_path):
    """NKI -> NIR at M 1025 / 2048 / 4096 / 8192 / 16384 (the engine routes 1024 < M <= 16384 here) and odd M."""
    Ms = "1025,2048,4096,8192,16384,1,129,3001"
    proc = subprocess.run([sys.executable, "-c", _TRACE, str(ROOT), Ms], env=_sub_env(tmp_path), cwd=tmp_path,
                          capture_output=True, text=True, timeout=1500)
    traced = [ln.split() for ln in proc.stdout.splitlines() if ln.startswith("TRACED")]
    assert proc.returncode == 0 and len(traced) == len(Ms.split(",")), proc.stdout[-3000:] + proc.stderr[-3000:]
    _record(dict(kind="nir_trace", M=[int(t[1]) for t in traced], trace_s=[float(t[2]) for t in traced], ok=True))


@pytest.mark.parametrize("M", [1025, 2048, 4096, 8192, 16384])
def test_wrapper_runs_at_every_served_row_count(M):
    """The torch wrapper at every sampled M: the mapping under the simulator equals the reference and the kernel
    receives inputs of the right shapes (a stand-in checks them and returns the reference's routed sum on a few rows)."""
    seen = {}

    def standin(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
        seen.update(x=tuple(x.shape), sh=(tuple(sh.shape), sh.dtype), aff=tuple(aff.shape), w_gu=tuple(w_gu.shape),
                    w_gu_s=tuple(w_gu_s.shape), w_dn=tuple(w_dn.shape), w_dn_s=tuple(w_dn_s.shape),
                    tok=(tuple(tok.shape), tok.dtype), trips=(tuple(trips.shape), trips.dtype), tok_v=tok, trips_v=trips)
        return sh.clone()

    aff = routing(M, "crit" if M == 16384 else "random", seed=M)
    w = synthetic_weights(seed=0)
    x, sh = inputs(M, seed=2)
    prev = moe.use_fp8_prefill_kernel(standin)
    try:
        out = moe.routed_fp8_prefill(x, aff, w, sh)
    finally:
        moe.use_fp8_prefill_kernel(prev)
    rtok, rtrips = tiles_reference(aff)
    assert torch.equal(out, sh)
    assert seen["x"] == (M, H) and seen["sh"] == ((M, H), torch.float32) and seen["aff"] == (M * EL, 1)
    assert seen["w_gu"] == (EL, H * 2 * I) and seen["w_dn"] == (EL, I * H)
    assert seen["w_gu_s"] == (EL, 32 * 32) and seen["w_dn_s"] == (EL, 16 * 32)
    assert seen["tok"] == (tuple(rtok.shape), torch.int32) and seen["trips"] == ((3 * EL, 1), torch.int32)
    assert torch.equal(seen["tok_v"], rtok) and torch.equal(seen["trips_v"], rtrips)


# --------------------------------------------------------------------------------------------- (d) NEFF + BIRSim

_COMPILE = r"""
import collections, glob, json, os, re, sys, time, numpy as np, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.moe_fp8_prefill_nki import moe_fp8_prefill
from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.neuron.tests.test_moe_fp8_prefill import (routing, synthetic_weights, inputs, tiles_reference,
                                                        routed_ref, kernel_inputs, perf_sim_table)
M, kind = int(sys.argv[2]), sys.argv[3]
aff = routing(M, kind, seed=M)
ins = kernel_inputs(M, aff)
art = os.path.join(os.getcwd(), f"neff_M{M}_{kind}")
k = CompileKernel(func=moe_fp8_prefill, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
t0 = time.time()
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
t1 = time.time()
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc + BIRSim at the end of compilation; nothing executes
t2 = time.time()
out = torch.from_numpy(np.asarray(compiled.birsim_outputs[0], dtype=np.float32)).reshape(M, -1)
w = synthetic_weights(seed=3)
x, sh = inputs(M, seed=4)
ref = routed_ref(x, aff, w, sh)
unrouted = (aff == 0).all(1)
tok, trips = tiles_reference(aff)
res = dict(M=M, routing=kind, rel_err=float((out - ref).norm() / ref.norm()),
           rel_err_routed=float((out - ref)[~unrouted].norm() / (ref - sh)[~unrouted].norm().clamp_min(1e-30)),
           unrouted_exact=bool(torch.equal(out[unrouted], sh[unrouted])), finite=bool(out.isfinite().all()),
           trace_s=round(t1 - t0, 1), neff_bir_s=round(t2 - t1, 1), neff_bytes=os.path.getsize(opts.output_path),
           rows=int((aff != 0).sum()), active=int(trips[:9].sum()), tiles=int(trips[9:18].sum()),
           perf=perf_sim_table(art, trips.view(-1).tolist()))
print("RESULT", json.dumps(res))
"""


def perf_sim_table(art: str, trips: list, nkg: int = 4, nkd: int = 2) -> dict:
    """neuronx-cc perf-sim per loop body (one fori_loop iteration; the 9 x (2 nkg + 2 nkd) = 108 loops in program
    order: per slot s, GUw(s, k), GU(s, k) for each of the nkg gate|up slices, then DNw(s-1, k), DN(s-1, k) for each of
    the nkd down slices): span and per-engine union / busy of the first body of each kind; the per-call model = sum over
    loops of trips x span (per program)."""
    import collections
    import glob

    def summ(f):
        ev = json.load(open(f))["engine_events"]
        allev = [e for v in ev.values() for e in v]
        t0 = min(e["start_ts"] for e in allev)
        t1 = max(e["start_ts"] + e["duration_ns"] for e in allev)
        eng = {}
        for name, lst in ev.items():
            iv, u, cur = sorted((e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in lst), 0, None
            for a, b in iv:
                if cur is None or a > cur[1]:
                    u += (cur[1] - cur[0]) if cur else 0
                    cur = [a, b]
                else:
                    cur[1] = max(cur[1], b)
            u += (cur[1] - cur[0]) if cur else 0
            eng[name] = dict(n=len(lst), union_us=round(u / 1e3, 2),
                             busy_us=round(sum(e["duration_ns"] for e in lst) / 1e3, 2),
                             opcodes=dict(collections.Counter(e["opcode"] for e in lst)))
        return dict(span_us=round((t1 - t0) / 1e3, 2), engines=eng)

    el = len(trips) // 3
    order = []
    for s in range(el + 1):
        if s < el:
            order += [kind_e for _ in range(nkg) for kind_e in (("GUw", s), ("GU", s))]
        if s > 0:
            order += [kind_e for _ in range(nkd) for kind_e in (("DNw", s - 1), ("DN", s - 1))]
    bodies, model, eng_tot = {}, {"GUw": 0.0, "GU": 0.0, "DNw": 0.0, "DN": 0.0}, {}
    for idx, (kind, e) in enumerate(order, start=1):
        f = glob.glob(os.path.join(art, f"perf_sim.nc00_sg00.sg0000.Block1_LoopBody_{idx}.json"))
        if not f:
            return dict(error=f"no perf-sim for loop {idx}")
        r = summ(f[0])
        bodies.setdefault(kind, r)
        n = trips[e] if kind in ("GUw", "DNw") else trips[el + e]
        model[kind] += n * r["span_us"]
        for name, v in r["engines"].items():
            eng_tot[name] = round(eng_tot.get(name, 0.0) + n * v["union_us"], 1)
    return dict(bodies=bodies, model_us={k: round(v, 1) for k, v in model.items()},
                model_total_us=round(sum(model.values()), 1), engine_union_total_us=eng_tot)


@pytest.mark.parametrize("M,kind", [(1025, "partial"), (4096, "crit"), (16384, "crit")])
def test_neff_compile_birsim_and_perf_sim(M, kind, tmp_path):
    pytest.importorskip("neuronxcc")
    proc = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), str(M), kind], env=_sub_env(tmp_path),
                          cwd=tmp_path, capture_output=True, text=True, timeout=2400)
    res = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, proc.stdout[-3000:] + proc.stderr[-3000:]
    r = json.loads(res[0][len("RESULT "):])
    _record(dict(kind="neff_birsim", **r))
    assert r["finite"] and r["unrouted_exact"] and r["rel_err_routed"] <= 1e-4, r
    bodies = r["perf"]["bodies"]
    mm = {k: v["engines"]["Tensor0"]["opcodes"].get("Matmult", 0) for k, v in bodies.items()}
    KB, IB = H // 128, I // 128
    # one gate|up I-slice per GU body: 32 matmuls (gate 256 | up 256 = 512-wide, one PSUM bank) + 32 transposes; one
    # down H-slice per DN body: 2 x 16 matmuls (512-wide) + 16 transposes
    assert mm["GU"] == KB + KB, mm
    assert mm["DN"] == IB * 2 + IB, mm
    assert r["trace_s"] + r["neff_bir_s"] < 600  # far below GLM_WARMUP_STALL_S (1200 s)


# --------------------------------------------------------------------------------------------- (c) dispatch


@pytest.mark.parametrize("M", [1025, 2048, 4096, 8192, 16384])
def test_ffn_auto_sends_prefill_moe_to_the_fp8_kernel(M, monkeypatch):
    """ffn_auto -> ffn_fp8_prefill -> routed_fp8_prefill -> the NKI kernel (a recording stand-in) for every sampled
    prefill M; dequant_blk only ever sees the shared shard (sh_gu / sh_dn), never w_gu / w_dn; cte_hybrid never runs."""
    M_ = M
    hs, i = 1024, 512  # small hidden / intermediate keep the CPU router and shared GEMMs quick
    g = torch.Generator().manual_seed(M)
    w = synthetic_weights(hs, i, seed=1)
    w.update(gate=(torch.randn(288, hs, generator=g) * 0.05).to(torch.bfloat16), bias=torch.randn(288, generator=g) * 0.01,
             slot_ids=torch.tensor([float(3 + 31 * s) for s in range(EL)]),
             sh_gu=(torch.randn(128, hs, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
             sh_gu_s=torch.rand(2, hs // 128, generator=g) * 1e-3,
             sh_dn=(torch.randn(hs, 64, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
             sh_dn_s=torch.rand(hs // 128, 1, generator=g) * 1e-3)
    calls, deq = [], []
    real_deq = moe.dequant_blk

    def spy_deq(wt, s, dtype=torch.bfloat16):
        deq.append(next((k for k in ("w_gu", "w_dn", "sh_gu", "sh_dn") if w[k] is wt), "other"))
        return real_deq(wt, s, dtype)

    def standin(*args):
        calls.append(tuple(args[0].shape))
        return args[1].clone()

    monkeypatch.setattr(moe, "dequant_blk", spy_deq)
    monkeypatch.setattr(moe, "routed_cte_hybrid", lambda *a: pytest.fail("cte_hybrid must not run"))
    monkeypatch.setattr(moe, "ffn_cte_hybrid", lambda *a: pytest.fail("cte_hybrid must not run"))
    prev = moe.use_fp8_prefill_kernel(standin)
    try:
        x = (torch.randn(M_, hs, generator=g)).to(torch.bfloat16)
        out = moe.ffn_auto(x, w)
    finally:
        moe.use_fp8_prefill_kernel(prev)
    assert calls == [(M_, hs)], calls
    assert sorted(deq) == ["sh_dn", "sh_gu"], deq  # no in-graph dequant of the experts on the prefill path
    assert out.dtype == torch.float32 and out.shape == (M_, hs)


class _StandIn:
    """A pure-torch stand-in for a `wrap_nki` kernel (indexable by the grid like the real one), so that dynamo traces
    the torch side of the prefill path on CPU: the NKI HOP itself does not trace on CPU (`N not in kernel registry`, the
    device-proven decode path alike), on device the region traces it as today's kernels."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        assert grid == moe.KERNEL_PROGS
        return self.fn


def _standins():
    def fnz(input_tensor, col_start_id, n_cols, chunk_size):
        T, C = input_tensor.shape
        return torch.full((C, T), -1, dtype=torch.int32), torch.zeros(C, dtype=torch.int32)

    def flat(input_tensor, f_len, output_len, row_offsets, row_offsets_start, padding_val):
        return torch.full((output_len,), padding_val, dtype=torch.int32) + row_offsets.sum() * 0

    def kern(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
        M, H = x.shape
        planes = [torch.zeros(M, w_dn.shape[1] // H, dtype=x.dtype) for _ in range(3)]
        return (sh + tok.sum().float() * 0 + trips.sum().float() * 0 + aff.sum() * 0, *planes)

    return {"find_nonzero_indices": _StandIn(fnz), "indexed_flatten": _StandIn(flat),
            **{name: _StandIn(kern) for name in moe.PREFILL_KERNELS}}


@pytest.mark.parametrize("M", [1025, 4096, 16384])
def test_prefill_ffn_traces_as_one_graph(M, monkeypatch):
    """The engine compiles every region with fullgraph=True (`runtime.compile`): the prefill FFN (`ffn_auto` at
    M > 1024: shared shard, router, slot mapping, `prefill_tiles`, the kernel) traces as ONE dynamo graph with the three
    NKI calls stood in by pure-torch functions; the traced graph runs and returns [M, H] fp32."""
    import torch._dynamo

    hs, i = 1024, 512
    g = torch.Generator().manual_seed(M)
    w = synthetic_weights(hs, i, seed=1)
    w.update(gate=(torch.randn(288, hs, generator=g) * 0.05).to(torch.bfloat16),
             bias=torch.randn(288, generator=g) * 0.01, slot_ids=torch.tensor([float(3 + 31 * s) for s in range(EL)]),
             sh_gu=(torch.randn(128, hs, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
             sh_gu_s=torch.rand(2, hs // 128, generator=g) * 1e-3,
             sh_dn=(torch.randn(hs, 64, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
             sh_dn_s=torch.rand(hs // 128, 1, generator=g) * 1e-3)
    monkeypatch.setattr(moe, "_PREFILL", _standins())
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    x = torch.randn(M, hs, generator=g).to(torch.bfloat16)
    out = torch.compile(moe.ffn_auto, backend=backend, fullgraph=True, dynamic=False)(x, w)
    torch._dynamo.reset()
    assert len(graphs) == 1 and out.shape == (M, hs) and out.dtype == torch.float32


def test_dispatch_table():
    assert moe.ffn_partial is moe.ffn_auto and moe.IMPLS["ffn_partial"]["auto"] is moe.ffn_auto
    assert moe.IMPLS["ffn_partial"]["fp8_prefill"] is moe.ffn_fp8_prefill
    assert moe.IMPLS["ffn_partial"]["cte_hybrid"] is moe.ffn_cte_hybrid  # the non-default control
    from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig

    assert EngineConfig().ffn_impl == "auto"
    import inspect

    src = inspect.getsource(moe.ffn_auto)
    assert "ffn_fp8_prefill(x_all, w)" in src and "cte_hybrid" not in src.split('"""')[2]
    for fn in (moe.ffn_fp8_prefill, moe.routed_fp8_prefill, moe.prefill_tiles, moe.prefill_kernel_args):
        body = inspect.getsource(fn).split('"""')[2]
        assert "dequant_blk" not in body and "w_gu_s\"], " not in body.replace("reshape", ""), fn.__name__


# --------------------------------------------------------------------------------------------- (s) static


def test_no_vllm_neuron_import_in_glmflash():
    """No Python source under glmflash imports vllm / vllm_neuron (import, from-import or importlib), and none but this
    test names the vllm_neuron package at all (round 15 removed the last three: cte_hybrid's mapping helpers and its
    kernel wrapper)."""
    import ast

    me = Path(__file__).resolve()
    bad, named = [], []
    for f in sorted((ROOT / "merlin/serving/glm5_flash").rglob("*.py")):
        src = f.read_text()
        for node in ast.walk(ast.parse(src)):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                    "import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant):
                mods = [str(node.args[0].value)]
            bad += [f"{f.relative_to(ROOT)}:{m}" for m in mods if m.split(".")[0] in ("vllm", "vllm_neuron")]
        if f.resolve() != me and "vllm_neuron" in src:
            named.append(str(f.relative_to(ROOT)))
    assert not bad, bad
    assert not named, named


_MODS = r"""
import os, sys
os.environ["NKI_SIMULATOR"] = "1"
import libtorch_neuronx_lite  # the image's runtime loads some vllm_neuron patch modules itself
base = {k for k in sys.modules if k.split(".")[0] == "vllm_neuron"}
sys.path.insert(0, sys.argv[1])
import torch
import merlin.serving.glm5_flash.neuron.ops.moe as moe
import merlin.serving.glm5_flash.neuron.engine.engine
import merlin.serving.glm5_flash.service.selftest
from merlin.serving.glm5_flash.neuron.tests.test_moe_fp8_prefill import synthetic_weights, inputs, routing
w = synthetic_weights(1024, 512, seed=1)
x, sh = inputs(300, 1024)
moe.routed_fp8_prefill(x, routing(300, "partial"), w, sh)  # the prefill path runs (simulator)
now = {k for k in sys.modules if k.split(".")[0] == "vllm_neuron"}
print("ADDED", sorted(now - base))
print("FUNCTIONAL", sorted(k for k in now if k.startswith("vllm_neuron.functional")))
"""


def test_prefill_path_loads_no_vllm_neuron_module():
    """Importing the engine, the ops and the self-test and running the prefill MoE path loads no vllm_neuron module
    beyond those the image's runtime (`libtorch_neuronx_lite`) loads itself, and nothing of vllm_neuron.functional
    (the inherited prefill helpers)."""
    env = _sub_env(Path("/tmp"))
    env["NKI_SIMULATOR"] = "1"
    proc = subprocess.run([sys.executable, "-c", _MODS, str(ROOT)], capture_output=True, text=True, env=env, cwd="/tmp",
                          timeout=900)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(("ADDED", "FUNCTIONAL"))]
    assert proc.returncode == 0 and lines == ["ADDED []", "FUNCTIONAL []"], proc.stdout[-2000:] + proc.stderr[-2000:]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
