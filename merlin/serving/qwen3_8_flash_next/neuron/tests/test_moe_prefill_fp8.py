"""CPU tests of the gathered FP8 prefill path (ops/moe.py `routed_gathered_fp8`, ops/moe_prefill_fp8_nki.py).

`emulate_gathered` is a torch transcription of `moe_gathered_fp8`: the same loop schedule (two programs, two block
slots per trip, block positions (2 j + slot) nprog + p, n_iter trips), the same token lists and out-of-bounds pad
rule (a pad id must be out of range of the x rows and of every program's partial rows, its flat weight index out of
range of the flattened affinities), the same weight gather by flat index, the same per-partition scale
tables (gate/up K-tile k = rows {p KH + k}), the same BF16 roundings (x * s_gu and h * s_dn once each) and fp32 sums.
The mapping tests walk the kernel's schedule over `gathered_mapping`'s outputs and check that every local
(token, expert) assignment is computed exactly once with its weight, on synthetic routings and on the real layer-1
router of every EP8 rank (random rows and the real-text proxy). The simulator tests run the NKI kernel itself
(nki.simulate) against the emulation and the fp32 reference, at the real H / I, including the real layer-1 experts.
None of this shows the kernel is right on the device: the startup self-test (`fp8_routed_self_test`) does.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_prefill_fp8.py
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as F8
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import (_fp8_experts, _reference_fp32,
                                                                                 emulate_kernel)

P = 128
NPROG = 2
FP8_DIR = Path("/scratch/models/Qwen3.8-Flash-Next-FP8")
needs_ckpt = pytest.mark.skipif(not (FP8_DIR / "config.json").exists(), reason="needs the FP8 checkpoint")


def _row_weights(tok, tokf, affl, r, T):
    """The kernel's weight gather for token list row r: affl[tokf[r]] where in bounds (the listed rows), checking
    that exactly the pads are out of bounds and that tokf indexes (t, e) of the [T, E_L + 2] affinities."""
    t, f = tok[r].long(), tokf[r].long()
    n = affl.shape[0]
    ok = t < T
    assert tuple(affl.shape) == (n, 1) and n % T == 0
    assert bool((f[ok] >= 0).all()) and bool((f[ok] < n).all()) and bool((f[~ok] >= n).all()), (t, f)
    assert bool((f[ok] // (n // T) == t[ok]).all())
    return affl[f[ok], 0]


def emulate_gathered(x, w_gu, w_gu_sp, w_down, w_down_sp, tok, tokf, affl, b2e, brow, n_iter, nprog: int = NPROG):
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    KH, nit = H // P, I // P
    NR, R = tok.shape
    NB = b2e.shape[0]
    assert tuple(n_iter.shape) == (1, 1) and tuple(tokf.shape) == (NR, R)
    xf = x.float()
    parts = torch.zeros(nprog * T, H)  # rows p*T + t: program p's partial
    for p in range(nprog):
        for j in range(int(n_iter[0, 0])):
            for s in range(2):
                b = (2 * j + s) * nprog + p
                assert b < NB, (b, NB)
                e, r = int(b2e[b, 0]), int(brow[b, 0])
                assert 0 <= e < EL and 0 <= r < NR, (e, r)
                t = tok[r].long()
                assert bool(((t >= 0) & ((t < T) | (t >= nprog * T))).all()), t  # pads skip every partial row
                ok = t < T
                rows = t[ok]
                if rows.numel() == 0:
                    continue
                assert rows.unique().numel() == rows.numel()
                n = rows.numel()
                sgh = w_gu_sp[e].float().view(P, KH, 2, nit).reshape(H, 2, nit)  # partition q, tile k = row q*KH+k
                xs = (xf[rows][:, :, None, None] * sgh[None]).bfloat16().float()  # [n, h, g, ib]
                gu = torch.einsum("nhgb,hgbi->ngbi", xs, w_gu[e].float().view(H, 2, nit, P))
                h = F.silu(gu[:, 0]) * gu[:, 1]  # [n, ib, i]
                sdq = w_down_sp[e].float().view(P, nit, KH)  # [q, it, hb]: partition q's copy
                hs = (h.view(n, nit, 1, P) * sdq.permute(1, 2, 0)[None]).bfloat16().float()  # [n, it, hb, q]
                y = torch.einsum("nabi,aibh->nbh", hs, w_down[e].float().view(nit, P, KH, P)).reshape(n, H)
                parts[p * T + rows] += _row_weights(tok, tokf, affl, r, T).float()[:, None] * y
    return parts


def visited(tok, tokf, affl, b2e, brow, n_iter, T, nprog: int = NPROG):
    """The (token, expert, weight) triples the kernel's schedule computes, in order, plus structural checks."""
    NR, R = tok.shape
    NB = b2e.shape[0]
    nper = T // R
    out = []
    for p in range(nprog):
        for j in range(int(n_iter[0, 0])):
            for s in range(2):
                b = (2 * j + s) * nprog + p
                assert b < NB, (b, NB)
                e, r = int(b2e[b, 0]), int(brow[b, 0])
                assert 0 <= r < NR, (b, r)
                t = tok[r].long()
                pad = t >= T
                assert bool((t[pad] == nprog * T).all())
                wts = _row_weights(tok, tokf, affl, r, T)
                if r >= (NR // nper - 2) * nper:  # an empty column's row: the loop's padding positions
                    assert bool(pad.all())
                    continue
                assert r // nper == e, (b, r, e)  # the block's expert owns its token list row
                real = t[~pad]
                assert bool((real[1:] > real[:-1]).all())  # ascending, distinct
                assert int((~pad).sum()) > 0  # an active block has rows
                assert bool((tokf[r][~pad].long() % (NR * R // T) == e).all())  # the weight of (t, e)
                out += [(int(tt), e, float(a)) for tt, a in zip(real, wts)]
    return out


def _skewed_routing(T, EL, es, hot=16, share=0.6, seed=0):
    """Top-10 distinct global ids per row: each slot picks one of `hot` local experts with probability `share`."""
    g = torch.Generator().manual_seed(seed)
    tid = torch.empty(T, M.TOP_K, dtype=torch.long)
    for t in range(T):
        chosen = []
        while len(chosen) < M.TOP_K:
            c = (es + int(torch.randint(0, hot, (1,), generator=g)) if float(torch.rand(1, generator=g)) < share
                 else int(torch.randint(0, M.N_EXPERTS, (1,), generator=g)))
            if c not in chosen:
                chosen.append(c)
        tid[t] = torch.tensor(chosen)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), -1)
    return tw, tid


def _routing(case, T, EL, es, seed=0):
    if case == "skewed":
        return _skewed_routing(T, EL, es, seed=seed)
    if case == "one_hot":  # every row on local expert es + 1: T / R blocks of one expert, both programs
        tw, tid = M.fp8_self_test_routing(T, EL, es, "none", seed=seed)
        tid[:, 3] = es + 1
        return tw, tid
    return M.fp8_self_test_routing(T, EL, es, case, seed=seed)


def _check_mapping(tw, tid, EL, es, T, rows):
    wl, lid, _ = M.local_routing(tw, tid, es, EL)
    aff = M._dense_affinities_select(wl, lid, EL)
    tok, tokf, affl, b2e, brow, n_iter = M.gathered_mapping(M._dense_affinities_select(wl, lid, EL + 2), rows)
    assert tuple(tok.shape) == ((EL + 2) * (T // rows), rows) and tuple(affl.shape) == (T * (EL + 2), 1)
    assert tok.dtype == tokf.dtype == b2e.dtype == brow.dtype == n_iter.dtype == torch.int32
    got = visited(tok, tokf, affl, b2e, brow, n_iter, T)
    nz = (aff != 0).nonzero().tolist()
    want = [(t, e, float(aff[t, e])) for t, e in nz]
    assert Counter(got) == Counter(want)  # every local assignment once, with its weight; nothing else
    n_e = (aff != 0).sum(0)
    A = int(((n_e + rows - 1) // rows).sum())
    per_prog = [max(A - p + NPROG - 1, 0) // NPROG for p in range(NPROG)]  # blocks b < A with b % NPROG == p
    assert n_iter.flatten().tolist() == [max((c + 1) // 2 for c in per_prog)]  # the busiest program's trips
    return A, b2e.shape[0]


@pytest.mark.parametrize("rows", [32, 64, 128])
@pytest.mark.parametrize("T", [128, 512, 1024, 2048])
@pytest.mark.parametrize("case", ["uniform", "skewed", "all", "none", "one_hot"])
def test_mapping_computes_every_assignment_once(case, T, rows):
    EL, es = 64, 64 * 3
    tw, tid = _routing(case, T, EL, es, seed=T + rows)
    A, NB = _check_mapping(tw, tid, EL, es, T, rows)
    if case == "none":
        assert A == 0
    assert A + 2 * NPROG <= NB


def test_mapping_worst_case_block_count():
    """A routing that maximizes the block count (63 experts with one row each, the rest on one expert) fits NB."""
    EL, es, T, rows = 64, 0, 512, 64
    tw, tid = M.fp8_self_test_routing(T, EL, es, "none", seed=1)
    tid[:, 0] = 0
    for e in range(1, EL):
        tid[e, 1] = e
    A, NB = _check_mapping(tw, tid, EL, es, T, rows)
    assert A == T // rows + EL - 1 and A + 2 * NPROG <= NB


def test_gathered_scales_layout():
    EL, KH, nit = 3, 20, 5
    g = torch.Generator().manual_seed(0)
    s_gu = torch.rand(EL, KH, 2, nit, generator=g).bfloat16()
    s_dn = torch.rand(EL, nit, KH, generator=g).bfloat16()
    sg, sd = M.gathered_scales(s_gu, s_dn)
    sg, sd = sg.view(EL, P, KH, 2, nit), sd.view(EL, P, nit, KH)
    for e, p, k in [(0, 0, 0), (1, 6, 7), (2, 127, 19), (1, 64, 0), (0, 63, 19)]:
        assert torch.equal(sg[e, p, k], s_gu[e, (p * KH + k) // P])
        assert torch.equal(sd[e, p], s_dn[e])


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.fixture
def emulated(monkeypatch):
    monkeypatch.setattr(M, "_GATHERED_FP8", {2: emulate_gathered})
    monkeypatch.setattr(M, "_ACTIVE_FP8", {2: emulate_kernel})
    monkeypatch.setattr(M, "routed_auto", M.routed_torch_dense)


@pytest.mark.parametrize("rows", [32, 64, 128])
@pytest.mark.parametrize("case", ["uniform", "skewed", "all", "none", "one_hot"])
def test_emulated_kernel_matches_fp32_reference(emulated, case, rows):
    EL, H, I, es, T = 8, 512, 256, 8, 256
    w = _fp8_experts(EL, H, I, seed=rows)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(rows)).bfloat16()
    tw, tid = _routing(case, T, EL, es, seed=rows)
    got = M.routed_gathered_fp8(x, tw, tid, w, es, rows=rows)
    want = _reference_fp32(x, tw, tid, w, es)
    if case == "none":
        assert bool((got == 0).all()) and bool((want == 0).all())
        return
    assert _rel(got, want) < 1e-2, _rel(got, want)


@pytest.mark.parametrize("T,path", [(16, "active"), (64, "active"), (100, "gathered"), (128, "gathered"),
                                    (192, "gathered"), (200, "gathered"), (256, "gathered")])
def test_fp8_gathered_dispatch(emulated, monkeypatch, T, path):
    EL, H, I, es = 8, 512, 256, 8
    w = _fp8_experts(EL, H, I, seed=4)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    tw, tid = _routing("skewed", T, EL, es, seed=T)
    calls = []
    for name in ("routed_active_fp8", "routed_gathered_fp8", "routed_fp8_grouped"):
        real = getattr(M, name)
        monkeypatch.setattr(M, name, lambda *a, _r=real, _n=name, **k: calls.append(_n) or _r(*a, **k))
    got = M.IMPLS["routed_experts"]["fp8_gathered"](x, tw, tid, w, None, es)
    want = [{"active": "routed_active_fp8", "gathered": "routed_gathered_fp8", "grouped": "routed_fp8_grouped"}[path]]
    assert calls == want
    calls.clear()
    assert torch.equal(M.IMPLS["routed_experts"]["fp8"](x, tw, tid, w, None, es), got)  # the engine's impl: the same
    assert calls == want
    calls.clear()
    M.IMPLS["routed_experts"]["fp8_grouped"](x, tw, tid, w, None, es)
    assert calls == ["routed_active_fp8" if T <= 64 else "routed_fp8_grouped"]
    assert _rel(got, _reference_fp32(x, tw, tid, w, es)) < 2e-2


@pytest.mark.parametrize("T", [100, 192, 200])
def test_fp8_gathered_pads_to_128_instead_of_grouped(emulated, T):
    """A T that is not a multiple of 128 (192: 64 decode slots with MTP k = 2) runs the gathered kernel on T padded
    with routing-free rows, bitwise the kernel on the explicitly padded input cut back to T; only a host without the
    kernel falls back to the grouped dequant."""
    EL, H, I, es = 8, 512, 256, 0  # es = 0: the pad rows' id -1 must still be non-local
    w = _fp8_experts(EL, H, I, seed=7)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    tw, tid = _routing("skewed", T, EL, es, seed=T)
    got = M.IMPLS["routed_experts"]["fp8"](x, tw, tid, w, None, es)
    assert got.shape == x.shape and got.dtype == x.dtype
    n = -T % 128
    xp = torch.cat([x, torch.randn(n, H, generator=torch.Generator().manual_seed(1)).bfloat16()])  # pad x unused
    twp = torch.cat([tw, torch.zeros(n, tw.shape[1], dtype=tw.dtype)])
    tidp = torch.cat([tid, torch.full((n, tid.shape[1]), -1, dtype=tid.dtype)])
    assert torch.equal(got, M.routed_gathered_fp8(xp, twp, tidp, w, es)[:T])
    assert _rel(got, _reference_fp32(x, tw, tid, w, es)) < 2e-2
    px, ptw, ptid = M.pad_rows(x, tw, tid)
    assert px.shape[0] == T + n and bool((px[T:] == 0).all()) and bool((ptw[T:] == 0).all())
    assert bool((ptid[T:] == -1).all()) and torch.equal(px[:T], x) and torch.equal(ptid[:T], tid)


def test_fp8_gathered_without_kernel_falls_back_to_grouped(emulated, monkeypatch):
    EL, H, I, es, T = 8, 512, 256, 8, 192
    w = _fp8_experts(EL, H, I, seed=8)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16()
    tw, tid = _routing("uniform", T, EL, es, seed=T)
    monkeypatch.setattr(M, "_GATHERED_FP8", None)
    calls = []
    real = M.routed_fp8_grouped
    monkeypatch.setattr(M, "routed_fp8_grouped", lambda *a, **k: calls.append(1) or real(*a, **k))
    got = M.IMPLS["routed_experts"]["fp8_gathered"](x, tw, tid, w, None, es)
    assert calls == [1] and _rel(got, _reference_fp32(x, tw, tid, w, es)) < 2e-2


def test_moe_block_fp8_gathered(emulated):
    EL, H, I, es, T = 8, 512, 256, 0, 128
    w = _fp8_experts(EL, H, I, seed=5)
    g = torch.Generator().manual_seed(9)
    w.update(gate=torch.randn(M.N_EXPERTS, H, generator=g).bfloat16(), expert_start=es)
    w["gate"][:EL] *= 4  # route most rows to local experts
    x = torch.randn(T, H, generator=g).bfloat16()
    new = M.moe_block(x, w, "torch_topk_first", "fp8_gathered", "torch")
    cur = M.moe_block(x, w, "torch_topk_first", "torch_dense", "torch")
    assert getattr(M.IMPLS["routed_experts"]["fp8_gathered"], "fp8_native", False)
    assert _rel(new, cur) < 2e-2


def test_self_test_gathered_passes_and_catches_a_wrong_kernel(emulated, monkeypatch):
    EL, H, I, es = 8, 512, 256, 16
    w = dict(_fp8_experts(EL, H, I, seed=11), expert_start=es)
    run = lambda fn, *a: fn(*a)  # noqa: E731
    res = M.fp8_routed_self_test(w, "cpu", rows=(1, 16, 128, 256), routed="fp8_gathered", run=run,
                                 log=lambda *a: None)
    assert [(r["T"], r["case"]) for r in res] == [(1, "uniform"), (16, "uniform"), (128, "uniform"), (256, "uniform"),
                                                  (1, "none"), (16, "all"), (256, "all"), (128, "none"),
                                                  (128, "sparse1"), (128, "sparse3"), (128, "sparse7"),
                                                  (128, "padded"), (256, "padded")]

    def loses_last_trip(*args):  # every program stops one trip early
        n_iter = args[-1].clone()
        n_iter[0, 0] = max(int(n_iter[0, 0]) - 1, 0)
        return emulate_gathered(*args[:-1], n_iter)

    monkeypatch.setattr(M, "_GATHERED_FP8", {2: loses_last_trip})
    with pytest.raises(RuntimeError, match="self-test failed"):
        M.fp8_routed_self_test(w, "cpu", rows=(1, 256), routed="fp8_gathered", run=run, log=lambda *a: None)


# --------------------------------------------------------------------------------------------- real layer 1
@pytest.fixture(scope="module")
def layer1_gate():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.weights import Fp8Checkpoint
    from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX

    return Fp8Checkpoint(str(FP8_DIR)).get(TEXT_PREFIX + "layers.1.mlp.gate.weight", torch.bfloat16)


@pytest.fixture(scope="module")
def text_rows():
    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    return text_proxy_rows(str(FP8_DIR), 2048)


@needs_ckpt
@pytest.mark.parametrize("rows_src", ["random", "text"])
@pytest.mark.parametrize("T", [512, 1024, 2048])
def test_mapping_real_layer1_router_every_rank(layer1_gate, text_rows, rows_src, T):
    """The real layer-1 router (top-10 of 512) on random rows and on the real-text proxy: for every EP8 rank, the
    schedule computes each local assignment exactly once."""
    H = layer1_gate.shape[1]
    x = (torch.randn(T, H, generator=torch.Generator().manual_seed(T)).bfloat16() if rows_src == "random"
         else text_rows[:T])
    tw, tid, _ = M.moe_router_torch_topk_first(x.float(), layer1_gate.float())
    for rank in range(8):
        EL, es = 64, 64 * rank
        A, NB = _check_mapping(tw, tid, EL, es, T, M.FP8_GATHER_ROWS)
        assert 0 < A and A + 2 * NPROG <= NB


@pytest.fixture(scope="module")
def layer1_rank0():
    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe

    return load_moe(str(FP8_DIR), 1, 0)


@needs_ckpt
@pytest.mark.parametrize("rows_src", ["random", "text"])
def test_real_layer1_experts_emulated(emulated, layer1_rank0, text_rows, rows_src):
    """Rank 0's real layer-1 experts and router, T = 512: the emulated kernel through `routed_gathered_fp8` against
    the host fp32 reference on the same FP8 bytes (the self-test's oracle)."""
    w, T = layer1_rank0, 512
    H = w["gate"].shape[1]
    x = (torch.randn(T, H, generator=torch.Generator().manual_seed(3)).bfloat16() if rows_src == "random"
         else text_rows[:T])
    tw, tid, _ = M.moe_router_torch_topk_first(x.float(), w["gate"].float())
    got = M.routed_gathered_fp8(x, tw, tid, w, w["expert_start"])
    want = M.routed_fp8_reference(x, tw, tid, w, w["expert_start"])
    assert _rel(got, want) < 1e-2, _rel(got, want)


# --------------------------------------------------------------------------------------------- NKI simulator
def _sim(*args):
    np = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    nki = pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_fp8_nki as K

    def to_np(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == F8.FP8:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.contiguous().numpy()

    o = nki.simulate(nki.jit(K.moe_gathered_fp8))[NPROG](*[to_np(a) for a in args])
    return torch.from_numpy(np.asarray(o, dtype=np.float32))


@pytest.mark.parametrize("T,rows,case", [(256, 64, "skewed"), (128, 32, "uniform"), (256, 128, "one_hot"),
                                         (128, 64, "none"), (128, 64, "sparse1"), (128, 64, "sparse3"),
                                         (128, 64, "sparse7"), (256, 64, "padded")])
def test_simulator_real_shapes(T, rows, case):
    """The NKI kernel in the CPU simulator at H = 2560, I = 640 vs the emulation and the fp32 reference, including
    the shortest schedules (1, 3, 7 blocks: one or two trips) and a padded chunk (two experts sharing their full
    blocks' rows), the pattern of plan 15's j121 oracle failure."""
    EL, H, I, es = 8, M.HIDDEN, M.INTER, 16
    w = _fp8_experts(EL, H, I, seed=T + rows)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(rows)).bfloat16()
    tw, tid = _routing(case, T, EL, es, seed=rows)
    args = M.gathered_fp8_inputs(x, tw, tid, w, es, rows)
    parts = _sim(*args)
    assert tuple(parts.shape) == (NPROG * T, H)
    got = parts.view(NPROG, T, H).sum(0)
    if case == "none":
        assert bool((got == 0).all())
        return
    emu = emulate_gathered(*args).view(NPROG, T, H).sum(0)
    want = _reference_fp32(x, tw, tid, w, es)
    assert bool(torch.isfinite(got).all())
    assert _rel(got, emu) < 2e-3, _rel(got, emu)
    assert _rel(got, want) < 1e-2, _rel(got, want)


@needs_ckpt
def test_simulator_real_layer1_experts(layer1_rank0, text_rows):
    """The NKI kernel in the simulator on rank 0's real layer-1 experts, the real router on the text proxy, T = 512,
    against the host fp32 reference."""
    w, T = layer1_rank0, 512
    x = text_rows[:T]
    tw, tid, _ = M.moe_router_torch_topk_first(x.float(), w["gate"].float())
    got = _sim(*M.gathered_fp8_inputs(x, tw, tid, w, w["expert_start"])).view(NPROG, T, -1).sum(0)
    want = M.routed_fp8_reference(x, tw, tid, w, w["expert_start"])
    assert bool(torch.isfinite(got).all())
    assert _rel(got, want) < 1e-2, _rel(got, want)
