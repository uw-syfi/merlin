"""CPU tests (no device) of the round-17 fused KDA decode kernel `ops/kda_decode_fused_nki.kda_decode_fused_tkg` through
its production entry point `kda.kda_decode` (default impl "nki": `kda._FUSED_K[2]`, `wrap_nki` on the LNC2 grid, from
the layer input rows x to the two programs' fp32 o_proj partials, summed in torch) under the NKI CPU simulator
(NKI_SIMULATOR=1); the compile tests run neuronx-cc (NKI -> BIR -> NEFF for trn2, LNC2) and BIRSim on the compiled
program, without executing anything on a device.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_decode_fused_nki.py     (from a /tmp working directory)

Reference (the self-test's, `selftest.kda_decode_vs_torch_check`): the CPU stand-in for the COMPILED torch decode block
(`kda_compiled_torch.gate32`: the gate products f_b(f_a), g_b(g_a) kept fp32) run from the kernel's OWN yin
(`kda.kda_decode_from_yin`), so both conv states derive from the same bf16 projections; the partial is compared at the
reference's own output precision (on CPU the torch o_proj GEMM rounds to bf16; on device the compiled one keeps fp32).
The kernel's yin against the CPU GEMM `F.linear(x, w_in)`: `selftest.inproj_check` (<= 1 bf16 ulp per element up to
the fp32 accumulation-order allowance at cancellations, rel <= 2e-3). Limits: the frozen self-test limits (state 1e-4,
partial 1.5e-3, conv bitwise); the kernel is asserted far inside them (state <= 1e-5, partial <= 5e-4).

(a) real shards (tp 8: layers 0 and 4, ranks 0 and 7) at B 1 / 8 / 16 / 32 on distinct slots (B 32: slots drawn with
    repeats from 17-slot pools, as only 16 request slots exist), non-zero conv / ssm in every slot; the state also
    against the stand-in from x (its own CPU GEMM);
(b) padded batches (B 8 with 5 rows, B 16 with 13, B 32 with 29; padded rows on slot 0 as the engine pads): every row
    finite, the valid rows equal the unpadded call's;
(c) two chained steps on the same slots (the engine's pool writes in between: slot reuse), against the reference
    chained the same way;
(d) synthetic shard with g at its lower bound (-5) and beta ~ 1, B 8 / 16;
(e) the load-time layouts are exact copies (`kda.decode_layouts`), the kernel's tile order is kda's, the slots are
    clamped, the kernel's arguments are views / the shard's tensors;
(f) activation: `kda.kda_decode(x, w, conv_pool, ssm_pool, slots)` (no impl, no env) launches the fused kernel once on
    grid 2 and runs no torch F.linear with w_in / o_proj and no fusion_barrier; impl "nki_r11" runs round 11's kernel;
    impl "torch" gathers the pools;
(g) NEFF compile + BIRSim at B 8 / 16 (real shards) against the simulator and the reference; neuronx-cc perf-sim spans
    at B 8 / 16 (recorded, kda.md);
(h) the DMA rule at trace time (round 11's: runtime offsets only as HWDGE scalar-offset reads of the two 2-D pool views;
    every other DMA static; every write to the kernel's outputs; no vector offset, dma_transpose or stride-0
    partition pattern; no compute instruction at a runtime offset);
(i) fp32 numerics at trace time: bf16 TensorE operands only for the in-projection, the gate products, the b selectors,
    the o_proj and bit-exact transposes; the fp32 -> bf16 roundings are exactly yin's (one per in-projection tile and
    the b rows) and z; the bf16-gate variant adds exactly the two gate-product roundings;
(j) resident SBUF (every allocation, `kda_decode_fused_nki.sbuf_plan`) and the kernel's DMA bytes per program, at B
    8 / 16 / 32 (recorded): <= 136 KiB at B 16 (plan 9 it 2; round 17: 90); every weight byte read once.
(k) plan 9: the production kernel against round 17's retained kernel (impl "nki_r17") at B 1 / 8 / 16 / 32 (conv,
    yin and state bitwise, partial fp32-close, deterministic).
One JSON row per case in logs/kda/decode_fused_nki.jsonl (or $GLM_KDA_FUSED_ROWS).
"""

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
import torch.nn.functional as F  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import (bf16_gate_fused_decode_kernel, compiled_torch_decode,  # noqa: E402
                                                      gate32)
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import block_inputs, checkpoint, synthetic_shard  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_KDA_FUSED_ROWS", ROOT / "logs/kda/decode_fused_nki.jsonl"))
LIM = selftest.KDA_DEC_LIMITS  # frozen: state 1e-4, partial 1.5e-3
TIGHT_SSM, TIGHT_OUT = 1e-5, 5e-4
SLOTS = 17
TP = 8
SBUF_BUDGET = 136 * 1024  # round 17: <= ~90 KiB at B 16; plan 9 it 2: + 2 ring slots and the 4 o_proj^T slots (48
#                            KiB) -> 130.4 KiB at B 16 (the region gate checks for spills)
SBUF_BUDGET_A = 152 * 1024  # plan 8 stage A (in place): + every state resident at B 16 (16 KiB) and the conv write
#                             staging (3.1 KiB) -> 149.6 KiB at B 16 (of 192 KiB per partition)
SBUF_BUDGET_B = 172 * 1024  # plan 8 stage B: + row b's masked k rows (B x 512 B), the block-diagonal u-row ring (6
#                             KiB), the group tiles, the o selectors (O_SEL "pe": 8.5 KiB) -> 168.6 KiB at B 16
SBUF_BUDGET_Q = 176 * 1024  # plan 7 (glm-gpu-01) ip_q: stage B + 2 partial staging slots (4 KiB) -> 172.6 KiB at B 16


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_kda_decode_fused_nki", kernel="kda_decode_fused_tkg")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def pools(Hl: int, seed: int, S: int = SLOTS):
    """Fresh 17-slot pools with a non-zero conv [S, 3, 3C] bf16 and ssm [S, Hl, 128, 128] fp32 in every slot."""
    g = torch.Generator().manual_seed(seed)
    conv = (torch.randn(S, 3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    return conv, torch.randn(S, Hl, 128, 128, generator=g) * 0.05


def rows_slots(B: int, seed: int, S: int = SLOTS):
    """B distinct slots of 1..S-1 (B < S); above that, B slots drawn from 1..S-1 with repeats (rows are independent)."""
    g = torch.Generator().manual_seed(seed)
    if B < S:
        return (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)
    return torch.randint(1, S, (B,), generator=g).to(torch.int32)


def fused_vs_reference(x, w, conv_pool, ssm_pool, slots):
    """(kernel outputs incl. yin, reference outputs, the self-test check's (score, detail)) for one decode step: the
    production kda_decode against the compiled-torch stand-in run from the kernel's own yin."""
    with torch.no_grad():
        k = K.kda_decode(x, w, conv_pool, ssm_pool, slots, with_yin=True)
        with gate32():
            r = K.kda_decode_from_yin(k[3], w, conv_pool, ssm_pool, slots)
    inproj = selftest.inproj_check(k[3], F.linear(x, w["w_in"]), x, w["w_in"])
    score, d = selftest.kda_decode_vs_torch_check([t.float() for t in k[:3]], [t.float() for t in r], inproj)
    return k, r, score, d


def tight(d) -> bool:
    return (d["finite"] and d["conv_equal"] and d["ssm"] <= TIGHT_SSM and d["out"] <= TIGHT_OUT
            and d["inproj"]["ok"])


# --------------------------------------------------------------------------------------------- (a) real shards


@pytest.fixture(scope="module", params=[(0, 0), (0, 7), (4, 0), (4, 7)], ids=lambda p: f"L{p[0]}r{p[1]}")
def shard(request):
    layer, rank = request.param
    return layer, rank, K.shard_kda(checkpoint(), layer, rank, TP)


@pytest.mark.parametrize("B", [1, 8, 16, 32])
def test_real_shard_against_compiled_torch_from_yin(shard, B):
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, B, seed=100 * layer + 10 * rank + B)
    conv_pool, ssm_pool = pools(8, seed=7 + layer + rank + B)
    slots = rows_slots(B, seed=B + rank)
    k, r, score, d = fused_vs_reference(x, w, conv_pool, ssm_pool, slots)
    t = compiled_torch_decode(x, w, conv_pool, ssm_pool, slots)  # the stand-in from x (its own CPU GEMM)
    ssm_x = _rel(k[2], t[2])
    _record(dict(kind="real_shard_vs_torch_from_yin", layer=layer, rank=rank, tp=TP, B=B, slots=slots.tolist(),
                 score=score, detail=d, ssm_vs_standin_from_x=ssm_x, ok=tight(d) and score <= 0.35))
    assert score <= 1.0 and tight(d), d
    assert score <= 0.35 and ssm_x <= TIGHT_SSM, (score, ssm_x)
    assert k[0].dtype == torch.float32 and k[0].shape == (B, 4096) and k[3].shape == (B, 3 * 1024 + 8 + 256)


@pytest.mark.parametrize("B,nv", [(8, 5), (16, 13), (32, 29)])
def test_padded_rows_on_slot_zero(shard, B, nv):
    """The engine pads a decode bucket with rows on slot 0 (duplicate slots, token 0): every row stays finite and the
    valid rows match the reference and the unpadded call."""
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, B, seed=7 * B + nv)
    x[nv:] = block_inputs(checkpoint(), layer, 1, seed=0).expand(B - nv, -1)  # the padded rows' token
    conv_pool, ssm_pool = pools(8, seed=B + nv + layer)
    slots = torch.cat([rows_slots(nv, seed=nv), torch.zeros(B - nv, dtype=torch.int32)])
    k, r, score, d = fused_vs_reference(x, w, conv_pool, ssm_pool, slots)
    alone = K.kda_decode(x[:nv], w, conv_pool, ssm_pool, slots[:nv], with_yin=True)
    same = [bool(torch.equal(a[:nv], b)) for a, b in zip(k, alone)]
    close = max(_rel(k[0][:nv], alone[0]), _rel(k[2][:nv], alone[2]))
    finite = all(bool(t.float().isfinite().all()) for t in k)
    _record(dict(kind="padded_rows_slot0", layer=layer, rank=rank, B=B, n_valid=nv, score=score, detail=d,
                 valid_rows_bitwise_as_unpadded=same, valid_rows_rel_to_unpadded=close, ok=tight(d) and finite))
    assert finite and tight(d), d
    assert same[1] and same[3] and close <= 1e-6, (same, close)  # conv and yin bitwise; partial / state fp32-close


def test_two_chained_steps_reuse_the_slots(shard):
    """Step 1 writes the pools (index_put, as the engine), step 2 reads the same slots: the kernel's states and
    partials follow the reference chained the same way (each step's reference from that step's kernel yin, on its
    own pools)."""
    layer, rank, w = shard
    B = 8
    conv_k, ssm_k = pools(8, seed=40 + layer + rank)
    conv_r, ssm_r = conv_k.clone(), ssm_k.clone()
    slots = rows_slots(B, seed=41)
    sl = slots.long()
    errs = []
    for step in range(2):
        x = block_inputs(checkpoint(), layer, B, seed=500 + step + layer)
        with torch.no_grad():
            k = K.kda_decode(x, w, conv_k, ssm_k, slots, with_yin=True)
            with gate32():
                r = K.kda_decode_from_yin(k[3], w, conv_r, ssm_r, slots)
        conv_k[sl], ssm_k[sl] = k[1], k[2]
        conv_r[sl], ssm_r[sl] = r[1], r[2]
        errs.append(dict(ssm=_rel(ssm_k, ssm_r), conv_equal=bool(torch.equal(conv_k, conv_r)),
                         out=_rel(k[0].to(torch.bfloat16).float(), r[0].float())))
    _record(dict(kind="chained_slot_reuse", layer=layer, rank=rank, B=B, steps=errs,
                 ok=all(e["conv_equal"] and e["ssm"] <= TIGHT_SSM and e["out"] <= TIGHT_OUT for e in errs)))
    assert all(e["conv_equal"] and e["ssm"] <= TIGHT_SSM and e["out"] <= TIGHT_OUT for e in errs), errs


# --------------------------------------------------------------------------------------------- (d) synthetic g ~ -5


def _synthetic(saturate=True):
    w = synthetic_shard(saturate=saturate)
    w.update(K.decode_layouts(w))
    return w


@pytest.mark.parametrize("B", [8, 16])
def test_synthetic_gate_at_lower_bound(B):
    w = _synthetic()
    g = torch.Generator().manual_seed(B)
    x = (torch.randn(B, 4096, generator=g) + 0.5).to(torch.bfloat16)  # positive mean: beta ~ 1
    yin = F.linear(x, w["w_in"])
    gk, beta = K._gate_beta(yin[:, 3 * 1024:3 * 1024 + 8], yin[:, 3 * 1024 + 8:3 * 1024 + 136], w, 8)
    assert float(gk.max()) < -4.99 and float(beta.min()) > 0.99, (float(gk.max()), float(beta.min()))
    conv_pool, ssm_pool = pools(8, seed=B + 1)
    _, _, score, d = fused_vs_reference(x, w, conv_pool, ssm_pool, rows_slots(B, seed=3))
    _record(dict(kind="synthetic_g_at_lower_bound", B=B, g_max=float(gk.max()), score=score, detail=d, ok=tight(d)))
    assert tight(d), d


# --------------------------------------------------------------------------------------------- (e) layouts, args


def test_load_time_layouts_are_exact_copies():
    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    w = _synthetic(saturate=False)
    Hl, C, D = 8, 1024, 128
    assert K.decode_tile_names(4) == KF.tile_names(4) and len(KF.tile_names(4)) == 14
    w_in, wt, wb = w["w_in"], w["w_in_t"], w["w_b_t"]
    assert wt.shape == (2, 14, 128, 32 * 128) and wt.dtype == torch.bfloat16
    assert wb.shape == (2, 128, 32 * 4) and wb.dtype == torch.bfloat16
    names = KF.tile_names(4)
    for p in (0, 1):
        for t, nm in enumerate(names):
            r0 = (3 * C + Hl if nm == "fa" else 3 * C + Hl + 128 if nm == "ga" else nm[1] * C + (4 * p + nm[0]) * D)
            for k, kt, n in ((0, 0, 0), (5, 3, 17), (127, 31, 127), (64, 16, 99)):
                assert torch.equal(wt[p, t, k, kt * 128 + n], w_in[r0 + n, kt * 128 + k])
        for k, kt, h in ((0, 0, 0), (77, 9, 3), (127, 31, 2)):
            assert torch.equal(wb[p, k, kt * 4 + h], w_in[3 * C + 4 * p + h, kt * 128 + k])
    used = torch.cat([wt.reshape(-1), wb.reshape(-1)]).float()
    rows = torch.cat([w_in[:3 * C + Hl], w_in[3 * C + Hl:].repeat(2, 1)]).float()  # f_a / g_a: one copy per program
    assert torch.equal(torch.sort(used).values, torch.sort(rows.reshape(-1)).values)  # a permutation: nothing lost
    for (h, c, t, s) in ((0, 0, 0, 0), (3, 77, 2, 1), (7, 127, 3, 2)):
        assert float(w["conv_t"][c, h, 3 * t + s]) == float(w["conv"][t, s * C + h * D + c])
    for (j, h, c) in ((0, 0, 0), (5, 3, 77), (127, 7, 127)):
        assert torch.equal(w["f_bT"][j, h, c], w["f_b"][h * D + c, j])
        assert torch.equal(w["g_bT"][j, h, c], w["g_b"][h * D + c, j])
    for (h, c, o) in ((0, 0, 0), (4, 9, 4095), (7, 127, 1234)):
        assert torch.equal(w["o_proj_t"][h, c, o], w["o_proj"][o, h * D + c])
    extra = sum(w[k].numel() * w[k].element_size() for k in ("w_in_t", "w_b_t", "conv_t", "f_bT", "g_bT", "o_proj_t"))
    _record(dict(kind="load_time_layouts", extra_bytes_per_layer=extra, extra_bytes_per_rank_34_layers=34 * extra,
                 ok=True))
    assert 38e6 < extra < 39e6  # 38.4 MB per KDA layer at tp 8 (1.31 GB over the 34 KDA layers)


def test_slots_clamped_and_arguments():
    w = _synthetic(saturate=False)
    conv_pool, ssm_pool = pools(8, seed=1)
    x = torch.zeros(4, 4096, dtype=torch.bfloat16)
    args = K.decode_fused_args(x, w, conv_pool, ssm_pool, torch.tensor([-3, 0, 16, 99], dtype=torch.int32))
    assert args[5].dtype == torch.int32 and args[5].tolist() == [[0, 0, 16, 16]]
    assert args[3].shape == (SLOTS, 9 * 1024) and args[3].data_ptr() == conv_pool.data_ptr()
    assert args[4].shape == (SLOTS, 8 * 128 * 128) and args[4].data_ptr() == ssm_pool.data_ptr()
    assert [a is w[k] for a, k in zip((args[1], args[2], args[6], args[7], args[8], args[10]),
                                      ("w_in_t", "w_b_t", "conv_t", "f_bT", "g_bT", "o_proj_t"))] == [True] * 6
    aux = args[9]
    assert aux.shape == (128, 2 * 8 + 1) and aux.dtype == torch.float32
    assert torch.equal(aux, K.decode_kernel_args(torch.zeros(4, 3 * 1024 + 264, dtype=torch.bfloat16), w, conv_pool,
                                                 ssm_pool, torch.zeros(4, dtype=torch.int32))[7])  # round 11's aux


def test_load_time_aux_and_flat_partial_add():
    """i15 plan 20: the load-time w["dec_aux"] is `_decode_aux` bitwise and is what the kernels get (no per-call
    compute); without it the region computes `_decode_aux`; `sum_parts` is parts[0] + parts[1] bitwise; int64 slots
    still reach the kernel as clamped int32."""
    w = _synthetic(saturate=False)
    conv_pool, ssm_pool = pools(8, seed=1)
    x = torch.zeros(4, 4096, dtype=torch.bfloat16)
    sl = torch.tensor([1, 3, 5, 7], dtype=torch.int32)
    assert torch.equal(w["dec_aux"].view(torch.int32), K._decode_aux(w, 8).view(torch.int32))
    assert K.decode_fused_args(x, w, conv_pool, ssm_pool, sl)[9] is w["dec_aux"]
    w2 = {k: v for k, v in w.items() if k != "dec_aux"}
    assert torch.equal(K.decode_fused_args(x, w2, conv_pool, ssm_pool, sl)[9], w["dec_aux"])
    assert K.decode_fused_args(x, w, conv_pool, ssm_pool, sl.long())[5].dtype == torch.int32
    g = torch.Generator().manual_seed(3)
    for B in (1, 8, 16, 32):
        parts = torch.randn(2, B, 4096, generator=g) * 1e3
        assert torch.equal(K.sum_parts(parts).view(torch.int32), (parts[0] + parts[1]).view(torch.int32))


def test_load_time_aux_device_free(monkeypatch):
    """i15 plan 20: under a device-free compile (the region gate sets NEURON_RT_FAKE_INSTANCE_TYPE) the load-time aux is
    the CPU's `_decode_aux` and nothing touches a device (j46: the device build segfaulted inside the gate)."""
    w = _synthetic(saturate=False)
    monkeypatch.setenv("NEURON_RT_FAKE_INSTANCE_TYPE", "trn2.48xlarge")
    monkeypatch.setattr(K, "_AUX_FN", None)  # any device path would call .get on it and fail
    aux = K.decode_aux_load(w, 8)
    assert aux.device.type == "cpu" and torch.equal(aux.view(torch.int32), K._decode_aux(w, 8).view(torch.int32))


# --------------------------------------------------------------------------------------------- (f) activation


class _Count:
    def __init__(self, real, log):
        self.real, self.log = real, log

    def __getitem__(self, grid):
        def run(*args):
            self.log.append((grid, args))
            return self.real[grid](*args)
        return run


class _Linears(torch.overrides.TorchFunctionMode):
    """Records every F.linear call's weight (by identity among `weights`) and every gather of `pools`."""

    def __init__(self, weights, pools_):
        super().__init__()
        self.weights, self.pools, self.linear, self.gathers = weights, pools_, [], []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear and len(args) > 1:
            self.linear.append(next((k for k, v in self.weights.items() if args[1] is v), "other"))
        name = getattr(func, "__name__", str(func))
        if args and any(args[0] is p for p in self.pools) and name.startswith(("__getitem__", "index_select",
                                                                              "gather", "take", "index")):
            self.gathers.append(name)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("B", [8, 16])
def test_default_decode_runs_only_the_fused_kernel(monkeypatch, B):
    """`kda.kda_decode(x, w, conv_pool, ssm_pool, slots)` (the engine's call: no impl, no env flag) launches the fused
    kernel once on grid 2 and runs no torch in-projection / o_proj GEMM, no fusion_barrier and no pool gather; impl
    "nki_r11" runs round 11's kernel (torch GEMMs + barrier around it); impl "torch" gathers both pools."""
    for k in [k for k in os.environ if k.startswith("GLM_")]:
        monkeypatch.delenv(k)
    w = _synthetic(saturate=False)
    fused, r11, barriers = [], [], []
    monkeypatch.setattr(K, "_FUSED_K", _Count(K._FUSED_K, fused))
    monkeypatch.setattr(K, "_DECODE_K", _Count(K._DECODE_K, r11))
    real_barrier = K.fusion_barrier
    monkeypatch.setattr(K, "fusion_barrier", lambda t: barriers.append(tuple(t.shape)) or real_barrier(t))
    x = (torch.randn(B, 4096, generator=torch.Generator().manual_seed(B)) * 0.5).to(torch.bfloat16)
    conv_pool, ssm_pool = pools(8, seed=2)
    slots = rows_slots(B, seed=5)
    wts = {"w_in": w["w_in"], "o_proj": w["o_proj"]}
    with _Linears(wts, (conv_pool, ssm_pool)) as mode:
        out, c, s = K.kda_decode(x, w, conv_pool, ssm_pool, slots)
    assert out.shape == (B, 4096) and out.dtype == torch.float32 and c.shape == (B, 3, 3072)
    assert s.shape == (B, 8, 128, 128)
    assert [g for g, _ in fused] == [K.DECODE_PROGS] == [2] and r11 == [] and barriers == [], (fused, r11, barriers)
    assert mode.linear == [] and mode.gathers == [], (mode.linear, mode.gathers)
    args = fused[0][1]
    assert args[0].shape == (B, 4096) and args[3].data_ptr() == conv_pool.data_ptr()
    assert args[4].data_ptr() == ssm_pool.data_ptr() and args[5].tolist() == [slots.tolist()]
    fused.clear()
    with _Linears(wts, (conv_pool, ssm_pool)) as mode:
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11")
    assert fused == [] and [g for g, _ in r11] == [2] and mode.linear == ["w_in", "o_proj"] and len(barriers) == 1
    r11.clear()
    with _Linears(wts, (conv_pool, ssm_pool)) as mode:
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch")
    assert fused == [] and r11 == [] and sorted(mode.gathers) == ["__getitem__", "__getitem__"]
    with pytest.raises(ValueError):
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, barrier=False)
    with pytest.raises(ValueError):
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch", with_yin=True)
    assert K.DECODE_IMPL == "nki"
    assert set(K.IMPLS["kda_decode"]) == {"nki", "nki_r17", "nki_r11", "torch", "torch_nobarrier"}  # plan 9: + r17
    monkeypatch.setattr(K, "_FUSED_K", None)
    with pytest.raises(RuntimeError):  # no silent fallback when the kernel is missing
        K.kda_decode(x, w, conv_pool, ssm_pool, slots)
    _record(dict(kind="activation_default_decode", B=B, ok=True))


# --------------------------------------------------------------------------------------------- (g) compile + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, time, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops.kda_decode_fused_nki import kda_decode_fused_tkg
from merlin.serving.glm5_flash.neuron.tests import test_kda_decode_fused_nki as TT
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import gate32
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import block_inputs, checkpoint
from merlin.serving.glm5_flash.service import selftest
B, layer, rank, birsim, perf = (int(a) for a in sys.argv[2:7])
w = K.shard_kda(checkpoint(), layer, rank, 8)
x = block_inputs(checkpoint(), layer, B, seed=B + layer)
conv_pool, ssm_pool = TT.pools(8, seed=B + rank)
slots = TT.rows_slots(B, seed=B)
args = K.decode_fused_args(x, w, conv_pool, ssm_pool, slots)
names = ("x", "w_in_t", "w_b_t", "conv_rows", "ssm_rows", "slots", "conv_t", "f_bt", "g_bt", "aux", "o_proj_t")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {n: (bf(a) if a.dtype == torch.bfloat16 else a.contiguous().numpy()) for n, a in zip(names, args)}
art = tempfile.mkdtemp(prefix=f"kda_fused_B{B}_")
t0 = time.time()
k = CompileKernel(func=kda_decode_fused_tkg, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(birsim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               **({"neuronx_cc_backend_opts": ("--enable-perf-sim",)} if perf else {}))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
res = dict(B=B, layer=layer, rank=rank, neff_bytes=os.path.getsize(opts.output_path), compile_s=round(time.time() - t0, 1))
if birsim:
    to16 = lambda a, shp: torch.from_numpy(np.frombuffer(np.asarray(a).tobytes(), dtype=ml_dtypes.bfloat16)
                                           .astype(np.float32).reshape(shp))
    pb, cb, sb, yb = compiled.birsim_outputs[:4]
    pp = torch.from_numpy(np.asarray(pb, dtype=np.float32).reshape(2, B, 4096))
    cc = to16(cb, (B, 3, 3072))
    ss = torch.from_numpy(np.asarray(sb, dtype=np.float32).reshape(B, 8, 128, 128))
    yy = to16(yb, (B, 264))
    os.environ["NKI_SIMULATOR"] = "1"
    ps, cs, sss, ys = K._FUSED_K[2](*args)
    yin = torch.cat([cc[:, 2], yy], 1).to(torch.bfloat16)
    with gate32():
        ro, rc, rs = K.kda_decode_from_yin(yin, w, conv_pool, ssm_pool, slots)
    inproj = selftest.inproj_check(yin, torch.nn.functional.linear(x, w["w_in"]), x, w["w_in"])
    score, d = selftest.kda_decode_vs_torch_check([pp[0] + pp[1], cc, ss], [ro.float(), rc.float(), rs], inproj)
    res.update(part_vs_sim=TT._rel(pp, ps), ssm_vs_sim=TT._rel(ss, sss),
               old_taps_vs_sim_equal=bool(torch.equal(cc[:, :2], cs.float()[:, :2])),
               yin_vs_sim_ndiff=int((yin.float() != torch.cat([cs[:, 2], ys], 1).float()).sum()),
               score=score, detail=d)
if perf:
    spans, engines = {}, {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
        ev = json.load(open(f))["engine_events"]
        t0 = min(e["start_ts"] for v in ev.values() for e in v)
        t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
        core = os.path.basename(f).split(".")[1].split("_")[0]
        spans[core] = round((t1 - t0) / 1e3, 2)
        engines[core] = {n: dict(n=len(l), busy_us=round(sum(e["duration_ns"] for e in l) / 1e3, 2))
                         for n, l in ev.items()}
    res.update(perf_sim_span_us=spans, engines=engines)
print("RESULT", json.dumps(res))
"""


def _compile(B, layer, rank, birsim, perf, tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(B), str(layer), str(rank), str(int(birsim)),
                             str(int(perf))], env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)


def _result(proc, timeout=3000):
    out, err = proc.communicate(timeout=timeout)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("B,layer,rank", [(8, 4, 7), (16, 0, 0)])
def test_neff_compile_and_birsim(B, layer, rank, tmp_path):
    """The kernel compiled by neuronx-cc and run by BIRSim: the partials / state against the simulator, and the
    self-test check (the reference from BIRSim's own yin; the in-projection check) far inside its limits."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(B, layer, rank, True, False, tmp_path))
    d = r["detail"]
    ok = (r["part_vs_sim"] <= 1e-4 and r["ssm_vs_sim"] <= 1e-5 and r["old_taps_vs_sim_equal"] and r["score"] <= 0.35
          and d["conv_equal"] and d["ssm"] <= TIGHT_SSM and d["out"] <= TIGHT_OUT and d["inproj"]["ok"])
    _record(dict(kind="neff_birsim", **r, ok=ok))
    assert ok, r


@pytest.mark.parametrize("B", [8, 16])
def test_neff_perf_sim(B, tmp_path):
    """Compile at the served shapes (B 8 and 16, Hl 8) with neuronx-cc's perf-sim: the per-call span (both programs)
    is recorded (kda.md). The perf-sim prices every matmul at ~0.17 us (device ~27 ns, round 8) and serializes the DMA
    triggers, so the span is a pessimistic model, not the device time."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(B, 4, 0, False, True, tmp_path))
    span = max(r["perf_sim_span_us"].values())
    _record(dict(kind="neff_perf_sim", B=B, perf_sim_span_us=r["perf_sim_span_us"], neff_bytes=r["neff_bytes"],
                 engines=r["engines"].get("nc00"), ok=span <= 250.0))
    assert span <= 250.0, span


# --------------------------------------------------------------------------------------------- (h) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


def _trace_args(B=8):
    w = _synthetic(saturate=False)
    x = (torch.randn(B, 4096, generator=torch.Generator().manual_seed(B)) * 0.5).to(torch.bfloat16)
    conv_pool, ssm_pool = pools(8, seed=4)
    return K.decode_fused_args(x, w, conv_pool, ssm_pool, rows_slots(B, seed=6))


def _elems(t) -> int:
    n = 1
    for s in t.shape:
        n *= int(s)
    return n


def _itemsize(t) -> int:
    dt = str(t.dtype)
    return 4 if ("float32" in dt or "int32" in dt) else 2 if ("bfloat16" in dt or "16" in dt) else 1


@pytest.mark.parametrize("B", [8, 16])
def test_dma_rule_and_bytes_at_trace_time(B):
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    args = _trace_args(B)
    S, row_conv, row_ssm = args[3].shape[0], args[3].shape[1], args[4].shape[1]
    dmas, bad, transposes, copies = [], [], [], []
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "scalar_tensor_tensor", "tensor_reduce", "affine_select")
    real = {nm: getattr(KF.nisa, nm) for nm in names + ("dma_copy", "dma_transpose")}

    def spy_dma(*a, **kw):
        dst, src = kw.get("dst", a[0] if a else None), kw.get("src", a[1] if len(a) > 1 else None)
        dmas.append(dict(dst=dst, src=src, kw={k: v for k, v in kw.items() if k not in ("dst", "src")},
                         n_copies=len(copies)))
        return real["dma_copy"](*a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(_dynamic(v) for v in list(a) + list(kw.values())):
                bad.append(name)
            if name == "tensor_copy":
                copies.append(kw.get("dst"))
            return real[name](*a, **kw)
        return spy

    try:
        nisa.dma_copy = spy_dma
        nisa.dma_transpose = lambda *a, **kw: transposes.append(1) or real["dma_transpose"](*a, **kw)
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        part, c, s, y = K._FUSED_K[K.DECODE_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(part.isfinite().all()) and not bad and not transposes, (bad, transposes)
    dyn = [d for d in dmas if _dynamic(d["src"]) or _dynamic(d["dst"])]
    nprog, Hp = 2, 4
    assert len(dyn) == nprog * B * (1 + Hp), len(dyn)  # per program and row: its conv slot + one state read per head
    offs = set()
    for d in dyn:
        src, dst = d["src"], d["dst"]
        assert not _dynamic(dst), "no runtime-offset write"
        assert getattr(src, "_vector_offset", None) is None, "no vector offset"
        assert d["kw"].get("dge_mode") == nisa.dge_mode.hwdge and d["kw"].get("engine") in (
            nisa.engine.sync, nisa.engine.scalar), d["kw"]
        assert "oob_mode" not in d["kw"]  # the default: error
        assert src._indirect_dim == 0 and _buf(src) in HBM
        shape = tuple(src._storage_shape) if getattr(src, "_storage_shape", None) is not None else None
        assert shape in ((S, row_conv), (S, row_ssm)), shape  # the two 2-D pool views
        pat = [list(p) for p in src.get_pattern()]
        assert len(pat) == 2 and pat[0][0] != 0 and pat[1][0] == 1, pat  # two levels, non-zero partition step
        span = src.offset + (pat[0][1] - 1) * pat[0][0] + pat[1][1]
        assert span <= shape[1], (src.offset, pat, shape)  # inside one row
        so = src._scalar_offset
        assert tuple(so.shape) == (1, 1) and "int32" in str(so.dtype) and _buf(so) == "sbuf", so
        offs.add(id(so))
        assert any(cp is so for cp in copies[:d["n_copies"]]), "the offset tile is written by tensor_copy first"
    assert len(offs) == nprog * B, len(offs)  # one dedicated offset tile per (program, row)
    inputs = {id(t): n for t, n in zip(args, ("x", "w_in_t", "w_b_t", "conv_rows", "ssm_rows", "slots", "conv_t",
                                              "f_bT", "g_bT", "aux", "o_proj_t"))}
    read = {}
    written = {}
    nhbm = 0
    for d in dmas:
        assert set(d["kw"]) <= {"dge_mode", "engine", "name"}, d["kw"]
        if not _dynamic(d["src"]):
            assert "dge_mode" not in d["kw"] and "engine" not in d["kw"], d["kw"]  # static DMAs: the default form
        for t in (d["src"], d["dst"]):
            if _buf(t) in HBM:
                nhbm += 1
                pat = [list(p) for p in t.get_pattern()]
                assert pat[0][0] != 0, pat  # no stride-0 partition pattern
        if _buf(d["dst"]) in HBM:
            assert not _dynamic(d["dst"])  # static writes only (the outputs)
            nb = _elems(d["dst"]) * _itemsize(d["dst"])
            written[str(d["dst"].shape)] = written.get(str(d["dst"].shape), 0) + nb
        if _buf(d["src"]) in HBM:
            key = getattr(d["src"], "_storage_shape", None)
            nb = _elems(d["src"]) * _itemsize(d["src"])
            read[str(tuple(key) if key is not None else d["src"].shape)] = read.get(
                str(tuple(key) if key is not None else d["src"].shape), 0) + nb
    assert nhbm == len(dmas)  # every DMA moves data between HBM and SBUF
    total_r, total_w = sum(read.values()), sum(written.values())
    per_prog_r, per_prog_w = total_r / nprog, total_w / nprog
    w_t = 14 * 128 * 4096 * 2 + 128 * 32 * Hp * 2  # the program's in-projection tiles + b rows
    o_t = Hp * 128 * 4096 * 2
    st = B * Hp * 128 * 128 * 4
    assert per_prog_r >= w_t + o_t + st and per_prog_r <= w_t + o_t + st + 2e6, (per_prog_r, read)
    _record(dict(kind="dma_rule_and_bytes_trace", B=B, dmas=len(dmas), scalar_offset_reads=len(dyn),
                 offset_tiles=len(offs), read_bytes_per_program=per_prog_r, write_bytes_per_program=per_prog_w,
                 in_projection_bytes_per_program=w_t, o_proj_bytes_per_program=o_t, state_bytes_per_program=st,
                 ok=True))


# --------------------------------------------------------------------------------------------- (i) fp32 numerics

_TENSOR_ARGS = ("src", "data", "data1", "data2", "stationary", "moving", "operand0", "operand1", "bias")


def _trace(kernel, B=8):
    """Run `kernel` (a wrap_nki caller, grid 2) under the simulator with the TensorE instructions and every fp32 -> bf16
    rounding recorded: -> (matmuls (stationary, moving, dst dtypes, moving shape), transposes (data, dst dtypes),
    roundings (instruction, dst shape))."""
    import nki.isa as nisa

    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "nc_transpose",
             "scalar_tensor_tensor", "memset")
    real = {nm: getattr(nisa, nm) for nm in names}
    mm, tr, roundings = [], [], []

    def dt(t):
        return str(t.dtype).split(".")[-1]

    def make_spy(name):
        def spy(*a, **kw):
            dst = kw["dst"]
            ins = [kw[k] for k in _TENSOR_ARGS if hasattr(kw.get(k), "dtype")]
            if dt(dst) == "bfloat16" and any(dt(t) == "float32" for t in ins):
                roundings.append((name, tuple(dst.shape)))
            if name == "nc_matmul":
                mm.append((dt(kw["stationary"]), dt(kw["moving"]), dt(dst), tuple(kw["moving"].shape)))
            if name == "nc_transpose":
                tr.append((dt(kw["data"]), dt(dst)))
            return real[name](*a, **kw)
        return spy

    args = _trace_args(B)
    try:
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        part, c, s, y = kernel[K.DECODE_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(part.isfinite().all() and s.isfinite().all())
    return mm, tr, roundings


def test_fp32_state_path_and_one_rounding_of_yin_and_z_at_trace_time():
    """Every matmul that touches the state, u, k, q or a replicated sum is fp32; bf16 TensorE operands only for the
    in-projection (weight tile x x^T), the gate products (f_b^T with f_a, g_b^T with g_a), the exact b selectors, the
    o_proj (z x o_proj^T) and bit-exact transposes. The fp32 -> bf16 roundings are yin's (one per in-projection tile
    [128, B] and the b rows [Hp, B]) and z's (plus the exact copy of the 0/1 selectors); the bf16-gate variant adds
    exactly the two gate-product roundings (the self-test catches it: test_selftest_cpu.py)."""
    B, nprog, Hp, NT = 8, 2, 4, 14
    mm, tr, roundings = _trace(K._FUSED_K, B)
    f32 = [m for m in mm if m[:2] == ("float32", "float32")]
    bf = [m for m in mm if m[:2] == ("bfloat16", "bfloat16")]
    assert len(f32) + len(bf) == len(mm) and all(m[2] == "float32" for m in mm), mm
    # fp32 per program: 3 replicated sums (q/k squares, q.k, o^2) + per row and head: S^T [m_u, m_o] + k u^T
    assert len(f32) == nprog * (3 + 2 * B * Hp), len(f32)
    assert sum(1 for m in f32 if m[3] == (128, 2)) == nprog * B * Hp  # the S-stationary matmuls: 2 moving columns
    assert sum(1 for m in f32 if m[3] == (1, 128)) == nprog * B * Hp  # the K = 1 outer products
    # bf16 per program: 32 per in-projection tile and for the b rows, Hp selectors, 2 Hp gate products, 8 Hp o_proj
    assert len(bf) == nprog * (32 * NT + 32 + Hp + 2 * Hp + 8 * Hp), len(bf)
    assert sum(1 for m in bf if m[3] == (128, 512)) == nprog * 8 * Hp  # o_proj: z stationary, o_proj^T moving
    f32_tr = [t for t in tr if t[0] == "float32"]
    assert all(t[0] == t[1] for t in tr) and len(f32_tr) == nprog * 2 * B, tr  # k and u rows
    # yin (the tiles and the b rows), z, and the exact 0/1 b selectors (an fp32 identity copied to bf16)
    want = [("tensor_copy", (128, B))] * NT + [("tensor_copy", (Hp, B)), ("tensor_tensor", (128, B, Hp)),
                                               ("tensor_copy", (Hp, Hp, 128))]
    assert sorted(roundings) == sorted(want * nprog), roundings
    _, _, bad = _trace(bf16_gate_fused_decode_kernel(), B)
    assert sorted(bad) == sorted(roundings + [("tensor_copy", (128, Hp, B))] * (2 * nprog)), bad
    _record(dict(kind="fp32_state_path_trace", B=B, matmuls_fp32=len(f32), matmuls_bf16=len(bf),
                 transposes_fp32=len(f32_tr), roundings=len(roundings), ok=True))


# --------------------------------------------------------------------------------------------- (j) resident SBUF


@pytest.mark.parametrize("stage", [None, "A", "B", "Q"])
@pytest.mark.parametrize("B", [8, 16, 32])
def test_resident_sbuf(B, stage):
    """Every SBUF allocation of a traced call (both programs; all of them, nothing freed early) equals the kernel's
    `sbuf_plan`; resident SBUF per partition <= SBUF_BUDGET at B 16 (the handoff's budget; recorded at B 8 / 16 / 32)."""
    import nki.language as nl

    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    allocs = []
    real = nl.ndarray

    def spy(shape, dtype=None, buffer=None, **kw):
        t = real(shape, dtype=dtype, buffer=buffer, **kw)
        if "sbuf" in str(buffer):
            n = 1
            for s in shape[1:]:
                n *= int(s)
            allocs.append(n * _itemsize(t))
        return t

    args = _trace_args(B)
    try:
        nl.ndarray = spy
        {None: K._FUSED_K, "A": K._FUSED_K_IP_A, "B": K._FUSED_K_IP, "Q": K._FUSED_K_IP_Q}[stage][K.DECODE_PROGS](
            *args)  # plan 8: in place; plan 7: "Q" = ip_q (stage B + its queue re-plan)
    finally:
        nl.ndarray = real
    per_prog = sum(allocs) / 2
    plan = sum((KF.sbuf_plan(B, stage="B", q="TCG") if stage == "Q" else KF.sbuf_plan(B, stage=stage)).values())
    budget = {None: SBUF_BUDGET, "A": SBUF_BUDGET_A, "B": SBUF_BUDGET_B, "Q": SBUF_BUDGET_Q}[stage]
    _record(dict(kind="resident_sbuf", B=B, stage=stage, bytes_per_partition=per_prog, kib=round(per_prog / 1024, 1),
                 plan=plan, budget=budget, ok=per_prog == plan and (B != 16 or per_prog <= budget)))
    assert per_prog == plan, (per_prog, plan)
    if B <= 16:
        assert per_prog <= budget, per_prog


# --------------------------------------------------------------------------------------------- (k) plan 9: vs round 17


@pytest.mark.parametrize("B", [1, 8, 16, 32])
def test_against_the_retained_round17_kernel(shard, B):
    """Plan 9: the production kernel (round 17's with its queues reordered) against round 17's kernel (impl
    "nki_r17") on the same inputs: the conv state, yin and the state bitwise (the same instructions on the same
    operands), the partial fp32-close; both twice (deterministic)."""
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, B, seed=300 + 100 * layer + 10 * rank + B)
    conv_pool, ssm_pool = pools(8, seed=17 + layer + rank + B)
    slots = rows_slots(B, seed=B + 2 * rank)
    with torch.no_grad():
        n1 = K.kda_decode(x, w, conv_pool, ssm_pool, slots, with_yin=True)
        n2 = K.kda_decode(x, w, conv_pool, ssm_pool, slots, with_yin=True)
        r = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r17", with_yin=True)
    det = all(bool(torch.equal(a, b)) for a, b in zip(n1, n2))
    d = dict(conv=bool(torch.equal(n1[1], r[1])), yin=bool(torch.equal(n1[3], r[3])), ssm=_rel(n1[2], r[2]),
             ssm_bitwise=bool(torch.equal(n1[2], r[2])), part=_rel(n1[0], r[0]), deterministic=det)
    ok = det and d["conv"] and d["yin"] and d["ssm_bitwise"] and d["part"] <= 1e-6
    _record(dict(kind="vs_round17_kernel", layer=layer, rank=rank, B=B, detail=d, ok=ok))
    assert ok, d


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
