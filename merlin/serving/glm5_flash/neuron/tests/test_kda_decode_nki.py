"""CPU tests (no device) of the round-11 KDA decode kernel `ops/kda_decode_nki.kda_decode_tkg` through its entry point
`kda.kda_decode` (round 11's default impl "nki", since round 17 the named impl "nki_r11": the torch in-projection +
barrier, `kda._DECODE_K[2]` (`wrap_nki` on the LNC2 grid) reading every row's conv / ssm slot from the pools, the torch
o_proj) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests run neuronx-cc (NKI -> BIR -> NEFF for trn2,
LNC2) and BIRSim on the compiled program, without executing anything on a device. Round 17: the production default is
the fused kernel (glmflash/neuron/tests/test_kda_decode_fused_nki.py); (d)'s engine-region check runs it.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_decode_nki.py

Reference: the CPU stand-in for the COMPILED torch decode block, `kda_compiled_torch.compiled_torch_decode`
(`kda.kda_decode(..., impl="torch")` with the gate GEMM products f_b(f_a), g_b(g_a) kept fp32, as neuronx-cc compiles
it: the kernel's numerical reference). Limits: the frozen self-test limits (`selftest.KDA_DEC_LIMITS`: new ssm rel
<= 1e-4, partial rel <= 1.5e-3, conv bitwise equal); the kernel is asserted far inside them (ssm <= 1e-5, partial
<= 5e-4).

(a) real shards (tp 8: layers 0 and 4, ranks 0 and 7): B 1 / 8 / 16 rows on distinct slots of 17-slot pools with a
    non-zero conv and ssm in every slot, and padded batches (B 8 with 5 rows, B 16 with 13 rows; the padded rows on
    slot 0 as the engine pads them: duplicate slots, finite outputs, valid rows unaffected);
(b) synthetic shard with g near -5 on every channel and beta near 1 (the decay at its bound), B 8 / 16;
(c) the slots are clamped to [0, S - 1] before the kernel (its DMA bounds check is oob_mode error);
(d) activation: `kda.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11")` launches the kernel exactly once on
    grid 2 with the pools passed as 2-D views (no copy) and the clamped slots, and performs no torch gather of the
    pools; impl="torch" (the control) gathers and runs no kernel; `engine._attn_kda_decode` (the engine's decode region
    body) at B 8 / 16 calls the production decode kernel (round 17: the fused one, recording hook
    `kda.use_fused_decode_kernel`) once with the engine pools and slots and writes both pools by index_put
    (`pool[slots] = new`), with no `ssm_pool[slots]` read;
(e) NEFF compile + BIRSim of the kernel at B 8 / 16 (real shards) against the simulator and the stand-in, and
    neuronx-cc perf-sim spans at B 8 / 16 (recorded, kda.md);
(f) the DMA rule (HANDOFF safeguard) at trace time: runtime offsets only as HWDGE scalar-offset reads of the two 2-D
    pool views ([S, row], indirect_dim 0, a dedicated [1, 1] int32 offset tile per row written by tensor_copy, a
    two-level pattern with a non-zero partition step inside one row); every other DMA static; every write to the
    kernel's outputs; no vector offset, no dma_transpose, no stride-0 partition pattern, no compute instruction at a
    runtime offset;
(g) fp32 numerics at trace time: every matmul / transpose that touches the state or u, k, q is fp32; bf16 TensorE
    operands only for the gate products (f_a / g_a with f_b / g_b), the exact beta broadcast and bit-exact bf16
    transposes; the gate products `gpb` / `gbb` stay fp32 and the only fp32 -> bf16 rounding is z (the bf16-gate
    variant adds exactly the two gate-product roundings and is caught).
One JSON row per case in logs/kda/decode_nki.jsonl (or $GLM_KDA_DECODE_ROWS).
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

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import bf16_gate_decode_kernel, compiled_torch_decode  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import block_inputs, checkpoint, synthetic_shard  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_KDA_DECODE_ROWS", ROOT / "logs/kda/decode_nki.jsonl"))
LIM_SSM, LIM_OUT = 1e-4, 1.5e-3  # selftest.KDA_DEC_LIMITS (frozen)
TIGHT_SSM, TIGHT_OUT = 1e-5, 5e-4
SLOTS = 17  # the engine's slots per DP group
TP = 8


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_kda_decode_nki", kernel="kda_decode_tkg")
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


def distinct_slots(B: int, seed: int, S: int = SLOTS):
    g = torch.Generator().manual_seed(seed)
    return (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)


def compare(x, w, conv_pool, ssm_pool, slots):
    """(kernel outputs, stand-in outputs, errors) for one decode step."""
    with torch.no_grad():
        k = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11")
        t = compiled_torch_decode(x, w, conv_pool, ssm_pool, slots)
    e = dict(out=_rel(k[0].float(), t[0].float()), ssm=_rel(k[2], t[2]), conv_equal=bool(torch.equal(k[1], t[1])),
             finite=bool(k[0].float().isfinite().all() and k[2].isfinite().all() and k[1].float().isfinite().all()))
    return k, t, e


def tight(e) -> bool:
    return e["finite"] and e["conv_equal"] and e["ssm"] <= TIGHT_SSM and e["out"] <= TIGHT_OUT


# --------------------------------------------------------------------------------------------- (a) real shards


@pytest.fixture(scope="module", params=[(0, 0), (0, 7), (4, 0), (4, 7)], ids=lambda p: f"L{p[0]}r{p[1]}")
def shard(request):
    layer, rank = request.param
    return layer, rank, K.shard_kda(checkpoint(), layer, rank, TP)


@pytest.mark.parametrize("B", [1, 8, 16])
def test_real_shard_against_compiled_torch(shard, B):
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, B, seed=100 * layer + 10 * rank + B)
    conv_pool, ssm_pool = pools(8, seed=7 + layer + rank + B)
    slots = distinct_slots(B, seed=B + rank)
    _, _, e = compare(x, w, conv_pool, ssm_pool, slots)
    _record(dict(kind="real_shard_vs_compiled_torch", layer=layer, rank=rank, tp=TP, B=B, slots=slots.tolist(),
                 rel_err=e, limits=dict(ssm=LIM_SSM, out=LIM_OUT), ok=tight(e)))
    assert e["ssm"] <= LIM_SSM and e["out"] <= LIM_OUT and e["conv_equal"] and e["finite"], e  # the frozen limits
    assert tight(e), e


@pytest.mark.parametrize("B,nv", [(8, 5), (16, 13)])
def test_padded_rows_on_slot_zero(shard, B, nv):
    """The engine pads a decode bucket with rows on slot 0 (duplicate slots, token 0): every row stays finite and the
    valid rows match the stand-in exactly as without padding (rows are independent)."""
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, B, seed=7 * B + nv)
    x[nv:] = block_inputs(checkpoint(), layer, 1, seed=0).expand(B - nv, -1)  # the padded rows' token
    conv_pool, ssm_pool = pools(8, seed=B + nv + layer)
    slots = torch.cat([distinct_slots(nv, seed=nv), torch.zeros(B - nv, dtype=torch.int32)])
    k, t, e = compare(x, w, conv_pool, ssm_pool, slots)
    ev = dict(out=_rel(k[0][:nv].float(), t[0][:nv].float()), ssm=_rel(k[2][:nv], t[2][:nv]),
              conv_equal=bool(torch.equal(k[1][:nv], t[1][:nv])))
    alone = K.kda_decode(x[:nv], w, conv_pool, ssm_pool, slots[:nv], impl="nki_r11")  # the valid rows alone
    same = all(bool(torch.equal(a[:nv], b)) for a, b in zip(k, alone))
    _record(dict(kind="padded_rows_slot0", layer=layer, rank=rank, B=B, n_valid=nv, rel_err=e, valid_rows=ev,
                 valid_rows_bitwise_as_unpadded=same, ok=tight(e) and same))
    assert e["finite"] and tight(e), e
    assert same  # the padded rows do not touch the valid rows' outputs


# --------------------------------------------------------------------------------------------- (b) synthetic g ~ -5


@pytest.mark.parametrize("B", [8, 16])
def test_synthetic_gate_at_lower_bound(B):
    w = synthetic_shard()
    g = torch.Generator().manual_seed(B)
    x = (torch.randn(B, 4096, generator=g) + 0.5).to(torch.bfloat16)  # positive mean: beta ~ 1
    yin = torch.nn.functional.linear(x, w["w_in"])
    gk, beta = K._gate_beta(yin[:, 3 * 1024:3 * 1024 + 8], yin[:, 3 * 1024 + 8:3 * 1024 + 136], w, 8)
    assert float(gk.max()) < -4.99 and float(beta.min()) > 0.99, (float(gk.max()), float(beta.min()))
    conv_pool, ssm_pool = pools(8, seed=B + 1)
    _, _, e = compare(x, w, conv_pool, ssm_pool, distinct_slots(B, seed=3))
    _record(dict(kind="synthetic_g_at_lower_bound", B=B, g_max=float(gk.max()), rel_err=e, ok=tight(e)))
    assert tight(e), e


# --------------------------------------------------------------------------------------------- (c) slots clamped


def test_slots_clamped_before_the_kernel():
    w = synthetic_shard(saturate=False)
    yin = torch.zeros(4, 3 * 1024 + 8 + 256, dtype=torch.bfloat16)
    conv_pool, ssm_pool = pools(8, seed=1)
    args = K.decode_kernel_args(yin, w, conv_pool, ssm_pool, torch.tensor([-3, 0, 16, 99], dtype=torch.int32))
    assert args[3].dtype == torch.int32 and args[3].tolist() == [[0, 0, 16, 16]]
    assert args[1].shape == (SLOTS, 9 * 1024) and args[1].data_ptr() == conv_pool.data_ptr()
    assert args[2].shape == (SLOTS, 8 * 128 * 128) and args[2].data_ptr() == ssm_pool.data_ptr()
    aux = args[7]
    assert aux.shape == (128, 2 * 8 + 1) and aux.dtype == torch.float32
    for p in (0, 77, 127):
        assert torch.equal(aux[p, :8], w["dt_bias"].view(8, 128)[:, p])
        assert torch.equal(aux[p, 8:16], torch.exp(w["A_log"]))
        assert float(aux[p, 16]) == float(w["o_norm"][p].float())


# --------------------------------------------------------------------------------------------- (d) activation


class _Count:
    def __init__(self, real, log):
        self.real, self.log = real, log

    def __getitem__(self, grid):
        def run(*args):
            self.log.append((grid, args))
            return self.real[grid](*args)
        return run


GATHERS = ("__getitem__", "index_select", "gather", "take", "index")  # torch ops that would read pool rows


def _gathers(calls):
    return [c for c in calls if c[0].startswith(GATHERS)]


class _PoolReads(torch.overrides.TorchFunctionMode):
    """Records every torch function applied to one of `pools` (by identity) as (name, first-arg pool index)."""

    def __init__(self, pools):
        super().__init__()
        self.pools, self.calls = pools, []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        for i, p in enumerate(self.pools):
            if args and args[0] is p:
                self.calls.append((getattr(func, "__name__", str(func)), i))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("B", [8, 16])
def test_default_decode_runs_the_kernel_once(monkeypatch, B):
    """`kda.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11")` (round 11's default; round 17: the named impl
    of round 11's kernel) launches the kernel once on grid 2 with 2-D views of the pools and the slots, and never
    gathers a pool in torch; impl="torch" gathers both pools and launches no kernel."""
    for k in [k for k in os.environ if k.startswith("GLM_")]:
        monkeypatch.delenv(k)
    w = synthetic_shard(saturate=False)
    log = []
    monkeypatch.setattr(K, "_DECODE_K", _Count(K._DECODE_K, log))
    x = (torch.randn(B, 4096, generator=torch.Generator().manual_seed(B)) * 0.5).to(torch.bfloat16)
    conv_pool, ssm_pool = pools(8, seed=2)
    slots = distinct_slots(B, seed=5)
    with _PoolReads((conv_pool, ssm_pool)) as mode:
        out, c, s = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11")
    assert out.shape == (B, 4096) and c.shape == (B, 3, 3 * 1024) and s.shape == (B, 8, 128, 128)
    assert [g for g, _ in log] == [K.DECODE_PROGS] == [2], log
    args = log[0][1]
    assert [tuple(a.shape) for a in args] == [(B, 3 * 1024 + 8 + 256), (SLOTS, 9 * 1024), (SLOTS, 8 * 128 * 128),
                                              (1, B), (4, 3 * 1024), (1024, 128), (1024, 128), (128, 17)]
    assert args[1].data_ptr() == conv_pool.data_ptr() and args[2].data_ptr() == ssm_pool.data_ptr()  # views, no copy
    assert args[3].tolist() == [slots.tolist()]
    assert _gathers(mode.calls) == [] and ("view", 0) in mode.calls and ("view", 1) in mode.calls, mode.calls
    log.clear()
    with _PoolReads((conv_pool, ssm_pool)) as mode:
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch")
    assert log == [] and sorted(_gathers(mode.calls)) == [("__getitem__", 0), ("__getitem__", 1)], (log, mode.calls)
    with pytest.raises(ValueError):
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, barrier=False)
    with pytest.raises(ValueError):
        K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="nki_r11", barrier=False)
    assert K.DECODE_IMPL == "nki" and set(K.IMPLS["kda_decode"]) == {"nki", "nki_r17", "nki_r11", "torch",
                                                                            "torch_nobarrier"}  # plan 9: + nki_r17


@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("B", [8, 16])
def test_engine_decode_region_calls_the_kernel_with_the_pools(monkeypatch, B, in_place):
    """The engine's decode region body `engine._attn_kda_decode` (collectives and mHC replaced by identities) calls the
    production decode kernel (round 17: the fused kernel) exactly once per call, with 2-D views of the engine's pools
    and its slots; it never reads `ssm_pool[slots]` (or the conv pool) in torch. Plan 20: by default
    (kda.DECODE_IN_PLACE) the kernel is the in-place entry point, which writes both pools itself: the region does no
    index_put; with DECODE_IN_PLACE False (plan 9's copy path) it writes both pools by index_put with the kernel's
    outputs. Either way the batch's slots hold the new state and every other slot is unchanged."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E

    assert K.DECODE_IN_PLACE is True  # the engine's default
    monkeypatch.setattr(K, "DECODE_IN_PLACE", in_place)

    w = {"attn": synthetic_shard(saturate=False), "hc": {"attn": None, "in_norm": torch.ones(4096)}}
    w["attn"].update(K.decode_layouts(w["attn"]))
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E.mhc, "hc_pre_norm", lambda streams, wh, nw, eps, mix_dtype: (streams[:, 0], None))
    conv_pool, ssm_pool = pools(8, seed=B)
    conv0, ssm0 = conv_pool.clone(), ssm_pool.clone()
    slots = distinct_slots(B, seed=B + 11)
    calls = []

    def recording_kernel(*args):
        calls.append(args)
        part = torch.full((2, B, 4096), 0.25, dtype=torch.float32)
        nc = torch.arange(B * 9 * 1024, dtype=torch.float32).reshape(B, 3, 3072).to(torch.bfloat16)
        ns = torch.arange(B, dtype=torch.float32).view(B, 1, 1, 1).expand(B, 8, 128, 128) + 0.5
        return part, nc, ns.contiguous(), torch.zeros(B, 8 + 256, dtype=torch.bfloat16)

    cshape, sshape = tuple(conv_pool.shape), tuple(ssm_pool.shape)

    class InPlaceGrid:  # plan 20: `_FUSED_K_IP[grid](*args)` -> (part, yq, yinx), the new state stored into the pools
        def __getitem__(self, grid):
            assert grid == K.DECODE_PROGS

            def run(*args):
                part, nc, ns, yinx = recording_kernel(*args)
                sl_ = args[5].view(-1).long()
                with torch.no_grad():  # the kernel's stores (hidden from torch on device)
                    args[3].view(cshape)[sl_] = nc
                    args[4].view(sshape)[sl_] = ns
                return part, nc[:, -1], yinx
            return run

    prev = K.use_fused_decode_kernel(recording_kernel)
    monkeypatch.setattr(K, "_FUSED_K_IP", InPlaceGrid())
    monkeypatch.setattr(K, "_FUSED_K_IP_Q", InPlaceGrid())  # plan 10: ip_q is the served in-place kernel
    monkeypatch.setattr(K, "_FUSED_K_IP_N", InPlaceGrid())  # issue 18: ip_n at B <= DECODE_IP_SMALL_B
    try:
        streams = (torch.randn(B, 4, 4096, generator=torch.Generator().manual_seed(1)) * 0.3).to(torch.bfloat16)
        with _PoolReads((conv_pool, ssm_pool)) as mode:
            y, cf = E._attn_kda_decode(streams, w, conv_pool, ssm_pool, slots, "bf16", 1e-5)
    finally:
        K.use_fused_decode_kernel(prev)
    assert y.shape == (B, 4096) and y.dtype == torch.float32 and bool((y == 0.5).all()) and len(calls) == 1
    args = calls[0]
    assert args[3].data_ptr() == conv_pool.data_ptr() and args[4].data_ptr() == ssm_pool.data_ptr()
    assert args[5].tolist() == [slots.tolist()]
    names = sorted(set(mode.calls))
    assert _gathers(names) == [], names  # no torch gather of either pool (ssm_pool[slots] / conv_pool[slots])
    if in_place:  # the kernel wrote the pools: no torch write of either pool in the region
        assert ("__setitem__", 0) not in names and ("__setitem__", 1) not in names, names
    else:
        assert ("__setitem__", 0) in names and ("__setitem__", 1) in names, names  # the index_put writes
    sl = slots.long()
    assert torch.equal(ssm_pool[sl], (torch.arange(B).view(B, 1, 1, 1) + 0.5).expand(B, 8, 128, 128))
    assert torch.equal(conv_pool[sl].float(), torch.arange(B * 9 * 1024, dtype=torch.float32).reshape(B, 3, 3072)
                       .to(torch.bfloat16).float())
    other = torch.ones(SLOTS, dtype=torch.bool)
    other[sl] = False
    assert torch.equal(ssm_pool[other], ssm0[other]) and torch.equal(conv_pool[other], conv0[other])
    _record(dict(kind="engine_region_activation", B=B, in_place=in_place, kernel_calls=len(calls), pool_calls=names,
                 ok=True))


# --------------------------------------------------------------------------------------------- (e) compile + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops.kda_decode_nki import kda_decode_tkg
from merlin.serving.glm5_flash.neuron.tests import test_kda_decode_nki as TT
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import block_inputs, checkpoint
B, layer, rank, birsim, perf = (int(a) for a in sys.argv[2:7])
w = K.shard_kda(checkpoint(), layer, rank, 8)
x = block_inputs(checkpoint(), layer, B, seed=B + layer)
conv_pool, ssm_pool = TT.pools(8, seed=B + rank)
slots = TT.distinct_slots(B, seed=B)
yin = torch.nn.functional.linear(x, w["w_in"])
args = K.decode_kernel_args(yin, w, conv_pool, ssm_pool, slots)
names = ("yin", "conv_rows", "ssm_rows", "slots", "convw", "f_b", "g_b", "aux")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {n: (bf(a) if a.dtype == torch.bfloat16 else a.contiguous().numpy()) for n, a in zip(names, args)}
art = tempfile.mkdtemp(prefix=f"kda_decode_B{B}_")
k = CompileKernel(func=kda_decode_tkg, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(birsim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               **({"neuronx_cc_backend_opts": ("--enable-perf-sim",)} if perf else {}))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
res = dict(B=B, layer=layer, rank=rank, neff_bytes=os.path.getsize(opts.output_path))
if birsim:
    zb, cb, sb = (np.asarray(o) for o in compiled.birsim_outputs[:3])
    zz = torch.from_numpy(np.frombuffer(zb.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(B, 1024))
    cc = torch.from_numpy(np.frombuffer(cb.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(B, 3, 3072))
    ss = torch.from_numpy(np.asarray(sb, dtype=np.float32).reshape(B, 8, 128, 128))
    os.environ["NKI_SIMULATOR"] = "1"
    zs, cs, sss = K._DECODE_K[2](*args)
    out = torch.nn.functional.linear(zz.to(torch.bfloat16), w["o_proj"])
    ro, rc, rs = TT.compiled_torch_decode(x, w, conv_pool, ssm_pool, slots)
    res.update(z_vs_sim=TT._rel(zz, zs.float()), ssm_vs_sim=TT._rel(ss, sss),
               conv_vs_sim_equal=bool(torch.equal(cc, cs.float())),
               out_vs_compiled_torch=TT._rel(out.float(), ro.float()), ssm_vs_compiled_torch=TT._rel(ss, rs),
               conv_vs_compiled_torch_equal=bool(torch.equal(cc, rc.float())),
               finite=bool(zz.isfinite().all() and ss.isfinite().all()))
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
    """The kernel compiled by neuronx-cc and run by BIRSim (Hl 8): z, the new conv and ssm against the simulator, and
    the o_proj partial / ssm / conv against the compiled-torch stand-in within the frozen self-test limits."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(B, layer, rank, True, False, tmp_path))
    ok = (r["finite"] and r["z_vs_sim"] <= 1e-3 and r["ssm_vs_sim"] <= 1e-5 and r["conv_vs_sim_equal"]
          and r["ssm_vs_compiled_torch"] <= TIGHT_SSM and r["out_vs_compiled_torch"] <= TIGHT_OUT
          and r["conv_vs_compiled_torch_equal"])
    _record(dict(kind="neff_birsim", **r, ok=ok))
    assert ok, r


@pytest.mark.parametrize("B", [8, 16])
def test_neff_perf_sim(B, tmp_path):
    """Compile at the served shapes (B 8 and 16, Hl 8) with neuronx-cc's perf-sim: the per-call span (both programs) is
    recorded. The perf-sim issues every HWDGE DMA from one serial queue (~0.6 us per 64 KiB state load; NOTES.md round
    7), so the span is DMA-paced and pessimistic; the composed-region target is <= ~0.10 / 0.12 ms per layer."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(B, 4, 0, False, True, tmp_path))
    span = max(r["perf_sim_span_us"].values())
    _record(dict(kind="neff_perf_sim", B=B, perf_sim_span_us=r["perf_sim_span_us"], neff_bytes=r["neff_bytes"],
                 engines=r["engines"].get("nc00"), ok=span <= 150.0))
    assert span <= 150.0, span


# --------------------------------------------------------------------------------------------- (f) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


def _trace_args(B=8):
    w = synthetic_shard(saturate=False)
    x = (torch.randn(B, 4096, generator=torch.Generator().manual_seed(B)) * 0.5).to(torch.bfloat16)
    conv_pool, ssm_pool = pools(8, seed=4)
    slots = distinct_slots(B, seed=6)
    return K.decode_kernel_args(torch.nn.functional.linear(x, w["w_in"]), w, conv_pool, ssm_pool, slots)


def test_dma_rule_at_trace_time():
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import kda_decode_nki as KN

    B = 8
    args = _trace_args(B)
    S, row_conv, row_ssm = args[1].shape[0], args[1].shape[1], args[2].shape[1]
    dmas, bad, transposes, copies = [], [], [], []
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "scalar_tensor_tensor", "tensor_reduce")
    real = {nm: getattr(KN.nisa, nm) for nm in names + ("dma_copy", "dma_transpose")}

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
        z, c, s = K._DECODE_K[K.DECODE_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(z.float().isfinite().all()) and not bad and not transposes, (bad, transposes)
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
    outputs = {id(t) for t in (z, c, s)}
    nhbm = 0
    for d in dmas:
        assert set(d["kw"]) <= {"dge_mode", "engine", "name"}, d["kw"]
        for t in (d["src"], d["dst"]):
            if _buf(t) in HBM:
                nhbm += 1
                pat = [list(p) for p in t.get_pattern()]
                assert pat[0][0] != 0, pat  # no stride-0 partition pattern
        if _buf(d["dst"]) in HBM:
            assert not _dynamic(d["dst"])  # static writes only (the outputs)
    assert nhbm == len(dmas)  # every DMA moves data between HBM and SBUF
    _record(dict(kind="dma_rule_trace", B=B, dmas=len(dmas), scalar_offset_reads=len(dyn), offset_tiles=len(offs),
                 ok=True))
    del outputs


# --------------------------------------------------------------------------------------------- (g) fp32 numerics

_TENSOR_ARGS = ("src", "data", "data1", "data2", "stationary", "moving", "operand0", "operand1", "bias")


def _trace(kernel, B=8):
    """Run `kernel` (a wrap_nki caller, grid 2) under the simulator with the TensorE instructions and every fp32 -> bf16
    rounding recorded: -> (matmuls (stationary, moving, dst dtypes), transposes (data, dst dtypes), roundings
    (instruction, dst shape), PSUM copies (dst dtype, dst shape))."""
    import nki.isa as nisa

    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "nc_transpose",
             "scalar_tensor_tensor", "memset")
    real = {nm: getattr(nisa, nm) for nm in names}
    mm, tr, roundings, psum_copies = [], [], [], []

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
            if name == "tensor_copy" and _buf(kw["src"]) == "psum" and dt(kw["src"]) == "float32":
                psum_copies.append((dt(dst), tuple(dst.shape)))
            return real[name](*a, **kw)
        return spy

    args = _trace_args(B)
    try:
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        z, c, s = kernel[K.DECODE_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(z.float().isfinite().all() and s.isfinite().all())
    return mm, tr, roundings, psum_copies


def test_fp32_state_path_and_gate_products_at_trace_time():
    """Every matmul that touches the state, u, k or q is fp32 (S^T [m_u, m_o]: S fp32 stationary, fp32 moving columns;
    the outer products k u^T fp32 K = 1; the replicated sums); bf16 TensorE operands only for the gate products
    (f_b^T with f_a, g_b^T with g_a), the exact 0/1 beta broadcast and bit-exact bf16 transposes. The gate products
    `gpb` / `gbb` stay fp32 and the only fp32 -> bf16 rounding is z; the bf16-gate variant adds exactly the two
    gate-product roundings (and the self-test catches it: test_kda_decode_vs_torch.py)."""
    B, nprog, Hp = 8, 2, 4
    mm, tr, roundings, copies = _trace(K._DECODE_K, B)
    f32 = [m for m in mm if m[:2] == ("float32", "float32")]
    bf = [m for m in mm if m[:2] == ("bfloat16", "bfloat16")]
    assert len(f32) + len(bf) == len(mm) and all(m[2] == "float32" for m in mm), mm
    # fp32 per program: 3 replicated sums (q/k squares, q.k, o^2) + per row and head: S^T [m_u, m_o] + k u^T
    assert len(f32) == nprog * (3 + 2 * B * Hp), len(f32)
    assert sum(1 for m in f32 if m[3] == (128, 2)) == nprog * B * Hp  # the S-stationary matmuls: 2 moving columns
    assert sum(1 for m in f32 if m[3] == (1, 128)) == nprog * B * Hp  # the K = 1 outer products
    # bf16 per program: Hp f_b and Hp g_b gate products + the beta broadcast
    assert len(bf) == nprog * (2 * Hp + 1), len(bf)
    f32_tr = [t for t in tr if t[0] == "float32"]
    assert all(t[0] == t[1] for t in tr) and len(f32_tr) == nprog * (Hp + 2 * B), tr  # conv taps; k and u rows
    assert roundings == [("tensor_tensor", (128, B, Hp))] * nprog, roundings  # z only
    assert copies and all(d == "float32" for d, _ in copies), copies
    assert sorted(set(s for _, s in copies)) == sorted({(128, Hp, B), (128, Hp, 12), (128, 128), (128, 4, 128)}), copies
    _, _, bad, bad_copies = _trace(bf16_gate_decode_kernel(), B)
    assert sorted(bad) == sorted(roundings + [("tensor_copy", (128, Hp, B))] * (2 * nprog)), bad
    assert sorted(d for d, _ in bad_copies if d == "bfloat16") == ["bfloat16"] * (2 * nprog)
    _record(dict(kind="fp32_state_path_trace", B=B, matmuls_fp32=len(f32), matmuls_bf16=len(bf),
                 transposes_fp32=len(f32_tr), roundings=len(roundings), ok=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
