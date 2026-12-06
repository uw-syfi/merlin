"""CPU tests (no device) of the round-9 KDA prefill kernel `ops/kda_prefill_nki.kda_prefill_tkg` through its production
entry point `kda.kda_prefill` (default impl "nki": the torch in-projection / conv / one-hot conv state / o_proj around
`kda._PREFILL_K[2]`, `wrap_nki` on the LNC2 grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests run
neuronx-cc (NKI -> BIR -> NEFF for trn2, LNC2) and BIRSim on the compiled program, without executing anything on a
device.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_prefill_nki.py

References: `kda.kda_prefill_reference` (today's torch prefill math, impl "torch", in fp32 on CPU) and (round 10) the
CPU stand-in for the COMPILED torch block, `kda_compiled_torch.compiled_torch_prefill` (impl "torch" with the gate GEMM
products f_b(f_a), g_b(g_a) kept fp32, as neuronx-cc compiles it: the kernel's numerical reference, Tick 10); for the
record also `kda.kda_prefill(..., impl="torch")` on CPU (the source's bf16-rounded gate products). Tolerances: partial
(o_proj output) and ssm rel L2 <= 2e-2, conv rel L2 <= 1e-2 (the bf16 state against fp32), padding cases bitwise;
against the stand-in (b): partial <= 1e-3, ssm <= 1e-5, conv bitwise.

(a) synthetic shard with g near -5 on every channel (exp(A_log) dt_bias saturates the gate) and beta near 1, T 64 and
    T 256 (S decays by ~e^-320 per chunk: every anchored factor at its bound), non-zero state;
(b) real shards (layers 0 and 4, tp 8, ranks 0 and 7): T 64 / 512 / 2048 with a non-zero incoming conv and ssm,
    padding mid-chunk (512 / 300, 2048 / 1500) and at a chunk boundary (512 / 256), against the fp32 reference and the
    compiled-torch stand-in; tp 4 and 16 (head groups of 4, 2 heads per program) at T 128;
(c) padding: n_valid 0 leaves ssm and conv bitwise unchanged; random vs zero padding rows give bitwise equal valid
    outputs, conv and ssm (n_valid 200 of 256 and 192 of 256);
(d) continuation: 1024 + 1024 tokens (state carried) against one 2048-token call;
(e) activation: the engine's call `kda.kda_prefill(h, w, conv, ssm, n_valid)` (no impl argument, no env flag) launches
    the kernel once per token block on grid 2 (T 2048: one launch, T 4096: two) and never runs `kda_chunked` /
    `unit_lower_inverse`; impl="torch" (the control) runs the torch core and no kernel;
(f) NEFF compile + BIRSim of the kernel at T 128 / 512 / 2048 (real shards) against the simulator and the fp32
    reference, and compile + neuronx-cc perf-sim at T 2048 (the per-call span recorded, kda.md);
(g) the DMA rule (HANDOFF safeguard), recorded at trace time in the simulator: every DMA is a static `dma_copy` (no
    scalar / vector offset on either side), no `dma_transpose`, every HBM access pattern has a non-zero partition step;
    no compute instruction takes a runtime offset; and the fp32 core: every chunk-core TensorE operand is fp32, bf16
    only as the gate GEMM operands (f_a / g_a, f_b / g_b and their transposes) and in the exact 0/1 mask builders;
    (round 10) the gate products `gpb` / `gbb` are fp32: the only fp32 -> bf16 rounding in the kernel is z (the
    bf16-gate variant, round 9's kernel, adds the two gate-product copies and is caught).
One JSON row per case in logs/kda/prefill_nki.jsonl (or $GLM_KDA_PREFILL_ROWS).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# Before anything imports the lite runtime: CPU simulation of NKI calls, the trn2 / LNC2 target from the environment
# (never from the Neuron runtime, which would open a device).
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import bf16_gate_kernel, compiled_torch_prefill  # noqa: E402

TOL = 2e-2
TOL_CONV = 1e-2
ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_KDA_PREFILL_ROWS", ROOT / "logs/kda/prefill_nki.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_kda_prefill_nki", kernel="kda_prefill_tkg")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# --------------------------------------------------------------------------------------------- shared inputs

_CK = {}


def checkpoint():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    if "ck" not in _CK:
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        _CK["ck"] = Checkpoint(MODEL_DIR)
    return _CK["ck"]


def block_inputs(ck, layer: int, n: int, seed: int):
    """Realistic KDA block inputs [n, 4096] bf16: rms_norm(embedding rows) with the layer's input_layernorm (rows of a
    contiguous slice of the vocabulary, sampled by `seed`)."""
    g = torch.Generator().manual_seed(seed)
    if "emb" not in _CK:
        _CK["emb"] = ck.rows("embed_tokens.weight", 20000, 24096).float()
    x = _CK["emb"][torch.randint(0, 4096, (n,), generator=g)]
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * ck.get(f"layers.{layer}.input_layernorm.weight")
    return x.to(torch.bfloat16)


def state(Hl: int, seed: int, scale: float = 1.0):
    """A non-zero incoming (conv [3, 3C] bf16, ssm [Hl, 128, 128] fp32)."""
    g = torch.Generator().manual_seed(seed)
    conv = (torch.randn(3, 3 * Hl * 128, generator=g) * 0.5 * scale).to(torch.bfloat16)
    return conv, torch.randn(Hl, 128, 128, generator=g) * 0.05 * scale


def synthetic_shard(Hl: int = 8, seed: int = 5, saturate: bool = True) -> dict:
    """A KDA shard with random weights. saturate: exp(A_log) (f_b f_a + dt_bias) >= ~80 on every channel (g = -5 to fp32
    precision: the gate's lower bound) and b_proj rows that drive beta towards 1 (with inputs of positive mean)."""
    g = torch.Generator().manual_seed(seed)
    C = Hl * 128
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)  # noqa: E731
    w_in = r(3 * C + Hl + 256, 4096)
    if saturate:
        w_in[3 * C:3 * C + Hl] = (torch.randn(Hl, 4096, generator=g) * 0.02 + 0.01).to(torch.bfloat16)
    return {"w_in": w_in.contiguous(), "f_b": r(C, 128, sc=0.05), "g_b": r(C, 128, sc=0.05),
            "conv": (torch.randn(4, 3 * C, generator=g) * 0.3).float(),
            "A_log": torch.full((Hl,), 3.0 if saturate else 0.0) + 0.1 * torch.randn(Hl, generator=g),
            "dt_bias": (torch.full((C,), 10.0) if saturate else torch.zeros(C)) + 0.1 * torch.randn(C, generator=g),
            "o_norm": (1.0 + 0.1 * torch.randn(128, generator=g)).to(torch.bfloat16), "o_proj": r(4096, C)}


def run_case(x, w, conv, ssm, nv: int):
    """kernel path (default impl), the compiled-torch stand-in (fp32 gate products), fp32 reference, and the CPU
    torch path with the source's bf16 gate products (for the record) -> tuples of tensors."""
    n = torch.tensor(nv, dtype=torch.int32)
    k = K.kda_prefill(x, w, conv, ssm, n)
    t = compiled_torch_prefill(x, w, conv, ssm, n)
    r = K.kda_prefill_reference(x, w, conv, ssm, n)
    tb = K.kda_prefill(x, w, conv, ssm, n, impl="torch")
    return k, t, r, tb


def errors(k, t, r, tb, nv: int) -> dict:
    (ok_, ck, sk), (ot, ct, st), (orf, crf, srf), (ob, _, sb) = k, t, r, tb
    return dict(out=_rel(ok_[:nv].float(), orf[:nv]), ssm=_rel(sk, srf), conv=_rel(ck.float(), crf),
                out_vs_torch=_rel(ok_[:nv].float(), ot[:nv].float()), ssm_vs_torch=_rel(sk, st),
                conv_vs_torch=_rel(ck.float(), ct.float()), torch_out=_rel(ot[:nv].float(), orf[:nv]),
                torch_ssm=_rel(st, srf), out_vs_torch_bf16_gate=_rel(ok_[:nv].float(), ob[:nv].float()),
                ssm_vs_torch_bf16_gate=_rel(sk, sb))


def check(e: dict) -> bool:
    return e["out"] <= TOL and e["ssm"] <= TOL and e["conv"] <= TOL_CONV


# --------------------------------------------------------------------------------------------- (a) synthetic g ~ -5


@pytest.mark.parametrize("T", [64, 256])
def test_synthetic_gate_at_lower_bound(T):
    w = synthetic_shard()
    g = torch.Generator().manual_seed(T)
    x = (torch.randn(T, 4096, generator=g) + 0.5).to(torch.bfloat16)  # positive mean: b = x . b_proj >> 0, beta ~ 1
    conv, ssm = state(8, T + 1)
    # the gate really sits at its bound: g = -5 sigmoid(exp(A_log) (bf16(f_b f_a) + dt_bias)) within 1e-3 of -5
    yin = torch.nn.functional.linear(x, w["w_in"])
    gk, beta = K._gate_beta(yin[:, 3 * 1024:3 * 1024 + 8], yin[:, 3 * 1024 + 8:3 * 1024 + 136], w, 8)
    assert float(gk.max()) < -4.99 and float(beta.min()) > 0.99, (float(gk.max()), float(beta.min()))
    k, t, r, tb = run_case(x, w, conv, ssm, T)
    e = errors(k, t, r, tb, T)
    finite = bool(k[0].isfinite().all() and k[2].isfinite().all())
    _record(dict(kind="synthetic_g_at_lower_bound", T=T, n_valid=T, g_max=float(gk.max()), rel_err=e,
                 finite=finite, ok=check(e) and finite))
    assert finite and check(e), e


# --------------------------------------------------------------------------------------------- (b) real shards


@pytest.fixture(scope="module", params=[(0, 0), (0, 7), (4, 0), (4, 7)], ids=lambda p: f"L{p[0]}r{p[1]}")
def shard(request):
    layer, rank = request.param
    return layer, rank, K.shard_kda(checkpoint(), layer, rank, 8)


@pytest.mark.parametrize("T,nv", [(64, 64), (512, 512), (512, 300), (512, 256), (2048, 2048), (2048, 1500)])
def test_real_shard_against_fp32(shard, T, nv):
    layer, rank, w = shard
    x = block_inputs(checkpoint(), layer, T, seed=1000 * layer + 10 * rank + T + nv)
    conv, ssm = state(8, 7 + layer + rank)
    k, t, r, tb = run_case(x, w, conv, ssm, nv)
    e = errors(k, t, r, tb, nv)
    tight = e["out_vs_torch"] <= 1e-3 and e["ssm_vs_torch"] <= 1e-5 and e["conv_vs_torch"] == 0.0
    _record(dict(kind="real_shard_vs_fp32", layer=layer, rank=rank, tp=8, T=T, n_valid=nv, rel_err=e,
                 ok=check(e) and tight))
    assert check(e), e
    assert tight, e  # round 10: the compiled-torch stand-in (fp32 gate products), not the source's bf16 rounding


@pytest.mark.parametrize("tp", [4, 16])
def test_other_tp_head_groups(tp):
    """tp 4 (16 heads: two groups of 4 per program) and tp 16 (4 heads: 2 per program) at T 128 with padding."""
    w = K.shard_kda(checkpoint(), 0, tp - 1, tp)
    Hl = 64 // tp
    x = block_inputs(checkpoint(), 0, 128, seed=tp)
    conv, ssm = state(Hl, tp)
    k, t, r, tb = run_case(x, w, conv, ssm, 100)
    e = errors(k, t, r, tb, 100)
    tight = e["out_vs_torch"] <= 1e-3 and e["ssm_vs_torch"] <= 1e-5 and e["conv_vs_torch"] == 0.0
    _record(dict(kind="other_tp", tp=tp, rank=tp - 1, T=128, n_valid=100, rel_err=e, ok=check(e) and tight))
    assert check(e) and tight, e


# --------------------------------------------------------------------------------------------- (c) padding


@pytest.mark.parametrize("nv", [200, 192])
def test_padding_content_is_invisible(nv):
    w = K.shard_kda(checkpoint(), 4, 7, 8)
    T = 256
    x = block_inputs(checkpoint(), 4, nv, seed=nv)
    conv, ssm = state(8, nv + 3)
    g = torch.Generator().manual_seed(17)
    xr = torch.cat([x, (torch.randn(T - nv, 4096, generator=g) * 3).to(torch.bfloat16)])
    xz = torch.cat([x, torch.zeros(T - nv, 4096, dtype=torch.bfloat16)])
    n = torch.tensor(nv, dtype=torch.int32)
    o1, c1, s1 = K.kda_prefill(xr, w, conv, ssm, n)
    o2, c2, s2 = K.kda_prefill(xz, w, conv, ssm, n)
    same = dict(out=bool(torch.equal(o1[:nv], o2[:nv])), conv=bool(torch.equal(c1, c2)), ssm=bool(torch.equal(s1, s2)))
    _record(dict(kind="padding_bitwise", T=T, n_valid=nv, bitwise=same, ok=all(same.values())))
    assert all(same.values()), same


def test_n_valid_zero_leaves_the_state_bitwise():
    w = K.shard_kda(checkpoint(), 0, 0, 8)
    T = 128
    x = block_inputs(checkpoint(), 0, T, seed=3)
    conv, ssm = state(8, 5)
    o, c, s = K.kda_prefill(x, w, conv, ssm, torch.tensor(0, dtype=torch.int32))
    ok = dict(conv=bool(torch.equal(c, conv)), ssm=bool(torch.equal(s, ssm)), finite=bool(o.isfinite().all()))
    _record(dict(kind="n_valid_0", T=T, bitwise_and_finite=ok, ok=all(ok.values())))
    assert all(ok.values()), ok


# --------------------------------------------------------------------------------------------- (d) continuation


def test_continuation_matches_one_call():
    w = K.shard_kda(checkpoint(), 4, 0, 8)
    x = block_inputs(checkpoint(), 4, 2048, seed=99)
    conv, ssm = state(8, 11)
    n = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    o, c, s = K.kda_prefill(x, w, conv, ssm, n(2048))
    oa, ca, sa = K.kda_prefill(x[:1024], w, conv, ssm, n(1024))
    ob, cb, sb = K.kda_prefill(x[1024:], w, ca, sa, n(1024))
    e = dict(out=_rel(torch.cat([oa, ob]).float(), o.float()), ssm=_rel(sb, s), conv=_rel(cb.float(), c.float()),
             mid_ssm_vs_ref=_rel(sa, K.kda_prefill_reference(x[:1024], w, conv, ssm, n(1024))[2]))
    bitwise = bool(torch.equal(sb, s) and torch.equal(cb, c))
    _record(dict(kind="continuation_1024x2_vs_2048", rel_err=e, state_bitwise=bitwise,
                 ok=max(e["out"], e["ssm"], e["conv"]) <= 1e-4 and e["mid_ssm_vs_ref"] <= TOL))
    assert max(e["out"], e["ssm"], e["conv"]) <= 1e-4 and e["mid_ssm_vs_ref"] <= TOL, e


# --------------------------------------------------------------------------------------------- (e) activation


class _Count:
    def __init__(self, real, log):
        self.real, self.log = real, log

    def __getitem__(self, grid):
        def run(*args):
            self.log.append((grid, [tuple(a.shape) for a in args]))
            return self.real[grid](*args)
        return run


def test_default_prefill_runs_the_kernel_per_block(monkeypatch):
    """The engine's call (no impl argument, no env flag) launches the kernel once per token block of BLOCK_HT // Hl
    rows on grid 2 and never runs the torch chunk core; impl="torch" is the control."""
    w = synthetic_shard(saturate=False)
    log, core = [], []
    monkeypatch.setattr(K, "_PREFILL_K", _Count(K._PREFILL_K, log))
    real_chunked, real_inv = K.kda_chunked, K.unit_lower_inverse
    monkeypatch.setattr(K, "kda_chunked", lambda *a, **kw: core.append("kda_chunked") or real_chunked(*a, **kw))
    monkeypatch.setattr(K, "unit_lower_inverse", lambda *a, **kw: core.append("inverse") or real_inv(*a, **kw))
    for k in [k for k in os.environ if k.startswith("GLM_")]:
        monkeypatch.delenv(k)
    conv, ssm = state(8, 1)
    for T, launches in ((2048, 1), (4096, 2), (100, 1)):
        log.clear()
        x = (torch.randn(T, 4096) * 0.5).to(torch.bfloat16)
        out, c, s = K.kda_prefill(x, w, conv, ssm, torch.tensor(T - 7, dtype=torch.int32))
        assert out.shape == (T, 4096) and c.shape == conv.shape and s.shape == ssm.shape
        Tb = min(T, K.BLOCK_HT // 8)
        Tp = -(-Tb // 64) * 64
        assert [g for g, _ in log] == [2] * launches, log
        assert log[0][1] == [(Tp, 3072), (Tp, 3072 + 8 + 256), (1024, 128), (1024, 128), (128, 2 * 8 + 129),
                             (8, 128, 128)], log
        assert core == [], core
    log.clear()
    K.kda_prefill((torch.randn(128, 4096) * 0.5).to(torch.bfloat16), w, conv, ssm, torch.tensor(128, dtype=torch.int32),
                  impl="torch")
    assert log == [] and core == ["kda_chunked", "inverse"], (log, core)
    with pytest.raises(ValueError):
        K.kda_prefill(torch.zeros(64, 4096, dtype=torch.bfloat16), w, conv, ssm, torch.tensor(64), barrier=False)
    assert K.PREFILL_IMPL == "nki_fc" and K.PREFILL_PROGS == 2 and "nki" in K.IMPLS["kda_prefill"]
    assert "torch" in K.IMPLS["kda_prefill"]


def test_kernel_arguments():
    """aux replicates dt_bias (channel-major), exp(A_log), o_norm and n_valid on all 128 partitions."""
    w = synthetic_shard()
    y, yin = torch.randn(128, 3072), torch.randn(128, 3072 + 264).to(torch.bfloat16)
    ssm = torch.randn(8, 128, 128)
    args = K.prefill_kernel_args(y, yin, w, ssm, torch.tensor([77]))
    aux = args[4]
    assert aux.shape == (128, 2 * 8 + 129) and aux.dtype == torch.float32
    for p in (0, 63, 127):
        assert torch.equal(aux[p, :8], w["dt_bias"].view(8, 128)[:, p])
        assert torch.equal(aux[p, 8:16], torch.exp(w["A_log"]))
        assert torch.equal(aux[p, 16:144], w["o_norm"].float()) and float(aux[p, 144]) == 77.0
    assert args[0] is y or torch.equal(args[0], y)


# --------------------------------------------------------------------------------------------- (f) compile + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops.kda_prefill_nki import kda_prefill_tkg
from merlin.serving.glm5_flash.neuron.tests import test_kda_prefill_nki as TT
T, nv, layer, rank, birsim, perf = (int(a) for a in sys.argv[2:8])
w = K.shard_kda(TT.checkpoint(), layer, rank, 8)
x = TT.block_inputs(TT.checkpoint(), layer, T, seed=T + nv)
conv, ssm = TT.state(8, layer + rank)
nvt = torch.tensor([nv], dtype=torch.int64)
yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
args = K.prefill_kernel_args(y, yin, w, ssm, nvt)
names = ("y", "yin", "f_b", "g_b", "aux", "ssm")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {n: (bf(a) if a.dtype == torch.bfloat16 else a.contiguous().numpy()) for n, a in zip(names, args)}
art = tempfile.mkdtemp(prefix=f"kda_prefill_T{T}_")
k = CompileKernel(func=kda_prefill_tkg, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(birsim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               **({"neuronx_cc_backend_opts": ("--enable-perf-sim",)} if perf else {}))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
res = dict(T=T, n_valid=nv, layer=layer, rank=rank, neff_bytes=os.path.getsize(opts.output_path))
if birsim:
    zb, sb = (np.asarray(o) for o in compiled.birsim_outputs[:2])
    z = torch.from_numpy(np.frombuffer(zb.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(T, 1024))
    S = torch.from_numpy(np.asarray(sb, dtype=np.float32).reshape(8, 128, 128))
    os.environ["NKI_SIMULATOR"] = "1"
    zs, Ss = K._PREFILL_KS["nki_r10"][2](*args)  # plan 5: this compile is round 10's kernel, impl "nki_r10"
    out = torch.nn.functional.linear(z.to(torch.bfloat16), w["o_proj"])
    ro, rc, rs = K.kda_prefill_reference(x, w, conv, ssm, torch.tensor(nv, dtype=torch.int32))
    res.update(z_vs_sim=TT._rel(z[:nv], zs.float()[:nv]), ssm_vs_sim=TT._rel(S, Ss),
               out_vs_fp32=TT._rel(out.float()[:nv], ro[:nv]), ssm_vs_fp32=TT._rel(S, rs),
               finite=bool(z.isfinite().all() and S.isfinite().all()))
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


def _compile(T, nv, layer, rank, birsim, perf, tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(T), str(nv), str(layer), str(rank),
                             str(int(birsim)), str(int(perf))], env=env, cwd=tmp_path, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _result(proc, timeout=3000):
    out, err = proc.communicate(timeout=timeout)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("T,nv,layer,rank", [(128, 100, 0, 0), (512, 300, 4, 7), (512, 512, 0, 7), (2048, 1500, 4, 7)])
def test_neff_compile_and_birsim(T, nv, layer, rank, tmp_path):
    """The kernel compiled by neuronx-cc and run by BIRSim (Hl 8): z and the new ssm against the simulator and the
    o_proj partial / ssm against the fp32 reference."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(T, nv, layer, rank, True, False, tmp_path))
    ok = (r["finite"] and r["out_vs_fp32"] <= TOL and r["ssm_vs_fp32"] <= TOL and r["z_vs_sim"] <= 1e-3
          and r["ssm_vs_sim"] <= 1e-4)
    _record(dict(kind="neff_birsim", **r, ok=ok))
    assert ok, r


def test_neff_perf_sim_T2048(tmp_path):
    """Compile at the served shape (T 2048, Hl 8) with neuronx-cc's perf-sim: the per-call span (both programs) is
    recorded; it must stay well inside the round's <= ~5 ms composed KDA phase."""
    pytest.importorskip("neuronxcc")
    checkpoint()
    r = _result(_compile(2048, 2048, 0, 0, False, True, tmp_path))
    span = max(r["perf_sim_span_us"].values())
    _record(dict(kind="neff_perf_sim", T=2048, perf_sim_span_us=r["perf_sim_span_us"], neff_bytes=r["neff_bytes"],
                 engines=r["engines"].get("nc00"), ok=span <= 2500.0))
    assert span <= 2500.0, span


# --------------------------------------------------------------------------------------------- (g) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


def test_dma_rule_at_trace_time():
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KN

    w = synthetic_shard()
    T, nv = 128, 100
    x = (torch.randn(T, 4096) * 0.5).to(torch.bfloat16)
    conv, ssm = state(8, 2)
    nvt = torch.tensor([nv], dtype=torch.int64)
    yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
    args = K.prefill_kernel_args(y, yin, w, ssm, nvt)
    dmas, bad, transposes = [], [], []
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "tensor_reduce", "tensor_tensor_scan", "iota", "affine_select")
    real = {nm: getattr(KN.nisa, nm) for nm in names + ("dma_copy", "dma_transpose")}

    def spy_dma(*a, **kw):
        dst, src = kw.get("dst", a[0] if a else None), kw.get("src", a[1] if len(a) > 1 else None)
        dmas.append(dict(dst=dst, src=src, kw={k: v for k, v in kw.items() if k not in ("dst", "src")}))
        return real["dma_copy"](*a, **kw)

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
        z, s = K._PREFILL_K[K.PREFILL_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(z.float().isfinite().all()) and not bad and not transposes, (bad, transposes)
    assert dmas
    nhbm = 0
    for d in dmas:
        assert not _dynamic(d["src"]) and not _dynamic(d["dst"]), "no runtime offset on any DMA"
        assert set(d["kw"]) <= {"dge_mode", "engine", "name"} and "oob_mode" not in d["kw"], d["kw"]
        for t in (d["src"], d["dst"]):
            if _buf(t) in HBM:
                nhbm += 1
                pat = [list(p) for p in t.get_pattern()]
                assert pat[0][0] != 0, pat  # no stride-0 partition pattern
    assert nhbm == len(dmas)  # every DMA moves data between HBM and SBUF
    _record(dict(kind="dma_rule_trace", T=T, dmas=len(dmas), ok=True))


def test_fp32_core_at_trace_time():
    """Every chunk-core TensorE operand is fp32 (pair matrices, inverse, U / W, chain, output); bf16 appears only as
    the gate GEMM operands (the bf16 f_a / g_a and f_b / g_b, as in torch, and their bf16 transposes; the products land
    in fp32 PSUM and stay fp32: test_gate_products_fp32_at_trace_time) and in the 0/1 bf16 indicator matmuls that build
    the block masks (exact)."""
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KN

    w = synthetic_shard()
    T = 128
    x = (torch.randn(T, 4096) * 0.5).to(torch.bfloat16)
    conv, ssm = state(8, 4)
    nvt = torch.tensor([T], dtype=torch.int64)
    yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
    args = K.prefill_kernel_args(y, yin, w, ssm, nvt)
    seen = {"matmul": [], "transpose": []}
    real = {nm: getattr(KN.nisa, nm) for nm in ("nc_matmul", "nc_transpose")}

    def dt(t):
        return str(t.dtype).split(".")[-1]

    def mm(*a, **kw):
        seen["matmul"].append((dt(kw["stationary"]), dt(kw["moving"]), dt(kw["dst"])))
        return real["nc_matmul"](*a, **kw)

    def tr(*a, **kw):
        seen["transpose"].append((dt(kw["data"]), dt(kw["dst"])))
        return real["nc_transpose"](*a, **kw)

    try:
        nisa.nc_matmul, nisa.nc_transpose = mm, tr
        K._PREFILL_KS["nki_r10"][K.PREFILL_PROGS](*args)  # round 10's kernel (plan 5's: test_kda_prefill_tkg2.py)
    finally:
        nisa.nc_matmul, nisa.nc_transpose = real["nc_matmul"], real["nc_transpose"]
    nprog, G, NCH = 2, 4, T // 64
    bf_mm = [m for m in seen["matmul"] if "bfloat16" in m[:2]]
    f32_mm = [m for m in seen["matmul"] if m[:2] == ("float32", "float32")]
    assert len(bf_mm) + len(f32_mm) == len(seen["matmul"]) and all(m[2] == "float32" for m in seen["matmul"])
    # bf16 matmuls: per program 6 mask builders + per chunk G f_b and G g_b products
    assert len(bf_mm) == nprog * (6 + NCH * 2 * G), len(bf_mm)
    # fp32 matmuls per program and chunk: 8 G pair blocks + 10 G inverse + G (k e^G) S + G vn + G kd^T vn + 2 G o
    assert len(f32_mm) == nprog * NCH * G * (8 + 10 + 5), len(f32_mm)
    bf_tr = [t for t in seen["transpose"] if t[0] == "bfloat16"]
    f32_tr = [t for t in seen["transpose"] if t[0] == "float32"]
    assert all(t[0] == t[1] for t in seen["transpose"]) and len(bf_tr) + len(f32_tr) == len(seen["transpose"])
    assert len(bf_tr) == nprog * (2 * G + NCH * 2), len(bf_tr)  # f_b^T, g_b^T per head; f_a, g_a per chunk
    assert len(f32_tr) == nprog * NCH * G * (2 + 2 + 5 + 1), len(f32_tr)  # q|k, L^T|QK^T, B^T x 5, decay
    _record(dict(kind="fp32_core_trace", T=T, matmuls_fp32=len(f32_mm), matmuls_bf16=len(bf_mm),
                 transposes_fp32=len(f32_tr), transposes_bf16=len(bf_tr), ok=True))


_TENSOR_ARGS = ("src", "data", "data0", "data1", "data2", "stationary", "moving", "on_true_tile", "operand0",
                "operand1", "bias")


def _rounding_trace(kernel, T: int = 128):
    """Run `kernel` (a wrap_nki caller, grid 2) once under the simulator with every nisa compute instruction spied:
    -> (roundings: (instruction, dst shape) of each instruction that writes bf16 from an fp32 input,
        psum_copies: (dst dtype, dst shape) of each tensor_copy out of an fp32 PSUM tile)."""
    import nki.isa as nisa

    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "nc_transpose",
             "tensor_reduce", "tensor_tensor_scan", "affine_select", "memset", "iota")
    real = {nm: getattr(nisa, nm) for nm in names}
    roundings, psum_copies = [], []

    def dt(t):
        return str(t.dtype).split(".")[-1]

    def make_spy(name):
        def spy(*a, **kw):
            dst = kw["dst"]
            ins = [kw[k] for k in _TENSOR_ARGS if hasattr(kw.get(k), "dtype")]
            if dt(dst) == "bfloat16" and any(dt(t) == "float32" for t in ins):
                roundings.append((name, tuple(dst.shape)))
            if name == "tensor_copy" and _buf(kw["src"]) == "psum" and dt(kw["src"]) == "float32":
                psum_copies.append((dt(dst), tuple(dst.shape)))
            return real[name](*a, **kw)
        return spy

    w = synthetic_shard()
    x = (torch.randn(T, 4096, generator=torch.Generator().manual_seed(T)) * 0.5).to(torch.bfloat16)
    conv, ssm = state(8, 6)
    nvt = torch.tensor([T], dtype=torch.int64)
    yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
    args = K.prefill_kernel_args(y, yin, w, ssm, nvt)
    try:
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        z, s = kernel[K.PREFILL_PROGS](*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(z.float().isfinite().all() and s.isfinite().all())
    return roundings, psum_copies


def test_gate_products_fp32_at_trace_time():
    """Round 10: the gate GEMM products f_b(f_a) (`gpb`) and g_b(g_a) (`gbb`) stay fp32, as in the compiled torch path:
    every tensor_copy out of an fp32 PSUM tile lands in fp32 SBUF, and the kernel's only fp32 -> bf16 rounding is z (the
    o_proj input; one VectorE multiply per head group and chunk). The bf16-gate variant (round 9's kernel) adds
    exactly the two gate-product copies per chunk, and this check sees them."""
    T, nprog, NCH, G = 128, 2, 2, 4
    zshape = (64, G, 128)
    roundings, copies = _rounding_trace(K._PREFILL_KS["nki_r10"], T)  # round 10 kernel; plan 5: test_kda_prefill_tkg2
    assert roundings == [("tensor_tensor", zshape)] * (nprog * NCH), roundings  # z only
    assert copies and all(d == "float32" for d, _ in copies), copies
    # PSUM -> SBUF copies: gpb (128, G, 64), gbb (64, G, 128) with o / vn, q|k, L^T|QK^T, B^T, the masks (64, 64)
    assert sorted(set(s for _, s in copies)) == sorted({(128, G, 64), (64, G, 128), (128, 2, G, 64), (64, 2, G, 64),
                                                        (64, G, 64), (64, 64)}), copies
    bad, bad_copies = _rounding_trace(bf16_gate_kernel(), T)  # negative control: gpb / gbb bf16
    extra = sorted(set(bad) - set(roundings))
    assert sorted(bad) == sorted(roundings + [("tensor_copy", (128, G, 64)), ("tensor_copy", (64, G, 128))]
                                 * (nprog * NCH)), bad
    assert sorted(d for d, _ in bad_copies if d == "bfloat16") == ["bfloat16"] * (2 * nprog * NCH)
    _record(dict(kind="gate_products_fp32_trace", T=T, roundings=len(roundings), psum_copies_fp32=len(copies),
                 bf16_gate_variant_extra_roundings=[list(e) for e in extra], ok=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
