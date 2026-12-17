"""The P/D prefill engine's glue for plan 45's union back (impl qsa_prefill_attn "union_pd"; ops/qsa_sharded.py
`prefill_back` / `attention_union_pd` / `union_pd_self_test`), in the NKI CPU simulator at the engine's shapes:

- `attention_union_pd` (the engine's fixed build: KT 1024, "pe", store form "syncpk") against the torch masked back
  (`attention_masked`, the reference of the served scan) on one 512-row window at kv_shards 2, the front's group bias
  as the mask, at 64k and 100k contexts (100k: the bias / block table padded to the prep's power-of-2 width), both
  shards, a chunk at the bucket's end and an unaligned one;
- `prefill_back`'s dispatch: "union_pd" runs the union at C >= UNION_PD_MIN_C, the NKI masked scan below and the
  dense attention in the dense regime; "auto" never runs the union;
- the build does not read the module's env overrides; the startup self-test glue tests the union buckets only, at the
  engine's build.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_union_engine.py -q
"""
from __future__ import annotations

import os

import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_union_pd as TU  # noqa: E402


@pytest.fixture
def ks2(monkeypatch):
    """kv_shards 2 (the P/D prefill engine's), the union kernels simulated; restores the process-global layout."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    yield
    SH.configure(prev)


def _rs_head_group(k: int):
    """Single-rank stand-in of the KV head's reduce-scatter: head group k's chunk (with `_ag_repeat` the merge's max
    is the rank's own, so the result is head group k's normalized attention of this shard)."""
    return lambda x: x.view(SH.KV_SHARDS, -1, *x.shape[1:])[k]


def _window(C, T, start, shard_i, seed):
    g = torch.Generator().manual_seed(seed)
    NL, LB = C // (4 * 2), C // (32 * 2)
    nblk = LB + 40
    cache = {k: (torch.randn(nblk, 32, 1, 256, generator=g) * (0.5 if k == "k" else 1.0)).to(torch.bfloat16)
             for k in ("k", "v")}
    lbt = (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32).view(1, LB)
    lbt[0, 5] = nblk - 1                                                 # the pool's last block
    shard = torch.tensor([shard_i])
    pos = torch.arange(start, start + T).view(1, T)
    sel = UP.union_selection(pos, shard, NL, 2, seed)
    gb = UP.group_bias_ks(sel, pos, shard, 2).view(1, T, NL)             # the front's group bias, as the engine's
    q = (torch.randn(1, T, 12 // SH.KV_SHARDS, 256, generator=g) * 2.0).to(torch.bfloat16)  # the rank's Q heads
    return cache, lbt, shard, pos, gb, q


@pytest.mark.parametrize("C,start,shard", [(65536, 65536 - 512, 1), (65536, 60001, 0), (102400, 102400 - 1003 - 512, 0),
                                           (102400, 102400 - 512, 1)])
def test_union_pd_matches_masked_back(ks2, C, start, shard):
    """One 512-row window (the engine's per-window back), kv_shards 2: the union (engine build) == the torch masked
    back within the union's tolerance, per head group."""
    T = 512
    cache, lbt, sh, pos, gb, q = _window(C, T, start, shard, C + start)
    assert SH.union_pd_ok(lbt.shape[-1] * SH.TOK_PER_SB)
    for k in range(SH.KV_SHARDS):
        rs = _rs_head_group(k)
        got = SH.attention_union_pd(q, cache, lbt, pos, gb, sh, SH._ag_repeat, rs)
        ref = SH.attention_masked(q, cache, lbt, pos, gb, sh, SH._ag_repeat, rs)
        assert got.shape == ref.shape == (1, T, 12 // SH.KV_SHARDS, 256) and got.dtype == torch.bfloat16
        g32, r32 = got.float(), ref.float()
        assert bool(torch.isfinite(g32).all())
        rel = float((g32 - r32).norm() / r32.norm().clamp_min(1e-30))
        row = ((g32 - r32).norm(dim=-1) / r32.norm(dim=-1).clamp_min(1e-3)).max().item()
        print(f"C {C} start {start} shard {shard} head group {k}: rel-L2 {rel:.2e}, worst row {row:.2e}")
        assert rel < 5e-3 and row < 3e-2, (k, rel, row)


def test_prefill_back_dispatch(ks2, monkeypatch):
    """"union_pd": the union at C >= UNION_PD_MIN_C, the NKI masked scan below, the dense attention when dense;
    "auto" never the union."""
    calls = []

    def tag(name):
        def fn(q, *a, **k):
            calls.append(name)
            return torch.zeros_like(q)
        return fn

    monkeypatch.setattr(SH, "attention_union_pd", tag("union"))
    monkeypatch.setattr(SH, "attention_masked_nki", tag("scan"))
    monkeypatch.setattr(SH, "attention_masked", tag("torch"))
    monkeypatch.setattr(SH, "attention", tag("dense"))
    monkeypatch.setattr(Q, "qsa_output", lambda attn, gate, o_w: attn)
    T = 16
    q = torch.zeros(T, 6, 256, dtype=torch.bfloat16)
    pos = torch.arange(T)
    want = {(65536, "union_pd"): "union", (32768, "union_pd"): "union", (16384, "union_pd"): "scan",
            (1024, "union_pd"): "dense", (65536, "auto"): "scan", (65536, "torch"): "torch",
            (102400, "union_pd"): "union", (131072, "union_pd"): "union", (262144, "union_pd"): "scan"}
    for (C, impl), name in want.items():
        calls.clear()
        bt = torch.zeros(C // SH.TOK_PER_SB, dtype=torch.int32)
        SH.prefill_back(q, None, None, None, None, pos, bt, torch.tensor([0]), None, ag=None, rs=None,
                        attn_impl=impl)
        assert calls == [name], (C, impl, calls)


def test_build_is_fixed_and_self_test_glue(ks2, monkeypatch):
    """The engine passes KT 1024 / "pe" / "syncpk" explicitly (the module's env overrides do not reach it), and its
    startup self-test covers the union buckets only, at that build."""
    assert (SH.UNION_PD_KT, SH.UNION_PD_VARIANT, SH.UNION_PD_OOB) == (1024, "pe", "syncpk")
    seen = {}

    def kout(*a, **k):
        seen["kout"] = (a[8], k["variant"], k["oob"], a[7], tuple(a[5].shape), tuple(a[3].shape))
        raise StopIteration

    monkeypatch.setattr(UP, "PD_OOB", "r3")          # what QSA_UNION_PD_OOB=r3 would set at import
    monkeypatch.setattr(UP, "PD_VARIANT", "full")
    monkeypatch.setattr(UP, "union_kernel_outputs", kout)
    with pytest.raises(StopIteration):
        SH.attention_union_pd(torch.zeros(1, 10, 6, 256, dtype=torch.bfloat16), {"k": None, "v": None},
                              torch.zeros(1, 1600, dtype=torch.int32), torch.arange(10).view(1, 10),
                              torch.zeros(1, 10, 12800, dtype=torch.bfloat16), torch.tensor([0]), SH._ag_repeat, None)
    assert seen["kout"] == (1024, "pe", "syncpk", 2, (10, 16384), (1, 2048))  # 100k: padded to the prep's width

    def st(device, **k):
        seen["st"] = k
        return {"ok": 1}

    monkeypatch.setattr(UP, "union_pd_self_test", st)
    assert SH.union_pd_self_test("cpu", 512, [16384, 2048]) == {}
    assert "st" not in seen
    SH.union_pd_self_test("cpu", 512, {65536, 102400, 16384})
    k = seen["st"]
    assert k["shapes"] == ((512, 131072), (512, 65536)) and k["kts"] == (1024,) and k["shards"] == 2
    SH.union_pd_self_test("cpu", 512, {102400, 131072, 262144})          # 100k runs the kernels at 131k's shapes
    assert seen["st"]["shapes"] == ((512, 131072),)
    assert (k["variant"], k["oob"]) == ("pe", "syncpk")


def test_engine_self_test_on_simulated_kernels(ks2):
    """The engine's startup call at its chunk rows on its own pools passes on the simulated kernels (64k: the
    narrowest union bucket job 2 runs)."""
    stats = SH.union_pd_self_test("cpu", 512, [65536], log=lambda *a: None)
    assert set(stats) == {"512x65536_kt1024"} and stats["512x65536_kt1024"]["rel_l2"] < UP.UNION_TOL["rel_l2"]


@pytest.mark.parametrize("C", [32768, 65536, 131072])
@pytest.mark.parametrize("name", UP.KERNELS)
def test_engine_build_has_no_oob_skip(name, C, tmp_path):
    """Every kernel of the engine's build (KT 1024, "pe", "syncpk") at the engine's window rows (512) and the kernel
    shapes of every union bucket (32k, 64k; 131k = the 100k bucket's padded width) lowers with every DMA at oob_mode
    error (no `oob_is_err=false` in the lowered MLIR) and passes the BIR checks (PSUM blocks, Scalar engine opcodes);
    the attention at the 100k / 131k shapes compiles to a NEFF with neuronx-cc."""
    assert C == SH.union_pd_width(C // 8) * 8
    neff = name == "qsa_union_attn_pd" and C == 131072
    if neff:
        pytest.importorskip("neuronxcc")
    TU.lower(name, 512, C, SH.UNION_PD_KT, tmp_path, neff=neff, variant=SH.UNION_PD_VARIANT, oob=SH.UNION_PD_OOB)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0, name
