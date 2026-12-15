"""The P/D prefill engine's glue for plan 45's union back (impl qsa_prefill_attn "union_pd"; ops/qsa_sharded.py
`prefill_back` / `attention_union_pd` / `union_pd_self_test`), in the NKI CPU simulator at the engine's shapes:

- `attention_union_pd` (the engine's fixed build: KT 1024, "pe", store form "syncpk") against the torch masked back
  (`attention_masked`, the reference of the served scan) on one 512-row window at kv_shards 2, the front's group bias
  as the mask, at 64k and 100k contexts (100k: the bias / block table padded to the prep's power-of-2 width), both
  shards, a chunk at the bucket's end and an unaligned one;
- `prefill_back`'s dispatch: "union_pd" runs the union at C >= UNION_PD_MIN_C, the NKI masked scan below and the
  dense attention in the dense regime; "auto" never runs the union;
- the build does not read the module's env overrides; the startup self-test glue tests the union buckets only, at the
  engine's build;
- the 262,144 bucket (plan 60): the split back (`prefill_back_h0` / `_h1`, a region per key half) runs the kernels
  twice at exactly the 131,072 bucket's shapes (half 1 on the second block table / group half, its positions shifted
  by 131,072), `attention_union_pd` refuses two halves in one call and `prefill_back` keeps the scan there; on one
  window (simulated kernels) the rows below 131,072 equal the 131,072 bucket's one-pass union on the same operands
  bit for bit after the cross-shard merge, and every row is within the union's tolerance of the host reference;
- the engine keys the 262k bucket's prefill to the split back's stage list (`Engine.prefill_key`), whose regions
  hold one key half's back each at every granularity, and its MTP window step likewise (`Engine.mtp_prefill_key`).

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_union_engine.py -q
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_union_pd as TU  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_region_variant as RV  # noqa: E402

Engine, cfg = RV.Engine, RV.cfg  # the engine class on a CPU host, the synthetic text config (fixture)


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
    assert (k["variant"], k["oob"], k["halves_mode"], k["windows"]) == ("pe", "syncpk", "split", 1)
    assert k["pad_rows"] is True and SH.UNION_PAD_ROWS  # plan 62 (g): the pad mask and its check, default on
    SH.union_pd_self_test("cpu", 512, {102400, 131072, 262144}, windows=4)  # 100k runs the kernels at 131k's shapes
    k = seen["st"]
    assert k["shapes"] == ((512, 262144), (512, 131072)) and (k["halves_mode"], k["windows"]) == ("split", 4)
    assert SH.union_pd_split(262144) and not SH.union_pd_ok(262144)
    assert not any(SH.union_pd_split(C) for C in (16384, 65536, 102400, 131072, 2 * 262144))


def test_262k_runs_the_131k_kernel_shapes(ks2, monkeypatch):
    """At the 262,144 bucket the split back runs the union kernels twice at the 131,072 bucket's shapes (its served
    NEFFs): `prefill_back_h0` half 0 on block table columns [0, 2048) and groups [0, 16384) at the chunk's positions,
    `prefill_back_h1` half 1 on the rest with the positions shifted by 32 x 2 x 2048 = 131,072, both at the engine's
    build, h0's q12 and partials passed to h1; `attention_union_pd` refuses the two-half width in one call."""
    calls = []

    def kout(q12, k, v, lbt, pos, gb, shard, shards, kt, kernels=None, variant=None, oob=None):
        calls.append(dict(shapes=(tuple(q12.shape), tuple(lbt.shape), tuple(pos.shape), tuple(gb.shape)),
                          lbt=lbt.clone(), pos=pos.clone(), gb=gb.clone(), build=(shards, kt, variant, oob), q12=q12))
        rows = UP.prep_geometry(q12.shape[0], gb.shape[-1])[1] + 2
        return torch.zeros(rows, 120 * 256), torch.full((rows, 120), -1e30), torch.zeros(rows, 120)

    monkeypatch.setattr(UP, "union_kernel_outputs", kout)
    monkeypatch.setattr(Q, "qsa_output", lambda attn, gate, o_w: attn)
    T = 30
    q = torch.randn(1, T, 6, 256).to(torch.bfloat16)
    pos = torch.arange(130000, 130000 + T).view(1, T)
    g = torch.Generator().manual_seed(1)
    for C in (131072, 262144):
        LB = C // 64
        lbt = torch.randint(1, 5000, (1, LB), generator=g, dtype=torch.int32)
        gb = (torch.rand(1, T, C // 8, generator=g) < 0.99).to(torch.bfloat16) * SH.GROUP_BIAS
        if C == 131072:
            out = SH.attention_union_pd(q, {"k": None, "v": None}, lbt, pos, gb, torch.tensor([1]), SH._ag_repeat,
                                        _rs_head_group(0))
        else:
            with pytest.raises(AssertionError, match="split back"):
                SH.attention_union_pd(q, {"k": None, "v": None}, lbt, pos, gb, torch.tensor([1]), SH._ag_repeat,
                                      _rs_head_group(0))
            h = SH.prefill_back_h0(q[0], gb, {"k": None, "v": None}, pos.view(T), lbt.view(LB), torch.tensor([1]),
                                   ag=SH._ag_repeat)
            assert len(h) == 4 and torch.equal(h[0], SH._gather_q(q[0], SH._ag_repeat))
            out = SH.prefill_back_h1(*h, q[0], gb, {"k": None, "v": None}, pos.view(T), lbt.view(LB),
                                     torch.tensor([1]), None, ag=SH._ag_repeat, rs=_rs_head_group(0))
            out = out[None]
        assert tuple(out.shape) == (1, T, 6, 256)
    one, h0, h1 = calls
    assert one["shapes"] == h0["shapes"] == h1["shapes"] == ((T, 12, 256), (1, 2048), (1, T), (T, 16384))
    assert one["build"] == h0["build"] == h1["build"] == (2, 1024, "pe", "syncpk")
    assert torch.equal(h0["lbt"], lbt[:, :2048]) and torch.equal(h1["lbt"], lbt[:, 2048:])
    assert torch.equal(h0["gb"], gb[0, :, :16384]) and torch.equal(h1["gb"], gb[0, :, 16384:])
    assert torch.equal(h0["pos"], pos) and torch.equal(h1["pos"], pos - 131072)
    assert h1["q12"] is h0["q12"]                                      # h1 takes h0's q12 (no second gather)


def _window_halves(T, start, shard_i, seed):
    """`_window` at the 262,144 bucket with the two-half self-test's masks (`halves_selection`)."""
    C = 262144
    g = torch.Generator().manual_seed(seed)
    NL, LB = C // 8, C // 64
    nblk = LB + 40
    cache = {k: (torch.randn(nblk, 32, 1, 256, generator=g) * (0.5 if k == "k" else 1.0)).to(torch.bfloat16)
             for k in ("k", "v")}
    lbt = (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32).view(1, LB)
    lbt[0, LB // 2] = nblk - 1                                           # the pool's last block, half 1's first
    shard = torch.tensor([shard_i])
    pos = torch.arange(start, start + T).view(1, T)
    sel = UP.halves_selection(pos, shard, NL, 2, seed)
    gb = UP.group_bias_ks(sel, pos, shard, 2).view(1, T, NL)
    q = (torch.randn(1, T, 12 // SH.KV_SHARDS, 256, generator=g) * 2.0).to(torch.bfloat16)
    return cache, lbt, shard, pos, gb, q


@pytest.mark.parametrize("start,shard", [(131072 - 64, 0), (131072 - 32, 1), (245760 - 64 - 1003, 1)])
def test_union_pd_262k_window(ks2, start, shard):
    """One 64-row window at the 262,144 bucket (the split back, simulated kernels), per head group: bit for bit the
    two halves composed in one function (`union_kernel_outputs_halves`); the rows below 131,072 equal the 131,072
    bucket's one-pass union of the half-0 operands bit for bit after the cross-shard merge (a chunk ending at 131,072
    on shard 0: its last row's open group is half 1's group 0, with no visible token); every row within the union's
    tolerance of the host reference merged the same way (`_merge`)."""
    T, C = 64, 262144
    cache, lbt, sh, pos, gb, q = _window_halves(T, start, shard, start)
    assert lbt.shape[-1] * SH.TOK_PER_SB == C
    Kf = Q.gather_context(cache["k"], lbt)[0, :, 0].float()
    Vf = Q.gather_context(cache["v"], lbt)[0, :, 0].float()
    q12 = SH._gather_q(q[0], SH._ag_repeat)
    rm, rl, ro = UP.sparse_partials_ref(q12, Kf, Vf, gb[0], pos, sh, 2)
    shallow = pos.view(T) < C // 2
    h = SH.prefill_back_h0(q[0], gb, cache, pos.view(T), lbt.view(-1), sh, ag=SH._ag_repeat)
    one_fn = UP.union_kernel_outputs_halves(h[0], cache["k"], cache["v"], lbt, pos, gb[0], sh, 2, 1024, variant="pe",
                                            oob="syncpk")
    for k in range(SH.KV_SHARDS):
        rs = _rs_head_group(k)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Q, "qsa_output", lambda attn, gate, o_w: attn)
            got = SH.prefill_back_h1(*h, q[0], gb, cache, pos.view(T), lbt.view(-1), sh, None, ag=SH._ag_repeat,
                                     rs=rs)[None]
        alt = UP.union_merge(*one_fn, T, SH._ag_repeat, rs, q.dtype)
        assert torch.equal(got[0].view(torch.int16), alt.view(torch.int16)), k
        if bool(shallow.any()):
            one = SH.attention_union_pd(q, cache, lbt[:, :2048], pos, gb[..., :16384], sh, SH._ag_repeat, rs)
            assert torch.equal(got[0, shallow].view(torch.int16), one[0, shallow].view(torch.int16)), k
        ref = SH._merge(rm, rl, ro, SH._ag_repeat, rs).to(torch.bfloat16)[None]
        g32, r32 = got.float(), ref.float()
        rel = float((g32 - r32).norm() / r32.norm().clamp_min(1e-30))
        print(f"262k start {start} shard {shard} head group {k}: rel-L2 {rel:.2e}, shallow rows {int(shallow.sum())}")
        assert bool(torch.isfinite(g32).all()) and rel < 5e-3, (k, rel)


def test_engine_self_test_on_simulated_kernels(ks2):
    """The engine's startup call at its chunk rows on its own pools passes on the simulated kernels (64k: the
    narrowest union bucket job 2 runs), the union prep's draws (fe63d18) at its launch shape included."""
    stats = SH.union_pd_self_test("cpu", 512, [65536], log=lambda *a: None)
    assert set(stats) == {"512x65536_kt1024", "512x65536_kt1024_pad_rows", "prep"}  # the pad mask's check: default on
    assert stats["512x65536_kt1024"]["rel_l2"] < UP.UNION_TOL["rel_l2"]
    assert all(v["invariant"] for v in stats["512x65536_kt1024_pad_rows"].values())
    assert stats["prep"]["shapes"] == [[512, 65536]], stats["prep"]


@pytest.mark.parametrize("C", [32768, 65536, 131072])
@pytest.mark.parametrize("name", UP.KERNELS)
def test_engine_build_has_no_oob_skip(name, C, tmp_path):
    """Every kernel of the engine's build (KT 1024, "pe", "syncpk") at the engine's window rows (512) and the kernel
    shapes of every union bucket (32k, 64k; 131k = the 100k bucket's padded width and both halves of the 262k
    bucket: `test_262k_runs_the_131k_kernel_shapes`) lowers with every DMA at oob_mode error (no `oob_is_err=false`
    in the lowered MLIR) and passes the BIR checks (PSUM blocks, Scalar engine opcodes); every kernel at the 131k
    shapes compiles to a NEFF with neuronx-cc."""
    assert C == SH.union_pd_width(C // 8) * 8
    neff = C == 131072
    if neff:
        pytest.importorskip("neuronxcc")
    TU.lower(name, 512, C, SH.UNION_PD_KT, tmp_path, neff=neff, variant=SH.UNION_PD_VARIANT, oob=SH.UNION_PD_OOB)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0, name


@pytest.mark.parametrize("back", ["window", "chunk"])
@pytest.mark.parametrize("gran", ["layer", "block", "op"])
def test_engine_262k_split_back_regions(ks2, cfg, gran, back, monkeypatch):
    """PD_PREFILL_4C (synthetic config) serving the 131k and 262k buckets: `Engine.prefill_key` keys 262k to the split
    back's stage list ("prefill", 1, "h2") and 131k to the one-back list; in the split list every QSA layer's back is
    2 W stages with the window keys (qsa_front "kv_once", qsa_back "window": W windows x half 0 / half 1,
    prefill_back_h0 / _h1) and 2 with plan 70's chunk keys (the profile's default: prefill_back_chunk_h0 / _h1 over
    the W windows), and at every granularity no region holds more than one of them (one union kernel set per NEFF,
    j231 / j235): with the window keys W - 1 + W more regions per QSA layer than the one-back list at "layer" /
    "block"; the one-back list has none. Every region compiles (identity compile)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = PROFILES["PD_PREFILL_4C"].engine_kwargs()
    assert kw["impls"]["qsa_back"] == "chunk"                          # the profile's default (plan 70)
    if back == "window":
        kw["impls"] = dict(kw["impls"], qsa_front="kv_once", qsa_back="window")
    if gran == "block":  # fp8_esplit_pd (served) runs one layer per region: the block program keeps fp8_ws_dq
        kw["impls"] = dict(kw["impls"], moe_routed="fp8_ws_dq")
    ecfg = EngineConfig(**dict(kw, context_buckets=(131072, 262144), granularity=gran))
    assert ecfg.impls["qsa_prefill_attn"] == "union_pd" and ecfg.prefill_varlen == "window"
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg, e.weights = ecfg, cfg, RV._weights(cfg)
    e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
    e.window = ecfg.prefill_window
    real = prog.compile_region
    monkeypatch.setattr(prog, "compile_region",
                        lambda r, compile_fn=None, templates=None: real(r, compile_fn=lambda f: f, templates=templates))
    assert e.prefill_key(262144) == ("prefill", 1, "h2")
    assert e.prefill_key(131072) == e.prefill_key(65536) == ("prefill", 1)
    W = max(ecfg.prefill_buckets) // ecfg.prefill_window
    nq = sum(lw["kind"] == "qsa" for lw in e.weights["layers"].values())
    base, split = e.regions(("prefill", 1)), e.regions(("prefill", 1, "h2"))
    halves = [s for s in e.stage_list(("prefill", 1, "h2")) if ".qsa_back_h" in s.name]
    per = W if back == "window" else 1                                  # back stages per half and QSA layer
    assert len(halves) == nq * 2 * per and W == 4
    assert not any(".qsa_back_h" in s.name for s in e.stage_list(("prefill", 1)))
    for r in split:
        assert sum(".qsa_back_h" in s.name for s in r.stages) <= 1, (gran, r.name)
    if gran != "op" and back == "window":
        assert len(split) == len(base) + nq * (2 * W - 1), (gran, len(base), len(split))
    first = [r for r in split if r.stages[0].name.startswith(halves[0].name.split(".")[0] + ".qsa_back_h")]
    want = ([f"qsa_back_h{h}.w{w}" for w in range(W) for h in (0, 1)] if back == "window"
            else ["qsa_back_h0", "qsa_back_h1"])
    assert [r.stages[0].name.split(".", 1)[1] for r in first] == want
    e.ecfg = SimpleNamespace(kv_shards=2, impls=dict(ecfg.impls, qsa_prefill_attn="auto"))
    assert e.prefill_key(262144) == ("prefill", 1)                   # the scan engine never splits
    e.ecfg, e.window = ecfg, 0
    assert e.prefill_key(262144) == ("prefill", 1)                   # nor one without varlen windows


@pytest.mark.parametrize("back", ["window", "chunk"])
@pytest.mark.parametrize("gran", ["layer", "block"])
def test_engine_262k_mtp_split_back_regions(ks2, cfg, gran, back, monkeypatch):
    """PD_PREFILL_4C_MTP's MTP window step at 262,144 (plan-pfx: its QSA back ran the masked scan, 62.1 ms against
    ~11.4 ms per split layer): `Engine.mtp_prefill_key` keys it to ("mtp_prefill", 1, "h2") where `prefill_key` is
    split and to ("mtp_prefill", 1) elsewhere; that stage list cuts the MTP layer's back into the target layers' key
    halves (2 W stages with the window keys, 2 with plan 70's chunk keys), at most one per region, and with
    qsa_sharded.UNION_PAD_ROWS both halves read seq_end (the pad-row mask); the one-back MTP list keeps one back.
    Plan 81's front-only key (prog.MTP_FRONT_KEY) is the split list's prefix up to the MTP layer's front. Every region
    compiles (identity compile)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs()
    assert kw["impls"]["qsa_back"] == "chunk"
    if back == "window":
        kw["impls"] = dict(kw["impls"], qsa_front="kv_once", qsa_back="window")
    if gran == "block":  # fp8_esplit_pd runs one layer per region: the block program keeps fp8_ws_dq
        kw["impls"] = dict(kw["impls"], moe_routed="fp8_ws_dq")
    ecfg = EngineConfig(**dict(kw, context_buckets=(131072, 262144), granularity=gran))
    assert ecfg.pd_mtp and ecfg.impls["qsa_prefill_attn"] == "union_pd"
    real = prog.compile_region
    monkeypatch.setattr(prog, "compile_region",
                        lambda r, compile_fn=None, templates=None: real(r, compile_fn=lambda f: f, templates=templates))
    W = max(ecfg.prefill_buckets) // ecfg.prefill_window
    per = W if back == "window" else 1
    for flag in (False, True):
        monkeypatch.setattr(SH, "UNION_PAD_ROWS", flag)
        e = Engine.__new__(Engine)
        e.ecfg, e.cfg, e.weights = ecfg, cfg, dict(RV._weights(cfg), mtp={"kind": "qsa"})
        e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
        e.window, e.mtp_hidden = ecfg.prefill_window, None
        assert e.mtp_prefill_key(262144) == ("mtp_prefill", 1, "h2")
        assert e.mtp_prefill_key(131072) == e.mtp_prefill_key(16384) == ("mtp_prefill", 1)
        one, split = e.stage_list(("mtp_prefill", 1)), e.stage_list(("mtp_prefill", 1, "h2"))
        assert [s.name for s in one if s.name.startswith("Lmtp.qsa_back")] == ["Lmtp.qsa_back"]
        halves = [s for s in split if s.name.startswith("Lmtp.qsa_back")]
        assert len(halves) == 2 * per and all(".qsa_back_h" in s.name for s in halves), [s.name for s in halves]
        assert all(("seq_end" in s.reads) == flag for s in halves), (back, flag)
        regs = e.regions(("mtp_prefill", 1, "h2"))
        assert all(sum(".qsa_back_h" in s.name for s in r.stages) <= 1 for r in regs)
        first = [r.stages[0].name.split(".", 1)[1] for r in regs if r.stages[0].name.startswith("Lmtp.qsa_back_h")]
        assert first == ([f"qsa_back_h{h}.w{w}" for w in range(W) for h in (0, 1)] if back == "window"
                         else ["qsa_back_h0", "qsa_back_h1"]), first
        assert len(regs) == len(e.regions(("mtp_prefill", 1))) + 2 * per - 1, (gran, back)
        # plan 81's front-only MTP step (prog.MTP_FRONT_KEY, every bucket, 262k included): the split list's stages
        # up to the MTP layer's QSA front, no key half, its regions the split list's first ones
        fo = e.stage_list(prog.MTP_FRONT_KEY)
        assert not any("qsa_back" in s.name for s in fo) and fo[-1].name == "mtp.next_ids.front_only"
        assert [s.name for s in fo[:-1]] == [s.name for s in split[:len(fo) - 1]]
        assert "Lmtp.q" in split[len(fo) - 1].reads and ".qsa_back_h0" in split[len(fo) - 1].name
        fregs = e.regions(prog.MTP_FRONT_KEY)
        assert [r.stages[0].name for r in fregs] == [r.stages[0].name for r in regs[:len(fregs)]]
    e.ecfg = SimpleNamespace(kv_shards=2, impls=dict(ecfg.impls, qsa_prefill_attn="auto"))
    assert e.mtp_prefill_key(262144) == ("mtp_prefill", 1)                # the scan engine never splits


def test_pad_rows_flag_reaches_the_window_back(ks2, cfg, monkeypatch):
    """Plan 62 (g): with qsa_sharded.UNION_PAD_ROWS at program build the QSA back stage (the window backs' and plan
    70's chunk back's, qsa_back "window" / "chunk") and the 262k split back's h0 / h1 read seq_end (and only then),
    the regions build, `prefill_back` hands seq_end to the union back only (the scan and the dense back never see
    it), and `prefill_back_chunk` hands the W windows' seq_end to the chunk kernels at a one-pass bucket and each
    window's to the window backs elsewhere."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(131072,), granularity="layer")
    real = prog.compile_region
    monkeypatch.setattr(prog, "compile_region",
                        lambda r, compile_fn=None, templates=None: real(r, compile_fn=lambda f: f, templates=templates))
    for back, front in (("window", "kv_once"), ("chunk", "chunk")):
        ecfg = EngineConfig(**dict(kw, impls=dict(kw["impls"], qsa_front=front, qsa_back=back)))
        for flag in (False, True):
            monkeypatch.setattr(SH, "UNION_PAD_ROWS", flag)
            e = Engine.__new__(Engine)
            e.ecfg, e.cfg, e.weights = ecfg, cfg, RV._weights(cfg)
            e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
            e.window = ecfg.prefill_window
            backs = [s for s in e.stage_list(("prefill", 1)) if ".qsa_back" in s.name]
            assert backs and all(s.name.endswith(".qsa_back") for s in backs), back
            assert all(("seq_end" in s.reads) == flag for s in backs), (back, flag)
            assert any("seq_end" in r.inputs for r in e.regions(("prefill", 1))) or not flag
    split_kw = dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(131072, 262144), granularity="layer")
    for back, front in (("window", "kv_once"), ("chunk", "chunk")):  # the 262,144 bucket's split back: both halves
        split_cfg = EngineConfig(**dict(split_kw, impls=dict(split_kw["impls"], qsa_front=front, qsa_back=back)))
        for flag in (False, True):  # ... read seq_end with the flag (the window back's per window, the chunk's two)
            monkeypatch.setattr(SH, "UNION_PAD_ROWS", flag)
            e = Engine.__new__(Engine)
            e.ecfg, e.cfg, e.weights = split_cfg, cfg, RV._weights(cfg)
            e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
            e.window = split_cfg.prefill_window
            halves = [s for s in e.stage_list(("prefill", 1, "h2")) if ".qsa_back_h" in s.name]
            assert halves and all(("seq_end" in s.reads) == flag for s in halves), (back, flag)
            assert all(s.name.split(".", 1)[1] in ("qsa_back_h0", "qsa_back_h1") for s in halves) == (back == "chunk")
            e.regions(("prefill", 1, "h2"))
    calls = []

    def tag(name):
        def fn(q, *a, **k):
            calls.append((name, k.get("seq_end")))
            return torch.zeros_like(q)
        return fn

    monkeypatch.setattr(SH, "attention_union_pd", tag("union"))
    monkeypatch.setattr(SH, "attention_masked_nki", tag("scan"))
    monkeypatch.setattr(CK, "chunk_back_attn", tag("chunk"))
    monkeypatch.setattr(Q, "qsa_output", lambda attn, gate, o_w: attn)
    q, se = torch.zeros(16, 6, 256, dtype=torch.bfloat16), torch.tensor([7])
    for C, want in ((65536, ("union", se)), (16384, ("scan", None))):
        calls.clear()
        SH.prefill_back(q, None, None, None, None, torch.arange(16), torch.zeros(C // SH.TOK_PER_SB, dtype=torch.int32),
                        torch.tensor([0]), None, ag=None, rs=None, attn_impl="union_pd", seq_end=se)
        assert calls == [want], (C, calls)
    se2 = torch.tensor([5, 19])                                         # 2 windows of 8 rows
    for C, want in ((65536, [("chunk", se2)]), (16384, [("scan", None)] * 2)):
        calls.clear()
        CK.prefill_back_chunk(q, q, torch.zeros(1, 16, 4), torch.zeros(1, 16, 4), None, torch.arange(16),
                              torch.zeros(2, C // SH.TOK_PER_SB, dtype=torch.int32), torch.tensor([0]), None, ag=None,
                              rs=None, window=8, attn_impl="union_pd", seq_end=se2)
        assert [c[0] for c in calls] == [w[0] for w in want], (C, calls)
        assert all((a[1] is None) == (b[1] is None) and (a[1] is None or torch.equal(a[1], b[1]))
                   for a, b in zip(calls, want)), (C, calls)
