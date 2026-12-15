"""CPU: PD_DECODE_8C's own pieces (plan 56 Stage 0; engine/decode_pd.py, engine/pd_record.py, the config / state /
engine hooks). The sharded L3 decode, SINK writes, select_masked4 at kv_shards 2 and the count padding run in their own
process (tests/pd_decode_cpu_check.py: `qsa_sharded.configure` is process-global).

- fused decode MoE glue: `fill_padded` (live rows bitwise unchanged, padded rows their group's first row or the first
  live group's, no NaN reaches the kernel), the 256-row slicing of `fused_routed` against one whole call of the
  emulated kernel, `fused_moe_block` = routed + shared in fp32 rounded once; plan 49's garbage padding (random values
  in the padded rows: the live rows' outputs bitwise equal; the host emulation is row-independent, so the kernel's
  schedule effect is checked on the device by `fused_self_test`);
- x8pc conversion of a rank's layer (`fused_device_weights`): kernel operands, no block-scaled bytes kept;
- the hand-off record: export from a prefill-side pool set (raw-key ring 4) and import into a decode-side one (ring 8,
  other block ids, other slot) round-trips every owned KV row, the open group's raw keys (p % 4 -> p % 8) and the
  state; `pd_record.check` on it; a 32-aligned shared prefix; the replicated allocators agree without arrays;
- config: MTP at kv_shards 2 (4 refused), sampled verify with MTP at kv_shards 2, the radix row bound at B x (k + 1);
  the allocator never hands out NULL or SINK; per-row sampling tuples in the verify step's inputs.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:  # CPU host: engine.py imports the runtime module (dropped again below: other tests probe for the real one)
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES  # noqa: E402

F8 = torch.float8_e4m3fn


def _ecfg(**kw):
    return EngineConfig(**dict(PROFILES["PD_DECODE_8C"].engine_kwargs(), **kw))


def _classic(**kw):
    """The profile with the classic GDN decode core and the nki front (plan 56 job 1's set: 3 state slots per
    request, the classic in / out layouts kept)."""
    imp = dict(PROFILES["PD_DECODE_8C"].engine_kwargs()["impls"], gdn_decode="nki_fused2", qsa_decode_scores="nki")
    return _ecfg(**dict(dict(impls=imp, ple_window=False, g1_drop_classic=False), **kw))


def test_pd_decode_cpu_check():
    p = subprocess.run([sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.neuron.tests.pd_decode_cpu_check"],
                       capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert lines, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(lines[-1])
    assert p.returncode == 0 and out["ok"], json.dumps(out, indent=1)


# ------------------------------------------------------------------------------------------ fused MoE glue
def test_fill_padded():
    G, N, H = 4, 6, 16
    x = torch.randn(G * N, H).to(torch.bfloat16)
    live = torch.zeros(G * N)
    live[0:4] = 1          # group 0: 4 live rows
    live[2 * N:2 * N + 1] = 1  # group 2: 1 live row; groups 1, 3 idle
    x[4:N] = float("nan")
    x[N:2 * N] = float("inf")
    x[3 * N:] = 1e30
    y = DP.fill_padded(x, live, G)
    src = DP.fill_sources(live, G)
    assert torch.equal(y.view(torch.int16), x[src].view(torch.int16))
    assert torch.equal(y[live > 0].view(torch.int16), x[live > 0].view(torch.int16))
    assert src[4:N].tolist() == [0, 0] and src[N:2 * N].tolist() == [0] * N
    assert src[2 * N + 1:3 * N].tolist() == [12] * 5
    assert bool(torch.isfinite(y.float()).all())
    # no live row at all: zeros
    z = DP.fill_padded(x, torch.zeros(G * N), G)
    assert not z.float().abs().sum() and bool(torch.isfinite(z.float()).all())
    # every row live: identity
    assert torch.equal(DP.fill_padded(x, torch.ones(G * N), G).view(torch.int16), x.view(torch.int16))


def _layer(E=64, EL=8, H=512, I=384, es=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(w_gu=(torch.randn(EL, H, 2, I, generator=g) * 60).clamp(-224, 224).to(F8),
                w_gu_s=torch.rand(EL, H // 128, 2, I // 128, generator=g) * 2e-4 + 1e-4,
                w_down=(torch.randn(EL, I, H, generator=g) * 60).clamp(-224, 224).to(F8),
                w_down_s=torch.rand(EL, I // 128, H // 128, generator=g) * 2e-4 + 1e-4,
                gate=(torch.randn(E, H, generator=g) * 0.05).to(torch.bfloat16), expert_start=es,
                sh_gate=(torch.randn(H, 32, generator=g) * 0.05).to(torch.bfloat16),
                sh_up=(torch.randn(H, 32, generator=g) * 0.05).to(torch.bfloat16),
                sh_down=(torch.randn(32, H, generator=g) * 0.05).to(torch.bfloat16),
                sh_gate_w=(torch.randn(1, H, generator=g) * 0.05).to(torch.bfloat16))


def test_fused_weights_and_slice_glue():
    m = _layer()
    d = DP.fused_device_weights(m, "cpu")
    assert not any(k in d for k in DP.DROP_KEYS) and all(k in d for k in DP.FUSED_KEYS)
    op = DP.fused_op(d)
    assert op["w_gu"].dtype == F8 and op["c_gu"].dtype == torch.float32 and op["e0"].item() == 8
    assert op["gate_t"].shape == (512, 64) and d["gate"].dtype == torch.bfloat16
    wpc = MF.pc_from_operands({k: v for k, v in op.items()})
    calls = []

    def emu_kernel(xs, o):  # the round-1 kernel's numerics on the host (router + top-10 + gu experts), one call
        calls.append(xs.shape[0])
        y, ids = MF.fused_emulation(xs, o["gate_t"].t(), wpc, int(o["e0"].item()), "gu")[:2]
        return y.bfloat16(), ids

    T = 640  # 256 + 256 + 128
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(T, 512, generator=g) * 2).to(torch.bfloat16)
    sliced = DP.fused_routed(x, d, kernel=emu_kernel)
    assert calls == [256, 256, 128]
    calls.clear()
    whole = emu_kernel(x, op)[0]
    assert torch.equal(sliced.view(torch.int16), whole.view(torch.int16))
    # the block: routed + shared on the filled rows, fp32 sum, rounded once
    live = torch.ones(T)
    live[300:320] = 0
    xg = x.clone()
    xg[300:320] = float("nan")
    out = DP.fused_moe_block(xg, d, live, groups=5, kernel=emu_kernel)
    xf = DP.fill_padded(xg, live, 5)
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

    sh = moe_ops.shared_expert_torch(xf, d["sh_gate"], d["sh_up"], d["sh_down"], d["sh_gate_w"])
    want = (DP.fused_routed(xf, d, kernel=emu_kernel).float() + sh.float()).to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))
    assert bool(torch.isfinite(out.float()).all())


def test_fused_v2_one_launch_per_block(monkeypatch):
    """moe_routed "fused_decode_v2" (plan 65 stage 2): fused_routed makes ONE launch of the block's v2 instance for
    T <= 512 (B16's 384 verify rows: r1 took two), refuses more; the default kernel is run_v2r1 on the engine's f_*
    operands with the given tag; fused_moe_block passes routed / tag through; the impl helpers."""
    m = _layer()
    d = DP.fused_device_weights(m, "cpu")
    op = DP.fused_op(d)
    wpc = MF.pc_from_operands({k: v for k, v in op.items()})
    calls = []

    def emu_kernel(xs, o):
        calls.append(xs.shape[0])
        y, ids = MF.fused_emulation(xs, o["gate_t"].t(), wpc, int(o["e0"].item()), "gu")[:2]
        return y.bfloat16(), ids

    g = torch.Generator().manual_seed(4)
    x = (torch.randn(384, 512, generator=g) * 2).to(torch.bfloat16)
    one = DP.fused_routed(x, d, kernel=emu_kernel, v2=True, tag="i2")
    assert calls == [384]
    calls.clear()
    assert torch.equal(one.view(torch.int16), DP.fused_routed(x, d, kernel=emu_kernel).view(torch.int16))
    assert calls == [256, 128]  # round 1's slices: the same rows' values (the emulation is row-local)
    with pytest.raises(ValueError, match="514 rows > 512"):
        DP.fused_routed(torch.zeros(514, 512, dtype=torch.bfloat16), d, kernel=emu_kernel, v2=True)
    seen = []
    monkeypatch.setattr(MF, "run_v2r1", lambda xs, o, tag="i0", dbg=False: (seen.append((xs.shape[0], tag)),
                                                                             emu_kernel(xs, o))[1])
    monkeypatch.setattr(MF, "run_r1", lambda xs, o: (seen.append((xs.shape[0], "r1")), emu_kernel(xs, o))[1])
    live = torch.ones(96)
    a = DP.fused_moe_block(x[:96], d, live, groups=8, routed="fused_v2", tag="m2")
    b = DP.fused_moe_block(x[:96], d, live, groups=8)
    assert seen == [(96, "m2"), (96, "r1")] and torch.equal(a.view(torch.int16), b.view(torch.int16))
    with pytest.raises(AssertionError):
        DP.fused_moe_block(x[:96], d, live, groups=8, routed="fused2")
    assert [DP.v2_tag(i) for i in (0, 1, 2, 3, 4, 47)] == ["i0", "i1", "i2", "i3", "i0", "i3"]
    assert (DP.v2_tag("mtp"), DP.v2_tag("mtp", "p2."), DP.v2_tag(5, "p2.")) == ("m1", "m2", "i1")
    assert DP.routed_of(DP.FUSED_V2_IMPL) == "fused_v2" and DP.routed_of(DP.FUSED_IMPL) == "fused"
    for impl, fused, v2 in ((DP.FUSED_IMPL, True, False), (DP.FUSED_V2_IMPL, True, True), ("fp8", False, False)):
        e = SimpleNamespace(impls={"moe_routed": impl})
        assert (DP.uses_fused(e), DP.uses_v2(e)) == (fused, v2)


def _fake_neff(path, own1=()):
    """A NEFF-shaped file: 1024 header bytes, then a tar with sg00 / sg01 def.json (core 0 defines scratch "_mem_1"
    and "_mem_2", core 1 refers to them remotely; `own1`: names core 1 defines itself)."""
    import io
    import tarfile

    v0 = {"in": {"type": "input", "size": 8}, ":_mem_1_sg0000": {"type": "virtual", "size": 64},
          "_mem_2": {"type": "virtual", "size": 32}, "_priv": {"type": "virtual", "size": 16}}
    v1 = {"in": {"type": "input", "size": 8}, "_mem_1_sg0000{0}": {"type": "remote-virtual", "size": 64},
          "_priv": {"type": "virtual", "size": 16}} | {n: {"type": "virtual", "size": 64} for n in own1}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for sg, v in (("sg00", v0), ("sg01", v1)):
            b = json.dumps({"var": v}).encode()
            ti = tarfile.TarInfo(f"{sg}/def.json")
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    path.write_bytes(b"\0" * 1024 + buf.getvalue())
    return str(path)


def _v2_fake(monkeypatch, d, bad_tag=None):
    """moe_decode_fused.run_v2r1 on the host: the round-1 numerics emulation (router + top-10 + gu experts); instance
    `bad_tag` perturbs one row by one BF16 ulp (a launch that is not the single launch's)."""
    op = DP.fused_op(d)
    wpc = MF.pc_from_operands({k: v for k, v in op.items()})
    calls = []

    def run_v2r1(xs, o, tag="i0", dbg=False):
        calls.append((xs.shape[0], tag))
        y, ids = MF.fused_emulation(xs, o["gate_t"].t(), wpc, int(o["e0"].item()), "gu")[:2]
        y = y.bfloat16()
        if tag == bad_tag:
            y.view(torch.int16)[3, 0] += 1
        return y, ids.to(torch.int32)

    monkeypatch.setattr(MF, "run_v2r1", run_v2r1)
    return calls


def test_fused_self_test_v2_and_region(monkeypatch):
    """fused_self_test(v2=True) at B16's decode rows on a host stand-in of the v2 kernel: the per-T checks run the
    v2 instance i0, then the in-region form chains i0..i3 and m1 / m2 at the largest decode row count and matches
    single launches; one instance off its single launch fails it, naming the case."""
    m = _layer()
    d = DP.fused_device_weights(m, "cpu", keep_host=True)

    def run(fn, *a):
        return list(fn(*a))

    calls = _v2_fake(monkeypatch, d)
    out = DP.fused_self_test(d, "cpu", rows=(96, 128), groups=8, run=run, log=lambda *a: None, v2=True,
                             decode_rows=(96, 128))
    assert [o["T"] for o in out[:2]] == [96, 128] and out[2]["case"] == "concentrated_routing" and out[2]["T"] == 128
    reg = out[3:]
    assert [(r["case"], r["T"], r["tags"]) for r in reg] == [("v2_region", 128, "i0/i1/i2/i3"),
                                                            ("v2_region", 128, "m1/m2")]
    assert all(r["y_rows_differ"] == 0 and r["ids_rows_differ"] == 0 and not r["neff_graded"] for r in reg)
    assert {t for _, t in calls} == {"i0", "i1", "i2", "i3", "m1", "m2"}
    _v2_fake(monkeypatch, d, bad_tag="i2")
    with pytest.raises(RuntimeError, match="in-region self-test failed at T=128.*'tags': 'i0/i1/i2/i3'"):
        DP.fused_self_test(d, "cpu", rows=(128,), groups=8, run=run, log=lambda *a: None, v2=True)


def test_neff_core_vars_and_region_grading(monkeypatch, tmp_path):
    """neff_core_vars: core 1's own internal vars (a duplicated LNC2 shared scratch) vs remote references and private
    scratch; v2_region_check grades the region NEFF when the single-launch NEFF has no core-1-own var, and only
    reports otherwise."""
    good = _fake_neff(tmp_path / "g.neff", own1=("_spill_7_i1", "-t9_i1_SpillSave2"))
    bad = _fake_neff(tmp_path / "b.neff", own1=("_mem_9",))
    v = DP.neff_core_vars(good)  # spills on core 1 only are private scratch, not a duplicated shared one
    assert v == dict(sgs=["sg00", "sg01"], core0_only={"_mem_1": 64, "_mem_2": 32}, core1_only={},
                     core1_spills={"_spill_7_i1": 64, "-t9_i1_SpillSave2": 64})
    assert DP.neff_core_vars(bad)["core1_only"] == {"_mem_9": 64}
    m = _layer()
    d = DP.fused_device_weights(m, "cpu", keep_host=True)
    _v2_fake(monkeypatch, d)
    op = DP.fused_op(d)

    def run(fn, *a):
        return list(fn(*a))

    def capture_with(region, single):
        import contextlib

        @contextlib.contextmanager
        def cap(what):
            yield [single if what == "single" else region]
        return cap

    kw = dict(T=64, op_d=op, run=run, device="cpu", H=512, MF=MF, regions=(("i0", "i1"),), log=lambda *a: None)
    ok = DP.v2_region_check(**kw, capture=capture_with(good, good))
    assert ok[0]["neff_graded"] and ok[0]["region_core1_own"] == [] and ok[0]["region_neff_sgs"] == 2
    with pytest.raises(RuntimeError, match="'region_core1_own': \\[\\('_mem_9', 64\\)\\]"):
        DP.v2_region_check(**kw, capture=capture_with(bad, good))
    rep = DP.v2_region_check(**kw, capture=capture_with(bad, bad))  # the rule does not hold for this NEFF kind
    assert not rep[0]["neff_graded"] and rep[0]["single_core1_own"] == [("_mem_9", 64)]


# ------------------------------------------------------------------------------------------ hand-off record
def _pools(nb, ring, slots, seed, layers=(3, 7), gdn=(0, 1), ple=(1,)):
    g = torch.Generator().manual_seed(seed)
    p = {}
    for i in list(layers) + ["mtp"]:
        c = Q.new_cache(nb, 1, ring=ring)
        for k in c:
            c[k].copy_(torch.randn(c[k].shape, generator=g).to(c[k].dtype))
        p[f"qsa_cache.L{i}"] = c
    for i in gdn:
        p[f"gdn_conv.L{i}"] = torch.randn(slots, 3, 40, generator=g)
        p[f"gdn_ssm.L{i}"] = torch.randn(slots, 2, 8, 8, generator=g)
    for i in ple:
        p[f"ple_conv.L{i}"] = torch.randn(slots, 2, 24, generator=g).to(torch.bfloat16)
    return p


@pytest.mark.parametrize("c1", [5000, 4099, 4096, 33])
def test_record_round_trip(c1):
    """Prefill-side pools (ring 4) -> record -> decode-side pools (ring 8, other blocks and slot) for both shards of
    a KV head: every position < c1 reads the same k / v, every complete group the same compressed key, the open
    group's raw keys sit at p % 8, the state is copied; positions >= c1 come out zero."""
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    pre_cfg = SimpleNamespace(kv_shards=2, num_blocks=400, num_slots=8, snapshot_bank=0, slots_per_request=1,
                              kv_sink=False)
    dec_cfg = _ecfg(num_blocks=600, num_slots=12)
    for shard in (0, 1):
        pa = Alloc(pre_cfg, cfg)
        for _ in range(3):  # different block ids on the two sides
            pa.ensure_blocks(pa.new_request(), 100)
        r = pa.new_request()
        pa.ensure_blocks(r, c1)
        r.seq_len, r.next_tok, r.drafts, r.ngram_ctx = c1, 11, [12, 13], [5, 6]
        src = _pools(400, 4, 8, seed=shard)
        meta, arr = DP.export_request(src, r, 0, c1, shard, 2, 4, shard, meta=dict(session="s1", seed=9))
        assert PR.check(meta, arr, (3, 7), (0, 1), (1,)) == [], PR.check(meta, arr, (3, 7), (0, 1), (1,))
        da = Alloc(dec_cfg, cfg)
        da.ensure_blocks(da.new_request(), 900)
        dst = _pools(600, 8, 12, seed=10 + shard)
        r2 = DP.import_request(dst, da, meta, arr, shard)
        assert (r2.seq_len, r2.next_tok, r2.drafts, r2.ngram_ctx) == (c1, 11, [12, 13], [5, 6])
        assert min(r2.blocks) >= 2 and r2.blocks != r.blocks[:len(r2.blocks)]
        for L in ("L3", "L7", "Lmtp"):
            a, b = src[f"qsa_cache.{L}"], dst[f"qsa_cache.{L}"]
            for p in range(c1 + 40):
                j = p // 32
                if j % 2 != shard or j >= len(r2.blocks):
                    continue
                la, lb = r.blocks[j] // 2, r2.blocks[j] // 2
                for x in ("k", "v"):
                    if p < c1:
                        assert torch.equal(a[x][la, p % 32], b[x][lb, p % 32]), (L, p, x)
                    else:
                        assert not b[x][lb, p % 32].any(), (L, p, x)
                gi = p // 4
                if p % 4 == 3:
                    if p < c1:
                        assert torch.equal(a["comp"][la, gi % 8], b["comp"][lb, gi % 8]), (L, p)
                    else:
                        assert not b["comp"][lb, gi % 8].any(), (L, p)
            for p in PR.open_positions(c1, shard, 2):
                j = p // 32
                assert torch.equal(a["raw"][r.blocks[j] // 2, p % 4], b["raw"][r2.blocks[j] // 2, p % 8]), (L, p)
        for k in ("gdn_conv.L0", "gdn_ssm.L1", "ple_conv.L1"):
            assert torch.equal(src[k][r.slot], dst[k][r2.slot]), k
        # a rank of another group: the same allocation, no arrays
        da2 = Alloc(dec_cfg, cfg)
        da2.ensure_blocks(da2.new_request(), 900)
        r3 = DP.import_request(None, da2, meta, None, shard)
        assert (r3.blocks, r3.slot, r3.slots) == (r2.blocks, r2.slot, r2.slots)
        assert PR.nbytes(arr) > 0


def test_record_check_catches_errors():
    meta = dict(version=PR.VERSION, rid=1, session=None, c0=0, c1=100, y1=1, drafts=[1, 2], ngram_ctx=[1, 2],
                temperature=0.0, top_k=0, top_p=1.0, seed=0, tp=4, kv_shards=2, tp_rank=1)
    assert PR.owned_blocks(0, 100, 1, 2) == [1, 3] and PR.open_positions(100, 1, 2) == []
    assert PR.open_positions(99, 1, 2) == [96, 97, 98] and PR.open_positions(99, 0, 2) == []  # block 3: shard 1
    errs = PR.check(meta, {}, (3,), (), ())
    assert any("missing array kv.3.k" in e for e in errs)
    assert PR.check({k: v for k, v in meta.items() if k != "seed"}, {}, (3,), ())[0] == "meta: missing seed"


# ------------------------------------------------------------------------------------------ config / state / inputs
def test_config_rules():
    e = _ecfg()
    assert e.mtp_k == 2 and e.kv_shards == 2 and e.sample_k == 20 and e.kv_sink
    with pytest.raises(ValueError, match="mtp_k"):
        EngineConfig(**dict(PROFILES["X"].engine_kwargs(), mtp_k=1, load_mtp=True))
    with pytest.raises(ValueError, match="B x"):  # radix: B x (k + 1) rows <= 64
        _classic(decode_buckets=(8, 32))
    with pytest.raises(AssertionError, match="kv_sink"):
        EngineConfig(**dict(PROFILES["A"].engine_kwargs(), kv_sink=True))


def test_alloc_never_hands_out_null_or_sink():
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    for mk, spr in ((_ecfg, 1), (_classic, 3)):  # G1 + the PLE window: one state slot per request; classic: 3
        a = Alloc(mk(num_blocks=40), cfg)
        assert a.first_block == 2
        r = a.new_request()
        a.ensure_blocks(r, 38 * 2 * 32)  # every allocatable block of both shards
        assert sorted(b // 2 for b in r.blocks if b % 2 == 0) == list(range(2, 40))
        assert sorted(b // 2 for b in r.blocks if b % 2 == 1) == list(range(2, 40))
        assert len(r.slots) == spr


def test_verify_inputs_take_per_row_uniforms():
    ecfg = _ecfg(context_buckets=(16384,))
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg, e.dev, e.ple_host, e._hold, e.kv_shards, e.kv_shard = ecfg, cfg, "cpu", None, [], 2, 1
    e.state = SimpleNamespace(allocs=[Alloc(ecfg, cfg, 0)])
    e.own = 0
    e._h2d = lambda t: t
    e._block_table_t = lambda r, C: torch.zeros(C // 64, dtype=torch.int32)
    e._ple_inputs = lambda toks, ctxs: {}
    r1, r2 = e.state.allocs[0].new_request(), e.state.allocs[0].new_request()
    rows = [(r1, [1, 2, 3]), (r2, [4, 5, 6])]
    s1 = [(1.0, 20, 0.95, 0.1), (1.0, 20, 0.95, 0.2), (1.0, 20, 0.95, 0.3)]
    inp = e._decode_inputs(rows, 8, 3, 16384, samp=[s1, None])
    sm = inp["samp"]
    assert sm.shape == (24, 4) and sm[:3, 3].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert not sm[3:].any()
    with pytest.raises(ValueError, match="one uniform per row"):
        e._decode_inputs(rows, 8, 3, 16384, samp=[(1.0, 20, 0.95, 0.5), None])
    # greedy rows may pass one tuple
    inp = e._decode_inputs(rows, 8, 3, 16384, samp=[(0.0, 0, 1.0, 0.0), None])
    assert not inp["samp"][:, 0].any() and inp["samp"][:3, 2].tolist() == [1.0] * 3


def test_garbage_padding_does_not_reach_live_rows():
    m = _layer(seed=4)
    d = DP.fused_device_weights(m, "cpu")
    wpc = MF.pc_from_operands(DP.fused_op(d))

    def emu_kernel(xs, o):
        y, ids = MF.fused_emulation(xs, o["gate_t"].t(), wpc, int(o["e0"].item()), "gu")
        return y.bfloat16(), ids

    G, N = 8, 24
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(G * N, 512, generator=g) * 2).to(torch.bfloat16)
    live = torch.ones(G * N)
    for gg, n in enumerate((24, 15, 0, 3, 24, 9, 1, 24)):  # ragged groups, one idle
        live[gg * N + n:(gg + 1) * N] = 0
    pad = live == 0
    outs = []
    for k in range(3):
        xg = x.clone()
        if k == 1:
            xg[pad] = float("nan")
        elif k == 2:
            xg[pad] = (torch.randn(int(pad.sum()), 512, generator=g) * 1e3).to(torch.bfloat16)
        outs.append(DP.fused_moe_block(xg, d, live, groups=G, kernel=emu_kernel))
    for o in outs[1:]:
        assert torch.equal(o[~pad].view(torch.int16), outs[0][~pad].view(torch.int16))
        assert bool(torch.isfinite(o.float()).all())


# ------------------------------------------------------------------------------------------ bench analysis
def _fake_rank(rank, wall=60.0, reps=6):
    """A pd_rank row with one profiled bucket: 3 forwards (13 + 2 + 2 regions) per step, executions on a clock offset
    by a constant from the host records."""
    fw_one = [("decode", 0.1, 30.0, 13), ("sync", 30.0, 31.0, 0), ("mtp_decode", 31.0, 40.0, 2),
              ("sync", 40.0, 41.0, 0), ("mtp_decode", 41.0, 50.0, 2), ("sync", 50.0, 51.0, 0)]
    names = [f"r{k}" for k in range(13)] + ["m0", "m1", "m0", "m1"]
    ex, rec = [], []
    t = 1000.0
    for s in range(reps):
        for k, nm in enumerate(names):
            rec.append((int((t + k * 2.0) * 1e6), int((t + k * 2.0) * 1e6) + 7, nm))
            ex.append((t + k * 2.0 + 0.5, t + k * 2.0 + 2.0, 1.5, "x"))
        t += wall
    timing = {"131072": dict(wall_ms=[wall] * reps, fwd=[fw_one] * reps)}
    prof = {"131072": dict(root="x", launches=len(ex), rec=rec, reps=reps, executions=ex)}
    return dict(rank=rank, core=rank, chip=rank // 4, construct_s=100.0, warmup_s=900.0, s1="pass", phase="done",
                hbm_peak_bytes=20.1e9, weight_bytes=8e9, fails=[], timing=timing, profiles=prof)


def test_bench_analysis_and_kill_lines(tmp_path):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    d = _fake_rank(0)
    an = BD.analyze_decode(d, "131072")
    assert an["n_per_step"] == 17 and an["busy_ms"] == pytest.approx(17 * 1.5)
    assert [f["regions"] for f in an["forwards"]] == [13, 2, 2] and an["sync_wait_ms"] == pytest.approx(3.0)
    assert an["wall_minus_busy_ms"] == pytest.approx(60.0 - 25.5)
    bad = _fake_rank(0)
    bad["profiles"]["131072"]["executions"] = bad["profiles"]["131072"]["executions"][:-1]
    assert "count check" in BD.analyze_decode(bad, "131072")["error"]
    for r in range(32):
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(_fake_rank(r, wall=95.0)))
    ok_g = dict(decode=dict(strong_misses=0, clear_agreement=0.99))
    suites = dict(oracle=dict(decode=dict(strong_misses=0, clear_agreement=0.99), prefill={}, per_group=[ok_g] * 8,
                              groups_differ_positions=3, groups_differ_strong=0),
                  dd=dict(equal=True, diffs={}), al=dict(sampled=dict(al=2.1), greedy=dict(al=1.4)),
                  mtp_self_test=dict(passed=True))
    (tmp_path / "pd_suites.json").write_text(json.dumps(suites))
    a = SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent")
    S = BD.summarize(tmp_path, 0, a)
    lines = sorted(k["line"] for k in S["kills"])
    assert lines == [5, 6], S["kills"]  # 95 ms > 1.5 x 59.6; greedy AL 1.4 < 1.5
    assert not any("cross-group" in f for f in S["flags"])
    # every group graded: one group below the bar is kill line 2; a strong cross-group difference is flagged; a failed
    # MTP protocol self-test is kill line 1
    suites["oracle"]["per_group"] = [ok_g] * 5 + [dict(decode=dict(strong_misses=1, clear_agreement=0.99))] + [ok_g] * 2
    suites["oracle"]["groups_differ_strong"] = 1
    suites["mtp_self_test"] = dict(passed=False, problems=["zero: group 0 request 0 first differs at token 3"])
    (tmp_path / "pd_suites.json").write_text(json.dumps(suites))
    S = BD.summarize(tmp_path, 0, a)
    assert sorted(k["line"] for k in S["kills"]) == [1, 2, 5, 6], S["kills"]
    assert "groups [5]" in next(k["why"] for k in S["kills"] if k["line"] == 2)
    assert any("cross-group" in f for f in S["flags"])
    assert S["timing"]["131072"]["tok_s_chip"] == pytest.approx(8 * 2.1 / 95.0 * 1e3)
    assert S["hbm_peak_gb_max"] == pytest.approx(20.1)
    # the op pass's terms
    assert BD.decode_term("L3.moe", ["moe_block"], "decode") == "moe"
    assert BD.decode_term("L3.moe.ag", ["all_gather"], "decode") == "coll"
    assert BD.decode_term("L4.gdn", ["gdn_decode"], "decode") == "gdn"
    assert BD.decode_term("Lmtp.moe", ["moe_block"], "mtp_decode") == "draft"
    assert BD.decode_term("L3.mix", ["all_reduce", "hc_combine_mix"], "decode") == "hc"
    assert BD.decode_term("final", ["hc_mix_final", "lm_head"], "decode") == "head"
    assert BD.decode_term("L7.front", ["qsa_proj"], "decode") == "qsa"
    assert BD.uniform(1, 2, 3) == BD.uniform(1, 2, 3) != BD.uniform(1, 2, 4)


# ------------------------------------------------------------------------------------------ decode_step host logic
def _two_group_engine(verify):
    """A stub Engine (host logic only) with MTP k = 2 over 2 DP groups (own group 0); verify[g]: the verify ids of
    group g's first request. Returns (eng, seen forwards)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as E
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_host_overhead import fake_engine

    eng = fake_engine(SimpleNamespace(Engine=E.Engine), shards=2, shard=0, num_blocks=4097, sample_k=0)
    eng.ecfg.__dict__.update(mtp=True, mtp_k=2, slots_per_request=3, decode_buckets=(8,), context_buckets=(16384,),
                             tp=1)
    eng.state.allocs = [eng.state.allocs[0], Alloc(eng.ecfg, eng.cfg, 1)]
    eng.n_groups, eng.world, eng.lay = 2, 2, prog.Layout(2, 1, True)
    eng.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
    eng.hidden, eng.mtp_hidden = "h", "mh"
    L = 3
    seen = []

    def run_regions(key, inputs, keep=False, hold=()):
        seen.append((key, inputs))
        return {"h": None, "mh": None}

    def finish(env, name, **k):
        rows = k["rows"]
        out = torch.zeros(2, rows, dtype=torch.int32)
        if name == "next_ids":
            for g in (0, 1):
                out[g, :L] = torch.tensor(verify[g])
        else:
            out[:, :] = 30 + torch.arange(rows)
        return out.reshape(-1)

    eng.run_regions, eng._finish = run_regions, finish
    return eng, seen


def _two_reqs(eng, specs):
    reqs = []
    for g, (depth, nxt, drafts) in enumerate(specs):
        r = eng.state.allocs[g].new_request()
        eng.state.allocs[g].ensure_blocks(r, depth)
        r.seq_len, r.next_tok, r.drafts = depth, nxt, list(drafts)
        reqs.append(r)
    return reqs


def test_decode_step_short_drafts_and_repeated_rids():
    """decode_step with MTP k = 2 over 2 DP groups whose requests share rid 0 (one counter per group's Alloc) at
    different depths: MTP pass 1 takes each request's own positions; a request with one draft (an imported
    request's first verify) runs [y1, d1, d1] with acceptance capped at its real draft and gets k drafts back."""
    B, L = 8, 3
    verify = {0: [11, 11, 5], 1: [21, 4, 4]}  # group 0: y0 == d1, y1 == the placeholder (must not count)
    eng, seen = _two_group_engine(verify)
    reqs = []
    for g, (depth, nxt, drafts) in enumerate([(96, 7, [11]), (480, 8, [21, 22])]):
        r = eng.state.allocs[g].new_request()
        assert r.rid == 0
        eng.state.allocs[g].ensure_blocks(r, depth)
        r.seq_len, r.next_tok, r.drafts = depth, nxt, list(drafts)
        reqs.append(r)
    out = eng.decode_step([[reqs[0]], [reqs[1]]], B=B)
    key, inp = seen[0]
    assert key == ("decode", L) and inp["ids"][:L].tolist() == [7, 11, 11]
    assert inp["positions"][:L].tolist() == [96, 97, 98]
    assert out == [[[11, 11]], [[21, 4]]]
    assert eng.stats == {"drafted": 3, "accepted": 2, "verify_rows": 2}
    r0, r1 = reqs
    assert (r0.seq_len, r0.slot, r0.next_tok) == (98, r0.slots[1], 11)
    assert (r1.seq_len, r1.slot, r1.next_tok) == (482, r1.slots[1], 4)
    key, inp = seen[1]
    assert key == ("mtp_decode", 1)
    assert inp["positions"][:L].tolist() == [96, 97, 98]  # own group's request (not group 1's 480 ..)
    assert inp["mtp.hrows"][:L].tolist() == [0, 1, 2]
    assert len(r0.drafts) == 2 and len(r1.drafts) == 2


# ------------------------------------------------------------------------------------------ prefill: dense routed path
def test_dense_routed_matches_the_x8pc_reference():
    """decode_pd.dense_routed (the prefill-like forwards' routed sum on the fused operands, XLA ops only): within bf16
    matmul rounding of the exact x8pc math (fp32, h rounded to BF16) on the routed rows, within the kernel's token
    FP8 step of plan 50's emulation, rows independent of each other bitwise; through fused_moe_block (routed
    "dense") the live rows are bitwise independent of garbage in the padded rows."""
    import torch.nn.functional as TF

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

    m = _layer()
    d = DP.fused_device_weights(m, "cpu")
    op = DP.fused_op(d)
    wpc = MF.pc_from_operands(op)
    EL, H, _, I = wpc["w_gu_pc"].shape
    es = int(op["e0"].item())
    T = 96
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(T, H, generator=g) * 2).to(torch.bfloat16)
    y = DP.dense_routed(x, d)
    assert y.dtype == torch.float32 and y.shape == (T, H)
    tw, tid, _ = moe_ops.moe_router_torch_topk_first(x, d["gate"])
    ref = torch.zeros(T, H)
    for e in range(EL):
        a = (tw * (tid == es + e)).sum(-1)
        r = a != 0
        if not bool(r.any()):
            continue
        G = (x[r].float() @ wpc["w_gu_pc"][e].float().reshape(H, 2 * I)) * wpc["c_gu"][e].float().repeat_interleave(128)
        h = (TF.silu(G[:, :I]) * G[:, I:]).bfloat16().float()
        ref[r] += (h @ wpc["w_down_pc"][e].float()) * wpc["c_dn"][e].float().repeat_interleave(128) * a[r, None]
    assert bool((ref.norm(dim=1) > 0).sum() > T // 4)  # enough rows routed to this rank's experts
    assert float((y - ref).norm() / ref.norm()) < 1e-2
    assert bool((y[ref.norm(dim=1) == 0] == 0).all())  # rows routed elsewhere: exactly 0
    emu = MF.routed_emulation(x, tw, tid, wpc, es)
    assert float((y - emu).norm() / emu.norm()) < 0.06
    x2 = x.clone()
    x2[50:] = (torch.randn(T - 50, H, generator=g) * 50).to(torch.bfloat16)
    assert torch.equal(DP.dense_routed(x2, d)[:50], y[:50])
    # the block on 4 groups of 24 rows, 6 padded rows per group, garbage there
    live = torch.ones(T)
    for gi in range(4):
        live[gi * 24 + 18:(gi + 1) * 24] = 0
    outs = []
    for s in (1, 2):
        xg = x.clone()
        xg[live == 0] = (torch.randn(int((live == 0).sum()), H, generator=torch.Generator().manual_seed(s)) * 1e3).to(
            torch.bfloat16)
        outs.append(DP.fused_moe_block(xg, d, live, groups=4, routed="dense"))
    assert torch.equal(outs[0][live > 0].view(torch.int16), outs[1][live > 0].view(torch.int16))
    assert bool(torch.isfinite(outs[0].float()).all())


def test_decode_step_forced_acceptance():
    """decode_step(accept=): each request commits [d1 .. da, y_a] whatever the drafts' values (a clamped to its real
    drafts), advances by a + 1 processed tokens with state slot slots[a], and MTP pass 1 drafts from row a."""
    B, L = 8, 3
    verify = {0: [50, 51, 52], 1: [60, 61, 62]}  # no draft matches: exact acceptance would take 0 drafts
    eng, seen = _two_group_engine(verify)
    r0, r1 = _two_reqs(eng, [(96, 7, [11, 12]), (480, 8, [21])])
    out = eng.decode_step([[r0], [r1]], B=B, accept=[[2], [2]])  # group 1's request has 1 draft: clamped to 1
    assert out == [[[11, 12, 52]], [[21, 61]]]
    assert (r0.seq_len, r0.slot, r0.next_tok) == (99, r0.slots[2], 52)
    assert (r1.seq_len, r1.slot, r1.next_tok) == (482, r1.slots[1], 61)
    assert r0.tokens[-3:] == [7, 11, 12] and r1.tokens[-2:] == [8, 21]
    assert eng.stats["accepted"] == 3 and eng.stats["drafted"] == 3
    key, inp = seen[1]
    assert key == ("mtp_decode", 1) and inp["mtp.hrows"][:L].tolist() == [0, 1, 2]
    assert inp["positions"][:L].tolist() == [96, 97, 98]
    assert inp["mtp.ids"][:L].tolist() == [11, 12, 52]  # the committed tokens (not the verify's 50, 51)
    assert r0.drafts[0] == 30 + 2  # pass 1's output at row a = 2 (stub ids: 30 + row)
    # a = 0 forced over a matching draft
    eng2, _ = _two_group_engine({0: [11, 5, 5], 1: [21, 4, 4]})
    q0, q1 = _two_reqs(eng2, [(96, 7, [11, 12]), (480, 8, [21, 22])])
    out = eng2.decode_step([[q0], [q1]], B=B, accept=[[0], [0]])
    assert out == [[[11]], [[21]]] and q0.seq_len == 97 and q0.slot == q0.slots[0]


def test_decode_step_owns_the_mtp_pass2_block():
    """MTP pass 2 writes the MTP layer's KV at the new seq_len (old + a + 1, up to old + 2k - 1): at a block boundary
    that position starts a block the verify rows never touched. decode_step allocates it up front, so the write goes
    to the request's own block, not through a NULL table entry into the NULL block."""
    B = 8
    eng, seen = _two_group_engine({0: [11, 12, 52], 1: [21, 22, 62]})  # both drafts accepted: a = 2
    r0, r1 = _two_reqs(eng, [(125, 7, [11, 12]), (64, 8, [21, 22])])
    assert len(r0.blocks) == 4  # positions 0 .. 127
    eng.decode_step([[r0], [r1]], B=B)
    assert r0.seq_len == 128 and len(r0.blocks) >= 5  # pass 2 at position 128: block 4 is r0's own
    key, inp = seen[-1]
    assert key == ("mtp_decode", 1) and int(inp["positions"][0]) == 128
    assert eng.state.allocs[0].block_table(r0, 16384, 0)[4 // 2] != Q.NULL_BLOCK  # ks2: logical 4 -> shard 0, local 2


# ------------------------------------------------------------------------------------------ MTP protocol self-test
def _oracle_engine(n_req, period=13, reps=3, seed=5, miss=7):
    """A stub Engine whose model is a copy oracle: request b's token at position p is prompt_b[p % period]
    (`DP.copy_prompt`). The real Engine.decode_step runs on it; the stubbed forwards answer from the oracle and give a
    deterministic garbage id whenever a row's input disagrees with the oracle history (a wrong commit, position, KV row
    or hidden row then shows up in the tokens): verify row (p, t) -> oracle(p + 1) iff t == oracle(p); MTP row (p, t,
    hidden) -> oracle(p + 2) iff t == oracle(p + 1) and the hidden row is the one at p (verify `h` = positions, MTP `mh`
    = positions + 1), but a wrong draft whenever (p + 2) % miss == 3 (the exact arm then rejects some drafts)."""
    eng, _ = _two_group_engine({0: [0, 0, 0], 1: [0, 0, 0]})
    eng.ecfg.__dict__.update(prefill_buckets=(512,), context_buckets=(16384,))
    prompts = [DP.copy_prompt(period, reps, seed + b, lo=100, hi=200) for b in range(n_req)]

    def orc(b, p):
        return prompts[b][p % period]

    def garbage(p, t):
        return 900 + (7 * p + t) % 50

    last = {}

    def new_request(group=0, rid=None, prefix=None):
        return eng.state.allocs[group].new_request()

    def release(r):
        eng._live.remove(r)
        eng.state.allocs[r.group].release(r)

    def prefill_step(items, follow=None, T=None, C=None, **kw):
        for g, (r, chunk) in enumerate(items):
            b = sum(1 for x in eng._live if x.group == g)
            eng._live.append(r)
            al = eng.state.allocs[g]
            al.ensure_blocks(r, r.seq_len + len(chunk))
            al.advance(r, list(chunk))
            p = r.seq_len
            r._b = b
            r.next_tok = orc(b, p)
            r.drafts = [orc(b, p + i) + (1 if (p + i) % miss == 3 else 0) for i in (1, 2)]
        return None, None

    def run_regions(key, inputs, keep=False, hold=()):
        last[key[0]] = inputs
        pos = inputs["positions"]
        if key[0] == "decode":
            return {"h": pos.clone()}
        return {"mh": pos.clone() + 1}

    def finish(env, name, **k):
        rows = k["rows"]
        own = torch.zeros(rows, dtype=torch.int32)
        if name == "next_ids":
            inp = last["decode"]
            L = rows // k["B"]
            for i in range(rows):
                b, p, t = i // L, int(inp["positions"][i]), int(inp["ids"][i])
                if b < n_req:
                    own[i] = orc(b, p + 1) if t == orc(b, p) else garbage(p, t)
        else:
            inp = last["mtp_decode"]
            R = rows // k["B"]  # rows per request: L (pass 1) or 1 (pass 2)
            h = inp["mtp.hsrc"].index_select(0, inp["mtp.hrows"])
            for i in range(rows):
                b, p, t = i // R, int(inp["positions"][i]), int(inp["mtp.ids"][i])
                if b < n_req:
                    ok = t == orc(b, p + 1) and int(h[i]) == p
                    own[i] = (orc(b, p + 2) + (1 if (p + 2) % miss == 3 else 0)) if ok else garbage(p, t)
        return own.repeat(2)  # both groups run identical requests

    def mtp_inputs(rows, R, C, hsrc):
        n = len(rows)
        pos = [p for _, p, _, _ in rows] + [0] * (R - n)
        return {"mtp.ids": torch.tensor([t for _, _, t, _ in rows] + [0] * (R - n)),
                "positions": torch.tensor(pos), "mtp.hrows": torch.tensor([h for *_, h in rows] + [0] * (R - n)),
                "mtp.hsrc": hsrc}

    eng._live = []
    eng.new_request, eng.release, eng.prefill_step = new_request, release, prefill_step
    eng.run_regions, eng._finish, eng._mtp_decode_inputs = run_regions, finish, mtp_inputs
    def decode_inputs(rows, B, L, C, samp=None):
        pad = [0] * ((B - len(rows)) * L)
        return {"ids": torch.tensor([t for _, ts in rows for t in ts] + pad),
                "positions": torch.tensor([r.seq_len + j for r, ts in rows for j in range(len(ts))] + pad)}

    eng._decode_inputs = decode_inputs
    eng._moe_live = lambda live, n, phase: None
    return eng


@pytest.mark.parametrize("n_req", [1, 2])
def test_mtp_self_test_passes_on_the_engine_protocol(n_req):
    eng = _oracle_engine(n_req)
    rep = DP.mtp_self_test(eng, n_tokens=20, n_req=n_req, period=13, reps=3, seed=5, log=lambda m: None)
    assert rep["passed"] and rep["problems"] == []
    assert set(rep["arms"]) == set(DP.MTP_TEST_ARMS)
    assert rep["arms"]["zero"]["steps"] >= 20 > rep["arms"]["exact"]["steps"]  # zero: one token per step
    assert 1.5 < rep["exact_al"] < 3.0  # the oracle's MTP misses every 7th position: some drafts rejected
    assert rep["arms"]["zero"]["d1_rate"] >= rep["arms"]["exact"]["d1_rate"] - 0.25
    assert eng._live == []  # every arm's requests released


def test_mtp_self_test_catches_a_wrong_forced_commit():
    """A decode step that commits one draft more than it was told (a forced-acceptance bug) commits the oracle's
    wrong drafts: the zero arm's tokens leave the exact arm's and the self-test raises."""
    eng = _oracle_engine(1)
    real = eng.decode_step

    def buggy(batches, B=None, accept=None, **kw):
        if accept is not None:
            accept = [[a + 1 for a in ag] for ag in accept]
        return real(batches, B=B, accept=accept, **kw)

    with pytest.raises(RuntimeError, match="MTP protocol self-test failed") as ei:
        DP.mtp_self_test(eng, n_tokens=20, n_req=1, period=13, reps=3, seed=5, step=buggy, log=lambda m: None)
    rep = ei.value.self_test_report
    assert not rep["passed"] and any(p.startswith("zero:") for p in rep["problems"])


def test_mtp_pass1_tokens_unchanged_under_exact_acceptance():
    """efbbdd8 pairs MTP pass 1's row at old + jj with the committed token c[jj] (y_jj before it). Under exact
    acceptance c = y[:a + 1], so every row's token is still the verify's y_jj: the MTP inputs (hence drafts and the
    next verify's rows) are bitwise those of the old rule; only forced acceptance differs."""
    eng = _oracle_engine(2)
    real_fin, real_mi = eng._finish, eng._mtp_decode_inputs
    ys, rows_seen = [], []

    def fin(env, name, **k):
        out = real_fin(env, name, **k)
        if name == "next_ids":
            ys.append(out[:k["rows"]].tolist())  # the own group's verify ids
        return out

    def mi(rows, R, C, hsrc):
        if R == 8 * 3:  # MTP pass 1 (B x L rows; pass 2 has one row per request)
            rows_seen.append((len(ys), list(rows)))
        return real_mi(rows, R, C, hsrc)

    eng._finish, eng._mtp_decode_inputs = fin, mi
    rep = DP.mtp_self_test(eng, n_tokens=20, n_req=2, period=13, reps=3, seed=5, log=lambda m: None)
    exact_steps = rep["arms"]["exact"]["steps"]
    checked = 0
    for n_ys, rows in rows_seen[:exact_steps]:  # the exact arm (accept=None) runs first: its pass-1 calls
        y = ys[n_ys - 1]
        for _, _, tok, h in rows:
            assert tok == y[h], (n_ys, h, tok, y[h])
            checked += 1
    assert checked == exact_steps * 2 * 3 and rep["exact_al"] > 1.5  # drafts were accepted (c had length > 1)


def test_copy_prompt_word_pool():
    p = DP.copy_prompt(61, 7, 56, head=20, pool=DP.COPY_WORDS)
    per = p[:61]
    assert len(p) == 61 * 7 + 20 and len(set(per)) == 61 and set(p) <= set(DP.COPY_WORDS)
    assert p == per * 7 + per[:20] and DP.copy_prompt(61, 7, 57, head=20, pool=DP.COPY_WORDS)[:61] != per


@pytest.mark.parametrize("tie", [True, False])
def test_mtp_self_test_grades_differences_by_oracle_margin(tie):
    """A flipped token in group 1's exact trajectory (its first emitted token, trajectory index 1) differs from group
    0's and from every other arm of group 1: below the clear margin these are near-ties (reported apart, the test
    passes), at or above it protocol failures."""
    eng = _oracle_engine(1)
    real = eng.decode_step
    calls = []

    def flip(batches, B=None, accept=None, **kw):
        out = real(batches, B=B, accept=accept, **kw)
        calls.append(1)
        if len(calls) == 1:  # the exact arm's first step: group 1's first emitted token
            out[1][0] = [out[1][0][0] + 1000] + out[1][0][1:]
        return out

    seen = {}

    def margins(eng_, prompts, trajs, T, C):
        seen.update(T=T, n=len(trajs[0][0]), plen=len(prompts[0]))
        m = 0.5 if tie else 2.0
        return [[[(m if j == 1 else 9.0, t) for j, t in enumerate(tr)] for tr in tg] for tg in trajs]

    kw = dict(n_tokens=20, n_req=1, period=13, reps=3, seed=5, step=flip, log=lambda m: None, margins=margins)
    if tie:
        rep = DP.mtp_self_test(eng, **kw)
        assert rep["passed"] and rep["margin_graded"] and rep["n_near_ties"] == 4
        assert {t["what"].split(":")[0] for t in rep["near_ties"]} == set(DP.MTP_TEST_ARMS)
        assert all(t["token"] == 1 and t["margin"] == 0.5 for t in rep["near_ties"])
        assert rep["oracle"]["low_margin_positions"] == "2/42" and rep["oracle"]["strong_misses"] == 0
    else:
        with pytest.raises(RuntimeError, match="oracle margin 2.00") as ei:
            DP.mtp_self_test(eng, **kw)
        rep = ei.value.self_test_report
        assert len(rep["problems"]) == 4 and rep["n_near_ties"] == 0
    assert seen == dict(T=512, n=21, plen=13 * 3 + 13)
    assert eng._live == []


def test_mtp_self_test_without_an_oracle_fails_every_difference():
    eng = _oracle_engine(1)
    real = eng.decode_step

    def flip(batches, B=None, accept=None, **kw):
        out = real(batches, B=B, accept=accept, **kw)
        if accept is None:
            out[1][0] = [out[1][0][0] + 1000] + out[1][0][1:]
        return out

    with pytest.raises(RuntimeError, match="group 1 request 0 vs group 0 first differs at token 1"):
        DP.mtp_self_test(eng, n_tokens=20, n_req=1, period=13, reps=3, seed=5, step=flip, log=lambda m: None)


def test_oracle_margins_rows_and_top2():
    """oracle_margins on a stub engine (one group, tp 1): the teacher-forced chunk is prompt + trajectory[:-1], and
    position j's margin and top-1 come from chunk row len(prompt) - 1 + j (the stub's logits there: 3.0 at the
    row's token + 1, 1.0 at token + 2)."""
    V = 64
    rel = []

    def prefill_step(items, T=None, C=None, hold=()):
        (r, chunk), = items
        assert hold == ("h",) and len(chunk) <= T
        t = torch.zeros(T, V)
        for i, x in enumerate(chunk):
            t[i, (x + 1) % V], t[i, (x + 2) % V] = 3.0, 1.0
        eng.last_env = {"h": t}

    def dbg(t, wf, wh, idx, eps, hc):
        assert idx.numel() == DP.ORACLE_ROWS
        return t.index_select(0, idx)

    eng = SimpleNamespace(n_groups=1, ecfg=SimpleNamespace(tp=1), hidden="h", dev="cpu", _dbg=dbg, last_env=None,
                          static_env={"w.final_hc": None, "w.head": None},
                          cfg=SimpleNamespace(rms_norm_eps=1e-6, hc_count=4), prefill_step=prefill_step,
                          new_request=lambda group=0: SimpleNamespace(group=group), release=rel.append)
    prompts = [[5, 6, 7], [9, 10]]
    trajs = [[[20, 21, 22, 23], [30, 31, 32, 33]]]
    M = DP.oracle_margins(eng, prompts, trajs, 16, 64)
    assert [[t for _, t in row] for row in M[0]] == [[8, 21, 22, 23], [11, 31, 32, 33]]
    assert all(m == 2.0 for row in M[0] for m, _ in row)
    assert len(rel) == 2 and eng.last_env is None


def test_bench_front_ab_summary_and_region_drop():
    """--front-ab: nki minus fused per step, per forward and per verify block region (B8 and B10 pairs); the engine's
    decode-like stage lists / regions / templates / release schedules are dropped, the prefill's kept."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    def entry(wall, fwd, regs):
        return dict(wall_ms_med=wall, busy_ms_med=wall - 5, forwards=[dict(phase=p, device_ms_med=v) for p, v in fwd],
                    regions=[dict(forward="decode", device_ms_med=v) for v in regs] +
                    [dict(forward="mtp_decode", device_ms_med=1.0)])

    t = {"131072": entry(70.0, [("decode", 50.0), ("mtp_decode", 4.0), ("mtp_decode", 3.0)], [4.0] * 12),
         "131072.nki": entry(77.0, [("decode", 55.6), ("mtp_decode", 4.5), ("mtp_decode", 3.3)], [4.47] * 12),
         "131072.b10": entry(80.0, [("decode", 60.0), ("mtp_decode", 5.0), ("mtp_decode", 3.5)], [5.0] * 12)}
    ab = BD.front_ab(t)
    assert set(ab) == {"131072"}  # no B10 nki pair
    e = ab["131072"]
    assert e["wall_ms"] == 7.0 and e["rows_verify"] == 24 and e["rows_pass2"] == 8
    assert [f["saving_ms"] for f in e["forwards"]] == [5.6, 0.5, 0.3]
    assert e["verify_region_saving_ms_med"] == pytest.approx(0.47)
    eng = SimpleNamespace(_stages={}, _region_cache={}, _release={}, _templates={})
    for key in (("decode", 3), ("mtp_decode", 1), (prog.CHAIN_PHASE, 3), ("prefill", 1)):
        eng._stages[key] = 1
        eng._region_cache[("block", key)] = eng._release[("block", key)] = eng._templates[("block", key)] = 1
    eng._region_cache[("block", ("decode", 3), ("x",))] = 1
    BD._drop_decode_regions(eng)
    assert list(eng._stages) == [("prefill", 1)]
    assert all(list(c) == [("block", ("prefill", 1))] for c in (eng._region_cache, eng._release, eng._templates))


def test_bench_job2_arm_keys(tmp_path):
    """Job 2's timing keys ("<C>.<arm>": the device chain's block / step arms, B10) are analyzed like the host step,
    priced against their own predictions, compared with the host step at the same bucket; a failed chain suite and a
    raised timing arm are flagged (not kill lines: they are job 2's experiments)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    def rank_row(r):
        d = _fake_rank(r, wall=60.0)
        for key, wall in (("131072.step", 50.0), ("131072.b10", 70.0), ("op131072.b10", 75.0)):
            x = _fake_rank(r, wall=wall)
            d["timing"][key] = x["timing"]["131072"]
            d["profiles"][key] = x["profiles"]["131072"]
        return d

    for r in range(32):
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(rank_row(r)))
    ok_g = dict(decode=dict(strong_misses=0, clear_agreement=0.99))
    suites = dict(oracle=dict(decode=ok_g["decode"], prefill={}, per_group=[ok_g] * 8, groups_differ_positions=0,
                              groups_differ_strong=0),
                  dd=dict(equal=True, diffs={}), al=dict(sampled=dict(al=2.0), greedy=dict(al=2.0)),
                  mtp_self_test=dict(passed=True),
                  chain=dict(arms={"step": dict(passed=True, mtp_self_test=dict(passed=True),
                                                **{"al.greedy": dict(equal=True)}),
                                   "block": dict(passed=False, mtp_self_test=dict(passed=True),
                                                 **{"al.sampled": dict(equal=False)})}),
                  timing_arm_errors={"65536.block": dict(error="RuntimeError: decode chain: device acceptance")})
    (tmp_path / "pd_suites.json").write_text(json.dumps(suites))
    S = BD.summarize(tmp_path, 0, SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent"))
    assert not S["kills"], S["kills"]
    t = S["timing"]
    assert (t["131072"]["arm"], t["131072.step"]["arm"], t["131072.b10"]["arm"]) == ("host", "step", "b10")
    assert (t["131072.step"]["price_ms"], t["131072.b10"]["price_ms"]) == (53.7, 62.0)
    assert t["131072.b10"]["tok_s_chip"] == pytest.approx(10 * 2.0 / 70.0 * 1e3)
    assert t["131072.step"]["ratio_vs_price"] == pytest.approx(50.0 / 53.7)
    # --op-b10: the B10 step at op granularity, attributed to the sim's terms like the B8 op pass
    ob = t["op131072.b10"]
    assert (ob["arm"], ob["batch"], ob["bucket"]) == ("b10", 10, 131072) and "terms_ms" in ob
    assert "ratio_vs_price" not in ob and ob["tok_s_chip"] == pytest.approx(10 * 2.0 / 75.0 * 1e3)
    assert S["chain_vs_host"]["131072.step"]["ratio"] == pytest.approx(50.0 / 60.0)
    assert any(f.startswith("chain block failed") and "al.sampled" in f for f in S["flags"])
    assert not any(f.startswith("chain step") for f in S["flags"])
    assert any("timing arm 65536.block raised" in f for f in S["flags"])


def test_bench_p65_buckets_and_r1_control(tmp_path):
    """Plan 65 stage 2's keys ("<C>.b<n>" host step, "<C>.b<n>.<arm>" chain, "<C>.r1[.<arm>]" the r1 control at B8):
    batch from the key, the chain arm, no B8 price on B12 / B16 (graded in summary p65); p65's table gives each step
    over the B8 step of the same context and path (a cliff above 1.5 flagged), r1 vs v2 at B8, the frozen 131k chain
    predictions and plan 65's kill line (B16 > 1.5 x B8)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    walls = {"131072": 70.0, "131072.block": 60.0, "131072.b12": 74.0, "131072.b12.block": 66.0,
             "131072.b16": 112.0, "131072.b16.block": 93.0, "131072.r1": 71.5, "131072.r1.block": 61.0,
             "65536": 68.0, "65536.b16": 75.0}

    def rank_row(r):
        d = _fake_rank(r, wall=walls["131072"])
        for key, wall in walls.items():
            x = _fake_rank(r, wall=wall)
            d["timing"][key] = x["timing"]["131072"]
            d["profiles"][key] = x["profiles"]["131072"]
        d["b16.block_warmup_s"] = 120.0
        return d

    for r in range(32):
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(rank_row(r)))
    ok_g = dict(decode=dict(strong_misses=0, clear_agreement=0.99))
    suites = dict(oracle=dict(decode=ok_g["decode"], prefill={}, per_group=[ok_g] * 8, groups_differ_positions=0,
                              groups_differ_strong=0),
                  dd=dict(equal=True, diffs={}), al=dict(sampled=dict(al=2.0), greedy=dict(al=2.0)),
                  mtp_self_test=dict(passed=True))
    (tmp_path / "pd_suites.json").write_text(json.dumps(suites))
    a = SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent", decode_b=(12, 16), r1_control=True,
                        moe_v2=True)
    S = BD.summarize(tmp_path, 0, a)
    t = S["timing"]
    assert (t["131072.b16.block"]["batch"], t["131072.b16.block"]["chain"], t["131072.b16"]["chain"]) == (16, "block",
                                                                                                          None)
    assert t["131072.b12"]["price_ms"] is None and t["131072.r1.block"]["price_ms"] == 53.7
    assert t["131072.r1"]["price_ms"] == 59.6 and t["131072.r1"]["batch"] == 8
    assert t["131072.b16.block"]["tok_s_chip"] == pytest.approx(16 * 2.0 / 93.0 * 1e3)
    assert S["experiment_warmups"]["b16.block_warmup_s"] == 120.0
    p = S["p65"]
    rows = {r_["key"]: r_ for r_ in p["rows"]}
    assert rows["131072.b12.block"]["vs_b8"] == pytest.approx(66.0 / 60.0)
    assert rows["131072.b16"]["vs_b8"] == pytest.approx(112.0 / 70.0)
    assert rows["131072.b16"]["per_extra_seq_ms"] == pytest.approx((112.0 - 70.0) / 8)
    assert rows["65536.b16"]["vs_b8"] == pytest.approx(75.0 / 68.0)
    assert rows["131072"]["v2_minus_r1_ms"] == pytest.approx(-1.5) and rows["131072"]["r1_wall_ms"] == 71.5
    assert rows["131072.block"]["v2_minus_r1_ms"] == pytest.approx(-1.0)
    assert rows["131072.b12.block"]["pred_ms"] == 66.5 and rows["131072.b12.block"]["in_range"]
    assert rows["131072.b16.block"]["in_range"] is False and rows["131072.block"]["pred_range"] == [60.0, 63.0]
    assert "pred_ms" not in rows["131072.b16"]  # host step: no frozen prediction
    assert p["kill"]["hit"] and p["kill"]["ratio"] == pytest.approx(93.0 / 60.0)
    assert any(f.startswith("p65 kill line") for f in S["flags"])
    assert any("131072.b16 = 1.60 x the B8 step" in f for f in S["flags"])
    assert any("131072.b16.block = 1.55 x" in f for f in S["flags"])
    assert not any("b12" in f for f in S["flags"]) and not S["kills"], S["kills"]


def _numerics_stub(leak: bool):
    """A copy-model stub engine for numerics_probe (2 groups, tp 1, k 2): logits of a prefix = 5.0 at the induction
    copy of its last token (0 when none) + 2.0 at a distractor; the prefill (oracle) and the decode rows compute the
    same function, so every decode logit equals the oracle's. leak: every rejected verify row whose token is a probe
    garbage id lowers the request's later top logits by 0.25 (a rollback leaking a rejected row's state)."""
    V, k = 2048, 2
    L = k + 1

    def logits(prefix):
        x = torch.zeros(V)
        t = prefix[-1]
        prev = [j for j in range(len(prefix) - 1) if prefix[j] == t]
        x[prefix[prev[-1] + 1] if prev else 0] += 5.0
        x[(t * 7) % V] += 2.0
        return x

    def new_request(group=0):
        return SimpleNamespace(group=group, toks=[], next_tok=None, drafts=[], leak=0.0)

    def prefill_step(items, T=None, C=None, hold=()):
        for g, it in enumerate(items):
            if it is None:
                continue
            r, chunk = it
            r.toks = list(chunk)
            r.next_tok = int(logits(r.toks).argmax())
            r.drafts = [int(logits(r.toks + [r.next_tok]).argmax())] * k
            if g == eng.own and hold:
                eng.last_env = {"h": torch.stack([logits(chunk[:i + 1]) for i in range(len(chunk))])}

    def decode_step(batches, B=None, C=None, accept=None, trace=False):
        out, lg = [], torch.zeros(B * L, V)
        for g, reqs in enumerate(batches):
            og = []
            for b, r in enumerate(reqs):
                rows = [r.next_tok] + list(r.drafts)
                ls = [logits(r.toks + rows[:j + 1]) for j in range(L)]
                ls = [x - torch.nn.functional.one_hot(x.argmax(), V) * r.leak for x in ls]
                y = [int(x.argmax()) for x in ls]
                f = None if accept is None else accept[g][b]
                if f is None:
                    a = 0
                    while a < k and r.drafts[a] == y[a]:
                        a += 1
                else:
                    a = min(int(f), k)
                if g == eng.own:
                    for j in range(L):
                        lg[b * L + j] = ls[j]
                if leak:
                    r.leak += 0.25 * sum(t >= DP.PROBE_GARBAGE for t in rows[a + 1:])
                r.toks += rows[:a + 1]
                og.append(list(r.drafts[:a]) + [y[a]])
                r.next_tok = y[a]
                r.drafts = [y[a]] * k
            out.append(og)
        return (out, {"logits_local": lg}) if trace else out

    eng = SimpleNamespace(n_groups=2, own=0, hidden="h", dev="cpu", last_env=None, new_request=new_request,
                          release=lambda r: None, prefill_step=prefill_step, decode_step=decode_step,
                          ecfg=SimpleNamespace(tp=1, mtp_k=k, decode_buckets=(8,), prefill_buckets=(512,),
                                               context_buckets=(16384,)),
                          _dbg=lambda t, wf, wh, idx, eps, hc: t.index_select(0, idx),
                          static_env={"w.final_hc": None, "w.head": None},
                          cfg=SimpleNamespace(rms_norm_eps=1e-6, hc_count=4))
    return eng


def test_probe_sequences_continue_the_copy_prompt():
    prompts, refs = DP.probe_sequences(2, 13, 3, 5, 4, 30)
    for i in range(2):
        assert prompts[i] == DP.copy_prompt(13, 3, 5 + i, head=4, pool=DP.COPY_WORDS)
        per = prompts[i][:13]
        assert refs[i] == [per[(4 + j) % 13] for j in range(30)]


@pytest.mark.parametrize("leak", [False, True])
def test_numerics_probe_teacher_forced_against_the_oracle(leak):
    """numerics_probe on the copy stub: every run is teacher-forced along the copy continuation, each position 1..n
    predicted once per request and compared with the oracle row of the same position. Without a leak every decode
    logit equals the oracle's (dmax 0 in every comp / mode, cross comparisons 0); "all" commits 3 tokens per step and
    the rejection modes 1. With the leak only "rej" (garbage in its rejected rows) moves off the oracle, growing along
    the trajectory, and rej - rej_good shows it."""
    n = 9
    comps = ("solo",) + DP.NUMERICS_COMPS
    rep = DP.numerics_probe(_numerics_stub(leak), n_tokens=n, n_req=2, period=13, reps=3, seed=5, head=4,
                            comps=comps, log=lambda m: None)
    vo = rep["vs_oracle"]
    assert set(vo) == {f"{c}/{m}" for c in comps for m in DP.NUMERICS_MODES} and rep["errors"] == {}
    for key, v in vo.items():
        assert v["dmax"]["n"] == n * 2, key  # n positions x 2 requests (one process: group 0 observed)
        assert v["y0_ok"] and v["copy_top1"]["oracle"] == f"{v['dmax']['n']}/{v['dmax']['n']}"
    assert all(a == [[2, 2], [2, 2]] for a in rep["accept"]["mirror/all"])
    assert all(a == [[0, 0], [0, 0]] for a in rep["accept"]["mirror/rej"])
    assert rep["accept"]["solo/all"][0] == [[2, 2], []]
    assert vo["mirror/all"]["steps"] == 3 and vo["mirror/rej_good"]["steps"] == n
    assert vo["mirror/all"]["dmarg_by_row"][2] is not None and vo["mirror/rej"]["dmarg_by_row"][1] is None
    assert sorted(p[1] for p in rep["preds_g0"]["full/exact"] if p[0] == 0) == list(range(1, n + 1))
    if not leak:
        assert all(v["dmax"]["max"] == 0 for v in vo.values())
        assert all(v["dmargin"]["max"] == 0 for v in rep["cross_mode"].values())
        assert all(v["dmargin"]["max"] == 0 for v in rep["cross_group"].values())
    else:
        for c in comps:
            assert vo[f"{c}/rej"]["dmax"]["max"] > 0
            for m in ("exact", "all", "rej_good"):
                assert vo[f"{c}/{m}"]["dmax"]["max"] == 0, (c, m)
            t = vo[f"{c}/rej"]["dmarg_by_third"]
            assert t[0] < t[1] < t[2], t
            assert rep["cross_mode"][f"{c}/rej-rej_good"]["dlogit_top"]["max"] > 0


def test_numerics_summary_cross_group_and_mode():
    """numerics_summary's cross comparisons on two groups' runs: group 1's top logits 0.5 above group 0's at one id
    (dlogit_top 0.5, its margin 0.5 wider), the oracle tops alike."""
    def pred(i, shift):
        st = dict(dmax=0.0, dmarg=0.0, om=3.0, dm=3.0, agree=True, ocopy=3.0, dcopy=3.0,
                  otop=[[5, 6], [4.0, 1.0]], dtop=[[5, 6], [4.0 + shift, 1.0]])
        return (0, i, 0, i - 1, False, 1, st)

    def run(shift):
        return dict(preds=[pred(i, shift) for i in (1, 2, 3)], accept=[], y0_ok=True, steps=3)

    res = {"mirror": {"rej": {0: run(0.0), 1: run(0.5)}, "rej_good": {0: run(0.0), 1: run(0.0)}}}
    S = DP.numerics_summary(res, {0: [[[[5, 6], [4.0, 1.0]]] * 4], 1: [[[[5, 6], [4.5, 1.0]]] * 4]}, 2, 3)
    assert S["cross_group"]["mirror/rej"]["dlogit_top"]["max"] == 0.5
    assert S["cross_group"]["mirror/rej_good"]["dmargin"]["max"] == 0.0
    cm = S["cross_mode"]["mirror/rej-rej_good"]["dmargin"]
    assert cm["n"] == 6 and cm["max"] == 0.5  # group 0's three pairs equal, group 1's 0.5 apart
    assert S["oracle_cross_group"]["dlogit_top"]["max"] == 0.5
    assert S["vs_oracle"]["mirror/rej"]["dmarg_by_third"] == [0.0, 0.0, 0.0]


def test_concentrated_routing_report():
    """fused_self_test's report-only case on a stub kernel run: rows are copies of 4 sources; an exact kernel (the
    emulation's values) is on the emulation with bitwise-equal copies; one perturbed copy shows as not bitwise and in
    the spread, one zeroed row (a dropped pair) as off the emulation."""
    H, T = 256, 32
    MF = SimpleNamespace(routed_emulation=lambda x, tw, tid, wpc, es, mode: x.float() * 2)
    gate = torch.zeros(16, H)

    def make_run(bad):
        def run(fn, x, live, g):
            y = (x.float() * 2).bfloat16()
            if bad:
                y[5] = (y[5].float() * 1.01).bfloat16()
                y[6] = 0
            ids = torch.zeros(T, 10, dtype=torch.int32)
            return y, ids, ids, torch.ones(T, 10), x
        return run

    ok = DP.concentrated_routing(T, None, make_run(False), "cpu", gate, dict(wpc=None, es=0), MF)
    assert ok["rows_off_emulation"] == 0 and ok["copies_not_bitwise"] == 0 and ok["copy_spread_max"] == 0
    assert ok["local_rows"] == T and ok["case"] == "concentrated_routing"
    bad = DP.concentrated_routing(T, None, make_run(True), "cpu", gate, dict(wpc=None, es=0), MF)
    assert bad["rows_off_emulation"] == 1 and bad["copies_not_bitwise"] == 2 and bad["copy_spread_max"] > 0.005


def test_numerics_probe_reports_a_raising_run_and_goes_on():
    eng = _numerics_stub(False)
    real = eng.decode_step

    def decode_step(batches, **kw):
        if kw.get("accept") and kw["accept"][0] and kw["accept"][0][-1] == 0:  # the rejection modes
            raise RuntimeError("boom")
        return real(batches, **kw)

    eng.decode_step = decode_step
    rep = DP.numerics_probe(eng, n_tokens=6, n_req=2, period=13, reps=3, seed=5, head=4, log=lambda m: None)
    assert set(rep["errors"]) == {f"{c}/{m}" for c in DP.NUMERICS_COMPS for m in ("rej", "rej_good")}
    assert rep["vs_oracle"]["mirror/rej"]["dmax"] == dict(n=0) and rep["accept"]["mirror/rej"] is None
    assert rep["vs_oracle"]["full/all"]["dmax"]["max"] == 0


def test_ncc_keeper_copies_failed_workdirs_and_deletes_nothing(tmp_path):
    """The bench's NccKeeper: a failed neuronx-cc workdir is copied (log, module, NKI kernels) and its first ERROR
    line reported; no workdir is deleted (j228: the backend reads a passed workdir's module.neff after its log says
    PASS, and the ranks share the workdirs); a rank without a destination does nothing."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    root = tmp_path / "nb"
    cc = root / "neuronx-cc"

    def wd(name, log, extra=()):
        d = cc / name
        d.mkdir(parents=True)
        (d / "log-neuron-cc.txt").write_text(log)
        (d / "module.mlir").write_bytes(b"mlir")
        for e in extra:
            (d / e).parent.mkdir(parents=True, exist_ok=True)
            (d / e).write_text("k")

    wd("ok", "2026 USER 9 [root]: Compiler status PASS\n2026 INFO 9 [root]: Subcommand returned with exitcode=0\n")
    wd("bad", "2026 ERROR 181 [ModuleForkPass]: Module 1 failed with error [INTERNAL_ERROR] [NCC_INLA001] boom\n"
              "2026 ERROR 96 [neuronxcc.driver.CommandDriverMain]: ****\n2026 INFO 94 [root]: Subcommand returned "
              "with exitcode=70\n", ("nki_x/k.colz", "compiler.txt"))
    wd("running", "2026 INFO 9 [root]: starting\n")
    job = root / "torch_neuronx" / "rank0" / "old"
    job.mkdir(parents=True)
    k = BD.NccKeeper(tmp_path / "keep", root=root)
    k.sweep()
    assert sorted(p.name for p in cc.iterdir()) == ["bad", "ok", "running"] and job.exists()
    assert sorted(p.name for p in (tmp_path / "keep").iterdir()) == ["bad"]
    for f in ("log-neuron-cc.txt", "module.mlir", "compiler.txt", "nki_x/k.colz"):
        assert (tmp_path / "keep" / "bad" / f).is_file(), f
    assert k.kept == [dict(hash="bad", errors=["Module 1 failed with error [INTERNAL_ERROR] [NCC_INLA001] boom"])]
    k.sweep()  # idempotent
    assert len(k.kept) == 1
    wd("bad2", "x exitcode=70\n")
    k.sweep()
    assert [x["hash"] for x in k.kept] == ["bad", "bad2"]
    k2 = BD.NccKeeper(None, root=root).start()  # a rank without a destination: no thread, keeps nothing
    k2.sweep()
    k2.stop()
    assert k2.kept == [] and not k2._thread.is_alive()
    assert sorted(p.name for p in cc.iterdir()) == ["bad", "bad2", "ok", "running"]


def test_bench_flags_a_kv_pool_other_than_the_served_profiles(tmp_path):
    """--num-blocks other than the served profile's is flagged in the summary (j233: the bench proved 24,000 blocks
    while the profile served 24,577, whose decode self-test failed); the profile's own pool is not."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    a = SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent")
    for override, flagged in ((None, False), (25345, True)):
        for r in range(32):
            d = _fake_rank(r)
            d.update(num_blocks=override or 24000, kv_pool_bytes=(override or 24000) * 479232,
                     profile_num_blocks=24000)
            if override:
                d["num_blocks_override"] = override
            (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(d))
        S = BD.summarize(tmp_path, 0, a)
        assert any("not the served profile's 24000" in f for f in S["flags"]) == flagged, S["flags"]
        assert S["kv_pool"]["num_blocks"] == (override or 24000)


def _pool_check_stand_in(*bad):
    """The decode attention kernel's stand-in for decode_pool_check on CPU: `_partial` over the gathered slots, as the
    host reference, except that each (pool, block, src) in bad reads block src's rows for block (a wrong-row read,
    as j233 / j236's device faults read wrong keys)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    W = (SH.K_SEL + 1) * Q.RATIO

    def attn(q, k, v, bt, gr, va):
        pk, pv = k, v
        for pool, blk, src in bad:
            if pool is k or pool is v:
                t = (pk if pool is k else pv).clone()
                t[blk] = pool[src]
                pk, pv = (t, pv) if pool is k else (pk, t)
        n = q.shape[0]
        return SH._partial(q, Q.gather_selected(pk, bt, gr).reshape(n, W, Q.HEAD_DIM),
                           Q.gather_selected(pv, bt, gr).reshape(n, W, Q.HEAD_DIM), va.reshape(n, W))

    return attn


def test_decode_pool_check_names_every_injected_bad_block():
    """Plan 56's ready-time whole-pool check (qsa_sharded.decode_pool_check) on CPU, the kernel replaced by a stand-in
    that reads block 77's keys for block 205 of L7's k pool and block 1's values for the last block of L3's v pool:
    the check names exactly those layers and blocks, and leaves every pool zero; without a fault it passes and reads
    every block 1 .. N-1 (5 rows of 64 blocks at 300 blocks)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    N, rows, n_local = 300, 24, 2048
    pools = {f"qsa_cache.L{i}": Q.new_cache(N, 1) for i in (3, 7, "mtp")}
    cpu = torch.device("cpu")
    logs = []
    rep = SH.decode_pool_check(cpu, pools, n_local, rows=rows, log=logs.append, attn_fn=_pool_check_stand_in())
    assert rep["ok"] and set(rep["layers"]) == set(pools) and rep["rows"] == rows, rep
    assert all(r["chunks"] == 5 and r["bad_chunks"] == [] == r["bad_blocks"] for r in rep["layers"].values())
    assert all(r["clean_max"] == [0.0, 0.0, 0.0] for r in rep["layers"].values())  # the stand-in is the reference
    assert "qsa decode pool check passed: 3 QSA layers x 300 blocks" in logs[-1]
    assert all(not bool(t.any()) for p in pools.values() for t in p.values())
    bad = _pool_check_stand_in((pools["qsa_cache.L7"]["k"], 205, 77), (pools["qsa_cache.L3"]["v"], N - 1, 1))
    with pytest.raises(RuntimeError, match="reads wrong keys / values in 2 of 3 QSA layers") as ei:
        SH.decode_pool_check(cpu, pools, n_local, rows=rows, log=logs.append, attn_fn=bad)
    r = ei.value.pool_check_report
    L = r["layers"]
    assert not r["ok"] and (L["qsa_cache.L3"]["bad_blocks"], L["qsa_cache.L7"]["bad_blocks"]) == ([N - 1], [205])
    assert (L["qsa_cache.L3"]["bad_chunks"], L["qsa_cache.L7"]["bad_chunks"]) == ([[257, 299]], [[193, 256]])
    assert L["qsa_cache.Lmtp"]["bad_blocks"] == [] and L["qsa_cache.Lmtp"]["clean_max"] == [0.0, 0.0, 0.0]
    assert "qsa_cache.L7: 1 bad 64-block chunks, blocks [205]" in str(ei.value)
    assert all(not bool(t.any()) for p in pools.values() for t in p.values())  # zero again on failure too


def test_engine_decode_pool_check_gating(monkeypatch):
    """Engine.decode_pool_check: None when EngineConfig.decode_pool_check is off (opt-in; off in PD_DECODE_8C);
    refuses while any KV block is held (it overwrites the pools); else every QSA layer's pools (MTP's included)
    go to qsa_sharded.decode_pool_check at the self-test's rows and the engine's n_local."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    e = _ecfg(decode_pool_check=True)
    assert e.sharded_decode_kernels and not _ecfg().decode_pool_check
    pools = {"qsa_cache.L3": "p3", "qsa_cache.Lmtp": "pm", "gdn_conv.L0": "g"}
    allocs = [Alloc(e, SimpleNamespace(eos_token_id=7, ngram_size=3), g) for g in range(2)]
    fake = SimpleNamespace(ecfg=_ecfg(decode_pool_check=False), state=SimpleNamespace(pools=pools, allocs=allocs),
                           dev="dev")
    fake.decode_test_rows = lambda: Engine.decode_test_rows(fake)
    assert Engine.decode_pool_check(fake) is None
    fake.ecfg = e
    seen = {}
    monkeypatch.setattr(SH, "decode_pool_check", lambda dev, p, n_local, **kw: seen.update(dev=dev, p=p, n=n_local,
                                                                                         **kw) or dict(ok=True))
    assert Engine.decode_pool_check(fake) == dict(ok=True)
    assert (seen["dev"], seen["p"], seen["rows"]) == ("dev", {"qsa_cache.L3": "p3", "qsa_cache.Lmtp": "pm"}, 24)
    assert seen["n"] == e.max_pos // (e.kv_shards * Q.RATIO)
    r = allocs[1].new_request(5)
    allocs[1].ensure_blocks(r, 100)
    with pytest.raises(RuntimeError, match="KV blocks held"):
        Engine.decode_pool_check(fake)


def test_bench_suites_not_asked_for_are_not_missing(tmp_path):
    """--suites none (the B16 port's device job: S1 self-tests + timing): a missing MTP self-test, S4 or D1 / D2 is no
    kill line; with every suite asked for, the missing ones are (kill lines 1 and 2)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    for r in range(32):
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(_fake_rank(r, wall=60.0)))
    (tmp_path / "pd_suites.json").write_text(json.dumps({"timing_arm_errors": {}}))
    S = BD.summarize(tmp_path, 0, SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent", suites=()))
    assert S["kills"] == [], S["kills"]
    assert not any("dropped" in f for f in S["flags"])
    # --big-after-s: a bucket the session build gave up on is a flag (every rank alike), not a kill
    for r in range(32):
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(dict(_fake_rank(r, wall=60.0),
                                                                   dropped_buckets=[262144])))
    S = BD.summarize(tmp_path, 0, SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent", suites=()))
    assert S["kills"] == [] and any("buckets [262144] dropped" in f for f in S["flags"]), S["flags"]
    S = BD.summarize(tmp_path, 0, SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent"))
    assert sorted(k["line"] for k in S["kills"]) == [1, 2]


def test_fork_chunks_distinct():
    """--distinct-forks: fork i of a snapshot depth is primed by its own 32 tokens (fork 0: the session's next 32, as
    without the flag), so a B16 batch holds 16 x 3 distinct verify rows per group; without it every fork is alike."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    for d in BD.DEPTHS.values():
        toks = list(range(d + 64))
        same = [tuple(BD.fork_chunk(toks, d, i, False)) for i in range(16)]
        assert len(set(same)) == 1 and same[0] == tuple(range(d, d + 32))
        dist = [tuple(BD.fork_chunk(toks, d, i, True)) for i in range(16)]
        assert dist[0] == same[0] and len(set(dist)) == 16 and all(len(c) == 32 for c in dist)
        assert all(c[-1] < d for c in dist[1:])  # earlier text of the session: no token past the snapshot


def test_decode_bucket_holds_live_requests():
    """The suites' host steps run at the smallest bucket that holds the live requests (j302: D1/D2 at 16 live
    requests per group ran at B8 and failed on every rank)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    assert [BD.decode_bucket((8, 16), n) for n in (1, 5, 8, 9, 16)] == [8, 8, 8, 16, 16]
    assert BD.decode_bucket((8,), 8) == 8
    with pytest.raises(ValueError):
        BD.decode_bucket((8,), 9)
