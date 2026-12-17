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
    assert src[4:N].tolist() == [0, 0] and src[N:2 * N].tolist() == [0] * N and src[2 * N + 1:3 * N].tolist() == [12] * 5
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
        _ecfg(decode_buckets=(8, 32))
    with pytest.raises(AssertionError, match="kv_sink"):
        EngineConfig(**dict(PROFILES["A"].engine_kwargs(), kv_sink=True))


def test_alloc_never_hands_out_null_or_sink():
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    a = Alloc(_ecfg(num_blocks=40), cfg)
    assert a.first_block == 2
    r = a.new_request()
    a.ensure_blocks(r, 38 * 2 * 32)  # every allocatable block of both shards
    assert sorted(b // 2 for b in r.blocks if b % 2 == 0) == list(range(2, 40))
    assert sorted(b // 2 for b in r.blocks if b % 2 == 1) == list(range(2, 40))
    assert len(r.slots) == 3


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
    suites = dict(oracle=dict(decode=dict(strong_misses=0, clear_agreement=0.99), prefill={}),
                  dd=dict(equal=True, diffs={}), al=dict(sampled=dict(al=2.1), greedy=dict(al=1.4)))
    (tmp_path / "pd_suites.json").write_text(json.dumps(suites))
    a = SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent")
    S = BD.summarize(tmp_path, 0, a)
    lines = sorted(k["line"] for k in S["kills"])
    assert lines == [5, 6], S["kills"]  # 95 ms > 1.5 x 59.6; greedy AL 1.4 < 1.5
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
    B, L = 8, 3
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
    assert r0.drafts[0] == 30 + 2  # pass 1's output at row a = 2 (stub ids: 30 + row)
    # a = 0 forced over a matching draft
    eng2, _ = _two_group_engine({0: [11, 5, 5], 1: [21, 4, 4]})
    q0, q1 = _two_reqs(eng2, [(96, 7, [11, 12]), (480, 8, [21, 22])])
    out = eng2.decode_step([[q0], [q1]], B=B, accept=[[0], [0]])
    assert out == [[[11]], [[21]]] and q0.seq_len == 97 and q0.slot == q0.slots[0]
