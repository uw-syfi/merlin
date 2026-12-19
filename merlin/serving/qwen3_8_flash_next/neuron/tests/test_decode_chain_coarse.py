"""CPU tests for the decode chain's launch path (neuron side):
  1. The 200M decode pool's chain granularity 'block12_fast0' next to 'block': region counts, template sharing,
     stage closure, split-DP head cut preservation, and B03-unique NKI instance tags per region (MoE v2/v2g,
     GDN G1, QSA front/back).
  2. DirectAOT composition across shared block templates (1 compile across 5 shared regions, 100% fast hits).
  3. Engine.warmup with a decode chain warming only the chain (not the host step's ('decode', L) +
     ('mtp_decode', 1) graphs, which a chain's steps never run).
  4. decode_lookahead.prepare steady-state device-tensor caching + input_digests compatibility.
  5. Engine._chain_launch's deferred inputs, background PLE embed, H2D reuse banks and deferred keep release, each
     against the same step with every input built up front (an instance `_decode_inputs` / `_decode_dynamic`: the
     eager path) or the PLE embedded on the main thread (an instance `_ple_inputs`), bit for bit.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import inspect
import json
import sys
import threading
import types
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as DLA  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig, block_stride  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
try:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G
except ImportError:
    V2G = None
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg_coarse")
    (d / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


def _weights(cfg):
    layers = {}
    for i in range(cfg.num_hidden_layers):
        lw = {"kind": "qsa" if cfg.is_attention(i) else "gdn"}
        if i in cfg.ple_layer_ids:
            lw["ple"] = {}
        layers[i] = lw
    return {"layers": layers, "mtp": {"kind": "qsa"}}


def _closure_val(fn, key: str):
    cv = dict(inspect.getclosurevars(fn).nonlocals)
    cv.update({k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not p.empty})
    if key in cv:
        return cv[key]
    for wrap in ("fn0", "compute"):
        if wrap in cv and callable(cv[wrap]):
            v = _closure_val(cv[wrap], key)
            if v is not None:
                return v
    return None


@pytest.mark.parametrize(
    "gran,want_regions,want_templates,want_middle_shared",
    [
        ("block", 20, 10, 11),
        ("block12_fast0", 12, 10, 3),
    ],
)
def test_coarse_decode_chain_regions_templates_and_b03_tags(cfg, gran, want_regions, want_templates, want_middle_shared):
    kw = PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs()
    ecfg = EngineConfig(**dict(kw, decode_chain=gran))
    w = _weights(cfg)
    L = ecfg.mtp_k + 1
    st = prog.build_chain_stages(ecfg, cfg, w, L)
    regs = prog.group_regions(st, gran, ("chain.out",))

    assert len(regs) == want_regions, (gran, len(regs), [r.name for r in regs])
    unique_sigs = {r.sig for r in regs}
    assert len(unique_sigs) == want_templates, (gran, len(unique_sigs))

    # Count how many target middle-block regions share the dominant template signature.
    sig_counts = {}
    for r in regs:
        sig_counts[r.sig] = sig_counts.get(r.sig, 0) + 1
    assert max(sig_counts.values()) == want_middle_shared, (gran, sig_counts)

    # Exact stage order & zero forward-in-time read hazards.
    assert [s.name for r in regs for s in r.stages] == [s.name for s in st]
    writes = {x for s in st for x in s.writes}
    produced = set()
    for r in regs:
        assert not (set(r.inputs) & (writes - produced)), (gran, r.name)
        produced.update(r.outputs)

    # Split-DP head cut preserved: lm_head and lm_head.ag are NEVER in the same region.
    for r in regs:
        names = {s.name for s in r.stages}
        for pre in ("", "mtp.next_ids.", "p2.mtp.next_ids.", "p3.mtp.next_ids."):
            assert not (f"{pre}lm_head" in names and f"{pre}lm_head.ag" in names), (gran, r.name, pre)

    # B03 uniqueness inside EVERY single region: MoE v2/v2g tags, GDN G1 tags, QSA front/back instance ids.
    stride = block_stride(gran)
    valid_g1 = set(GL.G1_TAGS) | set(GL.G1_COARSE_TAGS)
    for r in regs:
        moe_tags = [_closure_val(s.fn, "tag") for s in r.stages if s.kind == "moe_block"]
        assert len(moe_tags) == len(set(moe_tags)), (gran, r.name, moe_tags)
        assert all(t in MF.V2_ALL_TAGS and (V2G is None or t in V2G.ALL_TAGS) for t in moe_tags), (gran, moe_tags)

        gdn_tags = [_closure_val(s.fn, "g1t") for s in r.stages if s.kind == "gdn_decode"]
        assert len(gdn_tags) == len(set(gdn_tags)), (gran, r.name, gdn_tags)
        assert all(t in valid_g1 for t in gdn_tags), (gran, gdn_tags)

        qf_insts = [_closure_val(s.fn, "qi") for s in r.stages if s.kind == "qsa_decode_front"]
        qb_insts = [_closure_val(s.fn, "qi") for s in r.stages if s.kind == "qsa_decode_back"]
        assert len(qf_insts) == len(set(qf_insts)), (gran, r.name, qf_insts)
        assert len(qb_insts) == len(set(qb_insts)), (gran, r.name, qb_insts)
        assert all(0 <= q < max(1, stride // 4) for q in qf_insts + qb_insts), (gran, qf_insts, qb_insts)


def test_direct_aot_composes_with_shared_block_templates():
    """5 middle-block regions sharing one template under DirectAOT compile ONCE and hit 100% fast_hits on step 2+."""
    torch._dynamo.reset()
    compiles = [0]

    def mock_backend(gm, example_inputs):
        compiles[0] += 1
        return lambda *args: gm(*args)

    def make_region(idx: int) -> prog.Region:
        L0, L1 = f"L{idx}", f"L{idx + 4}"

        def s0(env, a=L0):
            env[f"{a}.h"] = env[f"{a}.in"] @ env[f"w.{a}.proj"]
            env[f"cache.{a}"]["k"].add_(0.01)

        def s1(env, a=L0, b=L1):
            env[f"{b}.out"] = env[f"{a}.h"] @ env[f"w.{b}.proj"] + env[f"cache.{a}"]["k"].mean()

        stages = [
            prog.Stage(f"{L0}.s0", "op0", s0, (f"{L0}.in", f"w.{L0}.proj", f"cache.{L0}"), (f"{L0}.h",), idx, "attn"),
            prog.Stage(f"{L1}.s1", "op1", s1, (f"{L0}.h", f"w.{L1}.proj", f"cache.{L0}"), (f"{L1}.out",), idx + 4, "mlp"),
        ]
        regs = prog.group_regions(stages, "step", (f"{L1}.out",))
        return regs[0]

    raw_regs = [make_region(7 + 8 * k) for k in range(5)]
    assert len({r.sig for r in raw_regs}) == 1  # all 5 share ONE template signature

    static_env = {}
    for k in range(5):
        i0, i1 = 7 + 8 * k, 11 + 8 * k
        static_env[f"w.L{i0}.proj"] = torch.randn(16, 16) * 0.1
        static_env[f"w.L{i1}.proj"] = torch.randn(16, 16) * 0.1
        static_env[f"cache.L{i0}"] = {"k": torch.zeros(4, 16)}

    templates = {}
    compile_fn = lambda f: prog.DirectAOT(f, mock_backend)
    compiled = [
        prog.compile_region(r, compile_fn=compile_fn, templates=templates, static_names=frozenset(static_env))
        for r in raw_regs
    ]
    assert len(templates) == 1

    # Step 1 (warmup): region 0 compiles once; regions 1..4 hit template_hits.
    for step in range(4):
        x = torch.randn(8, 16)
        for k, r in enumerate(compiled):
            i0, i1 = 7 + 8 * k, 11 + 8 * k
            env = dict(static_env)
            env[f"L{i0}.in"] = x
            out = r.fn(*[env[n] for n in r.inputs])[0]
            ref = (x @ static_env[f"w.L{i0}.proj"]) @ static_env[f"w.L{i1}.proj"] + static_env[f"cache.L{i0}"]["k"].mean()
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    st = prog.direct_aot_stats(compiled)
    assert st["templates"] == 1 and st["regions"] == 5
    assert st["compiles"] == 1 and st["dynamo_calls"] == 1 and st["fallbacks"] == 0
    assert st["fast_hits"] == 3 * 5  # steps 1..3 across all 5 regions = 15/15 fast hits
    assert st["template_hits"] == 4  # step 0 regions 1..4


def test_warmup_with_a_chain_warms_only_the_chain(monkeypatch):
    """Engine.warmup with decode_chain set compiles ONLY (decode_chain, L): the host step's ('decode', L) and
    ('mtp_decode', 1) NEFFs, which a chain's steps never run, are not warmed; without a chain they are."""

    def run_warmup(decode_chain):
        eng = Engine.__new__(Engine)
        eng.rank = 0
        eng.n_groups = 8
        eng.window = 0
        eng.hidden = "L47.out"
        eng.mtp_hidden = "Lmtp.out"
        eng.forwards = []
        eng.log = lambda *a: None
        eng.ecfg = SimpleNamespace(mtp=True, mtp_k=3, decode_chain=decode_chain, decode_buckets=(16,), pd_mtp=False)
        called = []
        eng.run_regions = lambda key, inp: (called.append(key), {
            "next_ids": torch.zeros(1), "L47.out": torch.zeros(1),
            "mtp.next_ids": torch.zeros(1), "Lmtp.out": torch.zeros(1),
            "chain.out": torch.zeros(1),
        })[1]
        eng._decode_inputs = lambda *a, **k: {}
        eng._mtp_decode_inputs = lambda *a, **k: {}
        eng._chain_inputs = lambda *a, **k: {}
        eng._moe_live = lambda *a, **k: torch.ones(1)
        from merlin.serving.qwen3_8_flash_next.neuron.engine import launch as L_mod
        monkeypatch.setattr(L_mod, "precompile_scope", contextlib.nullcontext)
        eng.warmup([("decode", 16, 131072)], log=lambda *a: None, compile_only=True)
        return called

    assert run_warmup("block12_fast0") == [(prog.CHAIN_PHASE, 4)]
    assert run_warmup("block") == [(prog.CHAIN_PHASE, 4)]
    assert run_warmup(None) == [("decode", 4), ("mtp_decode", 1), ("mtp_decode", 1), ("mtp_decode", 1)]


def test_decode_lookahead_prepare_cache_and_input_digests():
    """Steady-state prepare() reuses device static tensors (0 _decode_static / _h2d calls); composition/block changes
    invalidate; input_digests clears cache and still records exact matching digests across cache hits."""
    eng = Engine.__new__(Engine)
    eng.own = 0
    eng.n_groups = 2
    eng.dev = torch.device("cpu")
    eng._hold = []
    eng.ecfg = SimpleNamespace(decode_chain="block12_fast0", mtp_k=3, decode_buckets=(16,),
                               context_buckets=(16384, 65536))
    eng._ctx_bucket = lambda n: 16384 if n <= 16384 else 65536
    builds = [0]

    def h2d(t):
        eng._hold.append(t)
        return t.clone()

    def decode_static(reqs, B, L, C):
        builds[0] += 1
        return {
            "block_tables": eng._h2d(torch.tensor([len(r.blocks) for r in reqs] + [0] * (B - len(reqs)))),
            "comp_slots": eng._h2d(torch.tensor([r.comp_slot for r in reqs] + [0] * (B - len(reqs)))),
        }

    def chain_masks(batches, B, L):
        return {"moe_live": eng._h2d(torch.tensor([len(b) for b in batches]))}

    eng._h2d = h2d
    eng._decode_static = decode_static
    eng._chain_masks = chain_masks
    eng.run_regions = lambda key, inp: {"chain.out": torch.zeros(1)}

    r0 = Request(rid=10, slot=1, seq_len=100, blocks=[2, 3, 4, 5], slots=[1], comp_slot=1)
    r1 = Request(rid=11, slot=2, seq_len=200, blocks=[6, 7, 8, 9], slots=[2], comp_slot=2)
    batches = [[r0, r1], [Request(rid=20, slot=1, seq_len=50, blocks=[2, 3], slots=[1])]]

    p1 = DLA.prepare(eng, batches, B=16, C=16384)
    p2 = DLA.prepare(eng, batches, B=16, C=16384)
    assert builds[0] == 1  # second call hit _prep_cache
    assert p1["inputs"]["block_tables"] is p2["inputs"]["block_tables"]
    assert DLA.stats(eng)["prep_cache_hit"] == 1

    # Appending a block invalidates the cache.
    r0.blocks.append(10)
    p3 = DLA.prepare(eng, batches, B=16, C=16384)
    assert builds[0] == 2
    assert p3["inputs"]["block_tables"] is not p2["inputs"]["block_tables"]

    # Inside input_digests: clears pre-existing cache, records digests on miss AND on subsequent hit identically!
    with DLA.input_digests(eng) as dg:
        pa = DLA.prepare(eng, batches, B=16, C=16384)
        eng.run_regions((prog.CHAIN_PHASE, 4), pa["inputs"])
        pb = DLA.prepare(eng, batches, B=16, C=16384)
        eng.run_regions((prog.CHAIN_PHASE, 4), pb["inputs"])
    assert builds[0] == 3  # 1 miss inside input_digests, 1 hit inside input_digests
    assert len(dg.steps) == 2 and dg.steps[0] == dg.steps[1] and len(dg.steps[0]) == 3


def test_block12_fast0_on_the_served_b24_profile(cfg):
    """The 200M decode pool's chain (PD_DECODE_8C_B24_V2G_K3_FP8KV_LA: decode_chain "block12_fast0", the profile's own
    value): exact prefix region boundaries, names, ple_emb/positions membership, the padded granularity fallback,
    B03-unique tags, and bench_pd_decode.CHAIN_ARMS exposure."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BPD

    gran = "block12_fast0"
    assert gran in BPD.CHAIN_ARMS
    kw = PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"].engine_kwargs()
    assert kw["decode_chain"] == gran
    ecfg = EngineConfig(**kw)
    assert ecfg.decode_chain == gran and block_stride(gran) == 12

    eng_g = Engine.__new__(Engine)
    eng_g.ecfg = ecfg
    eng_g.lay = SimpleNamespace(padded=lambda n: n % 4 != 0)
    assert eng_g.granularity_of((prog.CHAIN_PHASE, ecfg.mtp_k + 1), 96) == gran
    assert eng_g.granularity_of((prog.CHAIN_PHASE, ecfg.mtp_k + 1), 30) == "block_front"

    w = _weights(cfg)
    L = ecfg.mtp_k + 1
    st = prog.build_chain_stages(ecfg, cfg, w, L)
    regs = prog.group_regions(st, gran, ("chain.out",))
    regs_block = prog.group_regions(
        prog.build_chain_stages(EngineConfig(**dict(kw, decode_chain="block")), cfg, w, L),
        "block", ("chain.out",),
    )
    assert len(regs) == 12

    r0, r1, r2, r3 = regs[0], regs[1], regs[2], regs[3]
    assert {s.layer for s in r0.stages} == {"embed", 0}, [s.name for s in r0.stages]
    assert r0.stages[0].name == "s.embed.embed" and r0.stages[-1].name == "L0.out.combine"
    assert not (set(r0.inputs) & {"ple_emb", "ple_rows", "slots", "out_slots", "positions", "block_tables",
                                  "comp_slots", "samp", "drafts", "ndrafts", "acc_force", "chain.moe_live"})
    # "block"'s Region 0 ([embed + L0..L3 front]) reads PLE, positions and the block tables up front
    assert {"ple_emb", "positions", "block_tables"} <= set(regs_block[0].inputs)
    assert len(r0.inputs) < len(regs_block[0].inputs), (len(r0.inputs), len(regs_block[0].inputs))
    # R1 holds ONLY L1 (PLE + GDN + MoE): reads ple_emb/ple_rows/slots/out_slots, ZERO QSA/positions/block_tables!
    assert {s.layer for s in r1.stages} == {1}, [s.name for s in r1.stages]
    assert r1.stages[0].name == "L1.ple_post" and r1.stages[-1].name == "L1.moe.rs"
    assert {"ple_emb", "ple_rows", "slots", "out_slots"} <= set(r1.inputs)
    assert not (set(r1.inputs) & {"positions", "block_tables", "comp_slots",
                                  "samp", "drafts", "ndrafts", "acc_force", "chain.moe_live"})
    # R2 holds L2..L3.qsa_front (reads positions/block_tables); R3 starts at L3.qsa_back.
    assert {s.layer for s in r2.stages} == {2, 3}, [s.name for s in r2.stages]
    assert r2.stages[0].name == "L2.attn_mix" and r2.stages[-1].name == "L3.qsa_front"
    assert r3.stages[0].name == "L3.qsa_back"
    assert "positions" in r2.inputs and "block_tables" in r2.inputs

    # B03 uniqueness inside every region
    for r in regs:
        moe_tags = [_closure_val(s.fn, "tag") for s in r.stages if s.kind == "moe_block"]
        assert len(moe_tags) == len(set(moe_tags)), (gran, r.name, moe_tags)
        gdn_tags = [_closure_val(s.fn, "g1t") for s in r.stages if s.kind == "gdn_decode"]
        assert len(gdn_tags) == len(set(gdn_tags)), (gran, r.name, gdn_tags)


@pytest.mark.parametrize("use_static", [False, True])
def test_decode_chain_deferred_inputs_materialize_after_region0_and_match_digests(use_static):
    """The chain's launch path launches Region 0 (`embed..L0`) with ONLY ids + g1_dynamic (3 H2Ds with prepped
    static!), materializes PLE (`ple_rows`, `ple_emb`, uncached `slots`/`out_slots`) before Region 1 (`L1`),
    materializes `positions` (+ uncached `block_tables`) AFTER Region 1 before Region 2 (`L2..L3.qsa_front`), and
    materializes `(samp, drafts, ndrafts, acc_force, chain.moe_live)` before Region 3 (`lm_head`), with bitwise-equal
    outputs and identical decode_lookahead.input_digests vs the eager path (an instance `_decode_inputs` /
    `_decode_dynamic`: every input built before Region 0)."""

    def run_once(defer: bool):
        events = []
        h2d_count = [0]
        pre_r0_h2d = [0]

        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live):
            pre_r0_h2d[0] = h2d_count[0]
            events.append("R0")
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum()
                    + g1_crd.float().sum() + g1_sel.sum() + moe_live.sum(),)

        def r1_fn(h0, slots, out_slots, ple_rows, ple_emb):
            events.append("R1")
            return (h0 + slots.float().sum() + out_slots.float().sum()
                    + ple_rows.float().sum() + ple_emb.float().sum(),)

        def r2_fn(h1, positions, block_tables):
            events.append("R2")
            return (h1 + positions.float() + block_tables.float().sum(),)

        def r3_fn(h2, samp, drafts, ndrafts, acc_force, chain_ml):
            events.append("R3")
            return (h2 + samp.sum() + drafts.float().sum() + ndrafts.float().sum()
                    + acc_force.float().sum() + chain_ml.sum(),)

        r0 = prog.Region(name="R0_embed_L0", stages=[],
                         inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live"),
                         outputs=("h0",), fn=r0_fn, kinds=("embed",), sig=("s0",))
        r1 = prog.Region(name="R1_L1_ple", stages=[],
                         inputs=("h0", "slots", "out_slots", "ple_rows", "ple_emb"),
                         outputs=("h1",), fn=r1_fn, kinds=("ple",), sig=("s1",))
        r2 = prog.Region(name="R2_L2_L3_qsa", stages=[],
                         inputs=("h1", "positions", "block_tables"),
                         outputs=("h2",), fn=r2_fn, kinds=("qsa",), sig=("s2",))
        r3 = prog.Region(name="R3_head", stages=[],
                         inputs=("h2", "samp", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                         outputs=("chain.out",), fn=r3_fn, kinds=("head",), sig=("s3",))
        regs = [r0, r1, r2, r3]

        eng = Engine.__new__(Engine)
        eng.own = 0
        eng.n_groups = 1
        eng.dev = torch.device("cpu")
        eng.static_env = {}
        eng._static_keys = frozenset()
        eng._hold = []
        eng.timing = None
        eng.progress = None
        eng.launches = 0
        eng.sync_every = 1000
        eng.prefill_sync_every = 1
        eng.prefill_wait_lag = 0
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=20, ple_window=True, decode_chain="block12_fast0",
            impls={"gdn_decode": "g1"}, granularity_for=lambda ph: "block12_fast0",
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=0, ple_layer_ids=(1,), ple_conv_state_len=9)
        eng.ple_host = None
        eng._region_cache = {("block12_fast0", (prog.CHAIN_PHASE, 4)): regs}
        eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 4)): [(), (), (), ()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)

        def counted_h2d(t):
            h2d_count[0] += 1
            return Engine._h2d(eng, t)

        eng._h2d = counted_h2d
        eng._moe_live = lambda live, n, ph: (events.append(f"moe_live:{ph}"), eng._h2d(torch.ones(n)))[1]
        eng._ple_inputs = lambda toks, ctxs, shared=False: (
            events.append("ple_inputs"), {"ple_emb": eng._h2d(torch.ones(len(toks), 4, dtype=torch.bfloat16))}
        )[1]
        eng._decode_static_orig = eng._decode_static

        def tracked_static(reqs, B, L, C):
            events.append("decode_static")
            return eng._decode_static_orig(reqs, B, L, C)

        eng._decode_static = tracked_static
        eng._chain_inputs_orig = eng._chain_inputs

        def tracked_chain_in(mine, B, acc):
            events.append("chain_inputs")
            return eng._chain_inputs_orig(mine, B, acc)

        eng._chain_inputs = tracked_chain_in
        if not defer:  # the eager path: an instance input builder (Engine._can_defer_inputs)
            eng._decode_inputs = types.MethodType(Engine._decode_inputs, eng)

        req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=7, drafts=[8, 9, 10],
                      ngram_ctx=[5, 6], g1_acc=1)
        batches = [[req]]
        rows = [(req, [7, 8, 9, 10])]
        with DLA.input_digests(eng) as dg:
            static = ((eng._decode_static_orig([req], 2, 4, 16384) | eng._chain_masks(batches, 2, 4))
                      if use_static else None)
            events.clear()
            h2d_count[0] = 0
            h = eng._chain_launch(batches, rows, B=2, C=16384, samp=[None], accept=None, static=static)
        return h["env"]["chain.out"], dg.steps[0], events, pre_r0_h2d[0]

    out_eager, dig_eager, ev_eager, h2d_eager = run_once(False)
    out_defer, dig_defer, ev_defer, h2d_defer = run_once(True)
    assert torch.equal(out_eager, out_defer)
    assert dig_defer == dig_eager and len(dig_defer) == 17
    # Eager builds everything BEFORE R0; Deferred launches R0 with minimal H2Ds and staggers PLE -> QSA -> head!
    assert ev_eager.index("ple_inputs") < ev_eager.index("R0")
    assert ev_eager.index("chain_inputs") < ev_eager.index("R0")
    assert ev_defer.index("R0") < ev_defer.index("ple_inputs") < ev_defer.index("R1")
    assert ev_defer.index("R1") < ev_defer.index("R2") < ev_defer.index("chain_inputs") < ev_defer.index("R3")
    if use_static:
        # With prepped static (including g1_slots & g1_cwr): ONLY 3 H2Ds before R0 (ids, g1_crd, g1_sel) vs 10 eager!
        assert h2d_defer == 3 and h2d_eager == 10
    else:
        # Uncached block_tables does not even block R1 (`L1`): it materializes between R1 and R2 (`L2..L3`)!
        assert ev_defer.index("R1") < ev_defer.index("decode_static") < ev_defer.index("R2")


@pytest.mark.parametrize("B,L", [(8, 3), (16, 4), (24, 4), (32, 4)])
def test_g1_static_plus_dynamic_matches_g1_inputs_bitwise(B, L):
    """decode_pd.g1_static | decode_pd.g1_dynamic equals decode_pd.g1_inputs bit-for-bit across all decode shapes."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    slots = [1 + (i * 3) % 45 for i in range(B - 2)]
    acc = [i % (L + 1) for i in range(B - 2)]
    full = DP.g1_inputs(slots, acc, B, L, num_slots=48)
    st = DP.g1_static(slots, B, L, num_slots=48)
    dy = DP.g1_dynamic(slots, acc, B, L, num_slots=48)
    assert set(st) == {"g1_slots", "g1_cwr"}
    assert set(dy) == {"g1_crd", "g1_sel"}
    merged = st | dy
    assert set(merged) == set(full)
    for k in full:
        assert merged[k].dtype == full[k].dtype and torch.equal(merged[k], full[k]), k


@pytest.mark.parametrize("spr", [1, 4])
def test_engine_decode_static_caches_g1_static_for_single_slot(spr):
    """Single-slot G1 caches g1_slots/g1_cwr in _decode_static (-2 H2Ds on launch critical path); multi-slot does not;
    both reconstruct _decode_inputs bit-for-bit."""
    eng = Engine.__new__(Engine)
    eng.dev = torch.device("cpu")
    eng._hold = []
    eng.ple_host = None
    eng.comp_slot_on = True
    eng.ecfg = SimpleNamespace(
        mtp_k=3, pad_token=0, num_slots=48, sample_k=0, ple_window=True, impls={"gdn_decode": "g1"},
    )
    eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=0, ple_layer_ids=(1,), ple_conv_state_len=9)
    eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32) + (0 if r is None else r.rid)

    reqs = [
        Request(rid=i + 1, slot=3 + i * 4, seq_len=100 + i * 7, blocks=[1, 2],
                slots=list(range(3 + i * 4, 3 + i * 4 + spr)), comp_slot=i + 1,
                ngram_ctx=[11 + i, 22 + i], g1_acc=i % 4)
        for i in range(3)
    ]
    rows = [(r, [50 + i, 51 + i, 52 + i, 53 + i]) for i, r in enumerate(reqs)]
    full = eng._decode_inputs(rows, 8, 4, 16384)
    st = eng._decode_static(reqs, 8, 4, 16384)
    dy = eng._decode_dynamic(rows, 8, 4, 16384, have=st)
    if spr == 1:
        assert set(st) == {"block_tables", "comp_slots", "slots", "out_slots", "g1_slots", "g1_cwr"}
        assert "g1_slots" not in dy and "g1_cwr" not in dy
        assert {"g1_crd", "g1_sel"} <= set(dy)
    else:
        assert set(st) == {"block_tables", "comp_slots"}
        assert {"slots", "out_slots", "g1_slots", "g1_cwr", "g1_crd", "g1_sel"} <= set(dy)
    merged = dy | st
    assert set(merged) == set(full)
    for k in full:
        assert merged[k].dtype == full[k].dtype and torch.equal(merged[k], full[k]), k


def test_decode_chain_async_ple_runs_on_worker_and_matches_sync():
    """The chain's launch path runs ple_host._embed on the persistent HostPlane worker thread concurrently with
    Region 0 launch/execution and produces bitwise-equal outputs and identical input_digests vs the PLE embedded on
    the main thread (an instance `_ple_inputs`)."""
    main_tid = threading.get_ident()

    def run_once(async_on: bool):
        ple_tids = []
        ple_started = threading.Event()
        r0_entered = threading.Event()

        class StubPLE:
            def _embed(self, tokens, ctx, tm=None):
                tid = threading.get_ident()
                ple_tids.append(tid)
                ple_started.set()
                if tid != main_tid:
                    r0_entered.wait(timeout=2.0)
                t_flat = np.asarray(tokens, np.int64).reshape(-1, 1)
                c_arr = np.asarray(ctx, np.int64)
                vals = (t_flat * 3 + c_arr[:, :1] * 5 + c_arr[:, 1:2] * 7 + np.arange(8, dtype=np.int64)) % 97
                return torch.from_numpy(vals.astype(np.float32)).to(torch.bfloat16)

            def embed(self, tokens, ctx):
                return self._embed(tokens, ctx, None)

        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live):
            r0_entered.set()
            if async_on:
                assert ple_started.wait(timeout=2.0), "async PLE worker did not overlap R0"
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum()
                    + g1_crd.float().sum() + g1_sel.sum() + moe_live.sum(),)

        def r1_fn(h0, slots, out_slots, ple_rows, ple_emb):
            return (h0 + slots.float().sum() + out_slots.float().sum()
                    + ple_rows.float().sum() + ple_emb.float().sum(-1),)

        def r2_fn(h1, positions, block_tables, drafts, ndrafts, acc_force, chain_ml):
            return (h1 + positions.float() + block_tables.float().sum()
                    + drafts.float().sum() + ndrafts.float().sum() + acc_force.float().sum() + chain_ml.sum(),)

        regs = [
            prog.Region(name="R0", stages=[], inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live"),
                        outputs=("h0",), fn=r0_fn, kinds=("embed",), sig=("s0",)),
            prog.Region(name="R1", stages=[], inputs=("h0", "slots", "out_slots", "ple_rows", "ple_emb"),
                        outputs=("h1",), fn=r1_fn, kinds=("ple",), sig=("s1",)),
            prog.Region(name="R2", stages=[],
                        inputs=("h1", "positions", "block_tables", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                        outputs=("chain.out",), fn=r2_fn, kinds=("head",), sig=("s2",)),
        ]

        eng = Engine.__new__(Engine)
        eng.rank = 0
        eng.own = 0
        eng.n_groups = 1
        eng.dev = torch.device("cpu")
        eng.static_env = {}
        eng._static_keys = frozenset()
        eng._hold = []
        eng.timing = None
        eng.progress = None
        eng.launches = 0
        eng.sync_every = 1000
        eng.prefill_sync_every = 1
        eng.prefill_wait_lag = 0
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=True, decode_chain="block12_fast0",
            impls={"gdn_decode": "g1"}, granularity_for=lambda ph: "block12_fast0",
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(1,), ple_conv_state_len=9)
        eng.ple_host = StubPLE()
        if not async_on:  # the PLE embedded on the main thread, right before Region 1
            eng._ple_inputs = types.MethodType(Engine._ple_inputs, eng)
        eng._region_cache = {("block12_fast0", (prog.CHAIN_PHASE, 4)): regs}
        eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 4)): [(), (), ()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))

        req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=17, drafts=[18, 19, 20],
                      ngram_ctx=[5, 6], g1_acc=2)
        batches = [[req]]
        rows = [(req, [17, 18, 19, 20])]
        try:
            with DLA.input_digests(eng) as dg:
                static = eng._decode_static([req], 2, 4, 16384) | eng._chain_masks(batches, 2, 4)
                h = eng._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=None, static=static)
            return h["env"]["chain.out"], dg.steps[0], ple_tids
        finally:
            if "_ple_plane" in eng.__dict__:
                eng._ple_plane.close()

    out_sync, dig_sync, tids_sync = run_once(False)
    out_async, dig_async, tids_async = run_once(True)
    assert len(tids_sync) == 1 and tids_sync[0] == main_tid
    assert len(tids_async) == 1 and tids_async[0] != main_tid
    assert torch.equal(out_async, out_sync)
    assert dig_async == dig_sync


def test_ple_host_fast_gather_and_decode_pad_shortcut_bitwise_exact(tmp_path):
    """HostNgramTable plain ndarray views, fast _gather, and decode trailing-pad/all-pad shortcuts are bitwise identical
    to reference_embed across multi-shard np.memmap files."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable
    from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops

    rng = np.random.default_rng(77)
    n_shards, shard_rows, dim = 4, 64, 16
    shards = []
    for i in range(n_shards):
        p = tmp_path / f"shard_{i}.bin"
        data = rng.integers(0, 256, size=(shard_rows, dim), dtype=np.uint8)
        p.write_bytes(data.tobytes())
        shards.append(np.memmap(p, dtype=np.uint8, mode="r", shape=(shard_rows, dim)))

    tbl = HostNgramTable.__new__(HostNgramTable)
    tbl.cfg = SimpleNamespace(eos_token_id=2, ngram_size=3, heads_per_ngram=4)
    tbl.shards = shards
    tbl.shard_rows = shard_rows
    tbl.dim = dim
    tbl.num_rows = n_shards * shard_rows
    tbl._shard_views = [np.asarray(s).view(np.ndarray) for s in shards]
    tbl._shard_range = np.arange(n_shards + 1)
    tbl.scale = 0.05
    tbl.lut = fp8_ops.decode_lut(tbl.scale)
    tbl._lut_i16 = tbl.lut.view(np.int16)
    tbl.multipliers = np.array([1000003, 1000033, 1000037], dtype=np.int64)
    tbl.sizes = np.full(8, 32, dtype=np.int64)
    tbl.offsets = np.arange(8, dtype=np.int64) * 32

    assert all(type(v) is np.ndarray for v in tbl._shard_views)
    tbl.self_check(pad=0)
    tbl.self_check(pad=99)

    cases = [
        # Full B=24, L=4 (96 live rows, no pad)
        (rng.integers(0, 150_000, (96, 1)), rng.integers(0, 150_000, (96, 2))),
        # Half-padded decode batch (pad=0 != eos=2)
        (np.concatenate([rng.integers(0, 150_000, (48, 1)), np.full((48, 1), 0)]),
         np.concatenate([rng.integers(0, 150_000, (48, 2)), np.full((48, 2), 2)])),
        # Half-padded decode batch (pad=2 == eos=2)
        (np.concatenate([rng.integers(0, 150_000, (48, 1)), np.full((48, 1), 2)]),
         np.concatenate([rng.integers(0, 150_000, (48, 2)), np.full((48, 2), 2)])),
        # Single trailing pad row (does not trigger >= 2 shortcut; still exact)
        (np.concatenate([rng.integers(0, 150_000, (15, 1)), np.full((1, 1), 0)]),
         np.concatenate([rng.integers(0, 150_000, (15, 2)), np.full((1, 2), 2)])),
        # Idle DP group: 96 identical padded rows
        (np.full((96, 1), 0), np.full((96, 2), 2)),
        # Prefill chunk with trailing pad run and without
        (np.concatenate([rng.integers(0, 150_000, 30), np.full(34, 0)]).reshape(1, -1),
         rng.integers(0, 150_000, (1, 2))),
        (rng.integers(0, 150_000, (1, 64)), rng.integers(0, 150_000, (1, 2))),
    ]
    for toks, ctx in cases:
        got, want = tbl.embed(toks, ctx), tbl.reference_embed(toks, ctx)
        assert got.shape == want.shape and torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_bench_pd_decode_lookahead_flag_and_b24_single_chain(monkeypatch):
    """Verify bench_pd_decode --lookahead CLI + overlap loop (100% prep_hit & prep_cache_hit with block pre-reserve)
    and that PD_DECODE_8C_B24_V2G_K3_FP8KV_LA (decode_chain block12_fast0) warms ONLY one chain."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BPD
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as DLA
    from merlin.serving.qwen3_8_flash_next.neuron.engine import launch as L_mod
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_decode_lookahead as TLA

    assert "--lookahead" in inspect.getsource(BPD.main)
    kw = PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"].engine_kwargs()
    assert kw["decode_chain"] == "block12_fast0" and kw["num_blocks"] == 48000

    # Single-chain production warmup compiles ONLY (decode_chain, 4) — never legacy 'block' or non-chain decode graphs.
    eng_w = Engine.__new__(Engine)
    eng_w.rank = 0
    eng_w.n_groups = 8
    eng_w.window = 0
    eng_w.hidden = "L47.out"
    eng_w.mtp_hidden = "Lmtp.out"
    eng_w.forwards = []
    eng_w.log = lambda *a: None
    eng_w.ecfg = EngineConfig(**kw)
    called = []
    eng_w.run_regions = lambda key, inp: (called.append(key), {"chain.out": torch.zeros(1)})[1]
    eng_w._decode_inputs = lambda *a, **k: {}
    eng_w._chain_inputs = lambda *a, **k: {}
    eng_w._moe_live = lambda *a, **k: torch.ones(1)
    monkeypatch.setattr(L_mod, "precompile_scope", contextlib.nullcontext)
    eng_w.warmup([("decode", 24, 131072)], log=lambda *a: None, compile_only=True)
    assert called == [(prog.CHAIN_PHASE, 4)]

    # Exact bench_pd_decode --lookahead overlap loop achieves 100% prep_hit & prep_cache_hit with block pre-reserve.
    eng = TLA._engine(3, slots_per_request=1)
    DLA.set_prep_patch(eng, False)  # the plain prepare's cache (prep_cache_hit; its patcher: test_decode_prep_patch)
    reqs = TLA._start(eng, 3)
    L = eng.ecfg.mtp_k + 1
    warm, steps = 2, 6
    reserve_extra = (warm + steps + 4) * L + max(L, 2 * eng.ecfg.mtp_k)
    for g, rs in enumerate(reqs):
        al = eng.state.allocs[g]
        for r in rs:
            al.ensure_blocks(r, min(eng._ctx_bucket(r.seq_len + L), r.seq_len + reserve_extra))
    for _ in range(warm):
        h0 = eng.decode_launch(reqs, prep=eng.decode_prepare(reqs, B=8), B=8)
        eng.decode_complete(h0)
    la0 = dict(eng.lookahead_stats)
    prep = eng.decode_prepare(reqs, B=8)
    h = eng.decode_launch(reqs, prep=prep, B=8)
    for si in range(steps):
        if si + 1 < steps:
            prep_next = eng.decode_prepare(reqs, B=8, pending={id(r) for rs in reqs for r in rs})
        eng.decode_complete(h)
        if si + 1 < steps:
            h = eng.decode_launch(reqs, prep=prep_next, B=8)
    delta = {k: eng.lookahead_stats[k] - la0.get(k, 0) for k in eng.lookahead_stats}
    assert delta["launches"] == steps and delta["prep_hit"] == steps and delta["prep_miss"] == 0
    assert delta["prep_cache_hit"] == steps


def test_h2d_reuse_ping_pong_and_no_static_aliasing():
    """The chain's launch path reuses 2-slot ping-pong device buffers for transient <= 1 MiB dynamic inputs in
    _chain_launch with zero aliasing across same-step inputs or decode_lookahead.prepare's cached static inputs, and
    matches the eager path (fresh device tensors: an instance `_decode_dynamic`) bit-for-bit in outputs and
    input_digests across multi-step runs."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod

    def run_4_steps(reuse_on: bool):
        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live):
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum()
                    + g1_crd.float().sum() + g1_sel.sum() + moe_live.sum(),)

        def r1_fn(h0, slots, out_slots, ple_rows, ngram_ctx):
            return (h0 + slots.float().sum() + out_slots.float().sum()
                    + ple_rows.float().sum() + ngram_ctx.float().sum(-1),)

        def r2_fn(h1, positions, block_tables, drafts, ndrafts, acc_force, chain_ml):
            return (h1 + positions.float() + block_tables.float().sum()
                    + drafts.float().sum() + ndrafts.float().sum() + acc_force.float().sum() + chain_ml.sum(),)

        regs = [
            prog.Region(name="R0", stages=[], inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live"),
                        outputs=("h0",), fn=r0_fn, kinds=("embed",), sig=("s0",)),
            prog.Region(name="R1", stages=[], inputs=("h0", "slots", "out_slots", "ple_rows", "ngram_ctx"),
                        outputs=("h1",), fn=r1_fn, kinds=("ple",), sig=("s1",)),
            prog.Region(name="R2", stages=[],
                        inputs=("h1", "positions", "block_tables", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                        outputs=("chain.out",), fn=r2_fn, kinds=("head",), sig=("s2",)),
        ]

        eng = Engine.__new__(Engine)
        eng.rank = 0
        eng.own = 0
        eng.n_groups = 1
        eng.dev = torch.device("cpu")
        eng.static_env = {}
        eng._static_keys = frozenset()
        eng._hold = []
        eng.timing = None
        eng.progress = None
        eng.launches = 0
        eng.sync_every = 1000
        eng.prefill_sync_every = 1
        eng.prefill_wait_lag = 0
        eng.ple_host = None
        eng.comp_slot_on = False
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=True, decode_chain="block12_fast0",
            impls={"gdn_decode": "g1"}, granularity_for=lambda ph: "block12_fast0",
            decode_buckets=(2,), context_buckets=(16384,),
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(1,), ple_conv_state_len=9)
        eng._region_cache = {("block12_fast0", (prog.CHAIN_PHASE, 4)): regs}
        eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 4)): [(), (), ()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))
        if not reuse_on:  # the eager path: fresh device tensors, built before Region 0
            eng._decode_dynamic = types.MethodType(Engine._decode_dynamic, eng)
        DLA.set_prep_patch(eng, False)  # the plain prepare's cached static inputs (its patcher: test_decode_prep_patch)

        req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=7, drafts=[8, 9, 10],
                      ngram_ctx=[5, 6], g1_acc=1)
        batches = [[req]]
        outs, step_dyn_ids = [], []
        dyn_keys = ("ids", "g1_crd", "g1_sel", "ple_rows", "ngram_ctx", "positions", "drafts", "ndrafts", "acc_force")
        with DLA.input_digests(eng) as dg:
            prep = DLA.prepare(eng, batches, B=2, C=16384)
            static_ids = {id(v) for v in prep["inputs"].values()}
            for step in range(4):
                req.next_tok = 7 + step * 5
                req.drafts = [8 + step, 9 + step, 10 + step]
                req.seq_len = 10 + step * 3
                req.g1_acc = (step % 4) + 1
                rows = [(req, [req.next_tok, *req.drafts])]
                h = eng._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=[[step % 3]],
                                      static=prep["inputs"])
                outs.append(h["env"]["chain.out"].clone())
                step_dyn_ids.append({k: id(eng._keep[k]) for k in dyn_keys})
        # Verify oversize (> H2D_REUSE_MAX_BYTES) tensors are never stored in reuse banks.
        big = torch.zeros(eng_mod.H2D_REUSE_MAX_BYTES // 4 + 1, dtype=torch.int32)
        eng._h2d_reuse_ctx = ({}, {})
        try:
            eng._h2d(big)
            assert eng._h2d_reuse_ctx[0] == {}
        finally:
            eng._h2d_reuse_ctx = None
        return outs, dg.steps, step_dyn_ids, static_ids

    outs_f, digs_f, _, _ = run_4_steps(False)
    outs_r, digs_r, dyn_ids, static_ids = run_4_steps(True)
    assert digs_r == digs_f and len(digs_r) == 4
    for a, b in zip(outs_r, outs_f):
        assert torch.equal(a, b)
    # 2-slot ping-pong parity: step 0 == step 2, step 1 == step 3, disjoint banks, zero intra-step or static aliasing.
    assert dyn_ids[0] == dyn_ids[2]
    assert dyn_ids[1] == dyn_ids[3]
    for d in dyn_ids:
        vals = list(d.values())
        assert len(set(vals)) == len(vals), d  # ndrafts and acc_force share shape/dtype yet stay distinct
        assert not (set(vals) & static_ids)
    assert not (set(dyn_ids[0].values()) & set(dyn_ids[1].values()))


def test_decode_chain_async_ple_and_deferred_keep_release(monkeypatch):
    """The background PLE embed (submitted right before R0) matches the main thread's bit-for-bit, and run_regions
    holds the previous step's _keep across all regions before freeing it in finally."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod

    main_tid = threading.get_ident()
    monkeypatch.setattr(eng_mod, "H2D_REUSE_MAX_BYTES", 0)  # fresh device tensors so weakref verifies exact _keep drop

    def run_two(async_on: bool):
        ple_tids = []
        ple_started = threading.Event()
        prev_alive_in_r0 = []
        prev_alive_in_r1 = []
        prev_alive_in_r2 = []
        prev_ref = [None]

        class StubPLE:
            def _embed(self, tokens, ctx, tm=None):
                ple_tids.append(threading.get_ident())
                ple_started.set()
                t_flat = np.asarray(tokens, np.int64).reshape(-1, 1)
                c_arr = np.asarray(ctx, np.int64)
                vals = (t_flat * 3 + c_arr[:, :1] * 5 + c_arr[:, 1:2] * 7 + np.arange(8, dtype=np.int64)) % 97
                return torch.from_numpy(vals.astype(np.float32)).to(torch.bfloat16)

            def embed(self, tokens, ctx):
                return self._embed(tokens, ctx, None)

        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live):
            if prev_ref[0] is not None:
                gc.collect()
                prev_alive_in_r0.append(prev_ref[0]() is not None)
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum()
                    + g1_crd.float().sum() + g1_sel.sum() + moe_live.sum(),)

        def r1_fn(h0, slots, out_slots, ple_rows, ple_emb):
            if prev_ref[0] is not None:
                gc.collect()
                prev_alive_in_r1.append(prev_ref[0]() is not None)
            return (h0 + slots.float().sum() + out_slots.float().sum()
                    + ple_rows.float().sum() + ple_emb.float().sum(-1),)

        def r2_fn(h1, positions, block_tables, drafts, ndrafts, acc_force, chain_ml):
            if prev_ref[0] is not None:
                gc.collect()
                prev_alive_in_r2.append(prev_ref[0]() is not None)
            return (h1 + positions.float() + block_tables.float().sum()
                    + drafts.float().sum() + ndrafts.float().sum() + acc_force.float().sum() + chain_ml.sum(),)

        regs = [
            prog.Region(name="R0", stages=[], inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live"),
                        outputs=("h0",), fn=r0_fn, kinds=("embed",), sig=("s0",)),
            prog.Region(name="R1", stages=[], inputs=("h0", "slots", "out_slots", "ple_rows", "ple_emb"),
                        outputs=("h1",), fn=r1_fn, kinds=("ple",), sig=("s1",)),
            prog.Region(name="R2", stages=[],
                        inputs=("h1", "positions", "block_tables", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                        outputs=("chain.out",), fn=r2_fn, kinds=("head",), sig=("s2",)),
        ]

        eng = Engine.__new__(Engine)
        eng.rank = 0
        eng.own = 0
        eng.n_groups = 1
        eng.dev = torch.device("cpu")
        eng.static_env = {}
        eng._static_keys = frozenset()
        eng._hold = []
        eng.timing = None
        eng.progress = None
        eng.launches = 0
        eng.sync_every = 1000
        eng.prefill_sync_every = 1
        eng.prefill_wait_lag = 0
        eng.ple_host = StubPLE()
        if not async_on:  # the PLE embedded on the main thread, right before Region 1
            eng._ple_inputs = types.MethodType(Engine._ple_inputs, eng)
        eng.comp_slot_on = False
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=True, decode_chain="block12_fast0",
            impls={"gdn_decode": "g1"}, granularity_for=lambda ph: "block12_fast0",
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(1,), ple_conv_state_len=9)
        eng._region_cache = {("block12_fast0", (prog.CHAIN_PHASE, 4)): regs}
        eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 4)): [(), (), ()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))

        req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=17, drafts=[18, 19, 20],
                      ngram_ctx=[5, 6], g1_acc=2)
        batches = [[req]]
        rows = [(req, [17, 18, 19, 20])]
        try:
            with DLA.input_digests(eng) as dg:
                static = eng._decode_static([req], 2, 4, 16384) | eng._chain_masks(batches, 2, 4)
                h0 = eng._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=None, static=static)
                # Drop external refs to step 0's ids tensor (still held by eng._keep and eng._hold until step 1)
                prev_t = eng._keep["ids"]
                prev_ref[0] = weakref.ref(prev_t)
                del prev_t
                h0["env"].clear()
                eng._hold = []
                dg._dig.clear()  # allow prev_t GC check without input_digests holding a strong ref
                ple_started.clear()
                h1 = eng._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=None, static=static)
                gc.collect()
                alive_after = prev_ref[0]() is not None
            return (h1["env"]["chain.out"], dg.steps[0], ple_tids,
                    (prev_alive_in_r0, prev_alive_in_r1, prev_alive_in_r2, alive_after))
        finally:
            if "_ple_plane" in eng.__dict__:
                eng._ple_plane.close()

    out_sync, dig_sync, tids_sync, alive_sync = run_two(False)
    out_async, dig_async, tids_async, alive_async = run_two(True)
    assert torch.equal(out_async, out_sync) and dig_async == dig_sync
    assert len(tids_sync) == 2 and all(t == main_tid for t in tids_sync)
    assert len(tids_async) == 2 and all(t != main_tid for t in tids_async)
    for alive_r0, alive_r1, alive_r2, alive_after in (alive_sync, alive_async):
        assert alive_r0 == [True] and alive_r1 == [True] and alive_r2 == [True] and alive_after is False


def test_r0_reading_ple_builds_it_once_on_the_main_thread_and_h2d_reuse_cap(monkeypatch):
    """When Region 0 reads ple_emb (the "block" chain: L1's PLE in Region 0), the launch path never starts the
    HostPlane worker and builds PLE synchronously once per step, bit-for-bit as the PLE embedded on the main thread
    by an instance `_ple_inputs`; the reuse banks take only tensors of at most H2D_REUSE_MAX_BYTES."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod

    main_tid = threading.get_ident()

    def make_eng(width: int = 8):
        ple_tids = []

        class StubPLE:
            def _embed(self, tokens, ctx, tm=None):
                ple_tids.append(threading.get_ident())
                t_flat = np.asarray(tokens, np.int64).reshape(-1, 1)
                c_arr = np.asarray(ctx, np.int64)
                vals = (t_flat * 3 + c_arr[:, :1] * 5 + c_arr[:, 1:2] * 7 + np.arange(width, dtype=np.int64)) % 97
                return torch.from_numpy(vals.astype(np.float32)).to(torch.bfloat16)

            def embed(self, tokens, ctx):
                return self._embed(tokens, ctx, None)

        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live, slots, out_slots,
                  ple_rows, ple_emb, positions, block_tables):
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum()
                    + g1_crd.float().sum() + g1_sel.sum() + moe_live.sum()
                    + slots.float().sum() + out_slots.float().sum()
                    + ple_rows.float().sum() + ple_emb.float().sum(-1)
                    + positions.float() + block_tables.float().sum(),)

        def r1_fn(h0, drafts, ndrafts, acc_force, chain_ml):
            return (h0 + drafts.float().sum() + ndrafts.float().sum() + acc_force.float().sum() + chain_ml.sum(),)

        regs = [
            prog.Region(name="R0", stages=[],
                        inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live",
                                "slots", "out_slots", "ple_rows", "ple_emb", "positions", "block_tables"),
                        outputs=("h0",), fn=r0_fn, kinds=("embed", "ple"), sig=("blk_s0",)),
            prog.Region(name="R1", stages=[],
                        inputs=("h0", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                        outputs=("chain.out",), fn=r1_fn, kinds=("head",), sig=("blk_s1",)),
        ]
        eng = Engine.__new__(Engine)
        eng.rank = 0
        eng.own = 0
        eng.n_groups = 1
        eng.dev = torch.device("cpu")
        eng.static_env = {}
        eng._static_keys = frozenset()
        eng._hold = []
        eng.timing = None
        eng.progress = None
        eng.launches = 0
        eng.sync_every = 1000
        eng.prefill_sync_every = 1
        eng.prefill_wait_lag = 0
        eng.ple_host = StubPLE()
        eng.comp_slot_on = False
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=True, decode_chain="block",
            impls={"gdn_decode": "g1"}, granularity_for=lambda ph: "block",
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(1,), ple_conv_state_len=9)
        eng._region_cache = {("block", (prog.CHAIN_PHASE, 4)): regs}
        eng._release = {("block", (prog.CHAIN_PHASE, 4)): [(), ()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))
        return eng, ple_tids

    def run_block(main_thread_ple: bool):
        eng, ple_tids = make_eng(width=8)
        if main_thread_ple:
            eng._ple_inputs = types.MethodType(Engine._ple_inputs, eng)
        req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=17, drafts=[18, 19, 20],
                      ngram_ctx=[5, 6], g1_acc=2)
        batches = [[req]]
        outs = []
        try:
            with DLA.input_digests(eng) as dg:
                static = eng._decode_static([req], 2, 4, 16384) | eng._chain_masks(batches, 2, 4)
                for step in range(2):
                    req.next_tok = 17 + step * 4
                    req.drafts = [18 + step, 19 + step, 20 + step]
                    req.seq_len = 10 + step * 2
                    rows = [(req, [req.next_tok, *req.drafts])]
                    h = eng._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=None, static=static)
                    outs.append(h["env"]["chain.out"].clone())
            return outs, dg.steps, ple_tids, ("_ple_plane" in eng.__dict__)
        finally:
            if "_ple_plane" in eng.__dict__:
                eng._ple_plane.close()

    outs_ref, digs_ref, tids_ref, plane_ref = run_block(True)
    outs, digs, tids, plane = run_block(False)
    assert digs == digs_ref and len(digs) == 2
    for a, b in zip(outs, outs_ref):
        assert torch.equal(a, b)
    assert tids_ref == [main_tid, main_tid] and not plane_ref
    assert tids == [main_tid, main_tid] and not plane  # R0 reads ple_emb -> no worker thread

    # The per-tensor byte cap (64 KiB here: reuses 32 B ids, skips the 128 KiB ple_emb).
    monkeypatch.setattr(eng_mod, "H2D_REUSE_MAX_BYTES", 65536)
    eng_cap, _ = make_eng(width=8192)  # [8, 8192] bf16 = 131,072 B > 65,536 B
    req = Request(rid=1, slot=2, seq_len=10, blocks=[1, 2], slots=[2], next_tok=17, drafts=[18, 19, 20],
                  ngram_ctx=[5, 6], g1_acc=2)
    batches = [[req]]
    rows = [(req, [17, 18, 19, 20])]
    static = eng_cap._decode_static([req], 2, 4, 16384) | eng_cap._chain_masks(batches, 2, 4)
    ids_ptrs, ple_refs = [], []
    for _ in range(3):
        eng_cap._chain_launch(batches, rows, B=2, C=16384, samp=None, accept=None, static=static)
        ids_ptrs.append(id(eng_cap._keep["ids"]))
        ple_refs.append(eng_cap._keep["ple_emb"])
    assert ids_ptrs[0] == ids_ptrs[2] and ids_ptrs[0] != ids_ptrs[1]
    assert len({id(t) for t in ple_refs}) == 3
    for bank in eng_cap._h2d_reuse_banks:
        assert ((8,), torch.int32) in bank
        assert ((8, 8192), torch.bfloat16) not in bank
    assert eng_cap._h2d_reuse_ctx is None


def test_bench_pd_decode_direct_aot_delta_and_env_meta(monkeypatch):
    """_direct_aot_delta computes per-arm counter/reason deltas cleanly and env_meta records redacted FLASHNEXT_*."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as bpd
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

    assert bpd._direct_aot_delta(None, {"templates": 1}) is None
    assert bpd._direct_aot_delta({"templates": 1}, None) is None
    assert bpd._direct_aot_delta({"templates": 0, "hits": 0}, {"templates": 0, "hits": 0}) is None
    a0 = {"templates": 2, "regions": 5, "hits": 10, "fast_hits": 8, "template_hits": 2,
          "dynamo_calls": 2, "compiles": 2, "fallbacks": 1, "fallback_reasons": {"empty_capture": 1}}
    a1 = {"templates": 2, "regions": 5, "hits": 100, "fast_hits": 96, "template_hits": 4,
          "dynamo_calls": 3, "compiles": 2, "fallbacks": 2,
          "fallback_reasons": {"empty_capture": 1, "unmatched_input": 1}}
    assert bpd._direct_aot_delta(a0, a1) == {
        "hits": 90, "fast_hits": 88, "template_hits": 2, "dynamo_calls": 1, "compiles": 0,
        "fallbacks": 1, "fallback_reasons": {"unmatched_input": 1}, "templates": 2, "regions": 5,
    }
    assert bpd._direct_aot_delta({}, {"templates": 1, "regions": 2, "hits": 3, "fast_hits": 3}) == {
        "hits": 3, "fast_hits": 3, "template_hits": 0, "dynamo_calls": 0, "compiles": 0,
        "fallbacks": 0, "fallback_reasons": {}, "templates": 1, "regions": 2,
    }

    monkeypatch.setenv("FLASHNEXT_DECODE_PREP_PATCH_CHECK", "1")
    monkeypatch.setenv("FLASHNEXT_PD_STATS_PERIOD_S", "0.5,2")
    for secret in ("FLASHNEXT_API_TOKEN", "FLASHNEXT_SECRET_KEY", "FLASHNEXT_DB_PASSWORD",
                   "FLASHNEXT_MY_KEY", "FLASHNEXT_lower_token"):
        monkeypatch.setenv(secret, "redacted-val")
    meta = common.env_meta()
    assert meta["FLASHNEXT_DECODE_PREP_PATCH_CHECK"] == "1"
    assert meta["FLASHNEXT_PD_STATS_PERIOD_S"] == "0.5,2"
    fn_env = common.flashnext_env()
    assert list(fn_env.keys()) == sorted(fn_env.keys())
    for secret in ("FLASHNEXT_API_TOKEN", "FLASHNEXT_SECRET_KEY", "FLASHNEXT_DB_PASSWORD",
                   "FLASHNEXT_MY_KEY", "FLASHNEXT_lower_token"):
        assert secret not in meta and secret not in fn_env


def test_fast_g1_dynamic_ple_window_rows_and_ple_build_ctx_arr_exact():
    """Bit-exact parity for fast NumPy g1_dynamic, ple_window_rows, and _ple_build_ctx_arr across edge cases."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod

    # g1_dynamic edge cases: empty, full, partial, out-of-range negative & > max clamp.
    for B, L in ((1, 1), (4, 3), (8, 4), (24, 4), (32, 5)):
        for slots, acc in (([], []), ([-2, 0, 15, 99], [-1, 0, L, L + 5]),
                           ([1 + (i * 3) % 45 for i in range(B)], [i % (L + 1) for i in range(B)])):
            if len(slots) > B:
                continue
            full = DP.g1_inputs(slots, acc, B, L, num_slots=48)
            dy = DP.g1_dynamic(slots, acc, B, L, num_slots=48)
            for k in ("g1_crd", "g1_sel"):
                assert dy[k].dtype == full[k].dtype and dy[k].shape == full[k].shape
                assert torch.equal(dy[k], full[k]), (B, L, k)

    # ple_window_rows edge cases.
    for B, Ls, W in ((1, 9, 13), (8, 9, 12), (24, 9, 13)):
        for n in (0, min(3, B), B):
            slots = [1 + i * 2 for i in range(n)]
            acc = [i % 4 for i in range(n)]
            ref = torch.tensor([s * W + a + j for s, a in zip(slots, acc) for j in range(Ls)]
                               + [j for _ in range(B - n) for j in range(Ls)], dtype=torch.int64)
            got = DP.ple_window_rows(slots, acc, B, Ls, W)
            assert got.dtype == ref.dtype and torch.equal(got, ref)

    # _ple_build_ctx_arr across nk in (1, 2, 3), L in (1, 2, 3, 4), partial batches, short/long ngram_ctx.
    for nk in (1, 2, 3):
        for L in (1, 2, 3, 4):
            B, eos = 6, 2
            spec = [([10 + i + m for m in range(nk)], [100 + i * 10 + j for j in range(L)]) for i in range(4)]
            ref = [(list(ng) + list(toks[:j]))[-nk:] for ng, toks in spec for j in range(len(toks))]
            ref.extend([[eos] * nk] * (L * (B - len(spec))))
            got = eng_mod._ple_build_ctx_arr(spec, B, L, nk, eos)
            assert np.array_equal(got, np.asarray(ref, dtype=np.int64)), (nk, L)


def test_fast_decode_begin_and_chain_complete_exact():
    """Bit-exact parity for fast _decode_begin, _chain_inputs, Alloc.advance, and _chain_complete across G=8 B=24."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    for k, k_ng in ((3, 2), (2, 2), (1, 2), (3, 3)):
        L = k + 1
        G, B, tp = 8 if k == 3 and k_ng == 2 else 2, 24 if k == 3 and k_ng == 2 else 4, 4
        ecfg = SimpleNamespace(
            mtp_k=k, pad_token=0, num_slots=48, slots_per_request=1, kv_shards=2, kv_sink=True,
            num_blocks=512, snapshot_bank=0, tp=tp, decode_buckets=(B,), context_buckets=(16384,),
            impls={},
        )
        cfg = SimpleNamespace(ngram_size=k_ng + 1, eos_token_id=2)
        allocs = [Alloc(ecfg, cfg, group=g) for g in range(G)]

        eng = Engine.__new__(Engine)
        eng.ecfg, eng.cfg = ecfg, cfg
        eng.n_groups, eng.own, eng.world = G, 0, G * tp
        eng.dev = torch.device("cpu")
        eng._hold = []
        eng.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        eng.state = SimpleNamespace(allocs=allocs)

        # Build full batches (including short-draft requests on group 0).
        batches = []
        for g in range(G):
            bg = []
            for b in range(B):
                r = allocs[g].new_request()
                r.seq_len = 30 + b * 5
                allocs[g].ensure_blocks(r, r.seq_len + 64)
                r.next_tok = 1000 + g * 100 + b
                nd = (b % (k + 1)) if (g == 0 and b < k + 1) else k
                r.drafts = [2000 + g * 100 + b * 4 + j for j in range(nd)]
                r.ngram_ctx = [50 + m for m in range(k_ng)]
                bg.append(r)
            batches.append(bg)

        B_got, C_got, rows = eng._decode_begin(batches, B=None, C=None)
        assert B_got == B and C_got == 16384 and len(rows) == B
        for b, (r, toks) in enumerate(rows):
            want_toks = ([r.next_tok] + list(r.drafts)
                         + [(r.drafts or [r.next_tok])[-1]] * (k - len(r.drafts)))[:L]
            assert toks == want_toks

        # Verify shared block triggers AssertionError in fast _decode_begin.
        r_chk = batches[0][0]
        shared_blk = r_chk.blocks[r_chk.seq_len // 32]
        allocs[0].refs[shared_blk] = 2
        with pytest.raises(AssertionError, match="write to shared block"):
            eng._decode_begin(batches, B=B, C=16384)
        allocs[0].refs[shared_blk] = 1

        # Verify monkeypatched instance assert_writable is still called.
        aw_calls = []
        orig_aw = allocs[0].assert_writable
        allocs[0].assert_writable = lambda *a: (aw_calls.append(a[0].rid), orig_aw(*a))
        eng._decode_begin(batches, B=B, C=16384)
        assert len(aw_calls) == B
        del allocs[0].assert_writable

        # Verify _chain_inputs matches reference exactly (with mixed None / forced / negative accept).
        acc_own = [None if b % 3 == 0 else (b % (k + 2)) - 1 for b in range(B)]
        ci = eng._chain_inputs(batches[0], B, acc_own)
        want_dr = [(list(r.drafts) + [(r.drafts or [r.next_tok])[-1]] * (k - len(r.drafts)))[:k] for r in batches[0]]
        assert torch.equal(ci["drafts"], torch.tensor(want_dr, dtype=torch.int32).reshape(B, k))
        assert torch.equal(ci["ndrafts"], torch.tensor([len(r.drafts) for r in batches[0]], dtype=torch.int64))
        assert torch.equal(ci["acc_force"], torch.tensor(
            [-1 if a is None else max(0, int(a)) for a in acc_own], dtype=torch.int64))

        # Construct synthetic chain.out covering exact + forced acceptance for every a in 0..k.
        row_w = B * L + B + k * B
        raw = torch.zeros((G * tp, row_w), dtype=torch.int32)
        accept = [[None if (g + b) % 2 == 0 else (b % (k + 1)) for b in range(B)] for g in range(G)]
        expected_out = []
        expected_state = []
        for g in range(G):
            og_exp = []
            for b, r in enumerate(batches[g]):
                nd = len(r.drafts)
                f = accept[g][b]
                a = max(0, min(int(f), nd)) if f is not None else min(nd, (g + b) % (k + 1))
                y = [3000 + g * 100 + b * 4 + j for j in range(L)]
                if f is None:
                    for j in range(a):
                        y[j] = r.drafts[j]
                    if a < nd:
                        y[a] = r.drafts[a] + 77
                for j in range(L):
                    raw[g * tp, b * L + j] = y[j]
                raw[g * tp, B * L + b] = a
                nxt_dr = [4000 + g * 100 + i * B + b for i in range(k)]
                for i in range(k):
                    raw[g * tp, B * L + B + i * B + b] = nxt_dr[i]
                og_exp.append(list(r.drafts[:a]) + [y[a]])
                committed = [r.next_tok] + list(r.drafts[:a])
                expected_state.append((
                    r, r.seq_len + len(committed), list(r.tokens) + committed,
                    (list(r.ngram_ctx) + committed)[-k_ng:], a + 1, y[a], nxt_dr, nd, a,
                ))
            expected_out.append(og_exp)

        eng._finish = lambda env, name, **kw: env[name]
        got_out = eng._chain_complete(dict(env={"chain.out": raw}, batches=batches, B=B, C=16384, L=L,
                                           accept=accept, fwd=None))
        assert got_out == expected_out
        for r, sl, toks, ng, g1a, ntok, drs, nd, a in expected_state:
            assert r.seq_len == sl and r.tokens == toks and r.ngram_ctx == ng
            assert r.g1_acc == g1a and r.next_tok == ntok and r.drafts == drs
            assert r.n_drafted == nd and r.n_accepted == a
        assert eng.stats["verify_rows"] == G * B
        assert eng.stats["drafted"] == sum(x[7] for x in expected_state)
        assert eng.stats["accepted"] == sum(x[8] for x in expected_state)

        # Verify monkeypatched instance alloc.advance is still called.
        adv_calls = []
        orig_adv = allocs[0].advance
        allocs[0].advance = lambda r_, t_: (adv_calls.append(r_.rid), orig_adv(r_, t_))
        raw_zero = raw.clone()
        raw_zero[:, B * L:B * L + B] = 0
        eng._chain_complete(dict(env={"chain.out": raw_zero}, batches=batches, B=B, C=16384, L=L,
                                 accept=[[0] * B for _ in range(G)], fwd=None))
        assert len(adv_calls) == B
        del allocs[0].advance
