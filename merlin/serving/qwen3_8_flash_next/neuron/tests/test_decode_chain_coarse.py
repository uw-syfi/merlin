"""CPU tests for Track C Deliverable 1 & 3 (neuron side):
  1. Coarser decode_chain granularities ('block_mtp', 'block8', 'block12'): region counts, template sharing,
     stage closure, split-DP head cut preservation, and B03-unique NKI instance tags per region (MoE v2/v2g,
     GDN G1, QSA front/back).
  2. DirectAOT composition across shared coarse-block templates (1 compile across 5 shared regions, 100% fast hits).
  3. Engine.warmup skipping dead non-chain ('decode', L) + ('mtp_decode', 1) compilations when decode_chain is active
     (and FLASHNEXT_WARMUP_NONCHAIN=1 opt-in restore).
  4. decode_lookahead.prepare steady-state device-tensor caching + input_digests compatibility.
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
import sys
import types
from types import SimpleNamespace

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
        ("block_mtp", 17, 7, 11),
        ("block8", 11, 7, 5),
        ("block12", 9, 7, 3),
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


def test_direct_aot_composes_with_block8_shared_templates():
    """5 shared 8-layer-style middle regions under DirectAOT compile ONCE and hit 100% fast_hits on step 2+."""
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


def test_warmup_skips_dead_nonchain_graphs_by_default(monkeypatch):
    """Engine.warmup with decode_chain set compiles ONLY (decode_chain, L) by default (skips dead non-chain
    ('decode', L) and ('mtp_decode', 1) NEFFs); FLASHNEXT_WARMUP_NONCHAIN=1 restores them."""

    def run_warmup(decode_chain, env_val):
        if env_val is None:
            monkeypatch.delenv("FLASHNEXT_WARMUP_NONCHAIN", raising=False)
        else:
            monkeypatch.setenv("FLASHNEXT_WARMUP_NONCHAIN", env_val)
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

    assert run_warmup("block8", None) == [(prog.CHAIN_PHASE, 4)]
    assert run_warmup("block8", "1") == [("decode", 4), ("mtp_decode", 1), ("mtp_decode", 1), ("mtp_decode", 1),
                                         (prog.CHAIN_PHASE, 4)]
    assert run_warmup(None, None) == [("decode", 4), ("mtp_decode", 1), ("mtp_decode", 1), ("mtp_decode", 1)]


def test_decode_lookahead_prepare_cache_and_input_digests():
    """Steady-state prepare() reuses device static tensors (0 _decode_static / _h2d calls); composition/block changes
    invalidate; input_digests clears cache and still records exact matching digests across cache hits."""
    eng = Engine.__new__(Engine)
    eng.own = 0
    eng.n_groups = 2
    eng.dev = torch.device("cpu")
    eng._hold = []
    eng.ecfg = SimpleNamespace(decode_chain="block8", mtp_k=3, decode_buckets=(16,), context_buckets=(16384, 65536))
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
