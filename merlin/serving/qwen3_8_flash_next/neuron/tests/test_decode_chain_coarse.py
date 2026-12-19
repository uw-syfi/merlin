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


