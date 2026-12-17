"""CPU: plan 48's attribution program pieces against the stages they replace.

1. The prefill MoE (program.py `moe_prefill`, split DP with sequence parallelism) on FP8 experts with the gathered
   kernel emulated (test_moe_prefill_fp8.emulate_gathered), collectives identity (one rank's view): at "op"
   granularity the block cut into router / mapping / experts / combine / shared / epilogue stages gives
   `moe_block`'s output bit for bit, and the own-rows shared expert (moe_shared "torch_own": the routed BF16 output
   to the reduce-scatter, then the whole shared expert on the rank's rows) is the same sum, rounded at the same
   points, so with identity collectives it is bitwise equal too. The same for the weights-stationary routed impl
   "fp8_ws_dq" (ops/moe_wstat.py: its mapping, kernel with touched flags and flagged combine as the stages; kernel
   emulated by test_moe_wstat.emulate_wstat, or in the NKI simulator).
2. The sharded window front (`front_stages`: per window `qsa_sharded.prefill_front_proj`, `_scores`, `_select`, then
   the concatenation) against `prefill_front` per window, with its internals stubbed (projection + cache write,
   context gather, K_S, fused selection): the same calls with the same arguments in the same order, and the same
   outputs. (The NKI-simulated form: test_qsa_front.test_prefill_front_pieces_sim.)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import emulate_gathered
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_prefill_window import _ecfg as window_ecfg

CFG = SimpleNamespace(hidden_size=512, hc_count=4, rms_norm_eps=1e-6)
EL, H, I, IS, T = 8, 512, 256, 128, 256

MOE_KINDS = {
    ("layer", "torch"): ["all_gather", "moe_block", "reduce_scatter"],
    ("op", "torch"): ["all_gather", "moe_router", "moe_map", "moe_experts", "moe_combine", "moe_shared",
                      "moe_epilogue", "reduce_scatter"],
    ("layer", "torch_own"): ["all_gather", "moe_block", "reduce_scatter", "moe_shared", "moe_epilogue"],
    ("op", "torch_own"): ["all_gather", "moe_router", "moe_map", "moe_experts", "moe_combine", "reduce_scatter",
                          "moe_shared", "moe_epilogue"],
}


def _moe_weights(H, I):
    w = _fp8_experts(EL, H, I, seed=11)
    g = torch.Generator().manual_seed(12)
    w["gate"] = torch.randn(M.N_EXPERTS, H, generator=g).bfloat16()
    w["gate"][:EL] *= 4  # most rows routed to the local experts
    w["expert_start"] = 0
    w.update(sh_gate=(torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16(),
             sh_up=(torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16(),
             sh_down=(torch.randn(IS, H, generator=g) / IS ** 0.5).bfloat16(),
             sh_gate_w=torch.randn(1, H, generator=g).bfloat16())
    return w


def _moe_case(monkeypatch, kernel, H, I, T, routed="fp8"):
    if routed == "fp8_ws_dq":  # kernel: a stand-in for the wrapped ws_dq kernel (kern[grid](*args))
        monkeypatch.setattr(M._WSTAT, "_KERNELS", {"ws_dq": kernel})
    else:
        monkeypatch.setattr(M, "_GATHERED_FP8", {2: kernel})
    monkeypatch.setattr(P, "_all_gather", lambda x, scope="tp": x)
    monkeypatch.setattr(P, "_reduce_scatter", lambda x, scope="world": x)
    w = _moe_weights(H, I)
    g = torch.Generator().manual_seed(13)
    x = torch.randn(T, H, generator=g).bfloat16()
    live = torch.ones(T)
    live[3 * T // 4:] = 0.0  # an idle group's rows: no routed work
    want = M.moe_block(x, w, "torch_topk_first", routed, "torch", live=live)
    assert float(want.float().abs().mean()) > 0
    for (gran, shared), kinds in MOE_KINDS.items():
        ecfg = EngineConfig(layers=(0,), tp=4, ep=8, world=8, dp_mode="split",
                            tp_collective="reduce_scatter_all_gather", prefill_buckets=(T,), context_buckets=(2048,),
                            granularity=gran, impls=dict(DEFAULT_IMPLS, moe_routed=routed, moe_shared=shared))
        b = P._Builder(ecfg, CFG, "prefill")
        assert b.moe_split == (gran == "op") and b.moe_own == (shared == "torch_own")
        b.moe_prefill("L0", 0, 0)
        assert [s.kind for s in b.st] == kinds, (gran, shared, [s.kind for s in b.st])
        env = {"L0.mx": x, "w.L0.moe": w, "moe_live": live, "positions": torch.arange(T), "tp_rank": torch.tensor([0])}
        for s in b.st:
            assert all(r in env for r in s.reads), (s.name, [r for r in s.reads if r not in env])
            s.fn(env)
            assert all(n in env for n in s.writes), s.name
        assert torch.equal(env["L0.my"], want), (gran, shared)
        if routed == "fp8_ws_dq" and gran == "op":
            assert "L0.moe.flags" in env and env["L0.moe.parts"].shape[0] == 2 * (T + 2)


def test_moe_split_and_own_rows_match_moe_block(monkeypatch):
    _moe_case(monkeypatch, emulate_gathered, H, I, T)


def test_moe_split_simulator(monkeypatch):
    """The same with plan 15's kernel in the NKI CPU simulator at the real H = 2560, I = 640 (task image)."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import _sim

    _moe_case(monkeypatch, _sim, M.HIDDEN, M.INTER, 128)


def test_moe_split_ws_dq_matches_moe_block(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_wstat import _EmuKernel

    _moe_case(monkeypatch, _EmuKernel(), H, I, T, routed="fp8_ws_dq")


def test_moe_split_ws_dq_simulator(monkeypatch):
    """The same with the ws_dq kernel in the NKI CPU simulator at the real H = 2560, I = 640 (task image)."""
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_wstat import _sim

    class SimKernel:
        def __getitem__(self, grid):
            return lambda *args: _sim(args)

    _moe_case(monkeypatch, SimKernel(), M.HIDDEN, M.INTER, 256, routed="fp8_ws_dq")


def test_own_rows_needs_split_sequence_parallel():
    ecfg = EngineConfig(layers=(0,), tp=4, ep=4, world=4, dp_mode="replicate", prefill_buckets=(T,),
                        context_buckets=(2048,), impls=dict(DEFAULT_IMPLS, moe_routed="fp8", moe_shared="torch_own"))
    with pytest.raises(AssertionError):
        P._Builder(ecfg, CFG, "prefill").moe_prefill("L0", 0, 0)


# ----------------------------------------------------------------------------- the sharded window front
D, NB = 16, 4


def _front_stubs(monkeypatch, calls):
    def project_write(x, w, cache, rope_tab, positions, pos, lbt, kv_shard, tvalid, g_first, n_groups, seq_end,
                      defer_kv=False):
        assert not defer_kv  # qsa_front "window" here (kv_once: test_prefill_window / test_pd_export)
        calls.append(("proj", positions.clone(), lbt.clone(), tvalid.clone(), g_first.clone(), int(n_groups),
                      seq_end.clone()))
        cache["comp"] += (positions.float().mean() + kv_shard.float()).view(1, 1)  # read back by the context gather
        xf = x.float()
        return (xf * 2).bfloat16(), (xf * 3).bfloat16(), xf.view(x.shape[0], 4, -1).bfloat16()

    def gather_context(comp, lbt):
        calls.append(("ctx", lbt.clone()))
        return (comp + lbt.float().sum()).view(1, -1, D).bfloat16()

    def scores_nki(q_idx, ctx):
        calls.append(("ks",))
        return (q_idx.float().sum(1) @ ctx[0].float().t()).view(1, q_idx.shape[0], -1)

    def select_fused(scores, pos, kv_shard, tp_rank, ag, ag_tp, local="local"):
        calls.append(("sel", pos.clone(), local))
        return (scores * (pos[..., None] + 1) + kv_shard + 10 * tp_rank).bfloat16()

    monkeypatch.setattr(qsa_sh, "_project_write", project_write)
    monkeypatch.setattr(qsa_sh.Q, "gather_context", gather_context)
    monkeypatch.setattr(qsa_sh, "front_scores_nki", scores_nki)
    monkeypatch.setattr(qsa_sh, "select_fused", select_fused)
    monkeypatch.setattr(qsa_sh, "fused_ok", lambda T, NL: True)
    monkeypatch.setattr(qsa_sh, "dense", lambda C: False)


@pytest.mark.parametrize("sel", ["nki", "nki_pf"])
def test_front_stages_match_prefill_front(monkeypatch, sel):
    """The front stages = per-window prefill_front, call for call; select "nki_pf" reaches select_fused as K_A'
    ("local_pf") on both paths."""
    ecfg = window_ecfg("op")
    ecfg.impls["qsa_select"] = sel
    monkeypatch.setattr(qsa_sh, "PF_MIN_C", 0)  # the stubs' context is tiny: no bucket route to K_A here
    TW, W = ecfg.prefill_window, ecfg.prefill_buckets[0] // ecfg.prefill_window
    Tt = TW * W
    b = P._Builder(ecfg, CFG, "prefill")
    assert b.front_split and qsa_sh.front_split_ok(sel, "torch") and not qsa_sh.front_split_ok("torch", "torch")
    b.front_stages("L1", 1)
    assert [s.kind for s in b.st] == ["qsa_proj", "qsa_scores", "qsa_select"] * W + ["qsa_cat"]
    g = torch.Generator().manual_seed(5)
    x = torch.randn(Tt, 4 * D, generator=g).bfloat16()
    comp0 = torch.randn(NB * 8, D, generator=g)
    base = {"L1.ax": x, "w.L1.qsa": {}, "rope_tab": torch.zeros(1), "kv_shard": torch.tensor([1]),
            "tp_rank": torch.tensor([2]), "positions": torch.cat([torch.arange(TW) + 1000 * w for w in range(W)]),
            "seq_end": torch.tensor([1000 * w + TW - 7 * w for w in range(W)]),
            "block_table": torch.arange(W * NB, dtype=torch.int32).view(W, NB)}
    want_calls, got_calls = [], []
    _front_stubs(monkeypatch, want_calls)
    cache_w = {"comp": comp0.clone()}
    outs = [qsa_sh.prefill_front(x[w * TW:(w + 1) * TW], {}, cache_w, base["rope_tab"],
                                 base["positions"][w * TW:(w + 1) * TW], base["seq_end"][w:w + 1],
                                 base["block_table"][w], base["kv_shard"], ag=P._ag_kv, select_impl=sel,
                                 scores_impl="torch", tp_rank=base["tp_rank"], ag_tp=P._ag_tp) for w in range(W)]
    want = [torch.cat([o[k] for o in outs], 0 if k < 2 else 1) for k in range(4)]
    _front_stubs(monkeypatch, got_calls)
    env = dict(base, **{"qsa_cache.L1": {"comp": comp0.clone()}})
    for s in b.st:
        assert all(r in env for r in s.reads), (s.name, [r for r in s.reads if r not in env])
        s.fn(env)
    got = [env[f"L1.{n}"] for n in ("q", "gate", "groups", "valid")]
    for a, c in zip(want, got):
        assert a.shape == c.shape and torch.equal(a, c)
    assert torch.equal(cache_w["comp"], env["qsa_cache.L1"]["comp"])
    # the same calls in the same order: per window proj / ctx / ks / sel
    assert [c[0] for c in want_calls] == [c[0] for c in got_calls] == ["proj", "ctx", "ks", "sel"] * W
    order = lambda cs, k: [c for c in cs if c[0] == k]  # noqa: E731
    for k in ("proj", "ctx", "ks", "sel"):
        assert len(order(want_calls, k)) == len(order(got_calls, k)) == W
        for a, c in zip(order(want_calls, k), order(got_calls, k)):
            assert all(torch.equal(u, v) if isinstance(u, torch.Tensor) else u == v for u, v in zip(a, c)), k
    assert {c[2] for c in want_calls + got_calls if c[0] == "sel"} == {qsa_sh.SELECT_LOCAL[sel]}


def test_pf_route_by_context_bucket(monkeypatch):
    """K_A' ("local_pf") only at context buckets C >= PF_MIN_C (kv_shards 2: NL = C / 8); K_A stays K_A."""
    monkeypatch.setattr(qsa_sh, "KV_SHARDS", 2)
    assert qsa_sh.pf_route("local_pf", 8192 // 8) == "local" and qsa_sh.pf_route("local_pf", 16384 // 8) == "local_pf"
    assert qsa_sh.pf_route("local_pf", 131072 // 8) == "local_pf" and qsa_sh.pf_route("local", 131072 // 8) == "local"
