"""Plan 49: padded rows must not change a real row's routed-expert sum.

The FP8 routed kernels accumulate a token's experts in fp32 in an order fixed by the expert schedule of ALL rows of
the call: `moe_gathered_fp8` (prefill) hands blocks to its two programs alternately in expert order, and
`moe_active_fp8_tkg` (decode) hands active-list positions to them alternately. A padded row (a chunk's pad tail, a
decode batch's padding requests) that adds an expert block or an active expert between a real row's experts
regroups that row's sum, and the padded rows compute on memory nobody owns (stale KV past seq_end, the NULL block,
scratch slot 0), so on device the greedy ids depended on stale pool contents and drifted between processes (j190).
The engine now passes `moe_live` = 0.0 for every padded row in every phase (`program.moe_live_rows`).

On the host the kernels run through their torch transcriptions (`emulate_gathered`, `emulate_kernel`: the same
schedules and fp32 running sums), which show the regrouping (control) and that the mask removes it. None of this
runs the NKI kernels; the device probe (bench/probe_decode_stale.py) does.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_pad_rows.py
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_host_overhead import E, fake_engine  # noqa: F401
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import emulated  # noqa: F401

EL, H, I, ES = 8, 256, 128, 8  # local experts ES .. ES + 7 of the 512
FAR = list(range(100, 110))     # global ids on no local expert


def _routing(n_real: int, T: int, pad_local, seed: int = 0):
    """Real rows on local experts ES, ES + 2, ES + 4 (+ 7 non-local ids); padded rows on `pad_local` (+ non-local)."""
    tid = torch.empty(T, M.TOP_K, dtype=torch.long)
    for t in range(T):
        loc = [ES, ES + 2, ES + 4] if t < n_real else list(pad_local)
        tid[t] = torch.tensor(loc + FAR[: M.TOP_K - len(loc)])
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=torch.Generator().manual_seed(seed)), -1)
    return tw, tid


def _x(T: int, n_real: int, pad_seed: int):
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(7))
    x[n_real:] = torch.randn(T - n_real, H, generator=torch.Generator().manual_seed(pad_seed)) * 3
    return x.bfloat16()


def _fp32_sum(kind, x, tw, tid, w):
    """The kernel's fp32 result (its programs' partials summed, before the final rounding to x.dtype)."""
    if kind == "gathered":
        return M._GATHERED_FP8[2](*M.gathered_fp8_inputs(x, tw, tid, w, ES, rows=32)).view(2, x.shape[0], H).sum(0)
    return M._ACTIVE_FP8[2](*M.fp8_active_inputs(x, tw, tid, w, ES)).sum(0).t()


@pytest.mark.parametrize("kind,T,n_real", [("gathered", 128, 40), ("gathered", 256, 56), ("active", 4, 1),
                                           ("active", 16, 5)])
def test_padded_rows_regroup_real_rows_without_the_mask(emulated, kind, T, n_real):  # noqa: F811
    """Control: padded rows on local expert ES + 1 (between the real rows' experts ES, ES + 2, ES + 4) vs on no local
    expert change the real rows' fp32 sums (same real inputs, same real routing): the extra block / active expert
    moves ES + 2 and ES + 4 to the other program, so a real row's three terms are added in another grouping. After
    the final BF16 rounding most such differences vanish; the rest flip an output ulp, which 48 layers and the
    greedy argmax then carry (j190: 8% of greedy ids)."""
    w = _fp8_experts(EL, H, I, seed=1)
    tw_a, tid_a = _routing(n_real, T, [ES + 1])
    tw_b, tid_b = _routing(n_real, T, [])
    a = _fp32_sum(kind, _x(T, n_real, 1), tw_a, tid_a, w)[:n_real]
    b = _fp32_sum(kind, _x(T, n_real, 2), tw_b, tid_b, w)[:n_real]
    assert not torch.equal(a, b)
    assert (a - b).abs().max() <= 1e-6 * b.abs().max()  # a regrouping (fp32 rounding), not a different value


@pytest.mark.parametrize("routed,T,n_real", [(M.routed_gathered_fp8, 128, 40), (M.routed_gathered_fp8, 256, 24),
                                             (M.routed_active_fp8, 4, 1), (M.routed_active_fp8, 16, 5)])
def test_masked_padded_rows_leave_real_rows_bitwise(emulated, routed, T, n_real):  # noqa: F811
    """With the padded rows' weights zeroed (moe_block's `live`), the real rows' result is bitwise the same whatever
    the padded rows' inputs and routing, and the same as with no padded routing at all."""
    w = _fp8_experts(EL, H, I, seed=1)
    kw = dict(rows=32) if routed is M.routed_gathered_fp8 else {}
    live = (torch.arange(T) < n_real).float()
    outs = []
    for pad_local, seed in (([ES + 1], 1), ([ES + 1, ES + 3, ES + 5, ES + 6, ES + 7], 2), ([], 3), ([ES], 4)):
        tw, tid = _routing(n_real, T, pad_local)
        outs.append(routed(_x(T, n_real, seed), tw * live[:, None], tid, w, ES, **kw)[:n_real])
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


def _block_weights(seed: int = 3):
    w = _fp8_experts(EL, H, I, seed=seed)
    g = torch.Generator().manual_seed(seed)
    gate = torch.randn(M.N_EXPERTS, H, generator=g) * 0.05
    gate[ES:ES + EL] *= 8  # the local experts win most rows' top-10
    return dict(w, gate=gate.bfloat16(), expert_start=ES)


@pytest.mark.parametrize("T,n_real", [(128, 40), (16, 3)])
def test_moe_block_live_mask_isolates_real_rows(emulated, T, n_real):  # noqa: F811
    """moe_block end to end (router + FP8 routed): with `live` the real rows are bitwise independent of the padded
    rows' inputs (so of their routing); the unmasked block's padded rows do take local experts."""
    w = _block_weights()
    live = (torch.arange(T) < n_real).float()
    outs = [M.moe_block(_x(T, n_real, s), w, "torch_topk_first", "fp8", live=live)[:n_real] for s in (1, 2, 3)]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])
    _, tid, _ = M.IMPLS["moe_router"]["torch_topk_first"](_x(T, n_real, 1), w["gate"])
    local = (tid[n_real:] >= ES) & (tid[n_real:] < ES + EL)
    assert bool(local.any())  # without the mask they would enter the expert schedule


def test_moe_live_rows_layouts():
    """One value per MoE row in world_gather_rows order; a group's first n rows are 1.0."""
    one = prog.Layout(8, 8, False)
    assert prog.moe_live_rows(one, [3], 8).tolist() == [1.0] * 3 + [0.0] * 5
    assert prog.moe_live_rows(one, [True], 4).tolist() == [1.0] * 4
    assert prog.moe_live_rows(one, [False], 4).tolist() == [0.0] * 4
    split = prog.Layout(4, 2, True)  # dp 2 x tp 2
    want = [1.0, 1.0, 0.0, 0.0] + [1.0, 0.0, 0.0, 0.0]
    assert prog.moe_live_rows(split, [2, 1], 4).tolist() == want  # sliced (4 % 2 == 0): group-major
    g0, g1 = [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]
    assert prog.moe_live_rows(split, [2, False], 3).tolist() == g0 * 2 + g1 * 2  # dup: tp copies of each group
    assert prog.moe_live_rows(split, [2, False], 3, unique=True).tolist() == g0 + g1  # deduplicated block
    assert prog.moe_live_rows(split, [True, False], 3).tolist() == [1.0] * 6 + [0.0] * 6  # round 10's form


def _step_engine(E):  # noqa: F811
    eng = fake_engine(E, num_blocks=4097)
    eng.ecfg.__dict__.update(mtp=False, mtp_k=0, decode_buckets=(4, 8, 16), prefill_buckets=(512, 1024),
                             context_buckets=(16384, 65536))
    eng.lay = prog.Layout(8, 8, False)
    eng.world, eng.stats = 8, {"drafted": 0, "accepted": 0, "verify_rows": 0}
    seen = []

    def run_regions(key, inputs, keep=False, hold=()):
        seen.append((key, inputs))
        return {}

    eng.run_regions = run_regions
    eng._finish = lambda env, name, **k: torch.zeros(k["rows"], dtype=torch.int32)
    return eng, seen


def test_steps_mask_the_padded_rows(E):  # noqa: F811
    """prefill_step: the chunk's tokens live, its pad tail not; decode_step: the real requests' rows live, the
    padding requests' rows not."""
    eng, seen = _step_engine(E)
    al = eng.state.allocs[0]
    reqs = []
    for i in range(3):
        r = al.new_request()
        r.ngram_ctx = [5, 6]
        reqs.append(r)
    eng.prefill_step([(reqs[0], list(range(300)))], follow=[None])
    key, inp = seen[-1]
    assert key == ("prefill", 1) and inp["moe_live"].tolist() == [1.0] * 300 + [0.0] * 212
    for r in reqs[1:]:
        eng.prefill_step([(r, list(range(40)))], follow=[None])
    eng.decode_step([reqs])
    key, inp = seen[-1]
    assert key == ("decode", 1) and inp["moe_live"].tolist() == [1.0] * 3 + [0.0]
    assert inp["slots"].tolist()[3] == 0  # the padding request: scratch slot 0


def test_run_regions_default_mask_is_all_live(E, monkeypatch):  # noqa: F811
    """A forward without `moe_live` (warm-up, calibration, decode_bench) gets an all-ones mask of its row count, in
    every phase."""
    eng, _ = _step_engine(E)
    del eng.run_regions
    got = {}
    monkeypatch.setattr(E.prog, "run_region_list", lambda regs, env, *a, **k: got.setdefault("env", env) and 0)
    eng.static_env, eng.timing, eng.progress, eng._release = {}, None, None, {}
    eng.region_trace = None  # Engine.__init__ sets it (run_regions reads it); this stub skips __init__
    eng.sync_every, eng.prefill_sync_every, eng.prefill_wait_lag = 24, 1, 4
    eng.ecfg.__dict__.update(granularity_for=lambda phase: "block")
    eng.regions = lambda key, g=None, extra=(): []  # Engine.regions(key, granularity, extra)
    for phase, n in (("prefill", 512), ("decode", 4), ("mtp_decode", 8)):
        got.clear()
        eng.run_regions((phase, 1), {"positions": torch.zeros(n, dtype=torch.int64)}, keep=True)
        assert got["env"]["moe_live"].tolist() == [1.0] * n
