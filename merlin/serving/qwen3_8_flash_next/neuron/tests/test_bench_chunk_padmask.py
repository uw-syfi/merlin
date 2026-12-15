"""CPU: bench_chunk_padmask (plan 70, the chunk back gap): the cases' window compositions (j299's step trace), the host
trip counts (j300's composition at 262k: 304 / 304 per program, both halves), the regions' argument plumbing on the
simulated union kernels (the split bucket's h0 / h1 and the one-pass back: "rows" bit for bit "wt", "none" = "wt" on
full windows, the masked arms' real rows pad-invariant), and the parent's summary (GO / KILL / bits)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_chunk_padmask as B  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_union_pd as TU  # noqa: E402


@pytest.fixture
def ks2():
    prev = SH.KV_SHARDS
    SH.configure(2)
    yield
    SH.configure(prev)


def test_case_windows():
    for C in B.CASES:
        for case in B.CASES[C]:
            ws = B.case_windows(C, case)
            assert len(ws) == 4 and all(0 < n <= B.WINDOW for _, _, n in ws), (C, case)
            assert all(st + B.WINDOW <= C for _, st, _ in ws), (C, case)          # inside the bucket
    assert B.case_windows(262144, "ctx12800")[-1] == (0, 12800 - 512, 512)       # last row 12,799
    assert B.case_windows(262144, "end")[0] == (0, 262144 - 2048 - 3, 512)        # j289 / j300's rows
    p = B.case_windows(262144, "partial")                                         # j299 step 45606 chip 3
    assert sum(n for _, _, n in p) == 1952 and {r for r, _, _ in p} == {0, 1}
    assert p[2][1] + p[2][2] == 214944 and p[1][1] + 512 == p[2][1]


def test_host_trips_match_j300_composition(ks2):
    """j300's composition (one request ending at C - 3, the same seeds): the trips per program of both halves, masked =
    unmasked (full windows); a partial window's mask drops trips."""
    inp = B.case_inputs(262144, "end", 0, 0)
    assert bool(inp["real"].all())
    un = B.host_trips(inp, 262144, 0, False)
    assert un == [dict(trips=[304, 288], padded=304), dict(trips=[301, 290], padded=304)], un
    assert B.host_trips(inp, 262144, 0, True) == un
    inp = B.case_inputs(262144, "partial", 0, 0)
    un, ma = B.host_trips(inp, 262144, 0, False), B.host_trips(inp, 262144, 0, True)
    assert sum(sum(h["trips"]) for h in ma) < sum(sum(h["trips"]) for h in un)


def _fake_rank():
    ag = lambda t: torch.cat([t] * 2, 0)  # noqa: E731 - the KV pair's stand-ins (the engine's arithmetic)
    rs = lambda t: t[: t.shape[0] // 2] * 1.0  # noqa: E731
    return SimpleNamespace(S=SH, ag=ag, rs=rs, compile=lambda f: f)


@pytest.mark.parametrize("C,T,Tw", [(262144, 80, 40), (32768, 160, 40)])
def test_regions_rows_equal_wt(ks2, monkeypatch, C, T, Tw):
    """The bench's regions as the rank calls them (argument order included), simulated kernels: the masked arms bit
    for bit each other; on full windows "none" too; with partial windows "none" differs and the masked arms' real
    rows stay the same under another pad selection."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    W = T // Tw
    reg = B.make_regions(_fake_rank(), Tw, W)
    inp = B.case_inputs(C, "end", 1, 1, T, Tw)
    k, v = B.host_pools(inp["nblk"], 1)
    sh = torch.tensor([1])
    split = SH.union_pd_split(C)

    def run(arm, groups, se):
        x = () if arm == "none" else (se,)
        if split:
            r0 = reg[f"h0_{arm}"](inp["q"], groups, k, v, inp["pos"], inp["bt"], sh, *x)
            return reg[f"h1_{arm}"](*r0, inp["gate"], groups, k, v, inp["pos"], inp["bt"], sh, inp["o_w"], *x)
        return reg[f"p_{arm}"](inp["q"], inp["gate"], groups, k, v, inp["pos"], inp["bt"], sh, inp["o_w"], *x)

    out = {arm: run(arm, inp["groups"], inp["se"]) for arm in B.ARMS}
    assert CK.bits_equal(out["rows"], out["wt"]) and CK.bits_equal(out["none"], out["wt"])
    n = [Tw, 13] if W == 2 else [Tw, 31, 7, 0]
    se = torch.tensor([inp["pos"][w * Tw] + n[w] for w in range(W)])
    real = torch.cat([torch.arange(Tw) < x for x in n])
    other = B.case_inputs(C, "end", 1, 1, T, Tw, seed=97)["groups"]
    g_b = torch.where(real.view(1, T, 1), inp["groups"], other)
    out = {arm: run(arm, inp["groups"], se) for arm in B.ARMS}
    assert CK.bits_equal(out["rows"], out["wt"])
    assert CK.bits_equal(run("rows", g_b, se)[real], out["rows"][real])
    ops = "s" if split else "p"
    a = reg[f"ops_wt_{ops}"](inp["groups"], inp["pos"], inp["bt"], sh, se)
    assert CK.bits_equal(reg[f"ops_rows_{ops}"](inp["groups"], inp["pos"], inp["bt"], sh, se), a)
    assert a.shape[-1] == (C // 16 if split else C // 8)                            # the masked width per region


def _rank(r, wt, rows, none, full=True, bits=True, ops=(8.0, 0.4, 0.1)):
    def t(ms):
        return {"median_ms": ms, "launches": [ms / 2, ms / 2]}
    case = dict(timing={"none": t(none), "wt": t(wt), "rows": t(rows)}, full_windows=full, wins=[],
                trips={"masked": [], "unmasked": []}, bitwise={"rows_vs_wt": bits, "none_vs_wt": full})
    c262 = {c: dict(case, full_windows=(c != "partial")) for c in B.CASES[262144]}
    c262["partial"]["timing"] = dict(c262["partial"]["timing"], ops_wt={"median_ms": ops[0], "launches": [ops[0]]},
                                     ops_rows={"median_ms": ops[1], "launches": [ops[1]]},
                                     ops_none={"median_ms": ops[2], "launches": [ops[2]]})
    return dict(rank=r, errors=[], cases={"262144": c262}, self_test={"pad_mask": {"wt": "bitwise"}})


def test_summary_verdicts():
    S = B.summarize([_rank(r, 23.4, 12.0, 11.4) for r in range(4)], (262144,))
    assert S["verdict"] == "GO" and not S["fail"], S
    e = S["timing"]["262144_ctx199680"]
    assert e["wt-none"] == 12.0 and e["wt-rows"] == 11.4 and e["rows-none"] == 0.6
    assert e["in_pred"] == dict(none=True, wt=True, wt_none=True, rows_none=True, wt_rows=True)
    assert S["timing"]["262144_partial"]["ops_wt-ops_none"] == 7.9
    assert B.summarize([_rank(r, 12.0, 11.9, 11.4) for r in range(4)], (262144,))["verdict"] == "KILL (not the mask)"
    assert B.summarize([_rank(r, 23.4, 12.0, 11.4, bits=False) for r in range(4)], (262144,))["verdict"] == \
        "KILL (bits)"
    S = B.summarize([_rank(r, 23.4, 20.0, 11.4) for r in range(4)], (262144,))
    assert S["verdict"] == "between"
    ranks = [_rank(r, 23.4, 12.0, 11.4) for r in range(4)]
    ranks[2]["self_test_failed"] = "RuntimeError: pad mask self-test failed (form 'rows' ...)"
    S = B.summarize(ranks, (262144,))
    assert S["verdict"] == "KILL (self-test)" and any("self-test" in f for f in S["fail"])
    S = B.summarize([dict(rank=r, errors=["no rank file"]) for r in range(4)], (262144,))
    assert S["verdict"] is None and S["fail"]
