"""glm-agentx-uc-c32 plan 10: the prefill-only replica of an 8P:8D P/D layout (profile AGENTX_UC_PD_PREFILL,
decode_layout "pd_prefill", `EngineConfig.pd_prefill`) on CPU.

  layout       no decode buckets / decode copies / verify KDA ring (kda_slots = slots = 9: 8 request slots per DP group
               + scratch 0), 16 KDA snapshot slots, the MTP layer loaded without its MoE and filled per chunk
               (`EngineConfig.mtp_fill`); AGENTX_UC_C32 and every other profile unchanged
  ladder       2048 rows at every depth to 1M, the 512 bucket for tails whose context bucket is >= 131,072; every shape
               a planned step can take is warmed; the warm set is 2048 x 8 + 512 x 6 prefill shapes (widest first)
  scheduler    each DP group's chunk is its shortest remaining prefill (ties to the earliest admitted); no decode step
               is ever planned (a prefilled request waits in its slot for the hand-off), the coalescing hold is inert
  self-test    dsa_union_seg (codes 120-122): its cases, own rows, the front check (near ties of the torch front's
               scores only), its watchdog scale; dsa_union_t's case on this profile (2048 x 262,144)

    python3 -m pytest -q tests/test_pd_prefill.py
"""

from __future__ import annotations

import dataclasses
import inspect
import random

import pytest

from merlin.serving.glm5_flash.service import selftest
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

EOS = S.EOS_IDS
PD = "AGENTX_UC_PD_PREFILL"
STRIPED_ARENA = True  # (conftest.py: keep every profile's served arena)


def ecfg(name=PD, mtp: bool = True):
    prof = S.PROFILES[name]
    e = S.engine_config(prof=prof)
    return (dataclasses.replace(e, mtp_k=prof.mtp_k) if mtp else e), prof


def sched(name=PD, coalesce=None, prefix=None):
    e, prof = ecfg(name)
    spec = {"mode": "real", "al": 3.0} if e.dp_spec else None  # (the service's: `S.spec_config()` iff dp_spec)
    return ReplicaScheduler(e, EOS, chunk=prof.chunk, max_rows=prof.rows_per_group, warmed=S.warm_shapes(e),
                            strict=True, spec=spec, continuous=True, coalesce=coalesce, prefix=prefix), e


def add(sc, rid, n_prompt, max_tokens=64):
    sc.apply_events([("add", rid, [1000 + (rid * 7 + i) % 5000 for i in range(n_prompt)], max_tokens, True)])


def test_profile_layout():
    e, prof = ecfg()
    assert e.decode_layout == "pd_prefill" and e.pd_prefill and not e.dp_decode and not e.dp_spec
    assert e.mtp_k == 3 and e.mtp_fill and not ecfg(mtp=False)[0].mtp_fill  # (conftest: GLM_MTP=0 by default)
    assert e.kda_ring == 1 and e.spec_slots == 0 and e.kda_slots == e.slots == 9 and e.kda_snaps == 16
    assert prof.rows_per_group == 8 and prof.replicas == 1 and e.decode_buckets == () and prof.continuous
    assert (e.world, e.tp, e.dp, e.pgroups) == (32, 8, 4, 4) and e.arena_tokens == 90 * 2048 and e.arena_cp == 8
    assert e.prefill_buckets == (2048,) and e.small_prefill == (512,) and e.small_from_ctx == 131072
    assert e.long_chunk_from == 0 and e.huge_chunk_from == 0 and e.cmax == 1048576
    c32, p32 = ecfg("AGENTX_UC_C32")
    assert (e.context_buckets, e.arena_tokens, e.arena_cp, e.cmax) == (c32.context_buckets, c32.arena_tokens,
                                                                      c32.arena_cp, c32.cmax)
    assert prof.host_tier_gb == p32.host_tier_gb and S.prefix_config(e, prof)["snaps"] == 16
    # the colocated layout is unchanged: the verify ring (5 + 3 x 4 KDA slots), the MTP layer with its MoE
    assert c32.decode_layout == "dp" and c32.dp_spec and c32.mtp_fill and not c32.pd_prefill and c32.kda_slots == 17
    for name, p in S.PROFILES.items():  # the latency layout fills its own MTP caches (engine/l64_spec.py)
        if p.decode_layout == "l64":
            assert not S.engine_config(prof=p).mtp_fill, name


def test_engine_loads_no_decode_only_state():
    """The engine's MoE shards take decode copies only with dp_decode (3.19 GB per rank on AGENTX_UC_C32: 3 slots x 42
    MoE layers; the device probe logs the weight bytes); the MTP layer is loaded, allocated and filled under mtp_fill
    (no longer dp_spec alone), its MoE only with the verify (spec.load: ffn=dp_spec), and the MTP fill reads no MoE
    weight; the engine's layout check admits "pd_prefill"."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.engine import spec

    src = inspect.getsource(E.Engine)
    assert "decode_copies=ecfg.dp_decode" in src
    assert src.count("ecfg.mtp_fill") >= 3 and "if ecfg.dp_spec:" not in src and "if self.ecfg.dp_spec:" not in src
    assert '("dp", "pd_prefill", "pd_decode")' in src  # (with plan 11's decode-only layout)
    assert '"ffn"' not in inspect.getsource(spec.r_mtp_fill) and '"ffn"' not in inspect.getsource(spec.mtp_fill)

    class Ck:
        def raw(self, name):
            return torch.ones((spec.D, 2 * spec.D) if name.endswith("eh_proj.weight") else (8,))

    calls = []
    import merlin.serving.glm5_flash.neuron.ops.dsa as dsa
    import merlin.serving.glm5_flash.neuron.ops.moe as moe

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(dsa, "shard_dsa", lambda ck, L, r, t: {"kv_a": torch.zeros(2)})
        mp.setattr(moe, "shard_ffn", lambda *a, **k: calls.append("shard_ffn") or {"w": torch.zeros(2)})
        mp.setattr(moe, "decode_views", lambda w: calls.append("decode_views"))
        assert "ffn" not in spec.shard_mtp(Ck(), 0, 0, 8, 32, ffn=False) and calls == []
        assert "ffn" in spec.shard_mtp(Ck(), 0, 0, 8, 32) and calls == ["shard_ffn"]
        calls.clear()
        e, _ = ecfg()
        eng = type("Eng", (), {})()
        eng.rank, eng.tp_rank, eng.tp, eng.world, eng.ecfg, eng.dev = 0, 0, 8, 32, e, torch.device("cpu")
        spec.load(eng, Ck())
        assert "ffn" not in eng.wm and calls == []  # the prefill-only layout: no MTP MoE (~0.33 GB per rank)
        eng.ecfg = ecfg("AGENTX_UC_C32")[0]
        spec.load(eng, Ck())
        assert "ffn" in eng.wm and calls == ["shard_ffn", "decode_views"]
    finally:
        mp.undo()


def test_chunk_ladder_2048_to_1m():
    """Every full chunk runs 2048 rows at its bucket, at every depth to 1M (no 1024 / 512 long chunks); a step whose
    chunks are at most 512 rows takes the 512 bucket when the context bucket of its end at 512 rows is >= 131,072
    (AgentX stage 1b's rule: ends past 65,536); every shape a step can take is warmed."""
    e, _ = ecfg()
    ws = set(S.warm_shapes(e))
    for s in range(0, e.cmax - 2048 + 1, 2048):
        assert e.prefill_shape([(s, 2048)]) == (2048, e.bucket(e.context_buckets, s + 2048)), s
        assert e.prefill_shape([(s, 2048), (0, 100)]) == (2048, e.bucket(e.context_buckets, s + 2048)), s
    for s, n, want in [(0, 300, (2048, 32768)), (60000, 512, (2048, 65536)), (126976, 512, (512, 131072)),
                       (65024, 512, (2048, 131072)), (65536, 100, (512, 131072)), (130560, 512, (512, 131072)),
                       (131072, 300, (512, 196608)), (261504, 144, (512, 262144)), (262000, 144, (512, 393216)),
                       (262144, 513, (2048, 393216)), (1047552, 512, (512, 1048576)), (1046528, 2048, (2048, 1048576)),
                       (1047000, 1000, (2048, 1048576)), (600000, 2048, (2048, 1048576)),
                       (393216, 511, (512, 524288))]:
        assert e.prefill_shape([(s, n)]) == want, (s, n)
    rnd = random.Random(10)
    for _ in range(4000):  # random multi-group steps (chunk starts at 4-token pools, chunks inside cmax)
        k = rnd.randrange(1, 5)
        ch = []
        for _ in range(k):
            n = rnd.choice([rnd.randrange(1, 513), rnd.randrange(513, 2049), 2048])
            ch.append((4 * rnd.randrange(0, (e.cmax - n) // 4), n))
        T, C = e.prefill_shape(ch)
        assert ("prefill", T, C) in ws and max(n for _, n in ch) <= T, (ch, T, C)
        assert all(s + n <= C for s, n in ch), (ch, T, C)


def test_warm_set_prefill_only():
    e, _ = ecfg()
    ws = S.warm_shapes(e)
    want = {("prefill", 2048, C) for C in e.context_buckets} | {("prefill", 512, C) for C in e.context_buckets
                                                                 if C >= 131072}
    assert len(ws) == len(set(ws)) == 14 and set(ws) == want
    assert ws[0] == ("prefill", 2048, 1048576) and [sh[2] for sh in ws] == sorted((sh[2] for sh in ws), reverse=True)
    from merlin.serving.glm5_flash.service import worker as W

    eng = type("Eng", (), {"ecfg": e, "l64spec": None})()
    assert W.pipeline_launcher(eng) is None  # (no decode step: no pipelined decode launch)


def _remaining(s):
    return s.pre - s.pos


def test_shortest_remaining_first_per_group():
    """8 requests over the 4 DP groups (least-loaded placement: rids 1 and 5 in group 0, ...): every prefill step runs,
    in each group, the request with the fewest prompt tokens left (ties: the earliest admitted), so a short suffix
    overtakes a long prefill in its group; the colocated profile's round-robin pick runs group 0's head first."""
    sc, e = sched()
    lens = {1: 60000, 2: 3000, 3: 9000, 4: 2049, 5: 3000, 6: 60000, 7: 9000, 8: 4000}
    for rid, n in lens.items():
        add(sc, rid, n)
    assert [[s.rid for s in g] for g in sc.groups] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    first = sc.plan()
    assert first.kind == "prefill" and [s.rid for s in first.seqs] == [5, 2, 3, 4], [s.rid for s in first.seqs]
    order, steps = [], 0
    while True:
        p = sc.plan()
        if p is None:
            break
        assert p.kind == "prefill" and p.shape[1:] == e.prefill_shape(
            [(it.start, len(it.ids)) for it in p.items if it is not None])
        for g, s in enumerate(p.seqs):
            if s is None:
                continue
            pend = [x for x in sc.groups[g] if x.pos < x.pre]
            best = min(_remaining(x) for x in pend)
            assert _remaining(s) == best and s is next(x for x in pend if _remaining(x) == best), (g, s.rid)
            if not order or order[-1] != s.rid:
                order.append(s.rid)
        assert sc.apply_tokens(p, [7] * sc.dp) == []  # a prefill-only replica emits nothing
        steps += 1
    assert order.index(5) < order.index(1) and order.index(2) < order.index(6) and order.index(4) < order.index(8)
    assert sc.n_admitted() == 8 and all(s.pos == s.pre and not s.done for g in sc.groups for s in g)
    assert not sc.prefill_pending() and not sc._decoding() and sc.plan() is None and sc.stats.steps_decode == 0
    rr, _ = sched("AGENTX_UC_C32")  # control: round-robin (the colocated profile: 4 rows per group)
    for rid, n in list(lens.items())[:8]:
        add(rr, rid, n)
    assert [s.rid for s in rr.plan().seqs][0] == 1


def test_hold_inert_and_no_decode_plan():
    """With coalescing configured (G 4, H 32) the hold never holds a lone group's chunk here: nothing decodes on the
    prefill-only layout, a prefilled request included (`_decoding` False); a later arrival prefills at once."""
    sc, _ = sched(coalesce=(4, 32))
    add(sc, 1, 5000)
    while (p := sc.plan()) is not None:
        assert p.kind == "prefill" and not p.held
        sc.apply_tokens(p, [7] * sc.dp)
    assert sc.n_admitted() == 1 and not sc._decoding()
    add(sc, 2, 3000)
    p = sc.plan()
    assert p is not None and p.kind == "prefill" and not p.held and sum(s is not None for s in p.seqs) == 1
    assert not sc._hold([[x for x in g if x.pos < x.pre] for g in sc.groups], True) or sc.co_iters == 32


def test_prefix_reuse_admission_and_slots():
    """The served scheduler (the profile's prefix config: 16 KDA snapshot slots per group, the host tier) admits 8
    requests per DP group into slots 1..8 and plans prefill only."""
    e, prof = ecfg()
    pcfg = S.prefix_config(e, prof)
    pcfg["page_bytes"], pcfg["snap_bytes"] = 28_966_912, 18_450_000
    sc, _ = sched(prefix=pcfg)
    for rid in range(1, 41):
        add(sc, rid, 3000 + 500 * rid)
    assert sorted(s.slot for s in sc.groups[0]) == list(range(1, 9)) and sc.n_admitted() == 32
    assert len(sc.waiting) == 8
    n = 0
    while (p := sc.plan()) is not None and n < 10000:
        assert p.kind == "prefill"
        sc.apply_tokens(p, [7] * sc.dp)
        n += 1
    assert sc.n_admitted() == 32 and all(s.pos == s.pre for g in sc.groups for s in g)


def test_union_seg_cases_codes_and_scale():
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service import frontend, worker

    e, _ = ecfg()
    assert selftest.union_seg_cases(e, 8) == {"dsa_union_seg_t2048_c1048576": (2048, 1048576)}
    assert selftest.union_t_cases(e, 8) == {"dsa_union_t_t2048_c262144": (2048, 262144)}
    for name, (T, C) in selftest.union_seg_cases(e, 8).items():
        assert ("prefill", T, C) in S.warm_shapes(e) and dsa.split_ok(T, 8) and dsa.union_t_on(C), name
        assert C > dsa.CP_SEG_FROM_TOKENS and T // 8 == 256 and len(dsa.split_rows(T, 8, 0)) == 256
    assert selftest.union_seg_cases(dataclasses.replace(e, arena_cp=1), 8) == {}
    for name, p in S.PROFILES.items():  # no other profile warms a T >= 1024 chunk past 262,144
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        if name in ("AGENTX_UC_C32_PD_P", "AGENTX_UC_C64_PD_P"):  # (the prefill pools: this replica, 156 pages)
            assert selftest.union_seg_cases(S.engine_config(prof=p), 8) == selftest.union_seg_cases(e, 8), name
        elif name != PD:
            assert selftest.union_seg_cases(S.engine_config(prof=p), S.engine_config(prof=p).tp) == {}, name
    assert selftest.UNION_SEG_TESTS == ("dsa_union_seg",) and selftest.UNION_SEG_CODE_BASE == 120
    codes = [selftest.exit_code("dsa_union_seg", k) for k in selftest.KINDS]
    assert codes == [120, 121, 122] and [selftest.describe(c) for c in codes] == [
        f"selftest dsa_union_seg {k}" for k in selftest.KINDS]
    others = [selftest.exit_code(t, k) for t in selftest.ALL_TESTS + selftest.DET_TESTS + selftest.PIPE_DET_TESTS
              + selftest.PAIR_TESTS + selftest.SPEC_DET_TESTS + selftest.ARENA_TESTS + selftest.REUSE_TESTS
              + selftest.MHC_PF_TESTS + selftest.T512_TESTS + selftest.UNION_T_TESTS + selftest.L64_TESTS
              + selftest.L64_DSA_TESTS + selftest.MTP_KDA_TESTS + selftest.XHALF_TESTS for k in selftest.KINDS]
    assert not set(codes) & set(others + [selftest.SETUP_CODE]) and not set(codes) & set(worker.EXIT_CODES.values())
    assert not set(codes) & {frontend.EXIT_OK, frontend.EXIT_ARGS, frontend.EXIT_RANK_DIED, frontend.EXIT_WARMUP_FAILED,
                             frontend.EXIT_WARMUP_STALLED, frontend.EXIT_STARTUP}
    assert selftest.describe(123) == "selftest pd_handoff fail"  # (plan 15's P->D hand-off self-test: 123-125)
    assert selftest.describe(126) is None and max(codes) < 128
    assert selftest.tol_of("dsa_union_seg") == selftest.TOL and "dsa_union_seg" not in selftest.ALL_TESTS
    assert selftest.TEST_TIMEOUT_SCALE["dsa_union_seg"] == 3.0
    for r in range(8):  # the checked own rows: 0, nr/4, nr/2, 3nr/4 and the last valid own row of every rank
        own = dsa.split_rows(2048, 8, r)
        oi = selftest.union_seg_own_idx(own, 2048 - selftest.UNION_T_PAD)
        last = max(i for i, t in enumerate(own) if t < 2048 - selftest.UNION_T_PAD)
        assert list(oi) == sorted(set(oi)) and oi[:4] == (0, 64, 128, 192) and oi[-1] == last, (r, oi)


def test_union_seg_front_check():
    """The fused-vs-torch front comparison: equal masks pass; masks differing only by a swap at the 512th score whose
    torch scores are within UNION_SEG_TIE x the row max pass as near ties; a swap of a far pool fails."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    C, nr = 16384, 64
    P = C // dsa.KPOOL
    start = C - 2048
    own, oi = list(range(nr)), (0, 31)
    g = torch.Generator().manual_seed(5)
    sc = torch.rand(len(oi), P, generator=g) + 1.0
    masks = []
    for j, i in enumerate(oi):
        nvis = (start + own[i] + 1) // dsa.KPOOL
        m = torch.zeros(P, dtype=torch.bool)
        m[torch.topk(sc[j][:nvis], dsa.TOPK_POOLS).indices] = True
        masks.append(m)
    m_t = torch.stack(masks)

    def out(m):
        return (None, sc, None, m.to(torch.bfloat16))

    assert selftest.union_seg_front_check(out(m_t), out(m_t), own, oi, start, C)["equal"] == 2
    # a near tie: the 512th and 513th pools of row 0 with torch scores 1 ulp-ish apart, swapped in the fused mask
    nvis0 = (start + own[oi[0]] + 1) // dsa.KPOOL
    v, ix = torch.topk(sc[0][:nvis0], dsa.TOPK_POOLS + 1)
    sc[0, ix[-1]] = v[-2] * (1 - 1e-7)
    m_f = m_t.clone()
    m_f[0, ix[-2]], m_f[0, ix[-1]] = False, True
    r = selftest.union_seg_front_check(out(m_f), out(m_t), own, oi, start, C)
    assert r == dict(rows=2, equal=1, near_tie=1, mismatch=0, ok=True), r
    m_f = m_t.clone()  # far: the top pool dropped for an unselected low-score pool
    lo = int(torch.argmin(sc[0][:nvis0]))
    m_f[0, ix[0]], m_f[0, lo] = False, True
    r = selftest.union_seg_front_check(out(m_f), out(m_t), own, oi, start, C)
    assert r["mismatch"] == 1 and not r["ok"], r
    m_f = m_t.clone()  # a pool past the row's visible range selected
    m_f[1, P - 1] = True
    assert not selftest.union_seg_front_check(out(m_f), out(m_t), own, oi, start, C)["ok"]


def test_probe_report_lines(tmp_path):
    """bench/pd_prefill_probe.py's report against plan 10's lines: deep 2048 steps by their 5-rep median (go 1.4 x
    central, the 1M kill), controls by warm pass 1 within +-5% of j16, the free-HBM lines and the projected arena pages
    (90 + (min free - 0.5 GiB) / page bytes), outside load per timed step (pass 1 and the reps)."""
    import json

    from merlin.serving.glm5_flash.bench import pd_prefill_probe as P

    shapes = [("prefill", 2048, 1048576), ("prefill", 2048, 524288), ("prefill", 512, 262144),
              ("prefill", 2048, 196608)]
    warm = {"prefill_2048x1048576": 1950.0, "prefill_2048x524288": 1300.0, "prefill_512x262144": 380.0,
            "prefill_2048x196608": 720.0}
    reps = {"2048x1048576": [2600.0, 2610.0, 2590.0, 2605.0, 2620.0], "2048x524288": [1400.0, 1410.0, 1390.0, 1405.0,
                                                                                         1415.0],
            "512x262144": [375.0] * 5, "2048x196608": [700.0] * 5}
    steps = [dict(phase=ph, shape=f"{X}x{C}", wall_s=30.0 if i == 0 else 0.5, host_busy_pct=900.0, job_pct=800.0,
                  outside_pct=100.0, cap_busy_pct=50.0)
             for i, ph in enumerate(("warmup", "warmup", "rep1", "rep2")) for _, X, C in shapes]  # pass 0, pass 1, reps
    page_b = 28_970_000
    ranks = [dict(rank=r, free_hbm_gib=f, weight_bytes=14.9e9, pool_bytes=6e9, page_bytes=page_b,
                  snap_bytes=18_450_000, warm_ms=warm, reps_ms=reps, seconds={}) for r, f in enumerate((2.5, 2.3))]
    st0 = [dict(name="x", rel_err=0.0, ok=True, seconds=1.0)]
    (tmp_path / "pd_prefill_probe_ranks.json").write_text(json.dumps(dict(
        profile=P.PROFILE, ecfg={}, warm_shapes=[list(s) for s in shapes], selftest=st0, determinism=[], ranks=ranks,
        steps_rank0=steps)))
    rep = P.report(tmp_path, dict(rc=[0, 0], stopped=None, seconds=1.0, phases={}), [0, 1])
    st = rep["steps"]
    assert st["2048x1048576"]["median_ms"] == 2605.0 and "MISS" in st["2048x1048576"]["verdict"]
    assert "KILL (> 2500)" in st["2048x1048576"]["verdict"]
    assert st["2048x524288"]["median_ms"] == 1405.0 and "PASS" in st["2048x524288"]["verdict"]
    assert "x1.39" in st["2048x524288"]["verdict"]  # 1405 / 1013 central
    assert "+1.9%" in st["512x262144"]["verdict"] and "within" in st["512x262144"]["verdict"]  # 380 vs j16's 373
    assert "+5.7%" in st["2048x196608"]["verdict"] and "OUTSIDE" in st["2048x196608"]["verdict"]  # 720 vs 681
    assert st["512x262144"]["outside_pct"] == [100.0] * 3 and st["512x262144"]["pass0_s"] == 30.0  # pass 1 + 2 reps
    assert rep["free_hbm_min_gib"] == 2.3 and rep["projected_pages"] == 90 + int(1.8 * 2**30 // page_b) == 156
    assert any("go >= 2.25: PASS" in ln for ln in rep["table"])
    assert json.loads((tmp_path / "pd_prefill_probe.json").read_text())["projected_pages"] == 156
