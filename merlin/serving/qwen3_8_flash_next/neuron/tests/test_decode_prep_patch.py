"""CPU: plan 118's prepare patcher (neuron/engine/decode_lookahead.PrepPatcher: the decode chain's prepare) on a
host-only Engine at the served decode geometry (8 DP groups x TP4, kv_shards 2 with the SINK row, MTP k = 3 so L = 4,
G1 + single state slot, F3 comp slots, decode buckets 16 / 24, context buckets up to 262,144): the engine's real
input builders (`_bt_entry`, `_decode_static`, `_moe_live`, `_h2d` with its reuse banks), no forward.

- `program.moe_live_rows_np` is bitwise `program.moe_live_rows` over layouts, row counts and dedup;
- the start-up self-test (`patch_self_test`) passes, also on plan 100's rung grid (Engine.decode_grid with the decode
  pool's decode_rungs, as the served decode ranks run it), and fails when the patch skips a changed row or the
  in-flight guard is off;
- a replay of compositions (finishes, admits, cancels, emptied groups, B 16 <-> 24 and C shifts) through the
  lookahead order (prepare while the previous step runs, launch the live rows, complete): every prepared and every
  launched input set equals a fresh build (`fresh_static`: the allocators' block tables, torch masks) in its device
  bytes, a launched step's inputs are untouched until it completes, and the classes all occur;
- FLASHNEXT_DECODE_PREP_PATCH_CHECK=N compares every Nth set and raises on a corrupted one;
- `set_prep_patch(eng, False)` (the bench's flag arms) keeps the plain prepare (no patcher state).
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog


def patch_engine(G: int = 8, tp: int = 4, buckets=(16, 24), ctx=(16384, 65536, 131072, 262144), mtp_k: int = 3,
                 own: int = 0, num_slots: int = 64, num_blocks: int = 60000, g1: bool = True, reuse: bool = True,
                 monkeypatch=None):
    """A host-only Engine (Engine.__new__) with what the decode input builders read, at the served geometry."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as E
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    impls = {"qsa_decode_scores": "fused_pd"}
    if g1:
        impls["gdn_decode"] = "g1"
    ecfg = SimpleNamespace(kv_shards=2, num_slots=num_slots, snapshot_bank=0, num_blocks=num_blocks,
                           slots_per_request=1, pad_token=0, sample_k=0, mtp_k=mtp_k, decode_chain="block12_fast0",
                           decode_buckets=tuple(buckets), context_buckets=tuple(ctx), kv_sink=True, impls=impls,
                           prefill_buckets=(512,), tp=tp)
    cfg = SimpleNamespace(eos_token_id=0, ngram_size=3)
    eng = E.Engine.__new__(E.Engine)
    eng.ecfg, eng.cfg = ecfg, cfg
    eng.kv_shards, eng.kv_shard, eng.own, eng.n_groups = 2, 0, own, G
    eng.world, eng.lay = G * tp, prog.Layout(G * tp, tp, G > 1, True)
    allocs = [Alloc(ecfg, cfg, g) for g in range(G)]

    def new_request(group=0, rid=None, prefix=None):
        return allocs[group].new_request(rid, prefix)

    def release(r):
        allocs[r.group].release(r)

    eng.state = SimpleNamespace(allocs=allocs, new_request=new_request, release=release)
    eng.dev, eng._hold, eng.ple_host = torch.device("cpu"), [], None
    eng.comp_slot_on = True
    eng.stats, eng.launches = {}, 0
    eng._slot_pools = None
    eng._reset = lambda pools, idx: torch.zeros(1)  # Engine.new_request waits on the slot reset
    if monkeypatch is not None:
        # the H2D reuse banks as served (reuse=False: fresh tensors, as under FLASHNEXT_DEBUG_DUMP) and the KV sink
        # (qsa_sharded.configure's SINK_BLOCK 1: padded rows point at the SINK, not at the NULL block the zeroed
        # tables start with)
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

        monkeypatch.setattr(E, "_DEBUG_DUMP", "" if reuse else "1")
        monkeypatch.setattr(qsa_sh, "SINK_BLOCK", 1)
    return eng


def _mk(eng, g, depth):
    r = eng.new_request(group=g)
    eng.state.allocs[g].ensure_blocks(r, depth)
    r.seq_len = depth
    return r


# ------------------------------------------------------------------------------------------------ the masks
@pytest.mark.parametrize("world,tp,split,pad", [(32, 4, True, False), (32, 4, True, True), (2, 1, True, False),
                                                (8, 8, False, False), (16, 4, True, True), (8, 2, True, False)])
def test_numpy_masks_bitwise(world, tp, split, pad):
    rng = random.Random(world * 7 + tp)
    lay = prog.Layout(world, tp, split, pad)
    for T in (1, 2, 3, 4, 5, 8, 10, 12, 16, 24, 30, 48, 64, 96, 128):
        for _ in range(12):
            live = [rng.choice([True, False, 0, rng.randint(0, T), rng.randint(0, T + 3)])
                    for _ in range(lay.dp if split else 1)]
            for unique in (False, True):
                a = prog.moe_live_rows(lay, live, T, unique=unique)
                b = torch.from_numpy(prog.moe_live_rows_np(lay, live, T, unique=unique))
                assert a.dtype == b.dtype and a.shape == b.shape
                assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (T, live, unique)


# ------------------------------------------------------------------------------------------------ self-test
@pytest.mark.parametrize("reuse", [True, False])
def test_self_test_passes(monkeypatch, reuse):
    eng = patch_engine(monkeypatch=monkeypatch, reuse=reuse)
    rep = LA.patch_self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["steps"] >= 14
    assert {"hit", "pp_mask_only", "pp_own_patch", "pp_b_shift", "pp_rebuild"} <= set(rep["classes"]), rep
    # restored: no live request, the patcher dropped, the counters as before
    assert all(not a.requests for a in eng.state.allocs)
    assert "_prep_patcher" not in eng.__dict__ and not any(k.startswith("pp_") for k in LA.stats(eng))


def test_self_test_small_geometry(monkeypatch):
    eng = patch_engine(G=2, tp=1, buckets=(8,), ctx=(16384,), mtp_k=2, own=1, monkeypatch=monkeypatch)
    assert LA.patch_self_test(eng, log=lambda m: None)["passed"]


def _rung_grid(eng, rung_ctx: str = ""):
    """Plan 100's rung grid (decode_rungs.decode_grid: the lower rungs at the largest context bucket), or, for the
    variants, the lower rungs at the context buckets the comma list `rung_ctx` names."""
    from merlin.serving.qwen3_8_flash_next.service import decode_rungs as DR

    bs, cs = eng.ecfg.decode_buckets, eng.ecfg.context_buckets
    if not rung_ctx:
        return DR.decode_grid(bs, cs, True)
    low = {int(c) for c in rung_ctx.split(",")}
    return frozenset((B, C) for B in bs for C in cs if B == max(bs) or C in low)


@pytest.mark.parametrize("rung_ctx", ["", "65536", "65536,262144", "16384"])
@pytest.mark.parametrize("reuse", [True, False])
def test_self_test_passes_on_the_rung_grid(monkeypatch, reuse, rung_ctx):
    """E2E10 (j729) failed before ready on every decode rank: under the rung grid (B16 warmed at the largest context
    bucket only) `prepare` moved the self-test's B shift (16, 16384) to the warmed (16, 262144) while its reference
    stayed at (16, 16384): 'B shift at prepare: prepare', bad [block_tables]. Every step now prepares, launches and
    is checked at its warmed shape, and the script's shapes are warmed ones, so its B shifts stay B shifts."""
    eng = patch_engine(monkeypatch=monkeypatch, reuse=reuse)
    eng.decode_grid = grid = _rung_grid(eng, rung_ctx)
    rep = LA.patch_self_test(eng, log=lambda m: None)
    assert rep["passed"] and rep["steps"] >= 14
    assert {"hit", "pp_mask_only", "pp_own_patch", "pp_b_shift", "pp_rebuild"} <= set(rep["classes"]), rep
    (Bl, Bh), (C1, C2) = rep["B"], rep["C"]
    assert {(Bl, C1), (Bh, C1), (Bh, C2)} <= grid and C1 != C2, (rep, sorted(grid))
    assert all(not a.requests for a in eng.state.allocs) and "_prep_patcher" not in eng.__dict__


def test_rung_grid_b16_prepare_is_exact_at_its_warmed_shape(monkeypatch):
    """The patcher itself was exact in j729: a B16 prepare asked at C 16384 builds the warmed (16, 262144) and equals
    a fresh build there; only a reference at the unwarmed shape differs, in block_tables (the one input C sizes)."""
    eng = patch_engine(monkeypatch=monkeypatch)
    eng.decode_grid = _rung_grid(eng)
    LA.set_prep_patch(eng, True)
    L = eng.ecfg.mtp_k + 1
    b = [[_mk(eng, g, 97 + 64 * i + 13 * g) for i in range(6)] for g in range(eng.n_groups)]
    prep = LA.prepare(eng, b, B=24, C=16384)
    assert (prep["B"], prep["C"]) == (24, 16384)
    prep = LA.prepare(eng, b, B=16, C=16384)
    assert (prep["B"], prep["C"]) == (16, 262144)
    recs = (prep["own"], prep["mask"])
    assert LA.check_static(eng, b, 16, L, 262144, recs, device=True) == []
    assert LA.check_static(eng, b, 16, L, 16384, recs, device=True) == ["block_tables"]


@pytest.mark.parametrize("rungs", [False, True])
def test_self_test_catches_a_skipped_row(monkeypatch, rungs):
    eng = patch_engine(monkeypatch=monkeypatch)
    if rungs:
        eng.decode_grid = _rung_grid(eng)
    real = LA._Table.fill

    def skip_first(self, q, entries):  # the patch records the first changed request slot but keeps its old rows
        cur, L, a = self.ids[q], self.L, self.np[q]
        ch = [i for i, e in enumerate(entries) if cur[i] is not e]
        old = a[ch[0] * L:(ch[0] + 1) * L].copy() if ch else None
        n = real(self, q, entries)
        if ch:
            a[ch[0] * L:(ch[0] + 1) * L] = old
        return n

    monkeypatch.setattr(LA._Table, "fill", skip_first)
    with pytest.raises(RuntimeError, match="self-test") as e:
        LA.patch_self_test(eng, log=lambda m: None)
    assert e.value.self_test_report["fails"]


@pytest.mark.parametrize("rungs", [False, True])
def test_self_test_catches_an_overwritten_inflight_step(monkeypatch, rungs):
    eng = patch_engine(monkeypatch=monkeypatch)
    if rungs:
        eng.decode_grid = _rung_grid(eng)

    def take_blind(self, fam):  # the guard off: alternate whatever the step in flight reads
        q = fam.q
        fam.q = q ^ 1
        fam.gen[q] += 1
        return q

    monkeypatch.setattr(LA.PrepPatcher, "_take", take_blind)
    with pytest.raises(RuntimeError, match="self-test") as e:
        LA.patch_self_test(eng, log=lambda m: None)
    assert any("in-flight" in f["what"] for f in e.value.self_test_report["fails"])


# ------------------------------------------------------------------------------------------------ replay
def _launch_inputs(eng, pp, live, B, C, prep):
    """decode_lookahead.launch's static inputs without the forward: (records used, class)."""
    if prep["key"] == LA._key(eng, live, B, C) and pp.valid(prep["own"], prep["mask"]):
        return (prep["own"], prep["mask"]), "hit"
    s0 = dict(LA.stats(eng))
    _, deferred, used = pp.at_launch(eng, live, B, C, prep)
    for _, fn in deferred or ():
        fn()
    cls = [k for k in ("pp_mask_only", "pp_own_patch", "pp_b_shift", "pp_rebuild")
           if LA.stats(eng).get(k, 0) != s0.get(k, 0)]
    return used, cls[0]


def replay(eng, n_steps: int, seed: int = 118, p_finish: float = 0.003, p_cancel: float = 0.0002,
           p_admit: float = 0.045, n0=(10, 20), b_mode: str = "pick", c_every: int = 0, check=None) -> dict:
    """Random compositions in the lookahead order: per step every running request finishes (dead row at the next
    launch) with p_finish or is cancelled (leaves the next composition) with p_cancel, and each group admits a new
    request with p_admit (up to the largest bucket). B: the bucket of the largest group ("pick"), or alternating
    rungs every few steps ("flip"); c_every: every that many steps the composition is prepared at the next context
    bucket, and the step before launches at it (another C at launch). check(si, live, B, C, used): per launch."""
    rng = random.Random(seed)
    G, L = eng.n_groups, eng.ecfg.mtp_k + 1
    Bmax = max(eng.ecfg.decode_buckets)
    cs = sorted(eng.ecfg.context_buckets)
    LA.set_prep_patch(eng, True)
    pp = LA._patcher(eng)
    running = [[_mk(eng, g, 64 + rng.randrange(4000)) for _ in range(rng.randint(*n0))] for g in range(G)]
    classes, bad, n_launch = {}, [], 0

    def bucket(batches, si):
        nmax = max(1, max(len(b) for b in batches))
        bs = sorted(eng.ecfg.decode_buckets)
        if b_mode == "flip" and len(bs) > 1 and nmax <= bs[0] and (si // 3) % 2:
            return bs[0]
        return next(b for b in bs if b >= nmax) if b_mode != "max" else Bmax

    inflight = None
    composed = [list(x) for x in running]
    for si in range(n_steps):
        # prepare step si's composition while step si - 1 runs (pending: every running request)
        B = bucket(composed, si)
        C = cs[(si // c_every) % len(cs)] if c_every else cs[-1]
        prep = LA.prepare(eng, composed, B=B, C=C)
        assert not LA.check_static(eng, composed, B, L, C, (prep["own"], prep["mask"]), device=True)
        if inflight is not None:  # read-back of step si - 1: its inputs untouched since its launch
            used_, before = inflight
            assert LA._ref_bytes(used_) == before, f"step {si - 1}: in-flight inputs overwritten"
            pp.inflight = ()
        # the finishes of step si - 1: dead rows at this launch
        dead = {id(r) for b in composed for r in b if rng.random() < p_finish}
        live = [[r for r in b if id(r) not in dead] for b in composed]
        Bl = bucket(live, si) if any(live) else B
        # a request crossing a context bucket: the launch at the next C (today's rebuild)
        Cl = cs[(si // c_every + 1) % len(cs)] if c_every and si % c_every == c_every - 1 else C
        if not any(live):
            inflight = None
        else:
            used, cls = _launch_inputs(eng, pp, live, Bl, Cl, prep)
            classes[cls] = classes.get(cls, 0) + 1
            n_launch += 1
            if used is not None:
                pp.launched(eng, used, live, Bl, Cl)
                got = LA.check_static(eng, live, Bl, L, Cl, used, device=True)
                if got:
                    bad.append((si, cls, got))
                if check is not None:
                    check(si, live, Bl, Cl, used)
                inflight = (used, LA._ref_bytes(used))
            else:
                pp.launched(eng, None, live, Bl, Cl)
                inflight = None
        # the scheduler's next composition: finished and cancelled requests leave, admits join
        nxt = []
        for g, b in enumerate(live):
            keep = [r for r in b if rng.random() >= p_cancel]
            for r in b:
                if r not in keep:
                    eng.release(r)
            if len(keep) < Bmax and rng.random() < p_admit:
                keep.append(_mk(eng, g, 64 + rng.randrange(4000)))
            nxt.append(keep)
        for b in composed:
            for r in b:
                if id(r) in dead:
                    eng.release(r)
        composed = nxt
    return dict(classes=classes, bad=bad, launches=n_launch, stats={k: v for k, v in LA.stats(eng).items()})


@pytest.mark.parametrize("b_mode,c_every", [("pick", 0), ("flip", 0), ("max", 0), ("pick", 17)])
def test_replay_bitwise(monkeypatch, b_mode, c_every):
    eng = patch_engine(monkeypatch=monkeypatch)
    out = replay(eng, 160, p_finish=0.01, p_cancel=0.004, p_admit=0.2, b_mode=b_mode, c_every=c_every)
    assert not out["bad"], out["bad"][:3]
    st = out["stats"]
    assert st["pp_own_build"] > 0 and st["pp_mask_build"] > 0 and st["pp_own_reuse"] > 0
    assert out["classes"].get("pp_mask_only", 0) > 0 and out["classes"].get("pp_own_patch", 0) > 0
    if b_mode == "flip":
        assert out["classes"].get("pp_b_shift", 0) + st.get("pp_own_build", 0) > 0
    if c_every:
        assert out["classes"].get("pp_rebuild", 0) > 0


def test_replay_other_owner(monkeypatch):
    eng = patch_engine(own=5, monkeypatch=monkeypatch)
    assert not replay(eng, 80, p_finish=0.02, p_admit=0.3, seed=7)["bad"]


def test_check_mode_raises_on_corruption(monkeypatch):
    eng = patch_engine(monkeypatch=monkeypatch)
    LA.set_prep_patch(eng, True, check=1)
    b = [[_mk(eng, g, 100 + 50 * i) for i in range(5)] for g in range(eng.n_groups)]
    prep = LA.prepare(eng, b, B=16, C=262144)
    assert LA.stats(eng)["pp_checks"] == 1 and not LA.stats(eng).get("pp_check_fail")
    real = LA._Table.fill

    def corrupt(self, q, entries):
        n = real(self, q, entries)
        self.np[q][0, 0] ^= 1  # one entry of the first row
        return n

    monkeypatch.setattr(LA._Table, "fill", corrupt)
    b[eng.own] = b[eng.own][1:]
    with pytest.raises(RuntimeError, match="differ from a fresh build"):
        LA.prepare(eng, b, B=16, C=262144)
    assert prep["own"]["cpu"]["block_tables"] is not None


def test_check_every_n(monkeypatch):
    eng = patch_engine(monkeypatch=monkeypatch)
    LA.set_prep_patch(eng, True, check=3)
    b = [[_mk(eng, g, 100 + 50 * i) for i in range(5)] for g in range(eng.n_groups)]
    for _ in range(7):
        LA.prepare(eng, b, B=16, C=262144)
    assert LA.stats(eng)["pp_checks"] == 2


def test_patcher_by_default_and_switched_off_is_the_plain_prepare(monkeypatch):
    eng = patch_engine(monkeypatch=monkeypatch)
    b = [[_mk(eng, g, 100 + 50 * i) for i in range(5)] for g in range(eng.n_groups)]
    assert "own" in LA.prepare(eng, b, B=16, C=262144) and "_prep_patcher" in eng.__dict__
    eng2 = patch_engine(monkeypatch=monkeypatch)
    LA.set_prep_patch(eng2, False)
    b2 = [[_mk(eng2, g, 100 + 50 * i) for i in range(5)] for g in range(eng2.n_groups)]
    prep = LA.prepare(eng2, b2, B=16, C=262144)
    assert "own" not in prep and "_prep_patcher" not in eng2.__dict__
    assert set(prep["inputs"]) == set(LA.fresh_static(eng2, b2, 16, 4, 262144))


def test_patched_equals_plain_prepare(monkeypatch):
    """The patched prepare's device inputs equal today's prepare's, name for name, byte for byte."""
    eng = patch_engine(monkeypatch=monkeypatch)
    b = [[_mk(eng, g, 100 + 37 * i + g) for i in range(3 + g)] for g in range(eng.n_groups)]
    LA.set_prep_patch(eng, False)
    plain = LA.prepare(eng, b, B=24, C=131072)["inputs"]
    LA.set_prep_patch(eng, True)
    patched = LA.prepare(eng, b, B=24, C=131072)["inputs"]
    assert set(plain) == set(patched)
    for k in plain:
        assert LA._same(plain[k], patched[k]), k


def test_env_parsing(monkeypatch):
    monkeypatch.setenv(LA.PREP_PATCH_CHECK_ENV, "-1")
    with pytest.raises(ValueError):
        LA.prep_patch_check_every()
    monkeypatch.setenv(LA.PREP_PATCH_CHECK_ENV, "8")
    assert LA.prep_patch_check_every() == 8
