"""glm-agentx-uc-c32 plan 38 step 2: the item-local decode MoE (`moe_fp8_loc_nki`, Profile.moe_local "a") on the P/D
decode pool, on device: its 24-row verify-iteration ladder item-local against D1's served kernel (the M <= 128 body),
after its startup self-test, with the arms' greedy ids compared.

    python -m merlin.serving.glm5_flash.bench.moe_local_ladder --out DIR       (32 cores: NEURON_RT_VISIBLE_CORES)

One 32-rank replica of AGENTX_UC_C32_PD_D (the 8P:8D deployment's decode pool: TP8 x DP4 x EP32, MTP k = 3 verify
rows 16 / 24 = 4 / 6 requests x 4; its 24-row verify gathers M = 96 MoE rows, the MTP layer's draft passes too). Every
rank, in order (plan 9 step 3's `pd_fuse_ladder`, whose launcher, gate and chains this module reuses):
  1. builds the engine (`worker.build_engine`: moe.DECODE_LOCAL = the profile's "a") and runs the served startup
     self-test (`selftest.run_engine`, with the moe_m96_local / moe_m128_local cases: the item-local kernel bit for bit
     the M <= 128 body on the fused routed path); any failure exits the rank non-zero and the launcher reports KILL;
  2. allocates the request pools;
  3. warms the ladder (SHAPES: 24 rows x 131k / 786k / 1M, and 16 rows x 786k, the null control: M 64 runs the M <= 64
     kernel in both arms) in both arms: "d1" (moe.DECODE_LOCAL "": D1's served M <= 128 body) and "loc" (the
     profile's "a"). The arm is the module flag the traced regions read, which Dynamo guards: each arm keeps its own
     24-row graphs (the run stops unless switching to loc compiled new graphs), the 16-row graphs read no flag and are
     shared. During each shape's pass 0 a CPU barrier follows every region launch (`SyncAfter`);
  4. compares the arms' greedy ids on plan 25 step 1e's SERVED-LIKE geometry (bench/dcheck.py at 72e36b3e, copied
     here: `layout`, `served_plan`, `touched_rows`, the save / restore regions): block i in request slot i + 1 with its
     KDA ring, every block's extent its own, disjoint and past the scratch stripe, holding its positions (24 x 786k /
     1M and 16 x 786k: one deep block at the bucket's position C - 72 beside 1-stripe shallow blocks at 4096 - 72;
     24 x 131k: six 8-stripe extents at C - 72), as `ReplicaScheduler` allocates them; dpool's "slots" form is not
     served-like (requests 3 stripes apart under 8- / 48-stripe contexts, block 0 on the scratch stripe: plan 25's
     j100 / j102 found D1 itself failing bitwise repeats there). Per shape: a FULL restore before every iteration (every
     KDA pool cloned and reloaded; every DSA arena's touched rows, each block's positions start .. start + 7 and pools
     q0, q0 + 1 on their owner rank, the scratch page and pools, and the rings, main layers and the MTP layer), then
     d1, loc and d1 again, one fresh iteration each -> per DP group and block (a, tok0 .. tok3) (the greedy ids; and
     each rank's g_all / streams, bitwise, as information); the two d1 iterations must agree (the reset control: else
     the shape is NOT COMPARABLE, not KILL), and form "a" is bitwise, so d1 and loc should agree too;
  5. times rounds behind the quiet gate (`deep_premium_probe.gate`: the 10 s pre-window outside load, host /proc/stat
     busy minus this job's cgroup usage over the launcher's 1 s samples with every rank idle, <= 1.0 core; polls every
     10 s, waits <= 10 min, after which the round runs and does not count): per round every shape, its arms in ABBA
     order (d1, loc, loc, d1); a visit = one fresh iteration, then a chain of ITERS pipelined iterations in the served
     order; its statistic = the chain's time per iteration (first launch to last read / (ITERS + 1)).
Statistic (rank 0): per shape, the median over counting rounds of the per-round improvement mean(d1) - mean(loc) (ms per
verify iteration). Lines (FROZEN by the lead 2026-12-22, before any data): GO if the 24-row 786k improvement >= GO_MS
(4.5 ms: step 1's GO line of 100 us per layer x the 45 MoE calls of a 24-row iteration, 42 layers + 3 MTP passes), every
self-test passed and the arms' greedy ids equal; KILL if a self-test fails, the ids differ, or that improvement <
KILL_MS (2.25 ms); else PARTIAL; INVALID below MIN_ROUNDS (5) counting rounds (a round whose window fails the quiet
gate is INVALID and never counted); a shape whose reset control disagrees is NOT COMPARABLE (not KILL). The 16-row
control is information only (its arms run the same kernels: a noise reading). Plan 38's prediction: -6.0 ms per 24-row
iteration (3.75-7.5).
With GLM_SERVICE_TEST_STUB=1 and --world 8: the CPU plumbing only (stub engine and self-test, one arm, no ids)."""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL

MOD = "merlin.serving.glm5_flash.bench.moe_local_ladder"
ROOT = DP.ROOT
_FL_SPAWN, _FL_MOD = FL.spawn, FL.MOD  # pd_fuse_ladder's launcher (this module's ranks run through it)
PROFILE = "AGENTX_UC_C32_PD_D"
SHAPES = ((24, 131072), (24, 786432), (24, 1048576), (16, 786432))
GOV = (24, 786432)  # the governing shape (plan 38: the 24-row verify at the deployment's bulk bucket)
CONTROL = (16, 786432)
ARMS = {"d1": "", "loc": "a"}
ABBA = ("d1", "loc", "loc", "d1")
ITERS = FL.ITERS
GO_MS, KILL_MS = 4.5, 2.25  # FROZEN (the lead, 12-22, before data): ms per 24-row verify iteration at 786k
IDS_SALT = 38
SALT = 1
SHALLOW_POS = 4096 - 72  # plan 25's dcheck: the shallow blocks' first verify row (a multiple of 8, as the deep)
IDS_ARMS = ("d1", "loc", "d1")  # the id iterations, each after a full restore; the two d1 ones are the reset control
T0 = time.time()


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def _phys(L: int, cp: int, rank: int, page: int):
    """Logical token / pool L of the group's arena -> its physical row on `rank` (None when another rank owns it).
    (plan 25's bench/dhist.py at 72e36b3e)"""
    pg = L // page
    return (pg // cp) * page + L % page if pg % cp == rank else None


def layout(C: int, P: int, cp: int, stripes: int | None = None) -> list[tuple[int, int, int]]:
    """Per block (base, extent tokens, first verify row position): disjoint extents past the scratch stripe, each
    holding its positions (start .. start + 7 < extent). (plan 25's bench/dcheck.py at 72e36b3e) stripes
    (glm-agentx-uc-c32 plan 53): the group's arena in stripes; P full-depth extents that do not fit it (24 x 262,144:
    1 + 6 x 16 stripes > D's 90) take the deep-plus-shallow form too, as the scheduler could not seat them."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    S = dsa.stripe(cp)
    ext = -(-C // S) * S
    out = []
    full_fits = stripes is None or 1 + P * (ext // S) <= stripes
    if C >= 393216 or not full_fits:  # one deep block, the others shallow (the arena holds one deep extent beside
        # short ones)
        out.append((S, ext, C - 72))
        nxt = S + ext
        for _ in range(P - 1):
            out.append((nxt, S, SHALLOW_POS))
            nxt += S
    else:
        for i in range(P):
            out.append((S + i * ext, ext, C - 72))
    for b, e, s in out:
        assert b % S == 0 and b >= S and s + 8 <= e, (b, e, s)
    for (b0, e0, _), (b1, _, _) in zip(out, out[1:]):
        assert b0 + e0 <= b1, out
    return out


def served_plan(ecfg, B: int, C: int, lay, salt: int = IDS_SALT):
    """A fresh full-width spec iteration on `lay` (`dpool.iter_plan`'s fields): block i in request slot i + 1 with its
    KDA ring, base and first row from `lay`, synthetic acceptance dpool.ACCEPT. (plan 25's bench/dcheck.py)"""
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.service.scheduler import Plan

    n, dp = ecfg.spec_n, ecfg.dp
    P = B // n
    tok = lambda g, i, r: 1000 + (7919 * ((g * B + n * i + r) + 104729 * salt)) % 150000  # noqa: E731
    slots = tuple(range(1, P + 1))
    kall = tuple(tuple(ecfg.kslot(s, j) for j in range(ecfg.kda_ring)) for s in slots)
    base = tuple(b for b, _, _ in lay)
    sp = {"live": [(1,) * P] * dp, "slots": [slots] * dp, "kall": [kall] * dp, "a_in": [(DPL.ACCEPT,) * P] * dp,
          "use": [(1,) * P] * dp, "tail": [(0,) * P] * dp, "planned": [0, 0], "base": [base] * dp,
          "fresh": [tuple((lay[i][2],) + tuple(tok(g, i, r) for r in range(n)) + (0,) for i in range(P))
                    for g in range(dp)]}
    return Plan("spec", [[None] * P for _ in range(dp)], None, ("spec", B, C), spec=sp)


def touched_rows(lay, cp: int, rank: int) -> tuple[list, list]:
    """Every arena row an iteration writes on this rank: each block's positions start .. start + 7 and pools q0, q0 + 1
    it owns, the scratch page and pools -> (lat rows, pk rows). (plan 25's bench/dcheck.py)"""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    lr, pr = set(range(dsa.ARENA_PAGE)), set(range(dsa.PK_PAGE))
    for b, _, s in lay:
        lr |= {x for x in (_phys(b + s + k, cp, rank, dsa.ARENA_PAGE) for k in range(8)) if x is not None}
        pr |= {x for x in (_phys(b // dsa.KPOOL + s // dsa.KPOOL + j, cp, rank, dsa.PK_PAGE) for j in (0, 1))
               if x is not None}
    return sorted(lr), sorted(pr)


def r_save(arenas, lr, pr):
    """[(lat, rik, rig, pk)] -> [(lat rows, rik, rig, pk rows)] copies. (plan 25's bench/dhist.py)"""
    return [(lat[lr.long()].clone(), rik.clone(), rig.clone(), pk[pr.long()].clone()) for lat, rik, rig, pk in arenas]


def r_load(arenas, saved, lr, pr):
    """The saved rows back into the arenas (plan 25's bench/dhist.py)."""
    for (lat, rik, rig, pk), (l0, k0, g0, p0) in zip(arenas, saved):
        lat[lr.long()] = l0
        rik.copy_(k0)
        rig.copy_(g0)
        pk[pr.long()] = p0
    return arenas[0][0][:1, :1].float()


def r_kclone(convs, ssms):
    """Every KDA pool cloned (plan 25's bench/dhist.py)."""
    return [c.clone() for c in convs], [s.clone() for s in ssms]


def r_kload(convs, ssms, c0, s0):
    """The cloned KDA pools back (plan 25's bench/dhist.py)."""
    for c, x in zip(convs, c0):
        c.copy_(x)
    for s, x in zip(ssms, s0):
        s.copy_(x)
    return ssms[0][:1, :1, :1, :1].reshape(-1)


def wait_region(out) -> None:
    """Wait for a region's launch: read one element of one of its outputs, a contiguous one when there is one (plan 25's
    bench/dattr.py)."""
    import torch
    from torch.utils._pytree import tree_leaves

    ts = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
    t = next((t for t in ts if t.is_contiguous()), ts[0] if ts else None)
    if t is not None and t.device.type == "neuron":
        t.reshape(-1)[:1].cpu()


def summarize(visits: list[dict], rounds: list[dict], ids: dict | None = None, selftest_ok: bool = True) -> dict:
    """Per shape: the per-round improvement mean(d1) - mean(loc) over counting rounds, its median (the statistic), the
    arms' medians; the arms' greedy ids comparison; the frozen reading."""
    counting = sorted(r["round"] for r in rounds if r.get("counts"))
    per = {}
    for B, C in SHAPES:
        diffs, ds, ls = [], [], []
        for r in counting:
            d = [v["chain_ms"] for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C) and v["arm"] == "d1"]
            lo = [v["chain_ms"] for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C) and v["arm"] == "loc"]
            if d and lo:
                diffs.append(sum(d) / len(d) - sum(lo) / len(lo))
                ds += d
                ls += lo
        per[f"{B}x{C}"] = dict(B=B, C=C, rounds=len(diffs), improve_ms=statistics.median(diffs) if diffs else None,
                               improve_min=min(diffs) if diffs else None, improve_max=max(diffs) if diffs else None,
                               d1_ms=statistics.median(ds) if ds else None,
                               loc_ms=statistics.median(ls) if ls else None)
    s = dict(counting_rounds=len(counting), rounds=len(rounds), shapes=per, ids=ids or {})
    s["verdict"], s["conditions"] = verdict(s, selftest_ok)
    return s


def ids_equal(ids: dict) -> bool | None:
    """Every compared shape's arms gave the same greedy ids: False if any shape differs, None if none was compared or
    a shape was not comparable (its d1 control disagreed), else True."""
    vals = [v.get("equal") for v in (ids or {}).values()]
    if any(v is False for v in vals):
        return False
    return None if not vals or None in vals else True


def compare_ids(a: list, b: list) -> dict:
    """The arms' `spec_read` outputs (per DP group, per block (a, tok0 .. tokk)) -> equal, blocks and tokens that
    differ."""
    blocks = tokens = 0
    for ga, gb in zip(a, b):
        for xa, xb in zip(ga, gb):
            if tuple(xa) != tuple(xb):
                blocks += 1
                tokens += sum(1 for u, v in zip(xa[1:], xb[1:]) if u != v)
    same_shape = len(a) == len(b) and all(len(ga) == len(gb) for ga, gb in zip(a, b))
    return dict(equal=bool(same_shape and blocks == 0), blocks_differ=blocks, tokens_differ=tokens,
                groups=len(a), blocks=sum(len(g) for g in a))


def ids_record(outs: list, outputs_d1_loc: bool, outputs_d1_d1: bool) -> dict:
    """One shape's id iterations (IDS_ARMS: d1, loc, d1; `spec_read` outputs) and whether every rank's g_all / streams
    agreed bit for bit (d1 vs loc, d1 vs d1) -> its record: `equal` = the d1 and loc greedy ids agree, when the reset
    control holds (the two d1 iterations agree on the ids AND on every rank's outputs), else None (NOT COMPARABLE)."""
    ctl = compare_ids(outs[0], outs[2])
    rec = compare_ids(outs[0], outs[1])
    ctl_ok = bool(ctl["equal"] and outputs_d1_d1)
    rec.update(control_equal=ctl_ok, control_ids_equal=ctl["equal"], control_outputs_all_ranks=bool(outputs_d1_d1),
               outputs_bitwise_all_ranks=bool(outputs_d1_loc), equal=rec["equal"] if ctl_ok else None)
    return rec


def verdict(s: dict, selftest_ok: bool = True) -> tuple[str, dict]:
    """The frozen lines (the lead, 12-22, before data) on the 24-row 786k improvement, the self-test and the greedy
    ids."""
    g = s["shapes"].get(f"{GOV[0]}x{GOV[1]}", {}).get("improve_ms")
    eq = ids_equal(s.get("ids"))
    c = dict(counting_rounds=s["counting_rounds"], improve_24_786k=g, ids_equal=eq, selftest_ok=selftest_ok,
             control_16_786k=s["shapes"].get(f"{CONTROL[0]}x{CONTROL[1]}", {}).get("improve_ms"))
    if not selftest_ok:
        return "KILL (a startup self-test failed)", c
    if eq is False:
        return "KILL (the arms' greedy ids differ)", c
    if s["counting_rounds"] < DP.MIN_ROUNDS or g is None:
        return "INVALID", c
    if g < KILL_MS:
        return f"KILL (24-row 786k improvement {g:.2f} ms < {KILL_MS:g})", c
    if g >= GO_MS and eq:
        return "GO", c
    return "PARTIAL" + (" (greedy ids not comparable)" if eq is None else ""), c


# ------------------------------------------------------------------------------------------------------- launcher


def spawn(a, out: Path, comm_port: int) -> dict:
    """`pd_fuse_ladder.spawn` for this module's ranks (its argv names FL.MOD: this module while it runs)."""
    FL.MOD = MOD
    try:
        return _FL_SPAWN(a, out, comm_port)
    finally:
        FL.MOD = _FL_MOD


def launch(a) -> int:
    """`pd_fuse_ladder.launch` (health before / after, the 1 s sampler, the watchdogs, the verdict line) with this
    module's ranks."""
    assert FL.PROFILE == PROFILE, (FL.PROFILE, PROFILE)
    FL.spawn = spawn  # (FL.launch calls its module's spawn)
    try:
        return FL.launch(a)
    finally:
        FL.spawn = _FL_SPAWN


# ---------------------------------------------------------------------------------------------------- rank side


def set_arm(arm: str) -> None:
    from merlin.serving.glm5_flash.neuron.ops import moe

    moe.set_decode_local(ARMS[arm])


_IDS_FNS: dict = {}  # the save / restore regions, compiled once per process


def _ids_fn(name: str, f):
    from merlin.serving.glm5_flash.neuron import runtime as rt

    if name not in _IDS_FNS:
        _IDS_FNS[name] = rt.compile(f)
    return _IDS_FNS[name]


def ids_shape(eng, ecfg, B: int, C: int, sync, arms=None, arm_fn=None) -> dict:
    """The arms' greedy ids at (B, C) on plan 25's served-like geometry (module doc, step 4: `layout`, `served_plan`),
    each of IDS_ARMS (d1, loc, d1) after a FULL restore of what an iteration touches (every KDA pool; every DSA arena's
    touched rows and rings, main layers and the MTP layer; plan 25 step 1e's `check_shape`), and the state restored
    again after them -> {"layout", "outs": [spec_read per arm], "local_d1_loc" / "local_d1_d1": this rank's g_all and
    streams bit for bit}. sync(): the ranks' barrier before each launch. arms / arm_fn (glm-agentx-uc-c32 plan 53's
    `pd_fuse_ladder --ab f3f4`: (f3, f4, f3) and its set_arm): another ladder's three id arms (A, B, A again) and the
    function that sets an arm; default IDS_ARMS and `set_arm`."""
    import torch

    arms = IDS_ARMS if arms is None else tuple(arms)
    arm_fn = set_arm if arm_fn is None else arm_fn
    assert len(arms) == 3 and arms[0] == arms[2], ("the id arms: A, B, A again (the reset control)", arms)

    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp, rank, dev = int(getattr(ecfg, "arena_cp", 1) or 1), eng.tp_rank, eng.dev
    lay = layout(C, B // ecfg.spec_n, cp, stripes=int(ecfg.arena_tokens) // dsa.ARENA_PAGE)
    plan = served_plan(ecfg, B, C, lay)
    dsaL = [L for L in eng.layers if eng.cfg.is_dsa(L) and L in eng.lat]
    arenas = [(eng.lat[L], eng.ik[L], eng.ig[L], eng.pk[L]) for L in dsaL] + [tuple(eng.mpools)]
    kdaL = [L for L in eng.layers if L in eng.ssm]
    convs, ssms = [eng.conv[L] for L in kdaL], [eng.ssm[L] for L in kdaL]
    lr, pr = (torch.tensor(v, dtype=torch.int32).to(dev) for v in touched_rows(lay, cp, rank))
    saved = _ids_fn("save", r_save)(arenas, lr, pr)
    k0 = _ids_fn("kclone", r_kclone)(convs, ssms)

    def restore():
        wait_region(_ids_fn("load", r_load)(arenas, saved, lr, pr))
        wait_region(_ids_fn("kload", r_kload)(convs, ssms, *k0))

    outs, local = [], []
    try:
        for arm in arms:
            restore()
            arm_fn(arm)
            sync()
            h = eng.spec_launch(plan)
            outs.append(eng.spec_read(h))
            local.append((h.g_all.detach().cpu().clone(), h.streams.detach().cpu().clone()))
    finally:
        restore()
    saved = k0 = None  # (release the saved rows; `restore` closes over both names, so they are rebound, not deleted)

    def same(i, j):
        return all(bool(torch.equal(x, y)) for x, y in zip(local[i], local[j]))

    return {"layout": [list(x) for x in lay], "outs": outs, "local_d1_loc": same(0, 1), "local_d1_d1": same(0, 2)}


def worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = DP._init(a)
    out = Path(a.out)
    rec = DP.Records(out, a.rank)
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):
        log(DP.ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and ecfg.world == a.world and ecfg.spec_n == 4, (S.profile().name, ecfg.world)
    assert {B for B, _ in SHAPES} <= set(ecfg.spec_rows) and all(C in ecfg.spec_buckets for _, C in SHAPES), (
        ecfg.spec_rows, ecfg.spec_buckets)
    if not stub:
        assert ecfg.moe_local == ARMS["loc"] and ecfg.dp * GOV[0] == 96, (ecfg.moe_local, ecfg.dp)
    rec("config", profile=PROFILE, ecfg=ecfg.to_dict() if hasattr(ecfg, "to_dict") else {}, stub=stub)
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    if a.rank == 0:
        say(f"profile {PROFILE}: world {ecfg.world} tp {ecfg.tp} dp {ecfg.dp}, rows {ecfg.spec_rows}, buckets "
            f"{ecfg.spec_buckets[0]}..{ecfg.spec_buckets[-1]}, moe_local {ecfg.moe_local!r} (served "
            f"{moe.DECODE_LOCAL!r}); engine in {time.time() - t0:.0f} s{' (STUB)' if stub else ''}")
    # 1. the served startup self-test (exits the rank non-zero on any failure)
    t0 = time.time()
    res = ST.run_engine(eng, a.rank, a.world, say if a.rank == 0 else log, stub=stub,
                        release=None if stub else W._release_quiet)
    rec("selftest", seconds=round(time.time() - t0, 1), cases=res)
    if a.rank == 0:
        local = [c for c in res if ST.is_local_case(str(c.get("name", "")))]
        say(f"SELFTEST passed: {len(res)} cases in {time.time() - t0:.0f} s, item-local cases "
            f"{[(c['name'], c['rel_err']) for c in local]}")
    W._release(log, "self-test")
    # 2. the request pools
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    # 3. warm-up: every shape in each arm (d1 first: D1's graphs), pass 0 then pass 1
    xch = W.Exchange(a.rank)
    arms = tuple(ARMS) if not stub else ("loc",)
    g_before = {}
    for arm in arms:
        if not stub:
            set_arm(arm)
            g_before[arm] = FL.graphs()
        for rep in (0, 1):
            for B, C in sorted(SHAPES, key=lambda s: (-s[1], -s[0])):
                if rep == 0 and not stub:
                    W._release_quiet()
                if rep == 0 and a.rank == 0:
                    say(f"WARM-BEGIN {arm} spec {B}x{C}")
                t1 = time.perf_counter()
                DP.sync_launches(eng, functools.partial(DP._barrier, dist, torch), rep == 0)
                try:
                    h = eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=rep))
                finally:
                    DP.sync_launches(eng, None, False)
                eng.spec_read(h)
                dt = (time.perf_counter() - t1) * 1e3
                rec("warm", arm=arm, B=B, C=C, rep=rep, ms=round(dt, 2))
                if a.rank == 0:
                    say(f"{'WARM-END ' if rep == 0 else 'warm '}{arm} spec {B}x{C} pass {rep}: {dt:.1f} ms")
        if not stub:
            new = FL.graphs() - g_before[arm]
            rec("graphs", arm=arm, new=new)
            if a.rank == 0:
                say(f"arm {arm}: {new} graphs compiled in its warm-up")
            if arm == "loc" and new <= 0:
                raise RuntimeError("switching moe.DECODE_LOCAL to 'a' compiled no new graph: the arms would share "
                                   "graphs")
    # 4. the arms' greedy ids on plan 25's served-like geometry, a full restore before each of d1, loc, d1 again; the
    #    two d1 iterations must agree on the ids and on every rank's g_all / streams (else NOT COMPARABLE: equal None)
    ids = {}
    if not stub:
        for B, C in SHAPES:
            W._release_quiet()
            r_ids = ids_shape(eng, ecfg, B, C, lambda: DP._barrier(dist, torch))
            flags = torch.tensor([int(r_ids["local_d1_loc"]), int(r_ids["local_d1_d1"])], dtype=torch.int32)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)  # every rank's outputs bit for bit
            outs = r_ids["outs"]
            cmp_ = ids_record(outs, bool(flags[0]), bool(flags[1]))
            cmp_["layout"] = r_ids["layout"]
            ids[f"{B}x{C}"] = cmp_
            rec("ids", B=B, C=C, d1=outs[0], loc=outs[1], d1_again=outs[2], **cmp_)
            if a.rank == 0:
                say(f"greedy ids {B}x{C} (served-like layout {r_ids['layout']}): arms equal {cmp_['equal']} "
                    f"({cmp_['blocks_differ']} of {cmp_['blocks']} blocks, {cmp_['tokens_differ']} tokens differ; "
                    f"g_all / streams bitwise on every rank {cmp_['outputs_bitwise_all_ranks']}); d1 vs d1 control "
                    f"{cmp_['control_equal']} (ids {cmp_['control_ids_equal']}, outputs "
                    f"{cmp_['control_outputs_all_ranks']})")
    g_timed = FL.graphs() if not stub else 0
    W._release(log, "warm-up")
    # 5. the timed rounds
    hl1 = out / "hostload_1s.tsv"
    visits, rounds = [], []
    n_count, r = 0, 0
    if a.rank == 0:
        say(f"TIMED START: rounds over {len(SHAPES)} shapes x arms {ABBA if not stub else ('loc',)} x (1 fresh + "
            f"{ITERS} pipelined iterations); gate: pre-window {DP.GATE_WIN_S:g} s outside <= {a.gate_line:g} core "
            f"(wait <= {a.gate_max_wait_s:g} s); until {a.rounds} count (max {a.max_rounds}, none past "
            f"{a.time_end_s:.0f} s)")
    idle_from = time.time()
    while True:
        stop = DP._bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s)
        if stop:
            break
        g = DP.gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for B, C in SHAPES:
            for arm in (ABBA if not stub else ("loc",)):
                if not stub:
                    set_arm(arm)
                DP._barrier(dist, torch)
                v = FL.chain(eng, ecfg, B, C, xch)
                v.update(round=r, B=B, C=C, arm=arm)
                rec("visit", **v)
                if a.rank == 0:
                    visits.append(v)
            if a.rank == 0:
                vs = [v for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C)]
                say(f"round {r} {B}x{C}: " + " ".join(f"{v['arm']} {v['chain_ms']:.2f}" for v in vs))
        tr1 = time.time()
        idle_from = time.time()
        rr = None
        if a.rank == 0:
            hz, rows = DP.read_hostload(hl1, tail_bytes=1 << 16)
            inwin = DP.window_load(rows, hz, tr0, tr1)
            rr = dict(round=r, counts=bool(g["quiet"]), gate_wait_s=g["waited_s"], pre=g["pre"], in_window=inwin,
                      recompiles=(FL.graphs() - g_timed) if not stub else 0)
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if rr['counts'] else 'does NOT count'} (pre-window outside "
                f"{(g['pre'] or {}).get('outside_cores')} cores after {g['waited_s']:.0f} s; in-window outside "
                f"{(inwin or {}).get('outside_cores')}; recompiles {rr['recompiles']}); {tr1 - tr0:.0f} s")
            write_result(out, visits, rounds, ids, final=False)
        rr = DP._bcast(a, dist, rr)
        rec("round", **rr)
        n_count += int(rr["counts"])
        r += 1
    if a.rank == 0:
        say("TIMED END")
    if not stub:
        set_arm("loc")  # (the profile's form)
    if a.rank == 0:
        s = write_result(out, visits, rounds, ids, final=True)
        for key, v in s["shapes"].items():
            say(f"RESULT {key}: improvement {FL._f(v['improve_ms'])} ms per iteration (rounds {v['rounds']}, range "
                f"{FL._f(v['improve_min'])}..{FL._f(v['improve_max'])}); d1 {FL._f(v['d1_ms'])}, loc "
                f"{FL._f(v['loc_ms'])}")
        say(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'])}")
    DP._barrier(dist, torch)
    rec("done")
    if a.rank == 0:
        say("done")


def write_result(out: Path, visits: list, rounds: list, ids: dict, final: bool) -> dict:
    s = summarize(visits, rounds, ids)
    res = dict(final=final, profile=PROFILE, shapes=[list(x) for x in SHAPES], arms=ARMS, abba=ABBA, iters=ITERS,
               lines=dict(go_ms=GO_MS, kill_ms=KILL_MS, min_rounds=DP.MIN_ROUNDS, frozen="lead 2026-12-22"),
               geometry="plan 25 step 1e's served-like layout (bench/dcheck.py at 72e36b3e) for the ids; the timed "
                        "windows the warm form", summary=s, rounds=rounds, visits=visits)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=DP.TARGET_ROUNDS)
    ap.add_argument("--max-rounds", type=int, default=DP.MAX_ROUNDS)
    ap.add_argument("--time-end-s", type=float, default=7800.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=8700.0)
    ap.add_argument("--warm-stall-s", type=float, default=2400.0, help="a shape's warm-up pass 0 bound (cold compiles)")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--gate-line", type=float, default=DP.GATE_LINE)
    ap.add_argument("--gate-max-wait-s", type=float, default=DP.GATE_MAX_WAIT_S)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    if a.worker:
        worker(a)
        return 0
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())
