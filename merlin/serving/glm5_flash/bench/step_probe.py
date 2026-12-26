"""Where the time of an MTP k 3 decode iteration goes, at AgentX C64's and C32's row counts.

    python -m merlin.serving.glm5_flash.bench.step_probe --out DIR [--study c64|c32] [--draws FILE]   (32 cores, timed, alone)

Each arm takes one part out of the real chained iteration of the decode pool AGENTX_UC_C64_PD_D (4 DP groups x TP8), so a
difference holds what overlap and rank waits leave of that part. The arms (outputs are wrong by design; timing only):
  base, base2  as served, on replayed expert picks; the same thing twice shows the noise
  even         every rank gets the call's mean number of expert work items (an iteration's sum is kept)
  noitem       no work item on any rank
  xh, bf       (c64) no comb Sinkhorn in the decode seams; BF16 cross-rank partials (bench/step_forms.py)
  base = static (perf-sim, SIMULATED) + gap (noitem - static) + items (even - noitem) + waits (base - even)

RESULTS, MEASURED on the device except `static`, ms per iteration, 8 counting rounds each, |base - base2| <= 0.08:
  study, question                       rows x context  base   even   noitem  static  gap   items  waits
  c64: which part is worth a plan?      24 x 786,432   62.23  59.41  45.21   38.15   7.06  14.20  2.82
                                        16 x 786,432   52.08  49.31  37.54   32.51   5.03  11.77  2.77
  c32: 2 requests per DP group: is       8 x 262,144   37.73  34.60  26.65   22.41   4.23   7.95  3.13
  32 ms (92.4 tok/s/user) near?          8 x 786,432   38.72  35.47  27.51   23.39   4.13   7.95  3.26
  c64: base - xh = 0.47 / 0.60 and base - bf = 0.63 / 0.53 ms at 24 / 16 rows: neither was worth a plan.
  c32: no. 37.73 ms, and without any expert work the step still takes 26.65.
An arm without collectives was measured too and dropped: its local stand-ins ran about 7 ms slower than simulated, so it
priced the stand-ins. What the collectives cost is still open.

Expert picks. The numbers above replay a private recording of the served engine's picks on source code: the busiest rank had
8.3 / 7.5 / 6.0 items per call at 24 / 16 / 8 rows. --draws takes such a recording: an .npz whose `ids` [draws, 42 MoE layers,
96 rows (4 groups x 24), 8] are expert ids. The default (`public_draws`) is built from the public
bench/data/plan21_generic_routing.npz: busiest rank 8.8 / 8.1 / 6.4 items, so expect somewhat different base, even and items
times (noitem does not depend on the picks).
The picks are data only: the routing kernel's per-row bias `bias_r` is lifted at the wanted experts, and for noitem the owner
map is zero; no graph changes. Before any timing every rank compares the kernel's own item counts with the owner rule's
(`moe_placement.owner_reference`). The draft layer has no recorded picks and gets uniformly random ones.

Method: a visit is ITERS pipelined iterations, each on the next draw; its value is the median read-to-read time. A round
visits the arms rotated, then mirrored, behind the quiet gate; a difference is the median over the counting rounds. INVALID:
under MIN_ROUNDS counting rounds, |base - base2| over AA_MS at a shape, a graph compiled in a timed round, or an
unfinished run. --study c32 repeats 16 x 786,432 as a control (measured 52.07 with the recording)."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL

MOD = "merlin.serving.glm5_flash.bench.step_probe"
PROFILE = "AGENTX_UC_C64_PD_D"
PUBLIC = Path(__file__).with_name("data") / "plan21_generic_routing.npz"
ARMS = {"base": ("served", "replay"), "even": ("served", "even"), "noitem": ("served", "none"),
        "xh": ("xh", "replay"), "bf": ("bf", "replay"), "base2": ("served", "replay")}  # (blocks' form, expert work)
ITERS, DRAWS, ROWS = 24, 12, 96
ROUNDS, MAX_ROUNDS, MIN_ROUNDS, AA_MS = 8, 12, 5, 0.4
SHORT = 8  # stripes of every request but a group's first, which has the bucket's: together they fit the arena
START_BACK = 96  # a visit's first rows lie this far before the extent's end: 3 positions per iteration stay inside
ITEM_ROWS = 16  # rows per work item (`moe.ITEM_ROWS`)
LAYERS_CHECKED, MTP_LAYER = (3, 24, 44), 45
LIFT = 4.0  # over any sigmoid score (<= 1)
T0 = time.time()


@dataclasses.dataclass(frozen=True)
class Study:
    static: dict  # (verify rows per DP group, context bucket) -> one iteration's SIMULATED static ms (block_gate, rank 0)
    arms: tuple
    config: dict = dataclasses.field(default_factory=dict)  # engine-config fields that differ from the served pool's


STUDIES = {
    "c64": Study({(24, 786432): 38.152, (16, 786432): 32.505}, tuple(ARMS)),  # block_gate arm k3srv
    "c32": Study({(8, 262144): 22.414, (8, 786432): 23.386, (16, 786432): 32.692},  # arms c32n, c32n, c32x
                 ("base", "even", "noitem", "base2"),
                 dict(spec_rows=(8, 16), dsa_cp_fuse_rows=(8, 16),
                      dsa_cp_combine_buckets=((8, 262144), (8, 786432)))),
}


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def name(shape: tuple) -> str:
    return f"{shape[0]}x{shape[1]}"


def visit_order(arms: tuple, r: int) -> tuple:
    a = arms[r % len(arms):] + arms[:r % len(arms)]
    return a + a[::-1]


def rows_of(B: int) -> list:
    """The replayed call's rows (4 groups x 24, group-major) that B rows per group take: each group's first."""
    return [24 * g + i for g in range(4) for i in range(B)]


def items(ids, L: int) -> list:
    """The 32 ranks' work items of one call ids [M, 8] at layer L, by the owner rule in plain Python."""
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    sel = np.zeros((len(ids), PL.N_EXPERTS), int)
    np.put_along_axis(sel, np.asarray(ids, int), 1, 1)
    return PL.owner_reference(sel, L, ITEM_ROWS)[1]


def even_ids(L: int, rows: int, m: int, rng):
    """[rows, 8] distinct experts per row that give every rank exactly m work items: m of its home experts, their rows
    split evenly (equal loads: the owner rule moves nothing)."""
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    per = rows * 8 // PL.EP_RANKS
    if not (1 <= m <= min(PL.EXPERTS_PER_RANK, per) and -(-per // m) <= ITEM_ROWS):
        raise ValueError(f"no even call of {m} items per rank at {rows} rows")
    seq = []
    for r in range(PL.EP_RANKS):
        for i, e in enumerate(rng.permutation(PL.experts(L, r))[:m]):
            seq += [e] * (per // m + (i < per % m))
    return np.asarray(seq).reshape(8, rows).T  # (an expert's rows are consecutive and fewer than `rows`)


def calls_of(ids, B: int, seed: int = 2001) -> dict:
    """{load: per draw {layer: [4 B, 8]}} for the calls ids [draws, 42, 96, 8], the draft layer's random ones added. The
    even calls' whole item counts follow the running sum of the replayed means, layer by layer."""
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    rng, replay, even = np.random.default_rng(seed), [], []
    for d in ids:
        c = {L: x[rows_of(B)].astype(int) for L, x in zip(PL.MOE_LAYERS, d)}
        c[MTP_LAYER] = np.stack([rng.permutation(PL.N_EXPERTS)[:8] for _ in range(4 * B)])
        replay.append(c)
        even.append({})
        cum = 0.0
        for L, x in c.items():
            was, cum = round(cum), cum + sum(items(x, L)) / PL.EP_RANKS
            even[-1][L] = even_ids(L, 4 * B, round(cum) - was, rng)
    return {"replay": replay, "even": even}


def public_draws():
    """[DRAWS, 42, 96, 8] picks from the repository's routing of generic text (layers 3 and 44, 32 steps of 4 groups x 16
    rows): a call's group takes 16 rows of one step and 8 of the next, and layer L takes a recorded layer's picks with
    each expert renamed to the one that L's tables keep in the same place (home rank, copy group), which keeps the load
    of every rank."""
    import numpy as np

    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    def places(L):
        src, out = PL.decode_table()[L], []
        for r in range(PL.EP_RANKS):
            hot = [g[r] for g in src]
            out += hot + [e for e in PL.experts(L, r) if e not in hot]
        return out

    z = np.load(PUBLIC)
    steps, layers = z["ids"], z["layers"].tolist()
    rows = np.arange(64).reshape(4, 16)
    out = np.empty((DRAWS, len(PL.MOE_LAYERS), ROWS, 8), np.uint16)
    for j, L in enumerate(PL.MOE_LAYERS):
        k = j % len(layers)
        to = np.empty(PL.N_EXPERTS, int)
        to[places(layers[k])] = places(L)
        for d in range(DRAWS):
            a, b = steps[2 * d, k], steps[2 * d + 1, k]
            out[d, j] = to[np.concatenate([np.concatenate([a[g], b[g[:8]]]) for g in rows])]
    return out


def draws_of(path: Path | None):
    import numpy as np

    if path is None:
        return public_draws()
    ids = np.load(path)["ids"]
    if ids.ndim != 4 or ids.shape[1:] != (42, ROWS, 8):
        raise SystemExit(f"{path}: ids {ids.shape}, not [draws, 42, {ROWS}, 8]")
    return ids


def layout(ecfg, shape: tuple, r: int) -> list:
    """Per request of a DP group (arena base, extent, first row's position), logical tokens: disjoint whole-stripe
    extents past the scratch stripe; the first request is as deep as the bucket."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp = int(ecfg.arena_cp)
    S = dsa.stripe(cp)
    rng, out, at = random.Random(f"2020:{shape}:{r}"), [], S
    for i in range(shape[0] // ecfg.spec_n):
        ext = SHORT * S if i else -(-shape[1] // S) * S
        out.append((at, ext, rng.randrange(ext - 131072 if i == 0 else 32768, ext - START_BACK + 1)))
        at += ext
    if at > int(ecfg.arena_tokens) * cp:
        raise RuntimeError(f"{name(shape)}: the extents end at {at}, past the arena")
    return out


def plan_of(ecfg, shape: tuple, r: int):
    """Round r's plan, the same for every arm: every request with a slot, a KDA ring and an arena extent of its own."""
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.bench import moe_local_ladder as ML
    from merlin.serving.glm5_flash.service import settings as S

    if S.stub_enabled():  # (the CPU stub knows no request in a real slot)
        return DPL.iter_plan(ecfg, *shape, "warm", salt=20 + r)
    return ML.served_plan(ecfg, *shape, layout(ecfg, shape, r), salt=20 + r)


def summarize(study: Study, visits: list, rounds: list, done: bool = True) -> dict:
    ok, out = [r["round"] for r in rounds if r["counts"]], {}
    for shape, static in study.static.items():
        by = []
        for r in ok:
            m = {a: [v["rr_med_ms"] for v in visits if (v["round"], v["shape"], v["arm"]) == (r, name(shape), a)]
                 for a in study.arms}
            if all(len(x) == 2 for x in m.values()):
                by.append({a: statistics.mean(x) for a, x in m.items()})
        cell = out[name(shape)] = dict(rounds=len(by))
        if by:
            ms = {a: statistics.median(m[a] for m in by) for a in study.arms}
            d = {a: [m["base"] - m[a] for m in by] for a in study.arms if a != "base"}
            cell.update(ms={a: round(x, 3) for a, x in ms.items()},
                        parts=dict(static_sim=static, gap=round(ms["noitem"] - static, 3),
                                   items=round(ms["even"] - ms["noitem"], 3), waits=round(ms["base"] - ms["even"], 3)),
                        base_minus={a: dict(ms=round(statistics.median(x), 3), lo=round(min(x), 3), hi=round(max(x), 3))
                                    for a, x in d.items()})
    noise = max((abs(c["base_minus"]["base2"]["ms"]) for c in out.values() if "ms" in c), default=0.0)
    why = [w for w, bad in (("the run did not finish", not done),
                            (f"under {MIN_ROUNDS} counting rounds",
                             min(c["rounds"] for c in out.values()) < MIN_ROUNDS),
                            ("a graph compiled in a timed round", any(r.get("recompiles") for r in rounds)),
                            (f"base and base2 differ by over {AA_MS} ms", noise > AA_MS)) if bad]
    return dict(counting_rounds=len(ok), rounds=len(rounds), shapes=out, invalid=why,
                verdict="INVALID" if why else "MEASURED")


# ---------------------------------------------------------------------------------------------------- rank side


def r_route(x, keep, w):
    """The served routing kernel's work-item table of the rows x (item_e, n_items)."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    out = moe.route_tables(x, w, keep)
    return out[3].contiguous(), out[4].contiguous()


def lift(ids, rows: int):
    """The routing kernel's bias [rows, 288] fp32 under which row t picks exactly ids[t]."""
    import torch

    b = torch.zeros(rows, 288, dtype=torch.float32)
    b[: len(ids)].scatter_(1, torch.as_tensor(ids.astype("int64")), LIFT)
    return b


class Load:
    """The expert work on the engine: each layer's `bias_r` (the picks) and `own_po` (zero: no rank owns any)."""

    def __init__(self, eng, stub: bool):
        from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

        self.eng, self.stub, self.bias, self.zero = eng, stub, {}, None
        if not stub:
            self.po = {L: self.ffn(L)["own_po"] for L in (*PL.MOE_LAYERS, MTP_LAYER)}

    def ffn(self, L: int) -> dict:
        return (self.eng.wm if L == MTP_LAYER else self.eng.w[L])["ffn"]

    def put(self, a, shapes, dist, rec, say) -> None:
        """Every call on the device; the kernel's own item counts against the owner rule's (one rank off: no run)."""
        import torch

        from merlin.serving.glm5_flash.neuron import runtime as rt
        from merlin.serving.glm5_flash.neuron.ops import moe

        if self.stub:
            return
        eng, dev = self.eng, self.eng.dev
        self.zero = torch.zeros_like(next(iter(self.po.values())))
        ids, route, bad, busiest = draws_of(a.draws), rt.compile(r_route), [], {}
        for shape in shapes:
            M = 4 * shape[0]
            x = torch.randn(M, eng.w[3]["ffn"]["gate"].shape[1], generator=torch.Generator().manual_seed(5))
            x, keep = x.to(torch.bfloat16).to(dev), torch.ones(M, 1, dtype=torch.float32).to(dev)
            for load, draws in calls_of(ids, shape[0]).items():
                self.bias[shape, load] = [{L: lift(c, moe.ACTIVE_MAX_M).to(dev) for L, c in d.items()} for d in draws]
                for L in (*LAYERS_CHECKED, MTP_LAYER):
                    w = self.ffn(L)
                    for d, c in enumerate(draws):
                        want = items(c[L], L)
                        busiest.setdefault(f"{name(shape)} {load}", []).append(max(want))
                        for po, n in ((w["own_po"], want[a.rank]), (self.zero, 0)):
                            lifted = {**w, "bias_r": self.bias[shape, load][d][L], "own_po": po}
                            got = int(route(x, keep, lifted)[1].cpu().reshape(-1)[0])
                            if got != n:
                                bad.append((name(shape), load, L, d, got, n))
        flag = torch.tensor([len(bad)])
        dist.all_reduce(flag)
        busiest = {k: round(statistics.mean(v), 3) for k, v in busiest.items()}
        rec("replay", bad=bad[:20], n_bad=len(bad), busiest=busiest)
        if int(flag):
            raise RuntimeError(f"the device's work items are not the replay's ({int(flag)}, all ranks): {bad[:3]}")
        say(f"RESULT replay check passed on every rank; the busiest rank's items per call: {busiest}")

    def arm(self, load: str) -> None:
        if not self.stub:
            for L, po in self.po.items():
                self.ffn(L)["own_po"] = self.zero if load == "none" else po

    def draws(self, shape: tuple, load: str) -> list:
        return [{}] if self.stub else self.bias[shape, "replay" if load == "none" else load]

    def use(self, draw: dict) -> None:
        for L, t in draw.items():
            self.ffn(L)["bias_r"] = t


def chain(eng, xch, plan, use, draws: list) -> dict:
    """ITERS + 1 pipelined verify iterations in the served order, each on its own draw: the read-to-read times."""
    use(draws[0])
    eng.spec_read(eng.spec_launch(plan))
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        use(draws[0])
        h, reads = eng.spec_launch(plan), []
        for i in range(ITERS):
            use(draws[(i + 1) % len(draws)])
            h2 = eng.spec_launch(plan, h)
            xch(None)
            eng.spec_read(h)
            reads.append(time.perf_counter())
            h = h2
        eng.spec_read(h)
        reads.append(time.perf_counter())
    finally:
        gc.enable()
        gc.unfreeze()
    rr = [(y - x) * 1e3 for x, y in zip(reads, reads[1:])]
    return dict(rr_med_ms=round(statistics.median(rr), 4), rr_ms=[round(x, 3) for x in rr])


def worker(a) -> None:
    import torch
    import torch.distributed as dist

    log, out, study = DP._init(a), Path(a.out), STUDIES[a.study]
    rec, shapes = DP.Records(out, a.rank), tuple(study.static)
    from merlin.serving.glm5_flash.bench import step_forms as SF
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):
        if a.rank == 0:
            log(DP.ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and ecfg.spec_n == 4, (S.profile().name, ecfg)
    ecfg = dataclasses.replace(ecfg, **study.config)
    rec("config", stub=stub, ecfg=ecfg.to_dict())
    barrier = functools.partial(DP._barrier, dist, torch)
    t0 = time.time()
    eng, xch = W.build_engine(ecfg, a.rank, a.world, log), W.Exchange(a.rank)
    say(f"{PROFILE}, study {a.study}: engine in {time.time() - t0:.0f} s{' (STUB)' if stub else ''}")

    # 1. the served engine's start-up self-test (it exits the rank on a failure), before any form exists
    slog = functools.partial(log, DP.ECHO_TAG) if a.rank == 0 else log
    res = ST.run_engine(eng, a.rank, a.world, slog, stub=stub, release=None if stub else W._release_quiet)
    rec("selftest", cases=res)
    say(f"SELFTEST passed: {len(res)} cases")
    W._release(log, "self-test")
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")

    # 2. the calls, the forms, every arm warm at every shape
    load = Load(eng, stub)
    load.put(a, shapes, dist, rec, say)
    forms = None if stub else SF.Forms(eng)

    def arm_on(arm: str) -> None:
        if forms is not None:
            forms.use(ARMS[arm][0])
        load.arm(ARMS[arm][1])

    def visit(shape, arm, plan) -> dict:
        """One chain of the arm that is on, with the proof that its blocks ran in its form."""
        was = None if stub else dict(forms.launched)
        v = chain(eng, xch, plan, load.use, load.draws(shape, ARMS[arm][1]))
        if not stub:
            ran = {f for f, n in forms.launched.items() if n != was[f]}
            if ran != {ARMS[arm][0]}:
                raise RuntimeError(f"{arm} {name(shape)}: its decode blocks ran as {ran}")
        return v

    def finite(shape, arm, r) -> None:
        """One untimed iteration of the arm that is on, read back whole (a row that is not finite would not pick its
        lifted experts)."""
        load.use(load.draws(shape, ARMS[arm][1])[0])
        h = eng.spec_launch(plan_of(ecfg, shape, r))
        eng.spec_read(h)
        if not stub and not bool(torch.isfinite(h.streams.detach().cpu().float()).all()):
            raise RuntimeError(f"{arm} {name(shape)}: the iteration's streams are not finite")

    for shape in shapes:
        for arm in study.arms:
            if not stub:
                W._release_quiet()
            say(f"WARM-BEGIN {arm} spec {name(shape)}")
            arm_on(arm)
            DP.sync_launches(eng, barrier, True)
            try:
                finite(shape, arm, -1)
            finally:
                DP.sync_launches(eng, None, False)
            say(f"WARM-END {arm} {name(shape)}")
            arm_on(arm)  # (sync_launches took the forms' hook out)
            visit(shape, arm, plan_of(ecfg, shape, -3))  # (the pipelined form, untimed)
    W._release(log, "warm-up")

    # 3. the rounds
    visits, rounds = [], []
    hl1, g0 = out / "hostload_1s.tsv", 0 if stub else FL.graphs()
    idle_from, n_count, r = time.time(), 0, 0
    while not DP._bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s):
        g = DP.gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for shape in shapes:
            line, plan = [], plan_of(ecfg, shape, r)
            for arm in visit_order(study.arms, r):
                arm_on(arm)
                barrier()
                v = dict(round=r, shape=name(shape), arm=arm, **visit(shape, arm, plan))
                rec("visit", **v)
                visits.append(v)
                line.append(f"{arm} {v['rr_med_ms']:.2f}")
            say(f"round {r} {name(shape)}: " + " ".join(line))
        idle_from, rr = time.time(), None
        for shape in shapes:  # (the arms share the KDA pools: nothing they left there may reach base's routing)
            arm_on("base")
            finite(shape, "base", r)
        if a.rank == 0:
            hz, rows = DP.read_hostload(hl1, tail_bytes=1 << 16)
            rr = dict(round=r, counts=bool(g["quiet"]), gate_wait_s=g["waited_s"], pre=g["pre"],
                      in_window=DP.window_load(rows, hz, tr0, idle_from), recompiles=0 if stub else FL.graphs() - g0)
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if rr['counts'] else 'does NOT count'}; recompiles {rr['recompiles']}")
            write_result(out, a, visits, rounds, False)
        rr = DP._bcast(a, dist, rr)
        rec("round", **rr)
        n_count, r = n_count + int(rr["counts"]), r + 1
    if a.rank == 0:
        s = write_result(out, a, visits, rounds, True)
        for key, c in s["shapes"].items():
            say(f"RESULT {key} ({c['rounds']} rounds): {c.get('ms')}; parts (*_sim SIMULATED): {c.get('parts')}")
            say(f"RESULT {key}: base minus each arm: {c.get('base_minus')}")
        say(f"VERDICT {s['verdict']} {s['invalid']}")
    barrier()
    rec("done")


def write_result(out: Path, a, visits: list, rounds: list, done: bool) -> dict:
    s = summarize(STUDIES[a.study], visits, rounds, done)
    (out / "result.json").write_text(json.dumps(dict(
        profile=PROFILE, study=a.study, picks="--draws" if a.draws else PUBLIC.name, done=done, summary=s, rounds=rounds,
        visits=visits), indent=1, default=str))
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--study", choices=tuple(STUDIES), default="c64")
    ap.add_argument("--draws", type=Path, help="recorded expert picks (.npz, see above); default: the public ones")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=ROUNDS, help="counting rounds wanted")
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--time-end-s", type=float, default=5700.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=6600.0, help="the ranks are killed past this")
    ap.add_argument("--warm-stall-s", type=float, default=1200.0, help="a shape's warm-up pass 0 bound (cold compiles)")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--gate-line", type=float, default=4.0, help="cores of outside load a counting round may start at")
    ap.add_argument("--gate-max-wait-s", type=float, default=DP.GATE_MAX_WAIT_S)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    a.extra_argv = ("--study", a.study)
    if a.draws:
        a.draws = a.draws.resolve()
        draws_of(a.draws)  # (before any rank starts)
        a.extra_argv += ("--draws", str(a.draws))
    FL.PROFILE, FL.MOD = PROFILE, MOD  # (the ranks' GLM_PROFILE and argv)
    if a.worker:
        worker(a)
        return 0
    return FL.launch(a)


if __name__ == "__main__":
    sys.exit(main())
