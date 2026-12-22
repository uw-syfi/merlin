"""glm-agentx-uc-c32 plan 34, step 1 (one LNC2 core, a world of 1, no collective): on-device timing of the decode pool's
routed kernel natively at M 96 (`moe_fp8_m128_nki.moe_fp8_rows_tkg_m128` with plan 34's ceil PSUM splits) against the
parent's served form (the same work items padded to 128 kernel rows), on real layer-3 and layer-44 weights of the
critical rank's 13-row stack (decode copies) and the owner rule's tables on generic text; M 64 (the M <= 64 kernel, its
own steps) is the control.

    python -m merlin.serving.glm5_flash.bench.m96_probe --out DIR [--not-before HH:MM] [--rounds 4]

Rows, per MoE layer of LAYERS (3, 44) and M (96; 64 the control), STEPS = 8 steps of M rows (plan 21 step 1's j62 rows):
  ids     the top-8 expert ids of the served engine's decode on generic natural text (glm5-trn2 plan 4 job j8, set
          generic_d16, the routing moe_decode_copies.json was fitted on; never the evaluator's prompts or seed):
          step b = rows [b M, (b + 1) M) of the layer's row stream in bench/data/plan21_generic_routing.npz (as j62);
  rows    seeded normed rows x the layer's post-attention norm (`selftest._normed_rows`, j62's seeds) and seeded routing
          weights in [0.1, 1.1) (the kernel's time and the owner rule depend on the ids only);
  tables  the owner rule (`moe_placement.owner_reference`: the routing kernel's owner stage, which `moe.owner_audit`
          checks bit for bit) -> the step's critical rank (the largest load, the lowest id on ties) -> its owned decode
          slots (`owned_slots`) -> `moe.row_items` / `first_item_expert` over its 12 decode slots on the 13-row stack
          (the routing kernel's tables, `moe.route_audit`): N96 / N64 on their own rows; P128 the same items with the
          gather / scatter columns widened to 128 rows (m_kernel PAD_ROWS: the parent's `moe.kernel_rows` padding);
  weights `moe.shard_ffn(decode_copies=True)` of each step's critical rank (the D pool's shard) on the core.
Arms, each the routed kernel alone in a compiled region (`moe._active_kernel`; the routing is not timed):
  N96   M 96 natively (this commit: TS = SS = 2, M 128's down windows);
  P128  the parent's served form: the same M 96 items on 128 kernel rows (32 zero rows in no work item);
  N64   the control: `moe_fp8_rows_tkg` (the M <= 64 kernel, unchanged) at M 64 on its own steps.
Checks first (safeguard 1; on a failure both sides are printed and recorded and the probe exits 3 before any timing):
  bitwise  (the frozen line) every M 96 step of both layers: N96's partials [2, H, 96] bit for bit P128's on the 96
           rows (raw bytes); and the served fused path (`moe.routed_fp8_active_fused`: the routing kernel's owner form +
           the routed kernel) natively vs padded (m_kernel PAD_ROWS) on 96 normed rows with `selftest.route_keep`
           validity, on each layer's first critical rank, through `selftest.moe_native_check`;
  fp32     N96 and N64 on their first step and the fused path vs the fp32 CPU reference (`selftest.moe_reference`, exact
           block dequant) of the rank's owned pairs, <= TOL_REF;
  repeat   N96 twice on the same inputs: bit for bit;
  items    every step: the native tables' item count = the owner rule's load of the critical rank.
Timing (no profiler, no NTFF, no DGE notifications; host wall clock), j62's: per step WARM launches, then N_BEST waited
launches (the fastest: best) and N_CHAIN chains of CHAIN_K back-to-back launches waited once (the fastest chain /
CHAIN_K: chain). ROUNDS rounds; per round and layer the windows ROUND_ORDER (even rounds N64 P128 N96 N96 P128 N64, odd
rounds N64 N96 P128 P128 N96 N64), each window all STEPS steps of its arm.
Validity (frozen, the job-4 gate): a window is VALID iff its gate sample, the outside load (host /proc/stat
user+nice+system+steal minus the job container's cgroup cpu.stat usage) over the last 2 whole 1 s sampler intervals
taken with the job idle before it, is <= --valid-cores (1.0) CPU (the sampler off the agents' cap 25-28,121-124);
NOT_COMPUTABLE (not valid) if unreadable; the gate waits 10 s at a time while above the line (--quiet-wait-s in all,
then the windows run and their samples mark them); the covering seconds are reported only; a round is VALID iff all of
its windows are. No timed window before --not-before.
Statistic (frozen before data): per (round, layer, arm) and step, the better (min) of the arm's two chain values in the
round; the arm's per-layer value = the mean over the STEPS steps; the round's paired delta per layer = P128 - N96 (us),
the round's delta = the mean over the two layers; governing = the median over the VALID rounds of the round delta.
Reported: best-of-N, N64, each arm's per-layer value, per-layer deltas and per item of the critical rank, the governing
value x 42 MoE layers (the 24-row verify iteration's main layers; arithmetic, the MTP layer not counted).
Lines (plan 34, frozen by the lead 2026-12-21 ~20:50Z, before data):
  BITWISE  any difference in the bitwise checks: KILL (nothing is timed);
  GO       governing >= GO_US (90 us per layer) with >= 2 VALID rounds;
  KILL     governing < KILL_US (45 us);
  PARTIAL  in between (the lead decides); fewer than 2 VALID rounds: NOT EVALUATED.
Information (no line, after the rounds while time allows): layer 3's first critical rank with synthetic tables of 5 / 7
/ 9 items (16 rows each) at M 96, N96 vs P128 in one ABBA round, gated as above: each form's per-item slope.
--dry (CPU only, the NKI simulator, uncompiled regions; plumbing): one step per (layer, M), the checks on real weights,
then the timing loop and the report on a stand-in kernel (no number from it is a measurement).
Writes DIR/summary.json (records, checks, windows, rounds, the statistic and lines, health before / after),
DIR/probe.jsonl, DIR/probe.log and DIR/outside.jsonl (the 1 s host sampler)."""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import dpool as DP
from merlin.serving.glm5_flash.bench import pd_xfer_probe as X

MOD = "merlin.serving.glm5_flash.bench.m96_probe"
ROOT = str(Path(__file__).resolve().parents[4])
DATA = Path(__file__).with_name("data") / "plan21_generic_routing.npz"
WORLD = 32  # the decode-only replica's EP ranks (the owner rule's world); this probe runs one rank's kernels
LAYERS = (3, 44)  # the first MoE layer and the last main-model one (j45 / j51 / j62's layers)
M_NAT, M_PAD, M_CTL = 96, 128, 64  # the 24-row verify's rows natively, padded (the parent), the 16-row control
ARMS = ("N96", "P128", "N64")
STEPS = 8
WARM, N_BEST, N_CHAIN, CHAIN_K = 3, 10, 3, 8  # j62's
SEED = 2100  # j62's row seeds
TOL_REF = 1e-2  # the served kernel vs the fp32 reference of the owned pairs (j62's TOL_OWN; measured ~5e-5)
ROUNDS = 4
ROUND_ORDER = (("N64", "P128", "N96", "N96", "P128", "N64"), ("N64", "N96", "P128", "P128", "N96", "N64"))
GO_US, KILL_US = 90.0, 45.0  # the frozen lines: P128 - N96 per layer (us)
MIN_VALID_ROUNDS = 2
MOE_LAYERS_PER_ITER = 42  # main-model MoE layers (3 .. 44) of a verify iteration
SWEEP_ITEMS = (5, 7, 9)
SWEEP_ORDER = ("P128", "N96", "N96", "P128")
COMM_PORT = 61900
GATE_N = 2  # job 4: whole 1 s sampler intervals in a gate sample, the job idle
GATE_POLL_S = 10.0
# the brief's device health table (hw_error_event, unhealthy_components); neuron0 / 3: stale fabric_error (12-21)
EXPECT_HEALTH = {0: ("5", "fabric_error"), 3: ("5", "fabric_error"), 10: ("2", ""), 14: ("2", ""), 15: ("2", "")}
T0 = time.time()


def expected_health(d: int) -> dict:
    hw, comp = EXPECT_HEALTH.get(d, ("1", ""))
    return {"hw_error_event": hw, "unhealthy_components": comp}


def health_deviations(h: dict, devices=range(16)) -> dict:
    """{neuronN: (read, expected)} for every device whose health differs from the brief's table."""
    out = {}
    for d in devices:
        got = h.get(f"neuron{d}") or {}
        exp = expected_health(d)
        if {k: (got.get(k) or "") for k in exp} != exp:
            out[f"neuron{d}"] = (got, exp)
    return out


# ------------------------------------------------------------------------------------------------- pure (CPU tests)


def step_rows(L: int, M: int, b: int, norm_w, gen_ids):
    """Step b of (layer L, M rows) -> (x [M, H] bf16, routing weights [M, 8] fp32, ids [M, 8] int64): j62's generic
    rows (`decode_layer_probe.step_rows`, kind "generic")."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.service import selftest as ST

    x = ST._normed_rows(M, moe.HIDDEN, seed=SEED + 1000 * L + 10 * M + b, norm_w=norm_w)
    g = torch.Generator().manual_seed(SEED + 7 * L + M + b)
    return x, torch.rand(M, moe.TOP_K, generator=g) + 0.1, gen_ids[b * M:(b + 1) * M].long()


def owner_tables(ids, wts, L: int, M: int, rank: int | None = None) -> dict:
    """The step's owner choice -> the critical rank (largest load, lowest id on ties; `rank` overrides), its owned
    decode-slot affinities aff12 [M, 12], its tables natively (M rows) and padded (PAD_ROWS rows, M 96 only), the
    owner rule's loads and the rank's item count."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    sel = torch.zeros(M, PL.N_EXPERTS, dtype=torch.int64)
    sel[torch.arange(M).view(M, 1), ids] = 1
    Tb = moe.item_rows(M)
    moved, load = PL.owner_reference(sel.tolist(), L, Tb)
    if rank is None:
        rank = min(r for r in range(WORLD) if load[r] == max(load))
    own = torch.tensor(PL.owned_slots(moved, L, rank), dtype=torch.float32)
    dec = torch.tensor(PL.decode_experts(L, rank), dtype=torch.int64)
    hit = ids.unsqueeze(-1) == dec.view(1, 1, -1)
    aff12 = torch.where(hit, wts.float().unsqueeze(-1), 0.0).sum(1) * own.view(1, -1)
    rows = PL.decode_slot_rows()
    e_first = moe.first_item_expert(aff12, Tb, rows)
    nat = moe.row_items(aff12, Tb, rows=rows) + (e_first,)
    pad = moe.row_items(aff12, Tb, rows=rows, m_kernel=moe.PAD_ROWS) + (e_first,) if M == M_NAT else None
    return dict(rank=rank, aff12=aff12, tables=nat, tables_pad=pad, load=load, items=int(nat[4].item()),
                moves=[int(sum(g)) for g in moved])


def sweep_tables(k: int, M: int = M_NAT, seed: int = 3400) -> dict:
    """Synthetic aff12 [M, 12] with k work items: decode slots 0 .. k-1 each routed from exactly 16 rows (rows 16 j ..
    16 j + 15 mod M), seeded weights in [0.1, 1.1) -> aff12 and its tables natively and padded."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    g = torch.Generator().manual_seed(seed + k)
    aff12 = torch.zeros(M, PL.DECODE_SLOTS)
    for j in range(k):
        rows = [(16 * j + i) % M for i in range(16)]
        aff12[rows, j] = torch.rand(16, generator=g) + 0.1
    Tb, rws = moe.item_rows(M), PL.decode_slot_rows()
    e_first = moe.first_item_expert(aff12, Tb, rws)
    return dict(aff12=aff12, items=k, tables=moe.row_items(aff12, Tb, rows=rws) + (e_first,),
                tables_pad=moe.row_items(aff12, Tb, rows=rws, m_kernel=moe.PAD_ROWS) + (e_first,))


def _mean(v):
    return statistics.mean(v) if v else None


def _r(v, n=4):
    return None if v is None else round(v, n)


def per_round(wins: list) -> list:
    """The frozen statistic's per-round values from the window records (module docstring)."""
    rounds = {}
    for w in wins:
        rounds.setdefault(w["round"], []).append(w)
    out = []
    for rnd in sorted(rounds):
        ws = rounds[rnd]
        row = dict(round=rnd, windows=len(ws), valid=bool(len(ws) == len(LAYERS) * len(ROUND_ORDER[0])
                                                          and all(w["valid"] for w in ws)), layers={})
        for L in LAYERS:
            v = {}
            for arm in ARMS:
                reps = [w for w in ws if w["layer"] == L and w["arm"] == arm]
                for stat in ("chain_ms", "best_ms"):
                    if not reps:
                        v[f"{arm}_{stat}"] = None
                        continue
                    n = min(len(w[stat]) for w in reps)
                    v[f"{arm}_{stat}"] = _r(_mean([min(w[stat][s] for w in reps) for s in range(n)]))
            for stat in ("chain", "best"):
                p, q = v.get(f"P128_{stat}_ms"), v.get(f"N96_{stat}_ms")
                v[f"delta_{stat}_us"] = None if p is None or q is None else round(1e3 * (p - q), 2)
            row["layers"][str(L)] = v
        for stat in ("chain", "best"):
            d = [row["layers"][str(L)][f"delta_{stat}_us"] for L in LAYERS]
            row[f"delta_{stat}_us"] = None if None in d else round(_mean(d), 2)
        out.append(row)
    return out


def verdict(rounds: list, bitwise_ok: bool | None) -> dict:
    """The frozen lines on the per-round values: BITWISE first, then GO / PARTIAL / KILL on the governing statistic
    (the median over VALID rounds of the round's chain delta), NOT EVALUATED below MIN_VALID_ROUNDS."""
    valid = [r for r in rounds if r["valid"] and r["delta_chain_us"] is not None]
    gov = round(statistics.median(r["delta_chain_us"] for r in valid), 2) if len(valid) >= MIN_VALID_ROUNDS else None
    per_layer = {}
    for L in LAYERS:
        per_layer[str(L)] = {
            k: (round(statistics.median(r["layers"][str(L)][k] for r in valid), 4)
                if valid and all(r["layers"][str(L)][k] is not None for r in valid) else None)
            for k in ("delta_chain_us", "delta_best_us", "N96_chain_ms", "P128_chain_ms", "N64_chain_ms",
                      "N96_best_ms", "P128_best_ms", "N64_best_ms")}
    if bitwise_ok is False:
        v = "KILL (bitwise)"
    elif bitwise_ok is None:
        v = "NOT EVALUATED (bitwise checks missing)"
    elif gov is None:
        v = f"NOT EVALUATED (< {MIN_VALID_ROUNDS} valid rounds)"
    else:
        v = "GO" if gov >= GO_US else "KILL" if gov < KILL_US else "PARTIAL"
    return dict(verdict=v, governing_us=gov, valid_rounds=[r["round"] for r in valid], rounds=len(rounds),
                go_us=GO_US, kill_us=KILL_US, per_layer_median=per_layer,
                per_iteration_ms_42=None if gov is None else round(gov * MOE_LAYERS_PER_ITER / 1e3, 3))


def sweep_fit(sw: list) -> dict:
    """Each arm's chain per item count (the better of its reps) and its least-squares slope / intercept (ms)."""
    out = {}
    for arm in ("N96", "P128"):
        reps = [w for w in sw if w["arm"] == arm]
        if not reps:
            continue
        ks = reps[0]["items"]
        ys = [min(w["chain_ms"][i] for w in reps) for i in range(len(ks))]
        kx = _mean(ks)
        sxx = sum((k - kx) ** 2 for k in ks)
        slope = sum((k - kx) * (y - _mean(ys)) for k, y in zip(ks, ys)) / sxx if sxx else None
        out[arm] = dict(items=ks, chain_ms=[round(y, 4) for y in ys], slope_ms=_r(slope, 5),
                        intercept_ms=None if slope is None else round(_mean(ys) - slope * kx, 4),
                        valid=all(w["valid"] for w in reps))
    if "N96" in out and "P128" in out and None not in (out["N96"]["slope_ms"], out["P128"]["slope_ms"]):
        out["delta_slope_us_per_item"] = round(1e3 * (out["P128"]["slope_ms"] - out["N96"]["slope_ms"]), 2)
    return out


# ------------------------------------------------------------------------------------------------- rank side


class Ctx:
    """The probe process's logger, records (one JSON line each in DIR/probe.jsonl, flushed) and job-4 gate."""

    def __init__(self, a):
        self.a, self.out = a, Path(a.out)
        self.path = self.out / "probe.jsonl"
        self.path.write_text("")
        self.quiet_left = a.quiet_wait_s
        self.log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()} cpus "
                 f"{len(os.sched_getaffinity(0))} dry {a.dry}")

    def log(self, *x):
        print(f"[{time.time() - self.a.t0:8.1f}s]", *x, flush=True)

    def say(self, *x):
        """A progress line echoed to the job's output by the launcher."""
        self.log(DP.ECHO_TAG, *x)

    def rec(self, kind: str, **kw):
        with open(self.path, "a") as fh:
            fh.write(json.dumps(dict(kind=kind, t=round(time.time(), 3), **kw), default=str) + "\n")

    def fail(self, what: str, **vals):
        """A check failed: print both sides, record, exit 3 (safeguard 1)."""
        self.log(f"CHECK FAILED: {what}: {vals}")
        self.rec("check_failed", what=what, **{k: str(v) for k, v in vals.items()})
        raise SystemExit(3)

    def gate(self) -> dict:
        """The job-4 gate: the outside load over the last GATE_N whole 1 s sampler intervals since the job went idle;
        while above the line wait GATE_POLL_S (quiet_left in all, then the window runs) -> the gate sample + mark."""
        path = self.out / "outside.jsonl"
        while time.time() < self.a.not_before:
            self.say(f"quiet gate: {self.a.not_before - time.time():.0f} s to the not-before time")
            time.sleep(min(60.0, max(0.0, self.a.not_before - time.time())))
        t_idle, waited, told = time.time(), 0.0, -1e9
        while True:
            w = X.quiet_idle(path, t_idle, GATE_N)
            if w is None:
                if time.time() - t_idle > 30.0:
                    w = dict(mark="NOT_COMPUTABLE", why="no sampler rows since the job went idle")
                    break
                time.sleep(0.1)
                continue
            o = w.get("outside_pct")
            if o is None or o <= 100.0 * self.a.valid_cores or self.quiet_left <= 0:
                break
            if time.time() - told >= 60.0:
                self.say(f"quiet gate: outside {o}% of a CPU with the job idle (cap {w.get('cap_busy_pct')}%): waiting "
                         f"({self.quiet_left:.0f} s of quiet wait left)")
                told = time.time()
            time.sleep(GATE_POLL_S)
            waited += GATE_POLL_S
            self.quiet_left -= GATE_POLL_S
        o = w.get("outside_pct")
        mark = "NOT_COMPUTABLE" if o is None else "ok" if o <= 100.0 * self.a.valid_cores else "INVALID"
        return dict(waited_s=waited, mark=mark, **{k: w.get(k) for k in ("t0", "t1", "outside_pct", "cap_busy_pct",
                                                                          "container_pct", "host_busy_pct", "why")})


def _call(k, *args):
    return k[2](*args)


def time_steps(fn, args_list, wait, counts=(WARM, N_BEST, N_CHAIN, CHAIN_K)) -> list[tuple[float, float]]:
    """Per step: (the fastest of N_BEST waited launches, the fastest of N_CHAIN chains of CHAIN_K launches / CHAIN_K),
    ms (j62's `time_steps`)."""
    warm, n_best, n_chain, chain_k = counts
    res = []
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        for args in args_list:
            out = None
            for _ in range(warm):
                out = fn(*args)
            wait(out)
            best = chain = float("inf")
            for _ in range(n_best):
                t = time.perf_counter()
                wait(fn(*args))
                best = min(best, time.perf_counter() - t)
            for _ in range(n_chain):
                t = time.perf_counter()
                for _ in range(chain_k):
                    out = fn(*args)
                wait(out)
                chain = min(chain, (time.perf_counter() - t) / chain_k)
            res.append((round(best * 1e3, 4), round(chain * 1e3, 4)))
    finally:
        gc.enable()
        gc.unfreeze()
    return res


def worker(a) -> None:
    import numpy as np
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    DP.pin_off_cap()
    torch.set_num_threads(4)
    ctx = Ctx(a)
    if a.dry:  # CPU: the NKI simulator, regions uncompiled
        dev, compile_, wait = torch.device("cpu"), (lambda f: f), (lambda out: None)
    else:
        rt.backend()
        dev, compile_, wait = rt.device(0), rt.compile, rt.wait
    steps = 1 if a.dry else STEPS
    z = np.load(DATA)
    gen = {int(L): torch.from_numpy(z["ids"][:, i].astype(np.int64).reshape(-1, moe.TOP_K))
           for i, L in enumerate(z["layers"])}
    cfg = TextConfig.from_model_dir(os.environ.get("GLM_MODEL_DIR", "/model"))
    ck = Checkpoint(cfg.model_dir)
    norm = {L: ck.get(f"layers.{L}.post_attention_layernorm.weight") for L in LAYERS}
    plan = {}
    for L in LAYERS:
        for M in (M_NAT, M_CTL):
            plan[(L, M)] = []
            for b in range(steps):
                x, wts, ids = step_rows(L, M, b, norm[L], gen[L])
                plan[(L, M)].append(dict(x=x, **owner_tables(ids, wts, L, M)))
            ctx.rec("steps", layer=L, M=M, ranks=[s["rank"] for s in plan[(L, M)]],
                    items=[s["items"] for s in plan[(L, M)]], loads=[s["load"] for s in plan[(L, M)]],
                    moves=[s["moves"] for s in plan[(L, M)]])
            ctx.say(f"L{L} M{M}: critical ranks {[s['rank'] for s in plan[(L, M)]]}, items "
                    f"{[s['items'] for s in plan[(L, M)]]}")
    f = {Mk: compile_(functools.partial(_call, moe._active_kernel({}, Mk))) for Mk in (M_CTL, M_NAT, M_PAD)}
    f_fused, f_fused_pad = compile_(ST._moe_fused_region), compile_(ST._moe_fused_pad_region)
    f_route = compile_(ST._moe_route_region)
    fused_keys = ("w_gu13", "w_gu_sc13", "w_dn13", "w_dn_sc13", "gate_kpx", "oh_kp", "bias_r", "own_hs", "own_po")
    stacks, cpu_w, fused_w = {}, {}, {}
    for L in LAYERS:
        firsts = {plan[(L, M)][0]["rank"] for M in (M_NAT, M_CTL)}
        for r in sorted({s["rank"] for M in (M_NAT, M_CTL) for s in plan[(L, M)]}):
            t0 = time.time()
            w = moe.shard_ffn(ck, L, r, WORLD, cfg, decode_copies=True)  # the D pool's shard: the 13-row stack
            if not moe.owner_on(w):
                ctx.fail(f"layer {L} rank {r}: the shard has no decode copies")
            stacks[(L, r)] = tuple(t.contiguous().to(dev) for t in moe.stack_weights(w))
            if r in firsts:  # the fp32 references and the fused check
                cpu_w[(L, r)] = w
            if r == plan[(L, M_NAT)][0]["rank"]:
                fused_w[L] = {k: w[k].contiguous().to(dev) for k in fused_keys}
            ctx.log(f"layer {L} rank {r}: 13-row stack on the core in {time.time() - t0:.1f} s")
            del w
    ctx.say(f"shards loaded: {sorted(stacks)}")

    def args_for(L, s, Mk):
        tabs = s["tables_pad"] if Mk == M_PAD else s["tables"]
        x = s["x"] if Mk == s["x"].shape[0] else moe._pad_rows(s["x"], Mk)
        return (x.contiguous().to(dev),) + stacks[(L, s["rank"])] + tuple(t.contiguous().to(dev) for t in tabs)

    # ---- checks (safeguard 1): every result recorded before any verdict
    bad = []
    for L in LAYERS:
        rows = []
        for b, s in enumerate(plan[(L, M_NAT)]):
            if s["items"] != s["load"][s["rank"]]:
                bad.append(f"L{L} M96 step {b}: items {s['items']} != the owner load {s['load'][s['rank']]}")
            pn = f[M_NAT](*args_for(L, s, M_NAT)).cpu()
            pp = f[M_PAD](*args_for(L, s, M_PAD)).cpu()
            pp96 = pp[..., :M_NAT].contiguous()
            ok = ST.bits_equal(pn, pp96)
            nd = int((pn.view(torch.int32) != pp96.view(torch.int32)).sum()) if pn.shape == pp96.shape else -1
            rows.append(dict(step=b, rank=s["rank"], items=s["items"], bitwise=ok, elements_differ=nd,
                             finite=bool(torch.isfinite(pn).all())))
            if not ok:
                bad.append(f"L{L} M96 step {b} (rank {s['rank']}): native vs padded differ in {nd} elements")
                r0 = int((pn.view(torch.int32) != pp96.view(torch.int32)).any(0).any(0).nonzero()[0])
                ctx.log(f"  L{L} step {b} row {r0} native {pn.sum(0)[:8, r0].tolist()} padded "
                        f"{pp96.sum(0)[:8, r0].tolist()}")
            if b == 0:
                s0n = pn
        ctx.rec("bitwise", layer=L, steps=rows)
        ctx.say(f"L{L} bitwise native vs padded on {len(rows)} M96 steps: {sum(r['bitwise'] for r in rows)} equal")
        s0 = plan[(L, M_NAT)][0]
        rep = f[M_NAT](*args_for(L, s0, M_NAT)).cpu()
        if not ST.bits_equal(s0n, rep):
            bad.append(f"L{L} M96 step 0: a repeated native call differs")
        ref96 = ST.moe_reference(s0["x"], ST.stack_slot_weights(cpu_w[(L, s0["rank"])]), s0["aff12"])
        e96 = ST._rel(s0n.sum(0).t(), ref96)
        c0 = plan[(L, M_CTL)][0]
        p64 = f[M_CTL](*args_for(L, c0, M_CTL)).cpu()
        e64 = ST._rel(p64.sum(0).t(), ST.moe_reference(c0["x"], ST.stack_slot_weights(cpu_w[(L, c0["rank"])]),
                                                       c0["aff12"]))
        x = ST._normed_rows(M_NAT, moe.HIDDEN, seed=5000 + M_NAT, norm_w=norm[L])
        keep = ST.route_keep(M_NAT)
        wf = fused_w[L]
        yn = f_fused(x.to(dev), keep.to(dev), wf).cpu()
        yp = f_fused_pad(x.to(dev), keep.to(dev), wf).cpu()
        aff = [o.cpu() for o in f_route(x.to(dev), keep.to(dev), wf)][6]
        score, info = ST.moe_native_check(yn, yp, ST.moe_reference(x, ST.stack_slot_weights(cpu_w[(L, s0["rank"])]),
                                                                   aff))
        n_f = int(moe.row_items(aff, moe.item_rows(M_NAT))[4])
        chk = dict(layer=L, rank=s0["rank"], repeat_bitwise=ST.bits_equal(s0n, rep), n96_vs_fp32=e96, n64_vs_fp32=e64,
                   fused_bitwise=info["bitwise"], fused_rows_differ=info["rows_differ"],
                   fused_vs_fp32=info["rel_vs_fp32"], fused_pad_vs_fp32=info["pad_rel_vs_fp32"], fused_items=n_f)
        ctx.rec("check", **chk)
        ctx.say(f"L{L} checks: {chk}")
        if not info["bitwise"]:
            bad.append(f"L{L} fused path: native vs padded differ on rows {info['rows_differ']}")
        if not (e96 <= TOL_REF and e64 <= TOL_REF and info["rel_vs_fp32"] <= TOL_REF):
            bad.append(f"L{L}: vs fp32 {e96:.3e} / {e64:.3e} / fused {info['rel_vs_fp32']:.3e} > {TOL_REF}")
        del s0n, rep
    for c in [s for (L, M), ss in plan.items() if M == M_CTL for s in ss]:
        if c["items"] != c["load"][c["rank"]]:
            bad.append(f"M64: items {c['items']} != the owner load {c['load'][c['rank']]}")
    ctx.rec("checks_done", ok=not bad, failures=bad)
    if bad:
        ctx.fail("checks", failures=bad)
    cpu_w.clear()
    fused_w.clear()

    # ---- timing
    args = {(L, arm): [args_for(L, s, Mk) for s in plan[(L, M)]]
            for L in LAYERS for arm, M, Mk in (("N96", M_NAT, M_NAT), ("P128", M_NAT, M_PAD), ("N64", M_CTL, M_CTL))}
    fns = {"N96": f[M_NAT], "P128": f[M_PAD], "N64": f[M_CTL]}
    counts = (WARM, N_BEST, N_CHAIN, CHAIN_K)
    if a.dry:  # plumbing only: a stand-in kernel with the routed kernel's output shape
        fns = {arm: (lambda *xs: torch.zeros(2, moe.HIDDEN, xs[0].shape[0])) for arm in ARMS}
        counts = (1, 2, 1, 2)
    for key, al in args.items():  # every (layer, arm) once more, untimed: its NEFF loaded and warm before the gate
        wait(fns[key[1]](*al[0]))
    ctx.say(f"TIMED START: {a.rounds} rounds x {len(LAYERS)} layers x {len(ROUND_ORDER[0])} windows (job-4 gate)")
    for rnd in range(a.rounds):
        if time.time() - a.t0 > a.round_end_s:
            ctx.say(f"no new round past {a.round_end_s:.0f} s")
            break
        for L in LAYERS:
            for pos, arm in enumerate(ROUND_ORDER[rnd % 2]):
                g = ctx.gate()
                tw0 = time.time()
                res = time_steps(fns[arm], args[(L, arm)], wait, counts)
                tw1 = time.time()
                ctx.rec("window", round=rnd, layer=L, arm=arm, pos=pos, valid=g["mark"] == "ok", gate=g,
                        best_ms=[r[0] for r in res], chain_ms=[r[1] for r in res], t0=round(tw0, 3), t1=round(tw1, 3))
                ctx.say(f"round {rnd} L{L} {arm} pos {pos}: {g['mark']} (gate outside {g.get('outside_pct')}%, "
                        f"waited {g['waited_s']:.0f} s); mean over {len(res)} steps: chain "
                        f"{statistics.mean(r[1] for r in res):.4f} ms, best "
                        f"{statistics.mean(r[0] for r in res):.4f} ms")
    ctx.say("TIMED END")
    if time.time() - a.t0 <= a.sweep_end_s:  # information: the per-item slope of each form
        L = LAYERS[0]
        r0 = plan[(L, M_NAT)][0]["rank"]
        sw = [sweep_tables(k) for k in SWEEP_ITEMS]
        x = plan[(L, M_NAT)][0]["x"]
        sargs = {"N96": [args_for(L, dict(x=x, rank=r0, **t), M_NAT) for t in sw],
                 "P128": [args_for(L, dict(x=x, rank=r0, **t), M_PAD) for t in sw]}
        for arm in ("N96", "P128"):
            wait(fns[arm](*sargs[arm][0]))
        for pos, arm in enumerate(SWEEP_ORDER):
            g = ctx.gate()
            res = time_steps(fns[arm], sargs[arm], wait, counts)
            ctx.rec("sweep_window", layer=L, rank=r0, arm=arm, pos=pos, valid=g["mark"] == "ok", gate=g,
                    items=list(SWEEP_ITEMS), best_ms=[q[0] for q in res], chain_ms=[q[1] for q in res])
            ctx.say(f"sweep L{L} rank {r0} {arm} pos {pos}: {g['mark']}; chain per item count "
                    f"{dict(zip(SWEEP_ITEMS, [q[1] for q in res]))}")
    ctx.rec("done")
    ctx.say("done")


# ------------------------------------------------------------------------------------------------- launcher


def spawn(argv: list[str], out: Path, comm_port: int, stall_s: float, timeout_s: float) -> dict:
    """One probe process on the job's core, a fresh temp working directory (neuronx-cc writes its log there) ->
    {"rc", "stopped", "seconds"}. Kills it on a stall (its log did not grow for stall_s while no neuronx-cc ran) or past
    timeout_s; its DP.ECHO_TAG lines are echoed to the job's output."""
    core = DP._cores(1)[0]
    env = dict(os.environ)
    env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
    env.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{comm_port}")  # needed by every NEFF load, even 1 rank
    env.setdefault("NEURON_RT_EXEC_TIMEOUT", "60")  # a hung kernel fails in a minute (no collective here)
    env.setdefault("NEURON_RT_DISABLE_EXECUTION_BARRIER", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)
    wd = tempfile.mkdtemp(prefix="m96_")
    lp = out / "probe.log"
    with open(lp, "wb") as fh:
        proc = subprocess.Popen([sys.executable, "-m", MOD, *argv], env=env, cwd=wd, stdin=subprocess.DEVNULL,
                                stdout=fh, stderr=subprocess.STDOUT)
    print(f"[{time.time() - T0:8.1f}s] probe on core {core} (root comm {env['NEURON_RT_ROOT_COMM_ID']}, exec timeout "
          f"{env['NEURON_RT_EXEC_TIMEOUT']} s, cwd {wd})", flush=True)
    t0 = last = time.time()
    size, stopped, echo_at = -1, None, 0
    while proc.poll() is None:
        time.sleep(5)
        s = lp.stat().st_size if lp.exists() else 0
        if s != size:
            size, last = s, time.time()
        lines, echo_at = DP.echo_lines(lp, echo_at)
        for ln in lines:
            print(f"[{time.time() - T0:8.1f}s] {ln}", flush=True)
        age = DP.compile_age() if time.time() - last > stall_s / 2 else None
        if age is not None and age < DP.COMPILE_MAX_S:
            last = time.time()  # a compile in flight: progress
        if time.time() - last > stall_s:
            stopped = f"stall: no output for {stall_s:.0f} s"
        elif time.time() - t0 > timeout_s:
            stopped = f"timeout: {timeout_s:.0f} s"
        if stopped:
            proc.kill()
            break
    rc = proc.wait()
    for ln in DP.echo_lines(lp, echo_at)[0]:
        print(f"[{time.time() - T0:8.1f}s] {ln}", flush=True)
    secs = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:8.1f}s] probe done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}",
          flush=True)
    if stopped or rc:
        print("  last lines:", *[f"\n    {ln}" for ln in DP._tail(lp, 12)], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs}


def covering(path: Path, t0: float, t1: float) -> dict | None:
    """The 1 s sampler's covering reading of a window (the sample at or before t0 to the one at or after t1): reported
    only."""
    try:
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except (OSError, ValueError):
        return None
    for r in rows:
        r["cap"] = {int(k): v for k, v in (r.get("cap") or {}).items()}
    a = [r for r in rows if r["t"] <= t0]
    b = [r for r in rows if r["t"] >= t1]
    if not (a and b):
        return None
    w = X.HostLoad().window(a[-1], b[0])
    return {k: w.get(k) for k in ("s", "outside_pct", "container_pct", "cap_busy_pct", "mark")}


def report(out: Path) -> dict:
    recs = []
    p = out / "probe.jsonl"
    if p.exists():
        recs = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    wins = [x for x in recs if x["kind"] == "window"]
    for w in wins:
        w["cover"] = covering(out / "outside.jsonl", w["t0"], w["t1"])
    bit = [x for x in recs if x["kind"] == "bitwise"]
    chk = [x for x in recs if x["kind"] == "check"]
    done = next((x for x in recs if x["kind"] == "checks_done"), None)
    bitwise_ok = None
    if len(bit) == len(LAYERS) and len(chk) == len(LAYERS):
        bitwise_ok = all(r["bitwise"] for b in bit for r in b["steps"]) and all(c["fused_bitwise"] for c in chk)
    rounds = per_round(wins)
    steps = {f"L{x['layer']}_M{x['M']}": dict(ranks=x["ranks"], items=x["items"]) for x in recs if x["kind"] == "steps"}
    v = verdict(rounds, bitwise_ok)
    for L in LAYERS:  # per item of the critical rank (the M 96 steps' mean items)
        it = steps.get(f"L{L}_M{M_NAT}", {}).get("items")
        d = v["per_layer_median"][str(L)]["delta_chain_us"]
        v["per_layer_median"][str(L)]["mean_items"] = _mean(it) if it else None
        v["per_layer_median"][str(L)]["delta_chain_us_per_item"] = (round(d / _mean(it), 2) if it and d is not None
                                                                    else None)
    sw = [x for x in recs if x["kind"] == "sweep_window"]
    return dict(verdict=v, bitwise=dict(ok=bitwise_ok, layers=bit), checks=chk, checks_done=done, steps=steps,
                rounds=rounds, windows=dict(total=len(wins), invalid=sum(1 for w in wins if not w["valid"]),
                                            records=wins),
                sweep=dict(fit=sweep_fit(sw), windows=sw), failed=[x for x in recs if x["kind"] == "check_failed"],
                done=any(x["kind"] == "done" for x in recs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--valid-cores", type=float, default=1.0, help="the frozen line: the gate sample's outside load")
    ap.add_argument("--quiet-wait-s", type=float, default=1200.0, help="the gate's total waiting")
    ap.add_argument("--not-before", default="", help="no timed window before this: HH:MM[:SS] UTC today, or epoch s")
    ap.add_argument("--stall-s", type=float, default=600.0)
    ap.add_argument("--timeout-s", type=float, default=3300.0, help="the probe process is killed past this")
    ap.add_argument("--round-end-s", type=float, default=2700.0, help="no new round past this (from the start)")
    ap.add_argument("--sweep-end-s", type=float, default=2900.0, help="no sweep past this (from the start)")
    ap.add_argument("--comm-port", type=int, default=COMM_PORT)
    ap.add_argument("--dry", action="store_true", help="CPU plumbing run (the NKI simulator; no measurement)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=0.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.not_before = DP.parse_not_before(a.not_before)
    if a.worker:
        worker(a)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpus = DP.pin_off_cap()
    h0 = X.read_health()
    core = DP._cores(1)[0] if not a.dry else None
    mine = [] if core is None else [core // 4]
    head = os.popen(f"git -C {ROOT} rev-parse HEAD 2>/dev/null").read().strip()
    print(f"[{time.time() - T0:8.1f}s] m96_probe (plan 34 step 1): head {head} core {core} job cpus {len(cpus)} (off "
          f"the cap); valid: gate outside <= {a.valid_cores:g} CPU; health before {h0}", flush=True)
    dev_bad = health_deviations(h0, mine)
    summ = dict(head=head, core=core, health_before=h0, health_deviations_before=health_deviations(h0),
                valid_cores=a.valid_cores, rounds_planned=a.rounds, layers=LAYERS, steps=STEPS, warm=WARM,
                n_best=N_BEST, n_chain=N_CHAIN, chain_k=CHAIN_K, data=DATA.name, dry=a.dry)
    if dev_bad:  # the in-job gate: this job's device must read as the brief's table
        summ.update(refused=f"device health differs from the brief's table: {dev_bad}")
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print(f"REFUSED: {summ['refused']}", flush=True)
        sys.exit(5)
    stop = threading.Event()
    th = threading.Thread(target=X.sampler, args=(out / "outside.jsonl", stop, 1.0), daemon=True)
    th.start()
    argv = ["--worker", "--out", str(out), "--t0", repr(T0), "--rounds", str(a.rounds), "--valid-cores",
            str(a.valid_cores), "--quiet-wait-s", str(a.quiet_wait_s), "--not-before", repr(a.not_before),
            "--round-end-s", str(a.round_end_s), "--sweep-end-s", str(a.sweep_end_s)] + (["--dry"] if a.dry else [])
    if a.dry:  # the NKI CPU simulator on the LNC2 grid (as the CPU tests)
        os.environ.setdefault("NEURON_RT_VISIBLE_CORES", "0")
        os.environ.update(NKI_SIMULATOR="1", NEURON_LOGICAL_NC_CONFIG="2", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    run = spawn(argv, out, a.comm_port, a.stall_s, a.timeout_s)
    time.sleep(2.0)  # (a sampler interval after the last window: its covering samples)
    stop.set()
    th.join(timeout=5)
    h1 = X.read_health()
    summ.update(report(out), run=run, health_after=h1, health_deviations_after=health_deviations(h1))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    v = summ["verdict"]
    print(json.dumps(dict(verdict=v, bitwise_ok=summ["bitwise"]["ok"], checks=summ["checks"],
                          windows=dict(total=summ["windows"]["total"], invalid=summ["windows"]["invalid"]),
                          sweep=summ["sweep"]["fit"], health_deviations_after=summ["health_deviations_after"]),
                     indent=1, default=str), flush=True)
    for r in summ["rounds"]:
        print(f"round {r['round']} ({'VALID' if r['valid'] else 'INVALID'}): delta chain {r['delta_chain_us']} us, "
              f"best {r['delta_best_us']} us; " + "; ".join(
                  f"L{L}: N96 {x['N96_chain_ms']} P128 {x['P128_chain_ms']} N64 {x['N64_chain_ms']} ms "
                  f"(delta {x['delta_chain_us']} us)" for L, x in r["layers"].items()), flush=True)
    sys.exit(3 if run["rc"] == 3 else 4 if run["stopped"] or run["rc"] else 0)


if __name__ == "__main__":
    main()
