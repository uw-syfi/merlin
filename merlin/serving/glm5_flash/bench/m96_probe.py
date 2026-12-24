"""glm-agentx-uc-c32 plan 38, step 1 (one LNC2 core, a world of 1, no collective): on-device numerics and timing of the
decode pool's routed kernel at M 96 with an ITEM-LOCAL down projection (`moe_fp8_loc_nki`: form (a)
`moe_fp8_rows_tkg_loc_a`, bitwise; form (b) `moe_fp8_rows_tkg_loc_b`, each item's I-block partials summed first)
against the served native M 96 (`moe_fp8_m128_nki.moe_fp8_rows_tkg_m128`, plan 34), on real layer-3 and layer-44
weights of the critical rank's 13-row stack (decode copies) and the owner rule's tables on generic text; M 64 (the
served M <= 64 kernel, its own steps) is the control. Plan 34's step 1 (j84, commit 7da41633) ran this file's previous
form: the same rows, tables, weights, chain statistic and job-4 gate; its arm P128 (the padded form, no longer served)
and the fused-path check are gone, L96a / L96b and their numerics lines are new.

    python -m merlin.serving.glm5_flash.bench.m96_probe --out DIR [--rounds 4] [--not-before EPOCH_S]

Rows, per MoE layer of LAYERS (3, 44) and M (96; 64 the control), STEPS = 8 steps of M rows (plan 21 step 1's j62 rows):
  ids     the top-8 expert ids of the served engine's decode on generic natural text (glm5-trn2 plan 4 job j8, set
          generic_d16, the routing moe_decode_copies.json was fitted on; never the evaluator's prompts or seed):
          step b = rows [b M, (b + 1) M) of the layer's row stream in bench/data/plan21_generic_routing.npz (as j62);
  rows    seeded normed rows x the layer's post-attention norm (`selftest._normed_rows`, j62's seeds) and seeded routing
          weights in [0.1, 1.1) (the kernel's time and the owner rule depend on the ids only);
  tables  the owner rule (`moe_placement.owner_reference`: the routing kernel's owner stage, which `moe.owner_audit`
          checks bit for bit) -> the step's critical rank (the largest load, the lowest id on ties) -> its owned decode
          slots (`owned_slots`) -> `moe.row_items` / `first_item_expert` over its 12 decode slots on the 13-row stack
          (the routing kernel's tables, `moe.route_audit`); every M 96 arm runs the same tables;
  weights `moe.shard_ffn(decode_copies=True)` of each step's critical rank (the D pool's shard) on the core.
Arms, each the routed kernel alone in a compiled region (the routing is not timed):
  N96   the served native M 96 (`moe._active_kernel(w, 96)`, unchanged);
  L96a  form (a) on the same work items; L96b  form (b) on the same work items;
  N64   the control: the served M <= 64 kernel (`moe._active_kernel(w, 64)`, unchanged) at M 64 on its own steps.
Checks first (safeguard 1; the numerics lines are frozen; on a failure both sides are printed and recorded; a form that
fails its line is KILLED and never timed; a common-check failure, or both forms killed, exits 3 before any timing):
  (a)      every M 96 step of both layers: L96a's partials [2, H, 96] bit for bit N96's (raw bytes; every row is real);
  (b)      per layer, max over its steps of max |y_b - y_n| / max |y_n| <= TOL_B (1e-6; y = the two programs' fp32 sum,
           the kernel's result as the caller consumes it), and on every step L96b's fp32-reference error
           (`selftest._rel` against `selftest.moe_reference` of the rank's owned pairs) <= N96's x REF_X + REF_ADD
           (1.01, 1e-7); the parts-level max, the rows that differ and the rows met by several items are recorded;
  common   repeat calls bit for bit (N96, L96a, L96b on step 0 and N64 on its step 0, each layer); items = the owner
           load on every step; N96 and N64 vs fp32 <= TOL_REF (j84's); the NKI compile-cache salts of the served and new
           entries (`nki_cache_key.source_salt`) are recorded (N64 / N96 are the served kernel objects, unchanged).
Timing (no profiler, no NTFF, no DGE notifications; host wall clock), j62's: per step WARM launches, then N_BEST waited
launches (the fastest: best) and N_CHAIN chains of CHAIN_K back-to-back launches waited once (the fastest chain /
CHAIN_K: chain). ROUNDS rounds; per round and layer the windows of `round_order` (both forms: even rounds N64 N96 L96a
L96b L96b L96a N96 N64, odd rounds N64 L96b L96a N96 N96 L96a L96b N64; passing forms only), each window all STEPS
steps.
Validity (frozen, the job-4 gate): a window is VALID iff its gate sample, the outside load (host /proc/stat
user+nice+system+steal minus the job container's cgroup cpu.stat usage) over the last 2 whole 1 s sampler intervals
taken with the job idle before it, is <= --valid-cores (1.0) CPU (the sampler off the agents' cap 25-28,121-124);
NOT_COMPUTABLE (not valid) if unreadable; the gate waits 10 s at a time while above the line (--quiet-wait-s per round,
then the windows run and their samples mark them INVALID); the covering seconds are reported only; a round is VALID iff
all of its windows are. No timed window before --not-before (epoch seconds).
Statistic (frozen before data, j84's): per (round, layer, arm) and step, the better (min) of the arm's two chain values
in the round; the arm's per-layer value = the mean over the STEPS steps; the round's paired delta per form and layer =
N96 - L96x (us), the round's delta = the mean over the two layers; governing = the median over the VALID rounds.
Reported: best-of-N, N64, each arm's per-layer value, per-layer deltas and per item of the critical rank, the governing
value x 42 MoE layers and x 45 (+ the MTP layer's 3 draft passes; arithmetic).
Lines (plan 38, frozen by the lead 2026-12-22 16:20Z, before any build), per form that passes its numerics:
  GO       governing >= GO_US (100 us per layer) with >= 2 VALID rounds;
  KILL     governing < KILL_US (50 us);
  PARTIAL  in between (the lead decides); fewer than 2 VALID rounds: NOT EVALUATED.
Information (no line, after the rounds while time allows): layer 3's first critical rank with synthetic tables of 5 / 7
/ 9 items (16 rows each) at M 96, N96 and the timed forms in one ABBA round, gated as above: each form's per-item slope.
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
LAYERS = (3, 44)  # the first MoE layer and the last main-model one (j45 / j51 / j62 / j84's layers)
M_NAT, M_CTL = 96, 64  # the 24-row verify's rows, the 16-row control
FORMS = ("L96a", "L96b")
ARMS = ("N96",) + FORMS + ("N64",)
STEPS = 8
WARM, N_BEST, N_CHAIN, CHAIN_K = 3, 10, 3, 8  # j62's
SEED = 2100  # j62's row seeds
TOL_REF = 1e-2  # the served kernels vs the fp32 reference of the owned pairs (j84's; measured 2e-5 / 5e-6)
TOL_B = 1e-6  # plan 38's frozen line: max |L96b - N96| / max |N96| per layer
REF_X, REF_ADD = 1.01, 1e-7  # plan 38's frozen line: L96b's fp32-reference error <= N96's x 1.01 + 1e-7
ROUNDS = 4
GO_US, KILL_US = 100.0, 50.0  # the frozen lines: N96 - L96 per layer (us)
MIN_VALID_ROUNDS = 2
MOE_LAYERS_PER_ITER = 42  # main-model MoE layers (3 .. 44) of a verify iteration
MTP_PASSES = 3  # the MTP layer's draft passes per 24-row iteration (the same kernel at M 96; plan 38's x 45)
SWEEP_ITEMS = (5, 7, 9)
COMM_PORT = 61938  # plan 38's job (j84: 61900); the job's NEURON_RT_ROOT_COMM_ID wins when set
GATE_N = 2  # job 4: whole 1 s sampler intervals in a gate sample, the job idle
GATE_POLL_S = 10.0
# the brief's device health table (hw_error_event, unhealthy_components); neuron0 / 3: stale fabric_error (12-21)
EXPECT_HEALTH = {0: ("5", "fabric_error"), 3: ("5", "fabric_error"), 10: ("2", ""), 14: ("2", ""), 15: ("2", "")}
T0 = time.time()


def _make_loc(bitwise: bool):
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.glm5_flash.neuron.ops import moe_fp8_loc_nki as L
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(L.moe_fp8_rows_tkg_loc_a if bitwise else L.moe_fp8_rows_tkg_loc_b))


# built at import time (as moe's kernels: an nki.jit defined while dynamo traces fails)
LOC = {"L96a": _make_loc(True), "L96b": _make_loc(False)}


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
    decode-slot affinities aff12 [M, 12], its tables (M rows), the owner rule's loads and the rank's item count."""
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
    return dict(rank=rank, aff12=aff12, tables=nat, load=load, items=int(nat[4].item()),
                moves=[int(sum(g)) for g in moved])


def sweep_tables(k: int, M: int = M_NAT, seed: int = 3400) -> dict:
    """Synthetic aff12 [M, 12] with k work items: decode slots 0 .. k-1 each routed from exactly 16 rows (rows 16 j ..
    16 j + 15 mod M), seeded weights in [0.1, 1.1) -> aff12 and its tables."""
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
    return dict(aff12=aff12, items=k, tables=moe.row_items(aff12, Tb, rows=rws) + (e_first,))


def round_order(forms, rnd: int) -> list:
    """The windows of one round and layer: ABBA around N96 for the timed forms, the control at both ends."""
    forms = list(forms)
    if rnd % 2 == 0:
        return ["N64", "N96"] + forms + forms[::-1] + ["N96", "N64"]
    return ["N64"] + forms[::-1] + ["N96", "N96"] + forms + ["N64"]


def numerics_b(steps: list) -> dict:
    """Form (b)'s frozen lines on one layer's per-step records: max |y_b - y_n| / max |y_n| <= TOL_B (the max over the
    steps) and, on every step, the fp32-reference error <= N96's x REF_X + REF_ADD."""
    mx = max(s["b_maxrel_y"] for s in steps)
    ref_ok = all(s["l96b_vs_fp32"] <= REF_X * s["n96_vs_fp32"] + REF_ADD for s in steps)
    return dict(maxrel=mx, maxrel_ok=mx <= TOL_B, ref_ok=ref_ok, ok=mx <= TOL_B and ref_ok,
                ref_margin_min=min(REF_X * s["n96_vs_fp32"] + REF_ADD - s["l96b_vs_fp32"] for s in steps))


def _mean(v):
    return statistics.mean(v) if v else None


def _r(v, n=4):
    return None if v is None else round(v, n)


def per_round(wins: list, forms) -> list:
    """The frozen statistic's per-round values from the window records (module docstring)."""
    rounds = {}
    for w in wins:
        rounds.setdefault(w["round"], []).append(w)
    out = []
    for rnd in sorted(rounds):
        ws = rounds[rnd]
        want = len(LAYERS) * len(round_order(forms, rnd))
        row = dict(round=rnd, windows=len(ws), valid=bool(len(ws) == want and all(w["valid"] for w in ws)), layers={})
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
            for f in forms:
                for stat in ("chain", "best"):
                    p, q = v.get(f"N96_{stat}_ms"), v.get(f"{f}_{stat}_ms")
                    v[f"delta_{f}_{stat}_us"] = None if p is None or q is None else round(1e3 * (p - q), 2)
            row["layers"][str(L)] = v
        for f in forms:
            for stat in ("chain", "best"):
                d = [row["layers"][str(L)][f"delta_{f}_{stat}_us"] for L in LAYERS]
                row[f"delta_{f}_{stat}_us"] = None if None in d else round(_mean(d), 2)
        out.append(row)
    return out


def verdict(rounds: list, form: str, numerics_ok: bool | None) -> dict:
    """The frozen lines for one form: its numerics first, then GO / PARTIAL / KILL on the governing statistic (the
    median over VALID rounds of the round's chain delta N96 - form), NOT EVALUATED below MIN_VALID_ROUNDS."""
    key = f"delta_{form}_chain_us"
    valid = [r for r in rounds if r["valid"] and r.get(key) is not None]
    gov = round(statistics.median(r[key] for r in valid), 2) if len(valid) >= MIN_VALID_ROUNDS else None
    per_layer = {}
    for L in LAYERS:
        ks = (f"delta_{form}_chain_us", f"delta_{form}_best_us", "N96_chain_ms", f"{form}_chain_ms", "N64_chain_ms",
              "N96_best_ms", f"{form}_best_ms", "N64_best_ms")
        per_layer[str(L)] = {k: (round(statistics.median(r["layers"][str(L)][k] for r in valid), 4)
                                 if valid and all(r["layers"][str(L)].get(k) is not None for r in valid) else None)
                             for k in ks}
    if numerics_ok is False:
        v = "KILL (numerics)"
    elif numerics_ok is None:
        v = "NOT EVALUATED (numerics checks missing)"
    elif gov is None:
        v = f"NOT EVALUATED (< {MIN_VALID_ROUNDS} valid rounds)"
    else:
        v = "GO" if gov >= GO_US else "KILL" if gov < KILL_US else "PARTIAL"
    return dict(form=form, verdict=v, governing_us=gov, valid_rounds=[r["round"] for r in valid],
                round_deltas_us=[r.get(key) for r in rounds], rounds=len(rounds), go_us=GO_US, kill_us=KILL_US,
                per_layer_median=per_layer,
                per_iteration_ms_42=None if gov is None else round(gov * MOE_LAYERS_PER_ITER / 1e3, 3),
                per_iteration_ms_45=None if gov is None else round(gov * (MOE_LAYERS_PER_ITER + MTP_PASSES) / 1e3, 3))


def sweep_fit(sw: list, arms) -> dict:
    """Each arm's chain per item count (the better of its reps) and its least-squares slope / intercept (ms)."""
    out = {}
    for arm in arms:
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
    for f in FORMS:
        if "N96" in out and f in out and None not in (out["N96"]["slope_ms"], out[f]["slope_ms"]):
            out[f"delta_slope_{f}_us_per_item"] = round(1e3 * (out["N96"]["slope_ms"] - out[f]["slope_ms"]), 2)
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
        while above the line wait GATE_POLL_S (quiet_left in the round, then the window runs) -> the gate sample +
        mark."""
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
                         f"({self.quiet_left:.0f} s of quiet wait left in this round)")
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


def _salts() -> dict:
    """The NKI compile-cache salts (`nki_cache_key.source_salt`) of the served decode entries and the new ones, and
    whether the salted key is installed in this process."""
    from merlin.serving.glm5_flash.neuron import nki_cache_key as NK
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_loc_nki as LM
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_m128_nki as K128
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki as K64

    fns = dict(moe_fp8_rows_tkg=K64.moe_fp8_rows_tkg, moe_fp8_rows_tkg_m128=K128.moe_fp8_rows_tkg_m128,
               moe_fp8_rows_tkg_loc_a=LM.moe_fp8_rows_tkg_loc_a, moe_fp8_rows_tkg_loc_b=LM.moe_fp8_rows_tkg_loc_b)
    return dict(installed=NK.installed(), salts={k: NK.source_salt(f) for k, f in fns.items()},
                closures={k: [n for n, _ in NK.module_closure(f.__module__)] for k, f in fns.items()})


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
    if any(k is None for k in LOC.values()):
        ctx.fail("the item-local kernels are not importable (nki / libtorch_neuronx_lite)")
    keys = _salts()
    ctx.rec("cache_keys", **keys)
    ctx.say(f"NKI keys: installed {keys['installed']}, salts {keys['salts']}")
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
                    moves=[s["moves"] for s in plan[(L, M)]],
                    multi_item_rows=[int(((s["aff12"] != 0).sum(1) > 1).sum()) for s in plan[(L, M)]])
            ctx.say(f"L{L} M{M}: critical ranks {[s['rank'] for s in plan[(L, M)]]}, items "
                    f"{[s['items'] for s in plan[(L, M)]]}")
    f = {"N96": compile_(functools.partial(_call, moe._active_kernel({}, M_NAT))),
         "N64": compile_(functools.partial(_call, moe._active_kernel({}, M_CTL))),
         "L96a": compile_(functools.partial(_call, LOC["L96a"])),
         "L96b": compile_(functools.partial(_call, LOC["L96b"]))}
    stacks, refw = {}, {}
    for L in LAYERS:
        need_ref = {s["rank"] for s in plan[(L, M_NAT)]} | {plan[(L, M_CTL)][0]["rank"]}
        for r in sorted({s["rank"] for M in (M_NAT, M_CTL) for s in plan[(L, M)]}):
            t0 = time.time()
            w = moe.shard_ffn(ck, L, r, WORLD, cfg, decode_copies=True)  # the D pool's shard: the 13-row stack
            if not moe.owner_on(w):
                ctx.fail(f"layer {L} rank {r}: the shard has no decode copies")
            stacks[(L, r)] = tuple(t.contiguous().to(dev) for t in moe.stack_weights(w))
            if r in need_ref:  # the fp32 references (CPU): the 12 decode slots' weights
                refw[(L, r)] = ST.stack_slot_weights(w)
            ctx.log(f"layer {L} rank {r}: 13-row stack on the core in {time.time() - t0:.1f} s")
            del w
    ctx.say(f"shards loaded: {sorted(stacks)}")

    def args_for(L, s):
        return (s["x"].contiguous().to(dev),) + stacks[(L, s["rank"])] + tuple(t.contiguous().to(dev)
                                                                              for t in s["tables"])

    i32 = torch.int32
    # ---- checks (safeguard 1): every result recorded before any verdict
    bad, kill, numerics, errors = [], {fm: [] for fm in FORMS}, {}, {}

    def run_form(fm, args):
        """A form's call, or None after an error (compile / runtime: recorded, the form KILLED, the other goes on)."""
        if fm in errors:
            return None
        try:
            return f[fm](*args).cpu()
        except Exception as exc:  # noqa: BLE001 - one form's failure must not cost the other form's measurement
            errors[fm] = f"{type(exc).__name__}: {str(exc)[-1500:]}"
            kill[fm].append(f"error: {errors[fm][:300]}")
            ctx.log(f"{fm} FAILED: {errors[fm]}")
            ctx.rec("form_error", form=fm, error=errors[fm])
            return None

    for L in LAYERS:
        recs, first = [], {}
        for b, s in enumerate(plan[(L, M_NAT)]):
            if s["items"] != s["load"][s["rank"]]:
                bad.append(f"L{L} M96 step {b}: items {s['items']} != the owner load {s['load'][s['rank']]}")
            t0 = time.time()
            args = args_for(L, s)
            out = {"N96": f["N96"](*args).cpu()}
            for fm in FORMS:
                out[fm] = run_form(fm, args)
                if out[fm] is None:  # killed by an error: compared as a copy of N96 below, never timed
                    out[fm] = out["N96"].clone()
            if b == 0:
                first = out
            pn, pa, pb = out["N96"], out["L96a"], out["L96b"]
            nd_a = int((pa.view(i32) != pn.view(i32)).sum()) if pa.shape == pn.shape else -1
            rows_a = ([int(r) for r in (pa.view(i32) != pn.view(i32)).any(0).any(0).nonzero().view(-1)]
                      if nd_a > 0 else [])
            yn, ya, yb = (p.sum(0).t() for p in (pn, pa, pb))
            dif_b = (yb.view(i32) != yn.view(i32)).any(1)
            multi = (s["aff12"] != 0).sum(1) > 1
            ref = ST.moe_reference(s["x"], refw[(L, s["rank"])], s["aff12"])
            rec = dict(step=b, rank=s["rank"], items=s["items"], a_bitwise=nd_a == 0, a_elements_differ=nd_a,
                       a_rows_differ=rows_a[:32], b_maxrel_y=float((yb - yn).abs().max() / yn.abs().max()),
                       b_maxrel_parts=float((pb - pn).abs().max() / pn.abs().max()), b_rows_differ=int(dif_b.sum()),
                       multi_item_rows=int(multi.sum()), b_rows_differ_single=int((dif_b & ~multi).sum()),
                       n96_vs_fp32=ST._rel(yn, ref), l96a_vs_fp32=ST._rel(ya, ref), l96b_vs_fp32=ST._rel(yb, ref),
                       finite=bool(torch.isfinite(pn).all() and torch.isfinite(pa).all() and torch.isfinite(pb).all()),
                       secs=round(time.time() - t0, 1))
            recs.append(rec)
            if nd_a != 0:
                r0 = rows_a[0] if rows_a else 0
                kill["L96a"].append(f"L{L} step {b} (rank {s['rank']}): {nd_a} elements differ, rows {rows_a[:8]}")
                ctx.log(f"  L{L} step {b} row {r0}: N96 {yn[r0, :6].tolist()} L96a {ya[r0, :6].tolist()}")
            if rec["n96_vs_fp32"] > TOL_REF or not rec["finite"]:
                bad.append(f"L{L} step {b}: N96 vs fp32 {rec['n96_vs_fp32']:.3e} > {TOL_REF} or non-finite")
        nb = numerics_b(recs)
        if not nb["maxrel_ok"]:
            kill["L96b"].append(f"L{L}: max |L96b - N96| / max |N96| {nb['maxrel']:.3e} > {TOL_B}")
        if not nb["ref_ok"]:
            kill["L96b"].append(f"L{L}: L96b's fp32-reference error above N96's x {REF_X} + {REF_ADD} on a step")
        # repeat calls (step 0 of each M) and the control vs fp32
        s0 = plan[(L, M_NAT)][0]
        rep = {"N96": ST.bits_equal(first["N96"], f["N96"](*args_for(L, s0)).cpu())}
        for fm in FORMS:
            again = run_form(fm, args_for(L, s0))
            rep[fm] = again is not None and fm not in errors and ST.bits_equal(first[fm], again)
        c0 = plan[(L, M_CTL)][0]
        p64 = f["N64"](*args_for(L, c0)).cpu()
        rep["N64"] = ST.bits_equal(p64, f["N64"](*args_for(L, c0)).cpu())
        e64 = ST._rel(p64.sum(0).t(), ST.moe_reference(c0["x"], refw[(L, c0["rank"])], c0["aff12"]))
        for arm in ("N96", "N64"):
            if not rep[arm]:
                bad.append(f"L{L}: a repeated {arm} call differs")
        for fm in FORMS:
            if not rep[fm]:
                kill[fm].append(f"L{L}: a repeated {fm} call differs")
        if e64 > TOL_REF:
            bad.append(f"L{L}: N64 vs fp32 {e64:.3e} > {TOL_REF}")
        numerics[L] = dict(steps=recs, b=nb, a_ok=all(r["a_bitwise"] for r in recs) and "L96a" not in errors,
                           repeat_bitwise=rep, n64_vs_fp32=e64, errors=dict(errors))
        if "L96b" in errors:
            numerics[L]["b"] = dict(nb, ok=False)
        ctx.rec("numerics", layer=L, **numerics[L])
        ctx.say(f"L{L} numerics: (a) bitwise on {sum(r['a_bitwise'] for r in recs)}/{len(recs)} steps; (b) max rel "
                f"{nb['maxrel']:.3e} (line {TOL_B}), ref ok {nb['ref_ok']} (min margin {nb['ref_margin_min']:.3e}); "
                f"repeat {rep}; N96 vs fp32 {[round(r['n96_vs_fp32'], 8) for r in recs]}; L96b vs fp32 "
                f"{[round(r['l96b_vs_fp32'], 8) for r in recs]}; N64 vs fp32 {e64:.3e}")
    for c in [s for (L, M), ss in plan.items() if M == M_CTL for s in ss]:
        if c["items"] != c["load"][c["rank"]]:
            bad.append(f"M64: items {c['items']} != the owner load {c['load'][c['rank']]}")
    forms = [fm for fm in FORMS if not kill[fm]]
    ctx.rec("checks_done", ok=not bad, failures=bad, kill=kill, timed_forms=forms, errors=errors)
    killed = {k: v for k, v in kill.items() if v}
    ctx.say(f"checks: common {'ok' if not bad else bad}; killed {killed}; timed {forms}")
    if bad or not forms:
        ctx.fail("checks", failures=bad, kill=kill)
    refw.clear()

    # ---- timing
    args = {(L, arm): [args_for(L, s) for s in plan[(L, M_CTL if arm == "N64" else M_NAT)]]
            for L in LAYERS for arm in ("N96", "N64") + tuple(forms)}
    fns = dict(f)
    counts = (WARM, N_BEST, N_CHAIN, CHAIN_K)
    if a.dry:  # plumbing only: a stand-in kernel with the routed kernel's output shape
        fns = {arm: (lambda *xs: torch.zeros(2, moe.HIDDEN, xs[0].shape[0])) for arm in ARMS}
        counts = (1, 2, 1, 2)
    for key, al in args.items():  # every (layer, arm) once more, untimed: its NEFF loaded and warm before the gate
        wait(fns[key[1]](*al[0]))
    ctx.say(f"TIMED START: {a.rounds} rounds x {len(LAYERS)} layers x {len(round_order(forms, 0))} windows (job-4 "
            f"gate), forms {forms}")
    for rnd in range(a.rounds):
        if time.time() - a.t0 > a.round_end_s:
            ctx.say(f"no new round past {a.round_end_s:.0f} s")
            break
        ctx.quiet_left = a.quiet_wait_s  # the gate may wait this long in each round
        for L in LAYERS:
            for pos, arm in enumerate(round_order(forms, rnd)):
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
        x = plan[(L, M_NAT)][0]["x"]
        sargs = [args_for(L, dict(x=x, rank=r0, **sweep_tables(k))) for k in SWEEP_ITEMS]
        sw_arms = ["N96"] + forms
        for arm in sw_arms:
            wait(fns[arm](*sargs[0]))
        ctx.quiet_left = a.quiet_wait_s
        for pos, arm in enumerate(sw_arms + sw_arms[::-1]):
            g = ctx.gate()
            res = time_steps(fns[arm], sargs, wait, counts)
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
    num = {x["layer"]: x for x in recs if x["kind"] == "numerics"}
    done = next((x for x in recs if x["kind"] == "checks_done"), None)
    forms = done["timed_forms"] if done else []
    rounds = per_round(wins, forms)
    steps = {f"L{x['layer']}_M{x['M']}": dict(ranks=x["ranks"], items=x["items"], multi_item_rows=x["multi_item_rows"])
             for x in recs if x["kind"] == "steps"}
    complete = len(num) == len(LAYERS)
    ok = {"L96a": (all(n["a_ok"] and n["repeat_bitwise"]["L96a"] for n in num.values()) if complete else None),
          "L96b": (all(n["b"]["ok"] and n["repeat_bitwise"]["L96b"] for n in num.values()) if complete else None)}
    verdicts = {}
    for fm in FORMS:
        v = verdict(rounds, fm, ok[fm])
        for L in LAYERS:  # per item of the critical rank (the M 96 steps' mean items)
            it = steps.get(f"L{L}_M{M_NAT}", {}).get("items")
            d = v["per_layer_median"][str(L)][f"delta_{fm}_chain_us"]
            v["per_layer_median"][str(L)]["mean_items"] = _mean(it) if it else None
            v["per_layer_median"][str(L)]["delta_chain_us_per_item"] = (round(d / _mean(it), 2) if it and d is not None
                                                                        else None)
        verdicts[fm] = v
    sw = [x for x in recs if x["kind"] == "sweep_window"]
    keys = next((x for x in recs if x["kind"] == "cache_keys"), None)
    return dict(verdicts=verdicts, numerics_ok=ok, numerics=num, checks_done=done, cache_keys=keys, steps=steps,
                rounds=rounds, windows=dict(total=len(wins), invalid=sum(1 for w in wins if not w["valid"]),
                                            records=wins),
                sweep=dict(fit=sweep_fit(sw, ["N96"] + forms), windows=sw),
                failed=[x for x in recs if x["kind"] == "check_failed"], done=any(x["kind"] == "done" for x in recs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--valid-cores", type=float, default=1.0, help="the frozen line: the gate sample's outside load")
    ap.add_argument("--quiet-wait-s", type=float, default=1800.0, help="the gate's waiting per round")
    ap.add_argument("--not-before", default="", help="no timed window before this: epoch seconds")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--timeout-s", type=float, default=3300.0, help="the probe process is killed past this")
    ap.add_argument("--round-end-s", type=float, default=2900.0, help="no new round past this (from the start)")
    ap.add_argument("--sweep-end-s", type=float, default=3000.0, help="no sweep past this (from the start)")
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
    print(f"[{time.time() - T0:8.1f}s] m96_probe (plan 38 step 1): head {head} core {core} job cpus {len(cpus)} (off "
          f"the cap); valid: gate outside <= {a.valid_cores:g} CPU; health before {h0}", flush=True)
    dev_bad = health_deviations(h0, mine)
    summ = dict(head=head, core=core, health_before=h0, health_deviations_before=health_deviations(h0),
                valid_cores=a.valid_cores, rounds_planned=a.rounds, layers=LAYERS, steps=STEPS, warm=WARM,
                n_best=N_BEST, n_chain=N_CHAIN, chain_k=CHAIN_K, data=DATA.name, dry=a.dry,
                lines=dict(tol_b=TOL_B, ref_x=REF_X, ref_add=REF_ADD, go_us=GO_US, kill_us=KILL_US,
                           min_valid_rounds=MIN_VALID_ROUNDS))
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
    print(json.dumps(dict(verdicts={k: {kk: v[kk] for kk in ("verdict", "governing_us", "valid_rounds",
                                                               "round_deltas_us", "per_iteration_ms_42",
                                                               "per_iteration_ms_45")}
                                    for k, v in summ["verdicts"].items()},
                          numerics_ok=summ["numerics_ok"],
                          numerics={L: dict(b=n["b"], a_ok=n["a_ok"], repeat=n["repeat_bitwise"],
                                            n64_vs_fp32=n["n64_vs_fp32"]) for L, n in summ["numerics"].items()},
                          windows=dict(total=summ["windows"]["total"], invalid=summ["windows"]["invalid"]),
                          sweep=summ["sweep"]["fit"], health_deviations_after=summ["health_deviations_after"]),
                     indent=1, default=str), flush=True)
    forms = (summ.get("checks_done") or {}).get("timed_forms") or []
    for r in summ["rounds"]:
        print(f"round {r['round']} ({'VALID' if r['valid'] else 'INVALID'}): " + "; ".join(
            f"{fm} delta chain {r.get(f'delta_{fm}_chain_us')} us" for fm in forms) + "; " + "; ".join(
            f"L{L}: N96 {x['N96_chain_ms']} " + " ".join(f"{fm} {x[f'{fm}_chain_ms']}" for fm in forms)
            + f" N64 {x['N64_chain_ms']} ms" for L, x in r["layers"].items()), flush=True)
    sys.exit(3 if run["rc"] == 3 else 4 if run["stopped"] or run["rc"] else 0)


if __name__ == "__main__":
    main()
