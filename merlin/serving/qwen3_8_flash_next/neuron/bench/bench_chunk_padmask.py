"""Plan 70, the chunk back gap (Job F j299: the 262k chunk back 23.1-23.9 ms per QSA layer in serving, h0 + h1, against
j289's 11.39 unmasked): the served chunk back regions with plan 62 (g)'s pad mask off ("none", j289's path), in its
served form ("wt") and in the row form ("rows", `qsa_union_pd.PAD_MASK_FORM`), ONE chip: 4 ranks (attention TP4,
kv_shards 2: rank r = KV head r // 2, shard r % 2), the KV pair's real collectives in the regions as served. A --gpus 4
command job; system_profile timing only (no NTFF / DGE capture).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_chunk_padmask [--ctx 262144,131072]

Regions, each its own NEFF, the program's own calls (`engine/program.py`): at a split bucket (262,144)
`qsa_chunk_pd.prefill_back_chunk_h0` then `prefill_back_chunk_h1` (o_proj included), at a one-pass bucket
`prefill_back_chunk`; per arm "none" (no seq_end), "wt" (seq_end, pad_form "wt") and "rows" (seq_end, pad_form
"rows"). Also the bias operand path alone ("ops_*": `chunk_operands`, the mask, the key-half slice: what the regions
feed the union prep), once per bucket.

Inputs per bucket C and case (host-built, `case_inputs`), the windows' compositions from j299's step trace
(state_samples prefill0 step_trace, chips [segments, rows, ctx]): "ctx199680" / "ctx12800" (profiled step 45612, one
request's 4 full windows ending at that context: no pad row), "partial" (step 45606 chip 3 [2, 1952, 214944]: request
A's windows ending at 214,944 with 512 / 512 / 416 real rows, then request B's 512-row window at 512..1023), "end"
(j289 / j300's composition: one request's windows ending 3 tokens under C). Group bias from `qsa_union_pd.
fitted_selection` (j94's per-tile union fit), random q / gate / o_proj / K / V. The host also counts each half's
union trips (KT 1024 = 256 groups per trip, tiles by parity per LNC2 program, an empty tile one trip).

Start-up self-test on every rank, before any timing: `qsa_chunk_pd.chunk_back_self_test(pad_rows=True)` with the
row form as the module default (what the engine runs at start with FLASHNEXT_PAD_MASK_FORM=rows): both mask forms
bit for bit the host mask at [2048, 32768] (`qsa_union_pd.pad_mask_self_test`), then the chunk back with the row form
bit for bit the window backs (one-pass and split, full and partial windows: 512 / 31 / 7 / 0 real rows). A failure
drops the "rows" arms everywhere (none / wt are still timed) and the job exits 1. Per case, the first calls' outputs:
"rows" bit for bit "wt" (out [T, 2560], h0's o / m / l tile rows); on full-window cases "none" bit for bit "wt" too.

Rank r -> rank<r>.json; the parent -> summary.json: per C and case ms per QSA layer per arm (each rank's median summed
over its regions, the median over ranks), wt - none, rows - none, wt - rows, the host trips, the bitwise flags, the
verdict against `PRED` / `RULE`. Exit 1 on a rank failure, a failed self-test, a bit difference or no 262k timing.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path

from .probe_2chip.common import env_meta, fresh_tmp, job_cores, main_guard, out_dir, spawn_watched

T_ROWS, WINDOW = 2048, 512
ARMS = ("none", "wt", "rows")
OPS = ("ops_none", "ops_wt", "ops_rows")
CASES = {262144: ("partial", "ctx199680", "ctx12800", "end"), 131072: ("end", "partial")}
PARTIAL_END = {262144: 214944, 131072: 100000}   # request A's end (j299 step 45606 chip 3 at 262k)
# Frozen before the job (ms per QSA layer, one chip's chunk back regions; j299 served 23.1-23.9 for h0 + h1 on every
# 262k chip, j289 11.39 unmasked; neuronx-cc's DMA estimate of the masked_fill in the region: "wt" 8.28 ms (64 MiB in
# and out on 4 SBUF partitions, 13 / 22 GB/s), "rows" 0.48 ms (128 partitions), per masked region):
# 262k full windows: none 10.5-12.5, wt 21-25 (wt - none 9-13), rows - none <= 1.0, wt - rows >= 8;
# 131k (one region): wt - none 4-8.5, rows - none <= 0.6; ops_wt - ops_none 4-8.5 per region, ops_rows - ops_none <= 0.6
PRED = {262144: dict(none=(10.5, 12.5), wt=(21.0, 25.0), wt_none=(9.0, 13.0), rows_none=(None, 1.0),
                     wt_rows=(8.0, None)),
        131072: dict(wt_none=(4.0, 8.5), rows_none=(None, 0.6))}
# GO (serve FLASHNEXT_PAD_MASK_FORM=rows) at wt - rows >= 6 ms per layer on the 262k full-window cases with every bit
# equal; KILL (the mask's layout is not the gap) at wt - none < 3 there
RULE = dict(C=262144, go=6.0, kill=3.0)


# ------------------------------------------------------------------------------------------- inputs (host)
def case_windows(C: int, case: str, T: int = T_ROWS, Tw: int = WINDOW) -> list:
    """-> [(request, start position, real rows)] per window (window w's rows at start .. start + Tw - 1)."""
    W = T // Tw
    if case == "end":
        P = C - T - 3
        return [(0, P + w * Tw, Tw) for w in range(W)]
    if case.startswith("ctx"):
        X = int(case[3:])
        return [(0, X - T + w * Tw, Tw) for w in range(W)]
    if case == "partial":
        E = PARTIAL_END[C]
        return [(0, E - 416 - 1024, Tw), (0, E - 416 - 512, Tw), (0, E - 416, 416), (1, 512, Tw)][:W]
    raise ValueError(case)


def case_inputs(C: int, case: str, shard: int, rank: int, T: int = T_ROWS, Tw: int = WINDOW, shards: int = 2,
                seed: int = 11) -> dict:
    """-> dict(q, gate [T, 6, 256] bf16, o_w [2560, 1536] bf16, groups [1, T, NL] bf16 (the front's group bias),
    bt [W, LB] int32 (each window's request table), pos [T] int64, se [W] int64, real [T] bool, nblk, wins)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    W = T // Tw
    NL = C // (Q.RATIO * shards)
    LB = C // (Q.BLOCK_SIZE * shards)
    wins = case_windows(C, case, T, Tw)
    nreq = 1 + max(r for r, _, _ in wins)
    sh = torch.tensor([shard], dtype=torch.int64)
    perm = (torch.randperm(nreq * LB, generator=torch.Generator().manual_seed(7)) + 1).to(torch.int32).view(nreq, LB)
    gbs, poss, bts, ses, real = [], [], [], [], []
    for w, (req, st, n) in enumerate(wins):
        pos = torch.arange(st, st + Tw, dtype=torch.int64)
        sel = UP.fitted_selection(Tw, st + Tw, shard, shards, NL, seed=seed + 101 * w)
        gbs.append(UP.group_bias_ks(sel, pos, sh, shards))
        poss.append(pos)
        bts.append(perm[req])
        ses.append(st + n)
        real.append(torch.arange(Tw) < n)
    g = torch.Generator().manual_seed(7000 + rank)
    hl = 6
    return dict(q=(torch.randn(T, hl, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16),
                gate=torch.randn(T, hl, Q.HEAD_DIM, generator=g).to(torch.bfloat16),
                o_w=(torch.randn(2560, hl * Q.HEAD_DIM, generator=g) * 0.02).to(torch.bfloat16),
                groups=torch.cat(gbs)[None].contiguous(), bt=torch.stack(bts).contiguous(), pos=torch.cat(poss),
                se=torch.tensor(ses, dtype=torch.int64), real=torch.cat(real), nblk=nreq * LB + 1, wins=wins)


def host_pools(nblk: int, rank: int):
    """Random K / V pools [nblk, 32, 1, 256] bf16 (block 0 = NULL), seeded by rank."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    g = torch.Generator().manual_seed(2000 + rank)
    k = (torch.randn(nblk, Q.BLOCK_SIZE, 1, Q.HEAD_DIM, generator=g) * 0.5).to(torch.bfloat16)
    v = torch.randn(nblk, Q.BLOCK_SIZE, 1, Q.HEAD_DIM, generator=g).to(torch.bfloat16)
    return k, v


def host_trips(inp: dict, C: int, shard: int, masked: bool, T: int = T_ROWS, Tw: int = WINDOW, shards: int = 2,
               kt: int = 1024) -> list:
    """Per key half (one at a one-pass bucket): {trips: [program 0, program 1], padded: 4 n_iter} of the union
    attention on this case's bias (`chunk_operands`, the mask when masked): a tile's trips max(ceil(union / (kt /
    4)), 1), tiles by parity per program, n_iter = ceil(max / U 4) (`qsa_union_pd_nki` plan)."""
    import math

    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    W = T // Tw
    _, NTw, _ = CK.chunk_geometry(T, W)
    sh = torch.tensor([shard], dtype=torch.int64)
    gb, lbt = CK.chunk_operands(inp["groups"], inp["bt"], inp["pos"], sh)
    if masked:
        gb = UP.pad_rows_unselected(gb, inp["pos"], inp["se"], form="wt")
    parts = [CK.chunk_half(lbt, inp["pos"], gb, shards, h)[2] for h in (0, 1)] if S.union_pd_split(C) else [gb]
    spt = kt // 4
    out = []
    for g in parts:
        sel = (g == 0).view(W, Tw, -1)
        pad = NTw * UP.TR - Tw
        if pad:
            sel = torch.cat([sel, torch.zeros(W, pad, sel.shape[-1], dtype=torch.bool)], 1)
        u = sel.view(W, NTw, UP.TR, -1).any(2).sum(-1).view(-1)                 # [W NTw] tile unions
        tr = torch.clamp((u + spt - 1) // spt, min=1)
        per = [int(tr[0::2].sum()), int(tr[1::2].sum())]
        out.append(dict(trips=per, padded=4 * math.ceil(max(per) / 4)))
    return out


# ------------------------------------------------------------------------------------------- regions
def make_regions(R, window: int, W: int) -> dict:
    """{name: compiled region}: one def (code object) per region, every tensor an argument."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK

    ag, rs, shards = R.ag, R.rs, R.S.KV_SHARDS

    def h0_none(q, groups, k, v, pos, bt, sh):
        return CK.prefill_back_chunk_h0(q, groups, {"k": k, "v": v}, pos, bt, sh, ag=ag, window=window)

    def h0_wt(q, groups, k, v, pos, bt, sh, se):
        return CK.prefill_back_chunk_h0(q, groups, {"k": k, "v": v}, pos, bt, sh, ag=ag, window=window, seq_end=se,
                                        pad_form="wt")

    def h0_rows(q, groups, k, v, pos, bt, sh, se):
        return CK.prefill_back_chunk_h0(q, groups, {"k": k, "v": v}, pos, bt, sh, ag=ag, window=window, seq_end=se,
                                        pad_form="rows")

    def h1_none(q12, o0, m0, l0, gate, groups, k, v, pos, bt, sh, o_w):
        return CK.prefill_back_chunk_h1(q12, o0, m0, l0, gate, groups, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag,
                                        rs=rs, window=window)

    def h1_wt(q12, o0, m0, l0, gate, groups, k, v, pos, bt, sh, o_w, se):
        return CK.prefill_back_chunk_h1(q12, o0, m0, l0, gate, groups, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag,
                                        rs=rs, window=window, seq_end=se, pad_form="wt")

    def h1_rows(q12, o0, m0, l0, gate, groups, k, v, pos, bt, sh, o_w, se):
        return CK.prefill_back_chunk_h1(q12, o0, m0, l0, gate, groups, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag,
                                        rs=rs, window=window, seq_end=se, pad_form="rows")

    def p_none(q, gate, groups, k, v, pos, bt, sh, o_w):
        return CK.prefill_back_chunk(q, gate, groups, None, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag, rs=rs,
                                     window=window)

    def p_wt(q, gate, groups, k, v, pos, bt, sh, o_w, se):
        return CK.prefill_back_chunk(q, gate, groups, None, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag, rs=rs,
                                     window=window, seq_end=se, pad_form="wt")

    def p_rows(q, gate, groups, k, v, pos, bt, sh, o_w, se):
        return CK.prefill_back_chunk(q, gate, groups, None, {"k": k, "v": v}, pos, bt, sh, o_w, ag=ag, rs=rs,
                                     window=window, seq_end=se, pad_form="rows")

    def _ops(groups, pos, bt, sh, se, form, split):  # the bias the union prep reads (h0's at a split bucket)
        gb, lbt = CK.chunk_operands(groups, bt.reshape(W, -1), pos, sh)
        if se is not None:
            gb = CK._chunk_pad_mask(gb, pos, se, W, form)
        return CK.chunk_half(lbt, pos, gb, shards, 0)[2] if split else gb

    def ops_none_s(groups, pos, bt, sh):
        return _ops(groups, pos, bt, sh, None, None, True)

    def ops_wt_s(groups, pos, bt, sh, se):
        return _ops(groups, pos, bt, sh, se, "wt", True)

    def ops_rows_s(groups, pos, bt, sh, se):
        return _ops(groups, pos, bt, sh, se, "rows", True)

    def ops_none_p(groups, pos, bt, sh):
        return _ops(groups, pos, bt, sh, None, None, False)

    def ops_wt_p(groups, pos, bt, sh, se):
        return _ops(groups, pos, bt, sh, se, "wt", False)

    def ops_rows_p(groups, pos, bt, sh, se):
        return _ops(groups, pos, bt, sh, se, "rows", False)

    fns = dict(h0_none=h0_none, h0_wt=h0_wt, h0_rows=h0_rows, h1_none=h1_none, h1_wt=h1_wt, h1_rows=h1_rows,
               p_none=p_none, p_wt=p_wt, p_rows=p_rows, ops_none_s=ops_none_s, ops_wt_s=ops_wt_s,
               ops_rows_s=ops_rows_s, ops_none_p=ops_none_p, ops_wt_p=ops_wt_p, ops_rows_p=ops_rows_p)
    return {k: R.compile(f) for k, f in fns.items()}


# ------------------------------------------------------------------------------------------- rank
def run_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"padmask_r{rank}_"))  # neuronx-cc writes its log into the working directory
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    from .bench_pd_prefill import Progress
    from .bench_qsa_chunk_pd import Rank

    beat = Progress(Path(a.hb_dir), rank)
    R = Rank(rank, world, a)
    dev, row = R.dev, R.row
    out = Path(a.out)
    arms = list(ARMS)
    row.update(arms=arms, cases={})
    W = a.T // a.window
    _, _, NTP = CK.chunk_geometry(a.T, W)

    def save():
        (out / f"rank{rank}.json").write_text(json.dumps(row, default=str, indent=0))

    # start-up self-test: the engine's chunk back self-test with the row form as the default (both forms bit for bit
    # the host mask first), at the job's buckets
    beat("self-test")
    t0, err = time.time(), None
    prev = UP.PAD_MASK_FORM
    UP.PAD_MASK_FORM = "rows"
    try:
        row["self_test"] = CK.chunk_back_self_test(dev, a.T, W, set(a.ctx), compile_fn=R.compile,
                                                   log=lambda m: print(f"[r{rank}] {m}", flush=True), shard=R.shard,
                                                   reps=a.reps, pad_rows=True)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:1500]}"
        row["errors"].append(f"self-test: {err}")
        traceback.print_exc()
    finally:
        UP.PAD_MASK_FORM = prev
    row["self_test_s"] = round(time.time() - t0, 1)
    if not R.agree(err is None):
        row["self_test_failed"] = err or "failed on another rank"
        arms = [x for x in arms if x != "rows"]
        print(f"[r{rank}] SELF-TEST FAILED: the rows arms are dropped ({row['self_test_failed'][:300]})", flush=True)
    save()

    beat("regions")
    reg = make_regions(R, a.window, W)
    sh_d = torch.tensor([R.shard], dtype=torch.int64).to(dev)
    for C in a.ctx:
        split = S.union_pd_split(C)
        if not split:
            assert CK.chunk_back_ok(C, "union_pd"), C
        res_c = row["cases"].setdefault(str(C), {})
        first = True
        for case in CASES[C]:
            if not R.go(f"C={C} {case}", 240):
                break
            key = f"C{C}_{case}"
            beat(f"{key} inputs")
            ent = res_c.setdefault(case, {})
            try:
                inp = case_inputs(C, case, R.shard, rank, a.T, a.window)
                ent["wins"] = inp["wins"]
                ent["trips"] = {m: host_trips(inp, C, R.shard, m == "masked", a.T, a.window)
                                for m in ("unmasked", "masked")}
                k, v = host_pools(inp["nblk"], rank)
                d = {n: inp[n].to(dev) for n in ("q", "gate", "o_w", "groups", "bt", "pos", "se")}
                d["k"], d["v"] = k.to(dev), v.to(dev)
                del k, v
            except Exception as e:  # noqa: BLE001
                row["errors"].append(f"inputs {key}: {type(e).__name__}: {str(e)[:800]}")
                traceback.print_exc()
                R.agree(False)
                save()
                continue
            if not R.agree(True):
                continue
            full = bool(inp["real"].all())
            ent["full_windows"] = full
            fns, outs = {}, {}
            for arm in arms:
                se = () if arm == "none" else (d["se"],)
                beat(f"{key} {arm}")
                if split:
                    h0a = (d["q"], d["groups"], d["k"], d["v"], d["pos"], d["bt"], sh_d) + se
                    r0 = R.try_first(f"h0_{arm}_{key}", reg[f"h0_{arm}"], *h0a)
                    if r0 is None:
                        continue
                    h1x = (d["gate"], d["groups"], d["k"], d["v"], d["pos"], d["bt"], sh_d, d["o_w"]) + se
                    r1 = R.try_first(f"h1_{arm}_{key}", reg[f"h1_{arm}"], *(tuple(r0) + h1x))
                    if r1 is None:
                        continue
                    outs[arm] = [r1.cpu()] + [t[:NTP].cpu() for t in r0[1:]]

                    def fn(arm=arm, h0a=h0a, h1x=h1x):
                        return reg[f"h1_{arm}"](*(tuple(reg[f"h0_{arm}"](*h0a)) + h1x))
                    fns[arm] = (fn, 2)
                else:
                    pa = (d["q"], d["gate"], d["groups"], d["k"], d["v"], d["pos"], d["bt"], sh_d, d["o_w"]) + se
                    r = R.try_first(f"p_{arm}_{key}", reg[f"p_{arm}"], *pa)
                    if r is None:
                        continue
                    outs[arm] = [r.cpu()]
                    fns[arm] = ((lambda arm=arm, pa=pa: reg[f"p_{arm}"](*pa)), 1)
            bit = {}
            if "wt" in outs and "rows" in outs:
                bit["rows_vs_wt"] = all(CK.bits_equal(x, y) for x, y in zip(outs["rows"], outs["wt"]))
                if not bit["rows_vs_wt"]:
                    bit["rows_vs_wt_rows_differ"] = [int(CK.differing_rows(x, y).numel())
                                                     for x, y in zip(outs["rows"], outs["wt"])]
                    row["errors"].append(f"{key}: rows differs from wt {bit['rows_vs_wt_rows_differ']}")
            if "wt" in outs and "none" in outs:
                bit["none_vs_wt"] = all(CK.bits_equal(x, y) for x, y in zip(outs["none"], outs["wt"]))
                if full and not bit["none_vs_wt"]:
                    row["errors"].append(f"{key}: full windows, yet the mask changed the output")
            ent["bitwise"] = bit
            outs = None
            if first:  # the bias operand path alone (composition-independent): once per bucket
                sfx, ops_out = ("s" if split else "p"), {}
                for nm in OPS:
                    if nm == "ops_rows" and "rows" not in arms:
                        continue
                    oa = (d["groups"], d["pos"], d["bt"], sh_d) + (() if nm == "ops_none" else (d["se"],))
                    beat(f"{key} {nm}")
                    o = R.try_first(f"{nm}_{key}", reg[f"{nm}_{sfx}"], *oa)
                    if o is not None:
                        fns[nm] = ((lambda nm=nm, oa=oa: reg[f"{nm}_{sfx}"](*oa)), 1)
                        ops_out[nm] = o.cpu()
                if "ops_wt" in ops_out and "ops_rows" in ops_out:
                    bit["ops_rows_vs_wt"] = CK.bits_equal(ops_out["ops_rows"], ops_out["ops_wt"])
                    if not bit["ops_rows_vs_wt"]:
                        row["errors"].append(f"{key}: ops_rows differs from ops_wt")
                ops_out = None
                first = False
            if fns:
                beat(f"{key} timing")
                ent["timing"] = R.bench(key, fns)
            d = None
            save()
    row["done"] = True
    save()
    R.barrier()


# ------------------------------------------------------------------------------------------- summary
def _med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 4) if v else None


def _within(x, lo_hi):
    lo, hi = lo_hi
    return x is not None and (lo is None or x >= lo) and (hi is None or x <= hi)


def summarize(ranks: list, ctx, rc: int = 0) -> dict:
    """Per C and case: ms per QSA layer per arm (median over ranks of each rank's summed region medians), the
    differences, the host trips (rank 0 and 1: both shards), the bitwise flags; the verdict at RULE's bucket."""
    S = dict(rc=rc, fail=[], timing={}, pred={str(k): v for k, v in PRED.items()}, rule=RULE, verdict=None, lines=[])
    for r in ranks:
        if r.get("errors"):
            S["fail"] += [f"r{r.get('rank')}: {e}" for e in r["errors"][:4]]
        if r.get("dropped"):
            S["fail"] += [f"r{r.get('rank')} dropped {k}: {v}" for k, v in list(r["dropped"].items())[:3]]
        if r.get("self_test_failed"):
            S["fail"].append(f"r{r.get('rank')} self-test: {str(r['self_test_failed'])[:300]}")
    S["self_test"] = {str(r.get("rank")): r.get("self_test") for r in ranks if "self_test" in r}
    for C in ctx:
        for case in CASES[C]:
            ents = [((r.get("cases") or {}).get(str(C)) or {}).get(case) or {} for r in ranks]
            per = {}
            for en in ents:
                for n, t in (en.get("timing") or {}).items():
                    per.setdefault(n, []).append(t.get("median_ms"))
            if not per:
                continue
            ms = {n: _med(v) for n, v in per.items()}
            ls = {n: [(en.get("timing") or {})[n]["launches"] for en in ents if n in (en.get("timing") or {})]
                  for n in per}
            e = dict(ms=ms, ms_rank={n: v for n, v in per.items()},
                     launches={n: [_med([x[i] for x in v]) for i in range(len(v[0]))] for n, v in ls.items() if v},
                     full_windows=ents[0].get("full_windows"), wins=ents[0].get("wins"),
                     trips={f"shard{i}": ents[i].get("trips") for i in (0, 1) if i < len(ents)},
                     bitwise=[en.get("bitwise") for en in ents])
            for x, y in (("wt", "none"), ("rows", "none"), ("wt", "rows"), ("ops_wt", "ops_none"),
                         ("ops_rows", "ops_none")):
                if ms.get(x) is not None and ms.get(y) is not None:
                    e[f"{x}-{y}"] = round(ms[x] - ms[y], 4)
            S["timing"][f"{C}_{case}"] = e
    full = [e for k, e in S["timing"].items() if k.startswith(f"{RULE['C']}_") and e.get("full_windows")]
    d_wr = _med([e.get("wt-rows") for e in full])
    d_wn = _med([e.get("wt-none") for e in full])
    bits = [b for e in S["timing"].values() for b in e["bitwise"] if b]
    rows_bit = bool(bits) and all(b.get("rows_vs_wt") for b in bits if "rows_vs_wt" in b) and \
        any("rows_vs_wt" in b for b in bits)
    st_failed = any(r.get("self_test_failed") for r in ranks)
    S["verdict"] = (None if d_wn is None else "KILL (self-test)" if st_failed
                    else "KILL (bits)" if d_wr is not None and not rows_bit
                    else "KILL (not the mask)" if d_wn < RULE["kill"] else "GO" if (d_wr or 0) >= RULE["go"]
                    else "between")
    S["lines"].append(f"262k full windows: wt - none {d_wn} ms/layer (pred {PRED[262144]['wt_none']}; KILL < "
                      f"{RULE['kill']}), wt - rows {d_wr} (pred >= {PRED[262144]['wt_rows'][0]}; GO >= {RULE['go']}),"
                      f" rows bitwise wt: {rows_bit}")
    for k, e in S["timing"].items():
        C = int(k.split("_")[0])
        p = PRED.get(C, {})
        chk = {nm: _within(e.get(f"{a}-{b}") if a != b else e["ms"].get(a), p[nm])
               for nm, (a, b) in (("none", ("none", "none")), ("wt", ("wt", "wt")), ("wt_none", ("wt", "none")),
                                  ("rows_none", ("rows", "none")), ("wt_rows", ("wt", "rows"))) if nm in p}
        e["in_pred"] = chk
    if not full:
        S["fail"].append(f"no full-window timing at {RULE['C']}")
    return S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ctx", default="262144,131072", help="in run order (the rule's bucket first)")
    ap.add_argument("--T", type=int, default=T_ROWS)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--reps", type=int, default=2, help="the start-up self-test's repeat count")
    ap.add_argument("--stall-s", type=float, default=600.0)
    ap.add_argument("--minutes", type=float, default=33.0, help="no new case after this (the summary still runs)")
    a = ap.parse_args()
    a.ctx = tuple(int(v) for v in a.ctx.split(",") if v)
    bad = [C for C in a.ctx if C not in CASES]
    if bad:
        print(f"--ctx: no cases for {bad} (have {sorted(CASES)})", flush=True)
        return 2
    out = out_dir()
    a.out, a.hb_dir = str(out), str(out / "hb")
    a.cores = job_cores(4)
    if len({c // 4 for c in a.cores}) != 1:
        print(f"TOPOLOGY: cores {a.cores} are not one chip", flush=True)
        return 3
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "180")  # a hung NEFF fails its launch, not the job
    print("META " + json.dumps(dict(cores=a.cores, env=env_meta(), args=vars(a)), default=str), flush=True)
    t0 = time.time()
    rc = spawn_watched(run_rank, a.cores, a, Path(a.hb_dir), a.stall_s, "padmask", deadline_s=a.minutes * 60 + 240)
    print(f"RANKS rc={rc} after {time.time() - t0:.0f} s", flush=True)
    ranks = []
    for r in range(4):
        f = out / f"rank{r}.json"
        ranks.append(json.loads(f.read_text()) if f.is_file() else {"rank": r, "errors": ["no rank file"]})
    S = summarize(ranks, a.ctx, rc)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY " + json.dumps({k: S.get(k) for k in ("verdict", "lines", "fail")}, default=str), flush=True)
    for k, e in S["timing"].items():
        print(f"TIMING {k} " + json.dumps({x: e.get(x) for x in e if x not in ("ms_rank", "wins")}, default=str),
              flush=True)
    return 1 if (rc or S["fail"]) else 0


if __name__ == "__main__":
    main_guard(main)
