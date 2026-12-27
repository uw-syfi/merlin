"""Compile / warm-up management for the Neuron engine.

Every compiled region is one NEFF per distinct input-shape set. A cold engine compiles them on first use, serially,
in every rank at once; the first steps of j76 took 76-104 s each. This module makes that a separate, measured step:

  1. `plan(...)` enumerates the scheduler-level shape cases a profile can produce: decode batches (B rows of
     context ctx), prefill chunks (n rows ending at ctx), for every DP group in lockstep. Ops may refine it with
     `ops.warmup_ctx(max_context)` (the context buckets their kernels use) and `ops.shape_key(case)` (cases mapping to
     the same graphs are run once); v0 NeuronOps' rules are built in (`v0_shape_key`, `v0_ctx_buckets`).
  2. `run_warmup(engine, cases, ...)`:
       phase A (precompile, parallel): every rank traces its share of the cases (cases[rank::world]) inside the
         toolchain's `native_precompile()` scope (libtorch_neuronx_lite: graphs are lowered and queued to the
         compilation service without executing; the scope exit waits for all of them), so the compiles of all graphs
         run concurrently across ranks and service workers instead of one after another. Ranks then meet at a gloo
         barrier. NEFFs land in the persistent cache (/cache in jobs; never purge it).
       phase B (load, lockstep): every rank runs every case for real: cache hits, NEFF load (executor build per graph
         per rank), one execution (also proves the graphs run). KV pools are zeroed afterwards (`ops.reset()`).
     A probe wraps the toolchain's `_fw_compiler` and `_executor_for` and the ops' region calls and records, per graph:
     region, case, cache key, NEFF-cache hit before the compile, lower(+compile) seconds, NEFF load seconds, the
     region's first-call wall. Serial mode (`precompile=False`) gives true per-graph compile seconds (the compile is
     synchronous there).
  3. A warm start = the same cases with every NEFF in the cache: what remains is trace + load per graph per rank.

NEFFs depend on shapes / dtypes / collective layout only, not on weight values, and the per-layer regions are shared by
all layers of a kind; so a truncated synthetic engine (layers 0-3: dense, MoE local, MoE global) at the serving layout
precompiles everything the full real engine runs (`python -m merlin.serving.ergo.neuron.engine.warmup device --weights synth:4:0`).

Device run (ergo-bringup job):
    python -m merlin.serving.ergo.neuron.engine.warmup device --world 8 --weights synth:4:0 --out $VIBESYS_ARTIFACTS_DIR \
        [--decode-buckets 1,8,64] [--chunks 128,1024] [--ctx 512,2048,8192] [--serial]
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import os
import socket
import sys
import time

from .batch import PAGE_TOKENS as PAGE, StepBatch, SeqRows, window_first_page

LABEL: contextvars.ContextVar = contextvars.ContextVar("ergo_warmup_label", default="")
REGION: contextvars.ContextVar = contextvars.ContextVar("ergo_warmup_region", default="")


# ------------------------------------------------------------------------------------------------ cases
def case(kind: str, B: int, n: int, ctx: int, ng: int = 0) -> dict:
    """kind "decode" (n == 1) | "prefill"; B sequences per DP group, n rows each, the last row at position ctx - 1;
    ng > 0: rows only in the first ng DP groups (CP decode attends only the real rows: other graphs, j204 / j206)."""
    c = dict(kind=kind, B=B, n=n, ctx=ctx, label=f"{kind}-B{B}-n{n}-ctx{ctx}" + (f"-g{ng}" if ng else ""))
    if ng:
        c["ng"] = ng
    return c


def v0_ctx_buckets(max_context: int) -> list[int]:
    """Distinct global-attention key lengths of the v0 torch regions: every multiple of 512 (KEY_BLOCK)."""
    return list(range(512, max_context + 1, 512))


def v0_shape_key(c: dict) -> tuple:
    """The v0 NeuronOps graphs a case runs (neuron_ops.NeuronOps.begin): attention launch shapes per layer kind,
    the row bucket of the FFN / embed regions and the head's sampled-row bucket."""
    from .neuron_ops import DECODE_ROWS, KEY_BLOCK, ROW_BUCKETS, bucket

    B, n, ctx = c["B"], c["n"], c["ctx"]
    start = ctx - n
    sk = lambda s: -(-s // KEY_BLOCK) * KEY_BLOCK  # noqa: E731
    loc = sk(ctx - max(0, start - 511))
    if n == 1:
        att = ("dec", bucket(B, DECODE_ROWS), sk(ctx), loc)
    else:
        att = ("pre", B, bucket(n, (128, 256, 512, 1024, 2048, 4096)), sk(ctx), loc) + (
            ("sp",) if c.get("kind") == "sp_prefill" else ())
    return att, bucket(B * n, ROW_BUCKETS), bucket(B, ROW_BUCKETS)


def kv_capacity(ops) -> int | None:
    """One request's KV capacity in tokens on this layout (None: unknown / not CP): the gated split's replicated pages
    below the gate + every stripe's split pages; plain CP: every group's pages. Warm-up cases past it would need page
    ids that do not exist (j679)."""
    sm = getattr(ops, "smap", None)
    if sm is None or not hasattr(sm, "P"):
        return None
    if _gated(sm):
        return (sm.j0 + (sm.P - sm.R) * sm.ns) * PAGE
    return sm.P * sm.cp * PAGE


def plan(prof, ops=None, max_context: int | None = None, decode_buckets=None, chunks=None, ctx=None,
         groups: int = 1) -> tuple[list[dict], dict]:
    """-> (cases deduplicated by the ops' shape key, summary). Defaults: decode batch sizes 1..max_decode_rows at the
    ops' row buckets, prefill chunks = row buckets up to prof.prefill_chunk, contexts = the ops' context buckets up to
    max_context (`ops.warmup_ctx`; v0: multiples of 512 -> capped, see summary["full_coverage_graphs"])."""
    from .neuron_ops import DECODE_ROWS

    maxc = max_context or prof.max_context
    kc = kv_capacity(ops)  # (engine2, j679: no case past one request's KV capacity; apply ONLY kc to CP contexts,
    #   not maxc which is the runner's v0 cap ERGO_WARMUP_MAX_CTX=16k, j696)
    if kc:
        maxc = min(maxc, kc)
    key = getattr(ops, "shape_key", None) or v0_shape_key
    full_ctx = (getattr(ops, "warmup_ctx", None) or v0_ctx_buckets)(maxc)
    if decode_buckets is None:  # B 1 and the full batch only (2 / 4 compile on first use: the j209 warm-up)
        decode_buckets = sorted({1, max(1, prof.max_decode_rows)})
    if chunks is None:
        chunks = [b for b in (128, 256, 512, 1024, 2048, 4096) if b <= prof.prefill_chunk] or [prof.prefill_chunk]
    if ctx is None:  # a geometric subset of the context buckets (the full set is reported, not compiled)
        ctx, c = [], full_ctx[0]
        while c <= maxc:
            ctx.append(min(full_ctx, key=lambda x: abs(x - c)))
            c *= 2
        ctx = sorted(set(ctx))
        extra = getattr(ops, "warmup_ctx_cp", None)  # CP: one context per page bucket up to the profile's max
        if extra is not None:
            ctx = sorted(set(ctx) | set(extra(int(prof.max_context))))
        if kc:
            ctx = [x for x in ctx if x <= kc]
    sp = bool(getattr(prof, "sp_prefill", False)) and groups > 1 and bool(getattr(ops, "cp", 1) > 1)
    cpd = groups > 1 and getattr(ops, "cp", 1) > 1
    parts_of = getattr(ops, "shape_parts", None)
    if parts_of is not None and cpd:  # CP: cover every region graph a serving step can run, greedily
        out, summ = _plan_parts(prof, ops, ctx, decode_buckets, sp, groups, maxc, full_ctx, chunks)
        if getattr(ops, "dspark", None) is not None:  # DSPARK graphs (ergo/dspark: verify block, drafter regions)
            from merlin.serving.ergo.dspark.drafter import warm_cases
            out += warm_cases(prof, ops, groups, ctx, plan=out)
        return out, summ
    cases, seen = [], {}
    for cx in ctx:
        for B in decode_buckets:
            cases.append(case("decode", B, 1, cx))
            if cpd and B == 1:  # CP decode's real-row buckets a real step hits: one row in one group (C1, a lone
                cases.append(case("decode", B, 1, cx, 1))  # request); rows in every group = the case above
        for n in chunks:
            if n <= cx:
                cases.append(case("prefill", 1, n, cx))
            if sp and n == prof.prefill_chunk and groups * n <= cx:  # SP prefill at the full chunk (tails: first use)
                cases.append(case("sp_prefill", 1, n, cx))
    out = []
    for c in cases:
        k = key(c)
        if k in seen:
            seen[k]["dups"].append(c["label"])
            continue
        c["key"], c["dups"] = repr(k), []
        seen[k] = c
        out.append(c)
    cap = int(os.environ.get("ERGO_WARMUP_MAX_CASES", "68"))  # hard cap (uc-c32: 129 cases ran out of HBM for NEFFs)
    capped = out[cap:]
    if capped:  # keep the plan's order: every ctx's decode first, then prefill; the rest compiles on first use
        out = out[:cap]
    full = len({key(case("decode", B, 1, cx)) for B in decode_buckets for cx in full_ctx}
               | {key(case("prefill", 1, n, cx)) for n in chunks for cx in full_ctx if n <= cx})
    summ = dict(cases=len(out), raw_cases=len(cases), decode_buckets=decode_buckets, chunks=chunks, ctx=ctx,
                max_context=maxc, ctx_buckets_full=len(full_ctx), full_coverage_cases=full, groups=groups,
                cap=cap, capped=[c["label"] for c in capped])
    return out, summ


def _plan_parts(prof, ops, ctx, decode_buckets, sp, groups, maxc, full_ctx, chunks):
    """CP warm-up by region graphs (ops.shape_parts): candidates = decode (B in decode_buckets, rows in all groups /
    B 1 in one group) at one context (cp_fixed_pages: the table does not depend on it; else per context), prefill at
    n in the row / Tq buckets {16, 64, 128, 256, 512, 1024} up to prefill_chunk, each at its first window (ctx = n)
    and steady window (ctx = n + 511) and at every context of `ctx` (CP chunk buckets), SP at n = prefill_chunk; a
    candidate is kept when it adds a region graph not yet covered. Cap: ERGO_WARMUP_MAX_CASES."""
    fixed = int(getattr(ops, "options", {}).get("cp_fixed_pages", 0) or 0) if hasattr(ops, "options") else 0
    cand = []
    for cx in (ctx[:1] if fixed else ctx):
        for B in decode_buckets:
            cand.append(case("decode", B, 1, cx))
            if B == 1:
                cand.append(case("decode", B, 1, cx, 1))
    pgd = []  # past-gate decode graphs under cp_fixed_pages (ERGO_WARMUP_PAST_GATE=1, j667 / j803)
    cxg = past_gate_ctx(prof, ops)
    if fixed and cxg:
        for B in decode_buckets:
            pgd.append(case("decode", B, 1, cxg))
            if B == 1:
                pgd.append(case("decode", B, 1, cxg, 1))
        cand += pgd
    ns = [n for n in (16, 64, 128, 256, 512, 1024, 2048, 4096) if n <= prof.prefill_chunk] or [prof.prefill_chunk]
    for n in ns:
        for cx in sorted({n, n + 511} | {x for x in ctx if x >= n}):
            cand.append(case("prefill", 1, n, cx))
    gate = []  # gated split (engine2, j458: SP steps past the 256k gate compiled on demand): one context per split
    #   chunk bucket C (prefill_index: the split part's C = pow2 >= its pages per rank, 4 .. FLAT_PAGES)
    sm = getattr(ops, "smap", None)
    if _gated(sm):
        from . import cp_attn as CPA
        C = 4
        # (engine2, j679: cap split chunk buckets at one request's KV capacity and warm the last reachable bucket at
        # the capacity itself; use prof.max_context rather than maxc, the runner's v0 cap, j696)
        top = min(int(prof.max_context), (sm.j0 + (sm.P - sm.R) * sm.ns) * PAGE)
        while C <= CPA.FLAT_PAGES:
            cx = sm.j0 * PAGE + C * PAGE * sm.ns
            if cx > top:
                if top <= sm.j0 * PAGE + (C // 2) * PAGE * sm.ns:  # (no context of this bucket fits)
                    break
                cx = top
            gate.append(cx)
            C *= 2
        n = prof.prefill_chunk
        for cx in gate:
            cand.append(case("prefill", 1, n, cx))
    if sp:  # pieces pad to SP_TQ rows: what varies is the window-key bucket (short prompts) and the chunk bucket C
        far = {600000} if min(prof.max_context, kv_capacity(ops) or prof.max_context) >= 600000 else set()
        sc = spcb_ctx(ops, groups, prof.prefill_chunk,
                      min(int(prof.max_context), kv_capacity(ops) or int(prof.max_context)))
        for cx in sorted({8, 600, 1100, 1600, 2100} | {groups * prof.prefill_chunk + 511} | set(ctx) | far | set(gate)
                         | ({sc} if sc else set())):
            n = max(2, min(prof.prefill_chunk, cx // groups))
            cand.append(case("sp_prefill", 1, n, cx))
    if sp and groups > 2:  # c600780 (j1033: 4 on-demand graphs on a mixed step with 1024-row + 1-row pieces):
        #   warm full pieces + 1-row pieces (decode launch at the step's row bucket; pre_rowcoll does not adopt).
        n = prof.prefill_chunk
        R_ = next((b_ for b_ in (16, 64, 256, 1024, 2048, 4096) if b_ >= n), n)
        g_ = getattr(getattr(ops, "smap", None), "j0", 1 << 60)
        top = min(int(prof.max_context), kv_capacity(ops) or int(prof.max_context))
        past = [cx for cx in ((g_ + 64) * PAGE,) if g_ < (1 << 59) and cx + n <= top]
        for sub in ("prefill", "sp_prefill"):
            for dg, db in ((1, 1), (2, 1), (1, 2)):  # (groups with 1-row pieces, pieces per group)
                mult = 1 if sub == "prefill" else groups - dg  # (SP: the request's pieces before ctx)
                for cx in sorted({mult * n, mult * n + 1535, 98304, 131072} | {cx_ + mult * n for cx_ in past}):
                    if cx > top:
                        continue
                    for dcx in sorted({4096} | set(past)):
                        cand.append(dict(kind="pre_dec", sub=sub, B=1, n=n, ctx=cx, dctx=dcx, R=R_, dg=dg, db=db,
                                         label=f"pre_dec-{sub}-n{n}-ctx{cx}-d{dcx}-g{dg}x{db}"))
    covered, out = set(), []
    for c in cand:
        parts = {repr(x) for x in ops.shape_parts(c)}
        if parts - covered:
            covered |= parts
            c["key"], c["dups"], c["parts"] = repr(ops.shape_key(c)), [], sorted(parts)
            out.append(c)
    cap = int(os.environ.get("ERGO_WARMUP_MAX_CASES", "68")) + sum(1 for c in out if any(c is x for x in pgd))
    capped = out[cap:]
    out = out[:cap]
    summ = dict(cases=len(out), raw_cases=len(cand), decode_buckets=decode_buckets, chunks=ns, ctx=ctx, max_context=maxc,
                ctx_buckets_full=len(full_ctx), groups=groups, cap=cap, capped=[c["label"] for c in capped],
                parts=len(covered))
    return out, summ


def _forward_case(engine, c: dict, step: int, groups: int, global_pages: int, local_pages: int, cp: int = 1):
    """One warm-up case through the engine (a dspark "spec_ahead" case: two pipelined steps, ergo/dspark)."""
    if c["kind"] == "spec_ahead":
        from merlin.serving.ergo.dspark.drafter import warm_ahead
        return warm_ahead(engine, c, step, groups, global_pages, local_pages, cp)
    return engine.forward(make_batch(c, step, groups, global_pages, local_pages, cp,
                                     smap=getattr(getattr(engine, "ops", None), "smap", None)))


def gated_pages(sm, npg: int, rid: int) -> list:
    """Page ids of a sequence's npg logical pages under a gated split (StripeMap j0 > 0; engine2): page j takes the next
    slot of its key (replicated key j % cp before j0, split key cp + j % ns after), rows offset so that they mostly hold
    different pages (cycling over each key's slots; contents are garbage, as make_batch's)."""
    cur, out = {}, []
    for j in range(npg):
        k = sm.key(j)
        n = cur.get(k, 0)
        cur[k] = n + 1
        out.append(sm.page_id(k, (n + rid * 61) % sm.size(k)))
    return out


def spcb_ctx(ops, groups: int, chunk: int, top: int) -> int:
    """First SP-step end context (multiple of groups * chunk, <= top) that triggers cp_prefill_flat=2's
    all-groups chunk region (`spcb_tagged`); returns 0 if off or unreachable (j816 / j884)."""
    from .neuron_ops import spcb_tagged
    opts = getattr(ops, "options", None) or {}
    if int(opts.get("cp_prefill_flat", 0) or 0) != 2 or not hasattr(ops, "shape_key") or groups <= 1:
        return 0
    step = groups * chunk
    for end in range(step, int(top) + 1, step):
        if spcb_tagged(ops.shape_key(case("sp_prefill", 1, chunk, end))):
            return end
    return 0


def _gated(smap) -> bool:
    return smap is not None and smap.sp > 1 and 0 < smap.j0 < (1 << 59)


def cp_verify_sig(prof, ops, per_group: list) -> str | None:
    """CP decode index shape signature for a decode/verify step's rows (9df1a96): rank (0, 0), device form, spec,
    with row buckets. None without a CP stripe map."""
    import io

    import torch

    from . import cp_attn as CA
    from .neuron_ops import DECODE_ROWS, attn_bucket, bucket
    sm = getattr(ops, "smap", None)
    if sm is None or int(getattr(ops, "cp", 1) or 1) <= 1:
        return None
    nd = max((len(x) for x in per_group), default=0)
    if nd == 0:
        return None
    Bb = attn_bucket(nd)
    fixed = int((getattr(ops, "options", None) or {}).get("cp_fixed_pages", 0) or 0)
    gpg = int(getattr(prof, "global_pages", 0) or 0) or int(getattr(sm, "P", 0) or 0) + 1
    with contextlib.redirect_stdout(io.StringIO()):
        ix = CA.decode_index(per_group, Bb, sm, 0, 0, gpg, True, fixed_pages=fixed, spec=True)

    def shp(x):
        if isinstance(x, torch.Tensor):
            return tuple(x.shape)
        if isinstance(x, dict):
            return tuple(sorted((k, shp(v)) for k, v in x.items()))
        if isinstance(x, (list, tuple)):
            return tuple(shp(v) for v in x)
        return x if isinstance(x, (int, str, bool, type(None))) else type(x).__name__
    return repr(("cpsig", bucket(nd, DECODE_ROWS), Bb, shp({k: v for k, v in ix.items() if k != "wslot"})))


def verify_layout_classes(groups: int, sizes: tuple, budget: int, slots: int, SS: int) -> dict:
    """Exhaustive batched-verify step classes with one witness layout each (9df1a96): per group any verify blocks of
    sizes S in `sizes` and plain rows within `budget` rows and `slots` sequences (superset of BatchSpecScheduler,
    adaptive included), keyed by (decode bucket, shared-run class, has_block)."""
    from .neuron_ops import attn_rows, bucket
    opts = {}
    sizes = tuple(sorted({int(x) for x in sizes if int(x) >= 2}, reverse=True))

    def rec(i, rows, nseq, runs, lay):
        if i == len(sizes):
            for p_ in range(0, min(budget - rows, slots - nseq) + 1):
                key = (rows + p_, runs + p_, bool(lay))
                if key not in opts:
                    opts[key] = lay + [1] * p_
            return
        S = sizes[i]
        k = 0
        while rows + k * S <= budget and nseq + k <= slots:
            rec(i + 1, rows + k * S, nseq + k, runs + k * (-(-S // SS) if SS > 1 else S), lay + [S] * k)
            k += 1
    rec(0, 0, 0, 0, [])
    states = {(0, 0, False): []}
    for _ in range(groups):
        nxt = {}
        for (mr, tr, hb), lays in states.items():
            for (rows, runs, blk), lay in opts.items():
                key = (max(mr, rows), tr + runs, hb or blk)
                if key not in nxt:
                    nxt[key] = lays + [lay]
        states = nxt
    out = {}
    for (mr, tr, hb), lays in states.items():
        if mr == 0:
            continue
        Bt = groups * bucket(mr, attn_rows())
        if not hb or SS <= 1:
            cls = "plain"
        elif tr <= Bt // SS:
            cls = "a"
        elif tr <= Bt // SS + groups * (SS - 1):
            cls = "b"
        else:
            cls = "plain"
        key = (bucket(mr, attn_rows()), cls, hb)
        if key not in out:
            out[key] = lays
    return out


def verify_guard_cases(prof, ops, groups: int, ctxs: list, have: set, sizes: tuple, n: int, drafter_part) -> list:
    """Explicit-layout batched-verify warm-up cases for every verify_layout_classes class whose cp_verify_sig is not
    yet in `have`, across contexts `ctxs` (below / past the gated split's gate) (9df1a96)."""
    from merlin.serving.ergo.dspark.batch_drafter import warm_batch_b

    from . import cp_attn as CA
    from .neuron_ops import DECODE_ROWS, bucket
    budget = int(getattr(prof, "dspark_batch_rows", 0) or 0) or int(getattr(prof, "max_decode_rows", 8) or 8)
    slots = int(getattr(prof, "max_seqs", 8) or 8)
    gpg = int(getattr(prof, "global_pages", 0) or 0) or int(getattr(getattr(ops, "smap", None), "P", 0) or 0) + 1
    lpg = int(getattr(prof, "local_pages", 0) or 0) or 128
    classes = verify_layout_classes(groups, sizes, budget, slots, int(CA.SHARED_S or 0))
    if len(sizes) > 1:
        one = verify_layout_classes(groups, sizes[:1], budget, slots, int(CA.SHARED_S or 0))
        classes = {k: one.get(k, v) for k, v in classes.items()}
    sm = getattr(ops, "smap", None)
    out = []
    for (Bk, cls, hb), lay in sorted(classes.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if not hb:
            continue
        rows = max(sum(lay_g) for lay_g in lay)
        for x in ctxs:
            c = dict(kind="specb_verify", B=bucket(rows, DECODE_ROWS), n=1, ctx=x, lay=[list(g_) for g_ in lay], dn=n)
            b = warm_batch_b(c, 0, groups, gpg, lpg, cp=int(getattr(ops, "ns", 1) or 1), smap=sm)
            sig = cp_verify_sig(prof, ops, [[s_ for s_ in b.seqs if s_.group == g] for g in range(groups)])
            if sig is None or sig in have:
                continue
            have.add(sig)
            R = bucket(rows, DECODE_ROWS)
            c.update(label=f"specb_verify-lay{Bk}{cls}-r{rows}-ctx{x}", dups=[],
                     key=repr(("dspark", "batch", n, "lay", Bk, cls) + (x,)),
                     parts=sorted({sig, drafter_part(R)}))
            out.append(c)
    return out


def past_gate_ctx(prof, ops) -> int:
    """One decode context past the gated split's gate when ERGO_WARMUP_PAST_GATE=1 (0 if off / unreachable)."""
    sm = getattr(ops, "smap", None)
    if not _gated(sm) or os.environ.get("ERGO_WARMUP_PAST_GATE", "0") != "1":
        return 0
    cx = sm.j0 * PAGE + 4 * PAGE * sm.ns
    return cx if cx <= int(getattr(prof, "max_context", 0) or 0) else 0


def make_batch(c: dict, step: int, groups: int, global_pages: int, local_pages: int, cp: int = 1,
               smap=None) -> StepBatch:
    """A StepBatch with the case's shapes in every DP group: page tables cycle over the pools' non-scratch pages
    (contents are garbage; call ops.reset() after warm-up). smap: the ops' StripeMap - under a gated split the page ids
    follow its keys (plain ns-striped ids fail the owner-page key check past / before the gate)."""
    if c["kind"].startswith(("spec_", "specb_")):  # dspark cases (ergo/dspark/drafter.py / batch_drafter.py)
        from merlin.serving.ergo.dspark.drafter import warm_batch
        return warm_batch(c, step, groups, global_pages, local_pages, cp, smap=smap)
    seqs, rid = [], 0
    gp, lp = max(1, global_pages - 1), max(1, local_pages - 1)

    def ids(npg_, rid_):
        return gated_pages(smap, npg_, rid_) if _gated(smap) else [((j // cp + rid_) % gp) * cp + j % cp
                                                                   for j in range(npg_)]

    if c["kind"] == "pre_dec":  # c600780 (j1033): mixed prefill step (full pieces + 1-row pieces in last dg groups)
        ctx, n, dctx, dg = c["ctx"], c["n"], c["dctx"], int(c.get("dg", 1))
        npre = groups - dg
        assert c["sub"] != "sp_prefill" or ctx >= npre * n, c["label"]
        if c["sub"] == "sp_prefill":  # one request's SP pieces in groups 0 .. npre-1
            s0 = ctx - npre * n
            gpages, lbase = ids(-(-ctx // PAGE), 0), window_first_page(s0)
            for g in range(npre):
                a = s0 + g * n
                seqs.append(SeqRows(rid=0, group=g, start=a, tokens=[3] * n, gpages=gpages[:(a + n - 1) // PAGE + 1],
                                    lbase=lbase, lpages=[(lbase + i) % lp for i in range((ctx - 1) // PAGE - lbase + 1)],
                                    sample=g == npre - 1))
        else:  # plain pieces in groups 0 .. min(2, npre)-1, each ending at ctx
            for g in range(min(2, npre)):
                lb = window_first_page(ctx - n)
                seqs.append(SeqRows(rid=g, group=g, start=ctx - n, tokens=[3] * n, gpages=ids(-(-ctx // PAGE), g),
                                    lbase=lb, lpages=[(lb + i + g) % lp for i in range((ctx - 1) // PAGE - lb + 1)],
                                    sample=True))
        for g in range(npre, groups):
            for j in range(int(c.get("db", 1))):  # (db: 1-row pieces per group)
                rd, lb = groups + 2 * g + j, window_first_page(dctx - 1)
                seqs.append(SeqRows(rid=rd, group=g, start=dctx - 1, tokens=[3], gpages=ids(-(-dctx // PAGE), rd),
                                    lbase=lb, lpages=[(lb + i + rd) % lp for i in range((dctx - 1) // PAGE - lb + 1)],
                                    sample=True))
        return StepBatch(step=step, kind="prefill", seqs=seqs, ops=[[] for _ in range(groups)])
    if c["kind"] == "sp_prefill":  # one request: piece g of n rows in group g, the last piece ending at ctx
        ctx, n = c["ctx"], c["n"]
        s0 = ctx - groups * n
        npg = -(-ctx // PAGE)
        lbase = window_first_page(s0)
        gpages = gated_pages(smap, npg, 0) if _gated(smap) else [((j // cp) % gp) * cp + j % cp for j in range(npg)]
        for g in range(groups):
            a = s0 + g * n
            seqs.append(SeqRows(rid=0, group=g, start=a, tokens=[3] * n, gpages=gpages[:(a + n - 1) // PAGE + 1],
                                lbase=lbase, lpages=[(lbase + i) % lp for i in range((ctx - 1) // PAGE - lbase + 1)],
                                sample=g == groups - 1))
        return StepBatch(step=step, kind="prefill", seqs=seqs, ops=[[] for _ in range(groups)])
    for g in range(c.get("ng") or groups):
        for _ in range(c["B"]):
            ctx, n = c["ctx"], c["n"]
            start = ctx - n
            npg = -(-ctx // PAGE)
            lbase = window_first_page(start)
            seqs.append(SeqRows(rid=rid, group=g, start=start, tokens=[3] * n,
                                gpages=(gated_pages(smap, npg, rid) if _gated(smap) else
                                        [((j // cp + rid) % gp) * cp + j % cp for j in range(npg)]), lbase=lbase,
                                lpages=[(lbase + i + rid) % lp for i in range((ctx - 1) // PAGE - lbase + 1)],
                                sample=True))
            rid += 1
    return StepBatch(step=step, kind=c["kind"], seqs=seqs, ops=[[] for _ in range(groups)])


# ------------------------------------------------------------------------------------------------ probe
class Probe:
    """Wraps libtorch_neuronx_lite's native backend (`_fw_compiler`: lowering + compile submit, synchronous outside
    native_precompile; `_executor_for`: NEFF load per graph) and the ops' region calls (`ops._timed`)."""

    def __init__(self, ops=None):
        self.graphs: list[dict] = []
        self.loads: dict[str, float] = {}
        self.regions: list[dict] = []
        self.ops = ops
        self._undo = []

    def install(self):
        try:
            from libtorch_neuronx_lite.compile import native_backend as nb
        except ImportError:
            nb = None
        if nb is not None:
            fw0, ex0 = nb._fw_compiler, nb._executor_for

            def fw(gm, example_inputs, *a, **k):
                t0 = time.perf_counter()
                out = fw0(gm, example_inputs, *a, **k)
                dt = time.perf_counter() - t0
                key = getattr(out, "cache_key", None)
                hit = None
                try:
                    hit = key is not None and nb._lookup_persistent_key(key) is not None
                except Exception:  # noqa: BLE001
                    pass
                shapes = [list(getattr(x, "shape", [])) for x in example_inputs[:12]]
                self.graphs.append(dict(case=LABEL.get(), region=REGION.get(), key=key, cache_hit=hit,
                                        lower_s=round(dt, 3), n_inputs=len(example_inputs), shapes=shapes))
                return out

            def ex(artifact):
                k = artifact.cache_key
                if k in nb._EXECUTORS:
                    return ex0(artifact)
                t0 = time.perf_counter()
                out = ex0(artifact)
                self.loads[k] = round(time.perf_counter() - t0, 3)
                return out

            nb._fw_compiler, nb._executor_for = fw, ex
            self._undo.append(lambda: (setattr(nb, "_fw_compiler", fw0), setattr(nb, "_executor_for", ex0)))
        ops = self.ops
        if ops is not None and hasattr(ops, "_timed"):
            t0f = ops._timed

            def timed(name, fn, *a, **k):
                tok = REGION.set(name)
                t = time.perf_counter()
                try:
                    return t0f(name, fn, *a, **k)
                finally:
                    self.regions.append(dict(case=LABEL.get(), region=name, wall_s=time.perf_counter() - t))
                    REGION.reset(tok)

            ops._timed = timed
            self._undo.append(lambda: delattr(ops, "_timed"))
        return self

    def uninstall(self):
        for u in reversed(self._undo):
            u()
        self._undo = []

    def report(self) -> list[dict]:
        out = []
        for g in self.graphs:
            g = dict(g)
            g["load_s"] = self.loads.get(g["key"])
            out.append(g)
        return out


SPAWN_FAILED = "posix_spawn failed"
PRECOMPILE_TRIES = 4  # phase A runs on a rank whose compiler processes failed to start


def pin_compiler_env() -> None:
    """Keep the variables that the toolchain sets per compile present for good. native_backend._neuron_cc_flags sets
    NEURON_CC_FLAGS around every compile and REMOVES it afterwards when it was unset, while other threads start
    neuronx-cc with the live `environ`. execve counts the environment and then copies it from the end: a removal in
    between makes the last entry NULL, and posix_spawn returns EFAULT ("Bad address"; ergo-agentx-uc-c1 j1, -c32 j2).
    With a value to restore the toolchain overwrites the entry instead, which is safe. "" means no flags, as unset."""
    os.environ.setdefault("NEURON_CC_FLAGS", "")
    os.environ.setdefault("NEURON_LIBTORCH_NATIVE_PRECOMPILE", "0")


def _forget_compiles() -> None:
    """Drop this process's traced regions and compile results: a failed compile otherwise stays failed for its key.
    Finished NEFFs are in the shared cache on disk, so the next trace compiles only what is missing."""
    import torch
    from libtorch_neuronx_lite._compiler import _C

    torch._dynamo.reset()
    _C._clear_compilation_memory_cache()


def _precompile(run, log=print) -> tuple:
    """run() -> (scope on, per-case errors) once, and again when a compiler process could not be started: rank-local (no
    collective runs in phase A; the other ranks wait at the barrier after it). Any other error is raised at once, and so
    is this one after PRECOMPILE_TRIES. -> (on, errors, retries)."""
    import logging

    for k in range(PRECOMPILE_TRIES):
        try:
            on, errs = run()
            hit = next((e["error"] for e in errs if SPAWN_FAILED in e["error"]), None)
            if hit is None:
                return on, errs, k
            if k + 1 == PRECOMPILE_TRIES:
                raise RuntimeError(hit)
        except RuntimeError as e:
            if SPAWN_FAILED not in str(e) or k + 1 == PRECOMPILE_TRIES:
                raise
            hit = str(e)
        msg = f"warm-up: a compiler process did not start ({hit[:200]}); compiling this rank's share again, retry {k + 1}"
        log(msg)
        logging.getLogger("ergo.service").warning(msg)
        _forget_compiles()


@contextlib.contextmanager
def _precompile_scope(enabled: bool):
    if not enabled:
        yield False
        return
    pin_compiler_env()
    try:
        from libtorch_neuronx_lite.compile.native_backend import native_precompile
    except ImportError:
        yield False
        return
    with native_precompile():
        yield True


# ------------------------------------------------------------------------------------------------ driver
def reset_kv(ops) -> str:
    """Zero the KV the warm-up batches wrote. NeuronOps.reset's in-place zero_() fails on Neuron lite tensors
    ("Can't call ReserveSpace on shared storage", j120), so fall back to copying zeros in."""
    import torch

    if not hasattr(ops, "reset"):
        return "none"
    try:
        ops.reset()
        return "ops.reset"
    except RuntimeError:
        for pair in getattr(ops, "pools", {}).values():
            for t in (pair if isinstance(pair, (tuple, list)) else [pair]):
                if isinstance(t, torch.Tensor):
                    t.copy_(torch.zeros(t.shape, dtype=t.dtype).to(t.device))
        for a in ("host", "times"):
            if isinstance(getattr(ops, a, None), dict):
                getattr(ops, a).clear()
        return "copy_zeros"


def _probe_cases(cases: list[dict]) -> list[dict]:
    """The headroom probe's cases built at the plan's longest context: an SP step of the plan's largest prefill chunk,
    a plain prefill chunk, decode at the plan's most rows, and the dspark case with the most rows (its plain shape).
    The warm-up already compiled every region these run (shape parts), so they add no NEFFs."""
    pre = [c for c in cases if c.get("kind") in ("prefill", "sp_prefill")]
    dec = [c for c in cases if c.get("kind") == "decode"]
    out = []
    if pre:
        n = max(int(c["n"]) for c in pre)
        cx = max(int(c["ctx"]) for c in pre)
        if any(c.get("kind") == "sp_prefill" for c in pre):
            out.append(case("sp_prefill", 1, n, cx))
        out.append(case("prefill", 1, n, cx))
        if dec:
            out.append(case("decode", max(int(c["B"]) for c in dec), 1, cx))
    elif dec:
        out.append(max(dec, key=lambda c: (int(c["B"]), int(c["ctx"]))))
    spec = [c for c in cases if c.get("kind", "").startswith("spec")]
    if spec:
        def size(c):
            q = c.get("plain") or c
            return (int(q.get("B", 1) or 1) * int(q.get("n", 1) or 1), int(c.get("ctx", 0) or 0))
        out.append(max(spec, key=size))
    return out


WARM_TRANSITIONS = os.environ.get("ERGO_WARMUP_TRANSITIONS", "0") == "1"
TRANSITION_BEFORE, TRANSITION_AFTER = 3, 2


def chunk_pattern(sm, end: int, flat_pages: int) -> tuple:
    """`(rep_chunks, split_chunks)` per group of an SP step whose longest piece ends at `end`."""
    from . import cp_attn as CPA
    out = []
    for part in ("rep", "spl"):
        if part == "spl" and sm.sp <= 1:
            out.append(0)
            continue
        span = max(CPA._part_count(sm, end, g, u, part)[0] for g in range(sm.cp) for u in range(max(1, sm.sp)))
        C = min(CPA.pow2_at_least(max(span, 1), 4), flat_pages)
        out.append(-(-span // C) if span else 0)
    return tuple(out)


def transition_contexts(ops, prof_max_context: int, groups: int, chunk: int) -> list[int]:
    """SP-step end contexts where the CP chunk pattern (or cp_prefill_flat=2 activation) changes."""
    from . import cp_attn as CPA
    sm = getattr(ops, "smap", None)
    if sm is None:
        return []
    step = groups * chunk
    top = min(int(prof_max_context), kv_capacity(ops) or int(prof_max_context))
    sc = spcb_ctx(ops, groups, chunk, top)
    out, prev = [], None
    for end in range(step, top + 1, step):
        pat = chunk_pattern(sm, end, CPA.FLAT_PAGES) + ((end >= sc,) if sc else ())
        if prev is not None and pat != prev:
            out.append(end)
        prev = pat
    return out


def warm_transitions(engine, prof_max_context: int, groups: int, global_pages: int, local_pages: int, cp: int,
                     chunk: int = 1024, log=print) -> dict:
    """Run every reachable CP chunk-pattern transition before the headroom probe so the allocator reserve
    growth (~+0.7-0.9 GiB at C32, j751) happens at warm-up instead of mid-serving."""
    ops = getattr(engine, "ops", None)
    ends = transition_contexts(ops, prof_max_context, groups, chunk)
    t, n = time.perf_counter(), 0
    for i, b in enumerate(ends):
        for k in range(-TRANSITION_BEFORE, TRANSITION_AFTER):
            cx = b + k * groups * chunk
            if cx <= groups * chunk:
                continue
            _forward_case(engine, case("sp_prefill", 1, chunk, cx), 50_000 + 100 * i + k + TRANSITION_BEFORE, groups,
                          global_pages, local_pages, cp)
            n += 1
    out = dict(transitions=ends, steps=n, s=round(time.perf_counter() - t, 2))
    log(f"warmup transitions: {out}")
    return out


def headroom_probe(engine, cases: list[dict], groups: int, global_pages: int, local_pages: int, cp: int, log=print,
                   margin_gib: float | None = None) -> dict:
    """Warm-up headroom probe (fail-fast floor for over-full plans): with every graph loaded, hold a margin buffer
    (ERGO_WARMUP_HEADROOM_GIB, default 0.3 GiB; 0 = off) on device and re-run the largest-transient cases plus batched
    KV staging. Allocation failure fails warm-up loudly instead of OOMing mid-serving. Skipped on CPU engines."""
    import logging
    import sys

    import torch

    ops = engine.ops
    m = float(os.environ.get("ERGO_WARMUP_HEADROOM_GIB", "0.3")) if margin_gib is None else margin_gib
    if m <= 0 or str(getattr(ops, "dev", "cpu")) == "cpu":
        return dict(skipped=True)
    picks = _probe_cases(cases)

    def mem():
        try:
            from .bringup import hbm
            core = int(os.environ.get("NEURON_RT_VISIBLE_CORES", "0").split(",")[0].split("-")[0])
            h = hbm(core)
            return {k: round(v / 2**30, 3) for k, v in h.items() if k in ("tensors", "model_code", "dma_rings",
                                                                          "model_shared_scratchpad", "present")}
        except Exception:  # noqa: BLE001
            return {}

    before = mem()
    t = time.perf_counter()
    hold = None
    lab = "margin"
    try:
        hold = torch.zeros(int(m * 2**30) // 4, dtype=torch.float32, device=ops.dev)
        for j, c in enumerate(picks):
            lab = c["label"]
            _forward_case(engine, c, 40_000 + 2 * j, groups, global_pages, local_pages, cp)
        if hasattr(ops, "warm_kvops"):
            lab = "kv batch staging"
            ops.warm_kvops()
    except Exception as e:  # noqa: BLE001
        msg = (f"WARM-UP HEADROOM FAILED: {lab} does not fit with a {m} GiB margin held ({before}): {e!r}"[:900]
               + " - the config is over-full (lower global_pages / host staging), see warmup.headroom_probe")
        log(msg)
        print(msg, file=sys.stderr, flush=True)
        logging.getLogger("ergo.service").critical(msg)
        raise RuntimeError(msg) from e
    finally:
        del hold
    out = dict(margin_gib=m, cases=[c["label"] for c in picks], hbm_gib_before=before, hbm_gib_after=mem(),
               s=round(time.perf_counter() - t, 2))
    log(f"warmup headroom probe: ok with {m} GiB held: {out}")
    logging.getLogger("ergo.service").info("warm-up headroom probe ok (%s GiB margin held): %s", m, out)
    return out


def forget_traced_steps(ops) -> None:
    """Between phase A and phase B: the drafter starts empty on every rank. Phase A traced other cases on each rank, and
    a traced step tracks its requests like a real one. The drafter picks its regions from that state (dspark/switch.py:
    a tracked request's lone step first launches the ring broadcast), so without this the ranks load different NEFFs and
    wait for each other's communicators for ever (ergo-agentx-uc-c1 j13)."""
    d = getattr(ops, "dspark", None)
    if hasattr(d, "reset"):
        ops.ring_out = None  # (a traced launch's placeholder: nothing is queued on the rings)
        d.reset()


def run_warmup(engine, cases: list[dict], rank: int = 0, world: int = 1, groups: int = 1, global_pages: int = 64,
               local_pages: int = 64, precompile: bool = True, log=print, barrier=None, progress=None,
               max_context: int = 0, chunk: int = 1024) -> dict:
    """Phase A (precompile, rank-split) + phase B (lockstep load/run of every case). Returns the report dict."""
    import torch

    if "NEURON_PARALLEL_COMPILE_WORKERS" not in os.environ:  # the per-process compilation service's pool
        os.environ["NEURON_PARALLEL_COMPILE_WORKERS"] = str(max(2, (os.cpu_count() or 8) // max(1, world)))
    ops = engine.ops
    cp = getattr(ops, "ns", getattr(ops, "cp", 1))  # striped global pages: page j on stripe j % stripes
    probe = Probe(ops).install()
    rep = dict(rank=rank, world=world, cases=[c["label"] for c in cases], precompile=precompile)
    t0 = time.perf_counter()
    mine = cases[rank::world] if precompile else []
    errs = []

    def phase_a():
        errs = []
        with _precompile_scope(True) as on, torch.no_grad():
            for j, c in enumerate(mine):
                log(f"warmup A {c['label']}: start")
                tok = LABEL.set("A:" + c["label"])
                t = time.perf_counter()
                try:
                    _forward_case(engine, c, 10_000 + 2 * j, groups, global_pages, local_pages, cp)
                except Exception as e:  # noqa: BLE001 - a host-side read of a placeholder; the graphs are queued
                    errs.append(dict(case=c["label"], error=repr(e)[:300]))
                finally:
                    LABEL.reset(tok)
                log(f"warmup A {c['label']}: traced in {time.perf_counter() - t:.1f} s")
            log("warmup A: waiting for the compiler")
            t_wait = time.perf_counter()
        rep["phase_a_wait_s"] = round(time.perf_counter() - t_wait, 2)  # the scope exit waits for every compile
        return on, errs
    if mine:
        rep["precompile_scope"], errs, rep["precompile_retries"] = _precompile(phase_a, log)
    rep["phase_a_s"] = round(time.perf_counter() - t0, 2)
    rep["phase_a_errors"] = errs
    forget_traced_steps(ops)
    if barrier is not None:
        t = time.perf_counter()
        barrier()
        rep["barrier_s"] = round(time.perf_counter() - t, 2)
    t1 = time.perf_counter()
    per_case = []
    for j, c in enumerate(cases):
        log(f"warmup B {c['label']}: start ({j + 1} of {len(cases)})")
        tok = LABEL.set("B:" + c["label"])
        t = time.perf_counter()
        _forward_case(engine, c, 20_000 + 2 * j, groups, global_pages, local_pages, cp)
        dt = time.perf_counter() - t
        LABEL.reset(tok)
        t2 = time.perf_counter()
        _forward_case(engine, c, 30_000 + 2 * j, groups, global_pages, local_pages, cp)
        warm = time.perf_counter() - t2
        per_case.append(dict(case=c["label"], first_s=round(dt, 3), second_s=round(warm, 4)))
        log(f"warmup B {c['label']}: first {dt:.2f} s, then {warm * 1e3:.1f} ms")
        if progress:
            progress(j + 1, len(cases), c["label"])
    log("warmup B: ring broadcast, host tier, headroom")
    if hasattr(getattr(ops, "dspark", None), "warm_rings"):  # C1's ring broadcast (dspark/switch.py)
        ops.dspark.warm_rings()
    if hasattr(ops, "warm_kvops"):  # the host tier's staging slabs and programs stay: before the headroom probe, so that
        ops.warm_kvops()  # its margin sits on top of them
    if hasattr(ops, "warm_lsync"):  # the ring-sync KV op's region (SP prefill of prefix hits, dspark streaks)
        t3 = time.perf_counter()
        ops.warm_lsync()
        log(f"warmup B lsync: {time.perf_counter() - t3:.2f} s")
    rep["phase_b_s"] = round(time.perf_counter() - t1, 2)
    if WARM_TRANSITIONS and groups > 1 and cp > 1:
        rep["transitions"] = warm_transitions(engine, int(max_context or max((c["ctx"] for c in cases), default=0)),
                                              groups, global_pages, local_pages, cp, chunk=chunk, log=log)
    rep["headroom"] = headroom_probe(engine, cases, groups, global_pages, local_pages, cp, log=log)
    rep["total_s"] = round(time.perf_counter() - t0, 2)
    rep["per_case"] = per_case
    probe.uninstall()
    rep["graphs"] = probe.report()
    regs: dict = {}
    for r in probe.regions:
        k = (r["case"], r["region"])
        regs.setdefault(k, []).append(r["wall_s"])
    rep["region_first_call_s"] = [dict(case=k[0], region=k[1], first_s=round(v[0], 3), calls=len(v))
                                  for k, v in regs.items() if v[0] > 0.5]
    rep["kv_reset"] = reset_kv(ops)
    g = rep["graphs"]
    rep["summary"] = dict(graphs=len(g), cache_hits=sum(1 for x in g if x["cache_hit"]),
                          lower_s_sum=round(sum(x["lower_s"] for x in g), 1),
                          load_s_sum=round(sum(v for v in probe.loads.values()), 1), neffs_loaded=len(probe.loads),
                          slowest=sorted(({k: x[k] for k in ("case", "region", "lower_s", "cache_hit")} for x in g),
                                         key=lambda x: -x["lower_s"])[:8])
    return rep


# ------------------------------------------------------------------------------------------------ device driver
def _rank_main(rank: int, cores: list, port: int, args) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    t00 = time.time()
    log_f = open(os.path.join(args.out, f"warmup_rank{rank}.log"), "w")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(f"[{time.time() - t00:7.1f}s r{rank}] {msg}", flush=True, file=log_f)
        if rank == 0:
            print(f"[{time.time() - t00:7.1f}s r{rank}] {msg}", flush=True)

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401

    from . import bringup as BU
    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights

    def cpu_barrier():  # dist.barrier() asks the accelerator hooks (PrivateUse1), which Neuron lite lacks (j115)
        dist.all_reduce(torch.zeros(1))

    lay = BU._layout(len(cores))
    cfg, wsrc, winfo = rank_weights(args.weights, lay, rank, log=log)
    ops = NeuronOps(cfg, lay, rank, wsrc, args.global_pages, args.local_pages, make_coll(lay, rank),
                    torch.device("neuron:0"), log=log)
    if hasattr(wsrc, "release"):
        wsrc.release()
    eng = ErgoEngine(cfg, lay, ops, {0: ops}, groups=[0])
    log(f"engine up in {time.time() - t00:.1f} s ({winfo['kind']})")
    prof = BU._profile(args.global_pages - 1, args.local_pages - 1)
    from dataclasses import replace
    prof = replace(prof, prefill_chunk=args.prefill_chunk, max_decode_rows=args.max_decode_rows,
                   max_context=args.max_context)
    ints = lambda s: [int(x) for x in s.split(",")] if s else None  # noqa: E731
    cases, summ = plan(prof, ops, decode_buckets=ints(args.decode_buckets), chunks=ints(args.chunks), ctx=ints(args.ctx))
    log(f"plan: {json.dumps(summ)}")
    rounds = []
    for k in range(args.rounds):  # round 2+ = warm start of the same process? no: a fresh trace needs a new process
        rep = run_warmup(eng, cases, rank, len(cores), 1, args.global_pages, args.local_pages,
                         precompile=not args.serial and k == 0, log=log, barrier=cpu_barrier)
        rounds.append(rep)
    out = dict(plan=summ, weights=winfo, startup_s=round(time.time() - t00, 1), rounds=rounds)
    with open(os.path.join(args.out, f"warmup_rank{rank}.json"), "w") as f:
        json.dump(out, f, indent=1)
    log(f"warmup done: {json.dumps(rounds[0]['summary'])[:1500]}")
    cpu_barrier()


def device(args) -> int:
    import multiprocessing as mp

    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if "-" in vis:
        a, b = vis.split("-")
        cores = list(range(int(a), int(b) + 1))
    else:
        cores = [int(c) for c in vis.split(",") if c.strip()]
    cores = cores[:args.world]
    assert len(cores) == args.world, (vis, args.world)
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank_main, args=(r, cores, port, args)) for r in range(len(cores))]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode != 0:
                    for q in procs:
                        q.terminate()
    return rc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["device", "plan"])
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--weights", default="synth:4:0")
    ap.add_argument("--global-pages", type=int, default=160)
    ap.add_argument("--local-pages", type=int, default=64)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--max-decode-rows", type=int, default=8)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--decode-buckets", default="")
    ap.add_argument("--chunks", default="")
    ap.add_argument("--ctx", default="")
    ap.add_argument("--serial", action="store_true", help="no precompile phase: per-graph synchronous compile times")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/warmup"))
    args = ap.parse_args(argv)
    if args.mode == "plan":
        from dataclasses import replace

        from . import bringup as BU
        prof = replace(BU._profile(args.global_pages - 1, args.local_pages - 1), prefill_chunk=args.prefill_chunk,
                       max_decode_rows=args.max_decode_rows, max_context=args.max_context)
        ints = lambda s: [int(x) for x in s.split(",")] if s else None  # noqa: E731
        cases, summ = plan(prof, None, decode_buckets=ints(args.decode_buckets), chunks=ints(args.chunks),
                           ctx=ints(args.ctx))
        print(json.dumps(summ))
        for c in cases:
            print(c["label"], c["key"], ("dups " + ",".join(c["dups"])) if c["dups"] else "")
        sys.exit(0)
    sys.exit(device(args))


if __name__ == "__main__":
    main()
