"""glm-agentx-uc-c64 plan 1: the start-up self-test of the CP decode site at 2 verify rows per request (MTP k 1,
level 4: `dsa_cp_site_r2n2_nki`) and the rule that no one-program site serves without a case.

- `cp_site_n2_cases`: one case per served (rows, bucket) shape (the kernel's schedule depends on both). Level 4 against
  level 2 at 2 rows per request in compiled graphs with the real TP collectives: cp_decode's o bit for bit and finite.
  Level 3 cannot run 2 rows, so level 2 is the reference; it is itself checked against the unfused site by
  `cp_decode_fuse_case_run`'s n 2 cases.
- `cp_combine_n2_cases`: the NKI combine against the XLA ops at 2 rows per request (o and o_lat bit for bit).
- `check_site_coverage`: `device_cases` raises (exit code "selftest setup", before any case runs) when a shape the
  engine serves with a one-program site (level >= 3) has no case in the list it built.
- `reference_by_row`: the unfused regions of the n 2 cases at Pl 4096 (the level-0 combine cases, both arms) and 8192
  (`cp_decode_fuse_case_run`) read their scores one row at a time; as written, neuronx-cc refuses them ([NCC_ISCH907]).

`install` (one line at the end of selftest.py, as selftest_pd's) puts these behind `device_cases`,
`cp_r2_combine_cases` and `cp_decode_fuse_case_run`; an engine at 4 rows per request gets exactly the cases it had."""

from __future__ import annotations

NREQ = 2  # verify rows per request at MTP k 1
KINDS = ("deep", "ties", "equal")
COMBINE_KINDS = KINDS + ("short",)
TEST = "dsa_arena"  # (the group, exit codes and watchdog of the other CP site cases)
SEED = 38000


def _shapes(ecfg):
    """(dsa, cp, {bucket: this rank's pools}) of the engine config's verify buckets."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    return dsa, cp, {C: dsa.cp_local_pages(C, cp) * dsa.PK_PAGE for C in sorted(set(ecfg.spec_buckets))}


def _fused(ecfg) -> tuple:
    return tuple(getattr(ecfg, "dsa_cp_fuse_rows", ()) or ()) if int(getattr(ecfg, "dsa_cp_fuse", 0) or 0) >= 2 else ()


def cp_site_n2_cases(ecfg) -> tuple[tuple[int, int], ...]:
    """((rows B, context bucket C), ...): every shape a level-4 engine at MTP k 1 serves with the 2-row site; none
    otherwise."""
    dsa, cp, pl = _shapes(ecfg)
    level = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0)
    if cp <= 1 or int(ecfg.spec_n) != NREQ:
        return ()
    return tuple((B, C) for B in _fused(ecfg) for C in pl
                 if dsa._qk_ok(B, NREQ, pl[C]) and dsa._site_n2_ok(level, B, NREQ, pl[C]))


def cp_site_n2_case_name(B: int, C: int) -> str:
    return f"dsa_cp_site_n2_b{B}_{C}"


def case_inputs(S, cp: int, Hl: int, rank: int, seed: int, C: int, B: int, kind: str):
    """`selftest.cp_decode_fuse_case_inputs` at 2 rows per request (every request its own extent of this rank's random
    arena) with kind's edits, the same on every rank but for its arena: "deep" as is; "ties" key runs shared by every
    rank (exact ties straddle every row's 512th score); "equal" zero queries for every other request (a 4-row group of
    the kernel then holds an all-tied request beside a live one); "short" request j at `CP_COMBINE_SHORT[j]` (few or no
    live keys on most ranks) -> (q, q_idx, wts, lat, pk, base_r, start)."""
    import torch

    q, q_idx, wts, lat, pk, base_r, starts = S.cp_decode_fuse_case_inputs(cp, Hl, rank, seed, C, B, NREQ)
    start = starts[0]
    if kind == "ties":
        kv = torch.randn(pk.shape[1], generator=torch.Generator().manual_seed(seed + 7)).to(pk.dtype)
        for r0 in range(0, pk.shape[0], 1024):
            pk[r0:r0 + 700] = kv
        q_idx = (q_idx.float() * 0.25 + kv.float().view(1, 1, -1)).to(q_idx.dtype)
    elif kind == "equal":
        for j in range(0, B // NREQ, 2):
            q_idx[NREQ * j:NREQ * (j + 1)] = 0
    elif kind == "short":
        short = S.CP_COMBINE_SHORT
        start = [short[(b // NREQ) % len(short)] + b % NREQ for b in range(B)]
    else:
        assert kind == "deep", kind
    return q, q_idx, wts, lat, pk, base_r, torch.tensor(start, dtype=torch.int32)


def _region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, fuse, combine):
    """`dsa.cp_decode` at 2 rows per request, site level `fuse`, combine "xla" | "nki" -> (o, o_lat)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, NREQ, ag, rs, cp, fuse=fuse, combine=combine,
                         ret_lat=True)


def _run_pair(S, what: str, regions: dict, kinds, o_lat: bool, cp, rank, w, dev, log, C, B) -> float:
    """Both regions on every kind's inputs: 0.0 when o (and o_lat, if asked) agree bit for bit and are finite, else inf.
    Every kind runs on every rank before the verdict (the regions hold collectives)."""
    import torch

    res = {}
    for kind in kinds:
        ins = case_inputs(S, cp, w["w_uk"].shape[0], rank, SEED, C, B, kind)
        args = [t.to(dev) for t in ins[:3]] + [w] + [t.to(dev) for t in ins[3:]]
        (o_a, l_a), (o_b, l_b) = (tuple(t.cpu() for t in f(*args)) for f in regions.values())
        r = dict(o=bool(S.bits_equal(o_a, o_b)), finite=bool(torch.isfinite(o_b.float()).all()))
        if o_lat:
            r["o_lat"] = bool(S.bits_equal(l_a, l_b))
        res[kind] = r
    log(f"selftest {what} ({' vs '.join(map(str, regions))}, B {B} n {NREQ}, C {C}, rank {rank}; bitwise): {res}")
    return 0.0 if res and all(v for r in res.values() for v in r.values()) else float("inf")


def cp_site_n2_case_run(S, cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int) -> float:
    """The 2-row level-4 site against level 2 at (B, C) (module docstring). Every rank of the TP group runs it."""
    import functools

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    lv = {k: dsa._fuse_level(k, dsa.cp_select_uses_kernel(B, Pl, cp), B, NREQ, Pl) for k in (2, 4)}
    if lv != {2: 2, 4: 4}:
        log(f"selftest {cp_site_n2_case_name(B, C)} SETUP: B {B} n {NREQ} at Pl {Pl} runs levels {lv} (CP_FUSE_ROWS "
            f"{sorted(dsa.CP_FUSE_ROWS)}, rank {rank})")
        return float("inf")
    fns = {f"level {k}": compile_fn(functools.partial(_region, C=C, cp=cp, ag=ag, rs=rs, fuse=k, combine="xla"))
           for k in (2, 4)}
    return _run_pair(S, cp_site_n2_case_name(B, C), fns, KINDS, False, cp, rank, w, dev, log, C, B)


def cp_combine_n2_cases(ecfg) -> tuple[tuple[int, int, int], ...]:
    """`selftest.cp_combine_cases` at 2 rows per request: ((rows B, site level 0 | 4, bucket C), ...), each form at the
    smallest bucket that serves the program. A form no bucket serves has no case: its region may not have passed the
    compile gate, and a case that cannot compile stops the start. (The program sees rows and row
    pieces, not requests.)"""
    dsa, cp, pl = _shapes(ecfg)
    served = {(int(B), int(C)) for B, C in (getattr(ecfg, "dsa_cp_combine_buckets", ()) or ())}
    if getattr(ecfg, "dsa_cp_combine", "xla") != "nki" or not served or cp <= 1 or int(ecfg.spec_n) != NREQ:
        return ()
    site, out = set(cp_site_n2_cases(ecfg)), []
    for B in ecfg.spec_rows:
        for level, cs in ((0, [C for C in pl if not (B in _fused(ecfg) and dsa._qk_ok(B, NREQ, pl[C]))]),
                          (4, [C for C in pl if (B, C) in site])):
            out += [(B, level, C) for C in cs if (B, C) in served][:1]
    return tuple(out)


def cp_combine_n2_case_name(B: int, level: int) -> str:
    return f"dsa_cp_combine_n2_b{B}_l{level}"


def cp_combine_n2_case_run(S, cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int, level: int) -> float:
    """The NKI combine against the XLA ops at 2 rows per request on site level `level`'s partials (o and o_lat). At
    level 0 both arms read their scores by row (`reference_by_row`); the partials keep their values."""
    import functools

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    eff = dsa._fuse_level(level, dsa.cp_select_uses_kernel(B, Pl, cp), B, NREQ, Pl)
    pieces = 1 if level >= 3 else -(-B // dsa.CP_DECODE_ROWS)
    if eff != level or not dsa.cp_combine_nki_ok(B, w["w_uk"].shape[0], cp, pieces):
        log(f"selftest {cp_combine_n2_case_name(B, level)} SETUP: B {B} n {NREQ} at Pl {Pl} runs level {eff}, not "
            f"{level}, or the NKI combine does not fit ({pieces} pieces, rank {rank})")
        return float("inf")
    comp = reference_by_row(compile_fn)
    fns = {impl: comp(functools.partial(_region, C=C, cp=cp, ag=ag, rs=rs, fuse=level, combine=impl))
           for impl in ("xla", "nki")}
    return _run_pair(S, cp_combine_n2_case_name(B, level), fns, COMBINE_KINDS, True, cp, rank, w, dev, log, C, B)


REF_BY_ROW_POOLS = (4096, 8192)  # the local pool counts whose unfused self-test region at 2 rows fails to compile


def reference_by_row(compile_fn):
    """compile_fn for the n 2 cases of `cp_decode_fuse_case_run` and `cp_combine_n2_case_run`: their unfused regions
    (fuse 0) run with `dsa.arena_scores` in the 1-row form at Pl 4096 and 8192 (each row reads its request's keys at
    its own base; the same expression per row, so the reference is no weaker), every other region as it is. The swap is
    in place around each call of that region, and so around its trace, and nowhere else: no served graph sees it.
    k1_ladder's j5 passed the n 2 fused-site cases on device with this form; j19 failed to compile the level-0 combine
    cases without it. (The served level-0 blocks at Pl 4096 compile as they are: they write the pooled keys in the same
    graph.)"""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    served = dsa.arena_scores

    def by_row(q_idx, wts, pk, base, P, n=1):
        return served(q_idx, wts, pk, base, P, 1 if n == NREQ and P in REF_BY_ROW_POOLS else n)

    def compile_ref(region):
        f = compile_fn(region)
        if region.keywords["fuse"] != 0:
            return f

        def call(*args):
            prev, dsa.arena_scores = dsa.arena_scores, by_row
            try:
                return f(*args)
            finally:
                dsa.arena_scores = prev

        return call

    return compile_ref


def served_sites(ecfg) -> tuple[tuple[int, int, int], ...]:
    """((rows B, rows per request n, bucket C), ...): the verify shapes whose CP sites the engine runs as one program,
    from the state the traced regions read (`dsa._fuse_level`: CP_FUSE, CP_FUSE_ROWS), not the case lists' rules."""
    if not getattr(ecfg, "dp_spec", False) or int(getattr(ecfg, "arena_cp", 1) or 1) <= 1:
        return ()
    dsa, cp, pl = _shapes(ecfg)
    n = int(ecfg.spec_n)
    return tuple((B, n, C) for B in ecfg.spec_rows for C in pl
                 if dsa._fuse_level(None, dsa.cp_select_uses_kernel(B, pl[C], cp), B, n, pl[C]) >= 3)


def check_site_coverage(S, ecfg, names) -> None:
    """Raise unless every served one-program site shape has a self-test case in `names`: at 2 rows per request the
    bitwise case of that very shape; at 4 the fused-site case of the shape (`cp_decode_fuse_cases`: one per shape)."""
    names = set(names)
    missing = [(B, n, C) for B, n, C in served_sites(ecfg)
               if (cp_site_n2_case_name(B, C) if n == NREQ else S.cp_decode_fuse_case_name(B, C, n)) not in names]
    if missing:
        raise RuntimeError(f"served CP decode sites without a self-test case (rows, rows per request, C): {missing}")


def install(g: dict) -> None:
    """Put the cases and the rule into the selftest module's globals `g` (once, at the end of selftest.py)."""
    if g.get("K1_INSTALLED"):
        return
    import functools
    import sys

    orig = {k: g[k] for k in ("cp_r2_combine_cases", "device_cases", "cp_decode_fuse_case_run")}

    @functools.wraps(orig["cp_r2_combine_cases"])
    def cp_r2_combine_cases(eng, cpw, wd_attn, compile_fn, dev, log, E):
        if int(getattr(eng.ecfg, "spec_n", 0) or 0) != NREQ:
            return orig["cp_r2_combine_cases"](eng, cpw, wd_attn, compile_fn, dev, log, E)
        S = sys.modules[g["__name__"]]  # (the 4-row cases' inputs and levels do not exist at 2 rows per request)
        env = (S, cpw, eng.tp_rank, wd_attn, compile_fn, dev, log, E._tp_gather, E._tp_rs)
        return [S.Case(cp_site_n2_case_name(B, C), TEST, lambda B=B, C=C: cp_site_n2_case_run(*env, C, B))
                for B, C in cp_site_n2_cases(eng.ecfg)] + [
            S.Case(cp_combine_n2_case_name(B, lv), TEST, lambda B=B, lv=lv, C=C: cp_combine_n2_case_run(*env, C, B, lv))
            for B, lv, C in cp_combine_n2_cases(eng.ecfg)]

    @functools.wraps(orig["device_cases"])
    def device_cases(eng, rank, world, log, compile_fn=None):
        cases = orig["device_cases"](eng, rank, world, log, compile_fn)
        check_site_coverage(sys.modules[g["__name__"]], eng.ecfg, [c.name for c in cases])
        return cases

    @functools.wraps(orig["cp_decode_fuse_case_run"])
    def cp_decode_fuse_case_run(cp, rank, w, compile_fn, *args, **kw):
        if kw.get("n", 4) == NREQ:
            compile_fn = reference_by_row(compile_fn)
        return orig["cp_decode_fuse_case_run"](cp, rank, w, compile_fn, *args, **kw)

    g.update(cp_decode_fuse_case_run=cp_decode_fuse_case_run, cp_r2_combine_cases=cp_r2_combine_cases,
             device_cases=device_cases, K1_INSTALLED=True)
