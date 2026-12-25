"""glm-agentx-uc-c64 plan 11: the startup self-test of the CP-striped SCAN prefill, in group dsa_arena (its timeout and
exit code), on a profile that asks for it (Profile.scan_cp_selftest: C64's prefill pool). The contexts below
dsa.PREFILL_UNION_MIN_C (the 32,768 bucket) take the superblock scan, not the union form: `dsa.arena_forward` on the
striped arena with the engine's TP row split, the fused NKI front (`prefill_front_long`, pool-packed), the TP all-gather
of its mask and `dsa_prefill_attn_arena`. dsa_arena_prefill_c32768 runs that kernel on a replicated arena without the
split, and dsa_union_t / dsa_union_seg start at the union buckets, so no case ran the served route.

dsa_arena_prefill_cp_t<T>_c<C>, as plan 30's strict union cases (`selftest.UNION_STRICT_TESTS`): the served region, and
on fresh copies of the same inputs the front alone (`_scan_front_region`, with the front's scores), checked by
`selftest.union_strict_check` against the CPU fp32 reference. A near tie is no failure there: the selection must be the
exact top-512 of the device's OWN scores, those scores are held to fp32 by their relative error, and y's reference
attends the device's selection. value max(y rel, 2 x scores rel, latent rel) <= TOL; inf on a non-exact selection, a
non-finite row, or a y or selection that differs between the DP groups.

`install` (called once at the end of selftest.py) adds the cases without moving a line of selftest.py: its regions'
source lines are part of their compile-cache keys."""

from __future__ import annotations

import functools
import time


def scan_cp_cases(ecfg, tp: int) -> dict:
    """{case name: (T, C)}: for every prefill chunk T >= 1024 warmed on this engine that the TP row split takes, the
    largest bucket it is warmed at that the scan with the fused front serves; none without a CP-striped arena at tp."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    from . import settings as S

    if not getattr(ecfg, "arena_tokens", 0) or tp <= 1 or int(getattr(ecfg, "arena_cp", 1) or 1) != tp:
        return {}
    best = {}
    for kind, T, C, *_ in S.warm_shapes(ecfg):
        if (kind == "prefill" and T >= 1024 and dsa.split_ok(T, tp) and not dsa.union_t_on(C)
                and dsa.PREFILL_FRONT_LONG_MIN_C <= C <= dsa.CP_SEG_FROM_TOKENS and C > best.get(T, 0)):
            best[T] = C
    return {f"dsa_arena_prefill_cp_t{T}_c{C}": (T, C) for T, C in sorted(best.items(), reverse=True)}


def _scan_front_region(x, w, lat, pk, rik, rig, slots, base, start, n_valid, own_rows, C, ag, own_idx=(0,), end=None):
    """`dsa.arena_forward`'s flat CP prefill up to the TP all-gather of the pool-packed mask, by the same calls in the
    same order (the pooled keys gathered alone: the latents feed only the attention) -> (the mask as gathered
    [T, C / 32] bf16, the own rows' scores at own_idx [len(own_idx), C / 4] fp32). end: not read (no union)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    _, T, D = x.shape
    P, nr, cp = C // dsa.KPOOL, own_rows.shape[0], dsa.ARENA_CP
    _, latent, q_idx, k_i, g_i, wts = dsa.project(x.reshape(T, D), w, own_rows)
    dsa.arena_writes_cp(lat, pk, rik, rig, slots, base, start, n_valid, latent.view(1, T, dsa.KV_LORA),
                        k_i.view(1, T, dsa.IDX_DIM), g_i.view(1, T, dsa.IDX_DIM), w["idx_ape"], cp)
    pk_ctx = dsa.cp_gather_pk(pk, base, C, ag, cp)
    pos = start[:, None] + torch.arange(T, device=x.device, dtype=torch.int32)[None, :]
    wv = wts.view(T, dsa.IDX_HEADS).index_select(0, own_rows)
    sel, sc = dsa.prefill_front_long(q_idx.view(nr, dsa.IDX_HEADS, dsa.IDX_DIM), wv, pk_ctx, torch.zeros_like(base),
                                     pos.index_select(1, own_rows).view(nr), P, True)
    return ag(sel).view(T, P // 8), sc.reshape(nr, -1)[list(own_idx)]


def scan_cp_case_run(ST, T: int, C: int, cp: int, rank: int, own: list, w, w_cpu, compile_fn, dev, log, ag, rs, gather,
                     total, seed: int = 38000) -> float:
    """One case on this TP rank (every rank of the replica runs it: collectives); ST: the selftest module; own: the
    engine's own rows of the chunk (`Engine._own_rows(T, C)`); w / w_cpu: the rank's DSA shard on device and on the
    CPU; gather / total: `selftest.t512_union_cpu_colls` -> its value (<= TOL passes)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    name = f"dsa_arena_prefill_cp_t{T}_c{C}"
    if (dsa.union_t_on(C) or C > dsa.CP_SEG_FROM_TOKENS or not dsa.split_ok(T, cp) or len(own) != T // cp
            or not dsa.front_long_ok(len(own), C) or dsa.ARENA_CP != cp):
        log(f"selftest {name} SETUP: this engine does not serve T {T} x C {C} on the striped scan with the fused front "
            f"(own rows {len(own)}, front {dsa.front_long_ok(len(own), C)}, ARENA_CP {dsa.ARENA_CP}, rank {rank})")
        return float("inf")
    rows, oi = ST.union_t_case_rows(T, own)
    inputs = ST.t512_union_case_inputs(C, cp, rank, seed + C + T, n_valid=T - ST.UNION_T_PAD, T=T)
    reg = functools.partial(ST._t512_union_region, C=C, ag=ag, rs=rs)
    front = functools.partial(_scan_front_region, C=C, ag=ag, own_idx=oi)
    t0 = time.monotonic()
    y, post = ST.t512_union_run_layout(compile_fn(reg), w, inputs, own, dev)
    t1 = time.monotonic()
    (sel, sc), post_f = ST.t512_union_run_layout(compile_fn(front), w, inputs, own, dev)
    t2 = time.monotonic()
    # the check reads a row-packed mask in gather order: the same bits, repacked on the host
    sel_t = dsa.pack_rows_t(dsa.unpack_pools(sel))
    return ST.union_strict_check(name, inputs, w_cpu, y, post, (sel_t, sc), post_f, own, oi, rows, C, cp, rank, gather,
                                 total, log, times=dict(served=t1 - t0, front_only=t2 - t1))


def install(g: dict) -> None:
    """Extend `device_cases` in the selftest module's globals `g`: the cases follow group dsa_arena's own."""
    if g.get("SCAN_CP_INSTALLED"):
        return
    orig = g["device_cases"]

    def device_cases(eng, rank: int, world: int, log, compile_fn=None):
        import sys

        from . import settings as S

        cases = orig(eng, rank, world, log, compile_fn)
        todo = scan_cp_cases(eng.ecfg, eng.ecfg.tp) if S.profile().scan_cp_selftest else {}
        from merlin.serving.glm5_flash.neuron.engine import engine as E

        if not todo or E._GROUPS.get("tp") is None:
            return cases
        from merlin.serving.glm5_flash.neuron import runtime as rt
        from merlin.serving.glm5_flash.neuron.ops import dsa
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        ST, cp = sys.modules[g["__name__"]], eng.ecfg.tp
        w = eng.w[ST.LAYER]["attn"]
        w_cpu = dsa.shard_dsa(Checkpoint(eng.cfg.model_dir), ST.LAYER, eng.tp_rank, cp)
        colls = ST.t512_union_cpu_colls(E._GROUPS["tp"], cp)
        at = max(i for i, c in enumerate(cases) if c.test == "dsa_arena") + 1
        cases[at:at] = [g["Case"](name, "dsa_arena", lambda T=T, C=C: scan_cp_case_run(
            ST, T, C, cp, eng.tp_rank, eng._own_rows(T, C).cpu().tolist(), w, w_cpu, compile_fn or rt.compile, eng.dev,
            log, E._tp_gather, E._tp_rs, *colls)) for name, (T, C) in todo.items()]
        return cases

    device_cases.__doc__ = orig.__doc__
    g.update(device_cases=device_cases, SCAN_CP_INSTALLED=True)
