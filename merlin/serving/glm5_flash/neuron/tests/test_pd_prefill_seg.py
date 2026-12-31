"""glm-agentx-uc-c32 plan 10: the startup case dsa_union_seg (`selftest.union_seg_case_run`: the served 2048-row chunk
on the SEGMENTED CP prefill, fused front vs torch front) on 8 emulated ranks (threads with barrier collectives, the
CP-8 striped arena, the TP row split nr = T / 8) at C 32768 with the segmented path forced (CP_SEG_FROM_TOKENS
16384, one-stripe segments: 2 segments), the union form on through the reference union kernel's fp32 semantics and
the fused front replaced by a recording torch equivalent.

- The case runs the engine's route three times: the fused front with rows_t (debug), the same served (no debug), and
  the torch front (dsa.PREFILL_FRONT_LONG False for that instantiation only: no fused-front call), each through
  `arena_union_prep_t_seg` once; every rank passes TOL, the two fronts' selections agree on the checked own rows,
  the served y is bitwise the debug run's, and the flag is restored.
- A fused front that swaps one selected pool of rank 3's first own row for an unselected one fails rank 3 (inf) and
  only rank 3 (the others' rows are right; their y follows the gathered mask they were given); at T 1024 (nr 128).
  Both with the debug sub-runs (`debug=True`: Profile.union_debug's form).
- Strict (plan 30: Profile.union_debug off, every profile): the fused front's served run, then the front-only run (the
  front alone: no prep, no union attention); every rank within TOL, and the strict check's log (the own rows' masks
  the exact top-512 of their own scores, finite, the post-write caches of the two runs bitwise equal, the ranks'
  digests, gathered over the threads in place of the replica's gloo world, agreeing at every TP position of the 1 DP
  group). The faulty front fails rank 3 (its first own row's mask is not the top-512 of its scores) and only rank 3,
  as in the debug route.
The threads share dsa's module flag (a device rank is its own process): the case reads it before its first collective,
so every rank restores the served value."""

from __future__ import annotations

import threading

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import (W, _Coll, _run_ranks, _union_t_ref_kernel,  # noqa: F401
                                                                _weights, overrides)


@pytest.mark.parametrize("fault,T,debug", [(None, 2048, True), ("front", 1024, True), (None, 2048, False),
                                           ("front", 1024, False)])
def test_union_seg_case_route_and_verdict(overrides, monkeypatch, fault, T, debug):  # noqa: F811 (imported fixture)
    from merlin.serving.glm5_flash.service import selftest

    C = 32768
    nr = T // W
    monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", C // 2)
    monkeypatch.setattr(dsa, "CP_SEG_TOKENS", dsa.stripe(W))
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", _union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    assert dsa.PREFILL_FRONT_LONG and dsa.front_long_t_ok(nr, C) and dsa.union_t_on(C) and C > dsa.CP_SEG_FROM_TOKENS
    assert dsa.split_ok(T, W) and not dsa.block_dup_ok(T, W) and C // dsa.ARENA_PAGE // dsa.cp_seg_pages(W) == 2
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)  # (the served value; the case restores it)
    rec = [[] for _ in range(W)]
    tl = threading.local()

    def front(q_rows, w_rows, pk, base, pos_rows, P, debug=False, rows_t=False):
        n = q_rows.shape[0]
        rec[tl.r].append(("front", n, bool(rows_t)))
        sc = dsa.arena_scores(q_rows.view(n, dsa.IDX_HEADS, dsa.IDX_DIM), w_rows, pk, base.expand(n), P, n)
        sel = dsa.select_pools(sc.view(1, n, P), pos_rows.view(1, n), tie="lift").view(n, P)
        if fault == "front" and tl.r == 3:
            nvis = int(pos_rows.view(-1)[0] + 1) // dsa.KPOOL
            s0 = torch.where(sel[0, :nvis], sc[0, :nvis], torch.full_like(sc[0, :nvis], float("inf")))
            lo = int(torch.argmin(torch.where(sel[0, :nvis], torch.full_like(s0, float("inf")), sc[0, :nvis])))
            top = int(torch.argmax(torch.where(sel[0, :nvis], sc[0, :nvis], torch.full_like(s0, -float("inf")))))
            sel = sel.clone()
            sel[0, top], sel[0, lo] = False, True
        return (dsa.pack_rows_t(sel) if rows_t else dsa.pack_pools(sel)), (sc.view(n, P) if debug else None)

    monkeypatch.setattr(dsa, "prefill_front_long", front)
    real_prep = dsa.arena_union_prep_t_seg
    monkeypatch.setattr(dsa, "arena_union_prep_t_seg",
                        lambda *a, **k: rec[tl.r].append(("prep_t_seg",)) or real_prep(*a, **k))
    coll, cpu = _Coll(W), _Coll(W)
    logs = [[] for _ in range(W)]
    if not debug:  # plan 30: the strict check gathers every rank's digest (the replica's gloo world on device)
        box, bar = [None] * W, threading.Barrier(W)

        def world_gather(v):
            box[tl.r] = v
            bar.wait()
            out = list(box)
            bar.wait()
            return out

        monkeypatch.setattr(selftest, "_world_gather", world_gather)

    def one(r):
        tl.r = r
        w = _weights(64 // W, r)
        gather = lambda t: list(cpu.ag(r)(t.unsqueeze(0)).unbind(0))  # noqa: E731
        total = lambda t: cpu.ag(r)(t.unsqueeze(0)).sum(0)  # noqa: E731
        return selftest.union_seg_case_run(T, C, W, r, dsa.split_rows(T, W, r), w, w, lambda f: f,
                                           torch.device("cpu"), logs[r].append, coll.ag(r), coll.rs(r), gather, total,
                                           debug=debug)

    errs = _run_ranks(one)
    print(errs, *logs[3], sep="\n")
    assert dsa.PREFILL_FRONT_LONG  # restored after the torch front's instantiation
    if not debug:  # plan 30 (Profile.union_debug off, every profile): the served run, then the front-only run's front
        assert all(rec[r] == [("front", nr, True), ("prep_t_seg",), ("front", nr, True)] for r in range(W)), rec
        if fault is None:
            assert all(e <= selftest.TOL for e in errs), (errs, logs[0])
            for lg in logs:
                assert any("strict, the front-only run's selection" in ln and "selection exact on its own scores "
                           "True, finite True" in ln and "post-write caches bitwise the served run's True" in ln and
                           "across 1 DP groups at every TP position True" in ln for ln in lg), lg
        else:
            assert errs[3] == float("inf") and all(e <= selftest.TOL for r, e in enumerate(errs) if r != 3), errs
            assert any("strict, the front-only run's selection" in ln and "selection exact on its own scores False"
                       in ln for ln in logs[3]), logs[3]
            assert any("FAIL rank 3" in ln for ln in logs[3]), logs[3]
        return
    for r in range(W):  # fused debug, fused served, torch front: one segmented prep each, the fused front twice
        assert rec[r] == [("front", nr, True), ("prep_t_seg",)] * 2 + [("prep_t_seg",)], (r, rec[r])
    if fault is None:
        assert all(e <= selftest.TOL for e in errs), (errs, logs[0])
        for lg in logs:
            assert any("bitwise the debug run's y True" in ln for ln in lg), lg
            assert any("fused vs torch front: selections on 5 own rows equal 5, near ties 0, mismatches 0" in ln
                       for ln in lg), lg
            assert sum("selection exact on its own scores True, finite True" in ln for ln in lg) == 2, lg
    else:
        assert errs[3] == float("inf") and all(e <= selftest.TOL for r, e in enumerate(errs) if r != 3), errs
        assert any("FAIL rank 3" in ln and "'mismatch': 1" in ln for ln in logs[3]), logs[3]
        assert any("fused front, debug" in ln and "selection exact on its own scores False" in ln for ln in logs[3])
