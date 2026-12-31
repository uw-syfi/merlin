"""CPU tests (no device) of glm-agentx-uc-c32 plan 11's row-chunked CP select (`dsa.cp_select_row_chunks`): a
`cp_decode` site of more than CP_SELECT_MAX_ROWS = 16 rows (the decode-only replica's 24 / 32-row verify buckets) calls
the select kernels once per <= 16-row chunk instead of falling back to the torch select.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_dsa_cp_chunked.py   (from a scratch directory)

(a) the chunk rule and the kernel gate (B 17-32: chunks of 16 and the remainder; an odd remainder above 8 ends in a
    one-row call; 24 / 32 rows at Pl 32768 run the kernels);
(b) the kernels' contracts (`cp_local_select_ref`, `cp_merge_select_ref`) per chunk, concatenated, equal the unchunked
    call and the torch select (`cp_local_select` + compaction, `cp_merge_select` + the rank slice) bitwise at B 24 / 32,
    Pl 32768, with exact ties straddling the 512th pool;
(c) the startup self-test `dsa_cp_decode_select_b{B}` (`selftest.cp_decode_chunked_case_run`: `cp_decode` at C
    1,048,576 on 8 ranks as threads with barrier collectives) passes at B 24 / 32 with the kernels' references, and with
    the NKI kernels under the CPU simulator (one call at a time), every call <= 16 rows (2 calls per kernel per site);
    a merge that drops a chunk's offset (every chunk reads rows 0..) fails it."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

K = 512
CP = 8


def bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


# ------------------------------------------------------------------------------------------- (a) chunk rule and gate


def test_row_chunks():
    assert dsa.CP_SELECT_MAX_ROWS == 16
    for B in range(1, 17):
        assert dsa.cp_select_row_chunks(B) == ((0, B),)
    assert dsa.cp_select_row_chunks(0) == ()
    assert dsa.cp_select_row_chunks(24) == ((0, 16), (16, 24))
    assert dsa.cp_select_row_chunks(32) == ((0, 16), (16, 32))
    assert dsa.cp_select_row_chunks(17) == ((0, 16), (16, 17))
    assert dsa.cp_select_row_chunks(25) == ((0, 16), (16, 24), (24, 25))  # (an odd 9-row remainder: 8 + 1)
    assert dsa.cp_select_row_chunks(48) == ((0, 16), (16, 32), (32, 48))
    for B in range(1, 129):
        ch = dsa.cp_select_row_chunks(B)
        assert [i for i, _ in ch] == [0] + [j for _, j in ch[:-1]] and ch[-1][1] == B, B  # a partition of the rows
        servable = all(0 < j - i <= 16 and ((j - i) % 2 == 0 or j - i <= 8) for i, j in ch)
        # above 16 rows every chunk is one kernel call; up to 16 the parent's single call (odd 9-15: the torch select)
        assert servable == (B > 16 or B % 2 == 0 or B <= 8), (B, ch)
        assert dsa.cp_select_uses_kernel(B, 32768, CP) == servable, B


def test_kernel_gate_above_16_rows():
    Pl = dsa.cp_local_pages(1048576, CP) * dsa.PK_PAGE
    assert Pl == 32768
    for B in (4, 8, 16, 24, 32):
        assert dsa.cp_select_uses_kernel(B, Pl, CP) is True, B
        assert dsa.cp_select_uses_kernel(B, Pl, CP, select="torch") is False, B
    assert dsa.cp_select_uses_kernel(32, 2 * Pl, CP) is False  # past the kernels' pool range: the torch select
    assert dsa.cp_select_uses_kernel(0, Pl, CP) is False
    # the fused levels stay with one request's rows (B == n): a 24 / 32-row verify site runs the unfused chunked path
    assert dsa._fuse_level(2, True, 32, 4) == 0 and dsa._fuse_level(None, True, 24, 4) == 0


# ------------------------------------------------------------------------------------------- (b) contracts per chunk


def _scores(B, Pl, seed):
    """Scores with exact ties around the 512th of every row (few levels) and +-0.0."""
    g = torch.Generator().manual_seed(seed)
    sc = torch.randint(0, 9, (B, Pl), generator=g).float() * 0.25 - 1.0
    sc[:, ::11] = -0.0
    sc[::3] = torch.randn(sc[::3].shape, generator=g)  # every third row: distinct values
    return sc


def _rows(B, Pl, seed):
    """(base_r, start) of B rows on ranks b % 8: every pool visible, a few pools, ~513 globally, mid."""
    g = torch.Generator().manual_seed(seed)
    rank = torch.arange(B, dtype=torch.int32) % CP
    base_r = (torch.arange(B, dtype=torch.int32) // 4 + 1) * dsa.stripe(CP) + rank
    nvis = torch.randint(1, Pl * CP, (B,), generator=g, dtype=torch.int32)
    nvis[0::5] = Pl * CP
    nvis[1::7] = 7
    nvis[2::9] = 513
    start = (4 * nvis - 1 + torch.arange(B, dtype=torch.int32) % 4).to(torch.int32)
    return base_r, start


@pytest.mark.parametrize("B", [24, 32])
def test_local_contract_chunked_equals_unchunked_and_torch(B):
    Pl = 32768
    sc = _scores(B, Pl, 100 + B)
    base_r, start = _rows(B, Pl, 200 + B)
    sel_all, pick_all = dsa.cp_local_select_ref(sc, base_r, start, CP, debug=1)
    parts = [dsa.cp_local_select_ref(sc[i:j], base_r[i:j], start[i:j], CP, debug=1)
             for i, j in dsa.cp_select_row_chunks(B)]
    assert len(parts) == 2
    assert bits_equal(torch.cat([p[0] for p in parts]), sel_all)
    assert bits_equal(torch.cat([p[1] for p in parts]), pick_all)
    # the torch select (the parent's > 16-row route): cp_local_select + compaction on the same rows
    base, rank = dsa.cp_split_base(base_r, CP)
    gidx = dsa.cp_local_pool_index(Pl // dsa.PK_PAGE, rank, CP)
    nvis = torch.div(start + 1, dsa.KPOOL, rounding_mode="floor")
    lsel = dsa.cp_local_select(sc, gidx, nvis)
    sel_t, _ = dsa.compact_reference(lsel)
    assert bits_equal(torch.cat([p[0] for p in parts]), sel_t)
    assert torch.equal(torch.cat([p[1] for p in parts]) > 0, lsel)


@pytest.mark.parametrize("B", [24, 32])
def test_merge_contract_chunked_equals_unchunked_and_torch(B):
    Pl = 4096
    P = Pl * CP
    g = torch.Generator().manual_seed(300 + B)
    sc = torch.randint(0, 6, (B, P), generator=g).float() * 0.125 - 0.25  # exact ties across ranks
    sc[:, ::9] = -0.0
    nvis = torch.tensor(([P, 20000, 513, 3000, 7, 512, 4103, P - 9] * 4)[:B], dtype=torch.int32)
    start = (4 * nvis - 1).to(torch.int32)
    n_loc = Pl // dsa.PK_PAGE
    cands = []
    for r in range(CP):  # every rank's local candidates (the reference local select), the all-gather's layout
        rank = torch.full((B,), r, dtype=torch.int32)
        gidx = dsa.cp_local_pool_index(n_loc, rank, CP)
        loc = sc.gather(1, gidx.long())
        sel = dsa.cp_local_select_ref(loc, dsa.stripe(CP) + rank, start, CP)
        cands.append(dsa.cp_candidates(loc, sel, gidx))
    g_all = torch.stack(cands)  # [cp, B, 2, 512]
    for r in range(CP):
        base_r = torch.full((B,), 5 * dsa.stripe(CP) + r, dtype=torch.int32)
        keep_all, kall_all = dsa.cp_merge_select_ref(g_all.reshape(-1), base_r, CP, debug=1)
        parts = [dsa.cp_merge_select_ref(g_all[:, i:j].reshape(-1), base_r[i:j], CP, debug=1)
                 for i, j in dsa.cp_select_row_chunks(B)]
        assert bits_equal(torch.cat([p[0] for p in parts]), keep_all), r
        assert bits_equal(torch.cat([p[1] for p in parts]), kall_all), r
        # the torch merge (the parent's route) and this rank's slice of it
        gs = g_all[:, :, 0].permute(1, 0, 2).reshape(B, CP * K)
        gj = g_all[:, :, 1].permute(1, 0, 2).reshape(B, CP * K)
        keep_t = dsa.cp_merge_select(gs, gj)
        assert torch.equal(torch.cat([p[1] for p in parts]) > 0, keep_t), r
        assert torch.equal(torch.cat([p[0] for p in parts]) > 0, keep_t.view(B, CP, K)[:, r]), r


# ------------------------------------------------------------------------------------------- (c) the self-test case


def _selftest_ranks(B, kernels, C=1048576):
    """`selftest.cp_decode_chunked_case_run` on 8 ranks (threads, barrier collectives) with the select kernels
    `kernels` (the `dsa.use_cp_select` hook), the LSE attention and the torch route's compaction through their torch
    references (as test_dsa_cp) -> (per-rank results, log lines)."""
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import W, _Coll, _run_ranks, _weights
    from merlin.serving.glm5_flash.service import selftest as ST

    coll = _Coll(W)
    coll.bar = threading.Barrier(W, timeout=1800)
    logs = []
    prev = (dsa.use_decode_lse_kernel(dsa.decode_lse_reference), dsa.use_cp_select(kernels),
            dsa.use_compact(dsa.compact_reference))
    cp0 = dsa.ARENA_CP
    dsa.ARENA_CP = W
    try:
        res = _run_ranks(lambda r: ST.cp_decode_chunked_case_run(B, W, r, _weights(64 // W, r), lambda f: f, "cpu",
                                                                 logs.append, coll.ag(r), coll.rs(r), C=C))
    finally:
        dsa.use_decode_lse_kernel(prev[0])
        dsa.use_cp_select(prev[1])
        dsa.use_compact(prev[2])
        dsa.ARENA_CP = cp0
    return res, logs


def _counting(fns, calls, lock=None):
    """Wrap the (local, merge, local_qk) select callables: record (kernel, rows) per call."""
    def wrap(i, f):
        def g(*args, cp, debug, **kw):
            calls.append((i, int(args[1].shape[0])))
            if lock is None:
                return f(*args, cp=cp, debug=debug, **kw)
            with lock:
                return f(*args, cp=cp, debug=debug, **kw)
        return g
    return tuple(wrap(i, f) for i, f in enumerate(fns))


@pytest.mark.parametrize("B", [24, 32])
def test_selftest_case_with_references(B):
    calls = []
    res, logs = _selftest_ranks(B, _counting(dsa.CP_SELECT_REF, calls))
    assert res == [0.0] * 8, (res, [m for m in logs if "MISMATCH" in m])
    ch = dsa.cp_select_row_chunks(B)
    want = [(k, j - i) for k in (0, 1) for i, j in ch] * 8  # per rank: the local and the merge kernel per chunk
    assert sorted(calls) == sorted(want), sorted(set(calls))
    assert all(n <= 16 for _, n in calls)
    assert any(f"dsa_cp_decode_select_b{B}" in m and m.endswith(": True") for m in logs)


@pytest.mark.skipif(dsa._CP_SELECT is None, reason="nki / libtorch_neuronx_lite not importable")
@pytest.mark.parametrize("B", [24, 32])
def test_selftest_case_with_simulated_kernels(B):
    """The NKI kernels themselves (the production call's grid: 2 programs for an even chunk) under the simulator."""
    calls = []
    lock = threading.Lock()  # the NKI simulator is not thread-safe: one kernel call at a time

    def kernel(i):
        def f(*args, cp, debug):
            n = args[1].shape[0]
            return dsa._CP_SELECT[i][2 if n % 2 == 0 else 1](*args, cp=cp, debug=debug)
        return f

    res, logs = _selftest_ranks(B, _counting((kernel(0), kernel(1), dsa.CP_SELECT_REF[2]), calls, lock))
    assert res == [0.0] * 8, (res, [m for m in logs if "MISMATCH" in m])
    assert len(calls) == 2 * len(dsa.cp_select_row_chunks(B)) * 8 and all(n <= 16 for _, n in calls)


def test_selftest_case_catches_a_dropped_chunk_offset():
    """A merge whose second chunk reads the first chunk's candidates (the chunk's slice of the all-gather lost: rows
    0.. instead of 16..) must fail the case: o differs from the torch route's."""
    first = {}  # per rank: the site's first merge call's candidates

    def merge(g, base_r, cp, debug=0):
        r, n = int(base_r[0]) % cp, base_r.shape[0]
        if r not in first:
            first[r] = g.view(cp, n, 2, K).clone()
            return dsa.cp_merge_select_ref(g, base_r, cp, debug=debug)
        f = first.pop(r)
        return dsa.cp_merge_select_ref(f[:, :n].reshape(-1), base_r, cp, debug=debug)

    res, logs = _selftest_ranks(32, (dsa.CP_SELECT_REF[0], merge, dsa.CP_SELECT_REF[2]))
    assert sum(v == float("inf") for v in res) >= 4, res
    assert any("MISMATCH" in m for m in logs)
