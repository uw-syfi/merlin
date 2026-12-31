"""glm-agentx-uc-c64 plan 14 step 1 (CPU, NKI simulator): the level-4 CP decode site at 3 rows per request
(`dsa_cp_site_r2n3_nki.cp_site_cc_r2n3_tkg`) through the served `dsa.cp_decode` on 8 rank threads with every in-kernel
all-gather, against level 2 at 3 rows per request (its simulated kernels, 12 + 12 rows): o bit for bit on every rank, and
the site's raw sel, keep, candidates and scores bit for bit the level-2 kernels'."""

from __future__ import annotations

import functools
import sys
import threading
import time

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

CP, HL, N, B = T.CP, T.HL, 3, 24
KINDS = ("deep", "ties", "equal", "short", "dead", "mixed")


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    for name in ("CP_FUSE", "CP_FUSE_ROWS", "CP_SITE_WORLD"):
        monkeypatch.setattr(dsa, name, getattr(dsa, name))


def inputs(C: int, kind: str, rank: int):
    """8 requests of 3 rows, every request its own extent of the rank's random arena. "ties": key runs shared by every
    rank (ties across the ranks at every row's 512th); "equal": zero queries for every other request; "short": first
    positions, few or no live keys on most ranks; "dead": requests 1, 4, 5, 7 as the engine runs dead rows (base 0,
    position 0); "mixed": ties, equal and dead requests in one call, so 4-row groups hold rows of different kinds."""
    from merlin.serving.glm5_flash.service import selftest as ST

    q, q_idx, wts, lat, pk, base_r, starts = ST.cp_decode_fuse_case_inputs(CP, HL, rank, 38000, C, B, N)
    start = torch.tensor(starts[0], dtype=torch.int32)
    if kind in ("ties", "mixed"):
        kv = torch.randn(pk.shape[1], generator=torch.Generator().manual_seed(38007)).to(pk.dtype)
        for r0 in range(0, pk.shape[0], 1024):
            pk[r0:r0 + 700] = kv
        q_idx = (q_idx.float() * 0.25 + kv.float().view(1, 1, -1)).to(q_idx.dtype)
    if kind in ("equal", "mixed"):
        for j in range(0, B // N, 2 if kind == "equal" else 3):
            q_idx[N * j:N * (j + 1)] = 0
    if kind == "short":
        short = ST.CP_COMBINE_SHORT
        start = torch.tensor([short[(b // N) % len(short)] + b % N for b in range(B)], dtype=torch.int32)
    if kind in ("dead", "mixed"):
        for j in (1, 4, 5, 7):
            base_r[N * j:N * (j + 1)] = rank
            start[N * j:N * (j + 1)] = 0
    return q, q_idx, wts, lat, pk, base_r, start


def run_levels(C: int, kind: str) -> dict:
    """{rank: {output: level 4 == level 2 bit for bit}}; the site runs once in the multi-rank simulator."""
    import nki
    from nki._simulator import simulate_kernel_multi_rank

    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2n3_nki as SN
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_fuse as TF

    W_, Pl = T._weights(), dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    ins = [inputs(C, kind, r) for r in range(CP)]
    rz, local = T._Rendezvous(CP), threading.local()
    out, errs, calls, raw = {2: [None] * CP, 4: [None] * CP}, [], [], [None] * CP

    def site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, rev=1):
        assert (n, rev) == (N, 2)
        args = (q_idx, wts, pk_rows, base_r, start, qa, lat_rows)
        nps = tuple(t.numpy() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().view(T._bf16_np())
                    for t in args)
        allargs = rz._exchange(local.rank, nps)
        if local.rank == 0:
            calls.append((n, Pl))
            rz.out = simulate_kernel_multi_rank(nki.jit(SN.cp_site_cc_r2n3_tkg), allargs,
                                                [dict(cp=cp, n=n, Pl=Pl, world=world, debug=1)] * CP, CP, lnc=2)
        rz.bar.wait()
        outs = tuple(T._t(a) for a in rz.out[local.rank])
        rz.bar.wait()
        raw[local.rank] = outs[2:]  # sel, keep, cand, scores
        o_lat = outs[0] if outs[0].dtype == torch.bfloat16 else outs[0].view(torch.bfloat16)
        return (o_lat.view(qa.shape),) + outs[1:4]

    prev = dsa.use_cp_site_kernel(site)
    restore = TF._fuse_overrides(real=True)
    saved = (dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD)
    dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = CP, frozenset({(B, N)}), CP
    sel_call, lvl2 = dsa._cp_select_call, {r: {2: [], 1: []} for r in range(CP)}

    def spy(i, *args, **kw):  # level 2's kernels' raw outputs, per rank and call
        r = sel_call(i, *args, **{**kw, "debug": 1})
        lvl2[local.rank][i].append(r)
        return r if kw.get("debug") else (r[:2] if i == 2 else r[0])

    def rank_fn(r):
        local.rank = r
        try:
            q, q_idx, wts, lat, pk, base_r, start = ins[r]
            for lvl in out:
                assert dsa._fuse_level(lvl, dsa.cp_select_uses_kernel(B, Pl, CP), B, N, Pl) == lvl
                out[lvl][r] = dsa.cp_decode(q, q, q_idx, wts, W_, lat, pk, base_r, start, C, N,
                                            functools.partial(rz.ag, r), functools.partial(rz.rs, r), CP, fuse=lvl)[0]
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            rz.bar.abort()

    dsa._cp_select_call = spy
    th = [threading.Thread(target=rank_fn, args=(r,)) for r in range(CP)]
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        dsa._cp_select_call = sel_call
        restore()
        dsa.use_cp_site_kernel(prev)
        dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = saved
    assert not errs, errs
    assert calls == [(N, Pl)], calls
    res = {}
    for r in range(CP):
        loc, mrg = lvl2[r][2], lvl2[r][1]
        assert [o[0].shape[0] for o in loc] == [o[0].shape[0] for o in mrg] == [12, 12]
        want = dict(sel=torch.cat([o[0] for o in loc]), keep=torch.cat([o[0] for o in mrg]),
                    cand=torch.cat([o[1] for o in loc]), scores=torch.cat([o[2] for o in loc]))
        d = {k: T.bits_equal(a.view(want[k].shape), want[k]) for k, a in zip(want, raw[r])}
        res[r] = dict(o=T.bits_equal(out[4][r], out[2][r]), finite=bool(torch.isfinite(out[4][r].float()).all()), **d)
    print(f"n 3 level 4 vs 2, C {C} B {B} {kind}: {res}", flush=True)
    return res


@T.nki_only
@pytest.mark.parametrize("C,kind", [(262144, "ties"), (262144, "mixed"), (786432, "deep"), (786432, "ties"),
                                    (786432, "mixed"), (786432, "dead"), (786432, "short"), (786432, "equal"),
                                    (393216, "mixed"), (1048576, "ties"), (524288, "mixed"),
                                    (655360, "mixed"), (917504, "ties")])
def test_site_n3_level4_eight_ranks(C, kind):
    res = run_levels(C, kind)
    assert all(v for d in res.values() for v in d.values()), res


def test_site_n3_levels(monkeypatch):
    """The 3-row site runs only at level 4, on 24 fused rows; 3-row blocks split 24 rows into 12 + 12, all others as
    before."""
    Pl = 24576
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(24, 3), (12, 3), (24, 2), (24, 4)}))
    got = {(lvl, b, n): dsa._fuse_level(lvl, True, b, n, Pl) for lvl in (2, 3, 4)
           for b, n in ((24, 3), (12, 3), (24, 2), (24, 4))}
    assert got == {(2, 24, 3): 2, (3, 24, 3): 2, (4, 24, 3): 4, (2, 12, 3): 2, (3, 12, 3): 2, (4, 12, 3): 2,
                   (2, 24, 2): 2, (3, 24, 2): 2, (4, 24, 2): 4, (2, 24, 4): 2, (3, 24, 4): 3, (4, 24, 4): 4}
    assert dsa._fuse_level(4, True, 24, 3, 4096) == 0  # below the scores' gate: the unfused site
    assert dsa.cp_select_row_chunks(24, 3) == ((0, 12), (12, 24)) and dsa.cp_select_row_chunks(12, 3) == ((0, 12),)
    for b in range(1, 49):
        assert dsa.cp_select_row_chunks(b, 1) == dsa.cp_select_row_chunks(b, 2) == dsa.cp_select_row_chunks(b, 4) \
            == dsa.cp_select_row_chunks(b)


if __name__ == "__main__":
    for nm in sys.argv[1:]:  # <C>:<kind>
        c_, k_ = nm.split(":")
        t0 = time.time()
        r_ = run_levels(int(c_), k_)
        ok = all(v for d_ in r_.values() for v in d_.values())
        print(f"CASE {nm} in {time.time() - t0:.0f} s: {'BITWISE' if ok else 'MISMATCH'}", flush=True)
