"""glm-agentx-uc-c64 plan 1 step 2a (CPU, NKI simulator): the level-4 CP decode site at 2 rows per request
(`dsa_cp_site_r2n2_nki.cp_site_cc_r2n2_tkg`) through the served `dsa.cp_decode` on 8 rank threads with every in-kernel
all-gather, against level 2 at 2 rows per request (its simulated kernels), o bit for bit on every rank."""

from __future__ import annotations

import functools
import sys
import threading
import time

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

CP, HL, N = T.CP, T.HL, 2
KINDS = ("deep", "ties", "equal")


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    for name in ("CP_FUSE", "CP_FUSE_ROWS", "CP_SITE_WORLD"):
        monkeypatch.setattr(dsa, name, getattr(dsa, name))


def inputs(C: int, B: int, kind: str, rank: int):
    """`selftest.cp_site_case_inputs` at 2 rows per request: every request its own extent; "ties": key runs shared by
    every rank (ties across the ranks at every row's 512th); "equal": zero queries for every other request, so a 4-row
    group holds one all-tied request beside a live one."""
    from merlin.serving.glm5_flash.service import selftest as ST

    q, q_idx, wts, lat, pk, base_r, starts = ST.cp_decode_fuse_case_inputs(CP, HL, rank, 36000, C, B, N)
    if kind == "ties":
        kv = torch.randn(pk.shape[1], generator=torch.Generator().manual_seed(36007)).to(pk.dtype)
        for r0 in range(0, pk.shape[0], 1024):
            pk[r0:r0 + 700] = kv
        q_idx = (q_idx.float() * 0.25 + kv.float().view(1, 1, -1)).to(q_idx.dtype)
    elif kind == "equal":
        for j in range(0, B // N, 2):
            q_idx[N * j:N * (j + 1)] = 0
    return q, q_idx, wts, lat, pk, base_r, torch.tensor(starts[0], dtype=torch.int32)


def run_levels(C: int, B: int, kind: str) -> dict:
    """{rank: (o level 4 == level 2 bit for bit, finite)}; the site runs once in the multi-rank simulator."""
    import nki
    from nki._simulator import simulate_kernel_multi_rank

    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2n2_nki as SN
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_fuse as TF

    W_, Pl = T._weights(), dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    ins = [inputs(C, B, kind, r) for r in range(CP)]
    rz, local = T._Rendezvous(CP), threading.local()
    out, errs, calls = {2: [None] * CP, 4: [None] * CP}, [], []

    def site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, rev=1):
        assert (n, rev) == (2, 2)
        args = (q_idx, wts, pk_rows, base_r, start, qa, lat_rows)
        nps = tuple(t.numpy() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().view(T._bf16_np())
                    for t in args)
        allargs = rz._exchange(local.rank, nps)
        if local.rank == 0:
            calls.append((n, Pl))
            rz.out = simulate_kernel_multi_rank(nki.jit(SN.cp_site_cc_r2n2_tkg), allargs,
                                                [dict(cp=cp, n=n, Pl=Pl, world=world)] * CP, CP, lnc=2)
        rz.bar.wait()
        outs = tuple(T._t(a) for a in rz.out[local.rank][:4])
        rz.bar.wait()
        o_lat = outs[0] if outs[0].dtype == torch.bfloat16 else outs[0].view(torch.bfloat16)
        return (o_lat.view(qa.shape),) + outs[1:]

    prev = dsa.use_cp_site_kernel(site)
    restore = TF._fuse_overrides(real=True)
    saved = (dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD)
    dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = CP, frozenset({(16, N), (24, N)}), CP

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

    th = [threading.Thread(target=rank_fn, args=(r,)) for r in range(CP)]
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        restore()
        dsa.use_cp_site_kernel(prev)
        dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = saved
    assert not errs, errs
    assert calls == [(2, Pl)], calls
    res = {r: (T.bits_equal(out[4][r], out[2][r]), bool(torch.isfinite(out[4][r].float()).all())) for r in range(CP)}
    print(f"n 2 level 4 vs 2, C {C} B {B} {kind}: {res}", flush=True)
    return res


@T.nki_only
@pytest.mark.parametrize("C,B,kind", [(262144, 16, "deep"), (262144, 24, "ties"), (262144, 24, "equal"),
                                       (786432, 24, "deep"), (786432, 24, "ties"), (786432, 16, "equal"),
                                       (393216, 24, "ties"), (1048576, 24, "deep")])
def test_site_n2_level4_eight_ranks(C, B, kind):
    res = run_levels(C, B, kind)
    assert all(a and b for a, b in res.values()), res


def test_site_n2_levels(monkeypatch):
    """The 2-row site runs only at level 4 on the engine's fused rows; 4-row blocks and level 3 are as they were."""
    Pl = 24576
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(24, 2), (16, 2), (24, 4)}))
    got = {(lvl, B, n): dsa._fuse_level(lvl, True, B, n, Pl) for lvl in (2, 3, 4)
           for B, n in ((24, 2), (16, 2), (24, 4))}
    assert got == {(2, 24, 2): 2, (3, 24, 2): 2, (4, 24, 2): 4, (2, 16, 2): 2, (3, 16, 2): 2, (4, 16, 2): 4,
                   (2, 24, 4): 2, (3, 24, 4): 3, (4, 24, 4): 4}
    assert dsa._fuse_level(4, True, 24, 2, 4096) == 0  # below the scores' gate: the unfused site
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset({(24, 4)}))
    assert dsa._fuse_level(4, True, 24, 2, Pl) == 0


if __name__ == "__main__":
    for nm in sys.argv[1:]:  # <B>:<C>:<kind>
        b_, c_, k_ = nm.split(":")
        t0 = time.time()
        r = run_levels(int(c_), int(b_), k_)
        ok = all(a and b for a, b in r.values())
        print(f"CASE {nm} in {time.time() - t0:.0f} s: {'BITWISE' if ok else 'MISMATCH'}", flush=True)
