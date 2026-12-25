"""glm-agentx-uc-c64 plan 14 (after j25), CPU: the rows every arena write of a decode iteration goes to, computed from the
real row arithmetic (`spec.r_spec_prep` -> `spec_vp.r_spec_mtp_vp` -> `dsa.arena_writes_cp`, only the layer maths faked)
at MTP k 1, 2 and 3 on the served decode pools' configs: every (rows, bucket), every rank of a group, every acceptance,
positions at page, stripe, bucket and cmax edges, the arena's first and last extents (as the scheduler sizes them), dead blocks and masked rows. In
range, on the owner's page or the row's own scratch entry, and each live row written by exactly one rank."""

from __future__ import annotations

import pytest
import torch

from merlin.serving.glm5_flash.bench import dpool as DPL
from merlin.serving.glm5_flash.neuron.engine import spec as SP
from merlin.serving.glm5_flash.neuron.engine import spec_vp as VP
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import arena_span

POOLS = {3: "AGENTX_UC_C64_PD_D", 1: S.K1_PROFILES[2], 2: S.K2_PROFILES[2]}
i32 = torch.int32


class Cache:
    """A cache tensor that keeps only the indices it is written at."""

    def __init__(self, *shape):
        self.shape, self.dtype, self.writes = shape, torch.bfloat16, []

    def __setitem__(self, idx, v):
        idx = idx if isinstance(idx, tuple) else (idx,)
        for x, n in zip(idx, self.shape):
            assert x.dtype == torch.int64 and 0 <= int(x.min()) and int(x.max()) < n, (x.tolist(), n)
        self.writes.append(tuple(x.clone() for x in idx))

    def __getitem__(self, idx):
        for x, n in zip(idx, self.shape):
            assert 0 <= int(x.min()) and int(x.max()) < n
        return torch.zeros(*torch.broadcast_shapes(*(x.shape for x in idx)), self.shape[-1])


def _starts(C: int, cp: int, cmax: int, n: int) -> list[int]:
    """First-row positions (c - 1) of a block at bucket C."""
    page, stripe = dsa.ARENA_PAGE, dsa.stripe(cp)
    s = {0, 1, page - 1, page - 2, stripe - 1, stripe - 2, stripe, C // 2 - 1, C - stripe - 1, C - page - 2,
         C - DPL.START_BACK, C - 2 * n, C - n, C - n + 1, C - 1}
    if C == cmax:
        s |= {cmax - 1, cmax - 2, cmax, cmax + 1}  # (rows past cmax are masked)
    return sorted(x for x in s if x >= 0)


@pytest.fixture
def faked(monkeypatch):
    monkeypatch.setattr(VP, "D", 4)
    monkeypatch.setattr(SP.E, "r_embed", lambda vids, w, hc: None)
    monkeypatch.setattr(VP.mhc, "final_hidden", lambda streams, w: streams)
    monkeypatch.setattr(dsa, "pool_keys", lambda k, g, ape: torch.zeros(k.shape[0], dsa.IDX_DIM))
    monkeypatch.setattr(dsa, "ARENA_CP", 8)
    seen = []

    def vp_pass(toks, h, slots, stc, nv, w_head, w_vp, wm, lat, ik, ig, pk, B, Cb, eps, impl, keep_all, base, nrow):
        z = lambda d: torch.zeros(B, 1, d)  # noqa: E731
        dsa.arena_writes_cp(lat, pk, ik, ig, slots, base, stc, nv, z(dsa.KV_LORA), z(dsa.IDX_DIM), z(dsa.IDX_DIM), None,
                            dsa.ARENA_CP)
        seen.append((slots.tolist(), stc.tolist(), nv.tolist(), base.tolist()))
        world = 4 * B
        return torch.zeros(world, VP.D), torch.arange(world, dtype=i32)

    monkeypatch.setattr(VP, "_vp_pass", vp_pass)
    return seen


@pytest.mark.parametrize("k", (1, 2, 3))
def test_every_arena_write_is_in_range(faked, monkeypatch, k):
    monkeypatch.setattr(S, "MTP_K", k)
    e = S.engine_config(prof=S.PROFILES[POOLS[k]])
    n, cp, phys = e.spec_n, e.arena_cp, e.arena_tokens
    assert (n, cp, e.lm_head_vp) == (k + 1, 8, 1) and phys % dsa.ARENA_PAGE == 0
    top = 0
    for B in e.spec_rows:
        P = B // n
        for C in e.spec_buckets:
            starts = _starts(C, cp, e.cmax, n)
            for off in range(0, len(starts), P):
                blk = [starts[(off + i) % len(starts)] for i in range(P)]
                for a in range(n):
                    # the scheduler's extent of a request whose zombie iteration this is (c - 1 = the last token's
                    # position + k + 1), at the end of the arena; else the first extents
                    last = [phys * cp - arena_span(max(s - k, 1), 0, k, dsa.stripe(cp)) for s in blk]
                    assert min(last) >= 0
                    base = [last[i] if (i + a) % 2 else (0 if a == 0 else dsa.stripe(cp)) for i in range(P)]
                    live = [int(i != P - 1 or a != 1) for i in range(P)]  # (a dead block at a = 1)
                    slot = [i + 1 for i in range(P)]
                    owners = {}
                    for rank in range(cp):
                        faked.clear()
                        caches = Cache(phys, dsa.KV_LORA), Cache(e.slots, dsa.RING, dsa.IDX_DIM), Cache(
                            e.slots, dsa.RING, dsa.IDX_DIM), Cache(phys // dsa.KPOOL, dsa.IDX_DIM)
                        col = lambda v: torch.tensor([x for x in v for _ in range(n)], dtype=i32)  # noqa: E731
                        src = torch.tensor([s + r for s in blk for r in range(n)], dtype=i32)
                        zero = torch.zeros(B, dtype=i32)
                        _, vids, st, stc, nv, _, _ = SP.r_spec_prep(zero, src, zero, zero, torch.arange(B), col(live),
                                                                   None, 0, e.cmax)
                        slots = col([s * v for s, v in zip(slot, live)])
                        abase = col([b * v + rank for b, v in zip(base, live)])
                        VP.r_spec_mtp_vp(vids, zero, torch.arange(B), st, stc, nv, slots,
                                         torch.full((P,), a, dtype=i32), torch.ones(P, dtype=i32),
                                         torch.zeros(B, VP.D), None, None, *caches,
                                         torch.arange(rank * B // cp, (rank + 1) * B // cp), B, C, 1e-5, "auto", n,
                                         e.cmax, None, None, abase, None, torch.arange(B, dtype=i32))
                        lat, _, _, pk = caches
                        assert len(faked) == len(lat.writes) == len(pk.writes) == k
                        for j, (sl, pos, on, _) in enumerate(faked):
                            w, p = lat.writes[j][0].tolist(), pk.writes[j][0].tolist()
                            for r in range(B):
                                i = r // n
                                if j and r % n:
                                    assert (sl[r], pos[r], on[r]) == (0, 0, 0)
                                if on[r]:
                                    want = blk[i] + (r % n if j == 0 else a + j)
                                    assert live[i] and pos[r] == want < e.cmax and sl[r] == slot[i]
                                    tok = base[i] + want
                                    mine = tok // dsa.ARENA_PAGE % cp == rank
                                else:
                                    mine = False
                                if mine:
                                    want_w = tok // dsa.stripe(cp) * dsa.ARENA_PAGE + tok % dsa.ARENA_PAGE
                                    owners[j, r] = owners.get((j, r), 0) + 1
                                    top = max(top, w[r])
                                    assert (w[r], p[r]) == (want_w, want_w // dsa.KPOOL)
                                else:
                                    assert w[r] == p[r] == r < dsa.ARENA_SCRATCH
                            for r in range(B):
                                assert rank < cp - 1 or owners.get((j, r), 0) == on[r]
    assert phys - dsa.ARENA_PAGE <= top < phys  # (the arena's last page was reached)


@pytest.mark.parametrize("k", (1, 2, 3))
def test_the_ladders_plans_are_in_range(monkeypatch, k):
    """`dpool.iter_plan`'s rows, warm-up and timed: 1 + 22 iterations stay inside the bucket and the arena."""
    monkeypatch.setattr(S, "MTP_K", k)
    e = S.engine_config(prof=S.PROFILES[POOLS[k]])
    for form in DPL.FORMS:
        for B in e.spec_rows:
            for C in e.spec_buckets:
                sp = DPL.iter_plan(e, B, C, form).spec
                for g in range(e.dp):
                    for base, f, a in zip(sp["base"][g], sp["fresh"][g], sp["a_in"][g]):
                        end = f[0] + (DPL.ITERS + 2) * (a + 1) + 2 * k
                        assert 0 <= a <= k and base % dsa.stripe(e.arena_cp) == 0 and end < C + 2 * dsa.ARENA_PAGE
                        own, ptok = dsa.cp_phys(torch.tensor([base + f[0], base + min(end, e.cmax - 1)]), e.arena_cp)
                        assert 0 <= int(ptok.min()) and int(ptok.max()) < e.arena_tokens
