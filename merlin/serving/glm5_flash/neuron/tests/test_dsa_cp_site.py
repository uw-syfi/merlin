"""CPU tests (no device) of glm-agentx-uc-c32 plan 40 step 1's one-program CP decode site (`dsa_cp_site_nki`, bench
only): under the NKI simulator, the site's outputs against j91's level-2 mirror of `dsa.cp_decode` (`bench/cp_fuse_b16
._site_mirror`: the page gather, the level-2 select calls per <= 16-row chunk, the stand-in all-gather, the merge calls,
the 4-row attention calls) on the same inputs, bit for bit:

(a) sel [B, 512], the merge candidates [B, 2, 512] (a zero's sign aside, which the merge reads as +0.0), keep [B, 512],
    o_lat [B, 64, 512] and stats [2, B, 64], and the site's o through the same torch lse combine / reduce-scatter /
    w_uv; the scores (debug) bitwise the level-2 kernel's debug scores; at B 24 and B 16 (6 / 4 requests x 4 rows) on
    `selftest.cp_decode_fuse_case_inputs` (rank 3, deep rows), C 131,072 (Pl 4096) and C 786,432 (Pl 24576);
(b) adversarial inputs (C 131,072, B 24): exact ties straddling every row's 512th score (whole duplicated key runs),
    all-equal scores (zero queries: every visible pool ties), +-0.0 scores (negative head weights), rows with <= 512
    visible pools and rows with none of a page visible, requests sharing keys (equal scores across requests);
(c) ties across TP ranks: an 8-rank emulation (each rank's arena stripe with the same keys at every rank, so equal
    scores sit on every rank at the top-512 boundary): each rank's candidates from the site (debug), all-gathered, then
    `cp_site_gin_tkg` (the merge on the gathered candidates) against the level-2 merge kernel and attention on the same
    gather, rank by rank;
(d) the "serial" emission (`cp_site_serial_tkg`) bitwise the pipelined one.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_dsa_cp_site.py
    python3 -m merlin.serving.glm5_flash.neuron.tests.test_dsa_cp_site CASE...   (one case per name, timed)
"""

from __future__ import annotations

import functools
import os
import sys
import time

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

CP, HL, RANK, SEED, N = 8, 8, 3, 35000, 4
K = 512
HAS_NKI = dsa._CP_SELECT is not None and dsa.cp_fuse_kernels() is not None
nki_only = pytest.mark.skipif(not HAS_NKI, reason="nki / libtorch_neuronx_lite not importable")
_KS = {}


@pytest.fixture(autouse=True)
def _restore_cp_fuse(monkeypatch):
    """Integration E2 (plan 51): run_case / run_xrank / run_cc set dsa's fusion level and rows (`dsa.set_cp_fuse(2,
    rows=...)`), module state that later test files in the same process read (test_dsa_cp_fuse::test_set_cp_fuse
    expects the import-time level 0 and no rows): every test here gets CP_FUSE, CP_FUSE_ROWS and CP_SITE_WORLD back."""
    for name in ("CP_FUSE", "CP_FUSE_ROWS", "CP_SITE_WORLD"):
        monkeypatch.setattr(dsa, name, getattr(dsa, name))


def _kernels():
    if not _KS:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as SK

        _KS.update(pipe=wrap_nki(nki.jit(SK.cp_site_tkg)), serial=wrap_nki(nki.jit(SK.cp_site_serial_tkg)),
                   gin=wrap_nki(nki.jit(SK.cp_site_gin_tkg)))
    return _KS


def _bench():
    from merlin.serving.glm5_flash.bench import cp_fuse_b16 as BM
    from merlin.serving.glm5_flash.service import selftest as ST

    BM.torch, BM.dsa, BM.ST = torch, dsa, ST
    return BM


def bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


def _pz(c):
    return torch.where(c == 0, torch.zeros_like(c), c)


def _weights():
    g = torch.Generator().manual_seed(7)
    kvb = (torch.randn(HL, 512, 512, generator=g) * 0.05).to(torch.bfloat16)
    return {"w_uk": kvb[:, :256].contiguous(), "w_uv": kvb[:, 256:].contiguous()}


def case_inputs(C: int, B: int, kind: str = "base", rank: int = RANK):
    """`selftest.cp_decode_fuse_case_inputs` (the bench's inputs) with the adversarial edits of `kind`."""
    from merlin.serving.glm5_flash.service import selftest as ST

    q, q_idx, wts, lat, pk, base_r, starts = ST.cp_decode_fuse_case_inputs(CP, HL, rank, SEED, C, B)
    start = torch.tensor(starts[0], dtype=torch.int32)
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    if kind == "ties512":  # runs of identical keys at every phase of the extents: ties at the 512th of every row
        g = torch.Generator().manual_seed(11)
        for r0 in range(0, pk.shape[0], 1024):
            k = pk[r0 + 1].clone()
            pk[r0:r0 + 700] = k  # 700 equal keys per 1024 pools: more than 512 tie at the top for queries that like k
        q_idx[:, :, :] = torch.where(torch.rand(q_idx.shape, generator=g) < 0.5, q_idx, pk[1:2].view(1, 1, -1)
                                     .expand_as(q_idx).to(q_idx.dtype))
    elif kind == "allequal":  # zero queries for requests 0, 2, 4: every visible pool scores 0
        for j in range(0, B // N, 2):
            q_idx[j * N:(j + 1) * N] = 0
    elif kind == "pm0":  # negative weights on some heads / rows: +0.0 and -0.0 scores mixed (relu zeros x w < 0)
        wts[:, ::3] = -wts[:, ::3]
        wts[1::4] = -wts[1::4]
        q_idx[2::4, :, :64] = 0
    elif kind == "short":  # few visible pools on this rank: 0 / 1 / 129 / 300 / 511 / 512 / 513 / 1000, deep rows
        vis = [0, 1, 129, 300, 511, 512, 513, 1000]  # local pools visible on `rank`
        for b in range(B):
            if b % 3 == 1:
                v = vis[(b // 3) % len(vis)]
                if v == 0:  # every visible pool on lower ranks
                    nv = 2
                else:  # local pool l is global g0(l) + 512 rank, g0(l) = l + (l // 512)(cp - 1) 512: v visible
                    l = v - 1
                    nv = l + (l // 512) * (CP - 1) * 512 + 1 + 512 * rank
                start[b] = 4 * nv - 1 + b % 4
    elif kind == "shared":  # requests 1 / 3 / 5 read request 0's extent (equal keys across requests, other queries)
        base_r = base_r.clone()
        for j in range(1, B // N, 2):
            base_r[j * N:(j + 1) * N] = base_r[0]
    return q, q_idx, wts, lat, pk, base_r, start, Pl


def tie_counts(sc, base_r, start):
    """Per row: how many visible local scores equal the row's 512th largest visible one (-0.0 = +0.0; 0 when <= 512
    pools are visible: every visible pool is kept)."""
    B, Pl = sc.shape
    _, rank = dsa.cp_split_base(base_r, CP)
    gidx = dsa.cp_local_pool_index(Pl // dsa.PK_PAGE, rank, CP)
    vis = gidx < torch.div(start + 1, dsa.KPOOL, rounding_mode="floor")[:, None]
    out = []
    for b in range(B):
        v = _pz(sc[b][vis[b]])
        if v.numel() <= K:
            out.append(0)
            continue
        kth = torch.sort(v, descending=True).values[K - 1]
        out.append(int((v == kth).sum()))
    return out


def mirror(q, q_idx, wts, W, lat, pk, base_r, start, C, rank: int = RANK):
    """j91's level-2 mirror on CPU (the simulated level-2 kernels; collect): (o, sel, keepf, pkc, cand, o_part, st)."""
    BM = _bench()
    B = q.shape[0]
    ag = functools.partial(BM._ag_local, cp=CP)
    rs = functools.partial(BM._rs_local, cp=CP, rank=rank)
    return BM._site_mirror(q, q_idx, wts, W, lat, pk, base_r, start, {}, C, CP, ag, rs, dsa.cp_select_row_chunks(B),
                           collect=True)


def site(q, q_idx, wts, W, lat, pk, base_r, start, C, which="pipe", rank: int = RANK, gin=None):
    """The one-program site (debug) + the bench's torch epilogue: (o, sel, keep, cand, o_lat, stats, sc)."""
    BM = _bench()
    B, Hl = q.shape[0], q.shape[1]
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    ag = functools.partial(BM._ag_local, cp=CP)
    rs = functools.partial(BM._rs_local, cp=CP, rank=rank)
    q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
    qa = ag(q_lat.contiguous()).view(CP, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, CP * Hl, dsa.KV_LORA)
    latv = lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA)
    args = (q_idx.to(torch.bfloat16), wts, pk.view(-1, 4096), base_r, start, qa, latv)
    if gin is not None:
        args = args + (gin,)
    o_lat, stats, sel, keep, cand, sc = _kernels()[which][2](*args, cp=CP, n=N, Pl=Pl, debug=1)
    st = stats.view(2, B, CP * Hl)
    o = BM._epilogue40(o_lat, st, W, lat, ag, rs, B, Hl, CP)
    return o, sel, keep, cand, o_lat, st, sc


def compare(ref, got, tag: str):
    o_r, sel_r, keep_r, _, cand_r, opart_r, st_r = ref
    o, sel, keep, cand, o_lat, st, _ = got
    res = dict(sel=bits_equal(sel, sel_r), cand=bits_equal(_pz(cand), _pz(cand_r)), keep=bits_equal(keep, keep_r),
               o_lat=bits_equal(o_lat, opart_r), stats=bits_equal(st, st_r), o=bits_equal(o, o_r))
    det = {k: int((a != b).sum()) for k, a, b in (("sel", sel, sel_r), ("keep", keep, keep_r),
                                                  ("cand", _pz(cand), _pz(cand_r)))}
    print(f"{tag}: {res} ndiff {det} selected {[int((sel[b] >= 0).sum()) for b in range(sel.shape[0])][:8]} "
          f"kept {[int((keep[b] > 0).sum()) for b in range(keep.shape[0])][:8]}", flush=True)
    return res


def run_case(C: int, B: int, kind: str = "base", which: str = "pipe"):
    dsa.set_cp_fuse(2, rows=((16, N), (24, N)))
    q, q_idx, wts, lat, pk, base_r, start, Pl = case_inputs(C, B, kind)
    W = _weights()
    t = time.time()
    ref = mirror(q, q_idx, wts, W, lat, pk, base_r, start, C)
    t1 = time.time()
    got = site(q, q_idx, wts, W, lat, pk, base_r, start, C, which)
    t2 = time.time()
    res = compare(ref, got, f"C {C} B {B} {kind} {which} (mirror {t1 - t:.0f} s, site {t2 - t1:.0f} s)")
    print(f"  ties at the 512th per row (visible scores equal to the row's 512th largest; 0: <= 512 visible): "
          f"{tie_counts(got[6], base_r, start)}", flush=True)
    # the debug scores against the level-2 kernel's own (its debug=1 call on the mirror's page gather, per chunk)
    sc = got[6]
    pkc = ref[3]
    qb = q_idx.to(torch.bfloat16)
    scs = []
    for i, j in dsa.cp_select_row_chunks(B):
        out = dsa._cp_select_call(2, qb[i:j], wts[i:j], pkc[i // N:j // N], base_r[i:j], start[i:j], cp=CP, debug=1)
        scs.append(out[2])
    res["scores"] = bits_equal(sc, torch.cat(scs))
    print(f"  scores bitwise the level-2 kernel's: {res['scores']}", flush=True)
    return res


def run_xrank(C: int = 131072, B: int = 24, kind: str = "base"):
    """(c): every rank's candidates from the site, all-gathered; per rank the site's merge + attention on the gather
    (`cp_site_gin_tkg`) against the level-2 merge kernel and attention calls on the same gather."""
    dsa.set_cp_fuse(2, rows=((16, N), (24, N)))
    W = _weights()
    BM = _bench()
    ins, cands = {}, []
    for r in range(CP):
        q, q_idx, wts, lat, pk, base_r, start, Pl = case_inputs(C, B, kind, rank=r)
        if r > 0:  # the same keys on every rank's stripe (equal scores on every rank) and rank 0's rows
            pk = ins[0][4].clone()
            q, q_idx, wts = ins[0][0], ins[0][1], ins[0][2]
            start = ins[0][6]
            base_r = ins[0][5] - 0 + r  # the same bases, this rank
        ins[r] = (q, q_idx, wts, lat, pk, base_r, start)
        got = site(q, q_idx, wts, W, lat, pk, base_r, start, C, "pipe", rank=r)
        cands.append(got[3])
    g = torch.stack(cands).contiguous()  # [cp, B, 2, 512], rank order
    out = {}
    for r in (0, 3, 7):
        q, q_idx, wts, lat, pk, base_r, start = ins[r]
        got = site(q, q_idx, wts, W, lat, pk, base_r, start, C, "gin", rank=r, gin=g)
        keep_r = torch.cat([dsa._cp_select_call(1, g[:, i:j].reshape(-1), base_r[i:j], cp=CP, debug=0)
                            for i, j in dsa.cp_select_row_chunks(B)])
        latv = lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA)
        Hl = q.shape[1]
        q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
        qa = BM._ag_local(q_lat.contiguous(), CP).view(CP, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(
            B, CP * Hl, dsa.KV_LORA)
        os_, ss_ = [], []
        sel = got[1]
        for i in range(0, B, 4):
            o_i, st_i = dsa.decode_attn_lse_cp(qa[i:i + 4], latv, sel[i:i + 4], keep_r[i:i + 4], base_r[i:i + 4],
                                               start[i:i + 4], CP)
            os_.append(o_i)
            ss_.append(st_i.view(2, 4, CP * Hl))
        res = dict(keep=bits_equal(got[2], keep_r), o_lat=bits_equal(got[4], torch.cat(os_)),
                   stats=bits_equal(got[5], torch.cat(ss_, 1)),
                   kept=[int((keep_r[b] > 0).sum()) for b in range(4)])
        print(f"xrank rank {r}: {res}", flush=True)
        out[r] = res
    return out


def run_cc(C: int = 131072, B: int = 24, kind: str = "base", chunk: int = 1, which: str = "cc"):
    """Plan 40 step 2 (the served form, `cp_site_cc_tkg`): an 8-rank emulation in the NKI multi-rank simulator (the TP
    group, world 8, the in-kernel ncc.all_gather for real): rank r runs the site on its own arena stripe (its own pk /
    lat, base_r = base + r; the rows' queries and q_lat shared), against today's level-2 kernels on the same rank's
    inputs with the candidates truly gathered over the 8 ranks (rank order) before each rank's merge and attention:
    sel, cand, keep, o_lat and stats bit for bit on every rank. chunk: request groups per all-gather."""
    import nki
    import numpy as np
    from nki._simulator import simulate_kernel_multi_rank

    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as SK

    dsa.set_cp_fuse(2, rows=((16, N), (24, N)))
    W = _weights()
    ins = [case_inputs(C, B, kind, rank=r) for r in range(CP)]
    q, q_idx, wts, _, _, _, start, Pl = ins[0]
    Hl = q.shape[1]
    q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
    qa = torch.cat([q_lat] * CP, 0).view(CP, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, CP * Hl,
                                                                                              dsa.KV_LORA).contiguous()
    qb = q_idx.to(torch.bfloat16)
    lats = [x[3].view(x[3].shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA) for x in ins]
    t0 = time.time()
    fn = SK.cp_site_cc_tkg if which == "cc" else SK.cp_site_cc_chunk_tkg
    kw = dict(cp=CP, n=N, Pl=Pl, world=CP, debug=1) | ({} if which == "cc" else {"chunk": chunk})
    np_args = [tuple(t.numpy() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().view(_bf16_np())
                     for t in (qb, wts, x[4].view(-1, 4096), x[5], start, qa, lats[r]))
               for r, x in enumerate(ins)]
    res = simulate_kernel_multi_rank(nki.jit(fn), np_args, [kw] * CP, CP, lnc=2)
    t1 = time.time()
    # today's level-2 kernels per rank, the candidates gathered over the ranks
    cands, sels = [], []
    for r, x in enumerate(ins):
        base, _ = dsa.cp_split_base(x[5], CP)
        pkc = dsa.arena_pk_ctx(x[4], (torch.div(base, dsa.stripe(CP), rounding_mode="floor") * dsa.ARENA_PAGE)
                               .view(B // N, N)[:, 0], Pl)
        outs = [dsa._cp_select_call(2, qb[i:j], wts[i:j], pkc[i // N:j // N], x[5][i:j], start[i:j], cp=CP, debug=0)
                for i, j in dsa.cp_select_row_chunks(B)]
        sels.append(torch.cat([o[0] for o in outs]))
        cands.append(torch.cat([o[1] for o in outs]))
    g = torch.stack(cands).contiguous()  # [cp, B, 2, 512] rank order
    out = {}
    for r, x in enumerate(ins):
        keep = torch.cat([dsa._cp_select_call(1, g[:, i:j].reshape(-1), x[5][i:j], cp=CP, debug=0)
                          for i, j in dsa.cp_select_row_chunks(B)])
        os_, ss_ = [], []
        for i in range(0, B, 4):
            o_i, st_i = dsa.decode_attn_lse_cp(qa[i:i + 4], lats[r], sels[r][i:i + 4], keep[i:i + 4],
                                               x[5][i:i + 4], start[i:i + 4], CP)
            os_.append(o_i)
            ss_.append(st_i.view(2, 4, CP * Hl))
        o_lat, stats, sel, kp, cand, _ = (_t(a) for a in res[r])
        o_lat = o_lat.view(torch.bfloat16).view(B, CP * Hl, dsa.KV_LORA) if o_lat.dtype != torch.bfloat16 else o_lat
        out[r] = dict(sel=bits_equal(sel, sels[r]), cand=bits_equal(_pz(cand), _pz(cands[r])), keep=bits_equal(kp, keep),
                      o_lat=bits_equal(o_lat, torch.cat(os_)), stats=bits_equal(stats.view(2, B, CP * Hl), torch.cat(ss_, 1)),
                      kept=[int((keep[b] > 0).sum()) for b in range(4)])
    print(f"cc C {C} B {B} {kind} chunk {chunk} (8 ranks: site {t1 - t0:.0f} s): "
          f"{ {r: {k: v for k, v in d.items() if k != 'kept'} for r, d in out.items()} } kept r0 {out[0]['kept']}",
          flush=True)
    return out


class _Rendezvous:
    """8 rank threads: an all-gather / reduce-scatter (sum in rank order) over the threads (the TP group's XLA
    collectives' contract), and the level-3 site kernel run once for every rank in the multi-rank simulator."""

    def __init__(self, W):
        import threading

        self.W, self.bar, self.slots, self.out = W, threading.Barrier(W, timeout=1800), [None] * W, None
        self.lock = threading.Lock()

    def _exchange(self, rank, x):
        self.bar.wait()
        self.slots[rank] = x
        self.bar.wait()
        got = list(self.slots)
        self.bar.wait()
        return got

    def ag(self, rank, x):
        return torch.cat(self._exchange(rank, x), 0)

    def rs(self, rank, x):
        parts = self._exchange(rank, x)
        n = x.shape[0] // self.W
        acc = parts[0][rank * n:(rank + 1) * n]
        for p in parts[1:]:
            acc = acc + p[rank * n:(rank + 1) * n]
        return acc

    def site(self, rank, args, kw):
        import nki
        from nki._simulator import simulate_kernel_multi_rank

        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as SK

        np_args = tuple(t.numpy() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().view(_bf16_np())
                        for t in args)
        allargs = self._exchange(rank, np_args)
        if rank == 0:
            self.out = simulate_kernel_multi_rank(nki.jit(SK.cp_site_cc_tkg), allargs, [kw] * self.W, self.W, lnc=2)
        self.bar.wait()
        o_lat, stats, sel, keep = (_t(a) for a in self.out[rank][:4])
        self.bar.wait()
        return o_lat, stats, sel, keep


def run_cp_decode_levels(C: int = 262144, B: int = 24, kind: str = "deep"):
    """Plan 40 step 2: the served `dsa.cp_decode` at level 3 (the site, its in-kernel TP all-gather) against level 2
    (today's kernels) on 8 rank threads (`_Rendezvous`: the TP collectives' contract), the self-test's inputs
    (`selftest.cp_site_case_inputs`: each rank's own arena; kind deep / ties / equal): o bit for bit on every rank."""
    import functools
    import threading

    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_fuse as TF
    from merlin.serving.glm5_flash.service import selftest as ST

    W = CP
    W_ = _weights()
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    ins = [ST.cp_site_case_inputs(CP, HL, r, 36000, C, B, kind) for r in range(W)]
    rz = _Rendezvous(W)
    prev = dsa.use_cp_site_kernel(lambda *a, rank_of=None, **kw: None)
    restore = TF._fuse_overrides(real=True)
    saved = (dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD)
    dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = CP, frozenset({(16, N), (24, N)}), W
    local = threading.local()

    def site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world):
        return rz.site(local.rank, (q_idx, wts, pk_rows, base_r, start, qa, lat_rows),
                       dict(cp=cp, n=n, Pl=Pl, world=world))

    dsa.use_cp_site_kernel(site)
    out = {lvl: [None] * W for lvl in (2, 3)}
    errs = []

    def rank_fn(r):
        local.rank = r
        try:
            q, q_idx, wts, lat, pk, base_r, start = ins[r]
            ag = functools.partial(rz.ag, r)
            rs = functools.partial(rz.rs, r)
            for lvl in (2, 3):
                assert dsa._fuse_level(lvl, dsa.cp_select_uses_kernel(B, Pl, CP), B, N, Pl) == lvl
                out[lvl][r] = dsa.cp_decode(q, q, q_idx, wts, W_, lat, pk, base_r, start, C, N, ag, rs, CP,
                                            fuse=lvl)[0]
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            rz.bar.abort()

    th = [threading.Thread(target=rank_fn, args=(r,)) for r in range(W)]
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
    res = {r: bits_equal(out[3][r], out[2][r]) for r in range(W)}
    print(f"cp_decode level 3 vs 2, C {C} B {B} {kind}: {res}", flush=True)
    return res


def _bf16_np():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _t(a):
    import numpy as np

    a = np.asarray(a)
    if a.dtype.name == "bfloat16":
        return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
    return torch.from_numpy(a.copy())


CASES = {
    "b24_131k": (131072, 24, "base"), "b16_131k": (131072, 16, "base"),
    "b24_786k": (786432, 24, "base"), "b16_786k": (786432, 16, "base"),
    "ties512": (131072, 24, "ties512"), "allequal": (131072, 24, "allequal"), "pm0": (131072, 24, "pm0"),
    "short": (131072, 24, "short"), "shared": (131072, 24, "shared"),
}


@nki_only
@pytest.mark.parametrize("name", list(CASES))
def test_site_bitwise(name):
    C, B, kind = CASES[name]
    res = run_case(C, B, kind)
    assert all(res.values()), res


@nki_only
@pytest.mark.parametrize("kind", ["base", "allequal"])
def test_site_xrank_ties(kind):
    out = run_xrank(kind=kind)
    assert all(v for r in out.values() for k, v in r.items() if k != "kept"), out


@nki_only
@pytest.mark.parametrize("C,B,kind", [(131072, 24, "base"), (131072, 16, "ties512"), (131072, 24, "allequal")])
def test_site_cc_eight_ranks(C, B, kind):
    """Plan 40 step 2: the in-kernel TP all-gather form on 8 simulated ranks, bitwise today's level-2 kernels with the
    real cross-rank candidate gather on every rank (per-group all-gathers, the served CC_CHUNK)."""
    out = run_cc(C, B, kind)
    assert all(v for r in out.values() for k, v in r.items() if k != "kept"), out


@nki_only
@pytest.mark.parametrize("B,kind", [(24, "deep"), (16, "ties"), (24, "equal")])
def test_cp_decode_level3_eight_ranks(B, kind):
    """Plan 40 step 2: the served `cp_decode` level-3 branch (the q path, the site kernel with its in-kernel TP
    all-gather on 8 simulated ranks, the lse combine / reduce-scatter / w_uv) against level 2, o bit for bit per rank,
    on the start-up self-test's inputs."""
    res = run_cp_decode_levels(262144, B, kind)
    assert all(res.values()), res


@nki_only
def test_selftest_cp_site_case_eight_ranks():
    """Plan 40 step 2: the start-up self-test case `selftest.cp_site_case_run` (level 3 vs 2, the three input kinds) on
    8 rank threads with the TP collectives' contract and the kernels in the simulator: 0.0 (bitwise) on every rank; a
    shape the profile does not run at level 3 fails it before compiling (inf, SETUP)."""
    import threading

    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_fuse as TF
    from merlin.serving.glm5_flash.service import selftest as ST

    W, C, B = CP, 262144, 16
    rz = _Rendezvous(W)
    local = threading.local()
    prev = dsa.use_cp_site_kernel(lambda q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world: rz.site(
        local.rank, (q_idx, wts, pk_rows, base_r, start, qa, lat_rows), dict(cp=cp, n=n, Pl=Pl, world=world)))
    restore = TF._fuse_overrides(real=True)
    saved = (dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD)
    dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = CP, frozenset({(16, N), (24, N)}), W
    logs, res = [], [None] * W

    def rank_fn(r):
        local.rank = r
        try:
            res[r] = ST.cp_site_case_run(CP, r, _weights(), lambda f: f, "cpu", logs.append,
                                         lambda x: rz.ag(r, x), lambda x: rz.rs(r, x), C, B)
        except BaseException as e:  # noqa: BLE001
            res[r] = e
            rz.bar.abort()

    th = [threading.Thread(target=rank_fn, args=(r,)) for r in range(W)]
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert res == [0.0] * W, (res, logs[-8:])
        dsa.CP_FUSE_ROWS = frozenset()  # not one of the profile's blocks: SETUP failure, no compile
        assert ST.cp_site_case_run(CP, 0, _weights(), None, "cpu", logs.append, None, None, C, B) == float("inf")
        assert "SETUP" in logs[-1], logs[-1]
    finally:
        restore()
        dsa.use_cp_site_kernel(prev)
        dsa.ARENA_CP, dsa.CP_FUSE_ROWS, dsa.CP_SITE_WORLD = saved


def test_ladder_f2f3_mode():
    """Plan 40 step 2: `bench/pd_fuse_ladder.py --ab f2f3`: arms f2 (level 2) / f3 (level 3) in ABBA order at 24 x 786k
    and 16 x 786k; the statistic mean(f2) - mean(f3) per counting round; the frozen line GO >= 8 ms at 24 x 786k, KILL
    below or on a self-test failure, INVALID below DP.MIN_ROUNDS counting rounds."""
    from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
    from merlin.serving.glm5_flash.bench import pd_fuse_ladder as L

    try:
        L.configure("f2f3")
        assert L.ARMS == {"f2": 2, "f3": 3} and L.ABBA == ("f2", "f3", "f3", "f2") and L.BASE == "f2"
        assert L.SHAPES == ((24, 786432), (16, 786432))
        n = DP.MIN_ROUNDS

        def mk(improve):
            visits, rounds = [], []
            for r in range(n):
                rounds.append(dict(round=r, counts=True))
                for B, C in L.SHAPES:
                    visits += [dict(round=r, B=B, C=C, arm="f2", chain_ms=80.0),
                               dict(round=r, B=B, C=C, arm="f3", chain_ms=80.0 - improve)]
            return visits, rounds

        s = L.summarize(*mk(9.0))
        assert s["verdict"] == "GO" and abs(s["shapes"]["24x786432"]["improve_ms"] - 9.0) < 1e-9, s
        assert s["shapes"]["24x786432"]["f2_ms"] == 80.0 and s["shapes"]["24x786432"]["f3_ms"] == 71.0
        assert L.summarize(*mk(7.5))["verdict"].startswith("KILL")
        assert L.verdict(L.summarize(*mk(9.0)), selftest_ok=False)[0].startswith("KILL")
        v, r = mk(9.0)
        assert L.summarize(v, r[:n - 1] + [dict(round=n - 1, counts=False)])["verdict"] == "INVALID"
        L.configure("f2f3", 9.5)  # --go-ms
        assert L.summarize(*mk(9.0))["verdict"].startswith("KILL") and L.summarize(*mk(9.5))["verdict"] == "GO"
    finally:
        L.configure("uf2", 8.0)
    assert L.ARMS == {"u": 0, "f2": 2} and L.BASE == "u"


@nki_only
def test_site_serial_bitwise():
    res = run_case(131072, 24, "ties512", which="serial")
    assert all(res.values()), res


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        t0 = time.time()
        if nm.startswith("lv3:"):  # lv3:<B>:<C>:<kind>
            _, b_, c_, k_ = nm.split(":")
            r = run_cp_decode_levels(int(c_), int(b_), k_)
        elif nm.startswith("cc:"):  # cc:<case>[:chunk]
            parts = nm.split(":")
            C, B, kind = CASES[parts[1]]
            r = run_cc(C, B, kind, chunk=int(parts[2]) if len(parts) > 2 else 1,
                       which="cc" if len(parts) <= 2 else "chunk")
        elif nm.startswith("xrank"):
            r = run_xrank(kind=nm.split(":", 1)[1] if ":" in nm else "base")
        elif nm.startswith("serial:"):
            C, B, kind = CASES[nm.split(":", 1)[1]]
            r = run_case(C, B, kind, which="serial")
        else:
            r = run_case(*CASES[nm])
        print(f"CASE {nm} done in {time.time() - t0:.0f} s: {r}", flush=True)
