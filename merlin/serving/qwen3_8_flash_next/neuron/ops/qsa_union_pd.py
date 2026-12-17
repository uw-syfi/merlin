"""The P/D prefill engine's sparse QSA prefill back over 10-row tile unions (plan 45): glue, launches, the host
oracle, the startup self-test and the bench's mask generators.

`qsa_union_pd_nki` holds the kernels (see its docstring): plan 19's union prep, a per-program flat trip stream with the
selection as a per-trip 0 / 1 tile (`qsa_union_plan_pd`) and the attention (`qsa_union_attn_pd`), whose trip adds
the mask into the Q.K^T PSUM group with a K = 11 matmul. Numerics are the masked scan's (`qsa_sharded_masked_nki`):
bf16 Q.K^T / P.V operands, fp32 PSUM and statistics (visible logits bitwise the scan's), p rounded to bf16 at the
running max, online softmax per KT-key trip, and the same (o, m, l) contract written in the scan's layout, merged by
the unchanged `qsa_sharded._merge`.

Layout: one KV head of 12 query heads per rank, its context split over `shards` ranks (kv_shards; the P/D prefill
engine runs TP4 with shards 2, the colocated AGENTX_2CHIP TP8 with shards 4). Local group lg of shard s is global
group (lg // 8) 8 shards + 8 s + lg % 8. `shards` defaults to `qsa_sharded.KV_SHARDS` (what the engine's module
runs with); the kernels take it as a static shape.

PD_BACK = "union" is the back the stage-2 dispatch would serve ("scan": the masked scan, the named control).
Positions of a chunk are consecutive (prefill: start + arange(T)), which the per-tile position base relies on.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import gdn as G
from . import qsa as Q
from . import qsa_sharded as S

PD_BACK = "union"       # "union": these kernels; "scan": the masked scan (control)
PD_KT = 1024            # keys per trip (1024 or 2048)
PD_BARRIER = True       # union_partials: o / m / l through NKI HBM copies (`union_attn_outputs`; j177)
PD_OUT_BARRIER = True   # union_back: its output through an NKI HBM copy (the region stays bound-check free; round 2)
# the attention's served variant: "pe" (batched K / V row gathers + TensorE K^T) or "full" (K^T by indirect DMA
# transposes: j193 6.07 vs 5.46 ms at 2048 x 100k, its compute-only form no faster, so not served);
# QSA_UNION_PD_VARIANT overrides it
PD_VARIANT = os.environ.get("QSA_UNION_PD_VARIANT", "pe")
TR, HQ, PR, D = 10, 12, 120, 256
MF, KMAX = 4, 5136      # qsa_union_pd_nki.MF / KMAX
RINGS = {1024: 4, 2048: 2}   # qsa_union_pd_nki.RINGS: trips per iteration by KT
KERNELS = ("qsa_union_prep_pd", "qsa_union_plan_pd", "qsa_union_attn_pd")
VARIANTS = {"full": 1, "nodma": 2, "gather": 3, "slots": 4, "pe": 5}  # qsa_union_attn_pd's variant shape [b, v]
# the attention's store form (variant shape [b, v]; every trip stores, non-final trips to a sink row past the tiles,
# every DMA at oob_mode error, except r3 / gskip): "syncpk" (served) a sink row per program, m / l as one transposed
# [2, 120] tile, the sync queue (j205: union back K1024 7.32 ms at 2048 x 100k); "act" = syncpk from the Activation
# queue (j205: the hang's sequence clean twice, 7.74 ms); "actel" = act with m / l per element (10.6 ms); "sink"
# one shared sink row, m / l per element, the sync queue (f26c446: j200 runs the hang's sequence clean, union back
# K1024 13.3 ms at 2048 x 100k); "r3" the kernels as j193 - j198 ran them (non-final stores skipped out of bounds at
# row NTP, gathers at oob_mode skip: the round-3 hang's control, never served); "gskip" sink with the gathers at
# oob_mode skip (never served); QSA_UNION_PD_OOB overrides it for every attention build of the process
OOB_FORMS = {"sink": 1, "r3": 2, "gskip": 3, "act": 4, "actel": 5, "syncpk": 6}
PD_OOB = os.environ.get("QSA_UNION_PD_OOB", "syncpk")


def _make_kernels():
    """{name: wrap_nki(nki.jit()(kernel))}; {} on a CPU-only host. Built at import time (defining an nki.jit kernel
    while dynamo traces fails)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_union_pd_nki as UK
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    return {n: wrap_nki(nki.jit()(getattr(UK, n))) for n in KERNELS}


_JIT = _make_kernels()


def union_kernels(grid: int = 2) -> dict:
    """{name: launcher on the LNC2 grid} of the device kernels."""
    if not _JIT:
        raise RuntimeError("qsa_union_pd: the NKI kernels need nki and libtorch_neuronx_lite (device image)")
    return {n: k[grid] for n, k in _JIT.items()}


# ----------------------------------------------------------------------------- geometry (mirrors the kernel file)
def prep_geometry(T: int, NL: int):
    """`qsa_union_pd_nki.prep_geometry` without importing nki: (NT, NTP, K, RT)."""
    NT = (T + TR - 1) // TR
    NTP = NT + NT % 2
    K = min(NL, KMAX)
    return NT, NTP, K, 4 * ((K + 511) // 512 + 1)


def plan_geometry(NTP: int, RT: int, U: int, NSUB: int):
    """`qsa_union_pd_nki.plan_geometry`: (NJ, TMX, NIT, KF)."""
    NJ = NTP // 2
    TMX = RT // NSUB
    nit = (NJ * (TMX - 1) + U - 1) // U + 3
    KF = (nit * U + 127) // 128 * 128
    return NJ, TMX, KF // U, KF


def geom_arg(shards: int, kt: int, device):
    """The plan kernel's static shape operand [shards, U, NSUB] (contents unused)."""
    return torch.zeros(shards, RINGS[kt], kt // 512, dtype=torch.int32, device=device)


def variant_arg(variant: str, device, oob: str | None = None):
    """The attention's static shape operand [b, v] (contents unused): b the out-of-bounds form (`OOB_FORMS`, None:
    PD_OOB), v the variant (`VARIANTS`)."""
    return torch.zeros(OOB_FORMS[oob or PD_OOB], VARIANTS[variant], dtype=torch.int32, device=device)


# ----------------------------------------------------------------------------- local addressing for any shard count
def local_group_ids_ks(n_local: int, shard, shards: int, device="cpu"):
    lg = torch.arange(n_local, device=device)
    return (lg // 8) * (8 * shards) + shard.view(1).long().to(device) * 8 + lg % 8


def local_positions_ks(n_tok: int, shard, shards: int, device="cpu"):
    lt = torch.arange(n_tok, device=device)
    j = (lt // Q.BLOCK_SIZE) * shards + shard.view(1).long().to(device)
    return j * Q.BLOCK_SIZE + lt % Q.BLOCK_SIZE


def open_group_local_ks(positions, shard, shards: int):
    """positions [B, Tq] -> fp32 [B, Tq, 1]: the row's open group as a local index on this shard, -1 when another
    shard owns it (`qsa_sharded.open_group_local` for any shard count)."""
    gid = (positions.long() + 1) // Q.RATIO
    og_local, owner = (gid // (8 * shards)) * 8 + gid % 8, (gid // 8) % shards
    mine = owner == shard.view(1, 1).long().to(owner.device)
    return torch.where(mine, og_local, torch.full_like(og_local, -1)).to(torch.float32)[..., None]


def group_bias_ks(sel, positions, shard, shards: int):
    """bool [Tq, NL] selection (complete visible groups) -> the front's group bias [Tq, NL] bf16 (0 selected or the
    row's open group on its owner, else GROUP_BIAS)."""
    Tq = sel.shape[0]
    return S.group_bias(sel.view(1, Tq, -1), open_group_local_ks(positions.view(1, Tq), shard, shards))[0]


# ----------------------------------------------------------------------------- glue and launches
def union_glue(q12, lbt, positions, gmask, shard, shards: int | None = None):
    """The kernels' torch operands for q12 [Tq, 12, D] (the KV head's gathered q), lbt [1, LB], positions [1, Tq]
    (consecutive) and gmask (bool group mask or the front's group bias): gb [Tq, NL] bf16, lbt [1, LB] int32, q
    [NTP, 120 * 256] bf16 (scaled by 1/16, zero rows past Tq; tile t = rows 10 t .. 10 t + 9) and pbase [1, 1] fp32
    (prel of row 0: position - 32 * shard)."""
    shards = shards or S.KV_SHARDS
    Tq, H, Dh = q12.shape
    NL = lbt.shape[-1] * 8
    _, NTP, _, _ = prep_geometry(Tq, NL)
    if gmask.dtype == torch.bool:
        gmask = S.group_bias(gmask.reshape(1, Tq, NL), open_group_local_ks(positions.view(1, Tq), shard, shards))
    gb = gmask.reshape(Tq, NL).to(torch.bfloat16)
    qs = (q12 * (1.0 / math.sqrt(Dh))).to(q12.dtype)                     # 1/16: exact in bf16
    pad = NTP * TR - Tq
    if pad:
        qs = torch.cat([qs, torch.zeros(pad, H, Dh, dtype=qs.dtype, device=qs.device)], 0)
    p0 = positions.reshape(-1)[:1].to(torch.int32)
    pbase = (p0 - shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE).to(torch.float32).view(1, 1)  # exact (< 2^24)
    return gb.contiguous(), lbt.reshape(1, -1).to(torch.int32).contiguous(), qs.reshape(NTP, PR * Dh), pbase


def union_attn_outputs(o, m, l, Tq: int, barrier: bool = PD_BARRIER):
    """The attention's o [NTP + s, 120 * 256], m, l [NTP + s, 120] (s sink rows) -> o [Tq, 12, D], m, l [Tq, 12]: dense
    prefixes.
    barrier (device): each through an NKI HBM->HBM copy (`gdn.fusion_barrier`), so the merge reads dense buffers.
    j177: without it neuronx-cc fused the merge's reads of the prefix views into per-element DMA (union_merge
    11.0 ms at T 2048, the scan's merge <= 0.8 ms), and the union back region (kernels + merge in one NEFF) hung
    on every rank (execution timeout); plan 23's j138 / 89cbbef the same."""
    o, m, l = o.view(-1, HQ, D)[:Tq], m.view(-1, HQ)[:Tq], l.view(-1, HQ)[:Tq]
    if barrier and G._HBM_COPY is not None and o.device.type != "cpu":
        o, m, l = (G.fusion_barrier(t) for t in (o, m, l))
    return o, m, l


def union_kernel_outputs(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards: int | None = None,
                         kt: int = PD_KT, kernels=None, variant: str | None = None, oob: str | None = None):
    """glue + prep + plan + attention: the kernel's o [NTP + s, 120 * 256], m, l [NTP + s, 120] (fp32; rows past Tq
    of tiles 0 .. NTP - 1 empty: m = NEG, l = o = 0; rows NTP .. the kernel's sink rows, garbage: s = 2 for the
    per-program forms act / actel / syncpk, 1 for sink / gskip, 0 for r3) for q12 [Tq, 12, D]."""
    shards = shards or S.KV_SHARDS
    K = kernels or union_kernels()
    gb, lb, qx, pbase = union_glue(q12, lbt, positions, gmask, shard, shards)
    rec, ucnt = K["qsa_union_prep_pd"](gb, lb)
    recG, metaF, Vf, n_iter = K["qsa_union_plan_pd"](rec, ucnt, pbase, geom_arg(shards, kt, q12.device))
    return K["qsa_union_attn_pd"](qx, k_pool, v_pool, recG, metaF, Vf, n_iter,
                                  variant_arg(variant or PD_VARIANT, q12.device, oob))


def union_partials(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards: int | None = None, kt: int = PD_KT,
                   kernels=None, variant: str | None = None, oob: str | None = None):
    """The union kernels' per-shard partials (o [Tq, 12, D], m, l [Tq, 12], fp32) for q12 [Tq, 12, D]; variant
    (`VARIANTS`) "pe" (served: batched gathers + TensorE K^T), "full" (K^T by DMA transposes) or "slots" (per-slot
    gathers); oob the store form (`OOB_FORMS`, None: PD_OOB)."""
    o, m, l = union_kernel_outputs(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards, kt, kernels, variant,
                                   oob)
    return union_attn_outputs(o, m, l, q12.shape[0])


def union_back(q, cache, lbt, positions, gmask, shard, ag, rs, shards: int | None = None, kt: int = PD_KT,
               out_barrier: bool = PD_OUT_BARRIER, variant: str | None = None):
    """Sparse prefill back over tile unions, then the scan's fp32 LSE merge (`qsa_sharded._merge`, unchanged): the
    signature and output of `qsa_sharded.attention_masked_nki` plus `shards`. q [1, Tq, hl, D] -> [1, Tq, hl, D].

    The merge runs on the kernel's padded rows ((NTP + s) * 10 with the s sink rows: views of its outputs, no prefix
    slice for neuronx-cc to fuse into the merge's reads, so no o / m / l copies; the merge is row-wise, so the sinks'
    garbage stays in rows past Tq) and its output is cut to Tq. out_barrier (device): that
    output goes through an NKI HBM copy (`gdn.fusion_barrier`) so the caller's gate / o_proj cannot fuse with the
    merge's l division: fused, neuronx-cc lowers it with indirect memcpys and marks the NEFF
    `neff_feature_indirect_memcpy_bound_check` (not the hang's cause: j193 ran the fused region in a fresh process).
    The round-3 hang (the odd physical core stopping inside the attention with a sequencer BAD_OPCODE once the
    self-test and the bench pieces had run in the process: j177 / j182 / j193 / j198) is what the attention's sink
    row addresses: its o / m / l stores no longer skip out of bounds (qsa_union_pd_nki's module docstring)."""
    B, Tq, hl, Dh = q.shape
    assert B == 1, "prefill: one request chunk"
    o, m, l = union_kernel_outputs(S._gather_q(q[0], ag), cache["k"], cache["v"], lbt, positions, gmask, shard,
                                   shards, kt, variant=variant)
    return union_merge(o, m, l, Tq, ag, rs, q.dtype, out_barrier).view(B, Tq, hl, Dh)


def union_merge(o, m, l, Tq: int, ag, rs, dtype, out_barrier: bool = PD_OUT_BARRIER):
    """The kernel's padded o / m / l -> this rank's heads [Tq, hl, D] in dtype: `qsa_sharded._merge` on all of their
    rows ((NTP + s) * 10 with the s sink rows, views), cut to Tq, then (device, out_barrier) an NKI HBM copy
    (`union_back`)."""
    N = o.shape[0] * TR
    out = S._merge(m.view(N, HQ), l.view(N, HQ), o.view(N, HQ, D), ag, rs)[:Tq].to(dtype)  # [Tq, hl, D]
    if out_barrier and G._HBM_COPY is not None and out.device.type != "cpu":
        out = G.fusion_barrier(out)
    return out


# ----------------------------------------------------------------------------- host oracle
def sparse_partials_ref(q12, Kf, Vf, gmask, positions, shard, shards: int, chunk: int = 64):
    """Host fp32 reference of one shard's sparse-prefill partials over the selected tokens only (`attention_masked`'s
    token mask for any shard count: the selected local groups whole, the row's open group as its causal tail on its
    owner), for q12 [Tq, 12, D], the rank's own K / V tokens Kf, Vf [S, D] (local order, fp32) and gmask (bool or
    the front's bias). -> m, l [Tq, 12], o [Tq, 12, D] (`qsa_sharded._partial`: p rounded to bf16 at the row's
    global max). Cost scales with the selection, not with S."""
    Tq = q12.shape[0]
    Sn = Kf.shape[0]
    NL = Sn // Q.RATIO
    pos = positions.reshape(Tq).long()
    og = open_group_local_ks(positions.view(1, Tq), shard, shards).view(Tq).long()
    og = torch.where(og < NL, og, torch.full_like(og, -1))
    gm = gmask.reshape(Tq, NL)
    sel = gm.clone() if gm.dtype == torch.bool else (gm == 0)
    rows = torch.arange(Tq)
    sel[rows[og >= 0], og[og >= 0]] = False                             # the open group: its tail below
    gpos = local_positions_ks(Sn, shard, shards)
    ms, ls, os_ = [], [], []
    for i in range(0, Tq, chunk):
        j = min(Tq, i + chunk)
        idx = []
        for r in range(i, j):
            g = sel[r].nonzero().flatten()
            t = (g[:, None] * Q.RATIO + torch.arange(Q.RATIO)[None, :]).flatten()
            if og[r] >= 0:
                tl = og[r] * Q.RATIO + torch.arange(Q.RATIO)
                t = torch.cat([t, tl[gpos[tl] <= pos[r]]])
            idx.append(t)
        W = max(1, max(len(t) for t in idx))
        I = torch.zeros(j - i, W, dtype=torch.long)
        M = torch.zeros(j - i, W, dtype=torch.bool)
        for k, t in enumerate(idx):
            I[k, :len(t)] = t
            M[k, :len(t)] = True
        m, l, o = S._partial(q12[i:j], Kf[I], Vf[I], M)
        ms.append(m), ls.append(l), os_.append(o)
    return S._cat(ms), S._cat(ls), S._cat(os_)


UNION_TOL = {"rel_l2": 3e-3, "m_abs": 1e-3, "l_rel": 1e-3}


def partials_stats(o, m, l, ro, rm, rl) -> dict:
    """Kernel partials (o, m, l) against reference ones: rel-L2 of o / l, max |m| and relative l error over rows with
    a key in the reference, rows without one, rows whose having a key differs."""
    ok = rl > 0
    on, kn = ro / rl.clamp_min(1e-30)[..., None], o / l.clamp_min(1e-30)[..., None]
    base = {"empty": int((~ok).sum()), "key_rows_differ": int(((l > 0) != ok).sum()),
            "finite": bool(torch.isfinite(kn).all())}
    if not bool(ok.any()):
        return {"rel_l2": 0.0, "m_abs": 0.0, "l_rel": 0.0, **base}
    return {"rel_l2": float((kn - on)[ok].norm() / on[ok].norm().clamp_min(1e-30)),
            "m_abs": float((m - rm)[ok].abs().max()), "l_rel": float(((l - rl) / rl.clamp_min(1e-30))[ok].abs().max()),
            **base}


def check_partials(o, m, l, ro, rm, rl, what: str) -> dict:
    """`partials_stats` against UNION_TOL plus the empty-row contract (m <= -1e28, l = o = 0); raises RuntimeError
    with both sides on a mismatch."""
    st = partials_stats(o, m, l, ro, rm, rl)
    if not all(st[k] <= v for k, v in UNION_TOL.items()) or not st["finite"] or st["key_rows_differ"]:
        bad = (~torch.isclose(o, ro, rtol=1e-2, atol=1e-2)).any(-1).nonzero()[:4].tolist()
        raise RuntimeError(f"qsa union pd self-test failed ({what}): {st}, tolerance {UNION_TOL}; first bad (row, "
                           f"head) {bad}; kernel m {m.flatten()[:4].tolist()} l {l.flatten()[:4].tolist()}, reference "
                           f"m {rm.flatten()[:4].tolist()} l {rl.flatten()[:4].tolist()}")
    e = ~(rl > 0)
    if not (bool((m[e] <= -1e28).all()) and float(l[e].abs().sum()) == 0.0 and float(o[e].abs().sum()) == 0.0):
        raise RuntimeError(f"qsa union pd self-test failed ({what}, empty rows): kernel m {m[e][:4].tolist()}, |l| "
                           f"{float(l[e].abs().sum())}, |o| {float(o[e].abs().sum())}; reference m = -1e30, l = o = 0")
    return st


# ----------------------------------------------------------------------------- selections
def union_selection(positions, shard, NL: int, shards: int, seed: int = 7):
    """Adversarial causal group masks [Tq, NL] bool (the open groups not included: the bias adds them). Only complete
    visible groups (4 gid + 3 <= p) are selected, at most 512 per row. Tile 0 (rows 0-9): nothing (open groups only,
    rows whose open group is on another shard see nothing); tile 1: disjoint sets of up to 512 groups per row (the
    largest union, 10 x 512 when visible); tile 2: one 512-group set on every row; tile 3: a single group on every
    row; other rows by r % 6: 0 the most recent 512 visible groups, 1 a random 512, 2 a random 64, 3 nothing, 4 the
    first 8 and last 8 visible, 5 the previous row's."""
    g = torch.Generator().manual_seed(seed)
    Tq = positions.numel()
    pos = positions.reshape(Tq).long()
    gid = local_group_ids_ks(NL, shard, shards).long()                   # increasing in the local index
    nv = (4 * gid[None, :] + 3 <= pos[:, None]).sum(-1)                  # visible complete groups per row
    sel = torch.zeros(Tq, NL, dtype=torch.bool)
    ar = torch.arange(NL)
    for r in range(Tq):
        n = int(nv[r])
        if n == 0:
            continue
        t, k = divmod(r, 10)
        if t == 0:
            continue
        if t == 1:
            sel[r, ar[k::10][:512]] = True
        elif t == 2:
            sel[r, torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1))[:512]] = True
        elif t == 3:
            sel[r, n // 2] = True
        else:
            c = r % 6
            if c == 0:
                sel[r, max(0, n - 512):n] = True
            elif c == 1:
                sel[r, torch.randperm(n, generator=g)[:512]] = True
            elif c == 2:
                sel[r, torch.randperm(n, generator=g)[:64]] = True
            elif c == 4:
                sel[r, :min(8, n)] = True
                sel[r, max(0, n - 8):n] = True
            elif c == 5:
                sel[r] = sel[r - 1]
        sel[r, n:] = False
    return sel


U10_J94 = 1065.0         # mean 10-row union of j94's real masks at kv_shards 2, end 90,112 (plan 45's re-shard)
U10_EXP = 0.115          # U_10 grows as end^0.115 (j94 at 90,112 and 204,800)
U10_SIGMA = 0.2          # lognormal spread of the per-tile union (j94: p90 / mean ~1.26)


def fitted_selection(T: int, end: int, shard: int, shards: int, NL: int, seed: int = 11, per_row: int = 256,
                     scale: float = 1.0):
    """Synthetic causal masks [T, NL] bool fitted to j94's kv_shards 2 union curve: per 10-row tile a target union
    U_t ~ lognormal(mean U10_J94 (end / 90,112)^U10_EXP, sigma U10_SIGMA), a pool W_t of visible groups sized so
    that 10 rows drawing `per_row` groups uniformly from it cover U_t, and each row's selection drawn from W_t (rows
    from consecutive positions end - T .. end - 1). The kernels' cost depends on the per-tile unions, which this
    matches; not on which groups. scale: multiplies the target union (2: a random-scores worst case)."""
    rng = np.random.default_rng(seed + 7919 * shard + end)
    pos = np.arange(end - T, end)
    lg = np.arange(NL)
    gid = (lg // 8) * (8 * shards) + 8 * shard + lg % 8
    mean = scale * U10_J94 * (end / 90112.0) ** U10_EXP
    mu = math.log(mean) - U10_SIGMA ** 2 / 2
    sel = np.zeros((T, NL), dtype=bool)
    for t in range((T + TR - 1) // TR):
        r0, r1 = t * TR, min(T, t * TR + TR)
        nvis = int((4 * gid + 3 <= pos[r0]).sum())
        k = min(per_row, nvis)
        if k == 0:
            continue
        target = min(float(np.exp(mu + U10_SIGMA * rng.standard_normal())), float(nvis))
        lo, hi = float(k), float(max(nvis, k))                       # pool size w: w (1 - (1 - k / w)^10) = target
        for _ in range(40):
            w = 0.5 * (lo + hi)
            if w * (1 - (1 - k / w) ** (r1 - r0)) < target:
                lo = w
            else:
                hi = w
        W = rng.choice(nvis, size=max(k, min(nvis, int(round(hi)))), replace=False)
        for r in range(r0, r1):
            sel[r, rng.choice(W, size=k, replace=False)] = True
    return torch.from_numpy(sel)


def reshard_ks4_to_ks2(bits4: dict, s2: int, NL4: int):
    """j94's masks at kv_shards 4 (bool [T, NL4] per ks4 shard) -> kv_shards 2 shard s2 (bool [T, 2 NL4]): ks2
    shard s2 owns the blocks of ks4 shards s2 and s2 + 2; ks4 local group lg4 of shard s4 is global block
    j = 4 (lg4 // 8) + s4, which is ks2 local group (j // 2) 8 + lg4 % 8."""
    T = next(iter(bits4.values())).shape[0]
    out = np.zeros((T, 2 * NL4), dtype=bool)
    lg4 = np.arange(NL4)
    for s4 in (s2, s2 + 2):
        j = 4 * (lg4 // 8) + s4
        out[:, (j // 2) * 8 + lg4 % 8] = bits4[s4]
    return out


def j94_masks_ks2(path, end: int, s2: int):
    """j94's layer-3 group-bias zeros re-sharded to kv_shards 2 shard s2: (bool [T, NL2] incl. open groups, start,
    C)."""
    f = np.load(path)
    b4 = {s: np.unpackbits(f[f"e{end}_s{s}_L3"], axis=-1, bitorder="big").astype(bool) for s in range(4)}
    NL4 = b4[0].shape[1]
    return reshard_ks4_to_ks2(b4, s2, NL4), int(f[f"e{end}_start"]), int(f[f"e{end}_C"])


# ----------------------------------------------------------------------------- self-test
def _pack_mask(sel):
    """bool [T, NL] -> uint8 [T, NL / 8], bit j of byte i = column 8 i + j (the self-test's compact device input)."""
    T, NL = sel.shape
    w = (1 << torch.arange(8, dtype=torch.int32)).view(1, 1, 8)
    return (sel.view(T, NL // 8, 8).to(torch.int32) * w).sum(-1).to(torch.uint8)


def _unpack_bias(bits):
    """uint8 [T, NL / 8] (`_pack_mask`) -> the group bias [T, NL] bf16 (0 selected, GROUP_BIAS else), in-graph with
    shifts, masks and arithmetic only (no bool compares: neuronx-cc NCC_IRAC901)."""
    T, W = bits.shape
    x = bits.to(torch.int32)
    b = torch.stack([torch.bitwise_and(torch.bitwise_right_shift(x, j), 1) for j in range(8)], dim=-1)
    return ((1 - b).to(torch.float32) * S.GROUP_BIAS).to(torch.bfloat16).view(T, W * 8)


SELF_TEST_SHAPES = ((2048, 131072), (128, 65536))


def union_pd_self_test(device, shapes=SELF_TEST_SHAPES, shards: int = 2, kts=(PD_KT,), compile_fn=None, log=print,
                       cache=None, variant: str | None = None, oob: str | None = None) -> dict:
    """Device startup check of the union back (prep, plan and attention at each KT of `kts`) at each (T, C) of
    `shapes` against the host fp32 reference (`sparse_partials_ref`) on adversarial causal selections
    (`union_selection`: an empty tile union on the shard, the largest union (10 disjoint 512-group sets), one 512-set
    on every row, a single group per row, rows with 512 / 64 / no groups, open groups only, the previous row's set), a
    chunk at the bucket's end on shard 1 and an unaligned one on shard 0, the pool's last block and repeated blocks in
    the table. Per shape: o / l within rel-L2 UNION_TOL["rel_l2"], m within UNION_TOL["m_abs"], l within
    UNION_TOL["l_rel"] relative; a row with nothing visible: m <= -1e28, l = o = 0. cache: one layer's QSA pools
    (device, empty: filled on the device, read back for the reference and zeroed again); None: pools of its own. The
    device inputs are the pools, q (bf16) and the selection as bits (a compiled region keeps its inputs alive).
    variant / oob: the attention's build (None: PD_VARIANT / PD_OOB; the P/D engine passes its fixed build,
    `qsa_sharded.union_pd_self_test`). Raises RuntimeError with both sides on a mismatch; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    g = torch.Generator().manual_seed(2468)
    engine_pool = cache is not None
    if not engine_pool:
        cache = Q.new_cache(max(C // (Q.BLOCK_SIZE * shards) for _, C in shapes) + 97, 1, device=device)
    dv = {k: cache[k] for k in ("k", "v", "comp")}
    nblk = dv["k"].shape[0]
    S._fill_pools(dv, compile_fn)
    host = {k: dv[k].cpu() for k in ("k", "v")}
    stats = {}
    runs = {}
    for kt in kts:
        def dev_fn(q12, k, v, lbt, pos, bits, shard, kt=kt):
            return union_partials(q12, k, v, lbt, pos, _unpack_bias(bits), shard, shards, kt, variant=variant,
                                  oob=oob)
        runs[kt] = cf(dev_fn)
    for n, (T, C) in enumerate(shapes):
        NL, LB = C // (Q.RATIO * shards), C // (Q.BLOCK_SIZE * shards)
        shard = torch.tensor([1 if n % 2 == 0 else 0], dtype=torch.int64)
        start = C - T if n % 2 == 0 else C - T - 1003
        pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
        lbt[0, 1::7] = lbt[0, 0]                                         # repeated blocks
        lbt[0, LB // 2] = nblk - 1                                       # the pool's last block
        sel = union_selection(pos, shard, NL, shards, seed=T + C)
        gb = group_bias_ks(sel, pos, shard, shards)
        q12 = (torch.randn(T, HQ, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
        Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
        Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
        rm, rl, ro = sparse_partials_ref(q12, Kf, Vf, gb, pos, shard, shards)
        for kt, run in runs.items():
            o, m, l = (t.cpu() for t in run(q12.to(device), dv["k"], dv["v"], lbt.to(device), pos.to(device),
                                             _pack_mask(gb == 0).to(device), shard.to(device)))
            stats[f"{T}x{C}_kt{kt}"] = check_partials(o, m, l, ro, rm, rl, f"T {T}, C {C}, shards {shards}, KT {kt}")
    if engine_pool:  # hand the engine its pools back as allocated: all zero
        S._fill_pools(dv, compile_fn, zero=True)
        if any(bool(t.cpu().any()) for t in dv.values()):
            raise RuntimeError("qsa union pd self-test: the engine's QSA pools are not zero after the test")
    log(f"qsa union pd self-test passed (shards {shards}, {nblk}-block {'engine' if engine_pool else 'test'} pools): "
        f"{stats}")
    return stats
