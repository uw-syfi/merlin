"""Clean-Slate V2.5 QSA prefill kernels' glue (PD_PREFILL_4C: TP4, kv_shards=2, LNC2), pure-PyTorch oracles, and
start-up self-tests.

The P/D prefill engine serves these kernels (`qsa_prefill_v2_nki.py`) through the V2.7 hybrid wrapper
(`qsa_prefill_v27.py`: qsa_front / qsa_back "chunk_v27"):

  Front:
    `K_SA_V2` (`qsa_prefill_v2_scores_topk`, C = 16k): fused context-true dynamic `comp_pool` SWDGE gather + FP32
    indexer scores (`CHUNK_G = 4096`) + ONE-SHOT `K_A'`-style top-768 over ONLY this rank's T/2 rows, bounded by batch
    `n_chunks` (identical on both LNC2 cores -> B08 safe) and zero fallback on short (`nvl <= 512`) rows; then the
    `"kv"` all-gather (`cand_all [2*T, 512]`) -> `K_B2_EMIT_V2` (`qsa_prefill_v2_count_emit`) -> `"tp"` all-gather
    (`sel_gid [1, T, 512]` int32). The geometry helpers below (`build_lbt_col`, `build_front_v2_aux`) feed it.

  Union back (single pass up to C = 262,144: `union_kernel_outputs_v2`):
    1. `v2_back_glue` (pre-scaled Q padded to `NTP` 10-row tiles + `pbase [1, W]`).
    2. `K_PREP_V2` (`qsa_prefill_v2_union_prep`): 128-partition single-pass union directly from `sel_gid [T, 512]`,
       fusing pad-row masking (`pos < seq_end[w]`) and open-group injection -> 3-field `rec (row, lg, word)`; split
       between the two TP ranks of a kv_shard (plan 104, `union_prep_pair_trim`: each rank's fast pass on its KV
       head's half of the windows, one TP all-gather, the exact fallback on both ranks).
    3. `K_PLAN_V2` (`qsa_prefill_v2_union_plan`): single-pass 262k flat U=4, UN=8 trip planner -> `recG, metaF, Vf`.
    4. `K_ATTN_V2`: rev 8 (`qsa_prefill_v2_union_attn`: flat single-loop U=4, UN=8 attention, 4 MiB batched SWDGE
       gathers, 2-ahead recG prefetch, K=11 Rep bias matmul directly into PSUM, direct PSUM max/exp, per-program sink
       rows `NTP + pid`, `oob_mode=error` everywhere) served as its stq revision (plan 138, `qsa_back_stq_nki`: 4-slot
       o_run / mlT store rings, m and l packed into one output with one store per trip), bit for bit rev 8 on
       (o, m, l) after `unpack_ml`.
"""

from __future__ import annotations

import math

import torch

from . import qsa as Q
from . import qsa_sharded as S

PMAX = 128
GPB = 8
TOPK = 512
BPC_STREAM = 4
CHUNK_G = BPC_STREAM * PMAX * GPB  # 4096 local groups per dynamic chunk (MAX_CH <= 8 at 262k)
MAX_NL_V2 = 32768                  # 262,144 tokens at kv_shards = 2 in ONE pass
TR, HQ, PR, D = 10, 12, 120, 256
NTOK = 4
GW = NTOK * D
KMAX_V2 = 5136
K2_FAST_V2 = 2048  # qsa_prefill_v2_nki.K2_FAST_V2: K_PREP_V2's fast-path Sort-2 k (plan 104 trim's packet rows)
REC_FIELDS = 3
PADROW = (1 << 24) - 1
SPT_ATTN = 256
KT_ATTN = 1024
INVALID_GID = -1
NEG = -1.0e30
TIE_EPS = 1.0e-30
MASKED = -(2.0 ** 100)


def _make_v2_kernels():
    """Build {name: wrap_nki(nki.jit(kernel))} at import time; {} on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_prefill_v2_nki as V2K
    except ImportError:
        return {}
    from . import qsa_back_stq_nki as STQ  # plan 138: K_ATTN_V2's stq revision (its own module: own source salt)
    from . import qsa_prefill_v2_pair_nki as V2P  # plan 104: K_PREP_V2's pair trim (its own module)

    return {
        "scores_topk": wrap_nki(nki.jit(V2K.qsa_prefill_v2_scores_topk)),
        "count_emit": wrap_nki(nki.jit(V2K.qsa_prefill_v2_count_emit)),
        "union_prep": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_prep)),
        "union_plan": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_plan)),
        "union_attn": wrap_nki(nki.jit(V2K.qsa_prefill_v2_union_attn)),
        "union_attn_stq": wrap_nki(nki.jit(STQ.qsa_prefill_v2_union_attn_stq)),
        "union_prep_fast": wrap_nki(nki.jit(V2P.qsa_prefill_v2_union_prep_fast)),
        "union_prep_fb": wrap_nki(nki.jit(V2P.qsa_prefill_v2_union_prep_fb)),
    }


_JIT_V2 = _make_v2_kernels()
_TEST_KERNELS: dict | None = None  # optional test override (e.g. NkiCpuVerifier or nki.simulate)


def _v2_kernel(name: str, kernels: dict | None = None):
    if kernels is not None and name in kernels:
        return kernels[name]
    if _TEST_KERNELS is not None and name in _TEST_KERNELS:
        return _TEST_KERNELS[name]
    kern = _JIT_V2.get(name)
    if kern is None:
        raise RuntimeError(
            f"QSA prefill V2 kernel {name!r} needs nki / libtorch_neuronx_lite (or pass `kernels=` on CPU)"
        )
    return kern[S.FRONT_PROGRAMS]


def unpack_ml(mlo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan 138: the stq revision's packed rows `mlo [NTP + 2, 2 * 120]` (row t = [m | l] of tile t) -> rev 8's
    (m [NTP + 2, 120], l [NTP + 2, 120]), each contiguous (on the device two strided copies of 200 KB at T = 4096)."""
    return mlo[:, :PR].contiguous(), mlo[:, PR:].contiguous()


def v2_geometry(T: int, W: int) -> tuple[int, int, int, int]:
    """(Tw, NTw, NTw_p, NTP): rows per window, 10-row tiles per window, tiles/window padded only if W*NTw is odd,
    and total even tile count NTP = W * NTw_p."""
    if W < 1 or T % W != 0:
        raise ValueError(f"v2_geometry: T={T} must be divisible by W={W}")
    Tw = T // W
    NTw = (Tw + TR - 1) // TR
    NTw_p = NTw if (W * NTw) % 2 == 0 else (NTw + 1)
    return Tw, NTw, NTw_p, W * NTw_p


def v2_prep_geometry(T: int, W: int, NL: int) -> tuple[int, int, int]:
    """(NTP, K_OUT, RT): even tile count, compacted slots per tile (<= NL), 128-slot rec rows per tile."""
    _, _, _, NTP = v2_geometry(T, W)
    K_OUT = min(NL, KMAX_V2)
    RT = 4 * ((K_OUT + 4 * PMAX - 1) // (4 * PMAX) + 1)
    return NTP, K_OUT, RT


def prefill_v2_ok(T: int, window: int, NL: int) -> bool:
    """True if V2 front & back support (T, window, NL) at kv_shards = 2."""
    if S.KV_SHARDS != 2 or window <= 0 or T <= 0 or T % window != 0 or T % 8 != 0:
        return False
    NL_eff = max(NL, 1024)
    if NL_eff > MAX_NL_V2 or NL_eff % 1024 != 0:
        return False
    if NL_eff > 2048 and (NL_eff % CHUNK_G != 0 or ((NL_eff // CHUNK_G) & ((NL_eff // CHUNK_G) - 1)) != 0):
        return False
    LB = NL_eff // GPB
    cw = min(LB, 512)
    if LB % cw != 0 or (cw & (cw - 1)) != 0:
        return False
    _, _, _, NTP = v2_geometry(T, T // window)
    if NTP // 2 > 512:  # K_PLAN_V2 rev 2 block-chunks NJ <= 512 (covers T=4096 W=8 NJ=208 & T=8192 NJ=416!)
        return False
    Th = T // 2
    nprog = S.FRONT_PROGRAMS
    if Th % nprog != 0:
        return False
    Thp = Th // nprog
    RB = min(PMAX, Thp, window)
    if RB <= 0 or RB % 8 != 0 or Thp % RB != 0 or window % RB != 0:
        return False
    if not (Thp % window == 0 or window % Thp == 0):
        return False
    RQ = T // 4
    if RQ % nprog != 0:
        return False
    Pp = RQ // nprog
    RB2 = min(PMAX, Pp)
    return RB2 > 0 and RB2 % 8 == 0 and Pp % RB2 == 0


def _pad_lbt_min(block_table: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Ensure block_table [W, LB] has LB >= 128 (NL >= 1024) by appending NULL block 0 if C = 4096."""
    lbt = block_table.to(torch.int32).contiguous()
    if lbt.dim() == 1:
        lbt = lbt.unsqueeze(0)
    W, LB = lbt.shape
    if LB < PMAX:
        pad = torch.zeros((W, PMAX - LB), dtype=torch.int32, device=lbt.device)
        lbt = torch.cat([lbt, pad], dim=1)
    return lbt, lbt.shape[1] * GPB


def build_lbt_col(block_table: torch.Tensor) -> torch.Tensor:
    """[W, LB] int32 -> lbt_col [W, MAX_CH, 128, BPC] int32 for `qsa_prefill_v2_scores_topk`.
    NL <= 2048: MAX_CH = 1, BPC in {1, 2}. NL > 2048: BPC = 4, MAX_CH = NL // 4096 in {2, 4, 8}."""
    lbt, NL = _pad_lbt_min(block_table)
    W, LB = lbt.shape
    if NL <= 2048:
        bpc = LB // PMAX
        return lbt.reshape(W, 1, bpc, PMAX).transpose(-1, -2).contiguous()
    blk_ch = BPC_STREAM * PMAX  # 512 blocks = 4096 groups per chunk
    max_ch = (LB + blk_ch - 1) // blk_ch
    tot = max_ch * blk_ch
    if tot != LB:
        pad = torch.zeros((W, tot - LB), dtype=torch.int32, device=lbt.device)
        lbt = torch.cat([lbt, pad], dim=1)
    return lbt.reshape(W, max_ch, BPC_STREAM, PMAX).transpose(-1, -2).contiguous()


def build_front_v2_aux(positions: torch.Tensor, seq_end: torch.Tensor | None, shard: torch.Tensor,
                       NL: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build K_SA_V2's aux [T, 4] fp32 (nvl, 8*s, 0, 0) and context-true dynamic n_chunks [1, 1] int32.
    - Padded rows (`pos >= seq_end[w]`) get `nvl = 0.0` so they take the zero-fallback short path and never inflate
      `n_chunks`.
    - `n_chunks` is computed from the global max visible local group across all real rows of all windows (upper-bounded
      identically across both shards and both LNC2 cores -> B08 safe, zero cross-rank skew at `ag_kv`)."""
    pos = positions.reshape(-1)
    T = pos.shape[0]
    Tw = T // W
    dev = pos.device
    V = (pos.long() + 1) // Q.RATIO  # complete visible global groups per row
    if seq_end is not None:
        se_row = seq_end.reshape(W, 1).expand(W, Tw).reshape(T).long()
        real = pos.long() < se_row
        V = torch.where(real, V, torch.zeros_like(V))
    s = shard.reshape(1).long()
    nvl = (V // (GPB * 2)) * GPB + (V % (GPB * 2) - s * GPB).clamp(0, GPB)
    nvl = nvl.clamp(0, NL).to(torch.float32).reshape(T, 1)
    s8 = (s * GPB).to(torch.float32).reshape(1, 1).expand(T, 1)
    z = torch.zeros((T, 1), dtype=torch.float32, device=dev)
    aux = torch.cat([nvl, s8, z, z], dim=-1).contiguous()

    if NL <= 2048:
        n_chunks = torch.ones((1, 1), dtype=torch.int32, device=dev)
    else:
        max_ch = (NL + CHUNK_G - 1) // CHUNK_G
        # Identical upper bound across shards 0 and 1: ceil(V_max / 16) * 8 >= nvl(V_max, s) for s in {0, 1}
        v_max = V.max().clamp(min=0)
        nvl_upper = ((v_max + 15) // 16) * GPB
        nvl_upper = nvl_upper.clamp(max=NL)
        n_chunks = ((nvl_upper + CHUNK_G - 1) // CHUNK_G).clamp(1, max_ch).to(torch.int32).reshape(1, 1).contiguous()
    return aux, n_chunks


# --------------------------------------------------------------------------------------------- Back V2
def v2_back_glue(q12: torch.Tensor, positions: torch.Tensor, shard: torch.Tensor, W: int,
                 k_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare K_PLAN_V2 + K_ATTN_V2 inputs:
    q12 [T, 12, 256] bf16, positions [T] int32/int64 (consecutive per window), shard [1] ->
      q_tiles [NTP, 120 * 256] bf16  (pre-scaled by k_scale/16, padded per window to NTw_p 10-row tiles)
      pbase   [1, W] fp32            (start_w - 32 * shard - 10 * w * NTw_p for each window w)."""
    T, H, Dh = q12.shape
    assert H == HQ and Dh == D, (H, Dh)
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, W)
    qs = (q12 * (k_scale / math.sqrt(Dh))).to(q12.dtype)  # 1/16 exact in bf16 when k_scale == 1.0
    pad = NTw_p * TR - Tw
    if pad:
        qs = torch.cat([qs.view(W, Tw, H, Dh), torch.zeros(W, pad, H, Dh, dtype=qs.dtype, device=qs.device)], dim=1)
    q_tiles = qs.reshape(NTP, PR * Dh).contiguous()
    p0 = positions.reshape(W, Tw)[:, 0].to(torch.int32)
    t_off = torch.arange(W, dtype=torch.int32, device=positions.device) * (NTw_p * TR)
    pbase = (p0 - shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE - t_off).to(torch.float32).view(1, W).contiguous()
    return q_tiles, pbase


def v2_real_rows(x: torch.Tensor, T: int, W: int) -> torch.Tensor:
    """Strip per-window tile padding [NTP * 10, ...] -> real window rows [T, ...]."""
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, W)
    return x[:NTP * TR].reshape((W, NTw_p * TR) + tuple(x.shape[1:]))[:, :Tw].reshape((T,) + tuple(x.shape[1:]))


# --------------------------------------------------------------------------------------------- Plan 104: pair prep
def prep_pair_active(ecfg) -> bool:
    """Plan 104 applies to this engine: it serves the V2.7 union back (varlen window prefill, qsa_back 'chunk_v27',
    kv_shards 2) with two KV heads per TP group (tp = 2 * kv_shards), so the two TP ranks that hold the same kv_shard
    (tp 4, kv_shards 2: ranks {4g, 4g + 2} and {4g + 1, 4g + 3}, KV heads 0 and 1) split K_PREP_V2: their union-prep
    inputs are bitwise equal (V2.7's front all-gathers one sel_gid over the TP group; the block table, positions and
    seq_end are the shard's), so each rank runs the fast pass on its KV head's half of the windows
    (`union_prep_pair_trim`). Any other engine keeps the full K_PREP_V2."""
    return bool(getattr(ecfg, "prefill_varlen", "off") == "window" and getattr(ecfg, "kv_shards", 1) == 2
                and ecfg.impls.get("qsa_back") == "chunk_v27" and ecfg.tp == 2 * ecfg.kv_shards)


def prep_pair_trim_ok(T: int, W: int) -> bool:
    """True when the pair split at (T, W) is bit for bit the full K_PREP_V2 call on every rec row K_PLAN_V2 reads.
    K_PREP_V2's window loop (taken when NW % nprog == 0, nprog = 2 LNC2 programs) runs windows w_cnt * 2 + pid and
    max-syncs its per-(window, group) overflow flags between the two programs, i.e. over windows (2k, 2k + 1); no
    other state crosses windows (a tile's records are a function of its window's rows, block table and seq_end). The
    half call (W / 2 windows starting at window h * W / 2) takes the same loop and pairs the same windows iff W / 2 is
    even, and lays its tiles out as the full call's iff NTw_p matches; and the half's overflow mask must fit the
    packet's last row. Shapes where this fails keep the full call."""
    if W < 4 or W % 4 != 0 or T % W != 0:
        return False
    _, _, ntw_p, _ = v2_geometry(T, W)
    return ntw_p == v2_geometry(T // 2, W // 2)[2] and (W // 4) * ((ntw_p + 7) // 8) <= REC_FIELDS * PMAX


def pair_pkt_rows(T: int, W: int, NL: int) -> int:
    """Rows of one rank's trim packet [ROWS, 384] int32 (`qsa_prefill_v2_pair_nki.pair_pkt_geometry`)."""
    NTPh = v2_geometry(T, W)[3] // 2
    R = min(NL, K2_FAST_V2) // PMAX
    E = (NTPh + REC_FIELDS * PMAX - 1) // (REC_FIELDS * PMAX) + 1
    return NTPh * R + E


def pair_slots(tp_rank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(h [1, 1] i32: this rank's half = its KV head, slots [2, 1] i32: the TP all-gather slots of this kv_shard's
    half 0 and half 1) from tp_rank [1] (a runtime tensor: every rank runs the same graph). TP ranks are (KV head,
    shard) major-minor, so half h of shard s sits in slot h * KV_SHARDS + s."""
    tr = tp_rank.reshape(1, 1).to(torch.int32)
    h = torch.div(tr, S.KV_SHARDS, rounding_mode="floor")
    s = tr - h * S.KV_SHARDS
    return h.contiguous(), torch.cat([s, s + S.KV_SHARDS], dim=0).contiguous()


def union_prep_pair_trim(sg_2d, lbt_pad, pos_2d, se, sh_t, tp_rank, gather, kernels: dict | None = None):
    """Plan 104: K_PREP_V2's fast pass on this rank's half (KV head h: windows [h W/2, (h + 1) W/2)) packed as the
    16 rec rows per tile K_PLAN_V2 reads on a fast-path tile + ucnt + the half's overflow mask
    (`qsa_prefill_v2_union_prep_fast`), ONE `gather` (the TP all-gather: [tp * ROWS, 384] in tp-rank order), then
    `qsa_prefill_v2_union_prep_fb`: this shard's two packets (`pair_slots`) into K_PREP_V2's layout + its exact
    fallback re-run for the groups either half flagged, on both ranks -> the full call's (rec [NTP * RT, 384],
    ucnt [NTP, 1]), equal to it on every row K_PLAN_V2 reads."""
    h, slots = pair_slots(tp_rank)
    pkt = _v2_kernel("union_prep_fast", kernels)(sg_2d, lbt_pad, pos_2d, se, sh_t, h)
    return _v2_kernel("union_prep_fb", kernels)(sg_2d, lbt_pad, pos_2d, se, sh_t, gather(pkt), slots)


def union_kernel_outputs_v2(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W: int,
                            kernels: dict | None = None, k_scale: float = 1.0, pair=None):
    """Run K_PREP_V2 -> K_PLAN_V2 -> K_ATTN_V2 in ONE pass up to C = 262,144 -> dense (o, m, l) [NTP + 2, ...].
    Returns full dense tensors including the 2 pre-initialized sink rows (NO `[:NTP]` slice and NO 3x `fusion_barrier`
    HBM copies). `v2_real_rows` strips sink + pad rows after `S._merge`.
    pair (plan 104): (tp_rank [1], the TP all-gather) runs K_PREP_V2 as `union_prep_pair_trim` when
    `prep_pair_trim_ok(T, W)` (bit for bit the full call on every rec row K_PLAN_V2 reads), else the full call.
    K_ATTN_V2 is the stq revision (plan 138); its packed m / l rows are unpacked here (`unpack_ml`), so (o, m, l)
    are rev 8's layout."""
    T = positions.numel()
    lbt_pad, _NL = _pad_lbt_min(lbt)
    if seq_end is None:
        se = torch.full((W, 1), 1 << 24, dtype=torch.int32, device=positions.device)
    else:
        se = seq_end.reshape(W, 1).to(torch.int32).contiguous()
    pos_2d = positions.reshape(T, 1).to(torch.int32).contiguous()
    sg_2d = sel_gid.reshape(T, TOPK).to(torch.int32).contiguous()
    sh_t = shard.reshape(1, 1).to(torch.int32).contiguous()
    q_tiles, pbase = v2_back_glue(q12, positions, shard, W, k_scale=k_scale)

    if pair is not None and prep_pair_trim_ok(T, W):
        rec, ucnt = union_prep_pair_trim(sg_2d, lbt_pad, pos_2d, se, sh_t, pair[0], pair[1], kernels=kernels)
    else:
        rec, ucnt = _v2_kernel("union_prep", kernels)(sg_2d, lbt_pad, pos_2d, se, sh_t)
    recG, metaF, Vf, n_iter = _v2_kernel("union_plan", kernels)(rec, ucnt, pbase)
    o, mlo = _v2_kernel("union_attn_stq", kernels)(
        q_tiles, k_pool.contiguous(), v_pool.contiguous(), recG, metaF, Vf, n_iter
    )
    m, l = unpack_ml(mlo)
    return o, m, l


# --------------------------------------------------------------------------------------------- Pure-PyTorch Oracles
def scores_topk_v2_ref(q_idx: torch.Tensor, comp_pool: torch.Tensor, block_table: torch.Tensor,
                       positions: torch.Tensor, seq_end: torch.Tensor | None, shard: int,
                       tp_rank: int, window: int) -> torch.Tensor:
    """Exact fp32 host reference for K_SA_V2 -> cand [2, T // 2, 512] fp32 (plane 0 masked values, plane 1 true gids)."""
    T = q_idx.shape[0]
    W = T // window
    Th = T // 2
    lbt_pad, NL = _pad_lbt_min(block_table)
    kv_head = tp_rank // 2
    r_start = kv_head * Th
    sh_t = torch.tensor([shard], dtype=torch.int32, device=q_idx.device)
    aux, _ = build_front_v2_aux(positions, seq_end, sh_t, NL, W)

    # Exact local -> true kv_shards=2 gid: lg + (lg & -8) + 8*s
    lg = torch.arange(NL, dtype=torch.int64, device=q_idx.device)
    true_gid = lg + (lg & ~7) + 8 * shard
    tie = true_gid.to(torch.float32) * TIE_EPS

    out_v = torch.empty((Th, TOPK), dtype=torch.float32, device=q_idx.device)
    out_g = torch.empty((Th, TOPK), dtype=torch.float32, device=q_idx.device)
    scale = 1.0 / math.sqrt(128.0)

    for w in range(W):
        r0_w, r1_w = w * window, (w + 1) * window
        lo_w, hi_w = max(r0_w, r_start), min(r1_w, r_start + Th)
        if lo_w >= hi_w:
            continue
        blks = lbt_pad[w].long().clamp(0, comp_pool.shape[0] - 1)
        k_win = comp_pool[blks].reshape(NL, 128).to(torch.float32)          # [NL, 128]
        q_w = q_idx[lo_w:hi_w].to(torch.float32)                            # [Rw, 4, 128]
        sc = torch.relu(torch.einsum("rhd,nd->rhn", q_w, k_win)).sum(dim=1) * scale  # [Rw, NL]
        x_w = sc - tie[None, :]
        nvl_w = aux[lo_w:hi_w, 0].long()                                    # [Rw]
        vis = lg[None, :] < nvl_w[:, None]
        x_w = torch.where(vis, x_w, x_w + NEG)
        for idx_i, r in enumerate(range(lo_w, hi_w)):
            r_loc = r - r_start
            if int(nvl_w[idx_i].item()) <= TOPK:
                out_v[r_loc] = x_w[idx_i, :TOPK]
                out_g[r_loc] = true_gid[:TOPK].to(torch.float32)
            else:
                idx = torch.argsort(-x_w[idx_i], stable=True)[:TOPK]
                out_v[r_loc] = x_w[idx_i, idx]
                out_g[r_loc] = true_gid[idx].to(torch.float32)
    return torch.stack([out_v, out_g], dim=0)


def count_emit_v2_ref(cand_all: torch.Tensor, shard: int) -> torch.Tensor:
    """Exact fp32 host reference for K_B2_EMIT_V2 -> sel_gid [T // 4, 512] int32 (canonical sorted by (val desc, gid asc)
    with INVALID_GID = -1 for unselected slots)."""
    T = cand_all.shape[0] // 2
    Th = T // 2
    RQ = T // 4
    qoff = shard * RQ
    out = torch.full((RQ, TOPK), INVALID_GID, dtype=torch.int32, device=cand_all.device)
    for r in range(RQ):
        v0 = cand_all[qoff + r]
        g0 = cand_all[Th + qoff + r]
        v1 = cand_all[T + qoff + r]
        g1 = cand_all[T + Th + qoff + r]
        v = torch.cat([v0, v1], dim=0) + 0.0
        g = torch.cat([g0, g1], dim=0)
        # Canonical stable sort: value descending, then gid ascending
        g_ord = torch.argsort(g, stable=True)
        v_s, g_s = v[g_ord], g[g_ord]
        v_ord = torch.argsort(-v_s, stable=True)
        top_v = v_s[v_ord][:TOPK]
        top_g = g_s[v_ord][:TOPK]
        valid = top_v > NEG
        sel = torch.where(valid, top_g.to(torch.int32), torch.full_like(top_g, INVALID_GID, dtype=torch.int32))
        out[r] = sel
    return out


def union_prep_v2_ref(sel_gid: torch.Tensor, lbt: torch.Tensor, positions: torch.Tensor,
                      seq_end: torch.Tensor, shard: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact host reference for K_PREP_V2 -> (rec [NTP * RT, 3 * 128], ucnt [NTP, 1])."""
    T = sel_gid.shape[0]
    lbt_pad, NL = _pad_lbt_min(lbt)
    NW, _LB = lbt_pad.shape
    Tw, _NTw, NTw_p, NTP = v2_geometry(T, NW)
    _, _K_OUT, RT = v2_prep_geometry(T, NW, NL)
    dev = sel_gid.device

    rec = torch.zeros((NTP, RT, PMAX, REC_FIELDS), dtype=torch.int32, device=dev)
    rec[:, :, :, 0].fill_(PADROW)
    ucnt = torch.zeros((NTP, 1), dtype=torch.int32, device=dev)

    pos_1d = positions.reshape(T).tolist()
    se_1d = seq_end.reshape(NW).tolist()
    sg_2d = sel_gid.reshape(T, TOPK).tolist()
    lbt_2d = lbt_pad.tolist()

    for w in range(NW):
        for tj in range(NTw_p):
            t = w * NTw_p + tj
            words: dict[int, int] = {}
            for r in range(TR):
                r_w = tj * TR + r
                if r_w >= Tw:
                    continue
                r_g = w * Tw + r_w
                p = pos_1d[r_g]
                if p >= se_1d[w]:
                    continue
                bit = 1 << r
                for g in sg_2d[r_g]:
                    if g < 0:
                        continue
                    if ((g >> 3) & 1) != shard:
                        continue
                    lg = ((g >> 4) << 3) | (g & 7)
                    if lg < NL:
                        words[lg] = words.get(lg, 0) | bit
                og = (p + 1) >> 2
                if og >= 0 and ((og >> 3) & 1) == shard:
                    og_lg = ((og >> 4) << 3) | (og & 7)
                    if og_lg < NL:
                        words[og_lg] = words.get(og_lg, 0) | bit
            items = sorted(words.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
            ucnt[t, 0] = len(items)
            for idx, (lg, wd) in enumerate(items):
                sb, slot = divmod(idx, PMAX)
                blk = lbt_2d[w][lg >> 3]
                rec[t, sb, slot, 0] = (blk << 3) | (lg & 7)
                rec[t, sb, slot, 1] = lg
                rec[t, sb, slot, 2] = wd
    return rec.reshape(NTP * RT, REC_FIELDS * PMAX), ucnt


def union_attn_v2_ref(q_tiles: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
                      rec: torch.Tensor, ucnt: torch.Tensor, pbase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact online-softmax host reference for K_PLAN_V2 + K_ATTN_V2 (bf16 operands, fp32 PSUM & softmax, bf16 P)."""
    NTP = q_tiles.shape[0]
    RT = rec.shape[0] // NTP
    NW = pbase.shape[1]
    NTw = NTP // NW
    NR = k_pool.numel() // GW
    k_rows = k_pool.reshape(NR, NTOK, D).to(torch.bfloat16)
    v_rows = v_pool.reshape(NR, NTOK, D).to(torch.bfloat16)
    rec4 = rec.reshape(NTP, RT, PMAX, REC_FIELDS)
    dev = q_tiles.device

    o_out = torch.zeros((NTP, PR * D), dtype=torch.float32, device=dev)
    m_out = torch.full((NTP, PR), NEG, dtype=torch.float32, device=dev)
    l_out = torch.zeros((NTP, PR), dtype=torch.float32, device=dev)
    r_idx = torch.arange(PR, dtype=torch.int32, device=dev) // HQ  # [120] in 0..9

    for t in range(NTP):
        w = t // NTw
        base = float(pbase[0, w].item()) + TR * t
        prel_t = (base + r_idx.float()).view(PR, 1)
        u_t = int(ucnt[t, 0].item())
        n_trips = max((u_t + SPT_ATTN - 1) // SPT_ATTN, 1)
        q_t = q_tiles[t].reshape(PR, D).to(torch.bfloat16)
        o_run = torch.zeros((PR, D), dtype=torch.float32, device=dev)
        m_run = torch.full((PR, 1), -(2.0 ** 19), dtype=torch.float32, device=dev)
        l_run = torch.zeros((PR, 1), dtype=torch.float32, device=dev)
        for tr in range(n_trips):
            sl = rec4[t, 2 * tr:2 * tr + 2]  # [2, 128, 3]
            g_rows = sl[:, :, 0].long().clamp(0, NR - 1)
            lg_tr = sl[:, :, 1]
            wd_tr = sl[:, :, 2]
            kp_tr = (((lg_tr >> 3) << 6) | ((lg_tr & 7) << 2)).float()
            ks = k_rows[g_rows]  # [2, 128, 4, 256]
            vs = v_rows[g_rows]
            k_flat = ks.permute(0, 2, 1, 3).reshape(KT_ATTN, D)
            v_flat = vs.permute(0, 2, 1, 3).reshape(KT_ATTN, D)
            bit = ((wd_tr[None, :, :] >> r_idx[:, None, None]) & 1).to(torch.bool)
            dpos = kp_tr[None, :, :] - prel_t[:, None, :]
            tok_off = torch.arange(NTOK, dtype=torch.float32, device=dev).view(1, 1, NTOK, 1)
            mask = bit[:, :, None, :] & (dpos[:, :, None, :] <= -tok_off)
            mask_flat = mask.reshape(PR, KT_ATTN)
            logits = q_t.float() @ k_flat.float().T
            s_sb = logits + torch.where(mask_flat, torch.zeros_like(logits), torch.full_like(logits, -(2.0 ** 20)))
            m_tile = s_sb.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_run, m_tile)
            alpha = torch.exp(m_run - m_new)
            p_f32 = torch.exp(s_sb - m_new)
            lt = p_f32.sum(dim=-1, keepdim=True)
            p_bf16 = p_f32.to(torch.bfloat16)
            m_run = m_new
            l_run = l_run * alpha + lt
            o_run = o_run * alpha + (p_bf16.float() @ v_flat.float())
        m_fin = torch.where(l_run == 0.0, torch.full_like(m_run, NEG), m_run)
        o_out[t] = o_run.reshape(PR * D)
        m_out[t] = m_fin.reshape(PR)
        l_out[t] = l_run.reshape(PR)
    return o_out, m_out, l_out


# --------------------------------------------------------------------------------------------- Plan 104 Self-Test
def bits_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Bit-for-bit equality (floats compared as their integer bit patterns: -0.0 != 0.0, NaN payloads count)."""
    x, y = x.detach().cpu().contiguous(), y.detach().cpu().contiguous()
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        iv = {4: torch.int32, 2: torch.int16, 1: torch.int8}[x.element_size()]
        return torch.equal(x.view(iv), y.view(iv))
    return torch.equal(x, y)


def consumed_rec_rows(ucnt: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Bool mask over rec's NTP * RT rows that K_PLAN_V2 reads: tile t's first 2 * max(ceil(u_t / 256), 1) rows (a
    256-slot trip is 2 rows) and the pre-initialized `lastpad` rows RT - 2, RT - 1 of the last two tiles (where its
    overshoot trips clamp). No other row is read; a fast-path tile leaves rows past 24 unwritten (stale HBM)."""
    u = ucnt.reshape(-1).to(torch.int64).cpu()
    NTP = u.shape[0]
    RT = n_rows // NTP
    trips = ((u + SPT_ATTN - 1) // SPT_ATTN).clamp(min=1)
    mask = torch.arange(RT)[None, :] < (2 * trips)[:, None]
    mask[NTP - 2:, RT - 2:] = True
    return mask.reshape(-1)


def compare_prep(rec_a, uc_a, rec_b, uc_b) -> dict:
    """(rec, ucnt) of two K_PREP_V2 paths, bit for bit on what K_PLAN_V2 consumes."""
    uc_a, uc_b = uc_a.detach().cpu().reshape(-1), uc_b.detach().cpu().reshape(-1)
    out = dict(uc_bad=int((uc_a != uc_b).sum().item()) if uc_a.shape == uc_b.shape else -1, rec_rows=0,
               rec_bad_rows=-1)
    if out["uc_bad"] != 0:
        if out["uc_bad"] > 0:
            bad_t = torch.nonzero(uc_a != uc_b).reshape(-1)[:6].tolist()
            out["uc_first_bad"] = [(t, int(uc_a[t]), int(uc_b[t])) for t in bad_t]
        return out
    rec_a, rec_b = rec_a.detach().cpu(), rec_b.detach().cpu()
    m = consumed_rec_rows(uc_a, rec_a.shape[0])
    ra, rb = rec_a[m], rec_b[m]
    bad = (ra != rb).any(dim=1)
    out["rec_rows"] = int(m.sum().item())
    out["rec_bad_rows"] = int(bad.sum().item())
    if out["rec_bad_rows"]:
        i = int(torch.nonzero(bad)[0].item())
        row = int(torch.nonzero(m).reshape(-1)[i].item())
        rt = rec_a.shape[0] // uc_a.shape[0]
        out["rec_first_bad"] = dict(row=row, tile=row // rt, a=ra[i, :9].tolist(), b=rb[i, :9].tolist())
    return out


def compare_oml(a, b, NTP: int) -> dict:
    """K_ATTN_V2's (o, m, l) of two paths, bit for bit over the NTP tiles (not the two sink rows)."""
    out = {}
    for name, x, y in zip(("o", "m", "l"), a, b):
        x, y = x.detach().cpu()[:NTP], y.detach().cpu()[:NTP]
        out[f"{name}_bitwise"] = bits_equal(x, y)
        if not out[f"{name}_bitwise"]:
            d = (x.float() - y.float()).abs()
            out[f"{name}_maxdiff"] = float(d[torch.isfinite(d)].max().item()) if torch.isfinite(d).any() else None
            out[f"{name}_ndiff"] = int((x.float() != y.float()).sum().item())
    return out


def prep_pair_inputs(T: int, window: int, NL: int, shard: int, *, overflow, n_blk: int = 1024,
                     kv_dtype=torch.bfloat16, seed: int = 104) -> dict:
    """Plan 104 self-test inputs on the CPU, a function of (T, window, NL, shard, overflow) only, so both ranks of a
    pair build the same prep inputs as served: W windows staggered over the context bucket (C = 8 NL tokens, starts
    straddling group boundaries), a partial window in each half (seq_end mid-window), per-window block tables, sel_gid
    as j666's clustered bands of 512 global gids over both shards (u ~ 1,100 per tile on a shard) and, with
    `overflow`, one Sort-2 overflow tile per half (j666's ov1 rows: u ~ 2,300 > K2_FAST_V2, the per-(window, group)
    exact fallback and its LNC2 sibling re-run); overflow="half0": half 0's tile only."""
    W = T // window
    LB = NL // GPB
    C = NL * Q.RATIO * 2  # kv_shards = 2: NL local groups of 4 tokens per shard
    g = torch.Generator().manual_seed(seed * 1000003 + NL * 7 + T * 3 + shard)
    starts = []
    for w in range(W):
        st = (((C - window) * (w + 1)) // W // 4) * 4 + 2
        starts.append(min(st, C - window))
    pos = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    se_l = [st + window for st in starts]
    se_l[W // 2 - 1] = starts[W // 2 - 1] + (3 * window) // 4  # partial window, half 0
    se_l[W - 1] = starts[W - 1] + window // 2                     # partial window, half 1
    se = torch.tensor(se_l, dtype=torch.int32).reshape(W, 1)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 7 + w * 13) % (n_blk - 1) + 1 for w in range(W)], dim=0)
    n_gid = 2 * NL
    band = 2400
    sg = torch.empty((T, TOPK), dtype=torch.int32)
    for t0 in range(0, T, TR):
        vis = (int(pos[t0].item()) + 1) // Q.RATIO
        span = min(vis, n_gid) - band
        base = (t0 * 17) % span if span > 0 else 0
        for r in range(min(TR, T - t0)):
            st = base + (r * (band - TOPK)) // 9
            sg[t0 + r] = torch.arange(st, st + TOPK, dtype=torch.int32).clamp(max=n_gid - 1)
    if overflow:
        Tw = window
        lg_ov = torch.arange(3000, dtype=torch.int32)
        g_s = ((lg_ov >> 3) << 4) | (shard * GPB) | (lg_ov & 7)
        sites = ((1, 0),) if overflow == "half0" else ((1, 0), (W - 2, 3))
        for w, tj in sites:  # one tile in half 0's window 1 and one in half 1's window W - 2 (not with "half0")
            r0 = w * Tw + tj * TR
            for r in range(TR):
                sg[r0 + r, :320] = g_s[r * 220:r * 220 + 320]
    q12 = (torch.randn(T, HQ, D, generator=g) * 0.5).to(torch.bfloat16)
    k_pool = Q.to_pool_dtype((torch.randn(n_blk, Q.BLOCK_SIZE, 1, D, generator=g) * 0.25).to(torch.bfloat16), kv_dtype)
    v_pool = Q.to_pool_dtype((torch.randn(n_blk, Q.BLOCK_SIZE, 1, D, generator=g) * 0.25).to(torch.bfloat16), kv_dtype)
    k_pool[0].zero_()
    v_pool[0].zero_()
    sh = torch.tensor([shard], dtype=torch.int64)
    q_tiles, pbase = v2_back_glue(q12, pos, sh, W)
    return dict(sel_gid=sg, lbt=lbt, pos=pos.reshape(T, 1).contiguous(), se=se, sh=sh.reshape(1, 1).to(torch.int32),
                q_tiles=q_tiles, k_pool=k_pool, v_pool=v_pool, pbase=pbase)


def prep_pair_self_test(device, T: int, window: int, NL: int, shard: int, tp_rank: int, gather, *,
                        gather_args: tuple = (), q_gather=None, compile_fn=None, log=print, strict: bool = True,
                        kernels: dict | None = None, kv_dtype=torch.bfloat16, n_blk: int = 1024,
                        cases: tuple = ("clean", "overflow", "ov_half0")) -> dict:
    """Plan 104 start-up self-test, run by every rank of the TP group at once (it holds the TP all-gather): the pair
    path (`union_prep_pair_trim`, exchanging through `gather(x, *gather_args)`) against the full K_PREP_V2 at
    (T, window, NL), then the same K_PLAN_V2 + K_ATTN_V2 on each, bit for bit: ucnt, every rec row K_PLAN_V2
    consumes, and (o, m, l), on a clean selection, on one with a Sort-2 overflow tile in each half, and ("ov_half0")
    on one with the overflow tile in half 0 only (the partner re-runs a group its own half never flagged). With
    `q_gather` (the KV head's all-gather the served back gathers q with) also the served union composition,
    `S._gather_q` + `union_kernel_outputs_v2` with and without the pair, bit for bit on (o, m, l): there the q
    gather's output is still live across the pair's all-gather (TRN2_PITFALLS #1), which the kernel-level check does
    not exercise. On a mismatch it prints both sides and (strict) raises."""
    W = T // window
    if not prep_pair_trim_ok(T, W):
        raise ValueError(f"prep_pair_self_test: T={T}, W={W} is not a pair shape")
    prep_fn = union_prep_pair_trim
    dev = torch.device(device)
    _run = compile_fn or (lambda fn: fn)
    _, _, _, NTP = v2_geometry(T, W)
    ks = Q.KV_K_SCALE if kv_dtype == Q.FP8 else 1.0  # as prefill_back_v27_union_v2

    def u_full(q, kp, vp, bt, po, se, sg, sh):
        return union_kernel_outputs_v2(S._gather_q(q, q_gather), kp, vp, bt, po, se, sg, sh, W, kernels=kernels,
                                       k_scale=ks)

    def u_pair(q, kp, vp, bt, po, se, sg, sh, tr, *ga):
        return union_kernel_outputs_v2(S._gather_q(q, q_gather), kp, vp, bt, po, se, sg, sh, W, kernels=kernels,
                                       k_scale=ks, pair=(tr, lambda x: gather(x, *ga)))

    def full_fn(sg, lb, po, se, sh, qt, kp, vp, pb):
        rc, uc = _v2_kernel("union_prep", kernels)(sg, lb, po, se, sh)
        rg, mf, vf, ni = _v2_kernel("union_plan", kernels)(rc, uc, pb)
        o, m, l = _v2_kernel("union_attn", kernels)(qt, kp, vp, rg, mf, vf, ni)
        return rc, uc, o, m, l

    def pair_fn(sg, lb, po, se, sh, tr, qt, kp, vp, pb, *ga):
        rc, uc = prep_fn(sg, lb, po, se, sh, tr, lambda x: gather(x, *ga), kernels=kernels)
        rg, mf, vf, ni = _v2_kernel("union_plan", kernels)(rc, uc, pb)
        o, m, l = _v2_kernel("union_attn", kernels)(qt, kp, vp, rg, mf, vf, ni)
        return rc, uc, o, m, l

    f_full, f_pair = _run(full_fn), _run(pair_fn)
    if q_gather is not None:
        fu_full, fu_pair = _run(u_full), _run(u_pair)
        gq = torch.Generator().manual_seed(104 * 1000003 + T + tp_rank)
        q_d = (torch.randn(T, HQ // S.KV_SHARDS, D, generator=gq) * 0.5).to(torch.bfloat16).to(dev)
    tr_d = torch.tensor([tp_rank], dtype=torch.int64, device=dev)
    report = dict(T=T, W=W, NL=NL, shard=shard, tp_rank=tp_rank, union_composition=q_gather is not None,
                  mode="trim")
    fails = []
    for case in cases:
        ov = "half0" if case == "ov_half0" else case == "overflow"
        inp_c = prep_pair_inputs(T, window, NL, shard, overflow=ov, n_blk=n_blk, kv_dtype=kv_dtype)
        inp = {k: v.to(dev) for k, v in inp_c.items()}
        args = (inp["sel_gid"], inp["lbt"], inp["pos"], inp["se"], inp["sh"])
        tail = (inp["q_tiles"], inp["k_pool"], inp["v_pool"], inp["pbase"])
        a = [t.cpu() for t in f_full(*args, *tail)]
        b = [t.cpu() for t in f_pair(*args, tr_d, *tail, *gather_args)]
        r = compare_prep(a[0], a[1], b[0], b[1])
        r.update(compare_oml(a[2:], b[2:], NTP))
        u = a[1].reshape(-1).float()
        r.update(u_mean=round(float(u.mean().item()), 1), u_max=int(u.max().item()))
        r["ok"] = bool(r["uc_bad"] == 0 and r["rec_bad_rows"] == 0
                       and r["o_bitwise"] and r["m_bitwise"] and r["l_bitwise"])
        if q_gather is not None:  # the served composition (positions / seq_end / kv_shard as the engine's env)
            i64 = lambda t: t.reshape(-1).to(torch.int64).to(dev)  # noqa: E731
            ua_args = (q_d, inp["k_pool"], inp["v_pool"], inp["lbt"], i64(inp_c["pos"]), i64(inp_c["se"]),
                       inp_c["sel_gid"].reshape(1, T, TOPK).contiguous().to(dev), i64(inp_c["sh"]))
            ua = [t.cpu() for t in fu_full(*ua_args)]
            ub = [t.cpu() for t in fu_pair(*ua_args, tr_d, *gather_args)]
            ru = compare_oml(ua, ub, NTP)
            ru["ok"] = bool(ru["o_bitwise"] and ru["m_bitwise"] and ru["l_bitwise"])
            r["union"] = ru
            r["ok"] = bool(r["ok"] and ru["ok"])
        report[case] = r
        if not r["ok"]:
            fails.append(case)
            log(f"plan 104 pair prep MISMATCH ({case}, T={T}, NL={NL}, shard={shard}, tp_rank={tp_rank}): "
                f"full ucnt[:16]={a[1].reshape(-1)[:16].tolist()} pair ucnt[:16]={b[1].reshape(-1)[:16].tolist()} {r}")
    log(f"qsa prep pair trim self-test (T={T}, W={W}, NL={NL}, shard={shard}, tp_rank={tp_rank}): "
        f"{'PASS' if not fails else 'FAIL ' + str(fails)} {report}")
    if strict and fails:
        raise RuntimeError(f"plan 104 pair prep self-test failed ({fails}): {report}")
    return report


def _stq_pool(pool: torch.Tensor, blocks: int | None) -> torch.Tensor:
    """pool [n, 32, 1, 256] -> [blocks, 32, 1, 256]: its n blocks first, zero blocks after (the served pool's shape,
    so the self-test compiles the served kernels' NEFFs; the block tables only reach the first n)."""
    if not blocks or blocks == pool.shape[0]:
        return pool
    if blocks < pool.shape[0]:
        raise ValueError(f"_stq_pool: {blocks} blocks < the inputs' {pool.shape[0]}")
    out = torch.zeros((blocks,) + tuple(pool.shape[1:]), dtype=pool.dtype)
    out[:pool.shape[0]] = pool
    return out


def union_attn_stq_self_test(device, T: int, window: int, NLs, shard: int, *, compile_fn=None, log=print,
                             strict: bool = True, kernels: dict | None = None, kv_dtype=torch.bfloat16,
                             n_blk: int = 1024, pool_blocks: int | None = None,
                             cases: tuple = ("clean", "overflow")) -> dict:
    """Plan 138 start-up self-test (raises on any difference, no fallback): K_ATTN_V2's stq revision (the served
    `union_attn_stq`) against rev 8 on the same K_PREP_V2 + K_PLAN_V2 outputs, in one region, bit for bit on
    (o, m, l) over the NTP tiles after `unpack_ml`, at (T, window) and every NL in NLs (the union buckets' local
    groups), on `prep_pair_inputs`: partial windows (seq_end mid-window in each
    half: all-masked rows past it), u ~ 1,100 per tile (~5 trips), "clean", and "overflow" with a Sort-2 overflow
    tile in each half (u ~ 2,300). pool_blocks: the K / V pools' block count (the engine passes its own, so the
    kernels under test are the served NEFFs); one pool pair serves every case (the block tables reach its first
    n_blk blocks)."""
    names = ["union_attn_stq"]
    dev = torch.device(device)
    _run = compile_fn or (lambda fn: fn)
    W = T // window
    _, _, _, NTP = v2_geometry(T, W)

    def stq_vs_rev8(sg, lb, po, se, sh, qt, kp, vp, pb):
        rc, uc = _v2_kernel("union_prep", kernels)(sg, lb, po, se, sh)
        rg, mf, vf, ni = _v2_kernel("union_plan", kernels)(rc, uc, pb)
        outs = [uc, ni, *_v2_kernel("union_attn", kernels)(qt, kp, vp, rg, mf, vf, ni)]
        for name in names:
            o, mlo = _v2_kernel(name, kernels)(qt, kp, vp, rg, mf, vf, ni)
            outs += [o, *unpack_ml(mlo)]
        return tuple(outs)

    f = _run(stq_vs_rev8)
    report = dict(T=T, W=W, NTP=NTP, shard=shard, kv_dtype=str(kv_dtype), entries=names,
                  pool_blocks=pool_blocks or n_blk)
    fails, pools = [], None
    for NL in NLs:
        for case in cases:
            inp = prep_pair_inputs(T, window, NL, shard, overflow=case == "overflow", n_blk=n_blk,
                                   kv_dtype=kv_dtype)
            if pools is None:
                pools = tuple(_stq_pool(inp[k], pool_blocks).to(dev) for k in ("k_pool", "v_pool"))
            d = {k: v.to(dev) for k, v in inp.items() if k not in ("k_pool", "v_pool")}
            res = [t.cpu() for t in f(d["sel_gid"], d["lbt"], d["pos"], d["se"], d["sh"], d["q_tiles"], *pools,
                                      d["pbase"])]
            u = res[0].reshape(-1).float()
            r = dict(u_mean=round(float(u.mean().item()), 1), u_max=int(u.max().item()),
                     n_iter=int(res[1].reshape(-1)[0].item()))
            ok = True
            for i, name in enumerate(names):
                cmp = compare_oml(res[2:5], res[5 + 3 * i:8 + 3 * i], NTP)
                r[name] = cmp
                ok = ok and all(cmp[f"{x}_bitwise"] for x in "oml")
            r["ok"] = ok
            report[f"NL{NL}_{case}"] = r
            if not ok:
                fails.append(f"NL{NL}_{case}")
                log(f"plan 138 stq MISMATCH (NL={NL}, {case}, T={T}, shard={shard}): {r}")
            del d, res
    del pools
    report["ok"] = not fails
    log(f"qsa back stq self-test (T={T}, W={W}, NLs={list(NLs)}, shard={shard}, {names} vs rev 8): "
        f"{'PASS' if not fails else 'FAIL ' + str(fails)} {report}")
    if strict and fails:
        raise RuntimeError(f"plan 138 stq self-test failed ({fails}): {report}")
    return report
