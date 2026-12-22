"""GDN decode core of the TP4 MTP decode engine as ONE NKI kernel per layer (plan 46, stage 1 "G1"): the in-projection
GEMM, the deferred MTP state commit, the conv + L-token gated delta recurrence, the gated RMSNorm and the out-projection
GEMM. Plain function: the caller applies ``nki.jit`` and launches it on the LNC2 grid (``[2]``); program p owns V heads
[p Hp, (p + 1) Hp) and their K heads [p Kp, (p + 1) Kp), of all rows (as ``gdn_decode_nki.gdn_decode_fused_tkg``).

``gdn_core_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel)`` -> part [N, H] bf16,
the rank's out_proj partial sum (the caller all-reduces it over TP). N = B L rows in (request, position) order.

    x          [N, H] bf16                 the block input (HC attn mix output)
    wi         [P, 128, KH WP] bf16        in_proj per program: wi[p, k, kc WP + c] = W_p[c, kc 128 + k], W_p's rows the
                                           program's q | k | v | z | b | a rows (WP = (2 Kp + 2 Hp) 128 + 2 Hp, KH = H/128)
    wo         [P, 128, HV HO] bf16        out_proj per program: wo[p, v, g HO + o] = W_out[p HO + o, g 128 + v] (HO = H/P)
    conv_rows  [S W6, C] bf16 or fp32      conv windows, W6 = 3 + L rows per slot (tap-major), channels program-major
                                           ([q | k | v] tiles of program 0, then of program 1); BF16 activations
    ssm_rows   [S, HV 128 128] fp32        S_base per slot ([HV, 128 k, 128 v], the engine's ssm pool layout)
    pend_rows  [S, P 128 PW] fp32          the pending MTP record per slot: program p, partition d holds
                                           k[kh, s] (Kp L) | u[h, s] (Hp L) | a[h, s] = e^{g} (Hp L, replicated), PW =
                                           (Kp + 2 Hp) L: row d of k / u is element d of the 128-vector
    conv_cm    [128, C / 128, 4] fp32      conv taps channel-major in the program-major channel order
    aux        [128, 1 + 2 HV] fp32        [:, 0] norm weight, [:, 1 + h] dt_bias[h], [:, 1 + HV + h] -exp(A_log[h])
    slots      [1, B] int32                each request's slot (ssm and pending rows; read, then written in place)
    crd        [1, B] int32                conv read row slot W6 + acc (acc = the request's accepted count of the
                                           previous step: the window after acc of its 3 + L positions)
    cwr        [1, B] int32                conv write row slot W6
    sel        [1, B (L + 1)] fp32         one-hot of acc per request: sel[b (L + 1) + j] = (acc_b == j), j = 0..L

Deferred commit. The slot keeps S_base (the state before the previous step's L tokens) and that step's record
(k_s, u_s, a_s), s < L. With acc accepted tokens, the committed state is the recurrence's S_{acc-1}:
    S_in = C(acc) S_base + sum_{s < acc} P(acc, s) k_s u_s^T,  C(acc) = a_0 .. a_{acc-1},  P(acc, s) = a_{s+1} .. a_{acc-1}
(S_in = S_base for acc = 0). u_s depends only on S_base and tokens <= s, so the record of an accepted prefix is exact.
The kernel folds it at entry (one bf16 hi/lo K = 4 L matmul per (request, K head) + one VectorE scalar_tensor_tensor per
(request, V head)), writes S_in back to the slot, runs this step's L tokens on S_in exactly as
``gdn_decode_fused_tkg`` (one S0-products matmul per (request, head), the [v, h, b] vector algebra) and stores only
this step's record (k_t, u_t, a_t): no per-position state. The conv window is stored the same way: the 3 taps at entry
then this step's L raw inputs (W6 rows); the next step reads rows [acc, acc + 3).

Projections. in_proj: x^T (PE transposes) stationary, the weight rows moving in <= 512-column chunks, fp32 PSUM
accumulation over the KH row tiles, one bf16 rounding (torch's GEMM output). The weights arrive in KH chunk DMAs of
full contiguous rows (a ring of IN_RING chunks in flight). out_proj: the gated-norm output yh^T (feature-major already)
is stationary; the programs swap their yh^T halves (``nisa.sendrecv``) and program p computes output columns
[p HO, (p + 1) HO) over all HV heads (fp32 PSUM, one bf16 rounding).

Numerics: as ``gdn_decode_fused_tkg`` (fp32 conv in torch's tap order, one bf16 rounding of the conv output, fp32
l2norm / gating / recurrence, o rounded once to bf16 before the fp32 gated RMSNorm); the fold's outer products in the
bf16 hi/lo split (x = xh + xl, ~17 mantissa bits): S_in vs the sequential fp32 recurrence ~1e-6 rel.

Pools: the kernel writes conv_rows, ssm_rows and pend_rows behind torch's back (consumed-pools contract, as
``gdn.gdn_decode`` nki_fused2). Rows must name distinct slots, except padded rows, which share scratch slot 0. A slot's
pending record must be finite (zeroed pools at allocation; acc = 0 multiplies it by 0).

DMA variants (plan 46 job 2; `CORE_VARIANTS`, one entry function each, identical compute): G1 issues the in_proj /
out_proj weight chunks as static DMAs on one queue and the per-request states on hardware DGE before the in_proj
stream. The others put the weight chunks on hardware DGE alternating the Sync and Scalar queues ("hw2", the served FP8
MoE's 553 GB/s scheme) or round-robin over static, Sync and Scalar ("hw3"); store ssm rows as [HV, k, v] ("hkv") or
program-major [P, 128 k, Hp, 128 v] ("pkhv": one contiguous Hp x 512 B segment per partition instead of Hp 512 B
pieces); load the states before the in_proj stream or queued behind its last chunk ("late"); and keep IN_RING in_proj
chunks in flight or issue all of them at entry (d2r).
`gdn_dma_floor_tkg` (and its variants) issue only a variant's DMAs, with a live sink: the bandwidth floor.
"""

import hashlib
from pathlib import Path

import nki.isa as nisa
import nki.language as nl
try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

D = 128  # head dim (k = v = 128); also the partition count
KC = 4  # conv taps
NTAP = KC - 1  # conv state taps
QUAD = 32
SPLIT = 4  # outer products k u^T in bf16 hi / lo: [kh kh kl kl] x [uh ul uh ul]
EPS = 1e-6
PSUM_F = 512  # fp32 columns per PSUM bank
IN_RING = 8  # in_proj weight chunks in flight


def _pairs(L):
    out = [("qk", t, t) for t in range(L)]
    for t in range(L):
        for s in range(t):
            out += [("kk", s, t), ("kq", s, t)]
    return out


# name: (weight queues, ssm row layout, states behind the in_proj stream, in_proj chunks in flight; 0 = all)
CORE_VARIANTS = {
    "g1": ("st", "hkv", False, IN_RING),
    "d2": ("hw2", "pkhv", True, IN_RING),
    "d2e": ("hw2", "pkhv", False, IN_RING),
    "d2h": ("hw2", "hkv", False, IN_RING),
    # d2h2: split PD-early / SSM+conv-behind-WI[19] DMAs, deferred WO after S_in products (-30.7 KB/part SBUF),
    # single-tile fp32 deferred commit + 1-pass bf16 S_in products when ssm is bf16 (-46 KB/part SBUF, -288 TensorE
    # passes/core/layer), and reused VectorE scratch (-15 KB/part SBUF). Same "hkv" SSM layout (100% P/D compatible).
    "d2h2": ("hw2", "hkv", False, IN_RING),
    # d2h3a: d2h2 + per-head 2-slot ping-pong sbf_h[2] + 3-engine deferred commit (ScalarE act / VectorE STT / GpSimd
    # copy) + separated SSM-before-conv reads + early PB[0] evacuation. Keeps 1x196KB 3D "hkv" DMA.
    "d2h3a": ("hw2", "hkv", False, IN_RING),
    # d2h3: d2h3a + 6x32KB 100% contiguous 2D per-head SSM DMAs (eliminates 256B stride-32KB 3D "hkv" jumps while
    # keeping exact unchanged "hkv" pool layout — 100% P/D geometry compatible!).
    "d2h3": ("hw2", "hkv", False, IN_RING),
    # d2p: d2h3a on "pkhv" layout (1x196KB 100% contiguous 2D SSM DMA + all d2h3 compute/schedule wins).
    "d2p": ("hw2", "pkhv", False, IN_RING),
    # d2h4_dir: d2h2 + direct in-place BF16 VectorE STT commit (zero sbf, -3.14M cast elems, zero cross-b WAR!) +
    # deferred ABr read (kills ba_h back-to-back RAW flush). 100% "hkv" P/D compatible.
    "d2h4_dir": ("hw2", "hkv", False, IN_RING),
    # d2h4_nop: d2h4_dir + move all bulk GpSimd (engine=pool) ops onto VectorE/ScalarE + early NSt conv write-backs.
    "d2h4_nop": ("hw2", "hkv", False, IN_RING),
    # d2h4: d2h4_nop + 1-term BF16 fold outer product (SPLIT=1 when ssm is bf16: kills UL/KLf, 32->2 pack copies, 4x
    # smaller K in K@U matmuls; fp32 ssm keeps exact SPLIT=4).
    "d2h4": ("hw2", "hkv", False, IN_RING),
    # d2h4_stw: d2h4 + static dge_mode.none for WI & WO (dedicating sp/aq HWDGE strictly to SSM/PD/conv -> 3 parallel
    # DMA paths, -32 HWDGE descriptors, zero ScalarE HWDGE stalls) + early WO right after deferred commit.
    "d2h4_stw": ("st_w", "hkv", False, IN_RING),
    # d2h5_mb8: in-kernel B_CHUNK=8 micro-batching (2x8 for B=16, 8+4 for B=12, 8 for B=8) sharing ONE WI in_proj &
    # ONE WO out_proj, keeping d2h2's exact GpSimd (engine=pool) balance & hw2 WI/WO + direct in-place BF16 STT commit
    # + 1-bank PP S_in (zero PPS copy!) + ~51 KB/part peak SBUF (zero B=16 spills!). 100% BIT-EXACT to d2h2!
    "d2h5_mb8": ("hw2", "hkv", False, IN_RING),
    # d2h5_mb8_s1: d2h5_mb8 + SPLIT=1 BF16 fold outer product (kills UL/KLf, 32->2 pack copies, 4x smaller K@U;
    # keeps exact engine=pool balance and exact SPLIT=4 for fp32 ssm).
    "d2h5_mb8_s1": ("hw2", "hkv", False, IN_RING),
    # d2h5_mb8_pre: d2h5_mb8_s1 + prefetch mb+1 PD+SSM+conv right after mb's deferred commit (~50 us compute hiding!).
    "d2h5_mb8_pre": ("hw2", "hkv", False, IN_RING),
    # d2h5_mb8_s1_early: d2h5_mb8_s1 + issue mb=0 PD+SSM+conv right after WI[0..3] (overlapped with 20-tile in_proj!).
    "d2h5_mb8_s1_early": ("hw2", "hkv", False, IN_RING),
    # d2h6_mb4: 4x4 double-buffered micro-batching (B_CHUNK=4: 6.1 KB/part active + 6.1 KB/part prefetch = 12.3 KB/part
    # total SB0!), mb=0 overlapped behind WI[0..3], mb+1 prefetched at entry of mb (full ~45 us hiding!), WO launched
    # right after final mb's commit (~40 us hiding!), SPLIT=4 -> 100% BIT-EXACT to d2h2!
    "d2h6_mb4": ("hw2", "hkv", False, IN_RING),
    # d2h6_mb4_s1: d2h6_mb4 + SPLIT=1 BF16 fold outer product (kills UL/KLf, 32->2 pack copies, 4x smaller K@U).
    "d2h6_mb4_s1": ("hw2", "hkv", False, IN_RING),
    # GDN V2 (d2h7_*): pure-BF16 mb8 kernels fixing static-DMA decoupling, GpSimd rsqrt/KZ_m, 3-stream overlap,
    # zero-HBM in-SBUF b/a broadcast, local-heads-first out_proj, and pkhv diagnostic layout.
    "d2h7_stw": ("st_w", "hkv", False, IN_RING),
    "d2h7_rsqrt": ("st_w", "hkv", False, IN_RING),
    "d2h7_pipe": ("st_w", "hkv", False, IN_RING),
    "d2h7_nopool": ("st_w", "hkv", False, IN_RING),
    "d2h7_pkhv": ("st_w", "pkhv", False, IN_RING),
    # GDN V2.1 (d2h8_*): pure-BF16 "hkv" kernels keeping fast hw2 WI (removing st_w's +14.4 us regression),
    # overlapping deferred MTP commit with in_proj (hiding +45.6 us commit behind +33.5 us in_proj),
    # and crushing +49.8 us conv_recur via full-B batched conv/l2norm/PR/DT/un-serialized U+O + hybrid WO!
    "d2h8_base": ("hw2", "hkv", False, IN_RING),
    "d2h8_commit_ovl": ("hw2", "hkv", False, 6),
    "d2h8_recur_opt": ("hw2", "hkv", False, 6),
    "d2h8_wo_st": ("hw2", "hkv", False, 6),
    "d2h8_full": ("hw2", "hkv", False, 6),
    "d2h8_hw3": ("hw3", "hkv", False, 6),
    # GDN V2.2 (d2h9_*): zero-spill 2x8 micro-batched polish directly on top of proven winner d2h8_commit_ovl
    # (221.69 us in-block, hw2 + hkv, pure BF16, zero P/D layout change).
    "d2h9_fast_conv": ("hw2", "hkv", False, 6),
    "d2h9_mb8_tpipe": ("hw2", "hkv", False, 6),
    "d2h9_ring8": ("hw2", "hkv", False, 8),
    "d2h9_full": ("hw2", "hkv", False, 8),
    # GDN V2.3 (d2h10_*): zero-spill streamed micro-batch V21 for B=24/B=32 single-launch (never holds >16 SB0 or
    # >8-16 KRd/URd live simultaneously; commits first stream_in_mbs micro-batches behind in_proj, streams the rest!).
    "d2h10_stream": ("hw2", "hkv", False, 8),
    "d2h10_stream_st": ("hw2", "hkv", False, 8),
    "d2h10_stream2": ("hw2", "hkv", False, 8),
    # Additional DMA floor diagnostics (static weights on pkhv and 2D per-head hkv).
    "d2p_stw": ("st_w", "pkhv", False, IN_RING),
    "d2h3_stw": ("st_w", "hkv", False, IN_RING),
    "d3": ("hw3", "pkhv", True, IN_RING),
    "d2r": ("hw2", "pkhv", True, 0),
}
CORE_OPTS = {
    "d2h2": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True),
    "d2h3a": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                  sbf_pingpong=True, sep_conv=True, early_pb0=True, ssm_2d_head=False),
    "d2h3": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                 sbf_pingpong=True, sep_conv=True, early_pb0=True, ssm_2d_head=True),
    "d2h3_stw": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                     sbf_pingpong=True, sep_conv=True, early_pb0=True, ssm_2d_head=True),
    "d2p": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                sbf_pingpong=True, sep_conv=True, early_pb0=True, ssm_2d_head=False),
    "d2p_stw": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                    sbf_pingpong=True, sep_conv=True, early_pb0=True, ssm_2d_head=False),
    "d2h4_dir": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                     direct_bf16_commit=True, defer_abr=True),
    "d2h4_nop": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                     direct_bf16_commit=True, defer_abr=True, no_pool=True, early_nst=True),
    "d2h4": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                 direct_bf16_commit=True, defer_abr=True, no_pool=True, early_nst=True, bf16_fold1=True),
    "d2h4_stw": dict(ssm_late=True, wo_late=True, bf16_sin=True, reuse_scratch=True,
                     direct_bf16_commit=True, defer_abr=True, no_pool=True, early_nst=True, bf16_fold1=True,
                     wo_after_commit=True),
    "d2h5_mb8": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=False, mb_prefetch="after_sin"),
    "d2h5_mb8_s1": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True, mb_prefetch="after_sin"),
    "d2h5_mb8_pre": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True, mb_prefetch="after_commit"),
    "d2h5_mb8_s1_early": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                              mb_prefetch="after_sin", mb0_load="mid_wi"),
    "d2h6_mb4": dict(mb_size=4, direct_bf16_commit=True, bf16_fold1=False,
                     mb_prefetch="entry", mb0_load="mid_wi", wo_last_after_commit=True),
    "d2h6_mb4_s1": dict(mb_size=4, direct_bf16_commit=True, bf16_fold1=True,
                        mb_prefetch="entry", mb0_load="mid_wi", wo_last_after_commit=True),
    "d2h7_stw": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                     mb_prefetch="after_sin", local_first_out=True),
    "d2h7_rsqrt": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                       mb_prefetch="after_sin", local_first_out=True, fast_rsqrt=True, direct_fold_t=True),
    "d2h7_pipe": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                      mb_prefetch="entry", mb0_load="mid_wi", wo_schedule="after_in_proj",
                      local_first_out=True, fast_rsqrt=True, direct_fold_t=True, in_sbuf_ba=True),
    "d2h7_nopool": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                        mb_prefetch="entry", mb0_load="mid_wi", wo_schedule="after_in_proj",
                        local_first_out=True, fast_rsqrt=True, direct_fold_t=True, in_sbuf_ba=True, no_pool=True),
    "d2h7_pkhv": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                      mb_prefetch="entry", mb0_load="mid_wi", wo_schedule="after_in_proj",
                      local_first_out=True, fast_rsqrt=True, direct_fold_t=True, in_sbuf_ba=True, no_pool=True),
    "d2h8_base": dict(mb_size=8, direct_bf16_commit=True, bf16_fold1=True,
                      mb_prefetch="entry", mb0_load="late", wo_schedule="after_in_proj",
                      local_first_out=True, fast_rsqrt=True, direct_fold_t=True, in_sbuf_ba=True),
    "d2h8_commit_ovl": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_sin",
                            no_pool=False, bf16_cs_t=False),
    "d2h8_recur_opt": dict(v21=True, recur_opt=True, wo_wq="hw2", wo_schedule="after_sin",
                           no_pool=False, bf16_cs_t=True),
    "d2h8_wo_st": dict(v21=True, recur_opt=True, wo_wq="st_w", wo_schedule="after_in_proj",
                       no_pool=False, bf16_cs_t=True),
    "d2h8_full": dict(v21=True, recur_opt=True, wo_wq="st_w", wo_schedule="after_in_proj",
                      no_pool=True, bf16_cs_t=True),
    "d2h8_hw3": dict(v21=True, recur_opt=True, wo_wq="st_w", wo_schedule="after_in_proj",
                     no_pool=True, bf16_cs_t=True),
    "d2h9_fast_conv": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_sin",
                           no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=False, early_cs0=False),
    "d2h9_mb8_tpipe": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_sin",
                           no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=True, early_cs0=False),
    "d2h9_ring8": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_m0_sin",
                       no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=False, early_cs0=True),
    "d2h9_full": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_m0_sin",
                      no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=True, early_cs0=True),
    "d2h10_stream": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_m0_sin",
                         no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=True, early_cs0=True,
                         stream_in_mbs=1),
    "d2h10_stream_st": dict(v21=True, recur_opt=False, wo_wq="st_w", wo_schedule="after_m0_sin",
                            no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=True, early_cs0=True,
                            stream_in_mbs=1),
    "d2h10_stream2": dict(v21=True, recur_opt=False, wo_wq="hw2", wo_schedule="after_m0_sin",
                          no_pool=True, bf16_cs_t=True, early_wb_mb=True, mb_tpipe=True, early_cs0=True,
                          stream_in_mbs=2),
}
GDN_ABLATES = ("no_ssm_dma", "no_commit", "no_sin", "no_in_proj", "no_conv_recur", "no_out_proj")


def source_hash() -> str:
    """First 10 hex of SHA-256 of this kernel module (qualname suffix for tagged B03 instances)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def kernel_name(variant: str, tag: str = "", fp8_w: bool = False, ablate: str | None = None) -> str:
    base = "gdn_core_tkg" if variant == "g1" else f"gdn_core_{variant}_tkg"
    if fp8_w:
        base = f"{base}_fp8"
    if ablate:
        base = f"{base}_ab_{ablate}"
    if tag:
        return f"{base}_{tag}_{source_hash()}"
    if fp8_w or ablate or variant in CORE_OPTS:
        return f"{base}_{source_hash()}"
    return base


def _gdn_core_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                   wq, lay, late, ring_, ssm_late=False, wo_late=False, bf16_sin=False, reuse_scratch=False,
                   sbf_pingpong=False, sep_conv=False, early_pb0=False, ssm_2d_head=False,
                   direct_bf16_commit=False, defer_abr=False, no_pool=False, early_nst=False,
                   bf16_fold1=False, wo_after_commit=False,
                   s_wi=None, s_wo=None, ablate=None):
    N, H = x.shape
    B = slots.shape[1]
    NA = aux.shape[1]
    HV = (NA - 1) // 2
    CT = conv_cm.shape[1]
    C = CT * D
    HK = (C - HV * D) // (2 * D)
    L = N // B
    W6 = NTAP + L
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(HK > 0 and HV % HK == 0 and C == (2 * HK + HV) * D and N == B * L,
                  f"gdn_core_tkg: C={C} HV={HV} N={N} B={B}")
    kernel_assert(HK % nprog == 0 and H % (D * nprog) == 0, f"gdn_core_tkg: {HK} K heads / H {H} over {nprog}")
    rep = HV // HK
    Kp = HK // nprog
    Hp = Kp * rep
    h0 = pid * Hp
    NTL = 2 * Kp + Hp  # conv channel tiles of this program: q (Kp) | k (Kp) | v (Hp)
    CP = NTL * D
    KH = H // D
    WP = (NTL + Hp) * D + 2 * Hp  # program-local in_proj columns q | k | v | z | b | a
    HO = H // nprog
    PW = (Kp + 2 * Hp) * L
    NS = ssm_rows.shape[0]
    fp8_w = s_wi is not None
    kernel_assert(tuple(wi.shape) == (nprog, D, KH * WP) and tuple(wo.shape) == (nprog, D, HV * HO),
                  f"gdn_core_tkg: wi {tuple(wi.shape)} wo {tuple(wo.shape)}")
    if fp8_w:
        kernel_assert(s_wo is not None and tuple(s_wi.shape) == (nprog, WP) and tuple(s_wo.shape) == (nprog, HO),
                      f"gdn_core_tkg: s_wi {tuple(s_wi.shape)} s_wo {None if s_wo is None else tuple(s_wo.shape)}")
    kernel_assert(tuple(conv_rows.shape) == (NS * W6, C) and tuple(ssm_rows.shape) == (NS, HV * D * D)
                  and tuple(pend_rows.shape) == (NS, nprog * D * PW) and tuple(conv_cm.shape) == (D, CT, KC),
                  f"gdn_core_tkg: conv {tuple(conv_rows.shape)} ssm {tuple(ssm_rows.shape)} "
                  f"pend {tuple(pend_rows.shape)}")
    kernel_assert(tuple(crd.shape) == (1, B) and tuple(cwr.shape) == (1, B) and tuple(sel.shape) == (1, B * (L + 1)),
                  "gdn_core_tkg: crd / cwr [1, B], sel [1, B (L + 1)]")
    Q4 = min(4, B)  # requests per fold transpose tile (one per 32-partition quadrant)
    kernel_assert(N <= D and B % Q4 == 0 and SPLIT * L <= QUAD and W6 * B <= D, f"gdn_core_tkg: B={B} L={L}")
    NBT = B // Q4
    NE = N + N % 2  # even PSUM column stride of the bf16 transposes (a PSUM slice must start 4-byte aligned)
    BTE = B * NTAP + (B * NTAP) % 2
    NR = QUAD * (Q4 - 1) + SPLIT * L  # rows of a fold transpose tile
    off_z, off_b = NTL * D, (NTL + Hp) * D
    PAIRS = _pairs(L)
    NPR = len(PAIRS)
    pidx = {p: i for i, p in enumerate(PAIRS)}

    f32, bf16, fp8, i32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    st = nisa.dge_mode.none
    cdt = conv_rows.dtype
    sdt = ssm_rows.dtype
    wdt = fp8 if fp8_w else bf16
    wi_in = wi if (not fp8_w or wi.dtype == fp8) else wi.view(fp8)
    wo_in = wo if (not fp8_w or wo.dtype == fp8) else wo.view(fp8)
    use_bf16_sin = bf16_sin and (sdt != f32)
    fold_split = 1 if (bf16_fold1 and use_bf16_sin) else SPLIT
    NR_f = QUAD * (Q4 - 1) + fold_split * L
    NR_f += NR_f % 2  # even row count for bf16 transpose safety on odd L (e.g. L=3, fold_split=1)
    cp_eng = vec if no_pool else pool
    part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
    ba_h = nl.ndarray((nprog, N, 2 * Hp), dtype=bf16, buffer=nl.shared_hbm)  # b | a rows -> partition broadcast

    # ================= offsets: one [1, 1] tile per request and table
    def offsets(tab):
        t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp)
        out = []
        for b in range(B):
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
            out.append(ob)
        return out

    offs = offsets(slots)
    ords = offsets(crd)
    owr = offsets(cwr)

    # ================= loads: x, the first in_proj chunks, every request's state / record / window, constants
    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=st)
    WI = [None] * KH
    ring = ring_ if 0 < ring_ < KH else KH
    WQ = {"st": (None,), "st_w": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]

    def wdma(dst, src, i):  # weight chunk i: static, or hardware DGE on queue WQ[i % len(WQ)] (full contiguous rows)
        q = WQ[i % len(WQ)]
        if q is None:
            nisa.dma_copy(dst=dst, src=src, dge_mode=st)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q)

    def load_wi(kc):
        t = nl.ndarray((D, WP), dtype=wdt, buffer=nl.sbuf)
        wdma(t, wi_in[pid, :, kc * WP:(kc + 1) * WP], kc)
        WI[kc] = t

    def load_wo():
        wo_sb = nl.ndarray((D, HV * HO), dtype=wdt, buffer=nl.sbuf)
        for g in range(HV):
            wdma(wo_sb[:, g * HO:(g + 1) * HO], wo_in[pid, :, g * HO:(g + 1) * HO], KH + g)
        swo = None
        if fp8_w:
            swo = nl.ndarray((N, HO), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=swo, src=s_wo.ap(pattern=[[0, N], [1, HO]], offset=pid * HO), dge_mode=st)
        return wo_sb, swo

    if ablate != "no_in_proj":
        for kc in range(ring):
            load_wi(kc)
    SB0 = []
    SB0_raw = []
    PD = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)  # pending records [d, b, k | u | a]
    CS = nl.ndarray((B * NTAP, CP), dtype=cdt, buffer=nl.sbuf)  # [(b, tap), channel] at the read rows
    # ssm row of a slot: "hkv" [HV, k, v] (the engine's layout: 512 B pieces per (k, head)); "pkhv" [P, k, Hp, v]
    # (one contiguous Hp x 512 B segment per partition)
    ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
              dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))

    def load_pd():
        for b in range(B):
            nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                            scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=aq if b % 2 == 0 else sp)

    def load_ssm_one(b):
        if ssm_2d_head:
            sbh = []
            for h in range(Hp):
                sh_t = nl.ndarray((D, D), dtype=sdt, buffer=nl.sbuf)
                if ablate == "no_ssm_dma":
                    nisa.memset(dst=sh_t, value=0.0)
                else:
                    nisa.dma_copy(dst=sh_t, src=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                            scalar_offset=offs[b], indirect_dim=0),
                                  dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
                sbh.append(sh_t)
            (SB0 if sdt == f32 else SB0_raw).append(sbh)
        else:
            sb = nl.ndarray((D, Hp, D), dtype=sdt, buffer=nl.sbuf)  # [k, h, v] in pool dtype (fp32 or bf16)
            if ablate == "no_ssm_dma":
                nisa.memset(dst=sb, value=0.0)
            else:
                nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)
            (SB0 if sdt == f32 else SB0_raw).append(sb)

    def load_ssm_conv():
        if sep_conv:
            for b in range(B):
                load_ssm_one(b)
            for b in range(B):
                nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        else:
            for b in range(B):
                load_ssm_one(b)
                nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)

    def load_states():
        for b in range(B):
            load_ssm_one(b)
            nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                            scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=aq if b % 2 == 0 else sp)
            nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                          src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                           indirect_dim=0),
                          dge_mode=hw, engine=sp if b % 2 == 0 else aq)

    if ssm_late:
        load_pd()  # tiny (0.46 MB), needed immediately after in_proj; SSM (3.15 MB strided) queued behind WI[19]!
        if KH <= ring or ablate == "no_in_proj":
            load_ssm_conv()
    elif not late or KH <= ring or ablate == "no_in_proj":
        load_states()  # before the in_proj stream (late: queued right behind its last chunk)
    SEL = nl.ndarray((D, B, L + 1), dtype=f32, buffer=nl.sbuf)  # one-hot of acc, every partition
    nisa.dma_copy(dst=SEL, src=sel.ap(pattern=[[0, D], [L + 1, B], [1, L + 1]], offset=0), dge_mode=st)
    WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st)
    AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=AX, src=aux, dge_mode=st)
    s_wi_sb = None
    if fp8_w and ablate != "no_in_proj":
        s_wi_sb = nl.ndarray((N, WP), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_wi_sb, src=s_wi.ap(pattern=[[0, N], [1, WP]], offset=pid * WP), dge_mode=st)

    ones = nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
    if no_pool:
        nisa.memset(dst=ones, value=1.0)
    else:
        nisa.memset(dst=ones, value=1.0, engine=pool)
    KZ = nl.ndarray((D, Kp, NBT, D), dtype=bf16, buffer=nl.sbuf)  # fold k columns at 32 q + fold_split s + j
    UZ = nl.ndarray((D, Hp, NBT, D), dtype=bf16, buffer=nl.sbuf)  # fold u columns
    if no_pool:
        nisa.memset(dst=KZ, value=0.0)
        nisa.memset(dst=UZ, value=0.0)
    else:
        nisa.memset(dst=KZ, value=0.0, engine=pool)
        nisa.memset(dst=UZ, value=0.0, engine=pool)

    # ================= in_proj: x^T stationary, weight chunks moving, fp32 PSUM over the KH row tiles
    # Chunk kc so (kc1 - kc0) * NE <= 2 * PSUM_F (1024 bf16 = 1 PSUM bank): single chunk for N <= 50 (B=16 L=3,
    # B=12 L=4: bit-identical), 2 chunks for N = 64 (B=16 L=4, B=32 L=4 -> 16+16) or N = 80 (B=16 L=5).
    yr = nl.ndarray((N, WP), dtype=bf16, buffer=nl.sbuf)
    if ablate == "no_in_proj":
        nisa.memset(dst=yr, value=0.0)
        nisa.tensor_copy(dst=yr[0:N, 0:1], src=x_sb[0:N, 0:1], engine=vec)
        if not wo_late and ablate != "no_out_proj":
            WO, s_wo_sb = load_wo()
    else:
        xT = nl.ndarray((D, KH, N), dtype=bf16, buffer=nl.sbuf)
        ck = min(KH, (2 * PSUM_F) // NE)
        for kc0 in range(0, KH, ck):
            kc1 = min(KH, kc0 + ck)
            pxt = nl.ndarray((D, kc1 - kc0, NE), dtype=bf16, buffer=nl.psum)
            for kc in range(kc0, kc1):
                nisa.nc_transpose(dst=pxt[:, kc - kc0, 0:N], data=x_sb[0:N, kc * D:(kc + 1) * D], engine=tens)
            nisa.tensor_copy(dst=xT[:, kc0:kc1, :], src=pxt[:, :, 0:N], engine=vec)
        banks = [(c0, min(PSUM_F, WP - c0)) for c0 in range(0, WP, PSUM_F)]
        PY = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in banks]
        for kc in range(KH):
            for j, (c0, cw) in enumerate(banks):
                nisa.nc_matmul(dst=PY[j][0:N, 0:cw], stationary=xT[:, kc, :], moving=WI[kc][:, c0:c0 + cw],
                               accumulate=(kc > 0))
            if kc + ring < KH:
                load_wi(kc + ring)
                if kc + ring == KH - 1:
                    if ssm_late:
                        load_ssm_conv()
                    elif late:
                        load_states()
        if not wo_late and ablate != "no_out_proj":
            WO, s_wo_sb = load_wo()
        if fp8_w:
            yr_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr_f[0:N, 0:cw], src=PY[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=yr[0:N, c0:c0 + cw], data1=yr_f[0:N, 0:cw],
                                   data2=s_wi_sb[0:N, c0:c0 + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr[0:N, c0:c0 + cw], src=PY[j][0:N, 0:cw], engine=act)
    nisa.dma_copy(dst=ba_h[pid], src=yr[0:N, off_b:off_b + 2 * Hp], dge_mode=st)
    if not defer_abr:
        ABr = nl.ndarray((D, N, 2, Hp), dtype=bf16, buffer=nl.sbuf)  # [d, row, b | a, h] on every partition
        nisa.dma_copy(dst=ABr, src=ba_h.ap(pattern=[[0, D], [2 * Hp, N], [Hp, 2], [1, Hp]], offset=pid * N * 2 * Hp),
                      dge_mode=st)

    # ================= the deferred commit: S_in = C(acc) S_base + sum_s P(acc, s) k_s u_s^T
    def esel(j):  # one-hot (acc == j) as [d, h, b]
        return SEL[:, :, j].expand_dim(1).broadcast(1, Hp)

    def new3():
        return nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

    def vt(dst, x1, x2, op):
        nisa.tensor_tensor(dst=dst, data1=x1, data2=x2, op=op, engine=vec)

    if ablate == "no_commit":
        # Ablation: skip fold compute, write S_base straight back to isolate deferred-commit compute time.
        if ablate != "no_ssm_dma":
            S_wb = SB0_raw if use_bf16_sin else SB0
            for b in range(B):
                if ssm_2d_head:
                    for h in range(Hp):
                        nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                      scalar_offset=offs[b], indirect_dim=0),
                                      src=S_wb[b][h], dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
                else:
                    nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  src=S_wb[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
    else:
        KPd = nl.ndarray((D, B, Kp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=KPd, src=PD[:, :, 0:Kp * L], engine=cp_eng)
        UPd = nl.ndarray((D, B, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=UPd, src=PD[:, :, Kp * L:(Kp + Hp) * L], engine=cp_eng)
        APd = nl.ndarray((D, B, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=APd, src=PD[:, :, (Kp + Hp) * L:PW], engine=vec)
        a_ = APd.reshape((D, B, Hp, L)).permute((0, 2, 1, 3))  # [d, h, b, s]

        cpre = []  # C(t + 1) = a_0 .. a_t
        for t in range(L):
            if t == 0:
                cpre.append(a_[:, :, :, 0])
            else:
                c = new3()
                vt(c, cpre[t - 1], a_[:, :, :, t], nl.multiply)
                cpre.append(c)
        c0 = new3()
        nisa.tensor_copy(dst=c0, src=esel(0), engine=vec)
        tm_sc = new3() if reuse_scratch else None
        pr_sc = new3() if reuse_scratch else None
        for t in range(L):
            tm = tm_sc if reuse_scratch else new3()
            vt(tm, esel(t + 1), cpre[t], nl.multiply)
            vt(c0, c0, tm, nl.add)
        MS = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # m_s = sum_{t >= s} (acc == t + 1) P(t + 1, s)
        for s in range(L):
            ms = MS[:, :, :, s]
            nisa.tensor_copy(dst=ms, src=esel(s + 1), engine=vec)
            pr = None
            for t in range(s + 1, L):
                if pr is None:
                    pr = a_[:, :, :, t]
                else:
                    p2 = pr_sc if reuse_scratch else new3()
                    vt(p2, pr, a_[:, :, :, t], nl.multiply)
                    pr = p2
                tm = tm_sc if reuse_scratch else new3()
                vt(tm, esel(t + 1), pr, nl.multiply)
                vt(ms, ms, tm, nl.add)
        # u' = m u (column form [v, h, b, s]), bf16 (fold_split=1 when bf16 ssm, or hi/lo fold_split=4 for fp32 ssm)
        UM = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        vt(UM, UPd.reshape((D, B, Hp, L)).permute((0, 2, 1, 3)), MS, nl.multiply)
        UH = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=UH, op=nl.copy, data=UM)
        else:
            nisa.tensor_copy(dst=UH, src=UM, engine=pool)
        k_ = KPd.reshape((D, B, Kp, L)).permute((0, 2, 1, 3))  # [d, kh, b, s]
        KHf = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=KHf, op=nl.copy, data=k_)
        else:
            nisa.tensor_copy(dst=KHf, src=k_, engine=pool)
        if fold_split == 1:
            if Q4 == D // QUAD:
                nisa.tensor_copy(dst=KZ.reshape((D, Kp * NBT * Q4, QUAD))[:, :, 0:L],
                                 src=KHf.reshape((D, Kp * NBT * Q4, L)), engine=cp_eng)
                nisa.tensor_copy(dst=UZ.reshape((D, Hp * NBT * Q4, QUAD))[:, :, 0:L],
                                 src=UH.reshape((D, Hp * NBT * Q4, L)), engine=cp_eng)
            else:
                KZv = KZ.reshape((D, Kp * NBT, D // QUAD, QUAD))
                UZv = UZ.reshape((D, Hp * NBT, D // QUAD, QUAD))
                for s in range(L):
                    nisa.tensor_copy(dst=KZv[:, :, 0:Q4, s], src=KHf[:, :, :, s].reshape((D, Kp * NBT, Q4)),
                                     engine=cp_eng)
                    nisa.tensor_copy(dst=UZv[:, :, 0:Q4, s], src=UH[:, :, :, s].reshape((D, Hp * NBT, Q4)),
                                     engine=cp_eng)
        else:
            UL = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=UL, data1=UM, data2=UH, op=nl.subtract, engine=cp_eng)
            KLf = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=KLf, data1=k_, data2=KHf, op=nl.subtract, engine=cp_eng)
            KZv = KZ.reshape((D, Kp * NBT, D // QUAD, QUAD))
            UZv = UZ.reshape((D, Hp * NBT, D // QUAD, QUAD))
            for s in range(L):
                for j in range(SPLIT):
                    ks = KHf if j < 2 else KLf
                    us = UH if j % 2 == 0 else UL
                    nisa.tensor_copy(dst=KZv[:, :, 0:Q4, SPLIT * s + j], src=ks[:, :, :, s].reshape((D, Kp * NBT, Q4)),
                                     engine=cp_eng)
                    nisa.tensor_copy(dst=UZv[:, :, 0:Q4, SPLIT * s + j], src=us[:, :, :, s].reshape((D, Hp * NBT, Q4)),
                                     engine=cp_eng)
        KRf, URf = [], []
        for kh in range(Kp):
            kr_k, ur_k = [], []
            for bt in range(NBT):
                pk = nl.ndarray((NR_f, D), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=pk, data=KZ[:, kh, bt, 0:NR_f], engine=tens)
                kr = nl.ndarray((NR_f, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kr, src=pk, engine=act)
                kr_k.append(kr)
                pu = nl.ndarray((NR_f, rep, D), dtype=bf16, buffer=nl.psum)
                for r in range(rep):
                    nisa.nc_transpose(dst=pu[:, r, :], data=UZ[:, kh * rep + r, bt, 0:NR_f], engine=tens)
                ur = nl.ndarray((NR_f, rep, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ur, src=pu, engine=act)
                ur_k.append(ur)
            KRf.append(kr_k)
            URf.append(ur_k)
        K_f = fold_split * L
        if use_bf16_sin and direct_bf16_commit:
            # Direct in-place BF16 VectorE STT (hardware casts BF16->F32, computes c0*S + po in F32, rounds to BF16):
            # ZERO sbf buffer, ZERO 3.14M cast passes, ZERO GpSimd, ZERO cross-b WAR serialization across b=0..B-1!
            for b in range(B):
                bt, p0 = b // Q4, QUAD * (b % Q4)
                for kh in range(Kp):
                    po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KRf[kh][bt][p0:p0 + K_f, :],
                                   moving=URf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D)))
                    for r in range(rep):
                        h = kh * rep + r
                        nisa.scalar_tensor_tensor(dst=SB0_raw[b][:, h, :], data=SB0_raw[b][:, h, :], op0=nl.multiply,
                                                  operand0=c0[:, h, b:b + 1], op1=nl.add, operand1=po[:, r, :])
                if ablate != "no_ssm_dma":
                    nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  src=SB0_raw[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
        elif use_bf16_sin and sbf_pingpong:
            # 2-slot per-head ping-pong sbf_h[2] (only 1 KB/part SBUF!) + 3-engine pipeline:
            # ScalarE (activation copy bf16->f32) | VectorE (STT) | GpSimd (tensor_copy f32->bf16) | HWDGE write-back!
            sbf_h = [nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
            for b in range(B):
                bt, p0 = b // Q4, QUAD * (b % Q4)
                for kh in range(Kp):
                    po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KRf[kh][bt][p0:p0 + K_f, :],
                                   moving=URf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D)))
                    for r in range(rep):
                        h = kh * rep + r
                        cur = sbf_h[(b * Hp + h) & 1]
                        s_tile = SB0_raw[b][h] if ssm_2d_head else SB0_raw[b][:, h, :]
                        nisa.activation(dst=cur, op=nl.copy, data=s_tile)
                        nisa.scalar_tensor_tensor(dst=cur, data=cur, op0=nl.multiply,
                                                  operand0=c0[:, h, b:b + 1], op1=nl.add, operand1=po[:, r, :])
                        nisa.tensor_copy(dst=s_tile, src=cur, engine=pool)
                        if ssm_2d_head and ablate != "no_ssm_dma":
                            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                          scalar_offset=offs[b], indirect_dim=0),
                                          src=s_tile, dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
                if (not ssm_2d_head) and ablate != "no_ssm_dma":
                    nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  src=SB0_raw[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
        elif use_bf16_sin:
            # Single reused fp32 tile across b (-46 KB/part SBUF!); rounds committed S_in back into SB0_raw[b]
            sbf = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
            for b in range(B):
                nisa.tensor_copy(dst=sbf, src=SB0_raw[b], engine=vec)
                bt, p0 = b // Q4, QUAD * (b % Q4)
                for kh in range(Kp):
                    po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KRf[kh][bt][p0:p0 + K_f, :],
                                   moving=URf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D)))
                    for r in range(rep):
                        h = kh * rep + r
                        nisa.scalar_tensor_tensor(dst=sbf[:, h, :], data=sbf[:, h, :], op0=nl.multiply,
                                                  operand0=c0[:, h, b:b + 1], op1=nl.add, operand1=po[:, r, :])
                nisa.tensor_copy(dst=SB0_raw[b], src=sbf, engine=vec)
                if ablate != "no_ssm_dma":
                    nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  src=SB0_raw[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
        else:
            for b in range(B):
                if sdt != f32:
                    sbf = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=sbf, src=SB0_raw[b], engine=vec)
                    SB0.append(sbf)
                bt, p0 = b // Q4, QUAD * (b % Q4)
                for kh in range(Kp):
                    po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KRf[kh][bt][p0:p0 + K_f, :],
                                   moving=URf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D)))
                    for r in range(rep):
                        h = kh * rep + r
                        s_tile = SB0[b][h] if ssm_2d_head else SB0[b][:, h, :]
                        nisa.scalar_tensor_tensor(dst=s_tile, data=s_tile, op0=nl.multiply,
                                                  operand0=c0[:, h, b:b + 1], op1=nl.add, operand1=po[:, r, :])
                if ablate != "no_ssm_dma":
                    if ssm_2d_head:
                        for h in range(Hp):
                            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                          scalar_offset=offs[b], indirect_dim=0),
                                          src=SB0[b][h], dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
                    else:
                        if sdt != f32:
                            sbw = nl.ndarray((D, Hp, D), dtype=sdt, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=sbw, src=SB0[b], engine=vec)
                            s_src = sbw
                        else:
                            s_src = SB0[b]
                        nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                      src=s_src, dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)

    if wo_late and wo_after_commit and ablate != "no_out_proj":
        WO, s_wo_sb = load_wo()
    if defer_abr:
        ABr = nl.ndarray((D, N, 2, Hp), dtype=bf16, buffer=nl.sbuf)  # [d, row, b | a, h] on every partition
        nisa.dma_copy(dst=ABr, src=ba_h.ap(pattern=[[0, D], [2 * Hp, N], [Hp, 2], [1, Hp]], offset=pid * N * 2 * Hp),
                      dge_mode=st)

    if ablate == "no_conv_recur":
        # Ablation: keep in_proj, deferred commit (SSM r/w), conv/pend write-backs, WO load, sendrecv & out_proj;
        # skip conv1d + gates + l2norm + S_in + PR/DT + u,o recurrence + RMSNorm to isolate middle-compute µs.
        NSt_z = nl.ndarray((B * W6, CP), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=NSt_z, value=0.0)
        nisa.tensor_copy(dst=NSt_z[0:B * NTAP, 0:CP], src=CS, engine=vec)
        for b in range(B):
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt_z[b * W6:(b + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PD[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        if wo_late and not wo_after_commit:
            WO, s_wo_sb = load_wo()
        yb = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=yb, value=0.0)
        S_live = SB0_raw if use_bf16_sin else SB0
        yb_2d = yb.reshape((D, Hp * N))
        nisa.tensor_copy(dst=yb_2d[:, 0:1], src=(S_live[0][0] if ssm_2d_head else S_live[0][:, 0, :])[:, 0:1],
                         engine=vec)
        nisa.tensor_copy(dst=yb_2d[0:N, 1:2], src=yr[0:N, 0:1], engine=vec)
        nisa.tensor_copy(dst=yb_2d[0:N, 2:3], src=ABr[0:N, 0, 0, 0:1], engine=vec)
    else:
        # ================= channel-major window F[d, tile, b, pos]: pos 0..2 the read taps (exact transposes in the pool
        # dtype, one bf16 rounding), pos 3.. this step's inputs; and z
        pw = nl.ndarray((D, NTL, BTE), dtype=cdt, buffer=nl.psum)
        for l in range(NTL):
            nisa.nc_transpose(dst=pw[:, l, 0:B * NTAP], data=CS[0:B * NTAP, l * D:(l + 1) * D], engine=tens)
        px = nl.ndarray((D, NTL, NE), dtype=bf16, buffer=nl.psum)
        for l in range(NTL):
            nisa.nc_transpose(dst=px[:, l, 0:N], data=yr[0:N, l * D:(l + 1) * D], engine=tens)
        pz = nl.ndarray((D, Hp, NE), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=pz[:, h, 0:N], data=yr[0:N, off_z + h * D:off_z + (h + 1) * D], engine=tens)
        F = nl.ndarray((D, NTL, B, W6), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=F[:, :, :, 0:NTAP], src=pw[:, :, 0:B * NTAP].reshape((D, NTL, B, NTAP)), engine=vec)
        nisa.tensor_copy(dst=F[:, :, :, NTAP:W6], src=px[:, :, 0:N].reshape((D, NTL, B, L)), engine=vec)

        def store_conv_window():
            NSt = nl.ndarray((B * W6, NTL, D), dtype=cdt, buffer=nl.sbuf)
            for l in range(NTL):
                pt = nl.ndarray((B * W6, D), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=F[:, l, :, :].reshape((D, B * W6)), engine=tens)
                nisa.tensor_copy(dst=NSt[:, l, :], src=pt, engine=act)
            for b in range(B):
                nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                               indirect_dim=0),
                              src=NSt[b * W6:(b + 1) * W6, :, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp)

        if early_nst:
            store_conv_window()

        # ================= gates on every partition: [d, h, b, t]
        BETA = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=BETA.reshape((D, Hp, N)), op=nl.sigmoid, data=ABr[:, :, 0, :].permute((0, 2, 1)))
        SG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # sigmoid(z)
        nisa.activation(dst=SG.reshape((D, Hp, N)), op=nl.sigmoid, data=pz[:, :, 0:N])
        xg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xg, data1=ABr[:, :, 1, :].permute((0, 2, 1)),
                           data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, N), op=nl.add, engine=vec)
        spl = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=xg)
        gg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gg, data1=spl, data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, N),
                           op=nl.multiply, engine=vec)
        AG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # a_t = e^{g_t}
        nisa.activation(dst=AG.reshape((D, Hp, N)), op=nl.exp, data=gg)

        # ================= causal conv (fp32, torch's tap order) + SiLU -> bf16 Y[d, tile, b, t]
        def wtap(j):
            return WC[:, :, j].expand_dim(2).broadcast(2, B).expand_dim(3).broadcast(3, L)

        acc = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=F[:, :, :, 0:L], data2=wtap(0), op=nl.multiply, engine=vec)
        if reuse_scratch:
            tmp_c = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
            for j in range(1, KC):
                nisa.tensor_tensor(dst=tmp_c, data1=F[:, :, :, j:j + L], data2=wtap(j), op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp_c, op=nl.add, engine=vec)
        else:
            for j in range(1, KC):
                tmp = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp, data1=F[:, :, :, j:j + L], data2=wtap(j), op=nl.multiply, engine=vec)
                acc2 = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=acc2, data1=acc, data2=tmp, op=nl.add, engine=vec)
                acc = acc2
        Y = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Y, op=nl.silu, data=acc)

        if not early_nst:
            store_conv_window()

        # ================= l2norm of q (x 128^-0.5) and k: replicated fp32 sums (ones matmul), rsqrt
        sq = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
        pss = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * N)), stationary=ones, moving=sq.reshape((D, 2 * Kp * N)))
        sse = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                           operand1=float(D), engine=vec)
        nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
        rn = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=rn, op=nl.rsqrt, data=sse)
        else:
            nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        QK = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)  # [d, q (Kp) | k (Kp), b, t]
        nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
        QN = QK[:, 0:Kp]
        KN = QK[:, Kp:2 * Kp]
        MV = nl.ndarray((D, Kp, B, L, 2), dtype=bf16 if use_bf16_sin else f32, buffer=nl.sbuf)
        if no_pool:
            MV2 = MV.reshape((D, Kp * B * L, 2))
            nisa.tensor_copy(dst=MV2[:, :, 0], src=KN.reshape((D, Kp * B * L)), engine=vec)
            nisa.tensor_copy(dst=MV2[:, :, 1], src=QN.reshape((D, Kp * B * L)), engine=vec)
        else:
            nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
            nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

        # ================= S_in products: one matmul per (request, head), S_in the stationary (1-pass bf16 when
        # use_bf16_sin, else 4-pass fp32)
        do_wo_after_sin = wo_late and (not wo_after_commit) and (ablate != "no_out_proj")
        if ablate == "no_sin":
            PPS = nl.ndarray((D, Hp, B * 2 * L), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=PPS, value=0.0)
            PPV = PPS.reshape((D, Hp, B, 2 * L))

            def pp_col(c):
                return PPV[:, :, :, c]

            if do_wo_after_sin:
                WO, s_wo_sb = load_wo()
        elif Hp * B * 2 * L <= PSUM_F:  # within one bank's size (TP4, L 3: B <= 14; B8 / B12 compile as is)
            PP = nl.ndarray((D, Hp, B, 2 * L), dtype=f32, buffer=nl.psum)  # [v, h, b, (t, k | q)]

            def pp_mm(h, b):
                return PP[:, h, b, :]

            def pp_col(c):
                return PP[:, :, :, c]

            S_mat = SB0_raw if use_bf16_sin else SB0
            for b in range(B):
                for h in range(Hp):
                    s_tile = S_mat[b][h] if ssm_2d_head else S_mat[b][:, h, :]
                    nisa.nc_matmul(dst=pp_mm(h, b), stationary=s_tile,
                                   moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
            if do_wo_after_sin:
                WO, s_wo_sb = load_wo()
        else:  # B16: whole PSUM banks of BPB requests each, then one SBUF copy [v, h, (b, t, k | q)]
            # (at TP4, Hp 6: B16's packed 2,304 B crossed a bank inside one matmul output, NCC_IBIR110)
            BPB = PSUM_F // (Hp * 2 * L)
            NBK = -(-B // BPB)
            kernel_assert(NBK <= 2, f"gdn_core_tkg: S_in products B={B} L={L} Hp={Hp}: {NBK} PSUM banks")
            PB = [nl.ndarray((D, PSUM_F), dtype=f32, buffer=nl.psum) for _ in range(NBK)]

            def pp_mm(h, b):
                k, bl = divmod(b, BPB)
                o = (h * BPB + bl) * 2 * L
                return PB[k][:, o:o + 2 * L]

            S_mat = SB0_raw if use_bf16_sin else SB0
            PPS = nl.ndarray((D, Hp, B * 2 * L), dtype=f32, buffer=nl.sbuf)
            if early_pb0:
                # Overlap PB[0] ScalarE evacuation with PB[1] TensorE matmuls; launch WO once S_mat is dead!
                for k in range(NBK):
                    b0, nb = k * BPB, min(BPB, B - k * BPB)
                    for b in range(b0, b0 + nb):
                        for h in range(Hp):
                            s_tile = S_mat[b][h] if ssm_2d_head else S_mat[b][:, h, :]
                            nisa.nc_matmul(dst=pp_mm(h, b), stationary=s_tile,
                                           moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
                    if k == NBK - 1 and do_wo_after_sin:
                        WO, s_wo_sb = load_wo()
                    for h in range(Hp):
                        o = h * BPB * 2 * L
                        nisa.tensor_copy(dst=PPS[:, h, b0 * 2 * L:(b0 + nb) * 2 * L], src=PB[k][:, o:o + nb * 2 * L],
                                         engine=act)
            else:
                for b in range(B):
                    for h in range(Hp):
                        s_tile = S_mat[b][h] if ssm_2d_head else S_mat[b][:, h, :]
                        nisa.nc_matmul(dst=pp_mm(h, b), stationary=s_tile,
                                       moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
                if do_wo_after_sin:
                    WO, s_wo_sb = load_wo()
                for k in range(NBK):
                    b0, nb = k * BPB, min(BPB, B - k * BPB)
                    for h in range(Hp):
                        o = h * BPB * 2 * L
                        nisa.tensor_copy(dst=PPS[:, h, b0 * 2 * L:(b0 + nb) * 2 * L], src=PB[k][:, o:o + nb * 2 * L],
                                         engine=act)
            PPV = PPS.reshape((D, Hp, B, 2 * L))

            def pp_col(c):
                return PPV[:, :, :, c]

        # ================= dot products per (K head, request), replicated, expanded to the V heads
        PR = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.sbuf)
        for i, (kind, s, t) in enumerate(PAIRS):
            a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
            a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
            nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=cp_eng)
        DT = nl.ndarray((D, NPR, Hp, B), dtype=f32, buffer=nl.sbuf)
        if NPR * Kp * B <= PSUM_F:
            pdt = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * B)), stationary=ones, moving=PR.reshape((D, NPR * Kp * B)))
            for kh in range(Kp):
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)
        else:  # e.g. B=16 L=5 (NPR=25, Kp=2: 800 > 512): one PSUM bank per K head (<= 400 <= 512)
            pr_k = nl.ndarray((D, NPR, B), dtype=f32, buffer=nl.sbuf)
            for kh in range(Kp):
                nisa.tensor_copy(dst=pr_k, src=PR[:, :, kh, :], engine=vec)
                pdt = nl.ndarray((D, NPR, B), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pdt.reshape((D, NPR * B)), stationary=ones,
                               moving=pr_k.reshape((D, NPR * B)))
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt.expand_dim(2).broadcast(2, rep), engine=act)

        # ================= u, o for every (head, request, token): [v, h, b] vector algebra
        U = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        O = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        A = []  # A_t
        DEC = {}  # D(t, s), s < t
        for t in range(L):
            at = AG[:, :, :, t]
            if t == 0:
                A.append(at)
            else:
                xa = new3()
                vt(xa, A[t - 1], at, nl.multiply)
                A.append(xa)
                for s in range(t):
                    if s == t - 1:
                        DEC[(t, s)] = at
                    else:
                        ya = new3()
                        vt(ya, DEC[(t - 1, s)], at, nl.multiply)
                        DEC[(t, s)] = ya
        if reuse_scratch:
            tw, tc, tcu = new3(), new3(), new3()
            for t in range(L):
                vt(tw, A[t], pp_col(2 * t), nl.multiply)  # A_t S0^T k_t
                for s in range(t):
                    vt(tc, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                    vt(tcu, tc, U[:, :, :, s], nl.multiply)
                    vt(tw, tw, tcu, nl.add)
                vt(tc, Y[:, 2 * Kp:2 * Kp + Hp, :, t], tw, nl.subtract)  # v_t - (..)
                vt(U[:, :, :, t], tc, BETA[:, :, :, t], nl.multiply)
            for t in range(L):
                vt(tw, A[t], pp_col(2 * t + 1), nl.multiply)  # A_t S0^T q_t
                for s in range(t):
                    vt(tc, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                    vt(tcu, tc, U[:, :, :, s], nl.multiply)
                    vt(tw, tw, tcu, nl.add)
                vt(tc, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
                vt(O[:, :, :, t], tw, tc, nl.add)
        else:
            for t in range(L):
                w = new3()
                vt(w, A[t], pp_col(2 * t), nl.multiply)  # A_t S0^T k_t
                for s in range(t):
                    c = new3()
                    vt(c, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                    cu = new3()
                    vt(cu, c, U[:, :, :, s], nl.multiply)
                    w2 = new3()
                    vt(w2, w, cu, nl.add)
                    w = w2
                vmw = new3()
                vt(vmw, Y[:, 2 * Kp:2 * Kp + Hp, :, t], w, nl.subtract)  # v_t - (..)
                vt(U[:, :, :, t], vmw, BETA[:, :, :, t], nl.multiply)
            for t in range(L):
                o = new3()
                vt(o, A[t], pp_col(2 * t + 1), nl.multiply)  # A_t S0^T q_t
                for s in range(t):
                    c2 = new3()
                    vt(c2, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                    cu2 = new3()
                    vt(cu2, c2, U[:, :, :, s], nl.multiply)
                    o2 = new3()
                    vt(o2, o, cu2, nl.add)
                    o = o2
                qu = new3()
                vt(qu, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
                vt(O[:, :, :, t], o, qu, nl.add)

        # ================= this step's record (k_t, u_t, a_t) -> the slot's pending row
        PDn = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=PDn[:, :, 0:Kp * L].reshape((D, B, Kp, L)), src=KN.permute((0, 2, 1, 3)), engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, Kp * L:(Kp + Hp) * L].reshape((D, B, Hp, L)), src=U.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, (Kp + Hp) * L:PW].reshape((D, B, Hp, L)), src=AG.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PDn[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq)

        # ================= gated RMSNorm (o rounded to bf16 first, as torch) -> yh^T [v, h, b, t] bf16
        Ob = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=Ob, op=nl.copy, data=O)
        else:
            nisa.tensor_copy(dst=Ob, src=O, engine=pool)
        osq = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=Ob)
        pms = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pms.reshape((D, Hp * N)), stationary=ones, moving=osq.reshape((D, Hp * N)))
        mse = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS, engine=vec)
        rs = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=rs, op=nl.rsqrt, data=mse)
        else:
            nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        y1 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=vec)
        y2 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=vec)
        yb = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=yb, data1=y2, data2=SG, op=nl.multiply, engine=vec)

    # ================= out_proj: swap yh^T halves, program p's output columns over all HV heads
    if nprog > 1:
        ybp = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.sendrecv(src=yb, dst=ybp, send_to_rank=(1 - pid), recv_from_rank=(1 - pid), pipe_id=0)
    osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
    if ablate == "no_out_proj":
        nisa.memset(dst=osb, value=0.0)
        nisa.tensor_copy(dst=osb[0:N, 0:N], src=yb[:, 0].reshape((D, N))[0:N, 0:N], engine=vec)
        if nprog > 1:
            nisa.tensor_copy(dst=osb[0:N, N:2 * N], src=ybp[:, 0].reshape((D, N))[0:N, 0:N], engine=vec)
    else:
        obanks = [(c0, min(PSUM_F, HO - c0)) for c0 in range(0, HO, PSUM_F)]
        PO = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in obanks]
        for g in range(HV):
            gp, gl = g // Hp, g % Hp
            src = yb if (nprog == 1 or gp == pid) else ybp
            for j, (c0, cw) in enumerate(obanks):
                nisa.nc_matmul(dst=PO[j][0:N, 0:cw], stationary=src[:, gl].reshape((D, N)),
                               moving=WO[:, g * HO + c0:g * HO + c0 + cw], accumulate=(g > 0))
        if fp8_w:
            osb_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb_f[0:N, 0:cw], src=PO[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=osb[0:N, c0:c0 + cw], data1=osb_f[0:N, 0:cw],
                                   data2=s_wo_sb[0:N, c0:c0 + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb[0:N, c0:c0 + cw], src=PO[j][0:N, 0:cw], engine=act)
    nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st)
    return part


def _gdn_core_mb_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                      wq, lay, ring_, mb_size=8, direct_bf16_commit=True, bf16_fold1=False,
                      mb_prefetch="after_sin", mb0_load="late", wo_last_after_commit=False,
                      wo_schedule=None, local_first_out=False, fast_rsqrt=False, direct_fold_t=False,
                      in_sbuf_ba=False, no_pool=False,
                      s_wi=None, s_wo=None, ablate=None):
    """In-kernel micro-batched G1 GDN decode core (`mb_size=8`: 2x8 for B=16, 8+4 for B=12, 8 for B=8).

    Shares ONE `in_proj` (`WI` loaded once) and ONE `out_proj` (`WO` loaded once) across micro-batches while cutting
    peak live SBUF to ~51 KB/part (zero B=16 compiler spills!), fitting `S_in` products into ONE PSUM bank `PP`
    (zero `PPS` SBUF copy!), keeping `d2h2`'s proven `GpSimd` (`engine=pool`) balance and `hw2` HWDGE `WI`/`WO`,
    and using `d2h4_dir`'s direct in-place BF16 VectorE `STT` commit (zero `sbf`, -3.14M cast elems, zero WAR).

    GDN V2 (`d2h7_*`) opt-in flags (all False/legacy by default so `d2h5_mb8_s1` is unchanged):
      - `wq="st_w"`          : static `dge_mode.none` WI/WO (3 parallel DMA streams, frees `sp`/`aq` HWDGE + ScalarE)
      - `local_first_out`    : load WO & accumulate local `Hp` heads before waiting on `sendrecv(yb -> ybp)`
      - `fast_rsqrt`         : move `rn` / `rs` fp32 `rsqrt` from 8-core GpSimd onto 128-lane ScalarE hardware LUT
      - `direct_fold_t`      : direct `(L, D)` per-request fold transposes (kills `1.05 MB` `KZ_m`/`UZ_m` memset+pack)
      - `wo_schedule`        : `"after_in_proj"` overlaps `WO` (`st`) across both micro-batches (>120 KB/part headroom)
      - `in_sbuf_ba`         : pure in-SBUF `b`/`a` broadcast via `nc_transpose` + `nc_matmul` (kills `ba_h` HBM + ABr)
      - `no_pool`            : move remaining bulk `PR`/`PDn`/`Ob`/`UH`/`KHf`/`MV`/`ones` off GpSimd -> Vec/Act
    """
    N, H = x.shape
    B = slots.shape[1]
    NA = aux.shape[1]
    HV = (NA - 1) // 2
    CT = conv_cm.shape[1]
    C = CT * D
    HK = (C - HV * D) // (2 * D)
    L = N // B
    W6 = NTAP + L
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(HK > 0 and HV % HK == 0 and C == (2 * HK + HV) * D and N == B * L,
                  f"gdn_core_mb_tkg: C={C} HV={HV} N={N} B={B}")
    kernel_assert(HK % nprog == 0 and H % (D * nprog) == 0, f"gdn_core_mb_tkg: {HK} K heads / H {H} over {nprog}")
    rep = HV // HK
    Kp = HK // nprog
    Hp = Kp * rep
    h0 = pid * Hp
    NTL = 2 * Kp + Hp
    CP = NTL * D
    KH = H // D
    WP = (NTL + Hp) * D + 2 * Hp
    HO = H // nprog
    PW = (Kp + 2 * Hp) * L
    NS = ssm_rows.shape[0]
    fp8_w = s_wi is not None
    kernel_assert(tuple(wi.shape) == (nprog, D, KH * WP) and tuple(wo.shape) == (nprog, D, HV * HO),
                  f"gdn_core_mb_tkg: wi {tuple(wi.shape)} wo {tuple(wo.shape)}")
    if fp8_w:
        kernel_assert(s_wo is not None and tuple(s_wi.shape) == (nprog, WP) and tuple(s_wo.shape) == (nprog, HO),
                      f"gdn_core_mb_tkg: s_wi {tuple(s_wi.shape)} s_wo {None if s_wo is None else tuple(s_wo.shape)}")
    kernel_assert(tuple(conv_rows.shape) == (NS * W6, C) and tuple(ssm_rows.shape) == (NS, HV * D * D)
                  and tuple(pend_rows.shape) == (NS, nprog * D * PW) and tuple(conv_cm.shape) == (D, CT, KC),
                  f"gdn_core_mb_tkg: conv {tuple(conv_rows.shape)} ssm {tuple(ssm_rows.shape)} "
                  f"pend {tuple(pend_rows.shape)}")
    kernel_assert(tuple(crd.shape) == (1, B) and tuple(cwr.shape) == (1, B) and tuple(sel.shape) == (1, B * (L + 1)),
                  "gdn_core_mb_tkg: crd / cwr [1, B], sel [1, B (L + 1)]")
    kernel_assert(N <= D and SPLIT * L <= QUAD, f"gdn_core_mb_tkg: B={B} L={L}")
    mbs = [(b0, min(b0 + mb_size, B)) for b0 in range(0, B, mb_size)]
    for b0, b1 in mbs:
        bm = b1 - b0
        q4m = min(4, bm)
        kernel_assert(bm % q4m == 0 and W6 * bm <= D, f"gdn_core_mb_tkg: invalid micro-batch bm={bm} L={L}")

    NE = N + N % 2
    off_z, off_b = NTL * D, (NTL + Hp) * D
    PAIRS = _pairs(L)
    NPR = len(PAIRS)
    pidx = {p: i for i, p in enumerate(PAIRS)}

    f32, bf16, fp8, i32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    st = nisa.dge_mode.none
    oob_err = nisa.oob_mode.error
    cdt = conv_rows.dtype
    sdt = ssm_rows.dtype
    wdt = fp8 if fp8_w else bf16
    wi_in = wi if (not fp8_w or wi.dtype == fp8) else wi.view(fp8)
    wo_in = wo if (not fp8_w or wo.dtype == fp8) else wo.view(fp8)
    use_bf16_sin = sdt != f32
    fold_split = 1 if (bf16_fold1 and use_bf16_sin) else SPLIT
    use_direct_fold_t = bool(direct_fold_t and fold_split == 1 and L % 2 == 0)
    wo_sched = wo_schedule if wo_schedule is not None else ("after_last_commit" if wo_last_after_commit else "after_sin")
    cp_eng = vec if no_pool else pool
    head_order = ([g for g in range(HV) if g // Hp == pid] + [g for g in range(HV) if g // Hp != pid]
                  if (local_first_out and nprog > 1) else list(range(HV)))
    part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
    ba_h = None if in_sbuf_ba else nl.ndarray((nprog, N, 2 * Hp), dtype=bf16, buffer=nl.shared_hbm)

    # ================= offsets: one [1, 1] tile per request and table
    def offsets(tab):
        t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp, oob_mode=oob_err)
        out = []
        for b in range(B):
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
            out.append(ob)
        return out

    offs = offsets(slots)
    ords = offsets(crd)
    owr = offsets(cwr)

    # ================= shared loads: x, WI ring, constants, micro-batch state loaders
    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=st, oob_mode=oob_err)
    WI = [None] * KH
    ring = ring_ if 0 < ring_ < KH else KH
    WQ = {"st": (None,), "st_w": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]

    def wdma(dst, src, i):
        q = WQ[i % len(WQ)]
        if q is None:
            nisa.dma_copy(dst=dst, src=src, dge_mode=st, oob_mode=oob_err)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q, oob_mode=oob_err)

    def load_wi(kc):
        t = nl.ndarray((D, WP), dtype=wdt, buffer=nl.sbuf)
        wdma(t, wi_in[pid, :, kc * WP:(kc + 1) * WP], kc)
        WI[kc] = t

    def load_wo():
        wo_sb = nl.ndarray((D, HV * HO), dtype=wdt, buffer=nl.sbuf)
        for idx, g in enumerate(head_order):
            wdma(wo_sb[:, g * HO:(g + 1) * HO], wo_in[pid, :, g * HO:(g + 1) * HO], KH + idx)
        swo = None
        if fp8_w:
            swo = nl.ndarray((N, HO), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=swo, src=s_wo.ap(pattern=[[0, N], [1, HO]], offset=pid * HO),
                          dge_mode=st, oob_mode=oob_err)
        return wo_sb, swo

    ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
              dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))
    PD_q, SB0_q, CS_q = {}, {}, {}

    def load_pd_mb(m):
        b0, b1 = mbs[m]
        bm_n = b1 - b0
        pd_m = nl.ndarray((D, bm_n, PW), dtype=f32, buffer=nl.sbuf)
        for bm in range(bm_n):
            b = b0 + bm
            nisa.dma_copy(dst=pd_m[:, bm, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                               scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=aq if b % 2 == 0 else sp, oob_mode=oob_err)
        PD_q[m] = pd_m

    def load_ssm_conv_mb(m):
        b0, b1 = mbs[m]
        bm_n = b1 - b0
        slist = []
        cs_m = nl.ndarray((bm_n * NTAP, CP), dtype=cdt, buffer=nl.sbuf)
        for bm in range(bm_n):
            b = b0 + bm
            sb = nl.ndarray((D, Hp, D), dtype=sdt, buffer=nl.sbuf)
            if ablate == "no_ssm_dma":
                nisa.memset(dst=sb, value=0.0)
            else:
                nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
            slist.append(sb)
            nisa.dma_copy(dst=cs_m[bm * NTAP:(bm + 1) * NTAP, :],
                          src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                           indirect_dim=0),
                          dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
        SB0_q[m] = slist
        CS_q[m] = cs_m

    wi_head = min(4, ring) if mb0_load == "mid_wi" else ring
    if ablate != "no_in_proj":
        for kc in range(wi_head):
            load_wi(kc)
    load_pd_mb(0)
    if mb0_load == "mid_wi" or KH <= ring or ablate == "no_in_proj":
        load_ssm_conv_mb(0)
    if ablate != "no_in_proj":
        for kc in range(wi_head, ring):
            load_wi(kc)
    WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st, oob_mode=oob_err)
    AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=AX, src=aux, dge_mode=st, oob_mode=oob_err)
    s_wi_sb = None
    if fp8_w and ablate != "no_in_proj":
        s_wi_sb = nl.ndarray((N, WP), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_wi_sb, src=s_wi.ap(pattern=[[0, N], [1, WP]], offset=pid * WP),
                      dge_mode=st, oob_mode=oob_err)
    ones = nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf)
    if no_pool:
        nisa.memset(dst=ones, value=1.0)
    else:
        nisa.memset(dst=ones, value=1.0, engine=pool)

    # ================= 1. ONE shared in_proj over all N = B * L rows (WI loaded ONCE!)
    yr = nl.ndarray((N, WP), dtype=bf16, buffer=nl.sbuf)
    if ablate == "no_in_proj":
        nisa.memset(dst=yr, value=0.0)
        nisa.tensor_copy(dst=yr[0:N, 0:1], src=x_sb[0:N, 0:1], engine=vec)
    else:
        xT = nl.ndarray((D, KH, N), dtype=bf16, buffer=nl.sbuf)
        ck = min(KH, (2 * PSUM_F) // NE)
        for kc0 in range(0, KH, ck):
            kc1 = min(KH, kc0 + ck)
            pxt = nl.ndarray((D, kc1 - kc0, NE), dtype=bf16, buffer=nl.psum)
            for kc in range(kc0, kc1):
                nisa.nc_transpose(dst=pxt[:, kc - kc0, 0:N], data=x_sb[0:N, kc * D:(kc + 1) * D], engine=tens)
            nisa.tensor_copy(dst=xT[:, kc0:kc1, :], src=pxt[:, :, 0:N], engine=vec)
        banks = [(c0, min(PSUM_F, WP - c0)) for c0 in range(0, WP, PSUM_F)]
        PY = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in banks]
        for kc in range(KH):
            for j, (c0, cw) in enumerate(banks):
                nisa.nc_matmul(dst=PY[j][0:N, 0:cw], stationary=xT[:, kc, :], moving=WI[kc][:, c0:c0 + cw],
                               accumulate=(kc > 0))
            if kc + ring < KH:
                load_wi(kc + ring)
                if kc + ring == KH - 1 and mb0_load != "mid_wi":
                    load_ssm_conv_mb(0)
        if fp8_w:
            yr_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr_f[0:N, 0:cw], src=PY[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=yr[0:N, c0:c0 + cw], data1=yr_f[0:N, 0:cw],
                                   data2=s_wi_sb[0:N, c0:c0 + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr[0:N, c0:c0 + cw], src=PY[j][0:N, 0:cw], engine=act)
    b_sb_all, a_sb_all = None, None
    if in_sbuf_ba:
        # Pure in-SBUF b/a broadcast across all D=128 partitions via nc_transpose + 1-pass BF16 nc_matmul:
        # eliminates ba_h shared_hbm write/read roundtrip and 2x ABr_m stride-0 broadcast DMAs!
        p_ba = nl.ndarray((2 * Hp, NE), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=p_ba[:, 0:N], data=yr[0:N, off_b:off_b + 2 * Hp], engine=tens)
        ba_t = nl.ndarray((2 * Hp, NE), dtype=bf16, buffer=nl.sbuf)
        if NE != N:
            nisa.memset(dst=ba_t, value=0.0)
        nisa.tensor_copy(dst=ba_t[:, 0:N], src=p_ba[:, 0:N], engine=act)
        idx_i = nl.ndarray((2 * Hp, D), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=idx_i, pattern=[[0, D]], offset=0, channel_multiplier=1)
        idx_f = nl.ndarray((2 * Hp, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx_f, src=idx_i, engine=vec)
        e_all = [nl.ndarray((2 * Hp, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2 * Hp)]
        for c in range(2 * Hp):
            nisa.tensor_scalar(dst=e_all[c], data=idx_f, op0=nl.equal, operand0=float(c), engine=vec)
        b_sb_all = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
        a_sb_all = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
        if Hp * NE <= PSUM_F:
            p_b = nl.ndarray((D, Hp, NE), dtype=f32, buffer=nl.psum)
            p_a = nl.ndarray((D, Hp, NE), dtype=f32, buffer=nl.psum)
            for h in range(Hp):
                nisa.nc_matmul(dst=p_b[:, h, :], stationary=e_all[h], moving=ba_t)
                nisa.nc_matmul(dst=p_a[:, h, :], stationary=e_all[Hp + h], moving=ba_t)
            nisa.tensor_copy(dst=b_sb_all, src=p_b[:, :, 0:N], engine=act)
            nisa.tensor_copy(dst=a_sb_all, src=p_a[:, :, 0:N], engine=act)
        else:
            for h in range(Hp):
                p_b = nl.ndarray((D, NE), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=p_b, stationary=e_all[h], moving=ba_t)
                nisa.tensor_copy(dst=b_sb_all[:, h, :], src=p_b[:, 0:N], engine=act)
                p_a = nl.ndarray((D, NE), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=p_a, stationary=e_all[Hp + h], moving=ba_t)
                nisa.tensor_copy(dst=a_sb_all[:, h, :], src=p_a[:, 0:N], engine=act)
    else:
        nisa.dma_copy(dst=ba_h[pid], src=yr[0:N, off_b:off_b + 2 * Hp], dge_mode=st, oob_mode=oob_err)
    # Transpose full yr[0:N] ONCE at partition 0 (avoids NCC_IIGCA117 from slicing yr[32:64] into nc_transpose!),
    # chunked to <= 2*PSUM_F (1024) BF16 PSUM cols so N up to 128 (B=24 L=5, B=32 L=4) fits 1 PSUM bank cleanly; yr dies now!
    X_in = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
    cl_x = min(NTL, (2 * PSUM_F) // NE)
    for l0 in range(0, NTL, cl_x):
        l1 = min(NTL, l0 + cl_x)
        px_c = nl.ndarray((D, l1 - l0, NE), dtype=bf16, buffer=nl.psum)
        for l in range(l0, l1):
            nisa.nc_transpose(dst=px_c[:, l - l0, 0:N], data=yr[0:N, l * D:(l + 1) * D], engine=tens)
        nisa.tensor_copy(dst=X_in if cl_x == NTL else X_in[:, l0:l1, :, :],
                         src=px_c[:, :, 0:N].reshape((D, l1 - l0, B, L)), engine=vec)
    SG_all = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
    ch_z = min(Hp, (2 * PSUM_F) // NE)
    for h0_z in range(0, Hp, ch_z):
        h1_z = min(Hp, h0_z + ch_z)
        pz_c = nl.ndarray((D, h1_z - h0_z, NE), dtype=bf16, buffer=nl.psum)
        for h in range(h0_z, h1_z):
            nisa.nc_transpose(dst=pz_c[:, h - h0_z, 0:N], data=yr[0:N, off_z + h * D:off_z + (h + 1) * D], engine=tens)
        nisa.activation(dst=SG_all if ch_z == Hp else SG_all[:, h0_z:h1_z, :], op=nl.sigmoid, data=pz_c[:, :, 0:N])

    # ================= 2. Micro-batched state commit + conv + S_in + recurrence + RMSNorm
    yb = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
    WO, s_wo_sb = None, None
    if wo_sched == "after_in_proj" and ablate != "no_out_proj":
        # WI/xT/yr are now dead (~93 KB/part peak SBUF << 192 KB): launch WO on static DMA so 100% hides behind m=0,1!
        WO, s_wo_sb = load_wo()

    def vt(dst, x1, x2, op):
        nisa.tensor_tensor(dst=dst, data1=x1, data2=x2, op=op, engine=vec)

    for m, (b0, b1) in enumerate(mbs):
        Bm = b1 - b0
        Nm = Bm * L
        n0 = b0 * L
        Q4m = min(4, Bm)
        NBTm = Bm // Q4m
        BTEm = Bm * NTAP + (Bm * NTAP) % 2
        NR_f = QUAD * (Q4m - 1) + fold_split * L
        NR_f += NR_f % 2
        K_f = fold_split * L
        PD_m = PD_q.pop(m)
        SB0_m = SB0_q.pop(m)
        CS_m = CS_q.pop(m)
        if mb_prefetch == "entry" and m + 1 < len(mbs):
            # True double-buffering: stream mb+1 reads on sp/aq BEFORE mb's SSM writes so mb+1 hides behind all of m!
            load_pd_mb(m + 1)
            load_ssm_conv_mb(m + 1)
        SEL_m = nl.ndarray((D, Bm, L + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=SEL_m, src=sel.ap(pattern=[[0, D], [L + 1, Bm], [1, L + 1]], offset=b0 * (L + 1)),
                      dge_mode=st, oob_mode=oob_err)

        def esel_m(j):
            return SEL_m[:, :, j].expand_dim(1).broadcast(1, Hp)

        def new3_m():
            return nl.ndarray((D, Hp, Bm), dtype=f32, buffer=nl.sbuf)

        # ---- 2a. Deferred commit for micro-batch m
        if ablate == "no_commit":
            # Ablation: skip deferred-commit compute while keeping PD_m & SSM write-backs live.
            nisa.activation(dst=SB0_m[0][:, 0, 0:1], op=nl.copy, data=PD_m[:, 0, 0:1])
            if ablate != "no_ssm_dma":
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  src=SB0_m[bm], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                                  oob_mode=oob_err)
        else:
            KPd = nl.ndarray((D, Bm, Kp * L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=KPd, src=PD_m[:, :, 0:Kp * L], engine=cp_eng)
            UPd = nl.ndarray((D, Bm, Hp * L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=UPd, src=PD_m[:, :, Kp * L:(Kp + Hp) * L], engine=cp_eng)
            APd = nl.ndarray((D, Bm, Hp * L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=APd, src=PD_m[:, :, (Kp + Hp) * L:PW], engine=vec)
            a_ = APd.reshape((D, Bm, Hp, L)).permute((0, 2, 1, 3))

            cpre = []
            for t in range(L):
                if t == 0:
                    cpre.append(a_[:, :, :, 0])
                else:
                    c = new3_m()
                    vt(c, cpre[t - 1], a_[:, :, :, t], nl.multiply)
                    cpre.append(c)
            c0 = new3_m()
            nisa.tensor_copy(dst=c0, src=esel_m(0), engine=vec)
            tm_sc = new3_m()
            pr_sc = new3_m()
            for t in range(L):
                vt(tm_sc, esel_m(t + 1), cpre[t], nl.multiply)
                vt(c0, c0, tm_sc, nl.add)
            MS = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            for s in range(L):
                ms = MS[:, :, :, s]
                nisa.tensor_copy(dst=ms, src=esel_m(s + 1), engine=vec)
                pr = None
                for t in range(s + 1, L):
                    if pr is None:
                        pr = a_[:, :, :, t]
                    else:
                        vt(pr_sc, pr, a_[:, :, :, t], nl.multiply)
                        pr = pr_sc
                    vt(tm_sc, esel_m(t + 1), pr, nl.multiply)
                    vt(ms, ms, tm_sc, nl.add)
            UM = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            vt(UM, UPd.reshape((D, Bm, Hp, L)).permute((0, 2, 1, 3)), MS, nl.multiply)
            UH = nl.ndarray((D, Hp, Bm, L), dtype=bf16, buffer=nl.sbuf)
            if no_pool:
                nisa.activation(dst=UH, op=nl.copy, data=UM)
            else:
                nisa.tensor_copy(dst=UH, src=UM, engine=pool)
            k_ = KPd.reshape((D, Bm, Kp, L)).permute((0, 2, 1, 3))
            KHf = nl.ndarray((D, Kp, Bm, L), dtype=bf16, buffer=nl.sbuf)
            if no_pool:
                nisa.activation(dst=KHf, op=nl.copy, data=k_)
            else:
                nisa.tensor_copy(dst=KHf, src=k_, engine=pool)

            KRd, URd, KRf, URf = None, None, None, None
            if use_direct_fold_t:
                # Direct (L, D) per-request transposes at partition 0 (L even -> 8B aligned):
                # eliminates 1.05 MB KZ_m/UZ_m GpSimd memset + pack copies and cuts transpose cycles 6.25x!
                KRd, URd = [], []
                for bm in range(Bm):
                    kr_b, ur_b = [], []
                    for kh in range(Kp):
                        pk = nl.ndarray((L, D), dtype=bf16, buffer=nl.psum)
                        nisa.nc_transpose(dst=pk, data=KHf[:, kh, bm, :], engine=tens)
                        kr = nl.ndarray((L, D), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=kr, src=pk, engine=act)
                        kr_b.append(kr)
                        pu = nl.ndarray((L, rep, D), dtype=bf16, buffer=nl.psum)
                        for r in range(rep):
                            nisa.nc_transpose(dst=pu[:, r, :], data=UH[:, kh * rep + r, bm, :], engine=tens)
                        ur = nl.ndarray((L, rep, D), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=ur, src=pu, engine=act)
                        ur_b.append(ur)
                    KRd.append(kr_b)
                    URd.append(ur_b)
            else:
                KZ_m = nl.ndarray((D, Kp, NBTm, D), dtype=bf16, buffer=nl.sbuf)
                UZ_m = nl.ndarray((D, Hp, NBTm, D), dtype=bf16, buffer=nl.sbuf)
                if no_pool:
                    nisa.memset(dst=KZ_m, value=0.0)
                    nisa.memset(dst=UZ_m, value=0.0)
                else:
                    nisa.memset(dst=KZ_m, value=0.0, engine=pool)
                    nisa.memset(dst=UZ_m, value=0.0, engine=pool)
                if fold_split == 1:
                    if Q4m == D // QUAD:
                        nisa.tensor_copy(dst=KZ_m.reshape((D, Kp * NBTm * Q4m, QUAD))[:, :, 0:L],
                                         src=KHf.reshape((D, Kp * NBTm * Q4m, L)), engine=cp_eng)
                        nisa.tensor_copy(dst=UZ_m.reshape((D, Hp * NBTm * Q4m, QUAD))[:, :, 0:L],
                                         src=UH.reshape((D, Hp * NBTm * Q4m, L)), engine=cp_eng)
                    else:
                        KZv = KZ_m.reshape((D, Kp * NBTm, D // QUAD, QUAD))
                        UZv = UZ_m.reshape((D, Hp * NBTm, D // QUAD, QUAD))
                        for s in range(L):
                            nisa.tensor_copy(dst=KZv[:, :, 0:Q4m, s], src=KHf[:, :, :, s].reshape((D, Kp * NBTm, Q4m)),
                                             engine=cp_eng)
                            nisa.tensor_copy(dst=UZv[:, :, 0:Q4m, s], src=UH[:, :, :, s].reshape((D, Hp * NBTm, Q4m)),
                                             engine=cp_eng)
                else:
                    UL = nl.ndarray((D, Hp, Bm, L), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=UL, data1=UM, data2=UH, op=nl.subtract, engine=cp_eng)
                    KLf = nl.ndarray((D, Kp, Bm, L), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=KLf, data1=k_, data2=KHf, op=nl.subtract, engine=cp_eng)
                    KZv = KZ_m.reshape((D, Kp * NBTm, D // QUAD, QUAD))
                    UZv = UZ_m.reshape((D, Hp * NBTm, D // QUAD, QUAD))
                    for s in range(L):
                        for j in range(SPLIT):
                            ks = KHf if j < 2 else KLf
                            us = UH if j % 2 == 0 else UL
                            nisa.tensor_copy(dst=KZv[:, :, 0:Q4m, SPLIT * s + j],
                                             src=ks[:, :, :, s].reshape((D, Kp * NBTm, Q4m)), engine=cp_eng)
                            nisa.tensor_copy(dst=UZv[:, :, 0:Q4m, SPLIT * s + j],
                                             src=us[:, :, :, s].reshape((D, Hp * NBTm, Q4m)), engine=cp_eng)
                KRf, URf = [], []
                for kh in range(Kp):
                    kr_k, ur_k = [], []
                    for bt in range(NBTm):
                        pk = nl.ndarray((NR_f, D), dtype=bf16, buffer=nl.psum)
                        nisa.nc_transpose(dst=pk, data=KZ_m[:, kh, bt, 0:NR_f], engine=tens)
                        kr = nl.ndarray((NR_f, D), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=kr, src=pk, engine=act)
                        kr_k.append(kr)
                        pu = nl.ndarray((NR_f, rep, D), dtype=bf16, buffer=nl.psum)
                        for r in range(rep):
                            nisa.nc_transpose(dst=pu[:, r, :], data=UZ_m[:, kh * rep + r, bt, 0:NR_f], engine=tens)
                        ur = nl.ndarray((NR_f, rep, D), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=ur, src=pu, engine=act)
                        ur_k.append(ur)
                    KRf.append(kr_k)
                    URf.append(ur_k)

            def _fold_po(bm, kh):
                if use_direct_fold_t:
                    k_st = KRd[bm][kh]
                    u_mv = URd[bm][kh].reshape((L, rep * D))
                else:
                    bt, p0 = bm // Q4m, QUAD * (bm % Q4m)
                    k_st = KRf[kh][bt][p0:p0 + K_f, :]
                    u_mv = URf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D))
                po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=k_st, moving=u_mv)
                return po

            if use_bf16_sin and direct_bf16_commit:
                for bm in range(Bm):
                    b = b0 + bm
                    for kh in range(Kp):
                        po = _fold_po(bm, kh)
                        for r in range(rep):
                            h = kh * rep + r
                            nisa.scalar_tensor_tensor(dst=SB0_m[bm][:, h, :], data=SB0_m[bm][:, h, :], op0=nl.multiply,
                                                      operand0=c0[:, h, bm:bm + 1], op1=nl.add, operand1=po[:, r, :])
                    if ablate != "no_ssm_dma":
                        nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                      src=SB0_m[bm], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                                      oob_mode=oob_err)
            elif use_bf16_sin:
                sbf = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.tensor_copy(dst=sbf, src=SB0_m[bm], engine=vec)
                    for kh in range(Kp):
                        po = _fold_po(bm, kh)
                        for r in range(rep):
                            h = kh * rep + r
                            nisa.scalar_tensor_tensor(dst=sbf[:, h, :], data=sbf[:, h, :], op0=nl.multiply,
                                                      operand0=c0[:, h, bm:bm + 1], op1=nl.add, operand1=po[:, r, :])
                    nisa.tensor_copy(dst=SB0_m[bm], src=sbf, engine=vec)
                    if ablate != "no_ssm_dma":
                        nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                      src=SB0_m[bm], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                                      oob_mode=oob_err)
            else:  # fp32 ssm
                for bm in range(Bm):
                    b = b0 + bm
                    for kh in range(Kp):
                        po = _fold_po(bm, kh)
                        for r in range(rep):
                            h = kh * rep + r
                            nisa.scalar_tensor_tensor(dst=SB0_m[bm][:, h, :], data=SB0_m[bm][:, h, :], op0=nl.multiply,
                                                      operand0=c0[:, h, bm:bm + 1], op1=nl.add, operand1=po[:, r, :])
                    if ablate != "no_ssm_dma":
                        nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                      src=SB0_m[bm], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                                      oob_mode=oob_err)

        if mb_prefetch == "after_commit" and m + 1 < len(mbs):
            load_pd_mb(m + 1)
            load_ssm_conv_mb(m + 1)
        if wo_sched == "after_last_commit" and m == len(mbs) - 1 and ablate != "no_out_proj":
            WO, s_wo_sb = load_wo()

        if ablate == "no_conv_recur":
            # Ablation: keep in_proj, deferred commit (SSM R/W), conv/pend write-backs, WO load, sendrecv & out_proj;
            # skip conv1d + gates + l2norm + S_in + PR/DT + u/o recurrence + RMSNorm.
            NSt_z = nl.ndarray((Bm * W6, CP), dtype=cdt, buffer=nl.sbuf)
            nisa.memset(dst=NSt_z, value=0.0)
            nisa.tensor_copy(dst=NSt_z[0:Bm * NTAP, 0:CP], src=CS_m, engine=vec)
            for bm in range(Bm):
                b = b0 + bm
                nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                               indirect_dim=0),
                              src=NSt_z[bm * W6:(bm + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                              oob_mode=oob_err)
            for bm in range(Bm):
                b = b0 + bm
                nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                               indirect_dim=0),
                              src=PD_m[:, bm, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
            if mb_prefetch == "after_sin" and m + 1 < len(mbs):
                load_pd_mb(m + 1)
                load_ssm_conv_mb(m + 1)
            if wo_sched == "after_sin" and m == len(mbs) - 1 and ablate != "no_out_proj":
                WO, s_wo_sb = load_wo()
            yb_m = nl.ndarray((D, Hp, Nm), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=yb_m, value=0.0)
            nisa.tensor_copy(dst=yb_m[:, 0, 0:1], src=SB0_m[0][:, 0, 0:1], engine=vec)
            nisa.tensor_copy(dst=yb_m[:, 0, 2:3], src=X_in[:, 0, b0, 0:1], engine=vec)
            nisa.activation(dst=yb_m[:, 1, 0:1], op=nl.copy, data=SG_all[:, 0, n0:n0 + 1])
            if in_sbuf_ba:
                nisa.tensor_copy(dst=yb_m[:, 2, 0:1], src=b_sb_all[:, 0, n0:n0 + 1], engine=vec)
            nisa.tensor_copy(dst=yb[:, :, n0:n0 + Nm], src=yb_m, engine=vec)
            continue

        # ---- 2b. Channel-major window F, gates, causal conv + SiLU, conv_rows write-back
        if in_sbuf_ba:
            b_src = b_sb_all[:, :, n0:n0 + Nm]
            a_src = a_sb_all[:, :, n0:n0 + Nm]
        else:
            ABr_m = nl.ndarray((D, Nm, 2, Hp), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ABr_m,
                          src=ba_h.ap(pattern=[[0, D], [2 * Hp, Nm], [Hp, 2], [1, Hp]], offset=(pid * N + n0) * 2 * Hp),
                          dge_mode=st, oob_mode=oob_err)
            b_src = ABr_m[:, :, 0, :].permute((0, 2, 1))
            a_src = ABr_m[:, :, 1, :].permute((0, 2, 1))
        pw = nl.ndarray((D, NTL, BTEm), dtype=cdt, buffer=nl.psum)
        for l in range(NTL):
            nisa.nc_transpose(dst=pw[:, l, 0:Bm * NTAP], data=CS_m[0:Bm * NTAP, l * D:(l + 1) * D], engine=tens)
        F = nl.ndarray((D, NTL, Bm, W6), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=F[:, :, :, 0:NTAP], src=pw[:, :, 0:Bm * NTAP].reshape((D, NTL, Bm, NTAP)), engine=vec)
        for l in range(NTL):
            nisa.tensor_copy(dst=F[:, l, :, NTAP:W6], src=X_in[:, l, b0:b1, :], engine=vec)

        BETA = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=BETA.reshape((D, Hp, Nm)), op=nl.sigmoid, data=b_src)
        xg = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xg, data1=a_src,
                           data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, Nm), op=nl.add, engine=vec)
        spl = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=xg)
        gg = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gg, data1=spl, data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, Nm),
                           op=nl.multiply, engine=vec)
        AG = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=AG.reshape((D, Hp, Nm)), op=nl.exp, data=gg)

        def wtap_m(j):
            return WC[:, :, j].expand_dim(2).broadcast(2, Bm).expand_dim(3).broadcast(3, L)

        acc = nl.ndarray((D, NTL, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=F[:, :, :, 0:L], data2=wtap_m(0), op=nl.multiply, engine=vec)
        tmp_c = nl.ndarray((D, NTL, Bm, L), dtype=f32, buffer=nl.sbuf)
        for j in range(1, KC):
            nisa.tensor_tensor(dst=tmp_c, data1=F[:, :, :, j:j + L], data2=wtap_m(j), op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp_c, op=nl.add, engine=vec)
        Y = nl.ndarray((D, NTL, Bm, L), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Y, op=nl.silu, data=acc)

        NSt = nl.ndarray((Bm * W6, NTL, D), dtype=cdt, buffer=nl.sbuf)
        for l in range(NTL):
            pt = nl.ndarray((Bm * W6, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=F[:, l, :, :].reshape((D, Bm * W6)), engine=tens)
            nisa.tensor_copy(dst=NSt[:, l, :], src=pt, engine=act)
        for bm in range(Bm):
            b = b0 + bm
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt[bm * W6:(bm + 1) * W6, :, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                          oob_mode=oob_err)

        # ---- 2c. l2norm + S_in products (fits ONE single PSUM bank PP for Bm <= 8, L <= 5 -> ZERO PPS SBUF copy!)
        sq = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
        pss = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * Nm)), stationary=ones, moving=sq.reshape((D, 2 * Kp * Nm)))
        sse = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                           operand1=float(D), engine=vec)
        nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
        rn = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
        if fast_rsqrt or no_pool:
            nisa.activation(dst=rn, op=nl.rsqrt, data=sse)
        else:
            nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        QK = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
        QN = QK[:, 0:Kp]
        KN = QK[:, Kp:2 * Kp]
        MV = nl.ndarray((D, Kp, Bm, L, 2), dtype=bf16 if use_bf16_sin else f32, buffer=nl.sbuf)
        if no_pool:
            MV2 = MV.reshape((D, Kp * Bm * L, 2))
            nisa.tensor_copy(dst=MV2[:, :, 0], src=KN.reshape((D, Kp * Bm * L)), engine=vec)
            nisa.tensor_copy(dst=MV2[:, :, 1], src=QN.reshape((D, Kp * Bm * L)), engine=vec)
        else:
            nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
            nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

        if ablate == "no_sin":
            PPS = nl.ndarray((D, Hp, Bm, 2 * L), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=PPS, value=0.0)
            nisa.tensor_copy(dst=PPS[:, 0, 0, 0:1], src=MV[:, 0, 0, 0, 0:1], engine=vec)

            def pp_col_m(c):
                return PPS[:, :, :, c]
        elif Hp * Bm * 2 * L <= PSUM_F:
            PP = nl.ndarray((D, Hp, Bm, 2 * L), dtype=f32, buffer=nl.psum)
            for bm in range(Bm):
                for h in range(Hp):
                    nisa.nc_matmul(dst=PP[:, h, bm, :], stationary=SB0_m[bm][:, h, :],
                                   moving=MV[:, h // rep, bm, :, :].reshape((D, 2 * L)))

            def pp_col_m(c):
                return PP[:, :, :, c]
        else:
            BPB = PSUM_F // (Hp * 2 * L)
            NBK = -(-Bm // BPB)
            kernel_assert(NBK <= 2, f"gdn_core_mb_tkg: S_in products Bm={Bm} L={L} Hp={Hp}: {NBK} PSUM banks")
            PB = [nl.ndarray((D, PSUM_F), dtype=f32, buffer=nl.psum) for _ in range(NBK)]
            for bm in range(Bm):
                k_b, bl = divmod(bm, BPB)
                for h in range(Hp):
                    o = (h * BPB + bl) * 2 * L
                    nisa.nc_matmul(dst=PB[k_b][:, o:o + 2 * L], stationary=SB0_m[bm][:, h, :],
                                   moving=MV[:, h // rep, bm, :, :].reshape((D, 2 * L)))
            PPS = nl.ndarray((D, Hp, Bm * 2 * L), dtype=f32, buffer=nl.sbuf)
            for k_b in range(NBK):
                bm0, nb = k_b * BPB, min(BPB, Bm - k_b * BPB)
                for h in range(Hp):
                    o = h * BPB * 2 * L
                    nisa.tensor_copy(dst=PPS[:, h, bm0 * 2 * L:(bm0 + nb) * 2 * L],
                                     src=PB[k_b][:, o:o + nb * 2 * L], engine=act)
            PPV = PPS.reshape((D, Hp, Bm, 2 * L))

            def pp_col_m(c):
                return PPV[:, :, :, c]

        # SB0_m is now 100% DEAD -> launch next micro-batch's state reads (or WO after the final micro-batch)!
        if mb_prefetch == "after_sin" and m + 1 < len(mbs):
            load_pd_mb(m + 1)
            load_ssm_conv_mb(m + 1)
        if wo_sched == "after_sin" and m == len(mbs) - 1 and ablate != "no_out_proj":
            WO, s_wo_sb = load_wo()

        # ---- 2d. Dot products, u/o recurrence, pend_rows write-back, gated RMSNorm -> yb[:, :, b0:b1, :]
        PR = nl.ndarray((D, NPR, Kp, Bm), dtype=f32, buffer=nl.sbuf)
        for i, (kind, s, t) in enumerate(PAIRS):
            a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
            a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
            nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=cp_eng)
        DT = nl.ndarray((D, NPR, Hp, Bm), dtype=f32, buffer=nl.sbuf)
        if NPR * Kp * Bm <= PSUM_F:
            pdt = nl.ndarray((D, NPR, Kp, Bm), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * Bm)), stationary=ones, moving=PR.reshape((D, NPR * Kp * Bm)))
            for kh in range(Kp):
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)
        else:
            pr_k = nl.ndarray((D, NPR, Bm), dtype=f32, buffer=nl.sbuf)
            for kh in range(Kp):
                nisa.tensor_copy(dst=pr_k, src=PR[:, :, kh, :], engine=vec)
                pdt = nl.ndarray((D, NPR, Bm), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pdt.reshape((D, NPR * Bm)), stationary=ones, moving=pr_k.reshape((D, NPR * Bm)))
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt.expand_dim(2).broadcast(2, rep), engine=act)

        U = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        O = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        A = []
        DEC = {}
        for t in range(L):
            at = AG[:, :, :, t]
            if t == 0:
                A.append(at)
            else:
                xa = new3_m()
                vt(xa, A[t - 1], at, nl.multiply)
                A.append(xa)
                for s in range(t):
                    if s == t - 1:
                        DEC[(t, s)] = at
                    else:
                        ya = new3_m()
                        vt(ya, DEC[(t - 1, s)], at, nl.multiply)
                        DEC[(t, s)] = ya
        tw, tc, tcu = new3_m(), new3_m(), new3_m()
        for t in range(L):
            vt(tw, A[t], pp_col_m(2 * t), nl.multiply)
            for s in range(t):
                vt(tc, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                vt(tcu, tc, U[:, :, :, s], nl.multiply)
                vt(tw, tw, tcu, nl.add)
            vt(tc, Y[:, 2 * Kp:2 * Kp + Hp, :, t], tw, nl.subtract)
            vt(U[:, :, :, t], tc, BETA[:, :, :, t], nl.multiply)
        for t in range(L):
            vt(tw, A[t], pp_col_m(2 * t + 1), nl.multiply)
            for s in range(t):
                vt(tc, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                vt(tcu, tc, U[:, :, :, s], nl.multiply)
                vt(tw, tw, tcu, nl.add)
            vt(tc, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
            vt(O[:, :, :, t], tw, tc, nl.add)

        PDn = nl.ndarray((D, Bm, PW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=PDn[:, :, 0:Kp * L].reshape((D, Bm, Kp, L)), src=KN.permute((0, 2, 1, 3)), engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, Kp * L:(Kp + Hp) * L].reshape((D, Bm, Hp, L)), src=U.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, (Kp + Hp) * L:PW].reshape((D, Bm, Hp, L)), src=AG.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        for bm in range(Bm):
            b = b0 + bm
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PDn[:, bm, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)

        Ob = nl.ndarray((D, Hp, Bm, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=Ob, op=nl.copy, data=O)
        else:
            nisa.tensor_copy(dst=Ob, src=O, engine=pool)
        osq = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=Ob)
        pms = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pms.reshape((D, Hp * Nm)), stationary=ones, moving=osq.reshape((D, Hp * Nm)))
        mse = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS, engine=vec)
        rs = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        if fast_rsqrt or no_pool:
            nisa.activation(dst=rs, op=nl.rsqrt, data=mse)
        else:
            nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        y1 = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=vec)
        y2 = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=vec)
        nisa.tensor_tensor(dst=yb[:, :, n0:n0 + Nm], data1=y2.reshape((D, Hp, Nm)),
                           data2=SG_all[:, :, n0:n0 + Nm], op=nl.multiply, engine=vec)

    # ================= 3. ONE shared sendrecv + out_proj over all N = B * L rows (WO loaded ONCE!)
    if nprog > 1:
        ybp = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
        nisa.sendrecv(src=yb, dst=ybp, send_to_rank=(1 - pid), recv_from_rank=(1 - pid), pipe_id=0)
    osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
    if ablate == "no_out_proj":
        nisa.memset(dst=osb, value=0.0)
        ns = max(2, (min(N, HO // 2) // 2) * 2)
        nisa.tensor_copy(dst=osb[0:N, 0:ns], src=yb[:, 0, :][0:N, 0:ns], engine=vec)
        if nprog > 1:
            nisa.tensor_copy(dst=osb[0:N, ns:2 * ns], src=ybp[:, 0, :][0:N, 0:ns], engine=vec)
    else:
        obanks = [(c0, min(PSUM_F, HO - c0)) for c0 in range(0, HO, PSUM_F)]
        PO = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in obanks]
        for idx, g in enumerate(head_order):
            gp, gl = g // Hp, g % Hp
            src = yb if (nprog == 1 or gp == pid) else ybp
            for j, (c0, cw) in enumerate(obanks):
                nisa.nc_matmul(dst=PO[j][0:N, 0:cw], stationary=src[:, gl, :],
                               moving=WO[:, g * HO + c0:g * HO + c0 + cw], accumulate=(idx > 0))
        if fp8_w:
            osb_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb_f[0:N, 0:cw], src=PO[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=osb[0:N, c0:c0 + cw], data1=osb_f[0:N, 0:cw],
                                   data2=s_wo_sb[0:N, c0:c0 + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb[0:N, c0:c0 + cw], src=PO[j][0:N, 0:cw], engine=act)
    nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st, oob_mode=oob_err)
    return part


def _gdn_core_v21_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                       wq, lay, ring_, recur_opt=True, wo_wq="hw2", wo_schedule="after_sin",
                       no_pool=False, bf16_cs_t=True, early_wb_mb=False, mb_tpipe=False,
                       early_cs0=False, stream_in_mbs=0, s_wi=None, s_wo=None, ablate=None):
    """GDN Decode V2.1 (`d2h8_*`): unified `in_proj + deferred-commit` pipeline + un-serialized full-B `conv_recur`.

    Key architectural wins over `d2h5_mb8_s1` (all pure BF16 weights, exact `"hkv"` P/D SSM layout):
      1. **Unified `in_proj` + `commit` pipeline:** Deferred MTP commit depends ONLY on `(PD, SSM, sel)` — ZERO
         dependency on `in_proj(x)`! Precomputes `(cpre, c0, MS, UM, UH, KHf, KRd, URd)` on idle VectorE/ScalarE
         while `WI[0..ring-1]` load, then interleaves `SSM[b]` prefetch reads, `po` matmuls, `96` BF16 VectorE
         `STT`s, and `SSM[b]` write-backs directly across the `KH=20` `in_proj` loop (`5 PY + 1 po = 6 <= 8` PSUM
         banks, `~63 KB/part` SBUF << `192 KB/part`), hiding `+45.6 us` `commit` behind `+33.5 us` `in_proj`!
      2. **Un-serialized full-B `conv_recur` (`recur_opt=True`):**
         - Pre-casts `CS` fp32->bf16 once (`10` 1-pass BF16 `nc_transpose`s instead of `20` 4-pass FP32 ones).
         - Single `X_in -> F` copy + early `NSt` `conv_rows` write-back (overlapped with `gates + conv + SiLU`).
         - Full-`B` (`96`-col) batched `l2norm` (`1` matmul, ScalarE `rsqrt`), `PR/DT` (`1` matmul `512 <= 512`),
           `A/DEC`, precomputed `C_kk`/`C_kq`, non-aliasing `U` & 100%-independent `O`, early `PDn` write-backs
           right after `U` (before `O` + `RMSNorm`), and `1`-bank `RMSNorm` (`384 <= 512`).
      3. **Hybrid DMA (`wo_wq="st_w"`, `wo_schedule="after_in_proj"`):** Keeps `WI` (`21.1 MB`) on fast `hw2`
         (`sp`/`aq`) while loading `WO` (`7.86 MB`) on the idle `st` (`dge_mode.none`) engine right after `yr` dies!
      4. **Zero-HBM `in_sbuf_ba` + `local_first_out` `out_proj`:** Eliminates `ba_h` HBM bounce and hides `sendrecv`.
    """
    N, H = x.shape
    B = slots.shape[1]
    NA = aux.shape[1]
    HV = (NA - 1) // 2
    CT = conv_cm.shape[1]
    C = CT * D
    HK = (C - HV * D) // (2 * D)
    L = N // B
    W6 = NTAP + L
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(HK > 0 and HV % HK == 0 and C == (2 * HK + HV) * D and N == B * L,
                  f"gdn_core_v21_tkg: C={C} HV={HV} N={N} B={B}")
    kernel_assert(HK % nprog == 0 and H % (D * nprog) == 0, f"gdn_core_v21_tkg: {HK} K heads / H {H} over {nprog}")
    rep = HV // HK
    Kp = HK // nprog
    Hp = Kp * rep
    h0 = pid * Hp
    NTL = 2 * Kp + Hp
    CP = NTL * D
    KH = H // D
    WP = (NTL + Hp) * D + 2 * Hp
    HO = H // nprog
    PW = (Kp + 2 * Hp) * L
    NS = ssm_rows.shape[0]
    fp8_w = s_wi is not None
    kernel_assert(tuple(wi.shape) == (nprog, D, KH * WP) and tuple(wo.shape) == (nprog, D, HV * HO),
                  f"gdn_core_v21_tkg: wi {tuple(wi.shape)} wo {tuple(wo.shape)}")
    if fp8_w:
        kernel_assert(s_wo is not None and tuple(s_wi.shape) == (nprog, WP) and tuple(s_wo.shape) == (nprog, HO),
                      f"gdn_core_v21_tkg: s_wi {tuple(s_wi.shape)} s_wo {None if s_wo is None else tuple(s_wo.shape)}")
    kernel_assert(tuple(conv_rows.shape) == (NS * W6, C) and tuple(ssm_rows.shape) == (NS, HV * D * D)
                  and tuple(pend_rows.shape) == (NS, nprog * D * PW) and tuple(conv_cm.shape) == (D, CT, KC),
                  f"gdn_core_v21_tkg: conv {tuple(conv_rows.shape)} ssm {tuple(ssm_rows.shape)} "
                  f"pend {tuple(pend_rows.shape)}")
    kernel_assert(tuple(crd.shape) == (1, B) and tuple(cwr.shape) == (1, B) and tuple(sel.shape) == (1, B * (L + 1)),
                  "gdn_core_v21_tkg: crd / cwr [1, B], sel [1, B (L + 1)]")
    Q4 = min(4, B)
    mbs = [(b0, min(b0 + 8, B)) for b0 in range(0, B, 8)]
    mb_max = max(b1 - b0 for b0, b1 in mbs)
    w6_lim = W6 * B if recur_opt else W6 * mb_max
    kernel_assert(N <= D and B % Q4 == 0 and SPLIT * L <= QUAD and w6_lim <= D
                  and ((not stream_in_mbs) or (not recur_opt)),
                  f"gdn_core_v21_tkg: B={B} L={L} recur_opt={recur_opt} stream_in_mbs={stream_in_mbs}")
    stream_mode = stream_in_mbs > 0
    n_in_mbs = min(stream_in_mbs, len(mbs)) if stream_mode else len(mbs)
    B_in = mbs[n_in_mbs - 1][1] if stream_mode else B
    NBT = B // Q4
    NE = N + N % 2
    BTE = B * NTAP + (B * NTAP) % 2
    off_z, off_b = NTL * D, (NTL + Hp) * D
    PAIRS = _pairs(L)
    NPR = len(PAIRS)
    pidx = {p: i for i, p in enumerate(PAIRS)}

    f32, bf16, fp8, i32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    st = nisa.dge_mode.none
    oob_err = nisa.oob_mode.error
    cdt = conv_rows.dtype
    sdt = ssm_rows.dtype
    wdt = fp8 if fp8_w else bf16
    wi_in = wi if (not fp8_w or wi.dtype == fp8) else wi.view(fp8)
    wo_in = wo if (not fp8_w or wo.dtype == fp8) else wo.view(fp8)
    use_bf16_sin = sdt != f32
    fold_split = 1 if use_bf16_sin else SPLIT
    use_direct_fold_t = bool(fold_split == 1 and L % 2 == 0)
    NR_f = QUAD * (Q4 - 1) + fold_split * L
    NR_f += NR_f % 2
    K_f = fold_split * L
    cp_eng = vec if no_pool else pool
    head_order = ([g for g in range(HV) if g // Hp == pid] + [g for g in range(HV) if g // Hp != pid]
                  if nprog > 1 else list(range(HV)))
    part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)

    # ================= offsets: one [1, 1] tile per request and table
    def offsets(tab):
        t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp, oob_mode=oob_err)
        out = []
        for b in range(B):
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
            out.append(ob)
        return out

    offs = offsets(slots)
    ords = offsets(crd)
    owr = offsets(cwr)

    # ================= DMA helpers (WI on `wq`, WO on `wo_wq`, indirect states on `sp`/`aq`)
    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=st, oob_mode=oob_err)
    WI = [None] * KH
    ring = ring_ if 0 < ring_ < KH else KH
    WQ_I = {"st": (None,), "st_w": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]
    WQ_O = {"st": (None,), "st_w": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wo_wq]

    def wdma_i(dst, src, i):
        q = WQ_I[i % len(WQ_I)]
        if q is None:
            nisa.dma_copy(dst=dst, src=src, dge_mode=st, oob_mode=oob_err)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q, oob_mode=oob_err)

    def wdma_o(dst, src, i):
        q = WQ_O[i % len(WQ_O)]
        if q is None:
            nisa.dma_copy(dst=dst, src=src, dge_mode=st, oob_mode=oob_err)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q, oob_mode=oob_err)

    def load_wi(kc):
        t = nl.ndarray((D, WP), dtype=wdt, buffer=nl.sbuf)
        wdma_i(t, wi_in[pid, :, kc * WP:(kc + 1) * WP], kc)
        WI[kc] = t

    def load_wo():
        wo_sb = nl.ndarray((D, HV * HO), dtype=wdt, buffer=nl.sbuf)
        for idx, g in enumerate(head_order):
            wdma_o(wo_sb[:, g * HO:(g + 1) * HO], wo_in[pid, :, g * HO:(g + 1) * HO], KH + idx)
        swo = None
        if fp8_w:
            swo = nl.ndarray((N, HO), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=swo, src=s_wo.ap(pattern=[[0, N], [1, HO]], offset=pid * HO),
                          dge_mode=st, oob_mode=oob_err)
        return wo_sb, swo

    ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
              dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))

    # ================= Step 0: Entry loads (PD/SEL for B_in, WI head, initial SSM lead, constants)
    PD = nl.ndarray((D, B_in, PW), dtype=f32, buffer=nl.sbuf)
    for b in range(B_in):
        nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                        scalar_offset=offs[b], indirect_dim=0),
                      dge_mode=hw, engine=aq if b % 2 == 0 else sp, oob_mode=oob_err)
    if ablate != "no_in_proj":
        for kc in range(ring):
            load_wi(kc)
    SB0 = [None] * B

    def load_ssm_one(b):
        sb = nl.ndarray((D, Hp, D), dtype=sdt, buffer=nl.sbuf)
        if ablate == "no_ssm_dma":
            nisa.memset(dst=sb, value=0.0)
        else:
            nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
        SB0[b] = sb

    ssm_lead = min(4, B_in)
    for b in range(ssm_lead):
        load_ssm_one(b)
    ssm_issued = ssm_lead

    SEL = nl.ndarray((D, B_in, L + 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=SEL, src=sel.ap(pattern=[[0, D], [L + 1, B_in], [1, L + 1]], offset=0),
                  dge_mode=st, oob_mode=oob_err)
    WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st, oob_mode=oob_err)
    AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=AX, src=aux, dge_mode=st, oob_mode=oob_err)
    s_wi_sb = None
    if fp8_w and ablate != "no_in_proj":
        s_wi_sb = nl.ndarray((N, WP), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_wi_sb, src=s_wi.ap(pattern=[[0, N], [1, WP]], offset=pid * WP),
                      dge_mode=st, oob_mode=oob_err)
    ones = nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf)
    if no_pool:
        nisa.memset(dst=ones, value=1.0)
    else:
        nisa.memset(dst=ones, value=1.0, engine=pool)

    def vt(dst, x1, x2, op):
        nisa.tensor_tensor(dst=dst, data1=x1, data2=x2, op=op, engine=vec)

    def new3():
        return nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

    # ================= Step 1: xT transposes + commit precomp for B_in requests (runs while WI[0..ring-1] load!)
    xT = None
    if ablate != "no_in_proj":
        xT = nl.ndarray((D, KH, N), dtype=bf16, buffer=nl.sbuf)
        ck = min(KH, (2 * PSUM_F) // NE)
        for kc0 in range(0, KH, ck):
            kc1 = min(KH, kc0 + ck)
            pxt = nl.ndarray((D, kc1 - kc0, NE), dtype=bf16, buffer=nl.psum)
            for kc in range(kc0, kc1):
                nisa.nc_transpose(dst=pxt[:, kc - kc0, 0:N], data=x_sb[0:N, kc * D:(kc + 1) * D], engine=tens)
            nisa.tensor_copy(dst=xT[:, kc0:kc1, :], src=pxt[:, :, 0:N], engine=vec)

    def _precomp_commit(pd_t, sel_t, Bn):
        q4n = min(4, Bn)
        nbtn = Bn // q4n
        nr_fn = QUAD * (q4n - 1) + fold_split * L
        nr_fn += nr_fn % 2

        def esel_n(j):
            return sel_t[:, :, j].expand_dim(1).broadcast(1, Hp)

        def new3_n():
            return nl.ndarray((D, Hp, Bn), dtype=f32, buffer=nl.sbuf)

        KPd = nl.ndarray((D, Bn, Kp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=KPd, src=pd_t[:, :, 0:Kp * L], engine=cp_eng)
        UPd = nl.ndarray((D, Bn, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=UPd, src=pd_t[:, :, Kp * L:(Kp + Hp) * L], engine=cp_eng)
        APd = nl.ndarray((D, Bn, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=APd, src=pd_t[:, :, (Kp + Hp) * L:PW], engine=vec)
        a_ = APd.reshape((D, Bn, Hp, L)).permute((0, 2, 1, 3))

        cpre = []
        for t in range(L):
            if t == 0:
                cpre.append(a_[:, :, :, 0])
            else:
                c = new3_n()
                vt(c, cpre[t - 1], a_[:, :, :, t], nl.multiply)
                cpre.append(c)
        c0_n = new3_n()
        nisa.tensor_copy(dst=c0_n, src=esel_n(0), engine=vec)
        tm_c0 = [new3_n() for _ in range(L)]
        for t in range(L):
            vt(tm_c0[t], esel_n(t + 1), cpre[t], nl.multiply)
        for t in range(L):
            vt(c0_n, c0_n, tm_c0[t], nl.add)

        # Non-aliasing MS computation (zero tm_sc/pr_sc WAR stalls across all (s, t) pairs!)
        MS = nl.ndarray((D, Hp, Bn, L), dtype=f32, buffer=nl.sbuf)
        pr_map = {}
        for s in range(L):
            nisa.tensor_copy(dst=MS[:, :, :, s], src=esel_n(s + 1), engine=vec)
            for t in range(s + 1, L):
                if t == s + 1:
                    pr_map[(s, t)] = a_[:, :, :, t]
                else:
                    p_st = new3_n()
                    vt(p_st, pr_map[(s, t - 1)], a_[:, :, :, t], nl.multiply)
                    pr_map[(s, t)] = p_st
        tm_ms = {}
        for s in range(L):
            for t in range(s + 1, L):
                tm_st = new3_n()
                vt(tm_st, esel_n(t + 1), pr_map[(s, t)], nl.multiply)
                tm_ms[(s, t)] = tm_st
        for s in range(L):
            ms = MS[:, :, :, s]
            for t in range(s + 1, L):
                vt(ms, ms, tm_ms[(s, t)], nl.add)

        UM = nl.ndarray((D, Hp, Bn, L), dtype=f32, buffer=nl.sbuf)
        vt(UM, UPd.reshape((D, Bn, Hp, L)).permute((0, 2, 1, 3)), MS, nl.multiply)
        UH = nl.ndarray((D, Hp, Bn, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=UH, op=nl.copy, data=UM)
        else:
            nisa.tensor_copy(dst=UH, src=UM, engine=pool)
        k_ = KPd.reshape((D, Bn, Kp, L)).permute((0, 2, 1, 3))
        KHf = nl.ndarray((D, Kp, Bn, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=KHf, op=nl.copy, data=k_)
        else:
            nisa.tensor_copy(dst=KHf, src=k_, engine=pool)

        krd, urd, krf, urf = None, None, None, None
        if use_direct_fold_t:
            krd, urd = [], []
            for bm_i in range(Bn):
                kr_b, ur_b = [], []
                for kh in range(Kp):
                    pk = nl.ndarray((L, D), dtype=bf16, buffer=nl.psum)
                    nisa.nc_transpose(dst=pk, data=KHf[:, kh, bm_i, :], engine=tens)
                    kr = nl.ndarray((L, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kr, src=pk, engine=act)
                    kr_b.append(kr)
                    pu = nl.ndarray((L, rep, D), dtype=bf16, buffer=nl.psum)
                    for r in range(rep):
                        nisa.nc_transpose(dst=pu[:, r, :], data=UH[:, kh * rep + r, bm_i, :], engine=tens)
                    ur = nl.ndarray((L, rep, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ur, src=pu, engine=act)
                    ur_b.append(ur)
                krd.append(kr_b)
                urd.append(ur_b)
        else:
            KZ = nl.ndarray((D, Kp, nbtn, D), dtype=bf16, buffer=nl.sbuf)
            UZ = nl.ndarray((D, Hp, nbtn, D), dtype=bf16, buffer=nl.sbuf)
            if no_pool:
                nisa.memset(dst=KZ, value=0.0)
                nisa.memset(dst=UZ, value=0.0)
            else:
                nisa.memset(dst=KZ, value=0.0, engine=pool)
                nisa.memset(dst=UZ, value=0.0, engine=pool)
            if fold_split == 1:
                KZv = KZ.reshape((D, Kp * nbtn, D // QUAD, QUAD))
                UZv = UZ.reshape((D, Hp * nbtn, D // QUAD, QUAD))
                for s in range(L):
                    nisa.tensor_copy(dst=KZv[:, :, 0:q4n, s], src=KHf[:, :, :, s].reshape((D, Kp * nbtn, q4n)),
                                     engine=cp_eng)
                    nisa.tensor_copy(dst=UZv[:, :, 0:q4n, s], src=UH[:, :, :, s].reshape((D, Hp * nbtn, q4n)),
                                     engine=cp_eng)
            else:
                UL = nl.ndarray((D, Hp, Bn, L), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=UL, data1=UM, data2=UH, op=nl.subtract, engine=cp_eng)
                KLf = nl.ndarray((D, Kp, Bn, L), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=KLf, data1=k_, data2=KHf, op=nl.subtract, engine=cp_eng)
                KZv = KZ.reshape((D, Kp * nbtn, D // QUAD, QUAD))
                UZv = UZ.reshape((D, Hp * nbtn, D // QUAD, QUAD))
                for s in range(L):
                    for j in range(SPLIT):
                        ks = KHf if j < 2 else KLf
                        us = UH if j % 2 == 0 else UL
                        nisa.tensor_copy(dst=KZv[:, :, 0:q4n, SPLIT * s + j],
                                         src=ks[:, :, :, s].reshape((D, Kp * nbtn, q4n)), engine=cp_eng)
                        nisa.tensor_copy(dst=UZv[:, :, 0:q4n, SPLIT * s + j],
                                         src=us[:, :, :, s].reshape((D, Hp * nbtn, q4n)), engine=cp_eng)
            krf, urf = [], []
            for kh in range(Kp):
                kr_k, ur_k = [], []
                for bt in range(nbtn):
                    pk = nl.ndarray((nr_fn, D), dtype=bf16, buffer=nl.psum)
                    nisa.nc_transpose(dst=pk, data=KZ[:, kh, bt, 0:nr_fn], engine=tens)
                    kr = nl.ndarray((nr_fn, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kr, src=pk, engine=act)
                    kr_k.append(kr)
                    pu = nl.ndarray((nr_fn, rep, D), dtype=bf16, buffer=nl.psum)
                    for r in range(rep):
                        nisa.nc_transpose(dst=pu[:, r, :], data=UZ[:, kh * rep + r, bt, 0:nr_fn], engine=tens)
                    ur = nl.ndarray((nr_fn, rep, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ur, src=pu, engine=act)
                    ur_k.append(ur)
                krf.append(kr_k)
                urf.append(ur_k)
        return c0_n, krd, urd, krf, urf, q4n

    def _apply_commit_one(b, bm_i, sb, cm_pack, pd_src):
        if ablate == "no_commit":
            if bm_i == 0:
                nisa.activation(dst=sb[:, 0, 0:1], op=nl.copy, data=pd_src[:, 0, 0:1])
            if ablate != "no_ssm_dma":
                nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              src=sb, dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                              oob_mode=oob_err)
            return
        c0_n, krd, urd, krf, urf, q4n = cm_pack
        for kh in range(Kp):
            if use_direct_fold_t:
                k_st = krd[bm_i][kh]
                u_mv = urd[bm_i][kh].reshape((L, rep * D))
            else:
                bt, p0 = bm_i // q4n, QUAD * (bm_i % q4n)
                k_st = krf[kh][bt][p0:p0 + K_f, :]
                u_mv = urf[kh][bt][p0:p0 + K_f, :, :].reshape((K_f, rep * D))
            po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=k_st, moving=u_mv)
            for r in range(rep):
                h = kh * rep + r
                nisa.scalar_tensor_tensor(dst=sb[:, h, :], data=sb[:, h, :], op0=nl.multiply,
                                          operand0=c0_n[:, h, bm_i:bm_i + 1], op1=nl.add, operand1=po[:, r, :])
        if ablate != "no_ssm_dma":
            nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                          src=sb, dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq,
                          oob_mode=oob_err)

    cm_in = None if ablate == "no_commit" else _precomp_commit(PD, SEL, B_in)

    # Conv window + streamed micro-batch state loaders (list/dict cells avoid nonlocal in NKI AST tracer)
    cs_state = [None, False]  # [CS_full, cs_loaded]
    CS_mb = {}
    cs_mb_done = [False] * len(mbs)
    PD_mb = {}
    SEL_mb = {}
    mb_loaded = [m < n_in_mbs for m in range(len(mbs))]

    def load_cs_mb(m):
        if cs_mb_done[m]:
            return
        b0_c, b1_c = mbs[m]
        bm_n = b1_c - b0_c
        cs_m = nl.ndarray((bm_n * NTAP, CP), dtype=cdt, buffer=nl.sbuf)
        for bm in range(bm_n):
            b = b0_c + bm
            nisa.dma_copy(dst=cs_m[bm * NTAP:(bm + 1) * NTAP, :],
                          src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                           indirect_dim=0),
                          dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
        CS_mb[m] = cs_m
        cs_mb_done[m] = True

    def load_stream_mb(m):
        if mb_loaded[m]:
            return
        b0_s, b1_s = mbs[m]
        bm_n = b1_s - b0_s
        pd_m = nl.ndarray((D, bm_n, PW), dtype=f32, buffer=nl.sbuf)
        sel_m = nl.ndarray((D, bm_n, L + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sel_m, src=sel.ap(pattern=[[0, D], [L + 1, bm_n], [1, L + 1]], offset=b0_s * (L + 1)),
                      dge_mode=st, oob_mode=oob_err)
        for bm in range(bm_n):
            b = b0_s + bm
            nisa.dma_copy(dst=pd_m[:, bm, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                               scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=aq if b % 2 == 0 else sp, oob_mode=oob_err)
            load_ssm_one(b)
        load_cs_mb(m)
        PD_mb[m] = pd_m
        SEL_mb[m] = sel_m
        mb_loaded[m] = True

    def load_all_cs():
        if cs_state[1]:
            return
        if recur_opt:
            cs_f = nl.ndarray((B * NTAP, CP), dtype=cdt, buffer=nl.sbuf)
            for b in range(B):
                nisa.dma_copy(dst=cs_f[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
            cs_state[0] = cs_f
        else:
            for m in range(n_in_mbs):
                load_cs_mb(m)
        cs_state[1] = True

    def maybe_load_cs(n_iss_now):
        if early_cs0 and (not recur_opt):
            for m_c in range(n_in_mbs):
                if n_iss_now >= mbs[m_c][1] and not cs_mb_done[m_c]:
                    load_cs_mb(m_c)
        elif n_iss_now == B_in:
            load_all_cs()

    # ================= Step 2: UNIFIED `in_proj` + `commit` interleaved pipeline (`5 PY + 1 po = 6 <= 8` PSUM banks!)
    yr = nl.ndarray((N, WP), dtype=bf16, buffer=nl.sbuf)
    ssm_committed = 0
    pf1_active = bool(stream_mode and n_in_mbs == 1 and len(mbs) > 1)
    pf1_b0, pf1_b1 = mbs[1] if pf1_active else (0, 0)
    pf1_bm = pf1_b1 - pf1_b0
    pf1_pd = None
    pf1_sel = None
    pf1_issued = 0
    if ablate == "no_in_proj":
        nisa.memset(dst=yr, value=0.0)
        nisa.tensor_copy(dst=yr[0:N, 0:1], src=x_sb[0:N, 0:1], engine=vec)
    else:
        banks = [(c0_b, min(PSUM_F, WP - c0_b)) for c0_b in range(0, WP, PSUM_F)]
        PY = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in banks]
        # stream_mode: commit mb=0 early (kc=4..11) so KRd_0/URd_0 die BEFORE kc=12..19 prefetches mb=1 behind WI tail!
        # non-stream: B_in <= KH uses exact legacy schedule (kc = KH - B_in); B_in > KH paces remaining over WI tail.
        if stream_mode and B_in <= KH:
            cm_start = min(ssm_lead, max(0, KH - B_in))
        else:
            cm_start = max(0, KH - B_in) if B_in <= KH else min(2, max(0, KH - 1))
        for kc in range(KH):
            for j, (c0_b, cw) in enumerate(banks):
                nisa.nc_matmul(dst=PY[j][0:N, 0:cw], stationary=xT[:, kc, :], moving=WI[kc][:, c0_b:c0_b + cw],
                               accumulate=(kc > 0))
            if kc + ring < KH:
                load_wi(kc + ring)
            if ssm_issued < B_in:
                if B_in <= KH or kc + ring < KH:
                    n_iss = 1
                else:
                    steps_i = max(1, (KH - 2) - kc)
                    n_iss = -(-(B_in - ssm_issued) // steps_i)
                for _ in range(min(n_iss, B_in - ssm_issued)):
                    load_ssm_one(ssm_issued)
                    ssm_issued += 1
                    maybe_load_cs(ssm_issued)
            if kc >= cm_start and ssm_committed < ssm_issued:
                if B_in <= KH or kc + ring < KH:
                    n_cm = 1
                else:
                    steps_c = max(1, KH - kc)
                    n_cm = -(-(B_in - ssm_committed) // steps_c)
                for _ in range(min(n_cm, ssm_issued - ssm_committed)):
                    _apply_commit_one(ssm_committed, ssm_committed, SB0[ssm_committed], cm_in, PD)
                    ssm_committed += 1
            if pf1_active and (kc + ring >= KH) and (pf1_issued < pf1_bm):
                if pf1_pd is None:
                    pf1_pd = nl.ndarray((D, pf1_bm, PW), dtype=f32, buffer=nl.sbuf)
                    pf1_sel = nl.ndarray((D, pf1_bm, L + 1), dtype=f32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=pf1_sel,
                                  src=sel.ap(pattern=[[0, D], [L + 1, pf1_bm], [1, L + 1]], offset=pf1_b0 * (L + 1)),
                                  dge_mode=st, oob_mode=oob_err)
                steps_pf = max(1, KH - kc)
                n_pf = -(-(pf1_bm - pf1_issued) // steps_pf)
                for _ in range(min(n_pf, pf1_bm - pf1_issued)):
                    b_pf = pf1_b0 + pf1_issued
                    nisa.dma_copy(dst=pf1_pd[:, pf1_issued, :],
                                  src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                   scalar_offset=offs[b_pf], indirect_dim=0),
                                  dge_mode=hw, engine=aq if b_pf % 2 == 0 else sp, oob_mode=oob_err)
                    load_ssm_one(b_pf)
                    pf1_issued += 1
                if pf1_issued == pf1_bm:
                    load_cs_mb(1)
                    PD_mb[1] = pf1_pd
                    SEL_mb[1] = pf1_sel
                    mb_loaded[1] = True
        if fp8_w:
            yr_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0_b, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr_f[0:N, 0:cw], src=PY[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=yr[0:N, c0_b:c0_b + cw], data1=yr_f[0:N, 0:cw],
                                   data2=s_wi_sb[0:N, c0_b:c0_b + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0_b, cw) in enumerate(banks):
                nisa.tensor_copy(dst=yr[0:N, c0_b:c0_b + cw], src=PY[j][0:N, 0:cw], engine=act)

    # Tail catch-up for B_in (0 iterations on TP4 KH=20; handles ablate=no_in_proj & compact KH tests cleanly)
    while ssm_issued < B_in:
        load_ssm_one(ssm_issued)
        ssm_issued += 1
    load_all_cs()
    while ssm_committed < B_in:
        _apply_commit_one(ssm_committed, ssm_committed, SB0[ssm_committed], cm_in, PD)
        ssm_committed += 1

    # ================= Step 3: Pure in-SBUF `b`/`a` broadcast + `X_in` + `SG_all` (yr dies immediately!)
    p_ba = nl.ndarray((2 * Hp, NE), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=p_ba[:, 0:N], data=yr[0:N, off_b:off_b + 2 * Hp], engine=tens)
    ba_t = nl.ndarray((2 * Hp, NE), dtype=bf16, buffer=nl.sbuf)
    if NE != N:
        nisa.memset(dst=ba_t, value=0.0)
    nisa.tensor_copy(dst=ba_t[:, 0:N], src=p_ba[:, 0:N], engine=act)
    idx_i = nl.ndarray((2 * Hp, D), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=idx_i, pattern=[[0, D]], offset=0, channel_multiplier=1)
    idx_f = nl.ndarray((2 * Hp, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx_i, engine=vec)
    e_all = [nl.ndarray((2 * Hp, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2 * Hp)]
    for c in range(2 * Hp):
        nisa.tensor_scalar(dst=e_all[c], data=idx_f, op0=nl.equal, operand0=float(c), engine=vec)
    b_sb_all = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
    a_sb_all = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
    if Hp * NE <= PSUM_F:
        p_b = nl.ndarray((D, Hp, NE), dtype=f32, buffer=nl.psum)
        p_a = nl.ndarray((D, Hp, NE), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=p_b[:, h, :], stationary=e_all[h], moving=ba_t)
            nisa.nc_matmul(dst=p_a[:, h, :], stationary=e_all[Hp + h], moving=ba_t)
        nisa.tensor_copy(dst=b_sb_all, src=p_b[:, :, 0:N], engine=act)
        nisa.tensor_copy(dst=a_sb_all, src=p_a[:, :, 0:N], engine=act)
    else:
        for h in range(Hp):
            p_b = nl.ndarray((D, NE), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=p_b, stationary=e_all[h], moving=ba_t)
            nisa.tensor_copy(dst=b_sb_all[:, h, :], src=p_b[:, 0:N], engine=act)
            p_a = nl.ndarray((D, NE), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=p_a, stationary=e_all[Hp + h], moving=ba_t)
            nisa.tensor_copy(dst=a_sb_all[:, h, :], src=p_a[:, 0:N], engine=act)

    # Chunk px/pz to <= 2*PSUM_F (1024) BF16 PSUM cols (1 chunk for B<=24 L<=4; 2 safe chunks for B=32 L=4 / B=24 L=5)
    X_in = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
    cl_x = min(NTL, (2 * PSUM_F) // NE)
    for l0 in range(0, NTL, cl_x):
        l1 = min(NTL, l0 + cl_x)
        px_c = nl.ndarray((D, l1 - l0, NE), dtype=bf16, buffer=nl.psum)
        for l in range(l0, l1):
            nisa.nc_transpose(dst=px_c[:, l - l0, 0:N], data=yr[0:N, l * D:(l + 1) * D], engine=tens)
        nisa.tensor_copy(dst=X_in if cl_x == NTL else X_in[:, l0:l1, :, :],
                         src=px_c[:, :, 0:N].reshape((D, l1 - l0, B, L)), engine=vec)
    SG_all = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
    ch_z = min(Hp, (2 * PSUM_F) // NE)
    for h0_z in range(0, Hp, ch_z):
        h1_z = min(Hp, h0_z + ch_z)
        pz_c = nl.ndarray((D, h1_z - h0_z, NE), dtype=bf16, buffer=nl.psum)
        for h in range(h0_z, h1_z):
            nisa.nc_transpose(dst=pz_c[:, h - h0_z, 0:N], data=yr[0:N, off_z + h * D:off_z + (h + 1) * D], engine=tens)
        nisa.activation(dst=SG_all if ch_z == Hp else SG_all[:, h0_z:h1_z, :], op=nl.sigmoid, data=pz_c[:, :, 0:N])

    WO, s_wo_sb = None, None
    if wo_schedule == "after_in_proj" and ablate != "no_out_proj":
        WO, s_wo_sb = load_wo()

    # ================= Step 4: `conv_recur` + `S_in` + `RMSNorm` -> `yb [D, Hp, N]`
    yb = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)

    if ablate == "no_conv_recur" and not stream_mode:
        nst_b = B if recur_opt else mb_max
        NSt_z = nl.ndarray((nst_b * W6, CP), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=NSt_z, value=0.0)
        if recur_opt:
            nisa.tensor_copy(dst=NSt_z[0:B * NTAP, 0:CP], src=cs_state[0], engine=vec)
        else:
            nisa.tensor_copy(dst=NSt_z[0:(mbs[0][1] - mbs[0][0]) * NTAP, 0:CP], src=CS_mb[0], engine=vec)
        for b in range(B):
            bm_z = b if recur_opt else (b % nst_b)
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt_z[bm_z * W6:(bm_z + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                          oob_mode=oob_err)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PD[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
        if wo_schedule in ("after_sin", "after_m0_sin") and ablate != "no_out_proj":
            WO, s_wo_sb = load_wo()
        nisa.memset(dst=yb, value=0.0)
        nisa.tensor_copy(dst=yb[:, 0, 0:1], src=SB0[0][:, 0, 0:1], engine=vec)
        nisa.tensor_copy(dst=yb[:, 0, 2:3], src=X_in[:, 0, 0, 0:1], engine=vec)
        nisa.activation(dst=yb[:, 1, 0:1], op=nl.copy, data=SG_all[:, 0, 0:1])
        nisa.tensor_copy(dst=yb[:, 2, 0:1], src=b_sb_all[:, 0, 0:1], engine=vec)
    elif recur_opt:
        # ---- 4A. Full-B batched & un-serialized conv + gates + l2norm + S_in + U/O + RMSNorm
        CS_full = cs_state[0]
        if bf16_cs_t and cdt != bf16:
            CS_bf = nl.ndarray((B * NTAP, CP), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=CS_bf, op=nl.copy, data=CS_full)
            pw = nl.ndarray((D, NTL, BTE), dtype=bf16, buffer=nl.psum)
            for l in range(NTL):
                nisa.nc_transpose(dst=pw[:, l, 0:B * NTAP], data=CS_bf[0:B * NTAP, l * D:(l + 1) * D], engine=tens)
        else:
            pw = nl.ndarray((D, NTL, BTE), dtype=cdt, buffer=nl.psum)
            for l in range(NTL):
                nisa.nc_transpose(dst=pw[:, l, 0:B * NTAP], data=CS_full[0:B * NTAP, l * D:(l + 1) * D], engine=tens)
        F = nl.ndarray((D, NTL, B, W6), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=F[:, :, :, 0:NTAP], src=pw[:, :, 0:B * NTAP].reshape((D, NTL, B, NTAP)), engine=vec)
        nisa.tensor_copy(dst=F[:, :, :, NTAP:W6], src=X_in, engine=vec)

        # Early NSt conv_rows write-back (overlaps 10 TensorE transposes + 16 HWDGE writes with gates + conv + SiLU!)
        NSt = nl.ndarray((B * W6, NTL, D), dtype=cdt, buffer=nl.sbuf)
        for l in range(NTL):
            pt = nl.ndarray((B * W6, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=F[:, l, :, :].reshape((D, B * W6)), engine=tens)
            nisa.tensor_copy(dst=NSt[:, l, :], src=pt, engine=act)
        for b in range(B):
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt[b * W6:(b + 1) * W6, :, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                          oob_mode=oob_err)

        BETA = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=BETA.reshape((D, Hp, N)), op=nl.sigmoid, data=b_sb_all)
        xg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xg, data1=a_sb_all,
                           data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, N), op=nl.add, engine=vec)
        spl = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=xg)
        gg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gg, data1=spl, data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, N),
                           op=nl.multiply, engine=vec)
        AG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=AG.reshape((D, Hp, N)), op=nl.exp, data=gg)

        def wtap(j):
            return WC[:, :, j].expand_dim(2).broadcast(2, B).expand_dim(3).broadcast(3, L)

        acc = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=F[:, :, :, 0:L], data2=wtap(0), op=nl.multiply, engine=vec)
        tmp_c = [nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        for j in range(1, KC):
            tc_j = tmp_c[j & 1]
            nisa.tensor_tensor(dst=tc_j, data1=F[:, :, :, j:j + L], data2=wtap(j), op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=tc_j, op=nl.add, engine=vec)
        Y = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Y, op=nl.silu, data=acc)

        # Full-B l2norm (1 matmul, ScalarE hardware LUT rsqrt)
        sq = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
        pss = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * N)), stationary=ones, moving=sq.reshape((D, 2 * Kp * N)))
        sse = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                           operand1=float(D), engine=vec)
        nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
        rn = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rn, op=nl.rsqrt, data=sse)
        QK = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
        QN = QK[:, 0:Kp]
        KN = QK[:, Kp:2 * Kp]
        MV = nl.ndarray((D, Kp, B, L, 2), dtype=bf16 if use_bf16_sin else f32, buffer=nl.sbuf)
        if no_pool:
            MV2 = MV.reshape((D, Kp * B * L, 2))
            nisa.tensor_copy(dst=MV2[:, :, 0], src=KN.reshape((D, Kp * B * L)), engine=vec)
            nisa.tensor_copy(dst=MV2[:, :, 1], src=QN.reshape((D, Kp * B * L)), engine=vec)
        else:
            nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
            nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

        # S_in products (1 PSUM bank for B<=10, else 2 overlapped banks PB[0..1] -> PPS)
        if ablate == "no_sin":
            PPS = nl.ndarray((D, Hp, B, 2 * L), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=PPS, value=0.0)
            nisa.tensor_copy(dst=PPS[:, 0, 0, 0:1], src=MV[:, 0, 0, 0, 0:1], engine=vec)

            def pp_col(c):
                return PPS[:, :, :, c]

            if wo_schedule == "after_sin" and ablate != "no_out_proj":
                WO, s_wo_sb = load_wo()
        elif Hp * B * 2 * L <= PSUM_F:
            PP = nl.ndarray((D, Hp, B, 2 * L), dtype=f32, buffer=nl.psum)
            for b in range(B):
                for h in range(Hp):
                    nisa.nc_matmul(dst=PP[:, h, b, :], stationary=SB0[b][:, h, :],
                                   moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
            if wo_schedule == "after_sin" and ablate != "no_out_proj":
                WO, s_wo_sb = load_wo()

            def pp_col(c):
                return PP[:, :, :, c]
        else:
            BPB = PSUM_F // (Hp * 2 * L)
            NBK = -(-B // BPB)
            kernel_assert(NBK <= 2, f"gdn_core_v21_tkg: S_in products B={B} L={L} Hp={Hp}: {NBK} PSUM banks")
            PB = [nl.ndarray((D, PSUM_F), dtype=f32, buffer=nl.psum) for _ in range(NBK)]
            PPS = nl.ndarray((D, Hp, B * 2 * L), dtype=f32, buffer=nl.sbuf)
            for k_b in range(NBK):
                b0_k, nb = k_b * BPB, min(BPB, B - k_b * BPB)
                for b in range(b0_k, b0_k + nb):
                    for h in range(Hp):
                        o = (h * BPB + (b - b0_k)) * 2 * L
                        nisa.nc_matmul(dst=PB[k_b][:, o:o + 2 * L], stationary=SB0[b][:, h, :],
                                       moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
                if k_b == NBK - 1 and wo_schedule == "after_sin" and ablate != "no_out_proj":
                    WO, s_wo_sb = load_wo()
                for h in range(Hp):
                    o = h * BPB * 2 * L
                    nisa.tensor_copy(dst=PPS[:, h, b0_k * 2 * L:(b0_k + nb) * 2 * L],
                                     src=PB[k_b][:, o:o + nb * 2 * L], engine=act)
            PPV = PPS.reshape((D, Hp, B, 2 * L))

            def pp_col(c):
                return PPV[:, :, :, c]

        # Full-B dot products PR / DT (at B=16, L=4: 16*2*16 = 512 <= PSUM_F -> ONE single matmul!)
        PR = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.sbuf)
        for i, (kind, s, t) in enumerate(PAIRS):
            a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
            a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
            nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=cp_eng)
        DT = nl.ndarray((D, NPR, Hp, B), dtype=f32, buffer=nl.sbuf)
        if NPR * Kp * B <= PSUM_F:
            pdt = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * B)), stationary=ones, moving=PR.reshape((D, NPR * Kp * B)))
            for kh in range(Kp):
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)
        else:
            pr_k = nl.ndarray((D, NPR, B), dtype=f32, buffer=nl.sbuf)
            for kh in range(Kp):
                nisa.tensor_copy(dst=pr_k, src=PR[:, :, kh, :], engine=vec)
                pdt = nl.ndarray((D, NPR, B), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pdt.reshape((D, NPR * B)), stationary=ones, moving=pr_k.reshape((D, NPR * B)))
                nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                 src=pdt.expand_dim(2).broadcast(2, rep), engine=act)

        # Un-serialized full-B A, DEC, base_u, base_o, C_kk, C_kq -> pipelined U -> early PDn -> independent O!
        A = []
        DEC = {}
        for t in range(L):
            at = AG[:, :, :, t]
            if t == 0:
                A.append(at)
            else:
                xa = new3()
                vt(xa, A[t - 1], at, nl.multiply)
                A.append(xa)
                for s in range(t):
                    if s == t - 1:
                        DEC[(t, s)] = at
                    else:
                        ya = new3()
                        vt(ya, DEC[(t - 1, s)], at, nl.multiply)
                        DEC[(t, s)] = ya
        base_u = [new3() for _ in range(L)]
        base_o = [new3() for _ in range(L)]
        for t in range(L):
            vt(base_u[t], A[t], pp_col(2 * t), nl.multiply)
            vt(base_o[t], A[t], pp_col(2 * t + 1), nl.multiply)
        C_kk, C_kq = {}, {}
        for t in range(1, L):
            for s in range(t):
                ckk = new3()
                vt(ckk, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                C_kk[(t, s)] = ckk
                ckq = new3()
                vt(ckq, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                C_kq[(t, s)] = ckq

        U = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        for t in range(L):
            acc_u = base_u[t]
            if t > 0:
                cus = [new3() for _ in range(t)]
                for s in range(t):
                    vt(cus[s], C_kk[(t, s)], U[:, :, :, s], nl.multiply)
                for s in range(t):
                    vt(acc_u, acc_u, cus[s], nl.add)
            vmw = new3()
            vt(vmw, Y[:, 2 * Kp:2 * Kp + Hp, :, t], acc_u, nl.subtract)
            vt(U[:, :, :, t], vmw, BETA[:, :, :, t], nl.multiply)

        # Early PDn pend_rows write-back right after U (overlaps 16 HWDGE writes with O + RMSNorm + out_proj!)
        PDn = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=PDn[:, :, 0:Kp * L].reshape((D, B, Kp, L)), src=KN.permute((0, 2, 1, 3)), engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, Kp * L:(Kp + Hp) * L].reshape((D, B, Hp, L)), src=U.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        nisa.tensor_copy(dst=PDn[:, :, (Kp + Hp) * L:PW].reshape((D, B, Hp, L)), src=AG.permute((0, 2, 1, 3)),
                         engine=cp_eng)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PDn[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)

        # 100%-independent O across all t = 0..L-1 (zero RAW/WAR stalls across tokens!)
        O = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        o_diag = [new3() for _ in range(L)]
        for t in range(L):
            vt(o_diag[t], DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
        o_off = {}
        for t in range(1, L):
            for s in range(t):
                oo = new3()
                vt(oo, C_kq[(t, s)], U[:, :, :, s], nl.multiply)
                o_off[(t, s)] = oo
        for t in range(L):
            acc_o = base_o[t]
            for s in range(t):
                vt(acc_o, acc_o, o_off[(t, s)], nl.add)
            vt(O[:, :, :, t], acc_o, o_diag[t], nl.add)

        # Full-B gated RMSNorm (at B=16, L=4: Hp * N = 384 <= 512 -> 1 PSUM bank!)
        Ob = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        if no_pool:
            nisa.activation(dst=Ob, op=nl.copy, data=O)
        else:
            nisa.tensor_copy(dst=Ob, src=O, engine=pool)
        osq = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=Ob)
        mse = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        if Hp * N <= PSUM_F:
            pms = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pms.reshape((D, Hp * N)), stationary=ones, moving=osq.reshape((D, Hp * N)))
            nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                               engine=vec)
        else:
            for h in range(Hp):
                pms = nl.ndarray((D, N), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pms, stationary=ones, moving=osq[:, h, :, :].reshape((D, N)))
                nisa.tensor_scalar(dst=mse[:, h, :, :].reshape((D, N)), data=pms, op0=nl.multiply,
                                   operand0=1.0 / D, op1=nl.add, operand1=EPS, engine=vec)
        rs = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=mse)
        y1 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=vec)
        y2 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=vec)
        nisa.tensor_tensor(dst=yb, data1=y2.reshape((D, Hp, N)), data2=SG_all, op=nl.multiply, engine=vec)
    else:
        # ---- 4B. Zero-spill micro-batched conv_recur (`d2h8_commit_ovl` untouched; `d2h9_*` adds BF16 CS
        # transpose, early NSt/PDn write-backs, no_pool, mb_tpipe, after_m0_sin WO; `d2h10_stream*` streams
        # PD/SEL/SB0/CS/commit for m >= n_in_mbs so peak SBUF stays <= 78 KB/part even at B=24/32!)
        for m, (b0, b1) in enumerate(mbs):
            Bm = b1 - b0
            Nm = Bm * L
            n0 = b0 * L
            BTEm = Bm * NTAP + (Bm * NTAP) % 2
            pd_m = None
            if stream_mode and m >= n_in_mbs:
                load_stream_mb(m)
                pd_m = PD_mb.pop(m)
                sel_m = SEL_mb.pop(m)
                cm_m = None if ablate == "no_commit" else _precomp_commit(pd_m, sel_m, Bm)
                for bm in range(Bm):
                    b = b0 + bm
                    _apply_commit_one(b, bm, SB0[b], cm_m, pd_m)
            CS_m = CS_mb.pop(m)

            if ablate == "no_conv_recur":
                NSt_z = nl.ndarray((Bm * W6, CP), dtype=cdt, buffer=nl.sbuf)
                nisa.memset(dst=NSt_z, value=0.0)
                nisa.tensor_copy(dst=NSt_z[0:Bm * NTAP, 0:CP], src=CS_m, engine=vec)
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                                   indirect_dim=0),
                                  src=NSt_z[bm * W6:(bm + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                                  oob_mode=oob_err)
                pd_wb = PD[:, b0:b1, :] if m < n_in_mbs else pd_m
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                   scalar_offset=offs[b], indirect_dim=0),
                                  src=pd_wb[:, bm, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)
                yb_m = nl.ndarray((D, Hp, Nm), dtype=bf16, buffer=nl.sbuf)
                nisa.memset(dst=yb_m, value=0.0)
                nisa.tensor_copy(dst=yb_m[:, 0, 0:1], src=SB0[b0][:, 0, 0:1], engine=vec)
                nisa.tensor_copy(dst=yb_m[:, 0, 2:3], src=X_in[:, 0, b0, 0:1], engine=vec)
                nisa.activation(dst=yb_m[:, 1, 0:1], op=nl.copy, data=SG_all[:, 0, n0:n0 + 1])
                nisa.tensor_copy(dst=yb_m[:, 2, 0:1], src=b_sb_all[:, 0, n0:n0 + 1], engine=vec)
                nisa.tensor_copy(dst=yb[:, :, n0:n0 + Nm], src=yb_m, engine=vec)
                SB0[b0:b1] = [None] * Bm
                for m_pf in range(m + 1, len(mbs)):
                    if not mb_loaded[m_pf]:
                        load_stream_mb(m_pf)
                        break
                if ((wo_schedule == "after_sin" and m == len(mbs) - 1)
                        or (wo_schedule == "after_m0_sin" and m == max(0, len(mbs) - 2))) and ablate != "no_out_proj":
                    WO, s_wo_sb = load_wo()
                continue

            def new3_m():
                return nl.ndarray((D, Hp, Bm), dtype=f32, buffer=nl.sbuf)

            if bf16_cs_t and cdt != bf16:
                CS_bf = nl.ndarray((Bm * NTAP, CP), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=CS_bf, op=nl.copy, data=CS_m)
                pw = nl.ndarray((D, NTL, BTEm), dtype=bf16, buffer=nl.psum)
                for l in range(NTL):
                    nisa.nc_transpose(dst=pw[:, l, 0:Bm * NTAP], data=CS_bf[0:Bm * NTAP, l * D:(l + 1) * D],
                                      engine=tens)
            else:
                pw = nl.ndarray((D, NTL, BTEm), dtype=cdt, buffer=nl.psum)
                for l in range(NTL):
                    nisa.nc_transpose(dst=pw[:, l, 0:Bm * NTAP], data=CS_m[0:Bm * NTAP, l * D:(l + 1) * D],
                                      engine=tens)
            F = nl.ndarray((D, NTL, Bm, W6), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=F[:, :, :, 0:NTAP], src=pw[:, :, 0:Bm * NTAP].reshape((D, NTL, Bm, NTAP)), engine=vec)
            if early_wb_mb:
                nisa.tensor_copy(dst=F[:, :, :, NTAP:W6], src=X_in[:, :, b0:b1, :], engine=vec)
            else:
                for l in range(NTL):
                    nisa.tensor_copy(dst=F[:, l, :, NTAP:W6], src=X_in[:, l, b0:b1, :], engine=vec)

            def _write_nst_mb():
                NSt = nl.ndarray((Bm * W6, NTL, D), dtype=cdt, buffer=nl.sbuf)
                for l in range(NTL):
                    pt = nl.ndarray((Bm * W6, D), dtype=bf16, buffer=nl.psum)
                    nisa.nc_transpose(dst=pt, data=F[:, l, :, :].reshape((D, Bm * W6)), engine=tens)
                    nisa.tensor_copy(dst=NSt[:, l, :], src=pt, engine=act)
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                                   indirect_dim=0),
                                  src=NSt[bm * W6:(bm + 1) * W6, :, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp,
                                  oob_mode=oob_err)

            if early_wb_mb:
                _write_nst_mb()

            BETA = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=BETA.reshape((D, Hp, Nm)), op=nl.sigmoid, data=b_sb_all[:, :, n0:n0 + Nm])
            xg = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xg, data1=a_sb_all[:, :, n0:n0 + Nm],
                               data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, Nm), op=nl.add, engine=vec)
            spl = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=spl, op=nl.softplus, data=xg)
            gg = nl.ndarray((D, Hp, Nm), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gg, data1=spl,
                               data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, Nm),
                               op=nl.multiply, engine=vec)
            AG = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=AG.reshape((D, Hp, Nm)), op=nl.exp, data=gg)

            def wtap_m(j):
                return WC[:, :, j].expand_dim(2).broadcast(2, Bm).expand_dim(3).broadcast(3, L)

            acc = nl.ndarray((D, NTL, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=acc, data1=F[:, :, :, 0:L], data2=wtap_m(0), op=nl.multiply, engine=vec)
            if early_wb_mb:
                tmp_c = [nl.ndarray((D, NTL, Bm, L), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
                for j in range(1, KC):
                    tc_j = tmp_c[j & 1]
                    nisa.tensor_tensor(dst=tc_j, data1=F[:, :, :, j:j + L], data2=wtap_m(j), op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=acc, data1=acc, data2=tc_j, op=nl.add, engine=vec)
            else:
                tmp_c = nl.ndarray((D, NTL, Bm, L), dtype=f32, buffer=nl.sbuf)
                for j in range(1, KC):
                    nisa.tensor_tensor(dst=tmp_c, data1=F[:, :, :, j:j + L], data2=wtap_m(j), op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp_c, op=nl.add, engine=vec)
            Y = nl.ndarray((D, NTL, Bm, L), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Y, op=nl.silu, data=acc)

            if not early_wb_mb:
                _write_nst_mb()

            sq = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
            pss = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * Nm)), stationary=ones, moving=sq.reshape((D, 2 * Kp * Nm)))
            sse = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                               operand1=float(D), engine=vec)
            nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
            rn = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rn, op=nl.rsqrt, data=sse)
            QK = nl.ndarray((D, 2 * Kp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
            QN = QK[:, 0:Kp]
            KN = QK[:, Kp:2 * Kp]
            MV = nl.ndarray((D, Kp, Bm, L, 2), dtype=bf16 if use_bf16_sin else f32, buffer=nl.sbuf)
            if no_pool:
                MV2 = MV.reshape((D, Kp * Bm * L, 2))
                nisa.tensor_copy(dst=MV2[:, :, 0], src=KN.reshape((D, Kp * Bm * L)), engine=vec)
                nisa.tensor_copy(dst=MV2[:, :, 1], src=QN.reshape((D, Kp * Bm * L)), engine=vec)
            else:
                nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
                nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

            if ablate == "no_sin":
                PPS = nl.ndarray((D, Hp, Bm, 2 * L), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=PPS, value=0.0)
                nisa.tensor_copy(dst=PPS[:, 0, 0, 0:1], src=MV[:, 0, 0, 0, 0:1], engine=vec)

                def pp_col_m(c):
                    return PPS[:, :, :, c]
            elif Hp * Bm * 2 * L <= PSUM_F:
                PP = nl.ndarray((D, Hp, Bm, 2 * L), dtype=f32, buffer=nl.psum)
                for bm in range(Bm):
                    b = b0 + bm
                    for h in range(Hp):
                        nisa.nc_matmul(dst=PP[:, h, bm, :], stationary=SB0[b][:, h, :],
                                       moving=MV[:, h // rep, bm, :, :].reshape((D, 2 * L)))

                def pp_col_m(c):
                    return PP[:, :, :, c]
            else:
                BPB = PSUM_F // (Hp * 2 * L)
                NBK = -(-Bm // BPB)
                kernel_assert(NBK <= 2, f"gdn_core_v21_tkg: S_in products Bm={Bm} L={L} Hp={Hp}: {NBK} PSUM banks")
                PB = [nl.ndarray((D, PSUM_F), dtype=f32, buffer=nl.psum) for _ in range(NBK)]
                PPS = nl.ndarray((D, Hp, Bm * 2 * L), dtype=f32, buffer=nl.sbuf)
                for k_b in range(NBK):
                    bm0, nb = k_b * BPB, min(BPB, Bm - k_b * BPB)
                    for bm in range(bm0, bm0 + nb):
                        b = b0 + bm
                        for h in range(Hp):
                            o = (h * BPB + (bm - bm0)) * 2 * L
                            nisa.nc_matmul(dst=PB[k_b][:, o:o + 2 * L], stationary=SB0[b][:, h, :],
                                           moving=MV[:, h // rep, bm, :, :].reshape((D, 2 * L)))
                    for h in range(Hp):
                        o = h * BPB * 2 * L
                        nisa.tensor_copy(dst=PPS[:, h, bm0 * 2 * L:(bm0 + nb) * 2 * L],
                                         src=PB[k_b][:, o:o + nb * 2 * L], engine=act)
                PPV = PPS.reshape((D, Hp, Bm, 2 * L))

                def pp_col_m(c):
                    return PPV[:, :, :, c]

            # SB0[b0:b1] is now DEAD: prefetch next streamed micro-batch (keeps <= 2 SB0_m live), then load WO
            # right after the penultimate micro-batch's S_in (only 8 SB0 slots live alongside WO, ~42 KB/part!)
            if stream_mode:
                SB0[b0:b1] = [None] * Bm
                for m_pf in range(m + 1, len(mbs)):
                    if not mb_loaded[m_pf]:
                        load_stream_mb(m_pf)
                        break
            if ((wo_schedule == "after_sin" and m == len(mbs) - 1)
                    or (wo_schedule == "after_m0_sin" and m == max(0, len(mbs) - 2))) and ablate != "no_out_proj":
                WO, s_wo_sb = load_wo()

            PR = nl.ndarray((D, NPR, Kp, Bm), dtype=f32, buffer=nl.sbuf)
            for i, (kind, s, t) in enumerate(PAIRS):
                a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
                a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
                nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=cp_eng)
            DT = nl.ndarray((D, NPR, Hp, Bm), dtype=f32, buffer=nl.sbuf)
            if NPR * Kp * Bm <= PSUM_F:
                pdt = nl.ndarray((D, NPR, Kp, Bm), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * Bm)), stationary=ones,
                               moving=PR.reshape((D, NPR * Kp * Bm)))
                for kh in range(Kp):
                    nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                     src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)
            else:
                pr_k = nl.ndarray((D, NPR, Bm), dtype=f32, buffer=nl.sbuf)
                for kh in range(Kp):
                    nisa.tensor_copy(dst=pr_k, src=PR[:, :, kh, :], engine=vec)
                    pdt = nl.ndarray((D, NPR, Bm), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=pdt.reshape((D, NPR * Bm)), stationary=ones, moving=pr_k.reshape((D, NPR * Bm)))
                    nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                                     src=pdt.expand_dim(2).broadcast(2, rep), engine=act)

            U = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            O = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            A = []
            DEC = {}
            for t in range(L):
                at = AG[:, :, :, t]
                if t == 0:
                    A.append(at)
                else:
                    xa = new3_m()
                    vt(xa, A[t - 1], at, nl.multiply)
                    A.append(xa)
                    for s in range(t):
                        if s == t - 1:
                            DEC[(t, s)] = at
                        else:
                            ya = new3_m()
                            vt(ya, DEC[(t - 1, s)], at, nl.multiply)
                            DEC[(t, s)] = ya

            def _write_pdn_mb():
                PDn = nl.ndarray((D, Bm, PW), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=PDn[:, :, 0:Kp * L].reshape((D, Bm, Kp, L)), src=KN.permute((0, 2, 1, 3)),
                                 engine=cp_eng)
                nisa.tensor_copy(dst=PDn[:, :, Kp * L:(Kp + Hp) * L].reshape((D, Bm, Hp, L)),
                                 src=U.permute((0, 2, 1, 3)), engine=cp_eng)
                nisa.tensor_copy(dst=PDn[:, :, (Kp + Hp) * L:PW].reshape((D, Bm, Hp, L)),
                                 src=AG.permute((0, 2, 1, 3)), engine=cp_eng)
                for bm in range(Bm):
                    b = b0 + bm
                    nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                   scalar_offset=offs[b], indirect_dim=0),
                                  src=PDn[:, bm, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq, oob_mode=oob_err)

            if mb_tpipe:
                # Zero-spill mb=8 (+5.8 KB/part) pipelined recurrence: frees PP immediately, non-aliasing U & O!
                base_u = [new3_m() for _ in range(L)]
                base_o = [new3_m() for _ in range(L)]
                for t in range(L):
                    vt(base_u[t], A[t], pp_col_m(2 * t), nl.multiply)
                    vt(base_o[t], A[t], pp_col_m(2 * t + 1), nl.multiply)
                C_kk, C_kq = {}, {}
                for t in range(1, L):
                    for s in range(t):
                        ckk = new3_m()
                        vt(ckk, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                        C_kk[(t, s)] = ckk
                        ckq = new3_m()
                        vt(ckq, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                        C_kq[(t, s)] = ckq
                for t in range(L):
                    acc_u = base_u[t]
                    if t > 0:
                        cus = [new3_m() for _ in range(t)]
                        for s in range(t):
                            vt(cus[s], C_kk[(t, s)], U[:, :, :, s], nl.multiply)
                        for s in range(t):
                            vt(acc_u, acc_u, cus[s], nl.add)
                    vmw = new3_m()
                    vt(vmw, Y[:, 2 * Kp:2 * Kp + Hp, :, t], acc_u, nl.subtract)
                    vt(U[:, :, :, t], vmw, BETA[:, :, :, t], nl.multiply)
                if early_wb_mb:
                    _write_pdn_mb()
                o_diag = [new3_m() for _ in range(L)]
                for t in range(L):
                    vt(o_diag[t], DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
                o_off = {}
                for t in range(1, L):
                    for s in range(t):
                        oo = new3_m()
                        vt(oo, C_kq[(t, s)], U[:, :, :, s], nl.multiply)
                        o_off[(t, s)] = oo
                for t in range(L):
                    acc_o = base_o[t]
                    for s in range(t):
                        vt(acc_o, acc_o, o_off[(t, s)], nl.add)
                    vt(O[:, :, :, t], acc_o, o_diag[t], nl.add)
                if not early_wb_mb:
                    _write_pdn_mb()
            else:
                tw, tc, tcu = new3_m(), new3_m(), new3_m()
                for t in range(L):
                    vt(tw, A[t], pp_col_m(2 * t), nl.multiply)
                    for s in range(t):
                        vt(tc, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                        vt(tcu, tc, U[:, :, :, s], nl.multiply)
                        vt(tw, tw, tcu, nl.add)
                    vt(tc, Y[:, 2 * Kp:2 * Kp + Hp, :, t], tw, nl.subtract)
                    vt(U[:, :, :, t], tc, BETA[:, :, :, t], nl.multiply)
                if early_wb_mb:
                    _write_pdn_mb()
                for t in range(L):
                    vt(tw, A[t], pp_col_m(2 * t + 1), nl.multiply)
                    for s in range(t):
                        vt(tc, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                        vt(tcu, tc, U[:, :, :, s], nl.multiply)
                        vt(tw, tw, tcu, nl.add)
                    vt(tc, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
                    vt(O[:, :, :, t], tw, tc, nl.add)
                if not early_wb_mb:
                    _write_pdn_mb()

            Ob = nl.ndarray((D, Hp, Bm, L), dtype=bf16, buffer=nl.sbuf)
            if no_pool:
                nisa.activation(dst=Ob, op=nl.copy, data=O)
            else:
                nisa.tensor_copy(dst=Ob, src=O, engine=pool)
            osq = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=osq, op=nl.square, data=Ob)
            pms = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pms.reshape((D, Hp * Nm)), stationary=ones, moving=osq.reshape((D, Hp * Nm)))
            mse = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                               engine=vec)
            rs = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rs, op=nl.rsqrt, data=mse)
            y1 = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=vec)
            y2 = nl.ndarray((D, Hp, Bm, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=vec)
            nisa.tensor_tensor(dst=yb[:, :, n0:n0 + Nm], data1=y2.reshape((D, Hp, Nm)),
                               data2=SG_all[:, :, n0:n0 + Nm], op=nl.multiply, engine=vec)

    # ================= Step 5: Local-heads-first `out_proj` (hides `sendrecv(yb -> ybp)`!)
    if nprog > 1:
        ybp = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.sbuf)
        nisa.sendrecv(src=yb, dst=ybp, send_to_rank=(1 - pid), recv_from_rank=(1 - pid), pipe_id=0)
    osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
    if ablate == "no_out_proj":
        nisa.memset(dst=osb, value=0.0)
        ns = max(2, (min(N, HO // 2) // 2) * 2)
        nisa.tensor_copy(dst=osb[0:N, 0:ns], src=yb[:, 0, :][0:N, 0:ns], engine=vec)
        if nprog > 1:
            nisa.tensor_copy(dst=osb[0:N, ns:2 * ns], src=ybp[:, 0, :][0:N, 0:ns], engine=vec)
    else:
        obanks = [(c0_b, min(PSUM_F, HO - c0_b)) for c0_b in range(0, HO, PSUM_F)]
        PO = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in obanks]
        for idx, g in enumerate(head_order):
            gp, gl = g // Hp, g % Hp
            src = yb if (nprog == 1 or gp == pid) else ybp
            for j, (c0_b, cw) in enumerate(obanks):
                nisa.nc_matmul(dst=PO[j][0:N, 0:cw], stationary=src[:, gl, :],
                               moving=WO[:, g * HO + c0_b:g * HO + c0_b + cw], accumulate=(idx > 0))
        if fp8_w:
            osb_f = nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.sbuf)
            for j, (c0_b, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb_f[0:N, 0:cw], src=PO[j][0:N, 0:cw], engine=act)
                nisa.tensor_tensor(dst=osb[0:N, c0_b:c0_b + cw], data1=osb_f[0:N, 0:cw],
                                   data2=s_wo_sb[0:N, c0_b:c0_b + cw], op=nl.multiply, engine=vec)
        else:
            for j, (c0_b, cw) in enumerate(obanks):
                nisa.tensor_copy(dst=osb[0:N, c0_b:c0_b + cw], src=PO[j][0:N, 0:cw], engine=act)
    nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st, oob_mode=oob_err)
    return part


def make_core_kernel(variant: str = "g1", tag: str = "", fp8_w: bool = False, ablate: str | None = None):
    """The G1 kernel with variant's DMA/compute scheme (`CORE_VARIANTS`, `CORE_OPTS`), named
    `kernel_name(variant, tag, fp8_w, ablate)`. With `fp8_w=True`, accepts per-output-channel fp32 scales
    `s_wi [P, WP]` and `s_wo [P, HO]` alongside FP8 E4M3 `wi` / `wo` weights (native BF16 x FP8 `nc_matmul`)."""
    wq, lay, late, ring_ = CORE_VARIANTS[variant]
    opts = CORE_OPTS.get(variant, {})
    is_v21 = bool(opts.get("v21", False))
    v21_opts = {k: v for k, v in opts.items() if k != "v21"} if is_v21 else None
    is_mb = (not is_v21) and ("mb_size" in opts)

    if fp8_w:
        def gdn_core_fp8_tkg(x, wi, wo, s_wi, s_wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel):
            """[rev4-fp8] G1 GDN decode core with native FP8 E4M3 wi/wo weights and per-channel fp32 scales."""
            if is_v21:
                return _gdn_core_v21_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                                          wq, lay, ring_, s_wi=s_wi, s_wo=s_wo, ablate=ablate, **v21_opts)
            if is_mb:
                return _gdn_core_mb_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                                         wq, lay, ring_, s_wi=s_wi, s_wo=s_wo, ablate=ablate, **opts)
            return _gdn_core_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                                  wq, lay, late, ring_, s_wi=s_wi, s_wo=s_wo, ablate=ablate, **opts)

        gdn_core_fp8_tkg.__name__ = gdn_core_fp8_tkg.__qualname__ = kernel_name(variant, tag, fp8_w=True, ablate=ablate)
        return gdn_core_fp8_tkg

    def gdn_core_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel):
        """[rev5-bf16] G1 GDN decode core (g1/d2h/d2h2/d2h5 unchanged; d2h8 V2.1 unified in_proj+commit + recur_opt)."""
        if is_v21:
            return _gdn_core_v21_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                                      wq, lay, ring_, ablate=ablate, **v21_opts)
        if is_mb:
            return _gdn_core_mb_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                                     wq, lay, ring_, ablate=ablate, **opts)
        return _gdn_core_body(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel,
                              wq, lay, late, ring_, ablate=ablate, **opts)

    gdn_core_tkg.__name__ = gdn_core_tkg.__qualname__ = kernel_name(variant, tag, fp8_w=False, ablate=ablate)
    return gdn_core_tkg


CORE_KERNELS = {v: make_core_kernel(v) for v in CORE_VARIANTS}
CORE_KERNELS_FP8 = {v: make_core_kernel(v, fp8_w=True) for v in CORE_VARIANTS}
ABLATE_KERNELS = {
    (v, a): make_core_kernel(v, ablate=a)
    for v in ("d2h2", "d2h3a", "d2h3", "d2p", "d2h4_dir", "d2h4_nop", "d2h4", "d2h4_stw",
              "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_pre", "d2h5_mb8_s1_early", "d2h6_mb4", "d2h6_mb4_s1",
              "d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool", "d2h7_pkhv",
              "d2h8_base", "d2h8_commit_ovl", "d2h8_recur_opt", "d2h8_wo_st", "d2h8_full", "d2h8_hw3",
              "d2h9_fast_conv", "d2h9_mb8_tpipe", "d2h9_ring8", "d2h9_full",
              "d2h10_stream", "d2h10_stream_st", "d2h10_stream2")
    for a in GDN_ABLATES
}
gdn_core_tkg = CORE_KERNELS["g1"]


def floor_name(variant: str) -> str:
    return "gdn_dma_floor_tkg" if variant == "g1" else f"gdn_dma_floor_{variant}_tkg"


def make_floor_kernel(variant: str = "g1"):
    """gdn_dma_floor_tkg (same signature as gdn_core_tkg): only the DMAs of variant's kernel, in its queue scheme and
    issue order (offset tables, x, every in_proj chunk, the per-request state / record / window reads, the constants,
    the out_proj chunks, then the S_in / window / record write-backs and the partial), without compute and without the
    in_proj ring's gating. Live sink: column j of the partial's program block holds rows 0..r-1 of column 0 of the
    j-th loaded tile (`floor_layout`); the write-backs store the S_base rows and records unchanged and zero windows.
    The bandwidth floor of the variant's DMA set (the b | a broadcast and the programs' yh^T swap are left out)."""
    wq, lay, late, _ = CORE_VARIANTS[variant]
    ssm_2d_head = CORE_OPTS.get(variant, {}).get("ssm_2d_head", False)

    def gdn_dma_floor_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel):
        N, H = x.shape
        B = slots.shape[1]
        NA = aux.shape[1]
        HV = (NA - 1) // 2
        CT = conv_cm.shape[1]
        C = CT * D
        HK = (C - HV * D) // (2 * D)
        L = N // B
        W6 = NTAP + L
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        pid = nl.program_id(0) if nl.program_ndim() else 0
        rep = HV // HK
        Kp = HK // nprog
        Hp = Kp * rep
        h0 = pid * Hp
        NTL = 2 * Kp + Hp
        CP = NTL * D
        KH = H // D
        WP = (NTL + Hp) * D + 2 * Hp
        HO = H // nprog
        PW = (Kp + 2 * Hp) * L
        kernel_assert(KH + HV + 2 * B + 5 <= HO and N <= D, "gdn_dma_floor_tkg: sink columns")
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        vec, pool = nisa.engine.vector, nisa.engine.gpsimd
        sp, aq = nisa.engine.sync, nisa.engine.scalar
        hw = nisa.dge_mode.hwdge
        st = nisa.dge_mode.none
        cdt = conv_rows.dtype
        sdt = ssm_rows.dtype
        part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
        osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=osb, value=0.0, engine=pool)
        col = [0]

        def sink(src, rows):  # column 0 of rows 0..r-1 of a loaded tile -> the next sink column
            r = min(N, rows)
            j = col[0]
            nisa.tensor_copy(dst=osb[0:r, j:j + 1], src=src[0:r, 0:1], engine=vec)
            col[0] = j + 1

        def offsets(tab):
            t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp)
            out = []
            for b in range(B):
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
                out.append(ob)
            return out

        offs = offsets(slots)
        ords = offsets(crd)
        owr = offsets(cwr)
        x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x, dge_mode=st)
        WQ = {"st": (None,), "st_w": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]

        def wdma(dst, src, i):
            q = WQ[i % len(WQ)]
            if q is None:
                nisa.dma_copy(dst=dst, src=src, dge_mode=st)
            else:
                nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q)

        ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
                  dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))
        SB0 = []
        PD = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)
        CS = nl.ndarray((B * NTAP, CP), dtype=cdt, buffer=nl.sbuf)

        def load_states():
            for b in range(B):
                if ssm_2d_head:
                    sbh = []
                    for h in range(Hp):
                        sh_t = nl.ndarray((D, D), dtype=sdt, buffer=nl.sbuf)
                        nisa.dma_copy(dst=sh_t, src=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                                scalar_offset=offs[b], indirect_dim=0),
                                      dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
                        sbh.append(sh_t)
                    SB0.append(sbh)
                else:
                    sb = nl.ndarray((D, Hp, D), dtype=sdt, buffer=nl.sbuf)
                    nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                                  dge_mode=hw, engine=sp if b % 2 == 0 else aq)
                    SB0.append(sb)
                nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                                scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=aq if b % 2 == 0 else sp)
                nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)

        if not late:
            load_states()
        WI = []
        for kc in range(KH):
            t = nl.ndarray((D, WP), dtype=bf16, buffer=nl.sbuf)
            wdma(t, wi[pid, :, kc * WP:(kc + 1) * WP], kc)
            WI.append(t)
        if late:
            load_states()
        SEL = nl.ndarray((D, B, L + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=SEL, src=sel.ap(pattern=[[0, D], [L + 1, B], [1, L + 1]], offset=0), dge_mode=st)
        WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st)
        AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=AX, src=aux, dge_mode=st)
        WO = nl.ndarray((D, HV * HO), dtype=bf16, buffer=nl.sbuf)
        for g in range(HV):
            wdma(WO[:, g * HO:(g + 1) * HO], wo[pid, :, g * HO:(g + 1) * HO], KH + g)
        # sink: wi chunks, wo chunks, S_base rows, records, windows, constants (floor_layout)
        for kc in range(KH):
            sink(WI[kc], D)
        for g in range(HV):
            sink(WO[:, g * HO:g * HO + 1], D)
        for b in range(B):
            sink(SB0[b][0] if ssm_2d_head else SB0[b][:, 0, :], D)
        for b in range(B):
            sink(PD[:, b, :], D)
        sink(CS, B * NTAP)
        sink(SEL[:, 0, :], D)
        sink(WC[:, 0, :], D)
        sink(AX, D)
        sink(x_sb, N)
        # write-backs: S_base rows and records unchanged, zero windows, the partial
        for b in range(B):
            if ssm_2d_head:
                for h in range(Hp):
                    nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D,
                                                  scalar_offset=offs[b], indirect_dim=0),
                                  src=SB0[b][h], dge_mode=hw, engine=sp if (b * Hp + h) % 2 == 0 else aq)
            else:
                nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              src=SB0[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
        nst_b = min(B, D // W6)
        NSt = nl.ndarray((nst_b * W6, CP), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=NSt, value=0.0, engine=pool)
        for b in range(B):
            bm_f = b % nst_b
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt[bm_f * W6:(bm_f + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PD[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st)
        return part

    gdn_dma_floor_tkg.__name__ = gdn_dma_floor_tkg.__qualname__ = floor_name(variant)
    return gdn_dma_floor_tkg


FLOOR_KERNELS = {
    v: make_floor_kernel(v)
    for v in ("g1", "d2", "d2e", "d2h", "d2h2", "d2h3a", "d2h3", "d2h3_stw", "d2p", "d2p_stw", "d2h4_stw", "d3")
}
