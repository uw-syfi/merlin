"""Engine configuration: layout, buckets, region granularity and per-op implementation choice."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR

# Measured-best implementation per op (lane notes: ops/gdn.md, ops/qsa.md, ops/moe.md, ops/head.py).
DEFAULT_IMPLS = {
    "gdn_prefill": "nki",          # gdn_cte + conv kernel; torch cliffs at T=8192 (gdn.md)
    "gdn_decode": "torch",         # torch decode mixer + decode_region_policy (gdn.md)
    "qsa_prefill_attn": "auto",    # qsa.prefill_attn_auto: nki <= 2048, torch_dense <= 8192, else torch_sparse (qsa.md)
    #                                opt-in "nki_masked": auto, but mask front + NKI masked flash back where
    #                                qsa.masked_prefill_ok (2048 < C <= 8192, T % 256 == 0; qsa.md round 9)
    "qsa_decode_attn": "torch_sparse",  # kv_shards > 1: opt-in "nki", the sharded decode attention kernel
    "qsa_select": "nki",           # opt-in "nki_radix": exact radix-select kernel at decode (qsa.md round 9b)
    "qsa_scores": "torch",
    # The sharded varlen window prefill front (prefill_varlen "window", kv_shards 2): "window" one front per window
    # (qsa_sharded.prefill_front, each writing its k / v); opt-in "kv_once" (plan 53's j208 finding): the same fronts
    # with the windows' k / v written once for the chunk after the last window's projection (qsa_sharded.write_kv;
    # the front never reads k / v, so the pools are bit-identical; the per-window k / v writes in one region cost
    # ~4.4-5 ms per extra window).
    "qsa_front": "window",
    # The sharded decode front only (kv_shards > 1, ops/qsa_sharded.decode_front; its prefill fronts and the unsharded
    # layout read qsa_select / qsa_scores): opt-in select "radix" (radix select kernel + NKI counting) and scores "nki"
    # (the masked scores kernel, needs select "radix"). ops/qsa.md "Sharded QSA decode kernels".
    "qsa_decode_select": "nki",
    "qsa_decode_scores": "torch",
    "moe_router": "torch_topk_first",
    "moe_routed": "auto",
    "moe_shared": "torch",
    "hc_mix": "torch",
    "lm_head_argmax": "torch",
}

# The 2-chip AgentX replica (TP8 / EP8: 16 decode rows and 64 local experts per rank, FP8 checkpoint, fp32 GDN
# state; the boot profile AGENTX_2CHIP passes these):
# - moe_routed fp8: the routed experts read their FP8 bytes directly (ops/moe.py `routed_fp8`: the active-expert FP8
#   kernel at decode, grouped dequant at prefill) instead of dequantizing the whole layer every step; it also replaces
#   routed_auto's EP32-tuned decode choice (nki_tkg at 2-10 rows per rank);
# - gdn_decode nki_fused2, hc_mix nki_fused: the fused GDN decode kernel and the fused HC mix / combine+mix kernels,
#   measured at those shapes (ops/gdn.md and ops/hyperconnection.md "2-chip TP8").
# - qsa_decode_select radix, qsa_decode_scores nki, qsa_decode_attn nki: the sharded QSA decode kernels (ops/qsa.md
#   "Sharded QSA decode kernels": masked scores, radix select + NKI counting, attention over the selected groups;
#   j86: decode front + back per layer 2.2x faster at B16 x 90k).
# Each new kernel self-tests on the device at engine start.
AGENTX_2CHIP_IMPLS = dict(DEFAULT_IMPLS, moe_routed="fp8", gdn_decode="nki_fused2", hc_mix="nki_fused",
                          qsa_decode_select="radix", qsa_decode_scores="nki", qsa_decode_attn="nki")

# The 4-chip disaggregated prefill engine (PD_PREFILL_4C: attention TP4 x DP4, MoE EP16 over the 16 cores, kv_shards 2,
# 4 x 512-row varlen windows per chip): plan 48's accepted integration arm "I" (bench_pd_prefill ARMS["I"], ac1e788;
# j213: 614.5 / 645.3 ms per 8192-token step at 100k) on the fused HC of the 2-chip set; its decode impls stay the
# defaults (the engine never decodes). Kernel swaps enter as one impl value per op here.
# - moe_shared torch_own: plan 52's MoE call site (routed BF16 output straight to the reduce-scatter, the whole shared
#   expert on the rank's own rows after it);
# - moe_routed fp8_esplit_pd: plan 55's arm (ops/moe_esplit_pd.py): K1 routes each rank's own rows on the device, the
#   records are all-gathered (x moe_live), K2 builds plan 54's expert-split tables, es_dr runs the rank's x8pc experts
#   (the operands PD_DECODE_8C's fused decode serves) and the chunk-tail RS returns the rank's rows; one layer's block
#   per region, self-tested on every rank at start. j250: -105.8 ms per step at 131k vs fp8_ws_dq (621.6 -> 515.8),
#   -97.1 at 16k, -93.9 at 262k; next ids 48 / 48, logits KL median <= 0.005 (x8pc numerics, rel 0.13). It replaces
#   fp8_ws_dq (plans 44 / 47 / 52, ops/moe_wstat.py: the weights-stationary FP8 experts, kept as an impl; plan 57's
#   Job D serves the arm);
# - gdn_prefill nki_wy: plan 40's fused varlen GDN prefill mixer;
# - qsa_select nki_pf: plan 34's K_A' local top-512 (prefilter + 2k-column gathers: plan 56, j249);
# - qsa_prefill_attn union_pd: plan 45's union back at the buckets union_pd_ok takes (64k, 131k at kv_shards 2) and,
#   262k, in two key halves of the 131k kernels with an exact merge, a region per half and window (plan 60:
#   union_pd_split, the engine's split back stage list);
# - qsa_front kv_once: the window fronts' k / v written once per chunk (plan 53's j208 finding; bit-identical pools);
# - qsa_front / qsa_back chunk (plan 70, ops/qsa_chunk_pd.py): the step's 4 windows as ONE QSA front (one k / v write,
#   K_SW / K_A' / K_B2 / K_C2 over the chunk's rows) and ONE union back (one kernel set over the windows, one merge and
#   o_proj; 262k: two key-half regions). j272 on PD_PREFILL_4C_MTP: the quiet step -45.7 / -54.6 / -106.2 ms at
#   64k / 131k / 262k (-76.3 at FINAL-2's bucket mix), every layer's streams and both ids bitwise equal to the window
#   path in context. Its start-up self-tests (chunk_back_self_test, front_pd_self_test) run with it.
# The engine self-tests each kernel on the device at start (every bucket it serves, where the kernel has one).
# PD_PREFILL_WINDOW_IMPLS: the same set on the window path (Job E's): the off switch FLASHNEXT_QSA_CHUNK=0
# (`pd_prefill_impls`).
PD_PREFILL_WINDOW_IMPLS = dict(DEFAULT_IMPLS, moe_shared="torch_own", moe_routed="fp8_esplit_pd", gdn_prefill="nki_wy",
                               qsa_select="nki_pf", qsa_prefill_attn="union_pd", qsa_front="kv_once",
                               hc_mix="nki_fused")
PD_PREFILL_IMPLS = dict(PD_PREFILL_WINDOW_IMPLS, qsa_front="chunk", qsa_back="chunk")
QSA_CHUNK_ENV = "FLASHNEXT_QSA_CHUNK"
# Clean-slate V2 QSA prefill front & back (ops/qsa_prefill_v2.py): fused streaming context-true dynamic front +
# compact sel_gid hand-off (no 128 MB dense gb, no K_C2) + single-pass lean union back up to 262k (no 2-half split).
# Set FLASHNEXT_QSA_PREFILL_V2=27 (or FLASHNEXT_QSA_PREFILL_V27=1) for Production Hybrid V2.7 (ops/qsa_prefill_v27.py):
# fused qkv_idx_proj GEMM + dynamic p2 K_SA_V27 + fast 16k masked_chunk + V2.6 TR=10 union + zero-copy a2a merge+gate.
QSA_PREFILL_V2_ENV = "FLASHNEXT_QSA_PREFILL_V2"
QSA_PREFILL_V27_ENV = "FLASHNEXT_QSA_PREFILL_V27"
# Plan 57 Job F, plan 72 stage 1: "1" serves moe_routed "fp8_esplit_pd8" on the prefill pools (K1 v2's FP8 payload
# gathered after the records, K2 v2, es_dr8; bitwise the fp8_esplit_pd arm, self-tested at start: self_test_x8)
MOE_X8_ENV = "FLASHNEXT_PD_MOE_X8"
# Track 2C / Track B2: opt-in clean-slate prefill MoE V2 / V2.5 ("v2" -> fp8_prefill_v2, "v2_bf16" -> fp8_prefill_v2_bf16,
# "v24" -> fp8_prefill_v24 with torch_own shared expert). Default unset keeps served fp8_esplit_pd untouched.
PREFILL_MOE_ENV = "FLASHNEXT_PREFILL_MOE"
# Track B2: opt-in prefill GDN WY V2 ("nki_wy_v2" drop-in or "nki_wy_fused" full fused in_proj+WY+out_proj; pure BF16).
GDN_PREFILL_ENV = "FLASHNEXT_GDN_PREFILL"


def pd_prefill_impls() -> dict:
    """The P/D prefill engine's impls: PD_PREFILL_IMPLS (plan 70's chunk front / back), or PD_PREFILL_WINDOW_IMPLS
    with FLASHNEXT_QSA_CHUNK=0 (an A/B against the window path); FLASHNEXT_QSA_PREFILL_V2=1 selects clean-slate V2
    QSA prefill front & back (`qsa_front='chunk_v2'`, `qsa_back='chunk_v2'`, `qsa_prefill_attn='union_v2'`);
    FLASHNEXT_PD_MOE_X8=1 takes plan 72's fp8_esplit_pd8 routed MoE; FLASHNEXT_PREFILL_MOE=v2 / v2_bf16 / v24 takes
    Track 2C/B2's unified prefill MoE V2/V2.4; FLASHNEXT_GDN_PREFILL=nki_wy_v2 / nki_wy_fused selects GDN prefill V2.
    Read where the engine config is built, so the supervisor and its rank processes agree through the inherited env."""
    out = dict(PD_PREFILL_WINDOW_IMPLS if os.environ.get(QSA_CHUNK_ENV, "1") == "0" else PD_PREFILL_IMPLS)
    v2_env = os.environ.get(QSA_PREFILL_V2_ENV, "0").strip().lower()
    if v2_env in ("27", "v27", "2.7") or os.environ.get(QSA_PREFILL_V27_ENV, "0").strip() == "1":
        out.update(qsa_front="chunk_v27", qsa_back="chunk_v27", qsa_prefill_attn="union_v27")
    elif v2_env == "1":
        out.update(qsa_front="chunk_v2", qsa_back="chunk_v2", qsa_prefill_attn="union_v2")
    pm = os.environ.get(PREFILL_MOE_ENV, "").strip().lower()
    if pm == "v2":
        out["moe_routed"] = "fp8_prefill_v2"
    elif pm == "v2_bf16":
        out["moe_routed"] = "fp8_prefill_v2_bf16"
    elif pm == "v24":
        out["moe_routed"] = "fp8_prefill_v24"
    elif pm not in ("", "es_dr", "esplit"):
        raise ValueError(f"{PREFILL_MOE_ENV}={pm!r}: expected '', 'es_dr', 'v2', 'v2_bf16' or 'v24'")
    elif os.environ.get(MOE_X8_ENV, "0") == "1":  # plan 72 stage 1 (FLASHNEXT_PD_MOE_X8)
        out["moe_routed"] = "fp8_esplit_pd8"
    gp = os.environ.get(GDN_PREFILL_ENV, "").strip().lower()
    if gp in ("nki_wy", "nki_wy_v2", "nki_wy_fused"):
        out["gdn_prefill"] = gp
    elif gp != "":
        raise ValueError(f"{GDN_PREFILL_ENV}={gp!r}: expected '', 'nki_wy', 'nki_wy_v2' or 'nki_wy_fused'")
    return out
PREFILL_VARLEN = ("off", "window")

# The 8-chip disaggregated decode engine (PD_DECODE_8C, plan 56: attention TP4 x DP8, MoE EP32 over the 32 cores,
# kv_shards 2, MTP k = 2 on the sharded QSA path): the 2-chip decode kernel set (fused HC, fused GDN decode, the sharded
# QSA decode kernels) and plan 50's fused decode MoE layer (moe_routed "fused_decode": router + top-10 + FP8 x8pc
# experts in one NKI kernel between the all-gather and the reduce-scatter; engine/decode_pd.py) in every decode-like
# forward (verify, MTP passes); the bench's context-building prefill and MTP prefill run the same x8pc operands as XLA
# ops (decode_pd.dense_routed; j210: 16 kernel launches in a prefill region failed NCC_INLA001). The experts are held
# once, re-encoded x8pc. qsa_decode_scores "fused_pd" (plan 58, ops/qsa_decode_front_pd.py: K_F + kv all-gather + K_S,
# the "nki" + "radix" selection bit for bit; j216: in-block -0.47 ms per QSA layer at 24 rows x 131k, -0.50 at 262k)
# is served; decode_self_test checks it on the device at kv_shards 2. gdn_decode "g1" (plan 46's G1 decode core,
# engine/decode_pd.py: one state slot per request with the profile's ple_window, the classic in / out layouts dropped by
# g1_drop_classic) is served too; plan 56 job 2 measured the set (PDDecodeProfile).
PD_DECODE_IMPLS = dict(DEFAULT_IMPLS, moe_routed="fused_decode", gdn_decode="g1", hc_mix="nki_fused",
                       qsa_decode_select="radix", qsa_decode_scores="fused_pd", qsa_decode_attn="nki")
# G1 DMA variants compatible with the engine's [HV, k, v] ("hkv") SSM pool layout:
# "g1"    = static weight DMAs;
# "d2h"   = alternating Sync/Scalar HW-DGE weight DMAs & dual-queue SSM write-backs;
# "d2h2"  = d2h + split PD-early / SSM+conv-late DMAs + deferred WO after S_in + single-tile fp32 deferred commit +
#           1-pass bf16 S_in products (when ssm is bf16) + reused VectorE scratch;
# "d2h3a"   = d2h2 + per-head 2-slot ping-pong sbf_h[2] + 3-engine deferred commit (act/vec/pool) + sep SSM/conv + early PB0;
# "d2h3"    = d2h3a + 6x32KB 100% contiguous 2D per-head SSM DMAs;
# "d2h4_dir"= d2h2 + direct in-place BF16 VectorE STT commit (zero sbf, -3.14M cast elems, zero cross-b WAR) + defer ABr;
# "d2h4_nop"= d2h4_dir + move bulk GpSimd ops onto VectorE/ScalarE + early NSt conv write-backs;
# "d2h4"    = d2h4_nop + 1-term BF16 fold outer product (SPLIT=1 when ssm is bf16);
# "d2h4_stw"    = d2h4 + static dge_mode.none for WI & WO + early WO right after deferred commit;
# "d2h5_mb8"    = in-kernel 2x8 micro-batching (one WI & one WO, ~51 KB/part peak SBUF -> zero B=16 spills, 1-bank
#                 PP S_in, direct BF16 STT commit, d2h2 GpSimd + hw2 WI/WO balance; bit-exact to d2h2!);
# "d2h5_mb8_s1" = d2h5_mb8 + SPLIT=1 BF16 fold outer product;
# "d2h5_mb8_pre"     = d2h5_mb8_s1 + prefetch mb+1 PD+SSM+conv right after mb deferred commit;
# "d2h5_mb8_s1_early"= d2h5_mb8_s1 + overlap mb=0 PD+SSM+conv behind WI[0..3] during in_proj;
# "d2h6_mb4"         = 4x4 double-buffered micro-batching (6.1+6.1=12.3 KB/part SB0, mb0 behind WI[0..3], mb+1
#                      prefetched at entry of mb, WO after final commit; bit-exact to d2h2!);
# "d2h6_mb4_s1"      = d2h6_mb4 + SPLIT=1 BF16 fold outer product;
# "d2h7_stw"         = d2h5_mb8_s1 + static dge_mode.none WI/WO + local-heads-first out_proj (hides sendrecv);
# "d2h7_rsqrt"       = d2h7_stw + ScalarE hardware LUT rsqrt + direct (L, D) fold transposes (kills KZ_m/UZ_m);
# "d2h7_pipe"        = d2h7_rsqrt + full 3-stream overlap (m=0 behind st WI, m=1 entry prefetch, WO after in_proj)
#                      + pure in-SBUF b/a broadcast (kills ba_h HBM + ABr stride-0 DMA);
# "d2h7_nopool"      = d2h7_pipe + move remaining bulk ops (PR/PDn/Ob/UH/KHf/MV/ones) off GpSimd -> Vec/Act;
# "d2h8_base"        = V2 features (rsqrt/direct_fold_t/in_sbuf_ba/local_first_out/pipe) on fast hw2 WI ("hkv");
# "d2h8_commit_ovl"  = unified in_proj + deferred-commit interleaved pipeline (hides commit behind in_proj, hw2);
# "d2h8_recur_opt"   = d2h8_commit_ovl + full-B batched conv_recur (BF16 CS transpose, early NSt/PDn, un-serialized U/O);
# "d2h8_wo_st"       = d2h8_recur_opt + hybrid DMA (hw2 WI, idle static st WO launched after in_proj);
# "d2h8_full"        = d2h8_wo_st + no_pool (zero GpSimd);
# "d2h8_hw3"         = d2h8_full + 3-queue (st/sp/aq) WI;
# "d2h9_fast_conv"   = d2h8_commit_ovl + zero-spill mb=8 conv wins (BF16 CS transpose, early NSt/PDn, no_pool);
# "d2h9_mb8_tpipe"   = d2h9_fast_conv + zero-spill mb=8 non-aliasing U/O recurrence pipelining;
# "d2h9_ring8"       = d2h9_fast_conv + ring=8 WI, early CS_mb[0] prefetch, and after_m0_sin WO overlap on hw2;
# "d2h9_full"        = d2h9_ring8 + mb_tpipe (combines every zero-spill 2x8 + hw2 win!).
GDN_G1_VARIANTS = ("g1", "d2h", "d2h2", "d2h3a", "d2h3", "d2h4_dir", "d2h4_nop", "d2h4", "d2h4_stw",
                   "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_pre", "d2h5_mb8_s1_early", "d2h6_mb4", "d2h6_mb4_s1",
                   "d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool",
                   "d2h8_base", "d2h8_commit_ovl", "d2h8_recur_opt", "d2h8_wo_st", "d2h8_full", "d2h8_hw3",
                   "d2h9_fast_conv", "d2h9_mb8_tpipe", "d2h9_ring8", "d2h9_full")
GDN_G1_VARIANT_ENV = "FLASHNEXT_GDN_G1_VARIANT"
# Stream-shard Layer-1 PLE dense ops (`key_proj`, norms, short conv, `ple_conv.L1` state pool) across TP ranks when
# tp divides HC=4 (e.g. TP4: 1 stream/rank -> 4x smaller key_w & conv pool, -45.8 MB HBM/rank, 1 small TP all_gather).
PLE_TP_SHARD_ENV = "FLASHNEXT_PLE_TP_SHARD"

GRANULARITIES = ("op", "mixer", "layer", "block", "block_front", "block_mtp", "block8", "block12", "step")
# "block": cut only at the QSA front | back boundary (and around embed / final head when they hold no layer):
# [embed + L0..L3 front], [L3 back .. L7 front], ..., [L47 back + final head] -> 13 target regions (+ 7 MTP at K=3 =
# 20 regions); the 11 middle regions share one graph.
# "block_mtp": identical 4-layer target blocks as "block", but fuses each MTP pass's QSA front+back (17 regions at K=3).
# "block8": 8-layer target blocks (cut at every 2nd QSA back: L7, L15, L23, L31, L39, L47) + fused MTP passes ->
# 11 regions at K=3 (5 shared 8-layer middle blocks; 7 unique NEFF templates; distinct B03 tags per in-region launch).
# "block12": 12-layer target blocks (cut at L11, L23, L35, L47) + fused MTP passes -> 9 regions at K=3 (3 shared
# 12-layer middle blocks; 7 unique NEFF templates).
# "step": the whole forward in one region (the decode chain at one NEFF per step: plan 56 job 2).
DECODE_PHASES = ("decode", "mtp_decode")  # the forwards EngineConfig.decode_granularity applies to


def block_stride(granularity: str | None) -> int:
    """Target layers per decode block region: 8 for 'block8', 12 for 'block12', else 4."""
    if granularity == "block8":
        return 8
    if granularity == "block12":
        return 12
    return 4
MAX_PREFILL_WAIT_LAG = 16  # well under NRT's 63 queued executions per core (lag + 1 are queued at most)


@dataclass
class EngineConfig:
    """Layout (world = number of SPMD ranks, one process per logical core):
      tp        attention / GDN / embed / lm_head tensor parallel degree; ranks form world // tp contiguous TP groups
                (rank strides 2/8/32 across devices are refused, so groups are contiguous core ranges).
      dp_mode   "split": attention-DP, every TP group serves its own requests (MoE / PLE gather the tokens of all
                groups over the world); "replicate": every TP group computes the same batch.
      ep        MoE expert parallel over the world (world == ep * moe_tp); shared expert split over the world.
      ple_shard PLE n-gram table rows over the world (128 checkpoint shards / world).
    The 4-layer slice (step 3) is tp = ep = world = 8."""
    model_dir: str = DEFAULT_MODEL_DIR
    layers: tuple[int, ...] = (0, 1, 2, 3)
    tp: int = 8                     # attention / GDN tensor parallel (TP group size)
    ep: int = 8                     # MoE expert parallel over the world (ep * moe_tp == world)
    world: int | None = None        # SPMD ranks (default tp)
    dp_mode: str = "replicate"
    mtp_k: int = 0                  # MTP draft tokens per verify step (0 = no speculative decoding)
    load_mtp: bool = True           # load the MTP layer even at k = 0 (same target graphs for every k -> shared cache)
    tp_collective: str = "all_reduce"  # "all_reduce" | "reduce_scatter_all_gather": sequence-parallel HC under split
    #                                    DP, and in the prefill of one TP group (world == tp; program.seq_parallel)
    moe_dispatch: str = "all_gather"  # split DP: "all_gather" (gather tokens, reduce-scatter partials) | "all_to_all"
    # split DP, all-gather dispatch: a group's n MoE rows with n % tp != 0 (PD_DECODE_8C's B10: 30 verify rows, 10 MTP
    # pass-2 rows) are padded to a multiple of tp and sliced (program.Layout.padded: T = dp x 32 = 256), instead of
    # the world gather of every rank's copy (T = world x 30, tp x the collective bytes). Divisible n are unchanged.
    moe_pad_rows: bool = False
    # PLE conv state as a window like G1's (engine/decode_pd.py): the pool keeps Ls + L rows per slot (the state
    # before the previous verify step, then its L conv inputs) and a verify reads rows [acc, acc + Ls) of the request's
    # home slot (acc = Request.g1_acc). With gdn_decode "g1" no state needs candidate slots: slots_per_request 1.
    ple_window: bool = False
    # Stream-shard PLE dense weights & conv pool across TP ranks when tp > 1 divides hc_count (TP4: 1 stream/rank,
    # keeping value_proj replicated; ends ple_post with one intra-chip TP all_gather of [N, hc_local * H]). Automatically
    # falls back to replicated when tp does not divide hc_count (e.g. tp=1 or tp=8). P/D wire format stays unchanged.
    ple_tp_shard: bool = False
    # With gdn_decode g1: drop the classic in / out projection layouts (qkvzba, out: 1.04 GB per rank at TP4) once the
    # G1 layouts are built; the prefill GDN (the bench's context build, the self-tests: the served P/D decode pool
    # imports its contexts) rebuilds them in-graph from g1_wi / g1_wo (decode_pd.g1_classic_proj, exact).
    g1_drop_classic: bool = False
    # With gdn_decode g1: DMA schedule variant in GDN_G1_VARIANTS ("g1" static weights vs "d2h" dual-queue HW-DGE on
    # Sync+Scalar keeping the same "hkv" SSM layout; FLASHNEXT_GDN_G1_VARIANT overrides in PDDecodeProfile).
    gdn_g1_variant: str = "g1"
    moe_a2a_cf: float = 0.0         # all_to_all capacity: 0 = S rows per destination (exact); cf > 0: min(S, ceil(cf*S*k/world)) (drops tokens: cf=2 dropped real-routing tokens at S=16)
    # Varlen prefill ("window", PD_PREFILL_4C): a prefill step's T rows per DP group are T / prefill_window windows of
    # prefill_window rows, each holding one chunk of one segment (request) or padding (n_valid 0); a segment may fill
    # several consecutive windows. Stateful ops (GDN, QSA front / back, PLE conv) run once per window on its own
    # positions / slot / block table; stateless ops run on the packed rows; the head reads each window's last row.
    # "off": one chunk per group (every other profile).
    prefill_varlen: str = "off"
    prefill_window: int = 512
    # P/D prefill MTP (profile PD_PREFILL_4C_MTP; window mode, mtp_k 0, load_mtp): after every window step the MTP
    # layer runs over the step's rows as its own window step ("mtp_prefill": row t = target hidden t + token t + 1,
    # the delta's last row taking the step's sampled y1 on device), writing its sharded KV (qsa_cache.Lmtp, a ring of
    # 4) and drafting d1 for requests whose delta ended. The P/D record then carries the "mtp" layer and drafts [d1]
    # (pd_export.export_record); d2 is the decode engine's (its first verify runs k = 1, or it drafts d2 itself).
    pd_mtp: bool = False
    exec_barrier: bool = False      # NRT per-execution barrier (NEURON_RT_DISABLE_EXECUTION_BARRIER=1 when False)
    granularity: str = "layer"      # "op" | "mixer" | "layer" | "block" (see program.py)
    # Granularity of the decode-like forwards ("decode", "mtp_decode"); None = `granularity` (every forward alike).
    # Prefill-like forwards always use `granularity`: their activations are T rows, so their regions stay small
    # (plus waits every Engine.prefill_sync_every regions), while a decode forward's activations are B rows and its
    # cost is dominated by per-region overhead (launch, NEFF start, no weight prefetch across a NEFF boundary).
    decode_granularity: str | None = None
    # MTP decode step as one device chain (program.build_chain_stages: verify + device-side acceptance + MTP passes,
    # one host read per step; plan 56 job 2), at this granularity: "block" (the block-queued chain) or "step" (one
    # region). None: the host-acceptance step (verify, then MTP pass 1, then passes 2..k, each read by the host).
    decode_chain: str | None = None
    impls: dict = field(default_factory=lambda: dict(DEFAULT_IMPLS))
    prefill_buckets: tuple[int, ...] = (128, 512, 2048)
    decode_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    context_buckets: tuple[int, ...] = (512, 2048, 4096, 8192, 32768)
    # Pool sizes are region input shapes: keep them fixed across runs so the compile cache is reused.
    num_slots: int = 72             # GDN / PLE state slots per layer (slot 0 = scratch for padded rows)
    num_blocks: int = 2048          # QSA paged-KV blocks of 32 tokens per layer and rank (block 0 = NULL)
    pad_token: int = 0
    # QSA cache layout: 1 = every TP rank stores its KV head's whole cache (ops/qsa.py, profiles A / B); 4 = stored
    # once per TP group (ops/qsa_sharded.py, profile X): k/v sequence-sharded over the 4 ranks of each KV head (tp 8),
    # the indexer keys on the same owners; num_blocks is then the LOCAL pool size per rank.
    kv_shards: int = 1
    # Exact on-device sampling in the target head (ops/sampling.py): top_k <= sample_k; 0 = greedy argmax only.
    sample_k: int = 0
    # Prefix-snapshot bank (state.py): entries per rank (= per DP group), each laid out like one GDN/PLE state slot,
    # in separate device tensors that no forward region reads (only the slot<->bank copy regions); 0 = no bank.
    snapshot_bank: int = 0
    # Host-DRAM KV tier (host_kv.py, service/prefix_cache.py "Host tier"): bytes of host memory per rank for spilled
    # prefix KV blocks and GDN/PLE states; a hard cap (one arena allocated at start-up, LRU within it); 0 = off.
    host_kv_bytes: int = 0
    # the tier's arena reservation per rank (0: host_kv_bytes). The arena is address space until written, so a
    # reservation above host_kv_bytes costs nothing by itself: the P/D supervisor's RAM guard (service/host_budget.py)
    # sets the serving cap within it at ready (record op host_cap); host_kv_bytes is the cap until then
    host_kv_reserve_bytes: int = 0
    # host units keep the raw-key ring rows of a block (True) or only k, v and the compressed keys (False, plan 62:
    # a restore starts at a 32-aligned depth, a group boundary, so no restored block's ring is read again; 2.9% more
    # units per byte)
    host_kv_raw: bool = True
    # MADV_HUGEPAGE on the host KV arena reservation before its first write (cuts NUMA-balancing hint faults 512x;
    # FLASHNEXT_HOST_KV_THP=0/1 overrides when set; default False preserves legacy profiles).
    host_kv_thp: bool = False
    # PLE n-gram table: "device" = BF16 checkpoint rows split over the world's device ranks (in-graph gather +
    # world collective); "host" = the FP8 checkpoint's table read from host memory once per step (engine/ple_host.py),
    # the step's rows fed as the region input ple_emb. The checkpoint format decides which one loads (weights.py).
    ple_table: str = "device"
    # GDN conv state pools: "bf16" (profiles A, B, X) or "fp32" (the AgentX contract: GDN conv and recurrent state
    # fp32; the stored values are BF16 activations either way, so the dtype changes storage only).
    gdn_conv_dtype: str = "bf16"
    # GDN SSM state pools: "fp32" (default) or "bf16" (stored BF16 in HBM / HostTier / P/D hand-off, cast to FP32 on
    # kernel entry and back to BF16 on writeback; full recurrence stays FP32 inside every kernel; halves SSM bytes).
    gdn_ssm_dtype: str = "fp32"
    # QSA paged KV cache (`k`, `v`) and compressed indexer keys (`comp`) storage dtypes: "bf16" (default) or "fp8"
    # (Trainium IEEE-style float8_e4m3, stored as torch.float8_e4m3fn with |v| <= 240.0). Independent so KV and
    # indexer keys can be A/B tested separately; raw-key ring stays bf16.
    kv_dtype: str = "bf16"
    comp_dtype: str = "bf16"
    # Static global scale factors for FP8 QSA K / V (1.0 = unscaled, matching SGLang fp8_e4m3; e.g. 2.0 extends
    # Trainium's 240.0 ceiling to 480.0 with zero extra memory or kernel ops).
    kv_k_scale: float = 1.0
    kv_v_scale: float = 1.0
    # Prefill waits lagged by this many regions (Engine.prefill_wait_lag, program.run_region_list `lag`): after
    # launching region k the step waits on region k - lag, so the core's queue never empties at a wait. 0 = wait on
    # the region just launched. At most lag + 1 executions are queued per core (NRT holds at most 63 unsynced).
    prefill_wait_lag: int = 0
    # Sharded QSA cache only: local block 1 of every rank is the SINK, never allocated, the target of every discarded
    # write (non-owner k / v / ring / compressed-key writes, padded rows' block tables); NULL (block 0) is then never
    # written and stays zero (plan 56 / plan 49's hygiene item). False: discarded writes go to NULL (the seed's form).
    kv_sink: bool = False
    # Sharded decode kernels only, opt-in: at ready (after warm-up, before serving: Engine.decode_pool_check), every
    # block of every QSA layer's k / v pools is read once by the decode attention kernel against a host reference, and
    # the rank refuses to serve on any mismatch (qsa_sharded.decode_pool_check). It targets a block / address read
    # fault, which plan 56's j239 ruled out (every block of 18,433- and 24,000-block pools read right while the decode
    # self-test failed on other input patterns), so it is off in the served profiles. FLASHNEXT_PD_POOL_CHECK=0 skips
    # it in the service.
    decode_pool_check: bool = False

    def __post_init__(self):
        assert self.granularity in GRANULARITIES, self.granularity
        assert self.decode_granularity is None or self.decode_granularity in GRANULARITIES, self.decode_granularity
        assert self.decode_chain is None or self.decode_chain in GRANULARITIES, self.decode_chain
        if self.decode_chain is not None:
            assert self.mtp and self.mtp_k >= 1 and self.dp_mode == "split", "the decode chain is the split-DP MTP step"
        if self.world is None:
            self.world = self.tp
        assert self.world % self.tp == 0 and self.world % self.ep == 0, (self.world, self.tp, self.ep)
        assert self.dp_mode in ("replicate", "split"), self.dp_mode
        assert self.ple_table in ("device", "host"), self.ple_table
        assert self.host_kv_reserve_bytes == 0 or self.host_kv_reserve_bytes >= self.host_kv_bytes, \
            (self.host_kv_reserve_bytes, self.host_kv_bytes)
        assert self.gdn_conv_dtype in ("bf16", "fp32"), self.gdn_conv_dtype  # nki_fused2 reads either pool dtype
        assert self.gdn_ssm_dtype in ("fp32", "bf16"), self.gdn_ssm_dtype
        assert self.gdn_g1_variant in GDN_G1_VARIANTS, self.gdn_g1_variant
        assert self.kv_dtype in ("bf16", "fp8"), self.kv_dtype
        assert self.comp_dtype in ("bf16", "fp8"), self.comp_dtype
        assert self.kv_k_scale > 0 and self.kv_v_scale > 0, (self.kv_k_scale, self.kv_v_scale)
        assert 0 <= self.prefill_wait_lag <= MAX_PREFILL_WAIT_LAG, self.prefill_wait_lag
        assert self.prefill_varlen in PREFILL_VARLEN, self.prefill_varlen
        if self.prefill_varlen == "window":
            self._check_window()
        if self.pd_mtp and not (self.prefill_varlen == "window" and self.load_mtp and not self.mtp_k):
            raise ValueError("pd_mtp needs prefill_varlen 'window', load_mtp and mtp_k 0 (it runs the MTP layer as a "
                             "prefill step for the P/D hand-off; no verify step on the prefill engine)")
        self.layers = tuple(self.layers)
        self.prefill_buckets = tuple(sorted(self.prefill_buckets))
        self.decode_buckets = tuple(sorted(self.decode_buckets))
        if self.impls.get("gdn_decode") == "g1":  # plan 46's G1 (engine/decode_pd.py): its window and batch bounds
            Lv, Bm = self.mtp_k + 1, max(self.decode_buckets)
            Bp = Bm if Bm <= 4 else -(-Bm // 4) * 4
            assert self.prefill_varlen == "off", "gdn_decode g1: one prefill chunk per group (no varlen windows)"
            # g1_gdn chunks batches > g1_max_batch(L) into <=128-row / <=128-win launches (B=24 -> 12+12, B=32 -> 16+16)
            m = min(128 // Lv, 128 // (3 + Lv))
            chunk_max = m if m <= 4 else (m // 4) * 4
            Bc = min(Bp, chunk_max)
            assert chunk_max >= 4 and Bc * Lv <= 128 and Bc * (3 + Lv) <= 128 and 4 * Lv <= 32, \
                f"gdn_decode g1: decode bucket {Bm} x L {Lv} exceeds gdn_core_tkg's tiles"
        assert not self.g1_drop_classic or self.impls.get("gdn_decode") == "g1", \
            "g1_drop_classic: with gdn_decode g1 (the classic GDN decode reads qkvzba / out)"
        assert not self.ple_window or self.impls.get("gdn_decode") == "g1", \
            "ple_window: with gdn_decode g1 (one state slot per request; the classic GDN decode needs candidates)"
        self.context_buckets = tuple(sorted(self.context_buckets))
        for c in self.context_buckets:
            assert c % 32 == 0, c
        if self.kv_shards > 1:
            self._check_sharded()
        else:
            for k in ("qsa_decode_select", "qsa_decode_scores"):
                if self.impls.get(k, DEFAULT_IMPLS[k]) != DEFAULT_IMPLS[k]:
                    raise ValueError(f"{k}={self.impls[k]!r} needs kv_shards > 1: it picks the sharded decode front's "
                                     "kernels; the unsharded decode reads qsa_select / qsa_scores")
            for k in ("qsa_front", "qsa_back"):
                if self.impls.get(k) == "chunk":
                    raise ValueError(f"{k} 'chunk' (plan 70): the varlen window prefill at kv_shards 2")
        # sampled MTP verify needs one uniform per verify row (Engine._decode_inputs takes per-row sampling tuples):
        # with one uniform repeated over the k + 1 rows the rows' samples are correlated and acceptance is biased.
        # Allowed only where the caller supplies per-row uniforms (the sharded decode engine, PD_DECODE_8C).
        assert not (self.sample_k and self.mtp_k) or self.kv_shards == 2, \
            "sample_k > 0 with mtp_k > 0 needs per-row uniforms (kv_shards 2: PD_DECODE_8C only)"
        assert not self.kv_sink or self.kv_shards > 1, "kv_sink needs the sharded QSA cache (kv_shards > 1)"
        assert not self.moe_pad_rows or self.moe_dispatch == "all_gather", "moe_pad_rows: all-gather dispatch only"

    def _check_window(self):
        """prefill_varlen "window": split DP with sequence-parallel collectives, every rank's sequence-parallel slice
        one window (T == tp * prefill_window: the MoE's world gather is then window-major, so `moe_live` masks pad
        windows), the sharded QSA cache, no MTP verify (mtp_k 0; pd_mtp runs the MTP layer as a window step)."""
        Tw = self.prefill_window
        if not (self.dp_mode == "split" and self.world > self.tp
                and self.tp_collective == "reduce_scatter_all_gather"):
            raise ValueError("prefill_varlen 'window' needs dp_mode 'split' over several TP groups and tp_collective "
                             "'reduce_scatter_all_gather'")
        if self.kv_shards < 2 or self.mtp_k or self.moe_dispatch != "all_gather" or self.moe_a2a_cf != 0:
            raise ValueError("prefill_varlen 'window' needs kv_shards > 1, mtp_k 0 and the no-drop MoE: moe_dispatch "
                             "'all_gather' (all-gather dispatch, reduce-scatter combine) with moe_a2a_cf 0")
        for t in self.prefill_buckets:
            if t != self.tp * Tw:
                raise ValueError(f"prefill bucket {t}: window mode needs T = tp x prefill_window = {self.tp * Tw}")
        if Tw % 128:
            raise ValueError(f"prefill_window {Tw}: the masked back takes 128-row tiles")

    def _check_sharded(self):
        """kv_shards > 1 (ops/qsa_sharded.py): rank r holds KV head r // kv_shards as shard r % kv_shards, so the two
        KV heads need tp == 2 kv_shards: kv_shards 4 at tp 8 (profile X, AGENTX_2CHIP) or 2 at tp 4 (PD_PREFILL_4C,
        PD_DECODE_8C); MTP only at kv_shards 2 (PD_DECODE_8C: the MTP layer's QSA pool is the 13th sharded
        pool, its decode rows go through the same sharded front / back), never at kv_shards 4 (qsa.md "Sharded QSA
        cache")."""
        if self.kv_shards not in (2, 4) or self.tp != 2 * self.kv_shards:
            raise ValueError(f"kv_shards={self.kv_shards} at tp={self.tp}: the sharded QSA cache splits each of the "
                             "2 KV heads over kv_shards ranks, so it needs kv_shards=4 at tp=8 or kv_shards=2 at tp=4")
        if self.mtp_k and self.kv_shards != 2:
            raise ValueError("mtp_k > 0 with the sharded QSA cache needs kv_shards 2 (PD_DECODE_8C); kv_shards 4 has no "
                             "sharded MTP QSA pool (qsa.md)")
        for c in self.context_buckets:
            if c % (32 * self.kv_shards):
                raise ValueError(f"context bucket {c}: kv_shards={self.kv_shards} needs a multiple of "
                                 f"{32 * self.kv_shards} tokens (one block per shard)")
        for t in self.prefill_buckets:
            if t % 128:
                raise ValueError(f"prefill bucket {t}: the sharded masked-attention kernel takes 128-row tiles")
        imp = self.impls
        if imp.get("qsa_front", "window") not in ("window", "kv_once", "chunk", "chunk_v2", "chunk_v27"):
            raise ValueError(
                f"qsa_front={imp.get('qsa_front')!r}: 'window', 'kv_once', 'chunk', 'chunk_v2' or 'chunk_v27'"
            )
        # plan 70's chunk front / back (ops/qsa_chunk_pd.py; opt-in, not in DEFAULT_IMPLS: "window" when absent): the
        # step's varlen windows as ONE chunk front (its k / v written once, K_SW / K_A' / K_B2 / K_C2 over the chunk)
        # and ONE union back (one kernel set over the windows; the split buckets: 2 regions)
        if imp.get("qsa_back", "window") not in ("window", "chunk", "chunk_v2", "chunk_v27"):
            raise ValueError(f"qsa_back={imp.get('qsa_back')!r}: 'window', 'chunk', 'chunk_v2' or 'chunk_v27'")
        chunk = [k for k in ("qsa_front", "qsa_back") if imp.get(k) == "chunk"]
        if chunk and (self.kv_shards != 2 or self.prefill_varlen != "window"):
            raise ValueError(f"{'/'.join(chunk)} 'chunk' (plan 70): the varlen window prefill at kv_shards 2")
        v2_keys = [k for k in ("qsa_front", "qsa_back", "qsa_prefill_attn")
                   if imp.get(k) in ("chunk_v2", "union_v2")]
        if v2_keys:
            if self.kv_shards != 2 or self.prefill_varlen != "window":
                raise ValueError("QSA prefill V2 ('chunk_v2'/'union_v2') requires varlen window prefill at kv_shards=2")
            if not (imp.get("qsa_front") == "chunk_v2" and imp.get("qsa_back") == "chunk_v2"
                    and imp.get("qsa_prefill_attn") == "union_v2"):
                raise ValueError("QSA prefill V2 requires qsa_front='chunk_v2', qsa_back='chunk_v2', "
                                 "qsa_prefill_attn='union_v2' together (compact sel_gid hand-off)")
            if self.context_buckets and max(self.context_buckets) > 262144:
                raise ValueError(f"QSA prefill V2 supports context buckets <= 262144, got {max(self.context_buckets)}")
        v27_keys = [k for k in ("qsa_front", "qsa_back", "qsa_prefill_attn")
                    if imp.get(k) in ("chunk_v27", "union_v27")]
        if v27_keys:
            if self.kv_shards != 2 or self.prefill_varlen != "window":
                raise ValueError("QSA prefill V2.7 ('chunk_v27'/'union_v27') requires varlen window prefill at kv_shards=2")
            if not (imp.get("qsa_front") == "chunk_v27" and imp.get("qsa_back") == "chunk_v27"
                    and imp.get("qsa_prefill_attn") == "union_v27"):
                raise ValueError("QSA prefill V2.7 requires qsa_front='chunk_v27', qsa_back='chunk_v27', "
                                 "qsa_prefill_attn='union_v27' together (compact sel_gid hand-off)")
            if self.context_buckets and max(self.context_buckets) > 262144:
                raise ValueError(f"QSA prefill V2.7 supports context buckets <= 262144, got {max(self.context_buckets)}")
        if imp.get("qsa_front") == "chunk" and (imp.get("qsa_select") not in ("nki", "nki_pf")
                                                or imp.get("qsa_scores", "torch") != "torch"):
            raise ValueError("qsa_front 'chunk' (plan 70): qsa_select 'nki' / 'nki_pf' and qsa_scores 'torch' (the "
                             "fused front its K_SW / K_B2 / K_C2 replace)")
        if imp.get("qsa_back") == "chunk" and imp.get("qsa_prefill_attn") != "union_pd":
            raise ValueError("qsa_back 'chunk' (plan 70): qsa_prefill_attn 'union_pd' (one union kernel set over the "
                             "step's windows)")
        if imp.get("qsa_select") not in ("nki", "nki_pf", "torch"):  # nki_pf: K_A' (ops/qsa_sharded SELECT_LOCAL)
            raise ValueError(f"qsa_select={imp.get('qsa_select')!r} with kv_shards > 1: the unsharded kernels need a "
                             "whole KV head's cache per rank, but each rank holds 1/4 of it; use 'nki', 'nki_pf' or "
                             "'torch'")
        if imp.get("qsa_select") in ("nki", "nki_pf"):
            for c in self.context_buckets:  # sparse buckets (> 512 groups): the fused front's kernels
                nl = c // (4 * self.kv_shards)
                if c // 4 > 512 and (nl % 16 or (nl // 16) & (nl // 16 - 1)):
                    raise ValueError(f"context bucket {c}: the sharded prefill front's kernels (K_A / K_A', group "
                                     f"bias) take NL / 16 a power of two local groups, got NL {nl} at kv_shards "
                                     f"{self.kv_shards}: use a power-of-two bucket")
        if imp.get("qsa_prefill_attn") not in ("auto", "torch", "union_pd", "union_v2", "union_v27"):
            raise ValueError(f"qsa_prefill_attn={imp.get('qsa_prefill_attn')!r} with kv_shards > 1: the unsharded "
                             "prefill backs need a whole KV head's cache per rank, but each rank holds 1/4 of it; "
                             "use 'auto' (sharded NKI masked kernel), 'torch' (its reference), 'union_pd' (plan 45's "
                             "union back, kv_shards 2), 'union_v2' (V2 union back), or 'union_v27' (V2.7 hybrid back)")
        if imp.get("qsa_prefill_attn") == "union_pd" and self.kv_shards != 2:
            raise ValueError("qsa_prefill_attn='union_pd' (plan 45's union back) is built for kv_shards 2")
        if imp.get("qsa_decode_attn") not in ("torch_sparse", "nki"):
            raise ValueError(f"qsa_decode_attn={imp.get('qsa_decode_attn')!r} with kv_shards > 1: the sharded decode "
                             "back takes 'torch_sparse' (gathered selected slots) or 'nki' (the attention kernel)")
        sel, sc = imp.get("qsa_decode_select"), imp.get("qsa_decode_scores")
        if sel not in ("nki", "torch", "radix"):
            raise ValueError(f"qsa_decode_select={sel!r}: the sharded decode front takes 'nki', 'torch' or 'radix'")
        if sc not in ("torch", "torch_bf16", "nki", "fused_pd"):
            raise ValueError(f"qsa_decode_scores={sc!r}: the sharded decode front takes 'torch', 'torch_bf16', 'nki' "
                             "or 'fused_pd'")
        L = self.mtp_k + 1  # rows per request of a verify step (the decode front's rows: B * L)
        if sel == "radix" and self.mtp_k == 0 and any(b != 1 and (b & (b - 1) or b > 64) for b in self.decode_buckets):
            raise ValueError(f"qsa_decode_select='radix' with decode buckets {self.decode_buckets}: the radix select "
                             "kernel takes <= 64 rows and the NKI counting kernel 2^k rows per launch (1 or 2 .. 64)")
        if sel == "radix" and self.mtp_k and sc != "fused_pd" and any(b * L > 64 for b in self.decode_buckets):
            raise ValueError(f"qsa_decode_select='radix' with MTP k={self.mtp_k}, decode buckets {self.decode_buckets}: "
                             "a verify step's B x (k + 1) rows must be <= 64 (radix select, scores and attention "
                             "kernels); the counting kernel's launches pad their rows to a power of two")
        if sc == "nki" and sel != "radix":
            raise ValueError(f"qsa_decode_scores='nki' needs qsa_decode_select='radix' (got {sel!r}): the masked "
                             "values feed the int32 radix top-k, which every decode bucket takes")
        if sc == "fused_pd":
            self._check_front_pd(sel, imp.get("qsa_decode_attn"))

    def _check_front_pd(self, sel, attn):
        """qsa_decode_scores "fused_pd" (plan 58, ops/qsa_decode_front_pd.py): kv_shards 2, the radix / NKI attention
        decode set it replaces bit for bit, front rows (verify / MTP pass 1: bucket x (k + 1), sequence-major; MTP pass
        2..k and plain decode: bucket) in its row table, sparse context buckets with C / 128 a power of 2."""
        from ..ops.qsa_decode_front_pd import ROWS_BY_L, ROWS_L1

        if self.kv_shards != 2 or sel != "radix" or attn != "nki":
            raise ValueError("qsa_decode_scores='fused_pd' needs kv_shards 2, qsa_decode_select 'radix' and "
                             f"qsa_decode_attn 'nki' (got {self.kv_shards}, {sel!r}, {attn!r})")
        L = self.mtp_k + 1
        if L not in ROWS_BY_L:
            raise ValueError(f"qsa_decode_scores='fused_pd' takes L in {sorted(ROWS_BY_L)} rows per request "
                             f"(mtp_k in {[x - 1 for x in sorted(ROWS_BY_L)]}), got {L}")
        verify = {b * L for b in self.decode_buckets} - set(ROWS_BY_L[L])
        pass2 = {b for b in self.decode_buckets if self.mtp_k} - set(ROWS_L1)
        bad = sorted(verify | pass2)
        if bad:
            raise ValueError(f"qsa_decode_scores='fused_pd': front rows {bad} (decode buckets {self.decode_buckets}, "
                             f"L {L}) are not in its row table (L {L}: {ROWS_BY_L[L]}, L 1: {ROWS_L1})")
        for c in self.context_buckets:
            if c // 4 > 512 and ((c // 128) & (c // 128 - 1) or c % 8192):
                raise ValueError(f"qsa_decode_scores='fused_pd': context bucket {c} needs C / 128 a power of 2 and "
                                 "C / 64 a multiple of 128")

    @property
    def sharded_decode_kernels(self) -> bool:
        """Whether the sharded QSA decode runs any of its NKI kernels (the engine self-tests them at start)."""
        imp = self.impls
        return self.kv_shards > 1 and (imp.get("qsa_decode_select") == "radix"
                                       or imp.get("qsa_decode_scores") in ("nki", "fused_pd")
                                       or imp.get("qsa_decode_attn") == "nki")

    def granularity_for(self, phase: str) -> str:
        """Region granularity of a forward of `phase` ("prefill", "decode", "mtp_prefill", "mtp_decode")."""
        if phase == "decode_chain" and self.decode_chain is not None:
            return self.decode_chain
        if phase in DECODE_PHASES + ("decode_chain",) and self.decode_granularity is not None:
            return self.decode_granularity
        return self.granularity

    @property
    def dp(self) -> int:
        return self.world // self.tp

    @property
    def slots_per_request(self) -> int:
        """State slots a request holds: k + 1 MTP candidate slots (the verify writes the state after each of its
        rows), or 1 with every state windowed (ple_window with G1: a verify folds its committed count at entry)."""
        return 1 if self.ple_window else self.mtp_k + 1

    @property
    def mtp(self) -> bool:
        return self.mtp_k > 0

    @property
    def mtp_pool(self) -> bool:
        """The MTP layer runs (and has its QSA pool): speculative decoding, or the P/D prefill's MTP step."""
        return self.mtp_k > 0 or self.pd_mtp

    def layout(self) -> dict:
        return dict(world=self.world, tp=self.tp, dp=self.dp, dp_mode=self.dp_mode, ep=self.ep,
                    moe_dispatch=self.moe_dispatch, tp_collective=self.tp_collective,
                    moe_tp=self.world // self.ep, head="vocab/tp", hc="replicated",
                    ple_table="host" if self.ple_table == "host" else f"rows/{self.world}")

    @property
    def max_pos(self) -> int:
        return max(self.context_buckets)

    def to_dict(self) -> dict:
        return asdict(self)


def pick_bucket(buckets, n: int) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")
