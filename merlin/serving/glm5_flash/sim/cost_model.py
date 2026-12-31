"""Calibrated Trainium2 step cost model for GLM-5.3-Flash (`merlin.sim.StepCostModel`).

Calibrated directly against verified `trn2.48xlarge` (16 chips / 64 LNC2 cores, 2 replicas x
32 ranks, `tp=8 x dp=4`, `ep=32`) campaign measurements:
  - R13 (`990cfa2`, C64 8k1k): 419.45 tok/s/chip @ 19.82 tok/s/user, TPOT 50.44 ms, 16r cap 62.9 ms
  - R14 (`aed9477`, C64 8k1k): 443.65 tok/s/chip @ 21.61 tok/s/user, TPOT 46.28 ms, 8r/16r 41.96/55.43 ms
  - R17 (`23718f7`, C64 8k1k): 452.37 tok/s/chip @ 22.23 tok/s/user, TPOT 44.98 ms, 8r/16r 40.28/52.53 ms
  - R18 (`ce90d05`, C64 8k1k): 456.14 tok/s/chip @ 22.20 tok/s/user, TPOT 45.04 ms, prefill 4096x8k 1650.2 ms
  - R19 MoE what-if (`ALIGNMENT.md`): decode MoE 0.588 ms @ M=32, 0.733 ms @ M=64; 0.8x unlocks C128 @ 633.5
  - AgentX (`j5` / `j12` / `j23` / `j24`): prefill 2048 @ 32k/131k/262k = 760 / 1160 / 1560 ms;
    C1 solo MTP k=3 @ 262k = 34.15 ms (`spec_solo=True`, CP-8 striped DSA arena). These are the
    campaign's i15 anchors: preset `agentx_i15` (prefill regime "agentx").

AgentX UC C32 (`agentx_uc_c32()`, prefill regime "agentx_j7") is fitted to merlin's own check j7
(e16d6fe, the served code of base 629d74a; `rank_r0_00.log` L405-L446 warm pass 1, `long.json` /
`vlong.json` cold TTFTs), a provisional timed-run calibration:
  - prefill: the 12 measured (T, C) step times (`J7_PREFILL_MS`, 4 busy DP groups, chunk ending at
    the bucket top) minus two credits, fitted (calibration 002) to the 2,734 live prefill steps of
    glm5-trn2 j37's rank_r0_00.log (125fe29a; rms 23.9 ms): idle DP groups (108.6 ms at T 2048 with 3
    idle, booked to MoE; calibration 001: 187) and, in every bucket (001: past 262,144 only), the gap
    between the bucket top and the step's real chunk end (1.019 ms per 1024 tokens per 512 rows; 001:
    0.837). KDA is the kernel bench (34 x 1.385 ms at T 2048), MoE / mHC / collectives keep the i15
    rows, DSA is the remainder. `prefill_step_ms_override` replaces rows for what-ifs (a faster
    kernel's measured or targeted step time), or a run's own warm-up table.
  - 16-row MTP k=3 verify: `J7_SPEC16_MS` (or `verify_step_ms_override`: a run's own warm-up rows,
    or its in-run decode_ms_by_ctx + 6.12 ms, which prices the host's collect wait at that context)
    minus the synchronous host gap (7.12 ms, from the pipelined 1M pair) minus a live-row credit
    (7 ms x (1 - live rows / 64)), split by the i15 shares.
  - device KDA "snap" / "restore" ops: 12.9 ms each (`dev_snap_ms`; L432).
Calibration 006 (`agentx_c006`, plan 13; merlin.records calibration-006.json): "head" is that j7 path again, for the
result head 629d74a9 that j74 measured (it is not main's: j74's warm_ms are J7_PREFILL_MS within 0.2%), with j74's
in-run 16-row verify; "pd" is calibration 005's P/D tables with the decode pool's in-run excess fitted to j75; "pd_c" adds
integration C's levers (fuse 2 j64, the expert pass j66).

Supports overriding individual L1 kernel costs from either:
  1. Merlin `KernelRow` JSONL (`kernel_bench.py --export rows.jsonl`), or
  2. Flat `glm5-trn2` / ServingStudioSim bench JSONL (`kernel_bench.py --export-glm5-bench`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, StepCost, StepSummary

NUM_LAYERS = 45
NUM_KDA_LAYERS = 34
NUM_DSA_LAYERS = 11
NUM_DENSE_LAYERS = 3
NUM_MOE_LAYERS = 42

# ── Check j7 (e16d6fe = base 629d74a's served path), rank_r0_00.log warm pass 1, also result.json
# final_state.replicas[0].warm_ms; ranks agree within 0.3%. 4 busy DP groups, chunk ending at the bucket top.
J7_PREFILL_MS: dict[tuple[int, int], float] = {
    (512, 1048576): 2013.0,  # L405
    (512, 524288): 1079.01,  # L406
    (512, 393216): 920.99,  # L407
    (1024, 262144): 1121.11,  # L408
    (512, 262144): 687.08,  # L409
    (2048, 196608): 1590.96,  # L410
    (1024, 196608): 901.12,  # L411
    (512, 196608): 575.83,  # L412
    (2048, 131072): 1184.41,  # L413
    (512, 131072): 470.12,  # L414
    (2048, 65536): 851.86,  # L415
    (2048, 32768): 776.14,  # L416
}
# 16-row MTP k=3 verify, synchronous (not pipelined), 64 live rows: L417-L421
J7_SPEC16_MS: dict[int, float] = {1048576: 80.96, 393216: 69.72, 262144: 61.93, 131072: 58.26, 32768: 57.67}
J7_SPEC16_PIPE_PAIR_1M_MS = 149.68  # L423: two pipelined 16-row iterations at the 1M bucket
J7_PREFIX_OPS_MS = 26.13  # L432: copy 1 page + snap + restore
J7_PREFILL_HOST_GAP_MS = 6.0  # the host share of a measured prefill step (host_gap_prefill_ms of the fit)
# Calibration 003b: the merged code's DSA prefill (pool union + fused front on, #101 / #117, T 512 union_t #130), merlin
# plan 1 rung 3 (j14 on d29b6b7, steps_new.json): warm pass 1 at 4 busy groups, slowest of 32 ranks (the flags-off arm
# matches J7_PREFILL_MS within 0.5% on all six shapes). Prompts are synthetic; real-prompt steps of the fused union end
# at their warm rows (glm5-trn2 j19 / j21), so the rows are taken as they are (calibration 003b's central case)
J14_UNION_PREFILL_MS: dict[tuple[int, int], float] = {
    (512, 1048576): 798.1, (512, 524288): 541.7, (512, 393216): 478.1,
    (2048, 196608): 705.5, (2048, 131072): 650.9, (2048, 65536): 606.7,
}
# Unmeasured union rows, from the DSA remainder (step - the j7 non-DSA terms: 257.1 / 372.0 / 538.1 ms at T 512 / 1024 /
# 2048) scaled by a measured new / off ratio: T 1024 by T 2048's at 196,608 (0.159) and 0.15 at 262,144 (the T 2048
# ratios fall 0.219 / 0.175 / 0.159 over 65k-196k); T 512 below 393,216 by #130's region new / scan ratio times the
# measured step / region ratio at 393k-1M (1.88). 2048x32768 stays a full scan (the union starts at 65,536)
J14_UNION_DERIVED_MS: dict[tuple[int, int], float] = {
    (1024, 262144): 484.4, (1024, 196608): 456.1, (512, 262144): 388.5, (512, 196608): 365.9, (512, 131072): 337.4,
}
# Chunk-end slopes of the union rows (prefill_end_credit_override units): glm5-trn2 j19 / j20 real-prompt steps
UNION_END_CREDIT: dict[tuple[int, int], float] = {
    (2048, 65536): 0.4, (2048, 131072): 0.2, (2048, 196608): 0.1, (1024, 196608): 0.1, (1024, 262144): 0.07,
    (512, 131072): 0.2, (512, 196608): 0.1, (512, 262144): 0.1, (512, 393216): 0.1, (512, 524288): 0.1,
    (512, 1048576): 0.1,
}
# The base's (main, admission memo #84) in-run 16-row verify + 6.12 ms: merlin checks j7 / j9 rebased on glm5-trn2 j40's
# C32 run (calibration 003 base_inrun_decode)
BASE_INRUN_SPEC16_MS: dict[int, float] = {32768: 56.3, 131072: 59.7, 262144: 67.1, 393216: 70.3, 1048576: 82.7}
# Calibration 003c (merlin.records glm-agentx-uc-c32/calibration-003c.json; runs/c32-miss-j31 scripts/costs.json, VER_M +
# PRE_W_x111 + END), the head's operating point (main 51d52440 = j16's b6818f5 serving path): the 16-row verify rows
# fitted to j16's in-run decode_ms_by_ctx, the prefill rows = j16's warm pass 1 x 1.11 (the in-run / warm factor of j31's
# live steps), the union rows' end credits. Preset `agentx_c003c`; with the harness replay's salt "conv" it reproduces
# j16 (calibration-004)
C003C_SPEC16_MS: dict[int, float] = {32768: 52.5, 131072: 62.7, 262144: 64.6, 393216: 68.5, 1048576: 81.7}
C003C_PREFILL_WARM_SCALE = 1.11
C003C_PREFILL_MS: dict[tuple[int, int], float] = {
    (2048, 196608): 757.1, (2048, 131072): 713.4, (2048, 65536): 667.2, (2048, 32768): 709.5, (1024, 262144): 534.7,
    (1024, 196608): 497.2, (512, 1048576): 839.2, (512, 524288): 562.4, (512, 393216): 494.0, (512, 262144): 414.5,
    (512, 196608): 381.5, (512, 131072): 348.5,
}
# calibration 003c's chaos variants: perturbations of two credits far below their fit's error that move the replay's
# trajectory (the corpus run is chaotic), so their spread is the replay's own noise
C003C_VARIANTS: tuple[dict[str, float], ...] = ({}, {"prefill_idle_group_credit_ms": 108.1},
                                                 {"prefill_idle_group_credit_ms": 109.1},
                                                 {"prefill_ctx_end_credit_ms": 1.024})
# glm-agentx-uc-c32 plan 10's ESTIMATED deep 2048-row prefill steps (2048-row chunks past 196,608 on the prefill-only
# replica; in-run at 4 busy groups on calibration 003c's basis), not measured: planner-ppool scripts/ppool_sim.py
# DEEP2048 (2026-12-20). Plan 10's probe replaces them (its measured table, `measured_tables`). Their chunk-end credit
# is the deep union rows' 0.1 (UNION_END_CREDIT at 2048 x 196,608 and 512 x 262,144 .. 1M), not the default 1.019
PLAN10_DEEP2048_MS: dict[str, dict[int, float]] = {
    "central": {262144: 805.0, 393216: 910.0, 524288: 1013.0, 1048576: 1389.0},
    "optimistic": {262144: 787.0, 393216: 859.0, 524288: 926.0, 1048576: 1202.0},
    "pessimistic": {262144: 822.0, 393216: 961.0, 524288: 1100.0, 1048576: 1575.0},
}
PLAN10_DEEP2048_END_CREDIT = 0.1
J7_SPEC_PIPE_HOST_GAP_MS = 1.0  # the host share of a pipelined verify step (host_gap_decode_pipe_ms of the fit)
# the host share of a synchronous verify step: the 1M step's pipelining credit (80.96 - 149.68 / 2 = 6.12) + 1.0
J7_SPEC_SYNC_GAP_MS = J7_SPEC16_MS[1048576] - J7_SPEC16_PIPE_PAIR_1M_MS / 2 + J7_SPEC_PIPE_HOST_GAP_MS
# a pipelined (back-to-back) full-width verify iteration's measured time maps to the verify tables' synchronous basis
# (`verify_step_ms_override`: the step's sync host gap is taken off, the pipelined one added) by + this (6.12 ms)
PIPELINED_TO_SYNC_MS = J7_SPEC_SYNC_GAP_MS - J7_SPEC_PIPE_HOST_GAP_MS
# KDA prefill kernel per layer (kda.md issue 18 item 4, `kda_prefill_tkg2`, one core): T 2048 / 4096 = 1384.5 / 2683.0 us,
# linear in T (512 / 1024 extrapolated): ms = 0.0865 + 0.000634 x T
J7_KDA_PREFILL_LAYER_MS = (0.0865, 0.000634)
# calibration 002: the real-chunk-end credit applies to every bucket (`prefill_ctx_end_from` 0). j37's live
# rank_r0_00.log (125fe29a, 2,734 prefill steps without ops) prices 2048x131072 at 4 busy groups 1,134.7 ms with the
# chunk ending in the bucket's top 15 % and 955.1 ms in its 50-75 % band (-180 ms; 2048x196608: 1,533.4 -> 1,343.5);
# calibration 001 credited only past 262,144 (J7_CTX_END_FROM_001)
J7_CTX_END_FROM_001 = 262144

# ── Calibration 005 (glm-agentx-uc-c32 plan 13's follow-up, 2026-12-20; merlin.records calibration-005.json): the P/D
# pools priced from that day's device tables; calibration 004 (the presets above) stays selectable (`replay --calibration`).
# Plan 11 j53 (9cafeae2, dpool.json sha256 123274f5c7239b4d...): the decode-only replica (AGENTX_UC_C32_D, 90-page arena)
# MTP k=3 verify, rows per DP group x the 131,072-step ladder: medians of 20 back-to-back pipelined iterations at full
# width, ms per iteration (read to read). "slots": each row on its own request slot, the served addressing (calibration
# 005's decode pool); "warm": every row on scratch slot 0, 0.8-3.1 ms faster (the sensitivity). Windows INVALID by j53's
# frozen outside-load line (their medians stand as measured): slots 16x393216, 16x655360, 32x131072; warm 24x131072,
# 24x393216, 32x917504
J53_VERIFY_SLOTS_MS: dict[tuple[int, int], float] = {
    (16, 131072): 53.77, (16, 262144): 55.67, (16, 393216): 59.78, (16, 524288): 60.75,
    (16, 655360): 63.84, (16, 786432): 65.77, (16, 917504): 69.37, (16, 1048576): 71.93,
    (24, 131072): 77.27, (24, 262144): 80.44, (24, 393216): 88.36, (24, 524288): 89.75,
    (24, 655360): 93.11, (24, 786432): 97.34, (24, 917504): 100.97, (24, 1048576): 105.12,
    (32, 131072): 94.4, (32, 262144): 98.49, (32, 393216): 108.82, (32, 524288): 112.23,
    (32, 655360): 115.56, (32, 786432): 120.36, (32, 917504): 132.3, (32, 1048576): 142.99,
}
J53_VERIFY_WARM_MS: dict[tuple[int, int], float] = {
    (16, 131072): 51.95, (16, 262144): 53.5, (16, 393216): 58.45, (16, 524288): 58.4,
    (16, 655360): 61.74, (16, 786432): 64.81, (16, 917504): 67.85, (16, 1048576): 71.04,
    (24, 131072): 74.32, (24, 262144): 77.69, (24, 393216): 87.52, (24, 524288): 87.79,
    (24, 655360): 90.51, (24, 786432): 94.81, (24, 917504): 98.08, (24, 1048576): 103.13,
    (32, 131072): 91.27, (32, 262144): 96.58, (32, 393216): 106.54, (32, 524288): 110.46,
    (32, 655360): 113.65, (32, 786432): 119.28, (32, 917504): 130.32, (32, 1048576): 140.56,
}
J53_VERIFY_MS = {"slots": J53_VERIFY_SLOTS_MS, "warm": J53_VERIFY_WARM_MS}
# Plan 10 j40 (c157a939, pd_prefill_probe.json sha256 416df6c946eba5ce...): the prefill-only replica's deep 2048-row
# steps, warm pass 1 at 4 busy groups. That is calibration 003c's warm basis (j40's 2048 x 32k / 65k / 131k / 196k pass 1
# = 638.8 / 597.2 / 640.5 / 683.5 ms, within 0.7% of j16's warm pass 1 that C003C_PREFILL_MS scales), so the in-run rows
# are these x C003C_PREFILL_WARM_SCALE (802.9 / 917.3 / 1,014.0 / 1,404.1 ms: -0.3..+1.1% from PLAN10_DEEP2048_MS's
# central estimates, which were in-run). Their chunk-end credit stays PLAN10_DEEP2048_END_CREDIT
J40_DEEP2048_PASS1_MS: dict[int, float] = {262144: 723.36, 393216: 826.36, 524288: 913.53, 1048576: 1264.97}


def c005_verify_rows(form: str = "slots", deployment: str = "pd") -> dict[tuple[int, int], float]:
    """Calibration 005's verify rows {(B rows per group, C bucket): ms} on the tables' synchronous basis.

    deployment "pd" (the decode-only pool): j53's `form` medians + PIPELINED_TO_SYNC_MS (6.12), so that a full-width
    pipelined iteration prices at the measured median (table - the sync host gap 7.12 + the pipelined 1.0), with the
    live-row credit below full width as before. This replaces calibration 004's pool level, C003C_SPEC16_MS (j16's
    in-run colocated verify, which sits 2.6-3.7 ms above j53's slots form at 131k-1M and 3.9-5.0 above its warm form,
    as profiler-deep found against j16's own warm steps) plus plan 11's row model. The 32,768 row (the 5-bucket ladder
    of today's decode pool; no j53 shape) continues j53's 131k-262k segment down (unmeasured).
    deployment "colocated" (one replica that also prefills): C003C_SPEC16_MS for 16 rows (j16's fit, unchanged) and, at
    the 131k ladder's buckets, that table's 16-row value (linear between its rows) + j53's measured 24 / 32-row increment
    over 16 rows at the bucket (in place of plan 11's row model)."""
    j53 = J53_VERIFY_MS[form]
    if deployment == "pd":
        rows = {k: ms + PIPELINED_TO_SYNC_MS for k, ms in j53.items()}
        lo, hi = j53[(16, 131072)], j53[(16, 262144)]
        rows[(16, 32768)] = lo - (hi - lo) * (131072 - 32768) / 131072 + PIPELINED_TO_SYNC_MS
        return rows
    if deployment != "colocated":
        raise ValueError(f"deployment {deployment!r}: 'pd' | 'colocated'")
    t16 = sorted(C003C_SPEC16_MS.items())
    rows = {(16, c): ms for c, ms in C003C_SPEC16_MS.items()}
    for (b, c), ms in j53.items():
        if b != 16:
            rows[(b, c)] = _piecewise_linear(t16, c) + ms - j53[(16, c)]
    return rows


# ── Calibration 006 (glm-agentx-uc-c32 plan 13, 2026-12-21; merlin.records calibration-006.json): the campaign's first
# measured E2Es, j74 (the result head 629d74a9, colocated) and j75 (integration B 0c843099, 8P:8D).
# The head 629d74a9 is NOT main's serving path: it sits on base 2a794599 (12-09), before b6818f5b (DSA union + fused
# front served by default, coalescing (4, 32)) that j16 measured and calibrations 003c-005 price as "the head". It
# prefills on check j7's path (j74 service.log warm_ms, both replicas, within 0.2% of J7_PREFILL_MS: 512x1M 2,013 vs
# j16's 756 ms, 2048x131072 1,185 vs 642) and coalesces (3, 8) (rank log: ">= 3 DP groups or a chunk held 8 decode
# iterations"). Its decode rows are j74's in-run decode_ms_by_ctx, iteration-weighted over the two replicas (16 rows
# only, synchronous table basis like C003C_SPEC16_MS: fitted so the replay's in-run matches; `agentx_c006_head`).
J74_INRUN_SPEC16_MS: dict[int, float] = {32768: 46.76, 131072: 52.89, 262144: 62.05, 393216: 65.67, 1048576: 76.12}
HEAD_629D74A9_COALESCE = (3, 8)
# The head's 16-row verify rows: J7_SPEC16_MS + (J74_INRUN_SPEC16_MS - the replay's own in-run with J7_SPEC16_MS),
# worker-p13c6 run hj7_v0 (47.47 / 49.67 / 56.89 / 63.16 / 76.55 at 32k / 131k / 262k / 393k / 1M)
C006_HEAD_SPEC16_MS: dict[int, float] = {32768: 56.96, 131072: 61.48, 262144: 67.09, 393216: 72.23, 1048576: 80.53}
# j75's decode pool in-run (final_state replicas[1].decode_ms_by_rows_ctx, whole run: the iteration as served, with the
# imports' H2D pieces beside it (j63: +2.15 ms per piece-carrying iteration), the host loop (collect wait 4.37 ms mean)
# and partial width)
J75_D_INRUN_MS: dict[tuple[int, int], float] = {
    (16, 131072): 52.86, (16, 262144): 56.96, (16, 393216): 61.88, (16, 524288): 61.45, (16, 655360): 78.02,
    (16, 786432): 70.69, (24, 393216): 97.91, (24, 524288): 93.64, (24, 786432): 100.65,
}
# The decode pool's in-run excess over calibration 005's j53 pricing: J75_D_INRUN_MS - the calibration-006 replay's own
# in-run per shape with no excess (worker-p13c6 run B6b_v0: 49.76 / 52.84 / 58.29 / 58.99 / 64.53 at 16 x 131k / 262k /
# 393k / 524k / 786k, 96.95 at 24 x 786k). Shapes with few iterations take a neighbour's: 16 x 655k between 524k and
# 786k (j75 7 iterations, 78.02), 16 rows past 786k as 786k, every 24 / 32-row shape as 24 x 786k (j75's 24-row
# iterations are 90% at 786k; 24 x 393k reads +9.6 on ~20 iterations). Added to every P/D rung's decode rows, the
# levers' deltas (fuse 2, the expert pass) subtracted after it: the excess is the iteration's surroundings, not its kernels
C006_D_EXCESS_16_MS: dict[int, float] = {131072: 3.10, 262144: 4.12, 393216: 3.59, 524288: 2.46, 786432: 6.16}
C006_D_EXCESS_24_MS = 3.70


# Integration C's decode-pool levers, ms saved per verify iteration (the frozen C prediction's inputs, plan 24 00:24Z;
# worker-p21 tools/sim_ic_p15.py sha256 f1a7e94f..., pass_j66.json sha256 c3642edd...): fuse 2 (plan 9 step 3, j64;
# 16 / 24 rows from 262,144, linear in C between its buckets, flat past 1M; 0 below 262,144: Pl 4096 stays unfused) and
# the expert pass with its routing kernel (plan 21 step 3, j66; linear in C between 131k / 786k / 1M, flat outside).
# j68 measured the two together on C's served decode profile within 4% of their sum (24 rows: 8.76 / 23.97 / 30.15 at
# 131k / 786k / 1M vs 8.38 / 24.81 / 30.75)
J64_FUSE2_SAVED_MS: dict[int, dict[int, float]] = {16: {262144: 3.52, 393216: 6.63, 786432: 8.64, 1048576: 13.26},
                                                    24: {262144: 6.49, 393216: 11.27, 786432: 15.42, 1048576: 21.30}}
J66_PASS_SAVED_MS: dict[int, dict[int, float]] = {16: {131072: -1.23, 786432: -0.76, 1048576: -1.24},
                                                   24: {131072: 8.38, 786432: 9.39, 1048576: 9.45},
                                                   32: {131072: 7.93, 786432: 7.70, 1048576: 7.25}}
# plan 35's D2 re-pricing (planner-export, 12-22): plan 21 step 4's numerically correct pass, j88's measured deltas
# (served routed-row kernels minus pass, slots chain, 2 VALID rounds; the lead's message 01:07Z): linear in C between
# 131k and 786k, the 786k value held above it (no bucket lies below 131k)
J88_PASS_SAVED_MS: dict[int, dict[int, float]] = {16: {131072: -1.915, 786432: -1.075},
                                                   24: {131072: 7.845, 786432: 7.78}}
D_LEVERS = {"fuse2": (J64_FUSE2_SAVED_MS, 262144), "pass": (J66_PASS_SAVED_MS, 0), "pass_j88": (J88_PASS_SAVED_MS, 0)}


def _lever_ms(table: dict[int, float], c: int, start: int) -> float:
    if c < start:
        return 0.0
    pts = sorted(table.items())
    return _piecewise_linear(pts, min(max(c, pts[0][0]), pts[-1][0]))


def c006_verify_rows(form: str = "slots", levers: tuple = ()) -> dict[tuple[int, int], float]:
    """Calibration 006's decode-pool verify rows: `c005_verify_rows(form, "pd")` + the in-run excess fitted to j75
    (C006_D_EXCESS_16_MS linear in C between its buckets, flat outside; C006_D_EXCESS_24_MS for 24 / 32 rows), less
    the named levers' measured savings (`D_LEVERS`: integration C runs ("fuse2", "pass"))."""
    pts = sorted(C006_D_EXCESS_16_MS.items())
    lo, hi = pts[0][0], pts[-1][0]
    out = {}
    for (b, c), ms in c005_verify_rows(form, "pd").items():
        ms += _piecewise_linear(pts, min(max(c, lo), hi)) if b == 16 else C006_D_EXCESS_24_MS
        for name in levers:
            table, start = D_LEVERS[name]
            if b in table:
                ms -= _lever_ms(table[b], c, start)
        out[(b, c)] = ms
    return out


def _agentx_row_factor(chunk_t: int) -> float:
    """The i15 regime's row-bucket factor: small (512) and long (1024) buckets scale sublinearly."""
    if chunk_t <= 512:
        return 0.44
    if chunk_t <= 1024:
        return 0.68
    if chunk_t <= 2048:
        return 1.0
    if chunk_t <= 4096:
        return 1.72
    return 3.10 * (chunk_t / 8192.0)  # 8192 chunk (plan 41): ~1.80x of 4096 = ~3.10x of 2048 (fixed launches once)


def _agentx_moe_mhc_coll_ms(chunk_t: int) -> tuple[float, float, float]:
    """The i15 regime's prefill MoE / mHC / collective times (ms, unscaled) at 4 busy groups:
    340.0 / 231.2 / 149.6, 55.0 / 38.5 / 30.25 and 90.0 / 71.28 / 57.24 at T 2048 / 1024 / 512."""
    row_factor = _agentx_row_factor(chunk_t)
    return 340.0 * row_factor, 55.0 * (0.4 + 0.6 * (chunk_t / 2048.0)), 90.0 * (0.35 + 0.65 * row_factor)


def _piecewise_linear(points: list[tuple[int, float]], x: float) -> float:
    """Linear through sorted (x, y) points; beyond either end, the end segment's slope continues."""
    if len(points) == 1:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            break
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _step_rows(value: Any) -> tuple:
    """Normalize step-time rows to a sorted ((T, C, ms), ...) tuple. Accepts a dict {(T, C): ms} or {"TxC": ms},
    an iterable of (T, C, ms), or a string "TxC:ms;TxC:ms" (the CLI form, e.g. "512x393216:650;512x524288:700")."""
    if isinstance(value, str):
        items = []
        for part in value.replace(";", " ").split():
            shape, _, ms = part.partition(":")
            t, _, c = shape.partition("x")
            items.append((int(t), int(c), float(ms)))
    elif isinstance(value, dict):
        items = []
        for shape, ms in value.items():
            t, c = (shape.split("x") if isinstance(shape, str) else shape)
            items.append((int(t), int(c), float(ms)))
    else:
        items = [(int(t), int(c), float(ms)) for t, c, ms in value]
    return tuple(sorted(items))


def _load_bench_entries(rows_or_path: list[KernelRow] | list[dict[str, Any]] | Path | str) -> list[dict[str, Any]]:
    """Read either `KernelRow` JSONL or flat `glm5-trn2` bench JSONL into normalized dicts."""
    if isinstance(rows_or_path, (Path, str)):
        raw_items: list[Any] = []
        with Path(rows_or_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text or text.startswith("#"):
                    continue
                raw_items.append(json.loads(text))
    else:
        raw_items = list(rows_or_path)

    out: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, KernelRow):
            if item.error or item.device_ms <= 0:
                continue
            out.append(
                {
                    "kind": item.kind,
                    "impl": item.impl,
                    "device_ms": float(item.device_ms),
                    "args": dict(item.args),
                    "skew": item.skew,
                }
            )
            continue
        if not isinstance(item, dict) or item.get("error"):
            continue
        ms = item.get("device_ms")
        if ms is None or float(ms) <= 0:
            continue
        if isinstance(item.get("args"), dict):
            args = dict(item["args"])
        else:
            args = {}
            if item.get("tokens") is not None:
                args["num_tokens"] = int(item["tokens"])
            if item.get("batch") is not None:
                args["batch_size"] = int(item["batch"])
            if item.get("context") is not None:
                args["context_len"] = int(item["context"])
            if item.get("tp") is not None:
                args["tp"] = int(item["tp"])
            if item.get("ep") is not None:
                args["ep"] = int(item["ep"])
        out.append(
            {
                "kind": str(item.get("kind", "")),
                "impl": str(item.get("impl", "")),
                "device_ms": float(ms),
                "args": args,
                "skew": str(item.get("skew", "uniform")),
            }
        )
    return out


@dataclass(frozen=True)
class Glm5CostConfig:
    """Physical cost parameters for GLM-5.3-Flash on Trainium2 (`trn2.48xlarge` or `trn2.3xlarge`)."""

    name: str = "glm53-r18-8k1k"
    chips: int = 16
    replicas: int = 2
    dp: int = 4
    tp: int = 8
    arena_cp: int = 1  # 1: replicated (8k1k); 8: CP-striped arena (AgentX)

    # ── Prefill regime ("r18_8k1k" vs "agentx_i15") ──────────────────────────
    # R18 8k1k (ce90d05): 4096x8192 = 1650.2 ms (R14 = 1690.9 ms), 2048x8192 = 1027 ms (R10 = 1052 ms).
    # AgentX i15 (plan-15 NKI prefill mHC + plan-30 BF16 MoE RS + CP-8 arena):
    #   2048x32k = 760 ms (j23), 2048x131k = 1160 ms (j24), 2048x262k = 1560 ms (j24).
    prefill_regime: str = "r18_8k1k"  # "r18_8k1k" | "agentx" (i15) | "agentx_j7"
    prefill_moe_scale: float = 1.0  # R18 vs R14: 0.93 -> 1.0 (R14 sets 1.075)
    prefill_kda_scale: float = 1.0
    prefill_dsa_scale: float = 1.0
    prefill_mhc_scale: float = 1.0
    prefill_coll_scale: float = 1.0

    # ── "agentx_j7" regime (check j7; module docstring) ──────────────────────
    # ((T, C, ms), ...): replaces or adds step-table rows (4 busy groups, chunk ending at the bucket top), e.g. a
    # kernel's targeted 512x393216 step; with_overrides takes "TxC:ms;TxC:ms" or a dict {(T, C): ms}
    prefill_step_ms_override: tuple = ()
    # calibration 002, fitted jointly with the chunk-end credit on j37's live prefill steps (rank_r0_00.log, T 512 /
    # 1024 / 2048, 2,734 steps, rms 23.9 ms): 3 idle DP groups save 108.6 ms at T 2048 (x T / 2048, linear in idle
    # groups). Calibration 001's 187 ms came from j7's 7 cold G=1 TTFTs, which confound it with the chunk-end credit
    prefill_idle_group_credit_ms: float = 108.6
    # per 1024 tokens of (bucket - the step's furthest chunk end), per 512 rows, every bucket (same fit; 001: 0.837
    # past 262,144 only)
    prefill_ctx_end_credit_ms: float = 1.019
    prefill_ctx_end_from: int = 0  # the credit applies to buckets past this (calibration 001: J7_CTX_END_FROM_001)
    # ((T, C, ms), ...): the chunk-end credit of these rows instead of prefill_ctx_end_credit_ms (same units); with_overrides
    # takes "TxC:ms;TxC:ms". A pool-union DSA prefill row (plan 5) attends to the selected pools' union, which barely
    # shrinks below the bucket top: real-prompt steps (glm5-trn2 j19 / j20 steps_g*.jsonl) fall 0.19-0.20 per unit
    # over 2048x131072, 0.09-0.10 over 2048x196608, 0.07 over 1024x262144, against the full scan's 1.019 here
    prefill_end_credit_override: tuple = ()
    # ((rows, C, ms), ...): replaces J7_SPEC16_MS rows, a run's own synchronous 16-row verify table (its warm pass 1
    # "spec 16xC" lines); with_overrides takes "16xC:ms;16xC:ms". 125fe29a-era runs measure 96.8-101.1 ms at 16x1048576
    # against j7's 80.96. Rows with B != 16 (glm-agentx-uc-c32 plan 13: the decode pool's 24 / 32-row buckets, e.g. a
    # measured table, `measured_tables`) are the B-row verify's own table on the same basis, priced like the 16-row one
    verify_step_ms_override: tuple = ()
    # 16-row verify: 7.0 ms x (1 - live rows / (16 x dp)) (j7 replica 0 served decode_ms_by_rows_ctx, ~5 live rows)
    verify_live_row_credit_ms: float = 7.0
    host_gap_spec_sync_ms: float = 7.12  # a synchronous 16-row verify step's host time (J7_SPEC_SYNC_GAP_MS)
    # device KDA "snap" / "restore" op ((J7_PREFIX_OPS_MS 26.13 - one 0.35 ms page copy) / 2); 0 = not priced
    dev_snap_ms: float = 0.0

    # ── Decode / verify per-layer baselines (R18 ce90d05 @ ctx=8192) ─────────
    # R18 region probe (rank 0, ctx 8192): 8 rows/grp (M=32) = 40.28 ms, 16 rows/grp (M=64) = 52.53 ms.
    #   42 MoE layers: 0.588 ms @ M=32 (24.70 ms), 0.733 ms @ M=64 (30.79 ms)  [ALIGNMENT.md L390]
    #   11 DSA layers: 0.490 ms @ B=8  (5.39 ms),  0.650 ms @ B=16 (7.15 ms)   [R14 NKI front x0.6]
    #   34 KDA layers: 0.145 ms @ B=8  (4.93 ms),  0.215 ms @ B=16 (7.31 ms)   [R17 fused KDA]
    #   45 mHC pairs:  0.042 ms @ B=8  (1.89 ms),  0.058 ms @ B=16 (2.61 ms)   [R17/R19 fused20]
    #   3 dense + head/embed + 48*0.05 gaps: 3.37 ms @ B=8, 4.67 ms @ B=16
    #   Total: 40.28 ms @ B=8, 52.53 ms @ B=16.
    decode_moe_m32_ms: float = 0.588
    decode_moe_m64_ms: float = 0.733
    decode_moe_m128_ms: float = 1.080
    decode_moe_solo_ms: float = 0.250  # C1 solo (4 real rows across 32 ranks -> ~1 active expert/rank)
    decode_moe_scale: float = 1.0  # R19 what-if: 0.8 unlocks C128 (<49 ms cap)
    decode_dsa_b8_8k_ms: float = 0.490
    decode_dsa_b16_8k_ms: float = 0.650
    decode_dsa_b32_8k_ms: float = 0.960
    decode_dsa_solo_8k_ms: float = 0.380
    decode_dsa_scale: float = 1.0  # R13 vs R14/R18: 1.667
    decode_kda_b8_ms: float = 0.145
    decode_kda_b16_ms: float = 0.215
    decode_kda_b32_ms: float = 0.340
    decode_kda_solo_ms: float = 0.170  # quad-KDA chain on 4 solo verify rows
    decode_kda_scale: float = 1.0  # R14 vs R17/R18: 1.111
    decode_mhc_b8_ms: float = 0.042
    decode_mhc_b16_ms: float = 0.058
    decode_mhc_b32_ms: float = 0.088
    decode_mhc_scale: float = 1.0  # R14 vs R17/R18: 1.111
    decode_other_b8_ms: float = 3.37  # 3 dense FFN + embed/head + 48 x 0.05 ms region gaps
    decode_other_b16_ms: float = 4.67
    decode_other_b32_ms: float = 6.40

    # ── MTP speculative verify overhead (1 MTP layer + draft passes) ─────────
    mtp_draft_pass_ms: float = 1.90  # per draft pass (B=16 @ 8k); scales mildly with rows/ctx
    mtp_solo_draft_ms: float = 1.45  # solo-block draft pass (4 rows / 1 row)

    # ── Host launch gap & host-DRAM prefix tier DMA ──────────────────────────
    pipelined: bool = False  # R18 official ran synchronous (~4.4 ms gap); i15 DECODE_PIPELINE=1 cuts to ~1.0 ms
    host_gap_decode_sync_ms: float = 4.40  # ALIGNMENT.md R3/R18: in-service TPOT - device step = ~4.4 ms
    host_gap_decode_pipe_ms: float = 1.00  # settings.py L283 (j161): ~1 ms idle cut by pipelining
    host_gap_prefill_ms: float = 6.00
    host_kv_fill_ms_per_page: float = 0.90  # prefix_cache.py L86 (j6): ~3.8 GB/s fill, 3.35 MB/rank/logical page
    host_kv_spill_ms_per_page: float = 1.10  # ~3.0 GB/s spill
    host_kv_snap_ms: float = 5.00  # 18.4 MB KDA snapshot DMA per rank
    d2d_copy_ms_per_page: float = 0.35  # device-to-device arena page copy
    # issue 19 xmove (sim-only): a cross-group prefix migration through per-rank host shm = a spill + a fill per
    # logical page (1.10 + 0.90) and a snapshot out + in (2 x 5.00)
    xmove_ms_per_page: float = 2.00
    xmove_snap_ms: float = 10.00

    # ── Issue 19 option A: a wider-TP layout (tp > 8, e.g. TP16 x DP2) ───────
    # Each per-rank shape equals the TP8 one at tp / 8 x the rows per group (TP16: 4096-row prefill chunks, 32 verify
    # rows per group), so a step is priced as the TP8 step of the same per-rank shape (rows / (tp / 8), dp x tp / 8)
    # times the measured whole-step ratio (j41 step-1 probe, rank-0 warm medians on 32 cores, TP16 / TP8):
    #   prefill 4096 vs 2048 rows: 1.094 @ 65k, 1.119 @ 131k; verify 32 vs 16 rows: 1.111 @ 32k, 1.154 @ 131k, 1.105 @ 393k
    # interpolated in log2(context) and held flat past the probed range (wide_tp_extrapolate: continue the last
    # segment's slope instead); wide_tp_ratio_scale scales every ratio (sensitivity). Host-tier / xmove transfers move
    # 8 / tp of the bytes per rank (the CP-tp stripe and the KDA heads are split over tp ranks).
    wide_tp_prefill_ratio: tuple = ((65536, 1.094), (131072, 1.119))
    wide_tp_verify_ratio: tuple = ((32768, 1.111), (131072, 1.154), (393216, 1.105))
    wide_tp_ratio_scale: float = 1.0
    wide_tp_extrapolate: bool = False

    @classmethod
    def r13_8k1k(cls) -> "Glm5CostConfig":
        """Official R13 (`990cfa2`, C64 8k1k: 419.45 tok/s/chip, TPOT 50.44 ms, 16r cap 62.9 ms)."""
        return cls(
            name="glm53-r13-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            decode_dsa_scale=1.0 / 0.60,
            decode_kda_scale=1.0 / 0.90,
            decode_mhc_scale=1.0 / 0.90,
            pipelined=False,
        )

    @classmethod
    def r14_8k1k(cls) -> "Glm5CostConfig":
        """Official R14 (`aed9477`, C64 8k1k: 443.65 tok/s/chip, TPOT 46.28 ms, 8r/16r 41.96/55.43 ms)."""
        return cls(
            name="glm53-r14-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            decode_dsa_scale=1.0,
            decode_kda_scale=1.0 / 0.90,
            decode_mhc_scale=1.0 / 0.90,
            pipelined=False,
        )

    @classmethod
    def r17_8k1k(cls) -> "Glm5CostConfig":
        """Official R17 (`23718f7`, C64 8k1k: 452.37 tok/s/chip, TPOT 44.98 ms, 8r/16r 40.28/52.53 ms)."""
        return cls(
            name="glm53-r17-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            pipelined=False,
        )

    @classmethod
    def r18_8k1k(cls) -> "Glm5CostConfig":
        """Official R18 (`ce90d05`, C64 8k1k: 456.14 tok/s/chip @ 22.20, TPOT 45.04 ms, prefill 1650.2 ms)."""
        return cls(
            name="glm53-r18-8k1k",
            prefill_regime="r18_8k1k",
            pipelined=False,
        )

    @classmethod
    def r18_8k1k_mtp(cls) -> "Glm5CostConfig":
        """Current i15 8k1k service (R18 kernels + pipelined decode + chunk 8192 + MTP k=1/k=3)."""
        return cls(
            name="glm53-i15-8k1k-mtp",
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def agentx_uc_c32(cls) -> "Glm5CostConfig":
        """AgentX uncapped 1M throughput profile (`AGENTX_UC_C32`: CP-8 arena, MTP k=3, host tier, coalesce), priced
        from merlin's check j7 (prefill regime "agentx_j7", module docstring)."""
        return cls(
            name="glm53-agentx-uc-c32-j7",
            chips=16,
            replicas=2,
            dp=4,
            tp=8,
            arena_cp=8,
            prefill_regime="agentx_j7",
            pipelined=True,
            dev_snap_ms=12.9,
        )

    @classmethod
    def agentx_merged(cls) -> "Glm5CostConfig":
        """`agentx_uc_c32()` for the merged code (calibration 003b central case): DSA union / front on with plan 1's
        T 512 union_t (`J14_UNION_PREFILL_MS` + `J14_UNION_DERIVED_MS`, `UNION_END_CREDIT`) and the base's in-run
        verify rows (`BASE_INRUN_SPEC16_MS`). The j7 tables stay as they are underneath."""
        rows = {**J14_UNION_PREFILL_MS, **J14_UNION_DERIVED_MS}
        return replace(
            cls.agentx_uc_c32(),
            name="glm53-agentx-uc-c32-merged",
            prefill_step_ms_override=tuple((t, c, ms) for (t, c), ms in sorted(rows.items())),
            prefill_end_credit_override=tuple((t, c, v) for (t, c), v in sorted(UNION_END_CREDIT.items())),
            verify_step_ms_override=tuple((16, c, ms) for c, ms in sorted(BASE_INRUN_SPEC16_MS.items())),
        )

    @classmethod
    def agentx_c003c(cls, variant: int = 0, deep2048: str | None = None) -> "Glm5CostConfig":
        """`agentx_uc_c32()` at calibration 003c's central costs (`C003C_*`; the head's j16 operating point), its chaos
        variant `variant` (0-3, `C003C_VARIANTS`). deep2048: with plan 10's estimated 2048-row steps past 196,608
        ("central" | "optimistic" | "pessimistic", `PLAN10_DEEP2048_MS`), for its 2048-row chunk ladder."""
        rows, ends = dict(C003C_PREFILL_MS), dict(UNION_END_CREDIT)
        name = "glm53-agentx-uc-c32-c003c"
        if deep2048:
            rows.update({(2048, c): ms for c, ms in PLAN10_DEEP2048_MS[deep2048].items()})
            ends.update({(2048, c): PLAN10_DEEP2048_END_CREDIT for c in PLAN10_DEEP2048_MS[deep2048]})
            name += "-deep2048" + ("" if deep2048 == "central" else f"-{deep2048[:3]}")
        cfg = replace(
            cls.agentx_uc_c32(),
            name=name + (f"-v{variant}" if variant else ""),
            prefill_step_ms_override=tuple((t, c, ms) for (t, c), ms in sorted(rows.items())),
            prefill_end_credit_override=tuple((t, c, v) for (t, c), v in sorted(ends.items())),
            verify_step_ms_override=tuple((16, c, ms) for c, ms in sorted(C003C_SPEC16_MS.items())),
        )
        return cfg.with_overrides(C003C_VARIANTS[variant]) if C003C_VARIANTS[variant] else cfg

    @classmethod
    def agentx_c005(cls, deployment: str = "pd", verify_form: str = "slots", variant: int = 0) -> "Glm5CostConfig":
        """Calibration 005: calibration 003c's central costs (the colocated head's j16 fit, unchanged) with plan 10
        j40's measured deep 2048-row prefill steps (`J40_DEEP2048_PASS1_MS` x C003C_PREFILL_WARM_SCALE) and the verify
        rows of `c005_verify_rows(verify_form, deployment)` (deployment "pd": the decode pool from plan 11 j53;
        "colocated": j16's 16-row fit + j53's 24 / 32-row increments). Its chaos variants are calibration 003c's."""
        base = cls.agentx_c003c()
        rows = {(t, c): ms for t, c, ms in base.prefill_step_ms_override}
        ends = {(t, c): v for t, c, v in base.prefill_end_credit_override}
        rows.update({(2048, c): ms * C003C_PREFILL_WARM_SCALE for c, ms in J40_DEEP2048_PASS1_MS.items()})
        ends.update({(2048, c): PLAN10_DEEP2048_END_CREDIT for c in J40_DEEP2048_PASS1_MS})
        ver = c005_verify_rows(verify_form, deployment)
        name = ("glm53-agentx-uc-c32-c005-" + ("pd" if deployment == "pd" else "colo")
                + ("" if verify_form == "slots" else f"-{verify_form}") + (f"-v{variant}" if variant else ""))
        cfg = replace(
            base,
            name=name,
            prefill_step_ms_override=tuple((t, c, ms) for (t, c), ms in sorted(rows.items())),
            prefill_end_credit_override=tuple((t, c, v) for (t, c), v in sorted(ends.items())),
            verify_step_ms_override=tuple((b, c, ms) for (b, c), ms in sorted(ver.items())),
        )
        return cfg.with_overrides(C003C_VARIANTS[variant]) if C003C_VARIANTS[variant] else cfg

    @classmethod
    def agentx_c006(cls, deployment: str = "pd", verify_form: str = "slots", variant: int = 0) -> "Glm5CostConfig":
        """Calibration 006. deployment "pd": calibration 005's P/D costs with the decode pool's in-run excess fitted to
        j75 (`c006_verify_rows`); the hand-off is the runner's (pd_runner "runtime"); "pd_c": integration C's decode
        pool (the same less fuse 2 and the expert pass, `D_LEVERS`). deployment "head": the result head
        629d74a9's own serving path (module notes above J74_INRUN_SPEC16_MS): check j7's prefill rows and calibration
        002's credits (`agentx_uc_c32`) with j74's in-run 16-row verify; replay with coalescing (3, 8)
        (HEAD_629D74A9_COALESCE). Main's colocated replicas stay calibration 005's ("colocated", agentx_c005)."""
        if deployment == "head":
            cfg = replace(cls.agentx_uc_c32(), name="glm53-agentx-uc-c32-c006-head629" + (f"-v{variant}" if variant else ""),
                          verify_step_ms_override=tuple((16, c, ms) for c, ms in sorted(C006_HEAD_SPEC16_MS.items())))
        elif deployment in ("pd", "pd_c", "pd_cp", "pd_cj88"):  # plans 31 / 35 (planner-export): "pd_cp" =
            # C-prime (fuse 2 only); "pd_cj88" = C-prime + plan 21 step 4's pass at j88's measured deltas
            base = cls.agentx_c005("pd", verify_form)
            levers = {"pd_c": ("fuse2", "pass"), "pd_cp": ("fuse2",),
                      "pd_cj88": ("fuse2", "pass_j88")}.get(deployment, ())
            rows = c006_verify_rows(verify_form, levers)
            cfg = replace(base, name=base.name.replace("c005-pd", "c006-" + deployment.replace("_", "-"))
                          + (f"-v{variant}" if variant else ""),
                          verify_step_ms_override=tuple((b, c, ms) for (b, c), ms in sorted(rows.items())))
        else:
            raise ValueError(f"deployment {deployment!r}: 'pd' | 'pd_c' | 'head'")
        return cfg.with_overrides(C003C_VARIANTS[variant]) if C003C_VARIANTS[variant] else cfg

    @classmethod
    def agentx_i15(cls) -> "Glm5CostConfig":
        """The campaign's i15 AgentX fit (j23 / j24: prefill 2048 @ 32k / 131k / 262k = 760 / 1160 / 1560 ms), the
        `AGENTX_UC_C32` default before the j7 refit."""
        return cls(
            name="glm53-agentx-uc-c32-i15",
            chips=16,
            replicas=2,
            dp=4,
            tp=8,
            arena_cp=8,
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def agentx_c1(cls) -> "Glm5CostConfig":
        """AgentX latency profile (`AGENTX_C1` / `AGENTX_UC_C1`: CP-8 arena, MTP k=3 solo, decode priority)."""
        return cls(
            name="glm53-agentx-c1-solo",
            chips=16,
            replicas=2,
            dp=4,
            tp=8,
            arena_cp=8,
            prefill_regime="agentx",
            pipelined=True,
            host_gap_decode_pipe_ms=0.60,
        )

    @classmethod
    def trn2_1chip(cls) -> "Glm5CostConfig":
        """Single-chip `trn2.3xlarge` bringup profile (1 replica x 4 LNC2 cores, `tp=2`, `dp=2`, `ep=4`)."""
        return cls(
            name="glm53-trn2-1chip",
            chips=1,
            replicas=1,
            dp=2,
            tp=2,
            arena_cp=2,
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def from_profile(cls, profile_name: str, *, mtp_k: int | None = None) -> "Glm5CostConfig":
        key = profile_name.upper()
        if key == "TRN2_1CHIP":
            return cls.trn2_1chip()
        if key in ("AGENTX_C1", "AGENTX_UC_C1"):
            return cls.agentx_c1()
        if key in ("AGENTX_C22", "AGENTX_UC_C32", "AGENTX_UC_C16", "AGENTX_UC_C64",
                   "AGENTX_UC_C64_K1", "AGENTX_UC_C64_K3"):  # C32's layout and k 3 step prices (AGENTX_UC_C64 serves
            # k 2 and AGENTX_UC_C64_K1 k 1: override them)
            return cls.agentx_uc_c32()
        if mtp_k == 0:
            return cls.r18_8k1k()
        return cls.r18_8k1k_mtp()

    def with_overrides(self, overrides: dict[str, Any]) -> "Glm5CostConfig":
        kw: dict[str, Any] = {}
        fields = self.__dataclass_fields__
        for k, v in overrides.items():
            if k not in fields:
                raise KeyError(f"Unknown Glm5CostConfig field {k!r}; valid: {sorted(fields)}")
            cur = getattr(self, k)
            if k in ("prefill_step_ms_override", "verify_step_ms_override", "prefill_end_credit_override"):
                kw[k] = _step_rows(v)
            elif isinstance(cur, bool):
                kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                kw[k] = int(v)
            elif isinstance(cur, float):
                kw[k] = float(v)
            else:
                kw[k] = v
        return replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Glm5CostModel:
    """Calibrated `StepCostModel` for GLM-5.3-Flash on Trainium2."""

    # Reference single-rank L1 kernel timings (ms) used to project 1-chip bench rows onto full-node runs.
    BASELINE_KERNEL_MS = {
        ("moe_partial", "decode", 32): 0.588,  # ALIGNMENT.md L390: M=32 (8 rows/grp x 4 DP)
        ("moe_partial", "decode", 64): 0.733,  # ALIGNMENT.md L390: M=64 (16 rows/grp x 4 DP)
        ("moe_partial", "prefill", 16384): 16.50,  # R18 prefill MoE per layer @ T=4096 x 4 DP
        ("dsa_decode", "decode", 8): 0.490,  # R14/R18 NKI front + sparse top-512 @ B=8, ctx=8192
        ("dsa_decode", "decode", 16): 0.650,  # @ B=16, ctx=8192
        ("dsa_prefill", "prefill", 4096): 14.50,
        ("kda_decode", "decode", 8): 0.145,  # R17 fused KDA decode @ B=8
        ("kda_decode", "decode", 16): 0.215,  # R17 fused KDA decode @ B=16
        ("kda_prefill", "prefill", 4096): 11.20,
        ("mhc_pre", "decode", 8): 0.028,
        ("mhc_post", "decode", 8): 0.014,
        ("mhc_pre", "prefill", 512): 0.220,
        ("mhc_post", "prefill", 512): 0.120,
    }

    def __init__(self, cfg: Glm5CostConfig | None = None) -> None:
        self.cfg = cfg or Glm5CostConfig.r18_8k1k()
        self._tp8: Glm5CostModel | None = None  # the TP8 model a tp > 8 layout's steps are priced through
        self._j7 = self.cfg.prefill_regime == "agentx_j7"
        if self._j7:
            table = dict(J7_PREFILL_MS)
            table.update({(t, c): ms for t, c, ms in self.cfg.prefill_step_ms_override})
            self._prefill_table = table
            self._prefill_rows: dict[int, list[tuple[int, float]]] = {}
            for (t, c), ms in sorted(table.items()):
                self._prefill_rows.setdefault(t, []).append((c, ms))
            self._end_credit = {(t, c): ms for t, c, ms in self.cfg.prefill_end_credit_override}
            self._spec_table = dict(J7_SPEC16_MS)
            self._spec_table.update({c: ms for b, c, ms in self.cfg.verify_step_ms_override if b == 16})
            self._spec_rows: dict[int, dict[int, float]] = {}  # B != 16: that bucket's own verify table
            for b, c, ms in self.cfg.verify_step_ms_override:
                if b != 16:
                    self._spec_rows.setdefault(b, {})[c] = ms
            # the j7 verify keeps the i15 formula's component shares, taken with every decode scale at 1
            self._i15_shares = Glm5CostModel(
                replace(self.cfg, prefill_regime="agentx", decode_moe_scale=1.0, decode_dsa_scale=1.0,
                        decode_kda_scale=1.0, decode_mhc_scale=1.0)
            )

    @property
    def name(self) -> str:
        return self.cfg.name

    def verify_rows_table(self) -> dict[int, dict[int, float]]:
        """The verify row buckets B != 16 with their own table (`verify_step_ms_override`) -> {B: {C: ms}}."""
        return dict(getattr(self, "_spec_rows", {}))

    def with_bench_rows(
        self,
        rows_or_path: list[KernelRow] | list[dict[str, Any]] | Path | str,
    ) -> "Glm5CostModel":
        """Apply 1-chip L1 bench measurements (KernelRow or glm5-trn2 JSONL) as component scales."""
        entries = _load_bench_entries(rows_or_path)
        cfg = self.cfg
        for e in entries:
            kind = e["kind"]
            ms = e["device_ms"]
            args = e["args"]
            if kind == "moe_partial":
                nt = int(args.get("num_tokens", 0))
                if nt <= 64:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "decode", 64 if nt > 32 else 32)]
                    cfg = replace(cfg, decode_moe_scale=cfg.decode_moe_scale * (ms / base))
                else:
                    scale_m = max(0.25, nt / 16384.0)
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "prefill", 16384)] * scale_m
                    cfg = replace(cfg, prefill_moe_scale=cfg.prefill_moe_scale * (ms / base))
            elif kind == "dsa_decode":
                b = int(args.get("batch_size", args.get("num_tokens", 8)))
                base = self.BASELINE_KERNEL_MS[("dsa_decode", "decode", 16 if b > 8 else 8)]
                cfg = replace(cfg, decode_dsa_scale=cfg.decode_dsa_scale * (ms / base))
            elif kind == "dsa_prefill":
                nt = int(args.get("num_tokens", 4096))
                base = self.BASELINE_KERNEL_MS[("dsa_prefill", "prefill", 4096)] * max(0.25, nt / 4096.0)
                cfg = replace(cfg, prefill_dsa_scale=cfg.prefill_dsa_scale * (ms / base))
            elif kind == "kda_decode":
                b = int(args.get("batch_size", args.get("num_tokens", 8)))
                base = self.BASELINE_KERNEL_MS[("kda_decode", "decode", 16 if b > 8 else 8)]
                cfg = replace(cfg, decode_kda_scale=cfg.decode_kda_scale * (ms / base))
            elif kind == "kda_prefill":
                nt = int(args.get("num_tokens", 4096))
                base = self.BASELINE_KERNEL_MS[("kda_prefill", "prefill", 4096)] * max(0.25, nt / 4096.0)
                cfg = replace(cfg, prefill_kda_scale=cfg.prefill_kda_scale * (ms / base))
            elif kind in ("mhc_pre", "mhc_post"):
                nt = int(args.get("num_tokens", 8))
                if nt <= 16:
                    base = self.BASELINE_KERNEL_MS[(kind, "decode", 8)]
                    cfg = replace(cfg, decode_mhc_scale=cfg.decode_mhc_scale * (ms / base))
                else:
                    base = self.BASELINE_KERNEL_MS[(kind, "prefill", 512)] * max(0.25, nt / 512.0)
                    cfg = replace(cfg, prefill_mhc_scale=cfg.prefill_mhc_scale * (ms / base))
        return Glm5CostModel(cfg)

    def _kv_ops_ms(self, step: StepSummary) -> float:
        c = self.cfg
        extra = step.extra or {}
        snaps = int(extra.get("host_snap_ops", 0))
        d2d_pages = int(extra.get("d2d_copy_pages", 0))
        kv_ms = (
            int(extra.get("xmove_pages", 0)) * c.xmove_ms_per_page
            + int(extra.get("xmove_snaps", 0)) * c.xmove_snap_ms
            + step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
            + snaps * c.host_kv_snap_ms
            + d2d_pages * c.d2d_copy_ms_per_page
        )
        dev_snaps = int(extra.get("dev_snap_ops", 0))
        if dev_snaps and c.dev_snap_ms:
            kv_ms += dev_snaps * c.dev_snap_ms
        return kv_ms

    def prefill_step_ms(self, chunk_t: int, ctx_bucket: int) -> float:
        """The "agentx_j7" step-table time of a (T, C) prefill step at 4 busy groups with its chunk ending at the
        bucket top (`J7_PREFILL_MS` with `prefill_step_ms_override` rows). Off the table: linear in C through the
        rows of the same T, the end segment's slope beyond them."""
        ms = self._prefill_table.get((chunk_t, ctx_bucket))
        if ms is not None:
            return ms
        rows = self._prefill_rows.get(chunk_t)
        if not rows:
            raise ValueError(
                f"agentx_j7 has no prefill row with T={chunk_t} (rows: {sorted(self._prefill_rows)}); "
                "price it with prefill_step_ms_override"
            )
        return _piecewise_linear(rows, ctx_bucket)

    def _price_prefill_j7(self, step: StepSummary) -> StepCost:
        """A prefill step = its table time - the idle-group credit - the real-context credit (module docstring)."""
        c = self.cfg
        extra = step.extra or {}
        chunk_t = int(extra.get("shape_t") or step.prefill_chunk or 2048)
        ctx_bucket = int(extra.get("shape_c") or max(step.max_context, chunk_t))
        ctx_end = min(ctx_bucket, step.max_context) if step.max_context > 0 else ctx_bucket  # furthest chunk end
        step_ms = self.prefill_step_ms(chunk_t, ctx_bucket)
        busy = min(c.dp, max(1, step.groups_busy))
        idle_credit = c.prefill_idle_group_credit_ms * (chunk_t / 2048.0) * (c.dp - busy) / (c.dp - 1) if c.dp > 1 else 0.0
        end_credit = 0.0
        if ctx_bucket > c.prefill_ctx_end_from:
            per_unit = self._end_credit.get((chunk_t, ctx_bucket), c.prefill_ctx_end_credit_ms)
            end_credit = per_unit * (chunk_t / 512.0) * (ctx_bucket - ctx_end) / 1024.0
        moe_ms, mhc_ms, coll_ms = _agentx_moe_mhc_coll_ms(chunk_t)
        kda_ms = NUM_KDA_LAYERS * (J7_KDA_PREFILL_LAYER_MS[0] + J7_KDA_PREFILL_LAYER_MS[1] * chunk_t)
        # DSA (indexer + sparse attention) is what the measured step leaves; no device profile splits a j7 step
        dsa_ms = step_ms - J7_PREFILL_HOST_GAP_MS - (moe_ms + kda_ms + mhc_ms + coll_ms) - end_credit
        breakdown = {
            "prefill_moe": (moe_ms - idle_credit) * c.prefill_moe_scale,  # the MoE follows the busiest rank's tiles
            "prefill_kda": kda_ms * c.prefill_kda_scale,
            "prefill_dsa": dsa_ms * c.prefill_dsa_scale,
            "prefill_mhc": mhc_ms * c.prefill_mhc_scale,
            "prefill_collectives": coll_ms * c.prefill_coll_scale,
            "prefill_other": 0.0,
        }
        device_ms = sum(breakdown.values())
        kv_ms = self._kv_ops_ms(step)
        breakdown.update(host_gap=c.host_gap_prefill_ms, host_kv_dma=kv_ms)
        return StepCost(device_ms=device_ms, host_ms=c.host_gap_prefill_ms, kv_transfer_ms=kv_ms, breakdown=breakdown)

    def _price_verify_j7(self, step: StepSummary) -> StepCost:
        """A 16-row MTP k=3 verify step: the j7 table time - the synchronous host gap - the live-row credit, split by
        the i15 formula's component shares at this bucket, each times its decode scale. A B-row bucket with its own
        table (`verify_step_ms_override` rows B != 16) is priced the same way from it (live rows of B x dp)."""
        c = self.cfg
        extra = step.extra or {}
        rows = int(extra.get("shape_b") or 16)
        table = self._spec_table if rows == 16 else self._spec_rows[rows]
        ctx_bucket = int(extra.get("shape_c") or max(32768, step.max_context))
        step_ms = table.get(ctx_bucket)
        if step_ms is None:
            step_ms = _piecewise_linear(sorted(table.items()), ctx_bucket)
        live_credit = c.verify_live_row_credit_ms * max(0.0, 1.0 - step.decode_rows / (rows * c.dp))
        device_ms = step_ms - J7_SPEC_SYNC_GAP_MS - live_credit
        shares = self._i15_shares._price_decode_or_verify(step).breakdown
        parts = {k: v for k, v in shares.items() if k not in ("host_gap", "host_kv_dma")}
        total = sum(parts.values())
        scale = {"decode_moe": c.decode_moe_scale, "decode_dsa": c.decode_dsa_scale, "decode_kda": c.decode_kda_scale,
                 "decode_mhc": c.decode_mhc_scale}
        breakdown = {k: v * device_ms / total * scale.get(k, 1.0) for k, v in parts.items()}
        device_ms = sum(breakdown.values())
        pipelined = c.pipelined and bool(extra.get("pipelined", c.pipelined))
        host_ms = c.host_gap_decode_pipe_ms if pipelined else c.host_gap_spec_sync_ms
        kv_ms = self._kv_ops_ms(step)
        breakdown.update(host_gap=host_ms, host_kv_dma=kv_ms)
        return StepCost(device_ms=device_ms, host_ms=host_ms, kv_transfer_ms=kv_ms, breakdown=breakdown)

    def _price_prefill(self, step: StepSummary) -> StepCost:
        c = self.cfg
        if self._j7:
            return self._price_prefill_j7(step)
        extra = step.extra or {}
        # Static compiled shape (T, C) determines most of the prefill forward cost on Trainium2.
        chunk_t = int(extra.get("shape_t") or step.prefill_chunk or 4096)
        ctx_bucket = int(extra.get("shape_c") or max(step.max_context, chunk_t))
        eff_ctx = max(ctx_bucket, step.max_context, chunk_t)

        if c.prefill_regime == "agentx":
            # Calibrated to latest i15 / AgentX silicon:
            #   2048 x 32k  = 760 ms (j23)
            #   2048 x 131k = 1160 ms (j24)
            #   2048 x 262k = 1560 ms (j24)
            # Small bucket (512) and long bucket (1024) scale compute sublinearly (fixed barriers/launches).
            t_ratio = chunk_t / 2048.0
            if chunk_t <= 512:
                row_factor = 0.44
            elif chunk_t <= 1024:
                row_factor = 0.68
            elif chunk_t <= 2048:
                row_factor = 1.0
            elif chunk_t <= 4096:
                row_factor = 1.72
            else:
                # 8192 chunk (plan 41): ~1.80x of 4096 = ~3.10x of 2048 (paid fixed launches once).
                row_factor = 3.10 * (chunk_t / 8192.0)

            moe_ms = 340.0 * row_factor * c.prefill_moe_scale
            kda_ms = 175.0 * row_factor * c.prefill_kda_scale
            mhc_ms = 55.0 * (0.4 + 0.6 * t_ratio) * c.prefill_mhc_scale
            coll_ms = 90.0 * (0.35 + 0.65 * row_factor) * c.prefill_coll_scale
            # DSA prefill indexer + attention grows linearly with context length above 32k:
            # at T=2048: 100 ms @ 32k, +400 ms @ 131k, +800 ms @ 262k -> total 760 / 1160 / 1560 ms.
            ctx_above_32k = max(0.0, (eff_ctx - 32768.0) / 98304.0)
            if eff_ctx <= 131072:
                dsa_ctx_extra = 400.0 * ctx_above_32k
            else:
                dsa_ctx_extra = 400.0 + 400.0 * ((eff_ctx - 131072.0) / 131072.0)
            # Smaller row buckets (512/1024) run fewer query rows through the indexer front.
            dsa_row_scale = 0.45 if chunk_t <= 512 else (0.68 if chunk_t <= 1024 else min(2.2, 0.5 + 0.5 * t_ratio))
            dsa_ms = (100.0 * dsa_row_scale + dsa_ctx_extra * dsa_row_scale) * c.prefill_dsa_scale
            other_ms = 30.0 * (0.5 + 0.5 * row_factor)  # 3 dense FFN + embed/head + MTP prefill fill
            # Slight discount when chunk_t=2048 at short <=8k ctx (8k1k i15):
            if eff_ctx <= 16384:
                dsa_ms *= 0.85
            # Sum @ T=2048, ctx=32k: 340 + 175 + 55 + 90 + 100 + 30 - 30 overlap = 760 ms!
            overlap = 30.0 * (0.5 + 0.5 * row_factor)
            other_ms = max(0.0, other_ms - overlap)
        else:
            # Calibrated to official R10/R13/R14/R17/R18 8k1k campaign (`ALIGNMENT.md`):
            #   R18 4096 x 8192 = 1650.2 ms (R14 = 1690.9 ms via prefill_moe_scale = 1/0.93)
            #   R10 2048 x 2048/4096/8192/9216 = 942 / 960 / 1052 / 1085 ms
            if chunk_t <= 2048:
                row_factor = 0.61 * (chunk_t / 2048.0)
            elif chunk_t <= 4096:
                row_factor = 1.0
            else:
                row_factor = 1.805 * (chunk_t / 8192.0)  # chunk 8192 pays fixed launch cost once

            # Component split of R18 4096x8192 = 1650.2 ms:
            #   MoE 542.0 ms (R14 542/0.93 = 582.8 -> +40.8 ms = 1691.0 ms vs measured 1690.9 ms!)
            #   KDA 380.0 ms, DSA 230.0 ms (@ 8192), mHC 168.0 ms, collectives 240.0 ms, dense/other 90.2 ms
            #   Total = 542.0 + 380.0 + 230.0 + 168.0 + 240.0 + 90.2 = 1650.2 ms!
            moe_ms = 542.0 * row_factor * c.prefill_moe_scale
            kda_ms = 380.0 * row_factor * c.prefill_kda_scale
            ctx_scale = 0.60 + 0.40 * (eff_ctx / 8192.0)
            dsa_ms = 230.0 * row_factor * ctx_scale * c.prefill_dsa_scale
            mhc_ms = 168.0 * row_factor * c.prefill_mhc_scale
            coll_ms = 240.0 * (0.45 + 0.55 * row_factor) * c.prefill_coll_scale
            other_ms = 90.2 * (0.40 + 0.60 * row_factor)

        device_ms = moe_ms + kda_ms + dsa_ms + mhc_ms + coll_ms + other_ms
        kv_ms = self._kv_ops_ms(step)
        return StepCost(
            device_ms=device_ms,
            host_ms=c.host_gap_prefill_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "prefill_moe": moe_ms,
                "prefill_kda": kda_ms,
                "prefill_dsa": dsa_ms,
                "prefill_mhc": mhc_ms,
                "prefill_collectives": coll_ms,
                "prefill_other": other_ms,
                "host_gap": c.host_gap_prefill_ms,
                "host_kv_dma": kv_ms,
            },
        )

    def _price_decode_or_verify(self, step: StepSummary) -> StepCost:
        c = self.cfg
        extra = step.extra or {}
        if (self._j7 and step.step_kind == "verify" and step.draft_tokens == 3 and not extra.get("solo")
                and (int(extra.get("shape_b") or 16) == 16 or int(extra.get("shape_b") or 16) in self._spec_rows)):
            return self._price_verify_j7(step)
        # every other decode / verify shape (solo and 8-row verify of the C1 profiles, plain decode, MTP k=1) keeps
        # the i15 formula below
        is_verify = step.step_kind == "verify" or step.verify_blocks > 0
        is_solo = bool(extra.get("solo", False))
        draft_k = int(step.draft_tokens) if is_verify else 0
        # Row bucket per DP group (e.g. 8 / 16 for plain decode; 8 / 16 / 32 for MTP verify).
        row_bucket = int(extra.get("shape_b") or max(8, -(-step.decode_rows // max(1, c.dp))))
        ctx_bucket = int(extra.get("shape_c") or max(8192, step.max_context))

        # CP-8 arena divides the per-rank DSA key scan width by arena_cp.
        local_ctx = max(2048.0, float(ctx_bucket) / max(1, c.arena_cp))

        if is_solo:
            # uc-c1 plan 4 (`spec_solo=True`, j5 @ 262k = 34.15 ms):
            # Only block 0 (4 rows) runs attention; 4 real rows total -> ~1 active local expert per EP32 rank.
            moe_ms = NUM_MOE_LAYERS * c.decode_moe_solo_ms * c.decode_moe_scale  # 42 * 0.25 = 10.50 ms
            kda_ms = NUM_KDA_LAYERS * c.decode_kda_solo_ms * c.decode_kda_scale  # 34 * 0.17 = 5.78 ms
            # Solo DSA on CP-8 stripe: 0.38 ms/layer @ 8k local -> 0.70 ms/layer @ 32k local (262k global).
            dsa_per_layer = c.decode_dsa_solo_8k_ms + 0.32 * max(0.0, (local_ctx - 8192.0) / 24576.0)
            dsa_ms = NUM_DSA_LAYERS * dsa_per_layer * c.decode_dsa_scale  # 11 * 0.70 = 7.70 ms @ 262k
            mhc_ms = NUM_LAYERS * c.decode_mhc_b8_ms * c.decode_mhc_scale  # 45 * 0.042 = 1.89 ms
            other_ms = 3.93  # dense FFN + collectives + embed/head + region gaps
            mtp_ms = max(1, draft_k) * c.mtp_solo_draft_ms  # 3 * 1.45 = 4.35 ms
            # Sum @ 262k, k=3: 10.50 + 5.78 + 7.70 + 1.89 + 3.93 + 4.35 = 34.15 ms (exact j5 match!).
        else:
            # Static compiled row bucket determines step cost on Trainium2 (ALIGNMENT.md L118:
            # 1 vs 8 real rows in bucket 8 take identical device time, 99.8 vs 99.6 ms).
            # B=8 -> M=32 (0.588 ms), B=16 -> M=64 (0.733 ms), B=32 -> M=128 (1.080 ms).
            gathered_m = row_bucket * c.dp

            if gathered_m <= 32:
                moe_layer = c.decode_moe_m32_ms
                dsa_base = c.decode_dsa_b8_8k_ms
                kda_layer = c.decode_kda_b8_ms
                mhc_layer = c.decode_mhc_b8_ms
                other_ms = c.decode_other_b8_ms
            elif gathered_m <= 64:
                moe_layer = c.decode_moe_m64_ms
                dsa_base = c.decode_dsa_b16_8k_ms
                kda_layer = c.decode_kda_b16_ms
                mhc_layer = c.decode_mhc_b16_ms
                other_ms = c.decode_other_b16_ms
            else:
                moe_layer = c.decode_moe_m128_ms
                dsa_base = c.decode_dsa_b32_8k_ms
                kda_layer = c.decode_kda_b32_ms
                mhc_layer = c.decode_mhc_b32_ms
                other_ms = c.decode_other_b32_ms

            moe_ms = NUM_MOE_LAYERS * moe_layer * c.decode_moe_scale
            # DSA decode indexer grows gently with local context above 8k (j12: ~0.40 ms/layer per +16k local).
            ctx_extra = 0.40 * max(0.0, (local_ctx - 8192.0) / 16384.0) * (row_bucket / 16.0)
            if ctx_bucket > 8192 and c.arena_cp == 1:
                # 8k1k 8704/9216 bucket adds ~0.04 ms/layer over 8192.
                ctx_extra += 0.04 * ((ctx_bucket - 8192.0) / 1024.0)
            dsa_ms = NUM_DSA_LAYERS * (dsa_base + ctx_extra) * c.decode_dsa_scale
            # Quad-KDA chain (k=3) adds mild overhead over single-token KDA decode.
            kda_chain_mult = 1.08 if draft_k >= 3 else 1.0
            kda_ms = NUM_KDA_LAYERS * kda_layer * kda_chain_mult * c.decode_kda_scale
            mhc_ms = NUM_LAYERS * mhc_layer * c.decode_mhc_scale

            mtp_ms = 0.0
            if is_verify and draft_k > 0:
                b_mult = 0.85 if row_bucket <= 8 else (1.0 if row_bucket <= 16 else 1.45)
                ctx_mult = 1.0 + 0.15 * max(0.0, (local_ctx - 8192.0) / 24576.0)
                mtp_ms = draft_k * c.mtp_draft_pass_ms * b_mult * ctx_mult

        device_ms = moe_ms + dsa_ms + kda_ms + mhc_ms + other_ms + mtp_ms
        step_pipelined = bool(extra.get("pipelined", c.pipelined))
        host_ms = c.host_gap_decode_pipe_ms if (c.pipelined and step_pipelined) else c.host_gap_decode_sync_ms
        kv_ms = self._kv_ops_ms(step)
        return StepCost(
            device_ms=device_ms,
            host_ms=host_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "decode_moe": moe_ms,
                "decode_dsa": dsa_ms,
                "decode_kda": kda_ms,
                "decode_mhc": mhc_ms,
                "decode_other": other_ms,
                "mtp_draft": mtp_ms,
                "host_gap": host_ms,
                "host_kv_dma": kv_ms,
            },
        )

    @staticmethod
    def _ratio_at(points: tuple, ctx: float, extrapolate: bool) -> float:
        pts = sorted((math.log2(max(1.0, float(c))), float(r)) for c, r in points)
        x = math.log2(max(1.0, float(ctx)))
        if len(pts) == 1:
            return pts[0][1]
        if x <= pts[0][0]:
            (x0, y0), (x1, y1) = pts[0], pts[1]
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if extrapolate else y0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        return y1 + (y1 - y0) * (x - x1) / (x1 - x0) if extrapolate else y1

    def _price_wide_tp(self, step: StepSummary) -> StepCost:
        """Issue 19 option A: price a tp > 8 step as the TP8 step of the same per-rank shape x the measured ratio."""
        c = self.cfg
        f = c.tp // 8
        extra = dict(step.extra or {})
        if step.step_kind == "prefill":
            if extra.get("shape_t"):
                extra["shape_t"] = max(1, int(extra["shape_t"]) // f)
            eq = replace(step, prefill_chunk=max(1, step.prefill_chunk // f), groups_total=step.groups_total * f,
                         groups_busy=step.groups_busy * f, extra=extra)
            points = c.wide_tp_prefill_ratio
            ctx = int(extra.get("shape_c") or step.max_context)
        else:
            if extra.get("shape_b"):
                extra["shape_b"] = max(1, int(extra["shape_b"]) // f)
            eq = replace(step, groups_total=step.groups_total * f, groups_busy=step.groups_busy * f, extra=extra)
            points = c.wide_tp_verify_ratio
            ctx = int(extra.get("shape_c") or step.max_context)
        if self._tp8 is None:
            self._tp8 = Glm5CostModel(replace(c, tp=8, dp=c.dp * f, arena_cp=max(1, c.arena_cp // f)))
        base = self._tp8.price_step(eq)
        ratio = self._ratio_at(points, max(ctx, 1), c.wide_tp_extrapolate) * c.wide_tp_ratio_scale
        kv_ms = self._kv_ops_ms(step) * 8.0 / c.tp
        bd = {k: v * ratio for k, v in base.breakdown.items() if k not in ("host_gap", "host_kv_dma")}
        bd["host_gap"] = base.host_ms
        bd["host_kv_dma"] = kv_ms
        return StepCost(device_ms=base.device_ms * ratio, host_ms=base.host_ms, kv_transfer_ms=kv_ms, breakdown=bd)

    def price_step(self, step: StepSummary) -> StepCost:
        if self.cfg.tp > 8:
            assert self.cfg.tp % 8 == 0, self.cfg.tp
            return self._price_wide_tp(step)
        if step.step_kind == "prefill":
            return self._price_prefill(step)
        return self._price_decode_or_verify(step)
