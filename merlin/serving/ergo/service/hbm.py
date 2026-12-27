"""Device-memory (HBM) budget of the 64-rank service profiles: what a KV page, a local page and a drafter ring cost
per rank, and how many global pages fit under the bar.

One sum per profile: global pages + local pages + drafter rings + `REST_GIB`. The first three are exact (tensor
shapes). `REST_GIB` (weights, programs, shared scratchpad, transients) is a measured peak minus the first three.

The budget is set by the peak while serving, not by the start-up probe: the C32 hour ended warm-up at 22.21 GiB and
peaked at 23.43 GiB. A page count that only passes the probe can run out of memory an hour later.
"""

from __future__ import annotations

GIB = 2**30
BAR_GIB = 23.44     # highest total a rank may reach (24 GiB of HBM; main failed to allocate at 23.30 + 0.30 GiB)
PROBE_GIB = 0.3     # warmup.headroom_probe's margin buffer (ERGO_WARMUP_HEADROOM_GIB)
SPREAD_GIB = 0.02   # room for rank-to-rank and run-to-run spread (23.301 .. 23.322 GiB over the ranks of one launch)

PAGE_TOKENS, HEAD_DIM = 128, 128
GLOBAL_LAYERS, LOCAL_LAYERS, DRAFT_LAYERS = 16, 48, 5
# Every rank holds one KV head per layer (K and V). FP8 pages add one fp32 scale per token for K and V.
GLOBAL_PAGE = {
    "fp8": GLOBAL_LAYERS * 2 * PAGE_TOKENS * (HEAD_DIM + 4),
    "bf16": GLOBAL_LAYERS * 2 * PAGE_TOKENS * HEAD_DIM * 2,
}
LOCAL_PAGE = LOCAL_LAYERS * 2 * PAGE_TOKENS * HEAD_DIM * 2


def ring_bytes(window: int) -> int:
    """One tracked request's drafter ring (bf16 K and V of `window` + 128 positions, 5 layers)."""
    return DRAFT_LAYERS * 2 * HEAD_DIM * 2 * (window + PAGE_TOKENS)


def draft_mlp_bytes(shards: int) -> int:
    """The drafter's bf16 MLP weights on one rank: gate, up and down of [8192, 16384], cut `shards` ways."""
    return DRAFT_LAYERS * 3 * 8192 * 16384 * 2 // shards


def kv_bytes(kv_dtype: str, global_pages: int, local_pages: int, tracks: int, window: int) -> int:
    return GLOBAL_PAGE[kv_dtype] * global_pages + LOCAL_PAGE * local_pages + ring_bytes(window) * tracks


# Served peak (GiB, highest rank) of a measured configuration, and that configuration's (KV dtype, global pages, local
# pages, tracks, window).
# C32: one AgentX hour, 23.426 GiB, with the drafter's ring attention as an NKI kernel for a 4,096-token window. A later
# launch with torch einsums there held 0.472 GiB more programs after the same warm-up. The kernel at 32,768 tokens takes
# back 56.2 MiB (code and DMA rings of both cores, compiled sizes) in each of the drafter's six programs.
# Both: the prefill MoE accumulates in fp32. Its largest region (full rows, 1,024 per group) needs 498 MiB of scratch
# instead of 430, and the scratchpad all programs share goes from 448 to 512 MiB.
C32_PROGRAMS_GIB = 0.472 - 6 * 56.2 / 1024
FP32_SCRATCH_GIB = 0.0625
DRAFT_MLP_SHARDS = 64  # all ranks, as in the measured C32 hour
C32_DRAFT_MLP_GIB = (draft_mlp_bytes(DRAFT_MLP_SHARDS) - draft_mlp_bytes(64)) / GIB
C32_PEAK = (23.426 + C32_PROGRAMS_GIB + C32_DRAFT_MLP_GIB + FP32_SCRATCH_GIB, ("fp8", 9655, 256, 10, 4096))
# C1: measured without the steps for several live requests (dspark_batch=2) and with the draft MLP cut over attn_tp.
C1_WIDE_GIB = 0.17  # those steps' 32-row graphs: an estimate, not measured yet
C1_DRAFT_MLP_GIB = (draft_mlp_bytes(DRAFT_MLP_SHARDS) - draft_mlp_bytes(16)) / GIB
C1_PEAK = (23.382 + FP32_SCRATCH_GIB + C1_WIDE_GIB + C1_DRAFT_MLP_GIB, ("bf16", 1870, 64, 1, 32768))


def rest_gib(peak) -> float:
    total, kv = peak
    return total - kv_bytes(*kv) / GIB


REST_GIB = {"C32": rest_gib(C32_PEAK), "C1": rest_gib(C1_PEAK)}


def peak_gib(rest: str, kv_dtype: str, global_pages: int, local_pages: int, tracks: int, window: int) -> float:
    """Expected peak per rank while serving, in GiB."""
    return REST_GIB[rest] + kv_bytes(kv_dtype, global_pages, local_pages, tracks, window) / GIB


def fit_global_pages(rest: str, kv_dtype: str, local_pages: int, tracks: int, window: int) -> int:
    """The most global pages whose peak stays `SPREAD_GIB` under the bar."""
    free = BAR_GIB - SPREAD_GIB - peak_gib(rest, kv_dtype, 0, local_pages, tracks, window)
    return int(free * GIB // GLOBAL_PAGE[kv_dtype])
