"""Plan 165 route (c): this rank's block of a replicated HBM tensor by dynamic-offset HBM -> HBM DMAs ("dma").

A plain NKI function: `rank_select` wraps it once with `wrap_nki(nki.jit(...))` under a qualname carrying this file's
source hash (B03: libtorch_neuronx_lite keys its NEFF cache on the entry's qualname, source and shapes only) and
launches it on the LNC grid.

`rank_block_kernel(parts [R, F] HBM, idx [1, 1] int32 HBM) -> out [1, F] = parts[r]`, r = idx's value, bit for bit
(a copy: source and destination of parts' dtype, no cast, no SBUF round trip of the data):
- idx's 4 bytes -> a [1, 1] int32 SBUF tile (a static DMA);
- out's F elements in nprog x QUEUES contiguous parts: program p copies parts (p QUEUES + q), q on the Sync (q 0)
  and Scalar (q 1) HWDGE queues, each one DMA from parts.ap(scalar_offset = the SBUF tile, indirect_dim 0: the
  offset r F) to out at the part's static offset.

Device rules (plan 165's brief, plans 45 / 136):
- the dynamic offset addresses only an HBM kernel input (parts): a dynamic-offset DMA whose source is SBUF returns
  garbage on the device;
- every DMA at oob_mode error (oob_mode skip faults the device: B07): an r outside [0, R) stops the kernel, it is
  never skipped. The engine's idx is static per rank (rank_select.rank_index, built once at init).
- the scalar_offset HWDGE form is the repo's device-proven one (moe_esplit_nki / moe_decode_v2g_nki weight loads, from
  a [1, 1] int32 SBUF tile); HBM -> HBM with scalar_offset as gdn.pool_gather_nki (and nkilib's
  moe_tkg_affinity_masking._slice_affinities_hbm, which slices LNC-sharded rows the same way).
- no loop: both programs run the same 1 + QUEUES DMAs (no register loop, no barrier: B08 cannot arise).
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

QUEUES = 2  # DMAs per program: the Sync and Scalar HWDGE queues, one contiguous part each
MAX_PART = 1 << 16  # elements per DMA (gdn.pool_gather_nki's chunk); the served parts are <= 24 x 2560 / 4 = 15,360


def _check(ok: bool, what: str) -> None:
    """A trace-time shape check (plain Python: the NKI simulator, neuronx-cc and the repo's CPU verifier alike)."""
    if not ok:
        raise ValueError(f"rank_block_kernel: {what}")


def rank_block_kernel(parts, idx):
    """parts [R, F] (HBM, R blocks of F contiguous elements), idx [1, 1] int32 (HBM: the block r, 0 <= r < R) ->
    out [1, F] (parts' dtype) = parts[r] bit for bit."""
    R, F = parts.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    _check(tuple(idx.shape) == (1, 1) and idx.dtype == nl.int32, f"idx [1, 1] int32, got {idx.shape} {idx.dtype}")
    _check(R >= 1 and F % (nprog * QUEUES) == 0, f"F {F} a multiple of {nprog} programs x {QUEUES} queues")
    n = F // (nprog * QUEUES)
    _check(1 <= n <= MAX_PART, f"part {n} elements (1 .. {MAX_PART})")
    hw, err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    out = nl.ndarray((1, F), dtype=parts.dtype, buffer=nl.shared_hbm)
    r_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=r_sb, src=idx, oob_mode=err)  # static addresses: idx's 4 bytes
    for q, eng in enumerate((nisa.engine.sync, nisa.engine.scalar)):
        c0 = (p * QUEUES + q) * n
        nisa.dma_copy(dst=out.ap(pattern=[[n, 1], [1, n]], offset=c0),
                      src=parts.ap(pattern=[[F, 1], [1, n]], offset=c0, scalar_offset=r_sb, indirect_dim=0),
                      oob_mode=err, dge_mode=hw, engine=eng)
    return out
