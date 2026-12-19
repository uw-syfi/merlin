"""Fused LNC2 streaming NKI kernels for vocab-parallel `lm_head_argmax` and `lm_head_local_topk`.

Plain NKI functions (`lm_head.py` wraps each with `wrap_nki(nki.jit(...))` and appends a source hash to
`__qualname__`; every specialization is a distinct top-level `def` to satisfy B03 NEFF cache uniqueness).

Strict contract (`CONTRACT-agentx.md:109-113`):
  - `lm_head` weights are ALWAYS pure BF16 (never quantized to FP8).

Why this cuts decode LM head from ~3.16 ms/step (944 us @ R=64 + 3 x 737 us @ R=16) down toward HBM roofline
(~270-320 us/call -> ~1.2-1.4 ms/step, saving ~1.8-2.0 ms/step):
  - At TP4 (`V_l = 62080, H = 2560`), BF16 `lm_head` is `317.85 MB` (`158.92 MB` per LNC2 core).
  - Baseline `head.py` materializes full `[N, 62080]` BF16 logits to HBM, casts `[N, 62080]` to FP32, and launches
    4 separate `nkilib.cascaded_max` kernels + XLA gather/stack.
  - These kernels stream `w_t [H, V_l]` (or direct `w [V_l, H]`) ONCE through SBUF in a cross-tile prefetch ring,
    accumulate FP32 logits in PSUM (`xT` stationary `[128, N]`, `w_t` moving `[128, 512]`), reduce per tile in SBUF
    (exact argmax with deterministic lowest-ID tie-breaking, or exact top-K_PAD candidates via `max8` +
    `nc_match_replace8`), and NEVER write `[N, V_l]` logits to HBM.

Entries (all distinct top-level defs, pure BF16 weights):
  1. Argmax (`(out_v [nprog, N] fp32, out_i [nprog, N] int32)` — pure typed outputs, zero `.view()` bitcasts):
     - `lm_head_argmax_wt_v2048`     : `w_t [H, V_l]`, `V_TILE=2048`, 8-deep static (`dge_mode=none`), 4 PSUM banks
     - `lm_head_argmax_wt_v2048_hw`  : `w_t [H, V_l]`, `V_TILE=2048`, 8-deep dual-queue HWDGE (`sync`/`scalar`)
     - `lm_head_argmax_wt_v2048_mix` : `w_t [H, V_l]`, `V_TILE=2048`, 8-deep 3-queue (`none`/`sync`/`scalar`)
     - `lm_head_argmax_wt_v1024`     : `w_t [H, V_l]`, `V_TILE=1024`, 8-deep static (`dge_mode=none`), 2x2 PSUM banks
     - `lm_head_argmax_wt_v512`      : `w_t [H, V_l]`, `V_TILE=512`,  8-deep static (`dge_mode=none`), 2x1 PSUM banks
     - `lm_head_argmax_direct`       : direct `w [V_l, H]` (zero weight layout change), 4-deep static + PE transpose
  2. Local top-k candidate extractor (`(cand_v [N, M] fp32, cand_i [N, M] int32)` with `vocab_start` added):
     - `lm_head_local_topk_wt_k24`     : `w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=24` (serves `k <= 24`, e.g. `top_k=20`)
     - `lm_head_local_topk_wt_k32`     : `w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=32` (serves `k <= 32`)
     - `lm_head_local_topk_wt_k64`     : `w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=64` (serves `k <= 64`)
     - `lm_head_local_topk_wt_k64_mix` : `w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=64`, 3-queue (`none`/`sync`/`scalar`)

Neuron SDK 2.33 / Trainium2 invariants (`docs/NEURON_SDK_233_BUGS.md`):
  - B01/B02: ZERO `nc_n_gather` anywhere in this module.
  - B03: distinct top-level `def` per specialization (no closures).
  - B04/B14/B15: one accumulation group per PSUM bank at offset 0; transposes and matmuls in separate PSUM tiles;
    strictly even `N` (wrapper pads odd `N` by 1 row) so bf16 `nc_transpose` & `nc_matmul` never see odd widths;
    zero `nl.fori_loop`; zero mixed arith+bitwise `tensor_scalar`; zero `.view()` on `dst=`; zero `nl.power`;
    zero `vector_offset`; zero integer ops on ScalarE (`NCC_IINAR001`).
  - B07: every `dma_copy` uses explicit `oob_mode=nisa.oob_mode.error`.
  - B08: identical static tile schedules on LNC2 programs 0 and 1 (`V_l % nprog == 0`); symmetric `sendrecv(pipe_id=0)`
    and disjoint output stores starting at SBUF partition 0 (zero non-32-aligned SBUF slices).
"""

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:  # CPU host without nkilib installed
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

PMAX = 128
PSUM_FMAX = 512  # fp32 columns per 2 KiB PSUM bank
TR_BANK = 8      # bf16 [128, 128] transposes per 2 KiB PSUM bank
NEG = -3.0e38    # finite sentinel below any BF16 dot product (silicon-proven in moe_decode_fused_nki.py)


def _prog():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, pid


def _ld(dst, src, q: str):
    """Explicit static / HWDGE DMA with `oob_mode=error` (B07)."""
    oob_err = nisa.oob_mode.error
    if q == "st":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none, oob_mode=oob_err)
    elif q == "sp":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync, oob_mode=oob_err)
    elif q == "aq":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar, oob_mode=oob_err)
    else:
        kernel_assert(False, f"unknown DMA queue {q!r}")


def _transpose_x_sb(x_sb, N: int, NK: int):
    """Transpose `x_sb (N, NK * 128)` bf16 -> `xT_sb (128, NK, N)` bf16 (`N` strictly even, B14 safe)."""
    bf16 = nl.bfloat16
    tens, vec = nisa.engine.tensor, nisa.engine.vector
    CT = min(NK, (2 * PSUM_FMAX) // N)
    xT_sb = nl.ndarray((PMAX, NK, N), dtype=bf16, buffer=nl.sbuf)
    for c0 in range(0, NK, CT):
        cn = min(CT, NK - c0)
        tp = nl.ndarray((PMAX, CT, N), dtype=bf16, buffer=nl.psum)
        for c in range(cn):
            ki = c0 + c
            nisa.nc_transpose(dst=tp[:, c, 0:N], data=x_sb[:, ki * PMAX:(ki + 1) * PMAX], engine=tens)
        nisa.tensor_copy(dst=xT_sb[:, c0:c0 + cn, 0:N], src=tp[:, 0:cn, 0:N], engine=vec)
    return xT_sb


# ============================================================================================= argmax reduction helpers
def _make_argmax_state(N: int, v_tile: int):
    """Allocate hoisted SBUF constants and scratch for exact per-tile lowest-ID VectorE argmax."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    iota_i = nl.ndarray((N, v_tile), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=iota_i, pattern=[[1, v_tile]], offset=0, channel_multiplier=0)
    iota_f = nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=iota_f, src=iota_i, engine=vec)
    return {
        "iota_f": iota_f,
        "best_v": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "best_i": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "tmax": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "tidx": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "tidx_g": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "better": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "diff_i": nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf),
        "not_max": nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf),
        "cand_id": nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf),
        "big": float(v_tile + 1),
    }


def _argmax_tile_update(lg_cur, cw: int, v0: int, ti: int, st: dict):
    """Exact tile `(tmax, smallest col j where lg == tmax)` + strict-`>` running update (lowest ID wins all ties)."""
    vec = nisa.engine.vector
    tmax, tidx, tidx_g = st["tmax"], st["tidx"], st["tidx_g"]
    best_v, best_i = st["best_v"], st["best_i"]
    not_max, cand_id, iota_f = st["not_max"], st["cand_id"], st["iota_f"]

    nisa.tensor_reduce(dst=tmax, op=nl.maximum, data=lg_cur[:, 0:cw], axis=1)
    nisa.tensor_scalar(dst=not_max[:, 0:cw], data=lg_cur[:, 0:cw], op0=nl.not_equal, operand0=tmax,
                       op1=nl.multiply, operand1=st["big"], engine=vec)
    nisa.tensor_tensor(dst=cand_id[:, 0:cw], data1=iota_f[:, 0:cw], data2=not_max[:, 0:cw], op=nl.add, engine=vec)
    nisa.tensor_reduce(dst=tidx, op=nl.minimum, data=cand_id[:, 0:cw], axis=1)

    if ti == 0:
        nisa.tensor_copy(dst=best_v, src=tmax, engine=vec)
        nisa.tensor_scalar(dst=best_i, data=tidx, op0=nl.add, operand0=float(v0), engine=vec)
    else:
        better, diff_i = st["better"], st["diff_i"]
        nisa.tensor_tensor(dst=better, data1=tmax, data2=best_v, op=nl.greater, engine=vec)
        nisa.tensor_tensor(dst=best_v, data1=best_v, data2=tmax, op=nl.maximum, engine=vec)
        nisa.tensor_scalar(dst=tidx_g, data=tidx, op0=nl.add, operand0=float(v0), engine=vec)
        nisa.tensor_tensor(dst=diff_i, data1=tidx_g, data2=best_i, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=diff_i, data1=diff_i, data2=better, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=best_i, data1=best_i, data2=diff_i, op=nl.add, engine=vec)


def _argmax_finish_lnc2(best_v, best_i, vocab_start, N: int, nprog: int, pid: int):
    """Cross-core LNC2 combine (Core 0 wins exact ties) + `vocab_start` -> typed `(out_v [nprog, N] fp32,
    out_i [nprog, N] int32)` with 100% symmetric per-core row stores (SBUF part 0, zero `.view()` bitcasts)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    st_dma, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    out_v = nl.ndarray((nprog, N), dtype=f32, buffer=nl.shared_hbm)
    out_i = nl.ndarray((nprog, N), dtype=i32, buffer=nl.shared_hbm)
    out_v_2d = out_v.reshape((nprog * N, 1))
    out_i_2d = out_i.reshape((nprog * N, 1))

    vs_sb = nl.ndarray((N, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs_sb, src=vocab_start.ap(pattern=[[0, N], [1, 1]], offset=0),
                  dge_mode=st_dma, oob_mode=oob_err)

    if nprog == 2:
        mine = nl.ndarray((N, 2), dtype=f32, buffer=nl.sbuf)
        peer = nl.ndarray((N, 2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=mine[:, 0:1], src=best_v, engine=vec)
        nisa.tensor_copy(dst=mine[:, 1:2], src=best_i, engine=vec)
        nisa.sendrecv(src=mine, dst=peer, send_to_rank=(1 - pid), recv_from_rank=(1 - pid), pipe_id=0)

        lo, hi = (mine, peer) if pid == 0 else (peer, mine)
        fin_v = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
        take1 = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
        diff_i = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
        fin_if = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=take1, data1=hi[:, 0:1], data2=lo[:, 0:1], op=nl.greater, engine=vec)
        nisa.tensor_tensor(dst=fin_v, data1=lo[:, 0:1], data2=hi[:, 0:1], op=nl.maximum, engine=vec)
        nisa.tensor_tensor(dst=diff_i, data1=hi[:, 1:2], data2=lo[:, 1:2], op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=diff_i, data1=diff_i, data2=take1, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=fin_if, data1=lo[:, 1:2], data2=diff_i, op=nl.add, engine=vec)

        fin_i = nl.ndarray((N, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fin_i, src=fin_if, engine=vec)
        nisa.tensor_tensor(dst=fin_i, data1=fin_i, data2=vs_sb, op=nl.add, engine=vec)

        nisa.dma_copy(dst=out_v_2d[pid * N:(pid + 1) * N, 0:1], src=fin_v, dge_mode=st_dma, oob_mode=oob_err)
        nisa.dma_copy(dst=out_i_2d[pid * N:(pid + 1) * N, 0:1], src=fin_i, dge_mode=st_dma, oob_mode=oob_err)
    else:
        fin_i = nl.ndarray((N, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fin_i, src=best_i, engine=vec)
        nisa.tensor_tensor(dst=fin_i, data1=fin_i, data2=vs_sb, op=nl.add, engine=vec)
        nisa.dma_copy(dst=out_v_2d[0:N, 0:1], src=best_v, dge_mode=st_dma, oob_mode=oob_err)
        nisa.dma_copy(dst=out_i_2d[0:N, 0:1], src=fin_i, dge_mode=st_dma, oob_mode=oob_err)
    return out_v, out_i


# ============================================================================================= argmax core bodies
def _argmax_wt_core(x, w_t, vocab_start, *, v_tile: int, nring_max: int, q_sched: tuple):
    """Streaming pre-transposed `w_t [H, V_l]` bf16 -> `(out_v [nprog, N] fp32, out_i [nprog, N] int32)`."""
    N, H = x.shape
    Hw, V_l = w_t.shape
    nprog, pid = _prog()
    kernel_assert(
        Hw == H and H % PMAX == 0 and H >= PMAX and 2 <= N <= PMAX and N % 2 == 0
        and nprog in (1, 2) and V_l % nprog == 0 and (V_l // nprog) >= 2 and (V_l // nprog) % 2 == 0
        and tuple(vocab_start.shape) == (1, 1) and v_tile % PSUM_FMAX == 0,
        f"lm_head_argmax_wt: x {tuple(x.shape)}, w_t {tuple(w_t.shape)}, vs {tuple(vocab_start.shape)}, nprog={nprog}",
    )
    NK = H // PMAX
    V_p = V_l // nprog
    v_core0 = pid * V_p
    tiles = [(c0, min(v_tile, V_p - c0)) for c0 in range(0, V_p, v_tile)]
    items = [(ti, k) for ti in range(len(tiles)) for k in range(NK)]
    n_items = len(items)
    nring = min(nring_max, n_items)
    nb_max = v_tile // PSUM_FMAX
    n_ps_sets = 1 if nb_max >= 4 else 2

    bf16, f32 = nl.bfloat16, nl.float32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    nq = len(q_sched)

    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    _ld(x_sb, x, "st")

    w_ring = [nl.ndarray((PMAX, v_tile), dtype=bf16, buffer=nl.sbuf) for _ in range(nring)]

    def load_w(idx):
        ti, k = items[idx]
        c0, cw = tiles[ti]
        _ld(
            w_ring[idx % nring][:, 0:cw],
            w_t.ap(pattern=[[V_l, PMAX], [1, cw]], offset=k * PMAX * V_l + v_core0 + c0),
            q_sched[idx % nq],
        )

    # Prefetch initial weight ring underneath x transpose + iota setup
    for idx in range(nring):
        load_w(idx)

    xT_sb = _transpose_x_sb(x_sb, N, NK)
    st = _make_argmax_state(N, v_tile)

    ps_sets = [[nl.ndarray((N, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(nb_max)]
               for _ in range(n_ps_sets)]
    lg_bufs = [nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    for idx in range(n_items):
        ti, k = items[idx]
        c0, cw = tiles[ti]
        ps_cur = ps_sets[ti % n_ps_sets]
        lg_cur = lg_bufs[ti % 2]
        w_cur = w_ring[idx % nring]
        nb = (cw + PSUM_FMAX - 1) // PSUM_FMAX
        is_last_k = (k == NK - 1)

        for b in range(nb):
            b0 = b * PSUM_FMAX
            bw = min(PSUM_FMAX, cw - b0)
            nisa.nc_matmul(dst=ps_cur[b][:, 0:bw], stationary=xT_sb[:, k, 0:N],
                           moving=w_cur[:, b0:b0 + bw], accumulate=(k > 0))
            if is_last_k:
                nisa.tensor_copy(dst=lg_cur[:, b0:b0 + bw], src=ps_cur[b][:, 0:bw],
                                 engine=vec if b % 2 == 0 else act)
        if idx + nring < n_items:
            load_w(idx + nring)
        if is_last_k:
            _argmax_tile_update(lg_cur, cw, v_core0 + c0, ti, st)

    return _argmax_finish_lnc2(st["best_v"], st["best_i"], vocab_start, N, nprog, pid)


def _argmax_direct_core(x, w, vocab_start):
    """Streaming direct `w [V_l, H]` bf16 (zero weight layout change; contiguous 128-row bursts + PE transpose)."""
    N, H = x.shape
    V_l, Hw = w.shape
    nprog, pid = _prog()
    kernel_assert(
        Hw == H and H % PMAX == 0 and H >= PMAX and 2 <= N <= PMAX and N % 2 == 0
        and nprog in (1, 2) and V_l % nprog == 0 and (V_l // nprog) >= 2 and (V_l // nprog) % 2 == 0
        and tuple(vocab_start.shape) == (1, 1),
        f"lm_head_argmax_direct: x {tuple(x.shape)}, w {tuple(w.shape)}, vs {tuple(vocab_start.shape)}, nprog={nprog}",
    )
    NK = H // PMAX
    V_p = V_l // nprog
    v_core0 = pid * V_p
    blocks = [(b0, min(PMAX, V_p - b0)) for b0 in range(0, V_p, PMAX)]
    NB = len(blocks)
    nring = min(4, NB)

    bf16, f32 = nl.bfloat16, nl.float32
    tens, vec, act = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar

    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    _ld(x_sb, x, "st")

    w_raw = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(nring)]

    def load_blk(b):
        b0, vr = blocks[b]
        _ld(w_raw[b % nring][0:vr, :], w.ap(pattern=[[H, vr], [1, H]], offset=(v_core0 + b0) * H), "st")

    for b in range(nring):
        load_blk(b)

    xT_sb = _transpose_x_sb(x_sb, N, NK)
    st = _make_argmax_state(N, PSUM_FMAX)

    wT = [nl.ndarray((PMAX, NK, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    ps_bufs = [nl.ndarray((N, PMAX), dtype=f32, buffer=nl.psum) for _ in range(2)]
    lg_bufs = [nl.ndarray((N, PSUM_FMAX), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    def transpose_blk(b):
        _, vr = blocks[b]
        src = w_raw[b % nring]
        dst = wT[b % 2]
        for k0 in range(0, NK, TR_BANK):
            kn = min(TR_BANK, NK - k0)
            pt = nl.ndarray((PMAX, kn, vr), dtype=bf16, buffer=nl.psum)
            for kk in range(kn):
                ki = k0 + kk
                nisa.nc_transpose(dst=pt[:, kk, 0:vr], data=src[0:vr, ki * PMAX:(ki + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=dst[:, k0:k0 + kn, 0:vr], src=pt,
                             engine=vec if (k0 // TR_BANK) % 2 == 0 else act)
        if b + nring < NB:
            load_blk(b + nring)

    transpose_blk(0)
    for b in range(NB):
        if b + 1 < NB:
            transpose_blk(b + 1)
        b0, vr = blocks[b]
        slot = b % 2
        wt_b = wT[slot]
        for k in range(NK):
            nisa.nc_matmul(dst=ps_bufs[slot][:, 0:vr], stationary=xT_sb[:, k, 0:N],
                           moving=wt_b[:, k, 0:vr], accumulate=(k > 0))
        ci = b // 4
        bi = b % 4
        n_in_chunk = min(4, NB - ci * 4)
        lg_cur = lg_bufs[ci % 2]
        nisa.tensor_copy(dst=lg_cur[:, bi * PMAX:bi * PMAX + vr], src=ps_bufs[slot][:, 0:vr],
                         engine=act if slot == 0 else vec)
        if bi == n_in_chunk - 1:
            cw = bi * PMAX + vr
            _argmax_tile_update(lg_cur, cw, v_core0 + ci * PSUM_FMAX, ci, st)

    return _argmax_finish_lnc2(st["best_v"], st["best_i"], vocab_start, N, nprog, pid)


# ============================================================================================= local_topk core body
def _local_topk_wt_core(x, w_t, vocab_start, *, k_pad: int, v_tile: int, nring_max: int, q_sched: tuple):
    """Streaming pre-transposed `w_t [H, V_l]` bf16 -> per-tile exact top-`k_pad` candidate tensors
    `(cand_v [N, nprog * NT * k_pad] fp32, cand_i [N, nprog * NT * k_pad] int32)` with `vocab_start` added.
    ZERO `nc_n_gather`, ZERO `sendrecv`, ZERO `core_barrier` — each LNC2 core writes strictly disjoint columns."""
    N, H = x.shape
    Hw, V_l = w_t.shape
    nprog, pid = _prog()
    kernel_assert(
        Hw == H and H % PMAX == 0 and H >= PMAX and 2 <= N <= PMAX and N % 2 == 0
        and nprog in (1, 2) and V_l % nprog == 0 and k_pad % 8 == 0 and k_pad >= 8
        and tuple(vocab_start.shape) == (1, 1) and v_tile % PSUM_FMAX == 0,
        f"lm_head_local_topk: x {tuple(x.shape)}, w_t {tuple(w_t.shape)}, vs {tuple(vocab_start.shape)}, k={k_pad}",
    )
    NK = H // PMAX
    V_p = V_l // nprog
    v_core0 = pid * V_p
    tiles = [(c0, min(v_tile, V_p - c0)) for c0 in range(0, V_p, v_tile)]
    NT = len(tiles)
    min_cw = tiles[-1][1]
    kernel_assert(min_cw >= k_pad and min_cw % 8 == 0 and V_p % 8 == 0,
                  f"lm_head_local_topk: tail cw={min_cw} must be >= k_pad={k_pad} and multiple of 8")
    items = [(ti, k) for ti in range(NT) for k in range(NK)]
    n_items = len(items)
    nring = min(nring_max, n_items)
    nb_max = v_tile // PSUM_FMAX
    n_ps_sets = 1 if nb_max >= 4 else 2
    nr8 = k_pad // 8
    M_core = NT * k_pad
    M_tot = nprog * M_core

    bf16, f32, i32, u32 = nl.bfloat16, nl.float32, nl.int32, nl.uint32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    st_dma, oob_err = nisa.dge_mode.none, nisa.oob_mode.error
    nq = len(q_sched)

    out_v = nl.ndarray((N, M_tot), dtype=f32, buffer=nl.shared_hbm)
    out_i = nl.ndarray((N, M_tot), dtype=i32, buffer=nl.shared_hbm)

    x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    _ld(x_sb, x, "st")

    vs_1 = nl.ndarray((N, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs_1, src=vocab_start.ap(pattern=[[0, N], [1, 1]], offset=0),
                  dge_mode=st_dma, oob_mode=oob_err)
    vs_sb = vs_1.broadcast(1, k_pad)

    w_ring = [nl.ndarray((PMAX, v_tile), dtype=bf16, buffer=nl.sbuf) for _ in range(nring)]

    def load_w(idx):
        ti, k = items[idx]
        c0, cw = tiles[ti]
        _ld(
            w_ring[idx % nring][:, 0:cw],
            w_t.ap(pattern=[[V_l, PMAX], [1, cw]], offset=k * PMAX * V_l + v_core0 + c0),
            q_sched[idx % nq],
        )

    for idx in range(nring):
        load_w(idx)

    xT_sb = _transpose_x_sb(x_sb, N, NK)

    ps_sets = [[nl.ndarray((N, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(nb_max)]
               for _ in range(n_ps_sets)]
    lg_bufs = [nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    work_b = nl.ndarray((N, v_tile), dtype=f32, buffer=nl.sbuf)
    v8 = nl.ndarray((N, 8), dtype=f32, buffer=nl.sbuf)
    i8 = nl.ndarray((N, 8), dtype=u32, buffer=nl.sbuf)
    tv_bufs = [nl.ndarray((N, k_pad), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    tif_buf = nl.ndarray((N, k_pad), dtype=f32, buffer=nl.sbuf)
    ti_bufs = [nl.ndarray((N, k_pad), dtype=i32, buffer=nl.sbuf) for _ in range(2)]

    for idx in range(n_items):
        ti, k = items[idx]
        c0, cw = tiles[ti]
        ps_cur = ps_sets[ti % n_ps_sets]
        lg_cur = lg_bufs[ti % 2]
        w_cur = w_ring[idx % nring]
        nb = (cw + PSUM_FMAX - 1) // PSUM_FMAX
        is_last_k = (k == NK - 1)

        for b in range(nb):
            b0 = b * PSUM_FMAX
            bw = min(PSUM_FMAX, cw - b0)
            nisa.nc_matmul(dst=ps_cur[b][:, 0:bw], stationary=xT_sb[:, k, 0:N],
                           moving=w_cur[:, b0:b0 + bw], accumulate=(k > 0))
            if is_last_k:
                nisa.tensor_copy(dst=lg_cur[:, b0:b0 + bw], src=ps_cur[b][:, 0:bw],
                                 engine=vec if b % 2 == 0 else act)
        if idx + nring < n_items:
            load_w(idx + nring)
        if is_last_k:
            tv = tv_bufs[ti % 2]
            ti_i = ti_bufs[ti % 2]
            cur_src, cur_dst = lg_cur, work_b
            for r in range(nr8):
                nisa.max8(dst=v8, src=cur_src[:, 0:cw])
                nisa.nc_match_replace8(dst=cur_dst[:, 0:cw], data=cur_src[:, 0:cw], vals=v8, imm=NEG, dst_idx=i8)
                nisa.tensor_copy(dst=tv[:, r * 8:(r + 1) * 8], src=v8, engine=vec)
                nisa.tensor_copy(dst=tif_buf[:, r * 8:(r + 1) * 8], src=i8, engine=vec)
                cur_src, cur_dst = cur_dst, cur_src
            nisa.tensor_scalar(dst=tif_buf, data=tif_buf, op0=nl.add, operand0=float(v_core0 + c0), engine=vec)
            nisa.tensor_copy(dst=ti_i, src=tif_buf, engine=vec)
            nisa.tensor_tensor(dst=ti_i, data1=ti_i, data2=vs_sb, op=nl.add, engine=vec)
            col_off = pid * M_core + ti * k_pad
            nisa.dma_copy(dst=out_v.ap(pattern=[[M_tot, N], [1, k_pad]], offset=col_off),
                          src=tv, dge_mode=st_dma, oob_mode=oob_err)
            nisa.dma_copy(dst=out_i.ap(pattern=[[M_tot, N], [1, k_pad]], offset=col_off),
                          src=ti_i, dge_mode=st_dma, oob_mode=oob_err)

    return out_v, out_i


# ============================================================================================= B03 distinct top-level entries
def lm_head_argmax_wt_v2048(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` (`w_t [H, V_l]`, `V_TILE=2048`, 8-deep static `dge_mode=none`)."""
    return _argmax_wt_core(x, w_t, vocab_start, v_tile=2048, nring_max=8, q_sched=("st",))


def lm_head_argmax_wt_v2048_hw(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` (`w_t [H, V_l]`, `V_TILE=2048`, 8-deep dual-queue HWDGE `sync`/`scalar`)."""
    return _argmax_wt_core(x, w_t, vocab_start, v_tile=2048, nring_max=8, q_sched=("sp", "aq"))


def lm_head_argmax_wt_v2048_mix(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` (`w_t [H, V_l]`, `V_TILE=2048`, 8-deep 3-queue `none`/`sync`/`scalar`)."""
    return _argmax_wt_core(x, w_t, vocab_start, v_tile=2048, nring_max=8, q_sched=("st", "sp", "aq"))


def lm_head_argmax_wt_v1024(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` (`w_t [H, V_l]`, `V_TILE=1024`, 8-deep static `dge_mode=none`, 2x2 PSUM)."""
    return _argmax_wt_core(x, w_t, vocab_start, v_tile=1024, nring_max=8, q_sched=("st",))


def lm_head_argmax_wt_v512(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` (`w_t [H, V_l]`, `V_TILE=512`, 8-deep static `dge_mode=none`, 2x1 PSUM)."""
    return _argmax_wt_core(x, w_t, vocab_start, v_tile=512, nring_max=8, q_sched=("st",))


def lm_head_argmax_direct(x, w, vocab_start):
    """Fused LNC2 BF16 `lm_head_argmax` on direct `w [V_l, H]` (zero weight layout change, contiguous bursts)."""
    return _argmax_direct_core(x, w, vocab_start)


def lm_head_local_topk_wt_k24(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_local_topk` candidate extractor (`w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=24`)."""
    return _local_topk_wt_core(x, w_t, vocab_start, k_pad=24, v_tile=2048, nring_max=8, q_sched=("st",))


def lm_head_local_topk_wt_k32(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_local_topk` candidate extractor (`w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=32`)."""
    return _local_topk_wt_core(x, w_t, vocab_start, k_pad=32, v_tile=2048, nring_max=8, q_sched=("st",))


def lm_head_local_topk_wt_k64(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_local_topk` candidate extractor (`w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=64`)."""
    return _local_topk_wt_core(x, w_t, vocab_start, k_pad=64, v_tile=2048, nring_max=8, q_sched=("st",))


def lm_head_local_topk_wt_k64_mix(x, w_t, vocab_start):
    """Fused LNC2 BF16 `lm_head_local_topk` candidate extractor (`w_t [H, V_l]`, `V_TILE=2048`, `K_PAD=64`, 3-queue)."""
    return _local_topk_wt_core(x, w_t, vocab_start, k_pad=64, v_tile=2048, nring_max=8, q_sched=("st", "sp", "aq"))
