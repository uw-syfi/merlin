"""Decode-only NKI kernels for sharded QSA post-attention LSE merge, gate, and `o_proj` (`qsa_sharded.decode_back`).

Plain NKI functions (`qsa_decode_back.py` wraps each with `wrap_nki(nki.jit(...))` and appends a source hash to
`__qualname__`; every specialization is a distinct top-level `def` to satisfy B03 NEFF cache uniqueness).

Two collective architectures supported at `kv_shards = 2` (plus drop-in post-`rs` for any `kv_shards`):

1. Drop-in 2-collective path (`rs_fused`, keeps existing `ag_kv(m)` + `rs_kv(pack)` untouched):
   - `qsa_dec_scale_pack_s2(m_all, m, l, o)` -> `pack [2 * R, hl, 264]` fp32:
       Replaces XLA `amax + exp(m - M) + o*sc + l*sc + zeros + cat + permute(1, 0, 2, 3).contiguous()` with ONE
       LNC2 kernel (core `pid` packs target shard `pid`'s `hl` heads, ~405 KB DMA/core).
   - `qsa_dec_div_gate[_scaled](r, gate[, v_scale])` -> `y [R, hl * 256]` bf16:
       Fused `r[..., :256] / clamp_min(r[..., 256:257], 1e-30) * v_scale -> bf16 -> * sigmoid(gate) -> bf16`.
   - `qsa_dec_div_gate_oproj[_scaled][_wt](r, gate, o_w[, v_scale])` -> `out [R, N_out]` bf16:
       Full fused post-`rs` epilogue + `o_proj` BF16 GEMM (never materializes intermediate `y [R, hl*256]` to HBM;
       splits `N_out` 50/50 across LNC2 with 0 `sendrecv`/barrier). Default reads `w["o_proj"] [N_out, K_in]` directly
       with zero weight-layout change; `_wt` reads pre-transposed `o_proj_t [K_in, N_out]` for silicon A/B.

2. Single-collective path (`ag1_fused` / `a2a_fused`, kills `ag_kv(m)` completely at `kv_shards = 2`):
   - `qsa_dec_pack_olm_s2(o, stats)` -> `olm [2, R, hl, 264]` fp32:
       Packs `(o [R, 2*hl, 256], stats [2, R*2*hl])` into target-shard-major `[o (256) | l (1) | m (1) | 0 (6)]`
       for ONE `ag_kv(olm)` (`[4, R, hl, 264]`) or ONE `a2a_kv(olm)` (`[2, R, hl, 264]`).
   - `qsa_dec_merge_gate[_scaled][_a2a]_s2(olm, gate[, kv_shard][, v_scale])` -> `y [R, hl * 256]` bf16:
       Exact 2-shard LSE merge (`M = max(m0, m1)`, `w_k = exp(m_k - M) * v_scale / clamp_min(sum l_k*exp, 1e-30)`)
       + bf16 rounding + `* sigmoid(gate) -> bf16` in ONE LNC2 kernel.
   - `qsa_dec_merge_gate_oproj[_scaled][_wt][_a2a]_s2(olm, gate, o_w[, kv_shard][, v_scale])` -> `out [R, N_out]` bf16:
       Full 1-collective fused LSE merge + `sigmoid(gate)` + `o_proj` in ONE LNC2 kernel (zero intermediate HBM!).

3. Standalone NKI `o_proj` attribution entries (`qsa_dec_oproj_nki`, `qsa_dec_oproj_nki_wt`) for silicon A/B.

Neuron SDK 2.33 / Trainium2 invariants (`docs/NEURON_SDK_233_BUGS.md`):
  - B01/B02: zero `nc_n_gather`.
  - B03: distinct top-level `def` per specialization (no closures).
  - B04/B14/B15: one accumulation group per PSUM bank at offset 0; transposes and matmuls in separate PSUM tiles;
    even column stride `Re = R + (R % 2)` on bf16 `nc_transpose` PSUM; zero `nl.fori_loop`; zero mixed arith+bitwise
    `tensor_scalar`/`scalar_tensor_tensor`; zero `.view()` on `dst=`; zero `nl.power`; zero `vector_offset`.
  - B07: every DMA uses explicit `oob_mode=nisa.oob_mode.error`; runtime `kv_shard` clamped to `[0, 1]` in SBUF.
  - B08: identical static work on LNC2 programs 0 and 1, disjoint outputs (zero `core_barrier`, zero `sendrecv`).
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
HD = 256
E_PACK = HD + 8  # 264 fp32 (1056 B, 32-byte aligned rows; matches qsa_sharded._merge)
PSUM_FMAX = 512  # fp32 columns per 2 KiB PSUM bank
TR_BANK = 8      # bf16 [128, 128] transposes per 2 KiB PSUM bank
DEN_EPS = 1.0e-30


def _prog():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, pid


def _load_vscale(v_scale, Rp: int, scaled: bool):
    """Broadcast `[1, 1]` fp32 `v_scale` to `(Rp, 1)` fp32 in SBUF when `scaled` is True, else None."""
    if not scaled:
        return None
    kernel_assert(tuple(v_scale.shape) == (1, 1), f"v_scale must be [1, 1], got {tuple(v_scale.shape)}")
    vs_sb = nl.ndarray((Rp, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs_sb, src=v_scale.ap(pattern=[[0, Rp], [1, 1]], offset=0),
                  dge_mode=nisa.dge_mode.none, oob_mode=nisa.oob_mode.error)
    return vs_sb


def _load_shard_pair(kv_shard):
    """Load `kv_shard [1, 1]` int32, clamp to `[0, 1]` (B07), return dedicated `(1, 1)` SBUF offsets `(s, s + 2)`."""
    kernel_assert(tuple(kv_shard.shape) == (1, 1), f"kv_shard must be [1, 1], got {tuple(kv_shard.shape)}")
    i32 = nl.int32
    vec = nisa.engine.vector
    raw = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=kv_shard[0:1, 0:1], dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync, oob_mode=nisa.oob_mode.error)
    nisa.tensor_scalar(dst=raw, data=raw, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=1, engine=vec)
    off0 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    off1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off0, src=raw, engine=vec)
    nisa.tensor_scalar(dst=off1, data=raw, op0=nl.add, operand0=2, engine=vec)
    return off0, off1


# ============================================================================================= pre-collective packs
def _pack_olm_s2(o, stats):
    """Pack `(o [R, 2*hl, 256], stats [2, R*2*hl])` fp32 -> `olm [2, R, hl, 264]` fp32 (`[o | l | m | 0x6]`)
    in target-shard-major order for ONE `ag_kv(olm)` or ONE `a2a_kv(olm)` at `kv_shards = 2`."""
    R, H, D = o.shape
    nprog, pid = _prog()
    kernel_assert(D == HD and H % 2 == 0 and 1 <= R <= PMAX and tuple(stats.shape) == (2, R * H),
                  f"qsa_dec_pack_olm_s2: o {tuple(o.shape)}, stats {tuple(stats.shape)}")
    kernel_assert(nprog in (1, 2), f"qsa_dec_pack_olm_s2: nprog={nprog}")
    hl = H // 2
    f32 = nl.float32
    vec = nisa.engine.vector
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    olm = nl.ndarray((2, R, hl, E_PACK), dtype=f32, buffer=nl.shared_hbm)
    o_sb = nl.ndarray((R, hl, HD), dtype=f32, buffer=nl.sbuf)
    m_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    l_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    out_sb = nl.ndarray((R, hl, E_PACK), dtype=f32, buffer=nl.sbuf)

    shards = (pid,) if nprog == 2 else (0, 1)
    for s in shards:
        h0 = s * hl
        nisa.dma_copy(dst=o_sb, src=o.ap(pattern=[[H * HD, R], [HD, hl], [1, HD]], offset=h0 * HD),
                      dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=m_sb, src=stats.ap(pattern=[[H, R], [1, hl]], offset=h0),
                      dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=l_sb, src=stats.ap(pattern=[[H, R], [1, hl]], offset=R * H + h0),
                      dge_mode=st, oob_mode=oob_err)
        nisa.memset(dst=out_sb, value=0.0, engine=vec)
        for h in range(hl):
            nisa.tensor_copy(dst=out_sb[:, h, 0:HD], src=o_sb[:, h, :], engine=vec)
            nisa.tensor_copy(dst=out_sb[:, h, HD:HD + 1], src=l_sb[:, h:h + 1], engine=vec)
            nisa.tensor_copy(dst=out_sb[:, h, HD + 1:HD + 2], src=m_sb[:, h:h + 1], engine=vec)
        nisa.dma_copy(
            dst=olm.ap(pattern=[[hl * E_PACK, R], [E_PACK, hl], [1, E_PACK]], offset=s * R * hl * E_PACK),
            src=out_sb, dge_mode=st, oob_mode=oob_err,
        )
    return olm


def _scale_pack_s2(m_all, m, l, o):
    """Pre-`rs_kv` fused scale + pack for existing 2-collective `_merge` at `kv_shards = 2`:
    `m_all [2*R, H]`, `m [R, H]`, `l [R, H]`, `o [R, H, 256]` fp32 -> `pack [2*R, hl, 264]` fp32."""
    R, H, D = o.shape
    nprog, pid = _prog()
    kernel_assert(D == HD and H % 2 == 0 and 1 <= R <= PMAX
                  and tuple(m_all.shape) == (2 * R, H) and tuple(m.shape) == (R, H) and tuple(l.shape) == (R, H),
                  f"qsa_dec_scale_pack_s2: m_all {tuple(m_all.shape)}, m {tuple(m.shape)}, o {tuple(o.shape)}")
    kernel_assert(nprog in (1, 2), f"qsa_dec_scale_pack_s2: nprog={nprog}")
    hl = H // 2
    f32 = nl.float32
    vec = nisa.engine.vector
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    pack = nl.ndarray((2 * R, hl, E_PACK), dtype=f32, buffer=nl.shared_hbm)
    m0_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    m1_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    mo_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    lo_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    o_sb = nl.ndarray((R, hl, HD), dtype=f32, buffer=nl.sbuf)
    M_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    diff_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    sc_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    lsc_sb = nl.ndarray((R, hl), dtype=f32, buffer=nl.sbuf)
    out_sb = nl.ndarray((R, hl, E_PACK), dtype=f32, buffer=nl.sbuf)

    shards = (pid,) if nprog == 2 else (0, 1)
    for s in shards:
        h0 = s * hl
        nisa.dma_copy(dst=m0_sb, src=m_all.ap(pattern=[[H, R], [1, hl]], offset=h0), dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=m1_sb, src=m_all.ap(pattern=[[H, R], [1, hl]], offset=R * H + h0),
                      dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=mo_sb, src=m.ap(pattern=[[H, R], [1, hl]], offset=h0), dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=lo_sb, src=l.ap(pattern=[[H, R], [1, hl]], offset=h0), dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=o_sb, src=o.ap(pattern=[[H * HD, R], [HD, hl], [1, HD]], offset=h0 * HD),
                      dge_mode=st, oob_mode=oob_err)
        nisa.tensor_tensor(dst=M_sb, data1=m0_sb, data2=m1_sb, op=nl.maximum, engine=vec)
        nisa.tensor_tensor(dst=diff_sb, data1=mo_sb, data2=M_sb, op=nl.subtract, engine=vec)
        nisa.activation(dst=sc_sb, op=nl.exp, data=diff_sb)
        nisa.tensor_tensor(dst=lsc_sb, data1=lo_sb, data2=sc_sb, op=nl.multiply, engine=vec)
        nisa.memset(dst=out_sb, value=0.0, engine=vec)
        for h in range(hl):
            nisa.tensor_scalar(dst=out_sb[:, h, 0:HD], data=o_sb[:, h, :], op0=nl.multiply,
                               operand0=sc_sb[:, h:h + 1], engine=vec)
            nisa.tensor_copy(dst=out_sb[:, h, HD:HD + 1], src=lsc_sb[:, h:h + 1], engine=vec)
        nisa.dma_copy(
            dst=pack.ap(pattern=[[hl * E_PACK, R], [E_PACK, hl], [1, E_PACK]], offset=s * R * hl * E_PACK),
            src=out_sb, dge_mode=st, oob_mode=oob_err,
        )
    return pack


# ============================================================================================= in-SBUF compute helpers
def _compute_div_gate_sb(r_sb, gate_sb, vs_sb, Rp: int, hl: int):
    """`r_sb (Rp, hl, E_PACK)` fp32 + `gate_sb (Rp, hl*256)` bf16 -> `y_sb (Rp, hl*256)` bf16:
    exact `(r[..., :256] / clamp_min(r[..., 256:257], 1e-30) * vs).to(bf16) * sigmoid(gate) -> bf16`."""
    f32, bf16 = nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    K_in = hl * HD

    den = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    for h in range(hl):
        nisa.tensor_copy(dst=den[:, h:h + 1], src=r_sb[:, h, HD:HD + 1], engine=vec)
    nisa.tensor_scalar(dst=den, data=den, op0=nl.maximum, operand0=DEN_EPS, engine=vec)
    inv_den = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv_den, data=den)
    if vs_sb is not None:
        nisa.tensor_scalar(dst=inv_den, data=inv_den, op0=nl.multiply, operand0=vs_sb, engine=vec)

    # ScalarE sigmoid(gate) runs concurrently with VectorE per-head division
    sig_sb = nl.ndarray((Rp, K_in), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sig_sb, op=nl.sigmoid, data=gate_sb)

    attn_b = nl.ndarray((Rp, hl, HD), dtype=bf16, buffer=nl.sbuf)
    for h in range(hl):
        nisa.tensor_scalar(dst=attn_b[:, h, :], data=r_sb[:, h, 0:HD], op0=nl.multiply,
                           operand0=inv_den[:, h:h + 1], engine=vec)

    y_sb = nl.ndarray((Rp, K_in), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=y_sb, data1=attn_b.reshape((Rp, K_in)), data2=sig_sb, op=nl.multiply, engine=vec)
    return y_sb


def _compute_merge_gate_sb(s0_sb, s1_sb, gate_sb, vs_sb, Rp: int, hl: int):
    """2-shard `(s0_sb, s1_sb) (Rp, hl, E_PACK)` fp32 + `gate_sb (Rp, hl*256)` bf16 -> `y_sb (Rp, hl*256)` bf16:
    exact 2-shard LSE merge (`o_k * exp(m_k - M)` / `clamp_min(sum l_k * exp, 1e-30)` * vs -> bf16) * sigmoid(gate)."""
    f32, bf16 = nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    K_in = hl * HD

    l0 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    m0 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    l1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    m1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    for h in range(hl):
        nisa.tensor_copy(dst=l0[:, h:h + 1], src=s0_sb[:, h, HD:HD + 1], engine=vec)
        nisa.tensor_copy(dst=m0[:, h:h + 1], src=s0_sb[:, h, HD + 1:HD + 2], engine=vec)
        nisa.tensor_copy(dst=l1[:, h:h + 1], src=s1_sb[:, h, HD:HD + 1], engine=vec)
        nisa.tensor_copy(dst=m1[:, h:h + 1], src=s1_sb[:, h, HD + 1:HD + 2], engine=vec)

    M_sb = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=M_sb, data1=m0, data2=m1, op=nl.maximum, engine=vec)
    d0 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    d1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=d0, data1=m0, data2=M_sb, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=d1, data1=m1, data2=M_sb, op=nl.subtract, engine=vec)

    sc0 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    sc1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sc0, op=nl.exp, data=d0)
    nisa.activation(dst=sc1, op=nl.exp, data=d1)

    # ScalarE sigmoid(gate) right after tiny (Rp, hl) exp calls while VectorE computes den & inv_den
    sig_sb = nl.ndarray((Rp, K_in), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sig_sb, op=nl.sigmoid, data=gate_sb)

    den = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    den1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=den, data1=l0, data2=sc0, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=den1, data1=l1, data2=sc1, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=den, data1=den, data2=den1, op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=den, data=den, op0=nl.maximum, operand0=DEN_EPS, engine=vec)

    inv_den = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv_den, data=den)
    if vs_sb is not None:
        nisa.tensor_scalar(dst=inv_den, data=inv_den, op0=nl.multiply, operand0=vs_sb, engine=vec)

    # Fold inv_den into sc0/sc1 (both <= 1e30, normal fp32; 0.0 * 1e30 == 0.0 on empty rows)
    w0 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    w1 = nl.ndarray((Rp, hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=w0, data1=sc0, data2=inv_den, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=w1, data1=sc1, data2=inv_den, op=nl.multiply, engine=vec)

    attn_b = nl.ndarray((Rp, hl, HD), dtype=bf16, buffer=nl.sbuf)
    tmp0 = nl.ndarray((Rp, HD), dtype=f32, buffer=nl.sbuf)
    tmp1 = nl.ndarray((Rp, HD), dtype=f32, buffer=nl.sbuf)
    for h in range(hl):
        nisa.tensor_scalar(dst=tmp0, data=s0_sb[:, h, 0:HD], op0=nl.multiply, operand0=w0[:, h:h + 1], engine=vec)
        nisa.scalar_tensor_tensor(dst=tmp1, data=s1_sb[:, h, 0:HD], op0=nl.multiply, operand0=w1[:, h:h + 1],
                                  op1=nl.add, operand1=tmp0)
        nisa.tensor_copy(dst=attn_b[:, h, :], src=tmp1, engine=vec)

    y_sb = nl.ndarray((Rp, K_in), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=y_sb, data1=attn_b.reshape((Rp, K_in)), data2=sig_sb, op=nl.multiply, engine=vec)
    return y_sb


def _transpose_y_sb(y_sb, R: int, NK: int):
    """Transpose `y_sb (R, NK * 128)` bf16 -> `yT_sb (128, NK, R)` bf16 with even PSUM stride `Re` (B14)."""
    bf16 = nl.bfloat16
    tens, vec = nisa.engine.tensor, nisa.engine.vector
    Re = R + (R % 2)
    CT = min(NK, (2 * PSUM_FMAX) // Re)
    yT_sb = nl.ndarray((PMAX, NK, R), dtype=bf16, buffer=nl.sbuf)
    for c0 in range(0, NK, CT):
        cn = min(CT, NK - c0)
        tp = nl.ndarray((PMAX, CT, Re), dtype=bf16, buffer=nl.psum)
        for c in range(cn):
            ki = c0 + c
            nisa.nc_transpose(dst=tp[:, c, 0:R], data=y_sb[:, ki * PMAX:(ki + 1) * PMAX], engine=tens)
        nisa.tensor_copy(dst=yT_sb[:, c0:c0 + cn, 0:R], src=tp[:, 0:cn, 0:R], engine=vec)
    return yT_sb


def _oproj_direct_prefetch(o_w, K_in: int, Np: int, n0: int):
    """Allocate `w_raw` ring and prefetch the initial blocks of direct `o_w [N_out, K_in]` bf16 (`dge_mode=none`)."""
    NB = Np // PMAX
    nring = min(4 if K_in <= 1536 else 3, NB)
    w_raw = [nl.ndarray((PMAX, K_in), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(nring)]
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    def load_blk(b):
        nisa.dma_copy(
            dst=w_raw[b % nring],
            src=o_w.ap(pattern=[[K_in, PMAX], [1, K_in]], offset=(n0 + b * PMAX) * K_in),
            dge_mode=st, oob_mode=oob_err,
        )

    for b in range(nring):
        load_blk(b)
    return NB, nring, w_raw, load_blk


def _oproj_direct_run(yT_sb, out, NB: int, nring: int, w_raw, load_blk, R: int, NK: int, N_out: int, n0: int):
    """Stream direct `o_w [N_out, K_in]` blocks -> in-SBUF TensorE transpose -> `yT^T @ wT` -> `out[:, n0:n0+Np]`.
    Uses 4-block (`512`-col) double-buffered `out_bufs` so output HBM stores overlap remaining matmuls."""
    bf16, f32 = nl.bfloat16, nl.float32
    tens, vec, act = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    wT = [nl.ndarray((PMAX, NK, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    ps_bufs = [nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum) for _ in range(2)]
    out_bufs = [nl.ndarray((R, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    def transpose_blk(b):
        src = w_raw[b % nring]
        dst = wT[b % 2]
        for k0 in range(0, NK, TR_BANK):
            kn = min(TR_BANK, NK - k0)
            pt = nl.ndarray((PMAX, kn, PMAX), dtype=bf16, buffer=nl.psum)
            for kk in range(kn):
                ki = k0 + kk
                nisa.nc_transpose(dst=pt[:, kk, :], data=src[:, ki * PMAX:(ki + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=dst[:, k0:k0 + kn, :], src=pt,
                             engine=vec if (k0 // TR_BANK) % 2 == 0 else act)
        if b + nring < NB:
            load_blk(b + nring)

    transpose_blk(0)
    for b in range(NB):
        if b + 1 < NB:
            transpose_blk(b + 1)
        slot = b % 2
        wt_b = wT[slot]
        for k in range(NK):
            nisa.nc_matmul(dst=ps_bufs[slot], stationary=yT_sb[:, k, 0:R],
                           moving=wt_b[:, k, :], accumulate=(k > 0))
        ci = b // 4
        bi = b % 4
        n_in_chunk = min(4, NB - ci * 4)
        nisa.tensor_copy(dst=out_bufs[ci % 2][:, bi * PMAX:(bi + 1) * PMAX], src=ps_bufs[slot],
                         engine=act if slot == 0 else vec)
        if bi == n_in_chunk - 1:
            cw = n_in_chunk * PMAX
            nisa.dma_copy(
                dst=out.ap(pattern=[[N_out, R], [1, cw]], offset=n0 + ci * PSUM_FMAX),
                src=out_bufs[ci % 2][:, 0:cw], dge_mode=st, oob_mode=oob_err,
            )


def _oproj_wt_prefetch(o_w_t, NK: int, N_out: int, Np: int, n0: int):
    """Allocate 6-deep `w_ring` and prefetch initial tiles of pre-transposed `o_w_t [K_in, N_out]` bf16."""
    chunks = [(c0, min(PSUM_FMAX, Np - c0)) for c0 in range(0, Np, PSUM_FMAX)]
    items = [(ci, k) for ci in range(len(chunks)) for k in range(NK)]
    n_items = len(items)
    nring = min(6, n_items)
    w_ring = [nl.ndarray((PMAX, PSUM_FMAX), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(nring)]
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    def load_w(idx):
        ci, k = items[idx]
        c0, cw = chunks[ci]
        nisa.dma_copy(
            dst=w_ring[idx % nring][:, 0:cw],
            src=o_w_t.ap(pattern=[[N_out, PMAX], [1, cw]], offset=k * PMAX * N_out + n0 + c0),
            dge_mode=st, oob_mode=oob_err,
        )

    for idx in range(nring):
        load_w(idx)
    return chunks, items, nring, w_ring, load_w


def _oproj_wt_run(yT_sb, out, chunks, items, nring: int, w_ring, load_w, R: int, NK: int, N_out: int, n0: int):
    """Stream pre-transposed `o_w_t [K_in, N_out]` (zero weight transposes) into 2 alternating PSUM banks."""
    bf16, f32 = nl.bfloat16, nl.float32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    ps_bufs = [nl.ndarray((R, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2)]
    out_bufs = [nl.ndarray((R, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    n_items = len(items)

    for idx in range(n_items):
        ci, k = items[idx]
        c0, cw = chunks[ci]
        slot = ci % 2
        nisa.nc_matmul(dst=ps_bufs[slot][:, 0:cw], stationary=yT_sb[:, k, 0:R],
                       moving=w_ring[idx % nring][:, 0:cw], accumulate=(k > 0))
        if idx + nring < n_items:
            load_w(idx + nring)
        if k == NK - 1:
            nisa.tensor_copy(dst=out_bufs[slot][:, 0:cw], src=ps_bufs[slot][:, 0:cw],
                             engine=act if slot == 0 else vec)
            nisa.dma_copy(dst=out.ap(pattern=[[N_out, R], [1, cw]], offset=n0 + c0),
                          src=out_bufs[slot][:, 0:cw], dge_mode=st, oob_mode=oob_err)


# ============================================================================================= core kernel bodies
def _div_gate(r, gate, v_scale, *, scaled: bool):
    """Fused post-`rs` `div + sigmoid(gate)` -> `y [R, hl*256]` bf16 (LNC2 splits rows `Rp = R // nprog`)."""
    R, hl, E = r.shape
    nprog, pid = _prog()
    K_in = hl * HD
    kernel_assert(E == E_PACK and tuple(gate.shape) == (R, hl, HD) and R % nprog == 0 and 1 <= R // nprog <= PMAX,
                  f"qsa_dec_div_gate: r {tuple(r.shape)}, gate {tuple(gate.shape)}, nprog={nprog}")
    Rp = R // nprog
    r0 = pid * Rp
    f32, bf16 = nl.float32, nl.bfloat16
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    y_out = nl.ndarray((R, K_in), dtype=bf16, buffer=nl.shared_hbm)
    r_sb = nl.ndarray((Rp, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((Rp, K_in), dtype=bf16, buffer=nl.sbuf)
    gate_2d = gate.reshape((R, K_in))
    nisa.dma_copy(dst=r_sb, src=r.ap(pattern=[[hl * E_PACK, Rp], [E_PACK, hl], [1, E_PACK]], offset=r0 * hl * E_PACK),
                  dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=gate_sb, src=gate_2d.ap(pattern=[[K_in, Rp], [1, K_in]], offset=r0 * K_in),
                  dge_mode=st, oob_mode=oob_err)
    vs_sb = _load_vscale(v_scale, Rp, scaled)
    y_sb = _compute_div_gate_sb(r_sb, gate_sb, vs_sb, Rp, hl)
    nisa.dma_copy(dst=y_out.ap(pattern=[[K_in, Rp], [1, K_in]], offset=r0 * K_in),
                  src=y_sb, dge_mode=st, oob_mode=oob_err)
    return y_out


def _div_gate_oproj(r, gate, o_w, v_scale, *, scaled: bool, wt: bool):
    """Fused post-`rs` `div + sigmoid(gate) + o_proj` -> `out [R, N_out]` bf16 (LNC2 splits `N_out`)."""
    R, hl, E = r.shape
    K_in = hl * HD
    NK = K_in // PMAX
    N_out = o_w.shape[1] if wt else o_w.shape[0]
    K_w = o_w.shape[0] if wt else o_w.shape[1]
    nprog, pid = _prog()
    kernel_assert(E == E_PACK and tuple(gate.shape) == (R, hl, HD) and K_w == K_in and 1 <= R <= PMAX,
                  f"qsa_dec_div_gate_oproj: r {tuple(r.shape)}, gate {tuple(gate.shape)}, o_w {tuple(o_w.shape)}")
    kernel_assert(N_out % (nprog * PMAX) == 0, f"qsa_dec_div_gate_oproj: N_out={N_out}, nprog={nprog}")
    Np = N_out // nprog
    n0 = pid * Np
    f32, bf16 = nl.float32, nl.bfloat16
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    out = nl.ndarray((R, N_out), dtype=bf16, buffer=nl.shared_hbm)
    r_sb = nl.ndarray((R, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((R, K_in), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=r_sb, src=r, dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=gate_sb, src=gate.reshape((R, K_in)), dge_mode=st, oob_mode=oob_err)
    vs_sb = _load_vscale(v_scale, R, scaled)

    # Prefetch initial o_proj weight blocks underneath div + sigmoid(gate) + yT compute
    if wt:
        chunks, items, nring, w_ring, load_w = _oproj_wt_prefetch(o_w, NK, N_out, Np, n0)
    else:
        NB, nring, w_raw, load_blk = _oproj_direct_prefetch(o_w, K_in, Np, n0)

    y_sb = _compute_div_gate_sb(r_sb, gate_sb, vs_sb, R, hl)
    yT_sb = _transpose_y_sb(y_sb, R, NK)

    if wt:
        _oproj_wt_run(yT_sb, out, chunks, items, nring, w_ring, load_w, R, NK, N_out, n0)
    else:
        _oproj_direct_run(yT_sb, out, NB, nring, w_raw, load_blk, R, NK, N_out, n0)
    return out


def _merge_gate_s2(olm, gate, kv_shard, v_scale, *, scaled: bool, a2a: bool):
    """Fused 1-collective 2-shard LSE merge + `sigmoid(gate)` -> `y [R, hl*256]` bf16 (LNC2 splits rows)."""
    nslab, R, hl, E = olm.shape
    nprog, pid = _prog()
    K_in = hl * HD
    SLAB_E = hl * E_PACK
    want_slabs = 2 if a2a else 4
    kernel_assert(nslab == want_slabs and E == E_PACK and tuple(gate.shape) == (R, hl, HD)
                  and R % nprog == 0 and 1 <= R // nprog <= PMAX,
                  f"qsa_dec_merge_gate_s2: olm {tuple(olm.shape)}, gate {tuple(gate.shape)}, a2a={a2a}")
    Rp = R // nprog
    r0 = pid * Rp
    f32, bf16 = nl.float32, nl.bfloat16
    st, hw, oob_err = nisa.dge_mode.none, nisa.dge_mode.hwdge, nisa.oob_mode.error

    y_out = nl.ndarray((R, K_in), dtype=bf16, buffer=nl.shared_hbm)
    s0_sb = nl.ndarray((Rp, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    s1_sb = nl.ndarray((Rp, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((Rp, K_in), dtype=bf16, buffer=nl.sbuf)
    olm_slabs = olm.reshape((nslab, R * SLAB_E))
    gate_2d = gate.reshape((R, K_in))
    if a2a:
        nisa.dma_copy(dst=s0_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, Rp], [E_PACK, hl], [1, E_PACK]], offset=r0 * SLAB_E),
                      dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=s1_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, Rp], [E_PACK, hl], [1, E_PACK]], offset=(R + r0) * SLAB_E),
                      dge_mode=st, oob_mode=oob_err)
    else:
        off0, off1 = _load_shard_pair(kv_shard)
        nisa.dma_copy(dst=s0_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, Rp], [E_PACK, hl], [1, E_PACK]], offset=r0 * SLAB_E,
                                       scalar_offset=off0, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync, oob_mode=oob_err)
        nisa.dma_copy(dst=s1_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, Rp], [E_PACK, hl], [1, E_PACK]], offset=r0 * SLAB_E,
                                       scalar_offset=off1, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar, oob_mode=oob_err)
    nisa.dma_copy(dst=gate_sb, src=gate_2d.ap(pattern=[[K_in, Rp], [1, K_in]], offset=r0 * K_in),
                  dge_mode=st, oob_mode=oob_err)
    vs_sb = _load_vscale(v_scale, Rp, scaled)
    y_sb = _compute_merge_gate_sb(s0_sb, s1_sb, gate_sb, vs_sb, Rp, hl)
    nisa.dma_copy(dst=y_out.ap(pattern=[[K_in, Rp], [1, K_in]], offset=r0 * K_in),
                  src=y_sb, dge_mode=st, oob_mode=oob_err)
    return y_out


def _merge_gate_oproj_s2(olm, gate, o_w, kv_shard, v_scale, *, scaled: bool, wt: bool, a2a: bool):
    """Fused 1-collective 2-shard LSE merge + `sigmoid(gate)` + `o_proj` -> `out [R, N_out]` bf16."""
    nslab, R, hl, E = olm.shape
    K_in = hl * HD
    NK = K_in // PMAX
    SLAB_E = hl * E_PACK
    N_out = o_w.shape[1] if wt else o_w.shape[0]
    K_w = o_w.shape[0] if wt else o_w.shape[1]
    want_slabs = 2 if a2a else 4
    nprog, pid = _prog()
    kernel_assert(nslab == want_slabs and E == E_PACK and tuple(gate.shape) == (R, hl, HD)
                  and K_w == K_in and 1 <= R <= PMAX,
                  f"qsa_dec_merge_gate_oproj_s2: olm {tuple(olm.shape)}, gate {tuple(gate.shape)}, "
                  f"o_w {tuple(o_w.shape)}, a2a={a2a}")
    kernel_assert(N_out % (nprog * PMAX) == 0, f"qsa_dec_merge_gate_oproj_s2: N_out={N_out}, nprog={nprog}")
    Np = N_out // nprog
    n0 = pid * Np
    f32, bf16 = nl.float32, nl.bfloat16
    st, hw, oob_err = nisa.dge_mode.none, nisa.dge_mode.hwdge, nisa.oob_mode.error

    out = nl.ndarray((R, N_out), dtype=bf16, buffer=nl.shared_hbm)
    s0_sb = nl.ndarray((R, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    s1_sb = nl.ndarray((R, hl, E_PACK), dtype=f32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((R, K_in), dtype=bf16, buffer=nl.sbuf)
    olm_slabs = olm.reshape((nslab, R * SLAB_E))
    if a2a:
        nisa.dma_copy(dst=s0_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, R], [E_PACK, hl], [1, E_PACK]], offset=0),
                      dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=s1_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, R], [E_PACK, hl], [1, E_PACK]], offset=R * SLAB_E),
                      dge_mode=st, oob_mode=oob_err)
    else:
        off0, off1 = _load_shard_pair(kv_shard)
        nisa.dma_copy(dst=s0_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, R], [E_PACK, hl], [1, E_PACK]], offset=0,
                                       scalar_offset=off0, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync, oob_mode=oob_err)
        nisa.dma_copy(dst=s1_sb,
                      src=olm_slabs.ap(pattern=[[SLAB_E, R], [E_PACK, hl], [1, E_PACK]], offset=0,
                                       scalar_offset=off1, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar, oob_mode=oob_err)
    nisa.dma_copy(dst=gate_sb, src=gate.reshape((R, K_in)), dge_mode=st, oob_mode=oob_err)
    vs_sb = _load_vscale(v_scale, R, scaled)

    # Prefetch initial o_proj weight blocks underneath LSE merge + sigmoid(gate) + yT compute
    if wt:
        chunks, items, nring, w_ring, load_w = _oproj_wt_prefetch(o_w, NK, N_out, Np, n0)
    else:
        NB, nring, w_raw, load_blk = _oproj_direct_prefetch(o_w, K_in, Np, n0)

    y_sb = _compute_merge_gate_sb(s0_sb, s1_sb, gate_sb, vs_sb, R, hl)
    yT_sb = _transpose_y_sb(y_sb, R, NK)

    if wt:
        _oproj_wt_run(yT_sb, out, chunks, items, nring, w_ring, load_w, R, NK, N_out, n0)
    else:
        _oproj_direct_run(yT_sb, out, NB, nring, w_raw, load_blk, R, NK, N_out, n0)
    return out


def _oproj_only(y, o_w, *, wt: bool):
    """Standalone LNC2 BF16 `o_proj` GEMM for silicon A/B attribution."""
    R, K_in = y.shape
    N_out = o_w.shape[1] if wt else o_w.shape[0]
    K_w = o_w.shape[0] if wt else o_w.shape[1]
    nprog, pid = _prog()
    kernel_assert(K_w == K_in and 1 <= R <= PMAX and K_in % PMAX == 0 and N_out % (nprog * PMAX) == 0,
                  f"qsa_dec_oproj_nki: y {tuple(y.shape)}, o_w {tuple(o_w.shape)}, nprog={nprog}")
    NK = K_in // PMAX
    Np = N_out // nprog
    n0 = pid * Np
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    out = nl.ndarray((R, N_out), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    y_sb = nl.ndarray((R, K_in), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=y_sb, src=y, dge_mode=st, oob_mode=oob_err)
    if wt:
        chunks, items, nring, w_ring, load_w = _oproj_wt_prefetch(o_w, NK, N_out, Np, n0)
    else:
        NB, nring, w_raw, load_blk = _oproj_direct_prefetch(o_w, K_in, Np, n0)
    yT_sb = _transpose_y_sb(y_sb, R, NK)
    if wt:
        _oproj_wt_run(yT_sb, out, chunks, items, nring, w_ring, load_w, R, NK, N_out, n0)
    else:
        _oproj_direct_run(yT_sb, out, NB, nring, w_raw, load_blk, R, NK, N_out, n0)
    return out


# ============================================================================================= top-level B03 entries
def qsa_dec_pack_olm_s2(o, stats):
    return _pack_olm_s2(o, stats)


def qsa_dec_scale_pack_s2(m_all, m, l, o):
    return _scale_pack_s2(m_all, m, l, o)


def qsa_dec_div_gate(r, gate):
    return _div_gate(r, gate, None, scaled=False)


def qsa_dec_div_gate_scaled(r, gate, v_scale):
    return _div_gate(r, gate, v_scale, scaled=True)


def qsa_dec_div_gate_oproj(r, gate, o_w):
    return _div_gate_oproj(r, gate, o_w, None, scaled=False, wt=False)


def qsa_dec_div_gate_oproj_scaled(r, gate, o_w, v_scale):
    return _div_gate_oproj(r, gate, o_w, v_scale, scaled=True, wt=False)


def qsa_dec_div_gate_oproj_wt(r, gate, o_w_t):
    return _div_gate_oproj(r, gate, o_w_t, None, scaled=False, wt=True)


def qsa_dec_div_gate_oproj_scaled_wt(r, gate, o_w_t, v_scale):
    return _div_gate_oproj(r, gate, o_w_t, v_scale, scaled=True, wt=True)


def qsa_dec_merge_gate_s2(olm_all, gate, kv_shard):
    return _merge_gate_s2(olm_all, gate, kv_shard, None, scaled=False, a2a=False)


def qsa_dec_merge_gate_scaled_s2(olm_all, gate, kv_shard, v_scale):
    return _merge_gate_s2(olm_all, gate, kv_shard, v_scale, scaled=True, a2a=False)


def qsa_dec_merge_gate_a2a_s2(olm_mine, gate):
    return _merge_gate_s2(olm_mine, gate, None, None, scaled=False, a2a=True)


def qsa_dec_merge_gate_scaled_a2a_s2(olm_mine, gate, v_scale):
    return _merge_gate_s2(olm_mine, gate, None, v_scale, scaled=True, a2a=True)


def qsa_dec_merge_gate_oproj_s2(olm_all, gate, o_w, kv_shard):
    return _merge_gate_oproj_s2(olm_all, gate, o_w, kv_shard, None, scaled=False, wt=False, a2a=False)


def qsa_dec_merge_gate_oproj_scaled_s2(olm_all, gate, o_w, kv_shard, v_scale):
    return _merge_gate_oproj_s2(olm_all, gate, o_w, kv_shard, v_scale, scaled=True, wt=False, a2a=False)


def qsa_dec_merge_gate_oproj_wt_s2(olm_all, gate, o_w_t, kv_shard):
    return _merge_gate_oproj_s2(olm_all, gate, o_w_t, kv_shard, None, scaled=False, wt=True, a2a=False)


def qsa_dec_merge_gate_oproj_scaled_wt_s2(olm_all, gate, o_w_t, kv_shard, v_scale):
    return _merge_gate_oproj_s2(olm_all, gate, o_w_t, kv_shard, v_scale, scaled=True, wt=True, a2a=False)


def qsa_dec_merge_gate_oproj_a2a_s2(olm_mine, gate, o_w):
    return _merge_gate_oproj_s2(olm_mine, gate, o_w, None, None, scaled=False, wt=False, a2a=True)


def qsa_dec_merge_gate_oproj_scaled_a2a_s2(olm_mine, gate, o_w, v_scale):
    return _merge_gate_oproj_s2(olm_mine, gate, o_w, None, v_scale, scaled=True, wt=False, a2a=True)


def qsa_dec_merge_gate_oproj_wt_a2a_s2(olm_mine, gate, o_w_t):
    return _merge_gate_oproj_s2(olm_mine, gate, o_w_t, None, None, scaled=False, wt=True, a2a=True)


def qsa_dec_merge_gate_oproj_scaled_wt_a2a_s2(olm_mine, gate, o_w_t, v_scale):
    return _merge_gate_oproj_s2(olm_mine, gate, o_w_t, None, v_scale, scaled=True, wt=True, a2a=True)


def qsa_dec_oproj_nki(y, o_w):
    return _oproj_only(y, o_w, wt=False)


def qsa_dec_oproj_nki_wt(y, o_w_t):
    return _oproj_only(y, o_w_t, wt=True)
