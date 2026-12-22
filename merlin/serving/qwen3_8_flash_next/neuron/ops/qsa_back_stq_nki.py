"""Plan 138 (FLASHNEXT_QSA_BACK_STQ): K_ATTN_V2 rev 8 with its per-trip stores restructured ("stq"), bit for bit
rev 8 on (o, m, l) over the NTP tiles.

Kept apart from qsa_prefill_v2_nki.py, whose constants it reuses, so that file's NEFF cache keys (nki_cache_key salts
each entry with its module's source closure) stay as they are: with the flag off nothing here is compiled or called.

The body is rev 8's (`qsa_prefill_v2_union_attn`, FP8 KV and BF16 paths, every compute instruction in its order) with
three changes to the trips' store side (plan 138 stage 1, j735: stq removes 0.59 / 0.71 / 0.61 ms per call at u907 /
u2208 / u907 reversed, T = 4096, W = 8, NL = 32768, FP8 KV, every arm bitwise on two NEFFs):
  r4   o_run and mlT are 4-slot rings (slot u % 4 of trip u; rev 8: u % 2), so a trip's PSUM eviction into its slot
       waits for the store DMA of the trip 4 before it, not 2 (rev 8's DVE WAR waits on the store chain);
  ml1  m and l are ONE output mlo [NTP + 2, 2 * 120] (row t = [m | l] of tile t, rev 8's m and l side by side):
       one 2-row store per trip from mlT (rev 8: two 1-row stores);
  mla  that store on the compiler-chosen DMA queue (no dge_mode / engine), off the sync queue the o store keeps.
The prologue initializes the per-program sink row NTP + pid to (o, m, l) = (0, NEG, 0) as rev 8 does, the packed m / l
part in one store. Every DMA keeps oob_mode=error (no oob skip); all SBUF is hoisted before the single fori_loop.

Entries (B03: one top-level entry per NEFF; the NKI cache keys on the entry's own source and qualname):
  qsa_prefill_v2_union_attn_stq     the served entry (qsa_prefill_v2 "union_attn_stq", FLASHNEXT_QSA_BACK_STQ=1)
  qsa_prefill_v2_union_attn_stq_n2  the same program under a second entry, a separately compiled NEFF (the two-NEFF
                                    rule of the device checks; never served)
"""

import nki.isa as nisa
import nki.language as nl

try:
    from . import qsa_prefill_v2_nki as _V2K
except ImportError:  # the CPU verifier (tests/_nki_cpu_verifier.load_nki_module) execs this file outside the package
    import sys as _sys

    _V2K = _sys.modules["_qsa_prefill_v2_nki_cpu_sim"]

(D, GW, HQ, KC_ATTN, KT_ATTN, MF_ATTN, NEG, NSUB_ATTN, NTOK, PADROW, PMAX, PR, REP, RESET, TR, U_ATTN, UN_ATTN,) = (
    _V2K.D, _V2K.GW, _V2K.HQ, _V2K.KC_ATTN, _V2K.KT_ATTN, _V2K.MF_ATTN, _V2K.NEG, _V2K.NSUB_ATTN, _V2K.NTOK,
    _V2K.PADROW, _V2K.PMAX, _V2K.PR, _V2K.REP, _V2K.RESET, _V2K.TR, _V2K.U_ATTN, _V2K.UN_ATTN,)
kernel_assert = _V2K.kernel_assert
NRING = U_ATTN  # r4: o_run / mlT slots


def _union_attn_stq_body(q, k_pool, v_pool, recG, metaF, Vf, n_iter):
    """K_ATTN_V2 rev 8 with stq (module docstring): rev 8's instruction stream, its o_run / mlT as 4-slot rings, m and
    l in one packed output with one store per trip on the compiler-chosen DMA queue. Inputs as rev 8. Outputs (shared
    HBM, fp32; rows NTP, NTP + 1 are per-program sink rows):
      o       [NTP + 2, 120 * 256]         as rev 8
      mlo     [NTP + 2, 2 * 120]           row t = [m | l] of tile t (rev 8's m in columns 0..119, l in 120..239)
    """
    NIT2, UMF = metaF.shape
    NIT = NIT2 // 2
    NTP = q.shape[0]
    NR = k_pool.shape[0] * k_pool.shape[1] * k_pool.shape[2] * k_pool.shape[3] // GW
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(UMF == U_ATTN * MF_ATTN and NIT2 % 2 == 0 and Vf.shape[0] == NIT2 * U_ATTN
                  and tuple(Vf.shape) == (NIT2 * U_ATTN, TR * KT_ATTN)
                  and tuple(recG.shape) == (NIT2, PMAX * UN_ATTN) and tuple(n_iter.shape) == (1, 1)
                  and tuple(q.shape) == (NTP, PR * D) and NTP % 2 == 0 and nprog == 2
                  and tuple(v_pool.shape) == tuple(k_pool.shape) and NR < PADROW,
                  f"qsa_prefill_v2_union_attn_stq: bad shapes q={tuple(q.shape)} metaF={tuple(metaF.shape)} "
                  f"recG={tuple(recG.shape)} Vf={tuple(Vf.shape)}")

    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, pe, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    unk = getattr(nisa.engine, "unknown", vec)
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    rd_q = act if kdt != bf16 else sync  # decouple read-only HWDGE bursts from sync `o/m/l` stores (BF16 untouched)
    k_rows = k_in.reshape((NR, GW))
    v_rows = v_in.reshape((NR, GW))
    nr_max = NR - 1
    Vf_2d = Vf.reshape((NIT2, U_ATTN * TR * KT_ATTN))

    NO = NTP + 2  # per-program sink rows NTP + pid -> 100% in-bounds oob_mode=error (B07 safe!)
    o = nl.ndarray((NO, PR * D), dtype=f32, buffer=nl.shared_hbm)
    mlo = nl.ndarray((NO, 2 * PR), dtype=f32, buffer=nl.shared_hbm)  # ml1: row t = [m | l] of tile t

    # All SBUF buffers hoisted outside the single flat nl.fori_loop & initialized before loops (NCC_IGCA040 safe!)
    Ks = [nl.ndarray((PMAX, UN_ATTN, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(2)]
    Vs = [nl.ndarray((PMAX, UN_ATTN, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(2)]
    G = [nl.ndarray((PMAX, UN_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Cg = [nl.ndarray((PMAX, UN_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    Mt = [nl.ndarray((TR + 1, U_ATTN, KT_ATTN), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    Qs = [nl.ndarray((PR, U_ATTN, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    Me = [nl.ndarray((PMAX, U_ATTN * MF_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    kcf = [nl.ndarray((PMAX, U_ATTN), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    rbig = [nl.ndarray((PMAX, U_ATTN), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    kT = [nl.ndarray((PMAX, 2, KT_ATTN), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    qT = [nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    o_run = [nl.ndarray((PR, D), dtype=f32, buffer=nl.sbuf) for _ in range(NRING)]  # r4: 4-slot ring
    ml = [nl.ndarray((PR, 2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    mo = [t[:, 0:1] for t in ml]
    l_run = [t[:, 1:2] for t in ml]
    nm_run = [nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    mlT = [nl.ndarray((2, PR), dtype=f32, buffer=nl.sbuf) for _ in range(NRING)]  # r4: 4-slot ring
    Ro = [nl.ndarray((1, U_ATTN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]

    for h in range(2):
        nisa.memset(dst=Ks[h], value=0.0, engine=vec)
        nisa.memset(dst=Vs[h], value=0.0, engine=vec)
        nisa.memset(dst=G[h], value=0, engine=vec)
        nisa.memset(dst=Cg[h], value=0, engine=vec)
        nisa.memset(dst=Mt[h], value=1.0, engine=vec)
        nisa.memset(dst=Qs[h], value=0.0, engine=vec)
        nisa.memset(dst=Me[h], value=0, engine=vec)
        nisa.memset(dst=kcf[h], value=0.0, engine=vec)
        nisa.memset(dst=rbig[h], value=0.0, engine=vec)
        nisa.memset(dst=kT[h], value=0.0, engine=vec)
        nisa.memset(dst=qT[h], value=0.0, engine=vec)
        nisa.memset(dst=o_run[h], value=0.0, engine=vec)
        nisa.memset(dst=ml[h], value=0.0, engine=vec)
        nisa.memset(dst=nm_run[h], value=0.0, engine=vec)
        nisa.memset(dst=mlT[h], value=0.0, engine=vec)
        nisa.memset(dst=Ro[h], value=0, engine=vec)
    for r in range(2, NRING):  # r4: the rings' slots 2 and 3
        nisa.memset(dst=o_run[r], value=0.0, engine=vec)
        nisa.memset(dst=mlT[r], value=0.0, engine=vec)

    # Resident [128, 128] FP8 E4M3 identity matrix (128 B/part, zero HBM) for zero-cast TensorE `te_id` K transpose
    # (matches silicon-proven `qsa_front_scores_contig_nki._scores_contig_opt` idiom; replaces 4 KiB/part `kj_bf[2]`).
    I_fp8 = None
    if kdt != bf16:
        id_diff = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=id_diff, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
        id_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=id_f, data=id_diff, op0=nl.equal, operand0=0.0, engine=vec)
        I_fp8 = nl.ndarray((PMAX, PMAX), dtype=fp8, buffer=nl.sbuf)
        nisa.activation(dst=I_fp8, op=nl.copy, data=id_f)

    cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    p_sb = nl.ndarray((PR, KT_ATTN), dtype=bf16, buffer=nl.sbuf)
    pT = nl.ndarray((PMAX, KT_ATTN // PMAX, PR), dtype=bf16, buffer=nl.sbuf)
    mt = nl.ndarray((PR, NSUB_ATTN + 1), dtype=f32, buffer=nl.sbuf)
    alpha = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    alk = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    lt = nl.ndarray((PR, NSUB_ATTN), dtype=f32, buffer=nl.sbuf)
    ls = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=p_sb, value=0.0, engine=vec)
    nisa.memset(dst=pT, value=0.0, engine=vec)
    nisa.memset(dst=mt, value=0.0, engine=vec)
    nisa.memset(dst=lt, value=0.0, engine=vec)

    # Rep [11, 120] bf16: +2^20 at (r, 12*r + h), -2^20 on row 10 -> adds exact 2^20 * (V[r] - 1) into PSUM logits!
    rpi = nl.ndarray((TR + 1, PR), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=rpi, pattern=[[1, PR]], offset=0, channel_multiplier=-HQ)
    rpf = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rpf, src=rpi, engine=vec)
    inr = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inr, data=rpf, op0=nl.less_equal, operand0=float(HQ - 1), engine=vec)
    nisa.scalar_tensor_tensor(dst=inr, data=rpf, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=inr)
    pj = nl.ndarray((TR + 1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pj, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pjf = nl.ndarray((TR + 1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pjf, src=pj, engine=vec)
    nisa.tensor_scalar(dst=pjf, data=pjf, op0=nl.equal, operand0=float(TR), op1=nl.multiply, operand1=-REP,
                       engine=vec)
    Rep = nl.ndarray((TR + 1, PR), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Rep, data=inr, op0=nl.multiply, operand0=REP, op1=nl.add, operand1=pjf[:, 0:1], engine=vec)

    def read_g(h):
        """G[h] <- recG row cnt + 2 (prefetched 2 iterations ahead so gather never stalls on index DMA!)."""
        nisa.dma_copy(dst=G[h], src=recG.ap(pattern=[[UN_ATTN, PMAX], [1, UN_ATTN]], offset=2 * UN_ATTN * PMAX,
                                            scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def read_next(h, ahead):
        """Me / Mt[h] <- iteration cnt + ahead's metadata and V visibility tiles (rows 0..9; row 10 stays 1.0)."""
        nisa.dma_copy(dst=Me[h], src=metaF.ap(pattern=[[0, PMAX], [1, U_ATTN * MF_ATTN]],
                                              offset=ahead * U_ATTN * MF_ATTN, scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)
        nisa.dma_copy(dst=Mt[h][0:TR, :, :],
                      src=Vf_2d.ap(pattern=[[KT_ATTN, TR], [TR * KT_ATTN, U_ATTN], [1, KT_ATTN]],
                                   offset=ahead * U_ATTN * TR * KT_ATTN, scalar_offset=cnt, indirect_dim=0),
                      dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def load_q(h):
        """Qs[h][:, u] <- Q rows of trip u's tile (FP8 KV lets compiler pick DMA queue; avoids ScalarE stall)."""
        for u in range(U_ATTN):
            src_q = q.ap(pattern=[[D, PR], [1, D]], offset=0,
                         scalar_offset=Me[h][0:1, u * MF_ATTN:u * MF_ATTN + 1], indirect_dim=0)
            if kdt != bf16:
                nisa.dma_copy(dst=Qs[h][:, u, :], src=src_q, oob_mode=oob_err)
            else:
                nisa.dma_copy(dst=Qs[h][:, u, :], src=src_q, dge_mode=hw, engine=rd_q, oob_mode=oob_err)

    def gather(h):
        """Ks / Vs[h] <- 4 MiB batched [128, 8] SWDGE gather of K & V group rows (oob_mode=error).
        FP8 KV extension hook: gather float8_e4m3 + per-block scale dequant right into Ks[h] / Vs[h]."""
        nisa.tensor_scalar(dst=Cg[h], data=G[h], op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=nr_max,
                           engine=vec)
        nisa.dma_copy(dst=Ks[h], src=k_rows.ap(pattern=[[GW, PMAX * UN_ATTN], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=Vs[h], src=v_rows.ap(pattern=[[GW, PMAX * UN_ATTN], [1, GW]], offset=0,
                                               vector_offset=Cg[h], indirect_dim=0),
                      oob_mode=nisa.oob_mode.error)

    def consts(h):
        mv = Me[h].reshape((PMAX, U_ATTN, MF_ATTN))
        nisa.tensor_copy(dst=kcf[h], src=mv[:, :, 1], engine=unk if kdt != bf16 else vec)
        nisa.tensor_scalar(dst=rbig[h], data=kcf[h], op0=nl.multiply, operand0=-RESET, op1=nl.add, operand1=RESET,
                           engine=vec)
        # Per-program sink row: tile on last trip (< NTP), else NTP + pid (100% in-bounds oob_mode=error!)
        nisa.tensor_scalar(dst=Ro[h], data=mv[0:1, :, 2], op0=nl.greater_equal, operand0=NTP, op1=nl.multiply,
                           operand1=pid, engine=vec)
        nisa.tensor_tensor(dst=Ro[h], data1=Ro[h], data2=mv[0:1, :, 2], op=nl.add, engine=vec)

    def front(h, u):
        """qT / kT[u % 2] of trip u: Q^T (2) and K^T (16) bit-exact TensorE transposes.
        For FP8 KV (`kdt != bf16`), `te_id` transposes & widens via `nc_matmul(Ks_fp8, I_fp8)` into whole-bank
        `(128, 512)` fp32 PSUM tiles (B04-safe, `accumulate=False`) and splits `fp32 -> bf16` eviction 50/50
        across `vec` (`dt=0`) and `act` (`dt=1`), eliminating all ScalarE `Ks` casts and overlapping both engines."""
        qT_ps = nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.psum)
        for dt in range(2):
            nisa.nc_transpose(dst=qT_ps[:, dt, :], data=Qs[h][:, u, dt * PMAX:(dt + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=qT[u % 2], src=qT_ps, engine=unk if kdt != bf16 else act)
        if kdt != bf16:
            for s in range(NSUB_ATTN):
                for dt in range(2):
                    kT_ps = nl.ndarray((PMAX, KC_ATTN), dtype=f32, buffer=nl.psum)
                    for tok in range(NTOK):
                        c0 = tok * D + dt * PMAX
                        nisa.nc_matmul(
                            dst=kT_ps[:, tok * PMAX:(tok + 1) * PMAX],
                            stationary=Ks[h][:, u * NSUB_ATTN + s, c0:c0 + PMAX],
                            moving=I_fp8,
                            accumulate=False,
                        )
                    nisa.tensor_copy(
                        dst=kT[u % 2][:, dt, s * KC_ATTN:(s + 1) * KC_ATTN],
                        src=kT_ps,
                        engine=unk,
                    )
        else:
            for s in range(NSUB_ATTN):
                kT_ps = nl.ndarray((PMAX, 2, KC_ATTN), dtype=bf16, buffer=nl.psum)
                kj_src = Ks[h][:, u * NSUB_ATTN + s, :]
                for dt in range(2):
                    for tok in range(NTOK):
                        nisa.nc_transpose(dst=kT_ps[:, dt, tok * PMAX:(tok + 1) * PMAX],
                                          data=kj_src[:, tok * D + dt * PMAX:tok * D + (dt + 1) * PMAX], engine=pe)
                nisa.tensor_copy(dst=kT[u % 2][:, :, s * KC_ATTN:(s + 1) * KC_ATTN], src=kT_ps,
                                 engine=vec if s % 2 == 0 else act)

    def trip(h, u):
        """Trip u of iteration parity h: QK^T + K=11 Rep bias directly in PSUM, direct PSUM max/exp, PV, the stores."""
        c, b = u % 2, (u - 1) % 2
        co, bo = u % NRING, (u - 1) % NRING  # r4: o_run / mlT ring slots (rev 8: c, b)
        s_ps = [nl.ndarray((PMAX, KC_ATTN), dtype=f32, buffer=nl.psum) for _ in range(NSUB_ATTN)]
        for dt in range(2):
            for s in range(NSUB_ATTN):
                nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=qT[c][:, dt, :],
                               moving=kT[c][:, dt, s * KC_ATTN:(s + 1) * KC_ATTN], accumulate=dt > 0)
        for s in range(NSUB_ATTN):
            nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=Rep, moving=Mt[h][:, u, s * KC_ATTN:(s + 1) * KC_ATTN],
                           accumulate=True)
        if u + 1 < U_ATTN:
            front(h, u + 1)
        for s in range(NSUB_ATTN):
            nisa.tensor_reduce(dst=mt[:, s:s + 1], op=nl.maximum, data=s_ps[s][0:PR, :], axis=1, negate=True)
        nisa.scalar_tensor_tensor(dst=mt[:, NSUB_ATTN:NSUB_ATTN + 1], data=nm_run[b], op0=nl.multiply,
                                  operand0=kcf[h][0:PR, u:u + 1], op1=nl.add, operand1=rbig[h][0:PR, u:u + 1])
        nisa.tensor_reduce(dst=nm_run[c], op=nl.minimum, data=mt, axis=1)
        nisa.activation(dst=alpha, op=nl.exp, data=mt[:, NSUB_ATTN:NSUB_ATTN + 1], bias=nm_run[c], scale=-1.0)
        nisa.tensor_tensor(dst=alk, data1=alpha, data2=kcf[h][0:PR, u:u + 1], op=nl.multiply, engine=vec)
        for s in range(NSUB_ATTN):
            nisa.activation(dst=p_sb[:, s * KC_ATTN:(s + 1) * KC_ATTN], op=nl.exp, data=s_ps[s][0:PR, :],
                            bias=nm_run[c], scale=1.0, reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce,
                            reduce_res=lt[:, s:s + 1])
        nisa.tensor_reduce(dst=ls, op=nl.add, data=lt, axis=1)
        nisa.scalar_tensor_tensor(dst=l_run[c], data=l_run[b], op0=nl.multiply, operand0=alk, op1=nl.add, operand1=ls)
        nisa.tensor_scalar(dst=mo[c], data=l_run[c], op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=NEG,
                           engine=vec)
        nisa.scalar_tensor_tensor(dst=mo[c], data=nm_run[c], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                  operand1=mo[c])
        NPC = KT_ATTN // PMAX
        pT_ps = nl.ndarray((PMAX, NPC, PR), dtype=bf16, buffer=nl.psum)
        for ch in range(NPC):
            nisa.nc_transpose(dst=pT_ps[:, ch, :], data=p_sb[:, ch * PMAX:(ch + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=pT, src=pT_ps, engine=unk if kdt != bf16 else act)
        pv_ps = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        for ch in range(NPC):
            s, tok = divmod(ch, NTOK)
            nisa.nc_matmul(dst=pv_ps[0:PR, :], stationary=pT[:, ch, :],
                           moving=Vs[h][:, u * NSUB_ATTN + s, tok * D:(tok + 1) * D], accumulate=ch > 0)
        nisa.scalar_tensor_tensor(dst=o_run[co], data=o_run[bo], op0=nl.multiply, operand0=alk, op1=nl.add,
                                  operand1=pv_ps[0:PR, :])
        orow = Ro[h][0:1, u:u + 1]
        nisa.dma_copy(dst=o.ap(pattern=[[D, PR], [1, D]], offset=0, scalar_offset=orow, indirect_dim=0),
                      src=o_run[co], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
        mlT_ps = nl.ndarray((2, PR), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=mlT_ps, data=ml[c], engine=pe)
        nisa.tensor_copy(dst=mlT[co], src=mlT_ps, engine=unk if kdt != bf16 else vec)
        # ml1 + mla: both rows of mlT (m, l) in ONE store into the packed row, on the compiler-chosen DMA queue
        nisa.dma_copy(dst=mlo.ap(pattern=[[PR, 2], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),
                      src=mlT[co], oob_mode=nisa.oob_mode.error)

    def iteration(h):
        gather(1 - h)        # 4 MiB K/V gather of iteration cnt + 1 (overlapped with compute of set h!)
        read_g(h)            # recG row cnt + 2 (2 iterations ahead -> 0 HBM latency stall!)
        read_next(1 - h, 1)  # metaF + Vf of iteration cnt + 1
        consts(h)
        front(h, 0)
        for u in range(U_ATTN):
            trip(h, u)
            if u == 0:
                load_q(1 - h)
        nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)

    # ---- prologue: initialize per-program sink row NTP + pid to (0, NEG, 0) so S._merge reads full dense o/m/l
    #                directly (zero [:NTP] slice, zero 3x G.fusion_barrier copies!), then prefetch iter 0..1
    sink_r = NTP + pid
    nisa.dma_copy(dst=o.ap(pattern=[[D, PR], [1, D]], offset=sink_r * PR * D), src=o_run[0],
                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
    nisa.memset(dst=mlT[0][0:1, :], value=NEG, engine=vec)
    nisa.dma_copy(dst=mlo.ap(pattern=[[PR, 2], [1, PR]], offset=sink_r * 2 * PR), src=mlT[0],
                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)
    nisa.memset(dst=mlT[0][0:1, :], value=0.0, engine=vec)

    nisa.memset(dst=cnt, value=pid * NIT - 2, engine=vec)
    read_g(0)
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    read_g(1)
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    read_next(0, 0)
    load_q(0)
    gather(0)

    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1])
    if kdt != bf16:
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.add, operand0=7, engine=vec)
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.right_shift, operand0=3, engine=vec)
    else:
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.right_shift, operand0=1, engine=vec)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

    def body(_):
        for _u in range(4 if kdt != bf16 else 1):
            iteration(0)
            iteration(1)

    nl.fori_loop(0, n_reg, body)
    return o, mlo


def qsa_prefill_v2_union_attn_stq(q, k_pool, v_pool, recG, metaF, Vf, n_iter):
    """K_ATTN_V2 stq (plan 138; served under FLASHNEXT_QSA_BACK_STQ=1): rev 8 + r4 + ml1 + mla -> (o, mlo)."""
    return _union_attn_stq_body(q, k_pool, v_pool, recG, metaF, Vf, n_iter)


def qsa_prefill_v2_union_attn_stq_n2(q, k_pool, v_pool, recG, metaF, Vf, n_iter):
    """The stq program under a second entry: its own NKI cache key, so a separately compiled NEFF (device checks)."""
    return _union_attn_stq_body(q, k_pool, v_pool, recG, metaF, Vf, n_iter)
