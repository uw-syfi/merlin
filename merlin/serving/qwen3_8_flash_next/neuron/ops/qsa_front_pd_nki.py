"""Packed-window kernels of the sharded QSA prefill front (plan 53; PD_PREFILL_4C's 4 x 512-row windows per chip, TP4,
kv_shards 2; plan 70 reuses them unchanged in its chunk-major front). Plain functions: the caller applies `nki.jit`
and launches each on the LNC2 grid (`[2]`). They let `qsa_chunk_pd.prefill_front_chunk` (plan 53's
`prefill_front_packed`) run the selection of the step's W windows as ONE front (one K_A, one count launch,
the 2 collectives and the glue once, one bias pass) instead of W window fronts, with every row's result bit for bit
that of its window front:

K_SW `qsa_front_scores_win(q_idx, ctx)` -> scores [T, NL] fp32: `qsa_sharded_front_nki.qsa_front_scores` (K_S) of
    every row against its own window's compressed keys. q_idx [T, 4 * 128] bf16 (the W windows' indexer queries, in
    row order), ctx [W, NL, 128] bf16 (window w's gathered keys, gathered right after window w's cache writes, as the
    window front gathers them). Row r uses ctx[r // (T / W)]. Per row block the instruction sequence is K_S's (TensorE
    transposes, an fp32 PSUM bank per head, ReLU and the head sum ((h0 + h1) + h2) + h3 on VectorE, one fp32
    multiply), so every row is K_S's bit for bit; a program transposes each of its windows' keys once (K_S: every
    program transposes all of ctx).
K_B2 `qsa_front_count_ks2(cand_all, qoff)` -> stats [T / 4, 8] fp32: kv_shards 2's count of this rank's half of R_h
    in one launch, natively on the 2 shards' 2 x 512 candidates (`qsa_sharded._count_stats_ks2` pads them to K_B's 4
    shard slots and launches K_B twice). cand_all [2 T, 512] fp32: the "kv" all-gather of the 2 ranks' K_A cand
    (shard s' values at rows [s' T, s' T + T / 2), its 4-shard-formula gids after them); qoff [1, 1] int32 = s T / 4
    (rows of R_h, runtime). K_B's arithmetic per row: -0.0 -> +0.0; thr = max(512-th largest, -1e30) (the shared
    radix `_kth_image`); on = thr > -1e30; need = 512 - #(cv > thr); tg = gid4 for a candidate == thr when on, else
    2^17; G4 = the largest g < 2^17 with #(tg < g) < need (17 bisection passes over K_A's gid4, which orders the
    groups as the true gids do); quota_s' = #(tg <= G4) over shard s''s 512 candidates; G* = the true gid of G4
    ((G4 >> 5) << 4 | G4 & 15, `qsa_sharded._gid4_to_true`). Row: (thr, on, G*, quota_0, quota_1, 0, 0, 0), K_B's
    padded rows bit for bit (a padded candidate is -1e30 with gid 2^16: never above, never tied with an `on`
    threshold, never counted; when not on K_B's G* is 2^16 - 1, and so is the remap of 2^17 - 1).
K_C2 `qsa_front_bias_lean_dve(scores, stats)` / `qsa_front_bias_lean_act(scores, stats)` -> gb [T, NL] bf16: K_C's
    group bias with the running tie scan replaced by a column bound. stats [T, 8] fp32 per row: (thr, on, lstar, og,
    nvl, 8 s, -, -), lstar = `qsa_sharded.tie_col_bound`: the last local column whose true gid is <= G* (-1 when not
    on). K_C keeps the first `quota` ties x == thr in local order; those are exactly the ties with gid <= G* (every
    tie of the shard with gid <= G* is one of its stable local top-512 candidates, else the shard would hold
    512 - #(its groups > thr) >= need tied candidates below G*, against #(tg < G*) < need), so kept = (x > thr) |
    (x == thr & col <= lstar), plus the open group's column. The masked values use K_C's tie tags (the 4-shard gid,
    `_tie`) and visibility (col < nvl); only compares of them reach gb, so -0.0 / +0.0 and the exact value of an
    invisible group (anything <= -1e30) do not matter.
    _dve: K_C's masked values (`_mask_values`), eq = x == thr, kt = (col <= lstar) eq, ngk = (x <= thr) - kt, ne =
          BIG (col != og), gb = ne ngk: 8 VectorE passes per element (K_C: 9, the scan among them).
    _act: three column planes on ScalarE from the chunk-local column j (exact: integers and powers of two):
          Lb = (j + c CW - nvl + 0.5) 2^101 (affine; < 0 visible, >= 2^100 invisible), Sg = sign(j + c CW - lstar -
          0.5) (+1 past the tie bound, -1 within), A = |j + c CW - og| 2^22 (0 on the open column, >= BIG off it);
          on VectorE x1 = x - tie, x' = x1 - max(Lb, 0) (x1 visible, < -1e30 invisible), E2 = (x' == thr) Sg,
          ngk = max(x' < thr, E2) (1: not selected by the threshold), gb = min(A, BIG) ngk: 5 VectorE passes.

Every count, column and gid is an exact fp32 integer below 2^24 and every compare exact. Device rules kept (qsa.md
"Sharded QSA decode kernels"): bit ops on int32; no compare against a per-row operand on Pool (j50); broadcast
tensor_tensor folds stay on VectorE (rule D2); the runtime row offset is the scalar-offset HWDGE form of
`qsa_sharded_front_nki`.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .qsa_sharded_front_nki import (BIG, CH, GID_BIG, IDX_SCALE, NEG, PMAX, SCK, TOPK, TRB, _gid_base, _kth_image,
                                    _mask_values, _queues, _row_offset, _tie)

NCAND2 = 2 * TOPK  # candidates per row after the kv_shards 2 "kv" all-gather
GID4_BITS = 17  # G4 bisection width (K_A's gid4 < 2^17 up to NL 32,768)
VIS_SCALE = 2.0 ** 101  # K_C2 _act: (col - nvl + 0.5) * 2^101 is exact and >= 1.27e30 > 1e30 on invisible columns


def qsa_front_scores_win(q_idx, ctx):
    T, HDk = q_idx.shape
    W, NL, Dk = ctx.shape
    H = HDk // Dk
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Dk == PMAX and H * Dk == HDk and H * PMAX <= 1024 and NL % SCK == 0 and NL % PMAX == 0
                  and T % W == 0 and T % nprog == 0,
                  f"qsa_front_scores_win: q_idx {tuple(q_idx.shape)}, ctx {tuple(ctx.shape)}")
    Tw = T // W
    Tp = T // nprog
    RB = min(PMAX, Tp, Tw)
    kernel_assert(Tw % RB == 0 and Tp % RB == 0 and (Tp % Tw == 0 or Tw % Tp == 0),
                  f"qsa_front_scores_win: windows of {Tw} rows and {Tp} rows per program must nest in {RB}-row blocks")
    f32, bf16, fp8 = nl.float32, nl.bfloat16, nl.float8_e4m3
    cdt = fp8 if ctx.dtype != bf16 else bf16
    ctx_in = ctx if ctx.dtype in (bf16, fp8) else ctx.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    q = _queues()
    r0 = pid * Tp
    nw = max(1, Tp // Tw)  # windows of this program (the same count on both programs: LNC2 trip counts)
    rows_w = min(Tp, Tw)  # rows of each of them in this program
    c2 = ctx_in.reshape((W * NL, Dk))
    out = nl.ndarray((T, NL), dtype=f32, buffer=nl.shared_hbm)
    nsub = NL // PMAX
    nd = 0
    for wl in range(nw):
        ra = r0 + wl * rows_w  # this program's first row of the window
        w = ra // Tw
        # ---- ctx_w^T [d, group] (bf16), K_S's transposes of 128-group blocks, TRB blocks per PSUM bank
        kT = nl.ndarray((PMAX, NL), dtype=bf16, buffer=nl.sbuf)
        for j0 in range(0, nsub, TRB):
            n = min(TRB, nsub - j0)
            kin = nl.ndarray((PMAX, n, PMAX), dtype=cdt, buffer=nl.sbuf)  # [group % 128, block, d]
            nisa.dma_copy(dst=kin, src=c2.ap(pattern=[[PMAX, PMAX], [PMAX * PMAX, n], [1, PMAX]],
                                             offset=w * NL * PMAX + j0 * PMAX * PMAX),
                          engine=q[(j0 // TRB) % 2], dge_mode=hw)
            if cdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
                kin_b = nl.ndarray((PMAX, n, PMAX), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=kin_b.reshape((PMAX, n * PMAX)), op=nl.copy, data=kin.reshape((PMAX, n * PMAX)))
                kin = kin_b
            pt = nl.ndarray((PMAX, TRB * PMAX), dtype=bf16, buffer=nl.psum)
            for kk in range(n):
                nisa.nc_transpose(dst=pt[:, kk * PMAX:(kk + 1) * PMAX], data=kin[:, kk, :], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=kT[:, j0 * PMAX:(j0 + n) * PMAX], src=pt[:, 0:n * PMAX],
                             engine=vec if (j0 // TRB) % 2 == 0 else act)
        for b in range(rows_w // RB):
            rb = ra + b * RB
            q_in = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_in, src=q_idx[rb:rb + RB, 0:HDk], engine=q[b % 2], dge_mode=hw)
            pq = nl.ndarray((PMAX, H * RB), dtype=bf16, buffer=nl.psum)  # q_h^T [d, row] per head
            for h in range(H):
                nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in[:, h * Dk:(h + 1) * Dk],
                                  engine=nisa.engine.tensor)
            qT = nl.ndarray((PMAX, H * RB), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qT, src=pq, engine=act)
            for c in range(NL // SCK):
                ps = []
                for h in range(H):
                    p_ = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=p_, stationary=qT[:, h * RB:(h + 1) * RB],
                                   moving=kT[:, c * SCK:(c + 1) * SCK])
                    ps.append(p_)
                acc = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=acc, data=ps[0], op0=nl.maximum, operand0=0.0, engine=vec)
                for h in range(1, H):
                    nisa.scalar_tensor_tensor(dst=acc, data=ps[h], op0=nl.maximum, operand0=0.0, op1=nl.add,
                                              operand1=acc)
                o = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=IDX_SCALE, engine=vec)
                nisa.dma_copy(dst=out[rb:rb + RB, c * SCK:(c + 1) * SCK], src=o, engine=q[nd % 2], dge_mode=hw)
                nd += 1
    return out


def qsa_front_count_ks2(cand_all, qoff):
    R2, K = cand_all.shape
    T = R2 // 2
    Th = T // 2
    RQ = T // 4
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOPK and R2 == 2 * T and T % 8 == 0 and RQ % nprog == 0 and tuple(qoff.shape) == (1, 1),
                  f"qsa_front_count_ks2: cand_all {tuple(cand_all.shape)}, qoff {tuple(qoff.shape)}")
    Pp = RQ // nprog  # rows per program
    RB = min(PMAX, Pp)
    kernel_assert(Pp % RB == 0, f"qsa_front_count_ks2: {Pp} rows per program must be a multiple of {RB}")
    G = Pp // RB  # row tiles per program (one row per partition), sharing every pass's bookkeeping
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()

    out = nl.ndarray((RQ, 8), dtype=f32, buffer=nl.shared_hbm)
    ob = _row_offset(qoff)
    cvs, cgs = [], []
    for g in range(G):
        r0 = pid * Pp + g * RB  # this tile's first row of the half (qoff added at runtime)
        cv = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        cg = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)
        for s in range(2):  # shard s's values at rows [s T, s T + Th), its gids at [s T + Th, (s + 1) T)
            for j, dst in enumerate((cv, cg)):
                nisa.dma_copy(dst=dst[:, s * TOPK:(s + 1) * TOPK],
                              src=cand_all.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(s * T + j * Th + r0) * TOPK,
                                              scalar_offset=ob, indirect_dim=0),
                              engine=q[(2 * s + j + g) % 2], dge_mode=hw)
        nisa.tensor_scalar(dst=cv, data=cv, op0=nl.add, operand0=0.0, engine=vec)  # -0.0 -> +0.0 (one key per zero)
        cvs.append(cv)
        cgs.append(cg)
    junk = nl.ndarray((RB, NCAND2), dtype=bf16, buffer=nl.sbuf)
    L = _kth_image(cvs, junk)  # [RB, G] int32: the fp32 image of each row's 512-th largest value
    thr = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)  # max(the 512-th largest (a zero as +0.0), -1e30)
    nisa.tensor_scalar(dst=thr, data=L.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)
    cgt = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.tensor_scalar_reduce(dst=junk, data=cvs[g], op0=nl.greater, operand0=thr[:, g:g + 1], reduce_op=nl.add,
                                  reduce_res=cgt[:, g:g + 1])
    need = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)  # 512 - #(cv > thr) >= 1
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    tgs = []
    for g in range(G):
        eqm = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)  # tied and on
        nisa.tensor_scalar(dst=eqm, data=cvs[g], op0=nl.equal, operand0=thr[:, g:g + 1], op1=nl.multiply,
                           operand1=on[:, g:g + 1], engine=vec)
        tg = nl.ndarray((RB, NCAND2), dtype=f32, buffer=nl.sbuf)  # gid4 if tied, else 2^17: (g - 2^17) * eq + 2^17
        nisa.scalar_tensor_tensor(dst=tg, data=cgs[g], op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply,
                                  operand1=eqm)
        nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=GID_BIG, engine=vec)
        tgs.append(tg)
    gs = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)  # G4: the largest g < 2^17 with #(tg < g) < need
    nisa.memset(dst=gs, value=0.0)  # #(tg < 0) = 0 < need
    for bit in range(GID4_BITS - 1, -1, -1):
        cand = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cand, data=gs, op0=nl.add, operand0=float(1 << bit), engine=vec)
        cnt = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=tgs[g], op0=nl.less, operand0=cand[:, g:g + 1],
                                      reduce_op=nl.add, reduce_res=cnt[:, g:g + 1])
        inc = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)  # 1 where #(tg < cand) < need
        nisa.tensor_tensor(dst=inc, data1=cnt, data2=need, op=nl.less, engine=vec)
        nisa.scalar_tensor_tensor(dst=gs, data=inc, op0=nl.multiply, operand0=float(1 << bit), op1=nl.add,
                                  operand1=gs)
    # ---- G* = the true gid of G4: ((G4 >> 5) << 4) | (G4 & 15) (exact integers < 2^17)
    gi = nl.ndarray((RB, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gi, src=gs, engine=vec)
    ghi = nl.ndarray((RB, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ghi, data=gi, op0=nl.right_shift, operand0=5, op1=nl.left_shift, operand1=4, engine=vec)
    glo = nl.ndarray((RB, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=glo, data=gi, op0=nl.bitwise_and, operand0=15, engine=vec)
    nisa.tensor_tensor(dst=ghi, data1=ghi, data2=glo, op=nl.bitwise_or, engine=vec)
    gtrue = nl.ndarray((RB, G), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gtrue, src=ghi, engine=vec)
    for g in range(G):
        st = nl.ndarray((RB, 8), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=st, value=0.0)
        nisa.tensor_copy(dst=st[:, 0:1], src=thr[:, g:g + 1], engine=vec)
        nisa.tensor_copy(dst=st[:, 1:2], src=on[:, g:g + 1], engine=vec)
        nisa.tensor_copy(dst=st[:, 2:3], src=gtrue[:, g:g + 1], engine=vec)
        for s in range(2):  # quota of shard s: its tied candidates with gid4 <= G4 (= true gid <= G*)
            nisa.tensor_scalar_reduce(dst=junk[:, s * TOPK:(s + 1) * TOPK], data=tgs[g][:, s * TOPK:(s + 1) * TOPK],
                                      op0=nl.less_equal, operand0=gs[:, g:g + 1], reduce_op=nl.add,
                                      reduce_res=st[:, 3 + s:4 + s])
        r0 = pid * Pp + g * RB
        nisa.dma_copy(dst=out.ap(pattern=[[8, RB], [1, 8]], offset=r0 * 8), src=st, engine=q[g % 2], dge_mode=hw)
    return out


def _bias_lean(scores, stats, use_act):
    """K_C2's body (module docstring): use_act selects the ScalarE column planes (_act) or the all-VectorE form."""
    T, NL = scores.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % nprog == 0, f"rows {T} must split over {nprog} programs")
    Tp = T // nprog
    RT = min(PMAX, Tp)
    CW = min(CH, NL)
    kernel_assert(Tp % RT == 0, f"rows per program {Tp} must be a multiple of {RT}")
    kernel_assert(NL % CW == 0, f"groups {NL} must be a multiple of {CW}")
    kernel_assert(tuple(stats.shape) == (T, 8), f"stats shape {tuple(stats.shape)} != {(T, 8)}")
    q = _queues()
    hw = nisa.dge_mode.hwdge
    vec = nisa.engine.vector
    f32, bf16 = nl.float32, nl.bfloat16
    nt = Tp // RT

    out = nl.ndarray((T, NL), dtype=bf16, buffer=nl.shared_hbm)
    gid0, jf = _gid_base(RT, CW)
    sts = []
    for t in range(nt):
        r0 = pid * Tp + t * RT
        st = nl.ndarray((RT, 8), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=stats.ap(pattern=[[8, RT], [1, 8]], offset=r0 * 8), engine=q[t % 2], dge_mode=hw)
        sts.append(st)
    k = 0
    for c in range(NL // CW):
        tie = _tie(gid0, sts[0][:, 5:6], c, CW)  # 8 s is the same on every row (one shard per rank)
        base = float(c * CW)
        for t in range(nt):
            r0 = pid * Tp + t * RT
            st = sts[t]
            thr = st[:, 0:1]
            x = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=scores.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW),
                          engine=q[k % 2], dge_mode=hw)
            gb = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)
            if use_act:
                act = nisa.engine.scalar
                bl = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # (c CW + 0.5 - nvl) 2^101
                nisa.tensor_scalar(dst=bl, data=st[:, 4:5], op0=nl.subtract, operand0=base + 0.5, reverse0=True,
                                   op1=nl.multiply, operand1=VIS_SCALE, engine=vec)
                lb = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)  # (col - nvl + 0.5) 2^101: affine, exact
                nisa.activation(dst=lb, op=nl.copy, data=jf, bias=bl, scale=VIS_SCALE, engine=act)
                bs = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # c CW - 0.5 - lstar
                nisa.tensor_scalar(dst=bs, data=st[:, 2:3], op0=nl.subtract, operand0=base - 0.5, reverse0=True,
                                   engine=vec)
                sg = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # +1 past the tie bound, -1 within
                nisa.activation(dst=sg, op=nl.sign, data=jf, bias=bs, scale=1.0, engine=act)
                bo = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # (c CW - og) BIG
                nisa.tensor_scalar(dst=bo, data=st[:, 3:4], op0=nl.subtract, operand0=base, reverse0=True,
                                   op1=nl.multiply, operand1=BIG, engine=vec)
                av = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # |col - og| BIG: 0 on the open column
                nisa.activation(dst=av, op=nl.abs, data=jf, bias=bo, scale=BIG, engine=act)
                nisa.tensor_tensor(dst=x, data1=x, data2=tie, op=nl.subtract, engine=vec)
                nisa.scalar_tensor_tensor(dst=x, data=lb, op0=nl.maximum, operand0=0.0, op1=nl.subtract,
                                          operand1=x, reverse1=True)  # x1 - max(lb, 0)
                e2 = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # +1 tie past the bound, -1 kept tie, else 0
                nisa.scalar_tensor_tensor(dst=e2, data=x, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=sg)
                ngk = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # 1: not selected by the threshold
                nisa.scalar_tensor_tensor(dst=ngk, data=x, op0=nl.less, operand0=thr, op1=nl.maximum, operand1=e2)
                nisa.scalar_tensor_tensor(dst=gb, data=av, op0=nl.minimum, operand0=BIG, op1=nl.multiply,
                                          operand1=ngk)
            else:
                _mask_values(x, tie, jf, st[:, 4:5], c, CW)  # K_C's masked values
                lsc = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # lstar - c CW: the chunk's tie bound
                nisa.tensor_scalar(dst=lsc, data=st[:, 2:3], op0=nl.subtract, operand0=base, engine=vec)
                eq = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=eq, data=x, op0=nl.equal, operand0=thr, engine=vec)
                kt = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # kept ties: col <= lstar
                nisa.scalar_tensor_tensor(dst=kt, data=jf, op0=nl.less_equal, operand0=lsc, op1=nl.multiply,
                                          operand1=eq)
                ngk = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # 1: neither above thr nor a kept tie
                nisa.scalar_tensor_tensor(dst=ngk, data=x, op0=nl.less_equal, operand0=thr, op1=nl.subtract,
                                          operand1=kt)
                ogc = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # og - c CW: the chunk's open column
                nisa.tensor_scalar(dst=ogc, data=st[:, 3:4], op0=nl.subtract, operand0=base, engine=vec)
                ne = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # BIG off the open column, 0 on it
                nisa.tensor_scalar(dst=ne, data=jf, op0=nl.not_equal, operand0=ogc, op1=nl.multiply, operand1=BIG,
                                   engine=vec)
                nisa.tensor_tensor(dst=gb, data1=ne, data2=ngk, op=nl.multiply, engine=vec)
            nisa.dma_copy(dst=out.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW), src=gb,
                          engine=q[(k + 1) % 2], dge_mode=hw)
            k += 1
    return out


def qsa_front_bias_lean_dve(scores, stats):
    """K_C2, all-VectorE form (module docstring)."""
    return _bias_lean(scores, stats, False)


def qsa_front_bias_lean_act(scores, stats):
    """K_C2 with ScalarE column planes (module docstring)."""
    return _bias_lean(scores, stats, True)
