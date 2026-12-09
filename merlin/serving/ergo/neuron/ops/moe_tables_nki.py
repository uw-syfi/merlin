"""Decode work tables of the allrows EP / expert-TP kernel (`moe_ep_nki.moe_ep_decode`) as ONE NKI kernel: the same
outputs as `moe.ep_tables_dev` (which is ~40 small torch ops; on the C1 critical path router -> tables -> experts
they cost ~30 us per layer in a region, j145) for T <= 128 tokens, E_L <= 128 local slots, RC <= 128 compact rows
(or, batched verify with the one-pass multi-tile EP kernel, RC = 256 / 384 / 512: a multiple of 128, <= 4 x 128).

`ep_tables_kernel(ids, w, local_rep, RC)`:
    ids [T, 8] int32 (global expert ids), w [T, 8] fp32 (route weights; bf16-representable values, as the router
    produces them), local_rep [128, E_L] fp32 (this core's global expert id of slot e, replicated on 128 rows: a
    load-time constant, `local_rep(local)`).
Returns (item_e [E_L+1, 1], item_src [E_L, T] (zeros: the allrows kernel ignores it), item_dst_tok [E_L, T],
n_iter [1, NI_W], row_tok [RC, 1] int32, row_w [RC, 1] fp32, row_slot [RC, 1] int32).

All index math is small integers in bf16 matmul operands / fp32 PSUM (exact); prefix sums, permutations and
transposes are matmuls with triangular / one-hot / identity matrices made with iota. Integers <= 256 are exact in bf16;
for RC > 256 the row offsets / compact rows (<= RC) enter a matmul as two bf16 parts hi = bf16(v), lo = v - hi (both
exact) accumulated in one PSUM group, so the fp32 sum is exact again.
"""

import nki.isa as nisa
import nki.language as nl

NI_W = 128  # = moe.NI_W (n_iter width, see moe.py)


def ep_tables_kernel(ids, w, local_rep, RC: int, rmask=None):
    T, K = ids.shape
    f32, i32 = nl.float32, nl.int32
    idi = nl.ndarray((T, K), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idi, src=ids)
    idf = nl.ndarray((T, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idf, src=idi)
    wsb = nl.ndarray((T, K), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=w)
    return tables_body(idf, wsb, local_rep, RC, rmask)


def new_outputs(T, E_L, RC):
    i32 = nl.int32
    return (nl.ndarray((E_L + 1, 1), dtype=i32, buffer=nl.shared_hbm),
            nl.ndarray((E_L, T), dtype=i32, buffer=nl.shared_hbm),
            nl.ndarray((E_L, T), dtype=i32, buffer=nl.shared_hbm),
            nl.ndarray((1, NI_W), dtype=i32, buffer=nl.shared_hbm),
            nl.ndarray((RC, 1), dtype=i32, buffer=nl.shared_hbm),
            nl.ndarray((RC, 1), dtype=nl.float32, buffer=nl.shared_hbm),
            nl.ndarray((RC, 1), dtype=i32, buffer=nl.shared_hbm))


def tables_body(idf, wsb, local_rep, RC: int, rmask=None, private: bool = False):
    """idf [T, K] fp32 expert ids and wsb [T, K] fp32 weights in SBUF (from HBM, or straight from the router);
    local_rep [128, E_L] fp32 in HBM -> the 7 HBM table outputs (written by program 0). rmask [T, 1] fp32 (HBM,
    optional): rows with 0 (padding) route nowhere (their ids become -1: no work items, no compact rows).
    private (fused router + EP kernel): one output set PER LNC program, each written by its own program (both compute
    the same tables), so a program's EP item loop reads tables only it wrote - no cross-program core barriers.
    Returns (this program's 7 tables, all programs' sets flattened) then."""
    T, K = idf.shape
    E_L = local_rep.shape[1]
    P = 128
    assert T <= P and E_L <= P and RC >= 1 and (RC <= P or (RC % P == 0 and RC <= 4 * P)), (T, E_L, RC)
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    sets = [new_outputs(T, E_L, RC) for _ in range(nprog if private else 1)]
    o_item_e, o_src, o_dst, o_nit, o_rtok, o_rw, o_rsl = sets[pid if private else 0]

    def sb(shape, dt=f32):
        return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)

    def ps(shape):
        return nl.ndarray(shape, dtype=f32, buffer=nl.psum)

    def iota(parts, free, step_free, step_part):
        xi = sb((parts, free), i32)
        nisa.iota(dst=xi, pattern=[[step_free, free]], offset=0, channel_multiplier=step_part)
        x = sb((parts, free))
        nisa.tensor_copy(dst=x, src=xi)
        return x

    def to_bf(x, shape):
        y = sb(shape, bf16)
        nisa.tensor_copy(dst=y, src=x)
        return y

    def mm(shape, stationary, moving):
        p_ = ps(shape)
        nisa.nc_matmul(dst=p_, stationary=stationary, moving=moving, accumulate=False)
        y = sb(shape)
        nisa.tensor_copy(dst=y, src=p_)
        return y

    split = RC > 256  # values up to RC no longer exact in one bf16 operand

    def to_bf2(x, shape):
        """fp32 integers x -> bf16 parts (hi, lo) with hi + lo == x exactly ((hi,) when x <= 256 is exact)."""
        hi = to_bf(x, shape)
        if not split:
            return (hi,)
        hf = sb(shape)
        nisa.tensor_copy(dst=hf, src=hi)
        lo = sb(shape)
        nisa.tensor_tensor(dst=lo, data1=x, data2=hf, op=nl.subtract)
        return hi, to_bf(lo, shape)

    def mm2(shape, stationary, moving):
        """mm with one operand given as bf16 parts (`to_bf2`): the parts' products summed in one PSUM group."""
        sts = stationary if isinstance(stationary, tuple) else (stationary,)
        mvs = moving if isinstance(moving, tuple) else (moving,)
        pairs = [(a, b) for a in sts for b in mvs]
        p_ = ps(shape)
        for i, (a, b) in enumerate(pairs):
            nisa.nc_matmul(dst=p_, stationary=a, moving=b, accumulate=i > 0)
        y = sb(shape)
        nisa.tensor_copy(dst=y, src=p_)
        return y

    # constants
    N = max(T, E_L, RC)
    iorow = iota(P, N, 1, 0)                  # [p, j] = j
    d = iota(P, P, 1, -1)                     # [k, m] = m - k
    ltri = sb((P, P))
    nisa.tensor_scalar(dst=ltri, data=d, op0=nl.greater, operand0=0.0)   # 1 if k < m
    ident = sb((P, P))
    nisa.tensor_scalar(dst=ident, data=d, op0=nl.equal, operand0=0.0)
    ltri_b, ident_b = to_bf(ltri, (P, P)), to_bf(ident, (P, P))
    ones_b = sb((P, P), bf16)
    nisa.memset(dst=ones_b, value=1.0)
    pcol = iota(P, 1, 0, 1)                   # [p, 0] = p

    # hit [T, E_L] (0/1) and the route weight wl [T, E_L] of each (token, local slot)
    if rmask is not None:
        vm = sb((T, 1))
        nisa.dma_copy(dst=vm, src=rmask)
        idv = sb((T, K))  # (id + 1) * valid - 1
        nisa.tensor_scalar(dst=idv, data=idf, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=vm)
        nisa.tensor_scalar(dst=idv, data=idv, op0=nl.add, operand0=-1.0)
        idf = idv
    loc = sb((T, E_L))
    nisa.dma_copy(dst=loc, src=local_rep[0:T, :])
    hit, wl, eq, eqw = sb((T, E_L)), sb((T, E_L)), sb((T, E_L)), sb((T, E_L))
    nisa.memset(dst=hit, value=0.0)
    nisa.memset(dst=wl, value=0.0)
    for k in range(K):
        nisa.tensor_scalar(dst=eq, data=loc, op0=nl.equal, operand0=idf[:, k:k + 1])
        nisa.tensor_tensor(dst=hit, data1=hit, data2=eq, op=nl.add)
        nisa.tensor_scalar(dst=eqw, data=eq, op0=nl.multiply, operand0=wsb[:, k:k + 1])
        nisa.tensor_tensor(dst=wl, data1=wl, data2=eqw, op=nl.add)
    hit_b = to_bf(hit, (T, E_L))

    # per-slot counts, active flags, item order (active slots first, stable)
    cnt = mm((E_L, 1), hit_b, ones_b[0:T, 0:1])                        # [e] routes of slot e
    act = sb((E_L, 1))
    nisa.tensor_scalar(dst=act, data=cnt, op0=nl.greater, operand0=0.0)
    act_b = to_bf(act, (E_L, 1))
    ab = mm((E_L, 1), ltri_b[0:E_L, 0:E_L], act_b)                     # active slots before e
    nact = mm((E_L, 1), ones_b[0:E_L, 0:E_L], act_b)                   # n_act on every partition
    ina = sb((E_L, 1))                                                  # n_act + inactive slots before e
    nisa.tensor_tensor(dst=ina, data1=nact, data2=pcol[0:E_L, :], op=nl.add)
    nisa.tensor_tensor(dst=ina, data1=ina, data2=ab, op=nl.subtract)
    rank = sb((E_L, 1))
    nisa.tensor_tensor(dst=rank, data1=ab, data2=ina, op=nl.subtract)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=act, op=nl.multiply)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=ina, op=nl.add)      # act ? ab : ina
    pt = sb((E_L, E_L))                                                 # pt[e, j] = (rank[e] == j)
    nisa.tensor_scalar(dst=pt, data=iorow[0:E_L, 0:E_L], op0=nl.equal, operand0=rank)
    pt_b = to_bf(pt, (E_L, E_L))
    pcol_b = to_bf(pcol[0:E_L, :], (E_L, 1))
    item_e = mm((E_L, 1), pt_b, pcol_b)                                 # slot of item j
    cnt_b = to_bf(cnt, (E_L, 1))
    cnt_o = mm((E_L, 1), pt_b, cnt_b)                                   # counts in item order
    off_o = mm((E_L, 1), ltri_b[0:E_L, 0:E_L], to_bf(cnt_o, (E_L, 1)))  # exclusive prefix over items
    pm = mm((E_L, E_L), pt_b, ident_b[0:E_L, 0:E_L])                    # pm[j, e] = pt[e, j]
    off_e = mm2((E_L, 1), to_bf(pm, (E_L, E_L)), to_bf2(off_o, (E_L, 1)))  # row offset of slot e
    dg = sb((E_L, E_L))
    nisa.tensor_scalar(dst=dg, data=ident[0:E_L, 0:E_L], op0=nl.multiply, operand0=off_e)
    offrow = mm2((T, E_L), ones_b[0:E_L, 0:T], to_bf2(dg, (E_L, E_L)))  # [t, e] = off_e[e]
    posn = mm((T, E_L), ltri_b[0:T, 0:T], hit_b)                        # routes of slot e before token t

    # compact row of (t, e): hit ? off_e + posn : RC
    r = sb((T, E_L))
    nisa.tensor_tensor(dst=r, data1=offrow, data2=posn, op=nl.add)
    nisa.tensor_scalar(dst=r, data=r, op0=nl.add, operand0=float(-RC))
    nisa.tensor_tensor(dst=r, data1=r, data2=hit, op=nl.multiply)
    nisa.tensor_scalar(dst=r, data=r, op0=nl.add, operand0=float(RC))
    rt = mm2((E_L, T), to_bf2(r, (T, E_L)), ident_b[0:T, 0:T])         # r^T [e, t]
    dst = mm2((E_L, T), pt_b, to_bf2(rt, (E_L, T)))                    # [j, t] item order

    # inverse maps over the RC compact rows: one-hot (t -> c) per slot, accumulated over slots in ONE PSUM group
    vall = sb((T, E_L, 4), bf16)                                        # [t, e, :] = (t, wl, e, 1)
    tcol = iota(T, E_L, 0, 1)
    nisa.tensor_copy(dst=vall[:, :, 0], src=tcol)
    nisa.tensor_copy(dst=vall[:, :, 1], src=wl)
    nisa.tensor_copy(dst=vall[:, :, 2], src=iorow[0:T, 0:E_L])
    nisa.memset(dst=vall[:, :, 3], value=1.0)
    # RC > 128: one 128-row tile of the compact rows per PSUM group (rows c*128 .. c*128 + 127)
    RT = min(RC, P)
    rows_t, rtok_t = [], []
    for c in range(RC // RT):
        acc = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)           # a full bank: one multi-matmul group
        oh = sb((T, RT), bf16)
        for e in range(E_L):
            nisa.tensor_scalar(dst=oh, data=iorow[0:T, c * RT:(c + 1) * RT], op0=nl.equal, operand0=r[:, e:e + 1])
            nisa.nc_matmul(dst=acc[0:RT, 0:4], stationary=oh, moving=vall[:, e, :], accumulate=e > 0)
        rows = sb((RT, 4))
        nisa.tensor_copy(dst=rows, src=acc[0:RT, 0:4])
        rtok = sb((RT, 1))                                              # tok + (1 - occ) * T
        nisa.tensor_scalar(dst=rtok, data=rows[:, 3:4], op0=nl.multiply, operand0=float(-T), op1=nl.add,
                           operand1=float(T))
        nisa.tensor_tensor(dst=rtok, data1=rtok, data2=rows[:, 0:1], op=nl.add)
        rows_t.append(rows)
        rtok_t.append(rtok)

    if private or pid == 0:
        def put(dst_hbm, x, shape, dt=i32):
            y = sb(shape, dt)
            nisa.tensor_copy(dst=y, src=x)
            nisa.dma_copy(dst=dst_hbm, src=y)

        put(o_item_e[0:E_L, :], item_e, (E_L, 1))
        z = sb((E_L, T), i32)
        nisa.memset(dst=z, value=0)
        nisa.dma_copy(dst=o_item_e[E_L:E_L + 1, :], src=z[0:1, 0:1])
        nisa.dma_copy(dst=o_src, src=z)
        put(o_dst, dst, (E_L, T))
        nrow = sb((1, NI_W))
        nisa.memset(dst=nrow, value=0.0)
        nisa.tensor_scalar(dst=nrow, data=nrow, op0=nl.add, operand0=nact[0:1, 0:1])
        put(o_nit, nrow, (1, NI_W))
        for c, (rows, rtok) in enumerate(zip(rows_t, rtok_t)):
            r0, r1 = c * RT, (c + 1) * RT
            put(o_rtok[r0:r1, :], rtok, (RT, 1))
            nisa.dma_copy(dst=o_rw[r0:r1, :], src=rows[:, 1:2])
            put(o_rsl[r0:r1, :], rows[:, 2:3], (RT, 1))
    if private:
        return (o_item_e, o_src, o_dst, o_nit, o_rtok, o_rw, o_rsl), tuple(t_ for st in sets for t_ in st)
    return o_item_e, o_src, o_dst, o_nit, o_rtok, o_rw, o_rsl


def local_rep(local):
    """[E_L] global expert ids of this core's slots -> [128, E_L] fp32 (the kernel's `local_rep` input)."""
    import torch
    return local.float().view(1, -1).repeat(128, 1).contiguous()
