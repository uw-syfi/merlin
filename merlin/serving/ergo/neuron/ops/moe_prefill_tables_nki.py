"""Compact NKI kernel for deterministic dense-combine EP prefill work tables (`prefill_tables_dev(..., det=True)`).

Builds the exact same tables as `moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)`:
    item_e     [W, 1]   int32  — local expert slot of each work item (even rows: prog 0, odd rows: prog 1)
    item_src   [W, 128] int32  — token index in [0, T-1] for valid slots, T for padding
    n_items    [2, 1]   int32  — equal padded trip count [n_max, n_max] across LNC2 programs
    slot_w     [W, 128] fp32   — routing weight for valid slots, 0.0 for padding

Design:
- Pass 1 bulk-loads all [T, K] ids and weights in 2 wide DMAs into [128, NB, K] and matches each of the E_L
  local experts across all NB * K columns in wide VectorE ops.
- Pass 2 precomputes all [128, NB] scatter offsets in wide VectorE ops and scatters packed (tok_id, slot_w)
  into parity-disjoint rows of a staging buffer (1 indirect scatter per (expert, chunk), zero inter-chunk WAR),
  then Pass 3 unpacks contiguously into `o_item_src` and `o_slot_w`.
Program 0 writes even rows, Program 1 writes odd rows (disjoint 512-byte rows; no cross-core barrier needed).
"""

import nki.isa as nisa
import nki.language as nl

P = 128


def prefill_tables_kernel(ids, w, local_rep, W: int):
    """Deterministic EP prefill table builder (LNC2 SPMD)."""
    T, K = ids.shape
    E_L = local_rep.shape[1]
    assert E_L >= 1 and E_L <= 16 and T >= 1 and W >= 1, (T, K, E_L, W)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert nprog in (1, 2), nprog

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    NB = (T + P - 1) // P

    def sb(shape, dt=f32):
        return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)

    def ps(shape, dt=f32):
        return nl.ndarray(shape, dtype=dt, buffer=nl.psum)

    # Outputs in shared HBM
    o_item_e = nl.ndarray((W, 1), dtype=i32, buffer=nl.shared_hbm)
    o_item_src = nl.ndarray((W, P), dtype=i32, buffer=nl.shared_hbm)
    o_n_items = nl.ndarray((2, 1), dtype=i32, buffer=nl.shared_hbm)
    o_slot_w = nl.ndarray((W, P), dtype=f32, buffer=nl.shared_hbm)

    # Packed staging buffer [W * P, 2] fp32 (parity-disjoint rows: prog 0 even rows, prog 1 odd rows)
    packed = nl.ndarray((W * P, 2), dtype=f32, buffer=nl.shared_hbm)

    # Constants
    pcol_i = sb((P, 1), i32)
    nisa.iota(dst=pcol_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    d = sb((P, P), i32)
    nisa.iota(dst=d, pattern=[[1, P]], offset=0, channel_multiplier=-1)  # d[k, m] = m - k
    df = sb((P, P), f32)
    nisa.tensor_copy(dst=df, src=d)
    utri = sb((P, P), f32)
    nisa.tensor_scalar(dst=utri, data=df, op0=nl.greater, operand0=0.0)  # utri[k, m] = 1 iff k < m
    utri_b = sb((P, P), bf16)
    nisa.tensor_copy(dst=utri_b, src=utri)
    ones_b = sb((P, P), bf16)
    nisa.memset(dst=ones_b, value=1.0)

    loc = sb((P, E_L), f32)
    nisa.dma_copy(dst=loc, src=local_rep[0:P, 0:E_L])

    # Pass 1: bulk-load ids [P, NB, K] and w [P, NB, K] in 2 DMAs (plus tail DMA if T % P != 0)
    idi_all = sb((P, NB, K), i32)
    wsb_all = sb((P, NB, K), f32)
    n_full = T // P
    rem_t = T - n_full * P
    if rem_t > 0:
        nisa.memset(dst=idi_all[:, NB - 1, :], value=-1)
        nisa.memset(dst=wsb_all[:, NB - 1, :], value=0.0)
    if n_full > 0:
        pat_full = [[K, P], [P * K, n_full], [1, K]]
        nisa.dma_copy(dst=idi_all[:, 0:n_full, :], src=ids.ap(pattern=pat_full, offset=0))
        nisa.dma_copy(dst=wsb_all[:, 0:n_full, :], src=w.ap(pattern=pat_full, offset=0))
    if rem_t > 0:
        nisa.dma_copy(dst=idi_all[0:rem_t, NB - 1, :], src=ids[n_full * P : T, 0:K])
        nisa.dma_copy(dst=wsb_all[0:rem_t, NB - 1, :], src=w[n_full * P : T, 0:K])

    idf_flat = sb((P, NB * K), f32)
    nisa.tensor_copy(dst=idf_flat, src=idi_all.reshape((P, NB * K)))
    wsb_flat = wsb_all.reshape((P, NB * K))

    # Match each expert across ALL NB * K entries in wide VectorE ops
    m_all = sb((P, E_L, NB), bf16)
    wl_all = sb((P, E_L, NB), f32)
    eq_flat = sb((P, NB * K), f32)
    eqw_flat = sb((P, NB * K), f32)
    hit_e = sb((P, NB), f32)
    wl_e = sb((P, NB), f32)

    for e in range(E_L):
        nisa.tensor_scalar(dst=eq_flat, data=idf_flat, op0=nl.equal, operand0=loc[:, e : e + 1])
        nisa.tensor_tensor(dst=eqw_flat, data1=eq_flat, data2=wsb_flat, op=nl.multiply)
        eq_3d = eq_flat.reshape((P, NB, K))
        eqw_3d = eqw_flat.reshape((P, NB, K))
        nisa.tensor_copy(dst=hit_e, src=eq_3d[:, :, 0])
        nisa.tensor_copy(dst=wl_e, src=eqw_3d[:, :, 0])
        for k in range(1, K):
            nisa.tensor_tensor(dst=hit_e, data1=hit_e, data2=eq_3d[:, :, k], op=nl.add)
            nisa.tensor_tensor(dst=wl_e, data1=wl_e, data2=eqw_3d[:, :, k], op=nl.add)
        nisa.tensor_scalar(dst=hit_e, data=hit_e, op0=nl.greater, operand0=0.0)
        nisa.tensor_copy(dst=m_all[:, e, :], src=hit_e)
        nisa.tensor_copy(dst=wl_all[:, e, :], src=wl_e)

    # Per-chunk counts [P, E_L * NB] via batched matmul: ones_b.T @ m_all
    EN = E_L * NB
    chunk_cnt_f = sb((P, EN), f32)
    for col0 in range(0, EN, 512):
        w_c = min(512, EN - col0)
        cc_ps = ps((P, w_c), f32)
        nisa.nc_matmul(
            dst=cc_ps,
            stationary=ones_b,
            moving=m_all.reshape((P, EN))[:, col0 : col0 + w_c],
            accumulate=False,
        )
        nisa.tensor_copy(dst=chunk_cnt_f[:, col0 : col0 + w_c], src=cc_ps)
    chunk_cnt_3d = chunk_cnt_f.reshape((P, E_L, NB))
    chunk_cnt = sb((P, E_L, NB), i32)
    nisa.tensor_copy(dst=chunk_cnt, src=chunk_cnt_3d)

    # Total count per expert [P, E_L]
    cnt_f = sb((P, E_L), f32)
    for e in range(E_L):
        nisa.tensor_reduce(dst=cnt_f[:, e : e + 1], data=chunk_cnt_3d[:, e, :], op=nl.add, axis=1)
    cnt_i = sb((P, E_L), i32)
    nisa.tensor_copy(dst=cnt_i, src=cnt_f)
    nit_i = sb((P, E_L), i32)
    nisa.tensor_scalar(dst=nit_i, data=cnt_i, op0=nl.add, operand0=P - 1)
    nisa.tensor_scalar(dst=nit_i, data=nit_i, op0=nl.right_shift, operand0=7)

    # Per-parity cumulative item counts & first_p[e]
    first_p = [sb((P, 1), i32) for _ in range(E_L)]
    tot_p = [sb((P, 1), i32), sb((P, 1), i32)]
    nisa.memset(dst=tot_p[0], value=0)
    nisa.memset(dst=tot_p[1], value=0)
    for e in range(E_L):
        ep = e % 2
        nisa.tensor_copy(dst=first_p[e], src=tot_p[ep])
        nisa.tensor_tensor(dst=tot_p[ep], data1=tot_p[ep], data2=nit_i[:, e : e + 1], op=nl.add)

    # Program 0 writes n_items [2, 1] and item_e [W, 1]
    if pid == 0:
        n_max = sb((P, 1), i32)
        nisa.tensor_tensor(dst=n_max, data1=tot_p[0], data2=tot_p[1], op=nl.maximum)
        nisa.dma_copy(dst=o_n_items[0:2, 0:1], src=n_max[0:2, 0:1])

        cum_p = [sb((P, 1), i32) for _ in range(E_L)]
        for e in range(E_L):
            nisa.tensor_tensor(dst=cum_p[e], data1=first_p[e], data2=nit_i[:, e : e + 1], op=nl.add)

        for w0 in range(0, W, P):
            nw_tile = min(P, W - w0)
            wi = sb((P, 1), i32)
            nisa.tensor_scalar(dst=wi, data=pcol_i, op0=nl.add, operand0=w0)
            prow = sb((P, 1), i32)
            nisa.tensor_scalar(dst=prow, data=wi, op0=nl.bitwise_and, operand0=1)
            krow = sb((P, 1), i32)
            nisa.tensor_scalar(dst=krow, data=wi, op0=nl.right_shift, operand0=1)

            ie_out = sb((P, 1), i32)
            nisa.memset(dst=ie_out, value=0)
            prow_f = sb((P, 1), f32)
            nisa.tensor_copy(dst=prow_f, src=prow)
            krow_f = sb((P, 1), f32)
            nisa.tensor_copy(dst=krow_f, src=krow)

            for ep in range(2):
                is_ep = sb((P, 1), f32)
                nisa.tensor_scalar(dst=is_ep, data=prow_f, op0=nl.equal, operand0=float(ep))
                default_e = min(ep, E_L - 1)
                chosen = sb((P, 1), f32)
                nisa.memset(dst=chosen, value=float(default_e))
                ep_experts = [e for e in range(E_L) if e % 2 == ep]
                for e in reversed(ep_experts):
                    cum_f = sb((P, 1), f32)
                    nisa.tensor_copy(dst=cum_f, src=cum_p[e])
                    lt = sb((P, 1), f32)
                    nisa.tensor_tensor(dst=lt, data1=krow_f, data2=cum_f, op=nl.less)
                    diff = sb((P, 1), f32)
                    nisa.tensor_scalar(
                        dst=diff, data=chosen, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(e)
                    )
                    nisa.tensor_tensor(dst=diff, data1=diff, data2=lt, op=nl.multiply)
                    nisa.tensor_tensor(dst=chosen, data1=chosen, data2=diff, op=nl.add)

                chosen_m = sb((P, 1), f32)
                nisa.tensor_tensor(dst=chosen_m, data1=chosen, data2=is_ep, op=nl.multiply)
                chosen_i = sb((P, 1), i32)
                nisa.tensor_copy(dst=chosen_i, src=chosen_m)
                nisa.tensor_tensor(dst=ie_out, data1=ie_out, data2=chosen_i, op=nl.add)

            nisa.dma_copy(dst=o_item_e[w0 : w0 + nw_tile, 0:1], src=ie_out[0:nw_tile, 0:1])

    # Initialize this program's parity rows of `packed [W * P, 2]` to (float(T), 0.0)
    parities = (pid,) if nprog == 2 else (0, 1)
    init_tile = sb((P, P, 2), f32)
    nisa.memset(dst=init_tile[:, :, 0], value=float(T))
    nisa.memset(dst=init_tile[:, :, 1], value=0.0)
    init_flat = init_tile.reshape((P, P * 2))

    if nprog == 1:
        for w0 in range(0, W, P):
            nr = min(P, W - w0)
            nisa.dma_copy(
                dst=packed.ap(pattern=[[P * 2, nr], [1, P * 2]], offset=w0 * P * 2),
                src=init_flat[0:nr, 0 : P * 2],
            )
    else:
        n_my_rows = (W - pid + 1) // 2
        for k0 in range(0, n_my_rows, P):
            nr = min(P, n_my_rows - k0)
            row_start = pid + 2 * k0
            nisa.dma_copy(
                dst=packed.ap(pattern=[[2 * P * 2, nr], [1, P * 2]], offset=row_start * P * 2),
                src=init_flat[0:nr, 0 : P * 2],
            )

    # In-chunk exclusive prefix sums for ALL (e, c) in one batched matmul
    pos_all_f = sb((P, EN), f32)
    for col0 in range(0, EN, 512):
        w_c = min(512, EN - col0)
        p_ps = ps((P, w_c), f32)
        nisa.nc_matmul(
            dst=p_ps,
            stationary=utri_b,
            moving=m_all.reshape((P, EN))[:, col0 : col0 + w_c],
            accumulate=False,
        )
        nisa.tensor_copy(dst=pos_all_f[:, col0 : col0 + w_c], src=p_ps)
    pos_all_3d = pos_all_f.reshape((P, E_L, NB))

    # Pass 2: precompute all [P, NB] scatter offsets in wide VectorE ops, then scatter packed (tok_id, wl)
    my_experts = [e for e in range(E_L) if e % 2 in parities]
    run_all = {e: sb((P, NB), i32) for e in my_experts}
    if NB <= P:
        # Exact exclusive prefix sum over NB chunks via TensorE (chunk counts <= 128 are bf16-exact;
        # prefix sums up to T are split into hi+lo bf16 for exact fp32 broadcast to [P, NB]).
        ones_1p = sb((1, P), bf16)
        nisa.memset(dst=ones_1p, value=1.0)
        cc_1b = sb((1, NB), bf16)
        cc_nb_b = sb((NB, 1), bf16)
        run_nb_f = sb((NB, 1), f32)
        run_hi_b = sb((NB, 1), bf16)
        run_hi_f = sb((NB, 1), f32)
        run_lo_f = sb((NB, 1), f32)
        run_lo_b = sb((NB, 1), bf16)
        run_hi_1 = sb((1, NB), bf16)
        run_lo_1 = sb((1, NB), bf16)
        for e in my_experts:
            nisa.tensor_copy(dst=cc_1b, src=chunk_cnt_3d[0:1, e, 0:NB])
            t_ps = ps((NB, 1), bf16)
            nisa.nc_transpose(dst=t_ps, data=cc_1b, engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=cc_nb_b, src=t_ps)
            r_ps = ps((NB, 1), f32)
            nisa.nc_matmul(dst=r_ps, stationary=utri_b[0:NB, 0:NB], moving=cc_nb_b, accumulate=False)
            nisa.tensor_copy(dst=run_nb_f, src=r_ps)
            nisa.tensor_copy(dst=run_hi_b, src=run_nb_f)
            nisa.tensor_copy(dst=run_hi_f, src=run_hi_b)
            nisa.tensor_tensor(dst=run_lo_f, data1=run_nb_f, data2=run_hi_f, op=nl.subtract)
            nisa.tensor_copy(dst=run_lo_b, src=run_lo_f)
            th_ps = ps((1, NB), bf16)
            nisa.nc_transpose(dst=th_ps, data=run_hi_b, engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=run_hi_1, src=th_ps)
            tl_ps = ps((1, NB), bf16)
            nisa.nc_transpose(dst=tl_ps, data=run_lo_b, engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=run_lo_1, src=tl_ps)
            br_ps = ps((P, NB), f32)
            nisa.nc_matmul(dst=br_ps, stationary=ones_1p, moving=run_hi_1, accumulate=False)
            nisa.nc_matmul(dst=br_ps, stationary=ones_1p, moving=run_lo_1, accumulate=True)
            nisa.tensor_copy(dst=run_all[e], src=br_ps)
    else:
        cur_run = sb((P, 1), i32)
        for e in my_experts:
            nisa.memset(dst=cur_run, value=0)
            for c in range(NB):
                nisa.tensor_copy(dst=run_all[e][:, c : c + 1], src=cur_run)
                nisa.tensor_tensor(dst=cur_run, data1=cur_run, data2=chunk_cnt[:, e, c : c + 1], op=nl.add)

    tok_all_i = sb((P, NB), i32)
    nisa.iota(dst=tok_all_i, pattern=[[P, NB]], offset=0, channel_multiplier=1)
    tok_all_f = sb((P, NB), f32)
    nisa.tensor_copy(dst=tok_all_f, src=tok_all_i)

    flat_all = {e: sb((P, NB), i32) for e in my_experts}
    pos_e_i = sb((P, NB), i32)
    g_pos_e = sb((P, NB), i32)
    q_e = sb((P, NB), i32)
    flat_f = sb((P, NB), f32)
    m_e_f = sb((P, NB), f32)
    base_e_col_i = sb((P, 1), i32)
    base_e_col_f = sb((P, 1), f32)
    for e in my_experts:
        nisa.tensor_scalar(
            dst=base_e_col_i, data=first_p[e], op0=nl.multiply, operand0=256, op1=nl.add, operand1=(e % 2) * P
        )
        nisa.tensor_copy(dst=base_e_col_f, src=base_e_col_i)
        nisa.tensor_copy(dst=pos_e_i, src=pos_all_3d[:, e, :])
        nisa.tensor_tensor(dst=g_pos_e, data1=run_all[e], data2=pos_e_i, op=nl.add)
        nisa.tensor_scalar(dst=q_e, data=g_pos_e, op0=nl.right_shift, operand0=7)
        nisa.tensor_scalar(dst=flat_all[e], data=q_e, op0=nl.left_shift, operand0=7)
        nisa.tensor_tensor(dst=flat_all[e], data1=flat_all[e], data2=g_pos_e, op=nl.add)
        nisa.tensor_copy(dst=flat_f, src=flat_all[e])
        nisa.tensor_scalar(dst=flat_f, data=flat_f, op0=nl.add, operand0=base_e_col_f)
        nisa.tensor_copy(dst=m_e_f, src=m_all[:, e, :])
        nisa.tensor_scalar(dst=flat_f, data=flat_f, op0=nl.add, operand0=1.0)
        nisa.tensor_tensor(dst=flat_f, data1=flat_f, data2=m_e_f, op=nl.multiply)
        nisa.tensor_scalar(dst=flat_f, data=flat_f, op0=nl.add, operand0=-1.0)
        nisa.tensor_copy(dst=flat_all[e], src=flat_f)

    for e in my_experts:
        pk_all = sb((P, NB, 2), f32)
        nisa.tensor_copy(dst=pk_all[:, :, 0], src=tok_all_f)
        nisa.tensor_copy(dst=pk_all[:, :, 1], src=wl_all[:, e, :])
        for c in range(NB):
            nisa.dma_copy(
                dst=packed.ap(
                    pattern=[[2, P], [1, 2]], offset=0, vector_offset=flat_all[e][:, c : c + 1], indirect_dim=0
                ),
                src=pk_all[:, c, :],
                oob_mode=nisa.oob_mode.skip,
            )

    # Pass 3: contiguous unpack of this program's parity rows from `packed` -> o_item_src, o_slot_w
    pk_tile = sb((P, P, 2), f32)
    pk_flat = pk_tile.reshape((P, P * 2))
    src_i_tile = sb((P, P), i32)

    if nprog == 1:
        for w0 in range(0, W, P):
            nr = min(P, W - w0)
            nisa.dma_copy(
                dst=pk_flat[0:nr, 0 : P * 2],
                src=packed.ap(pattern=[[P * 2, nr], [1, P * 2]], offset=w0 * P * 2),
            )
            nisa.tensor_copy(dst=src_i_tile[0:nr, 0:P], src=pk_tile[0:nr, 0:P, 0])
            nisa.dma_copy(dst=o_item_src[w0 : w0 + nr, 0:P], src=src_i_tile[0:nr, 0:P])
            nisa.dma_copy(dst=o_slot_w[w0 : w0 + nr, 0:P], src=pk_tile[0:nr, 0:P, 1])
    else:
        n_my_rows = (W - pid + 1) // 2
        for k0 in range(0, n_my_rows, P):
            nr = min(P, n_my_rows - k0)
            row_start = pid + 2 * k0
            nisa.dma_copy(
                dst=pk_flat[0:nr, 0 : P * 2],
                src=packed.ap(pattern=[[2 * P * 2, nr], [1, P * 2]], offset=row_start * P * 2),
            )
            nisa.tensor_copy(dst=src_i_tile[0:nr, 0:P], src=pk_tile[0:nr, 0:P, 0])
            pat_out = [[2 * P, nr], [1, P]]
            nisa.dma_copy(dst=o_item_src.ap(pattern=pat_out, offset=row_start * P), src=src_i_tile[0:nr, 0:P])
            nisa.dma_copy(dst=o_slot_w.ap(pattern=pat_out, offset=row_start * P), src=pk_tile[0:nr, 0:P, 1])

    return (o_item_e, o_item_src, o_n_items, o_slot_w)
