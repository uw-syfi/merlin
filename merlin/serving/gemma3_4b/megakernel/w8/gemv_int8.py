"""Int8 (and bf16) weight GEMV recipes for one rank, NKI, natural row layout (plan 5).

All recipes share the head's contract (gemma_kernel._gemv + _scale_col):
  acc[p, t] = sum_k W[p*T + t, k] * v[k]   (T = rows // 128), W rows from element w_off of w,
  vb is v broadcast to all 128 partitions ([128, cols] bf16).
They differ in how the per-row multiply-reduce is spread over the engines:
  "vec"     : Vector scalar_tensor_tensor (multiply, add-reduce) on every row tile (head).
  "vec_bf"  : DMA casts int8 -> bf16 on the way in; Vector STT on bf16 data.
  "split"   : row tiles split between Vector STT and a GpSimd multiply + ScalarE add-reduce
              pipeline (ratio n_vec : n_alt over each group of tiles).
"""
import nki.isa as nisa
import nki.language as nl

P = 128
F32 = nl.float32
BF16 = nl.bfloat16


def _sb(shape, dt):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def _after(ins, after):
    if after:
        ins.depends_on(*after, kind=nisa.dependency.runtime)
    return ins


def gemv(w, w_off, rows, cols, vb, wdt, mode="vec", group=4, pattern="v",
         dge=None, load_dt=None, after=None, t0=0, nt=None, acc=None, a0=0):
    """acc[p, a0 + i] = sum_k W[p*T + t0 + i, k] * v[k] for i < nt (default: all T tiles).

    pattern assigns row tile i to an engine recipe by pattern[i % len(pattern)]:
      "v": Vector scalar_tensor_tensor multiply + add-reduce (one Vector pass);
      "g": GpSimd tensor_tensor multiply (bf16 out) + ScalarE activation copy add-reduce;
      "t": Vector tensor_tensor multiply (bf16 out) + ScalarE activation copy add-reduce.
    Tiles are loaded as int8 (mode "vec") or DMA-cast to bf16 (any other mode; GpSimd
    rejects mixed int8/bf16 tensor_tensor). Returns the [128, *] fp32 acc tile."""
    T = rows // P
    if nt is None:
        nt = T - t0
    g = min(group, nt)
    while nt % g:
        g -= 1
    if acc is None:
        acc = _sb((P, nt), F32)
    junk = _sb((P, cols), BF16)
    if load_dt is None:
        load_dt = wdt if mode == "vec" else BF16
    kw = {} if dge is None else {"dge_mode": dge}
    for gi in range(nt // g):
        wt = _sb((P, g, cols), load_dt)
        _after(nisa.dma_copy(dst=wt, src=w.ap(pattern=[[T * cols, P], [cols, g], [1, cols]],
                                              offset=w_off + (t0 + gi * g) * cols), **kw), after)
        for j in range(g):
            i = gi * g + j
            kind = pattern[i % len(pattern)]
            r = acc[:, a0 + i:a0 + i + 1]
            if kind in "gt":
                prod = _sb((P, cols), BF16)
                eng = nisa.engine.gpsimd if kind == "g" else nisa.engine.vector
                nisa.tensor_tensor(dst=prod, data1=wt[:, j, :], data2=vb, op=nl.multiply,
                                   engine=eng)
                junk2 = _sb((P, cols), BF16)
                nisa.activation(dst=junk2, op=nl.copy, data=prod, reduce_op=nl.add,
                                reduce_res=r, reduce_cmd=nisa.reduce_cmd.reset_reduce)
            else:
                nisa.scalar_tensor_tensor(dst=junk, data=wt[:, j, :], op0=nl.multiply,
                                          operand0=1.0, op1=nl.multiply, operand1=vb,
                                          reduce_op=nl.add, reduce_res=r)
    return acc


def gemv_cores(w, w_off, rows, cols, vb, wdt, after=None, **kw):
    """gemv with the row tiles split between the 2 physical cores of the LNC=2 rank.

    Core c computes tiles [c*T/2, (c+1)*T/2), writes them to a shared-HBM exchange buffer,
    meets the other core at a core_barrier and reads back the whole [128, T] acc, so both
    cores leave with the same result as gemv()."""
    T = rows // P
    c = nl.program_id(0)
    n = nl.num_programs()
    if n == 1:
        return gemv(w, w_off, rows, cols, vb, wdt, after=after, **kw)
    h = T // 2
    part = gemv(w, w_off, rows, cols, vb, wdt, after=after, t0=c * h, nt=h, **kw)
    xch = nl.ndarray((P, T), dtype=F32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=xch[:, c * h:(c + 1) * h], src=part)
    nisa.core_barrier(data=xch, cores=(0, 1))
    acc = _sb((P, T), F32)
    nisa.dma_copy(dst=acc, src=xch)
    return acc


def dma_only(w, w_off, rows, cols, wdt, group=4, dge=None, after=None, load_dt=None):
    """Stream the weight rows into SBUF with the same DMA pattern (DMA-cast to load_dt when
    given); the only compute is a 1-element Vector copy per tile so the DMA is kept."""
    T = rows // P
    g = min(group, T)
    while T % g:
        g -= 1
    kw = {} if dge is None else {"dge_mode": dge}
    ins = []
    sink = _sb((P, T // g), F32)
    for gi in range(T // g):
        wt = _sb((P, g, cols), load_dt or wdt)
        ins.append(_after(nisa.dma_copy(dst=wt, src=w.ap(pattern=[[T * cols, P], [cols, g], [1, cols]],
                                                         offset=w_off + gi * g * cols), **kw), after))
        nisa.tensor_copy(dst=sink[:, gi:gi + 1], src=wt[:, 0, 0:1])
    return ins


def scale_col(acc, scale, s_off, rows, out_dt):
    """Column-form acc times the per-row fp32 scale (rows p*T + t), cast to out_dt."""
    T = rows // P
    sc = _sb((P, T), F32)
    nisa.dma_copy(dst=sc, src=scale.ap(pattern=[[T, P], [1, T]], offset=s_off))
    y = _sb((P, T), out_dt)
    nisa.tensor_tensor(dst=y, data1=acc, data2=sc, op=nl.multiply)
    return y
