"""One NKI kernel for a whole Qwen3-30B-A3B decode step on one TP rank.

Geometry (per rank, TP=4 on one Trainium2 chip, LNC=2):
  hidden H=2048, 8 local query heads + 1 local KV head of dim 128,
  32 local experts (of 128, top-8 routing), intermediate 768,
  vocab shard 37984, context 128 (the new token sits at position 128).

Layouts used throughout (P = 128 partitions):
  "cols" layout of a length-N vector v (N = 128*T): an SBUF tile [128, T] with
      tile[p, t] = v[t*128 + p].  Matvec outputs land in this layout.
  "bcast" layout: an SBUF tile [128, N] holding the whole vector on every
      partition.  Matvecs read their input in this layout.

Matvecs y = W @ x run on the Vector Engine: W rows are streamed from HBM
(each row is contiguous), multiplied by the broadcast x and reduced along
the free dim in fp32 (scalar_tensor_tensor with reduce_res).

The kernel runs with LNC=2: it is traced once per physical core
(nl.program_id(0) = 0/1, a Python int at trace time).  Every weight matvec
is split between the two cores (output rows, or the input dim with a partial
sum); halves are exchanged with nisa.sendrecv / folded with
nisa.sendrecv_compute, so both cores hold identical full vectors before each
cross-rank collective, which is issued identically on both.  Small work
(norms, attention, router) runs redundantly on both cores.

Phases per layer (each is one function below):
  rmsnorm1 -> qkv_proj -> qk_norm_rope_kv_write -> attention -> o_proj
  -> exchange_sum -> rmsnorm2 -> router_topk -> experts (selected local
  experts only, dynamic DMA) -> exchange_sum.
Then final_norm -> lm_head -> argmax (cross-rank).

Cross-rank exchanges (after the two physical cores are folded) are one SBUF
all_gather each over the 4 logical ranks (exchange_sum: gather of the [128,16]
fp32 partials and a local sum in fixed rank order, bitwise identical on every
rank and core; argmax: one gather of (rank max, rank first index) pairs).
An SBUF all_gather writes straight into the peers' dst at the dst's address,
and the two per-core traces allocate SBUF differently, so the dst is pinned
(Ctx.gbuf, same address on every core, ping-pong); an unpinned dst hung on
the device (j37, j40 "plain").
"""

from __future__ import annotations

import os
import threading

import numpy as np

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

P = 128
H = 2048
HT = H // P            # 16
D = 128
QH = 8                 # local query heads
EL = 32                # local experts
NE = 128               # global experts
TOPK = 8
I = 768
IT = I // P            # 6
V = 37984              # local vocab shard
VT = V // P            # 296 full tiles
VTAIL = V - VT * P     # 96
CTX = 128
POS = 128
EPS = 1e-6
NEG = -3.0e38
BIG = 262144.0         # > any vocab index and exact in fp32 arithmetic with it
F32 = nl.float32
BF16 = nl.bfloat16


NR = 4                 # TP ranks (logical cores in c.rg)
# cross-rank exchange mechanism (trace time): "pin" or "arslot" (gather_ranks)
XCHG = os.environ.get("QMK_XCHG", "pin")
GBUF_ADDR = 211904      # per-partition byte offset (after the 16 KiB reserve) near the top: j40 compile hit "out of bound" at 223 KiB

_TLS = threading.local()


def _nd(shape, dtype, buffer, name):
    """nl.ndarray with a unique name (NKI requires unique op names).

    The counter is per thread and reset at the start of each per-core trace.
    """
    _TLS.n = getattr(_TLS, "n", 0) + 1
    return nl.ndarray(shape, dtype=dtype, buffer=buffer, name=f"{name}_{_TLS.n}")


def _bf16_round(a: np.ndarray) -> np.ndarray:
    """Round fp32 to the nearest bf16 (ties to even), returned as fp32."""
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def _rope_cols(pos: int):
    inv = 1e6 ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    f = pos * inv
    emb = np.concatenate([f, f])
    cos = _bf16_round(np.cos(emb).astype(np.float32)).reshape(D, 1)
    sin = _bf16_round(np.sin(emb).astype(np.float32)).reshape(D, 1)
    return cos, sin


def _rot_matrix() -> np.ndarray:
    """R[k, m] so that (R^T q)[m] = rot_half(q)[m]."""
    r = np.zeros((D, D), dtype=np.float32)
    half = D // 2
    for m in range(half):
        r[m + half, m] = -1.0
    for m in range(half, D):
        r[m - half, m] = 1.0
    return r


# ----------------------------------------------------------------------------
# Small building blocks
# ----------------------------------------------------------------------------

class Ctx:
    """Constants and scratch shared by the phases."""

    def __init__(self, pe):
        self.pe = pe
        self.pid = nl.program_id(0)
        self.oth = 1 - self.pid
        self.rg = ncc.ReplicaGroup([[0, 1, 2, 3]])
        self.ident = nl.shared_identity_matrix(P, dtype=BF16)
        self.ones_bf = _nd((P, P), dtype=BF16, buffer=nl.sbuf, name="ones_bf")
        nisa.memset(dst=self.ones_bf, value=1.0)
        self.ones_f = _nd((P, P), dtype=F32, buffer=nl.sbuf, name="ones_f")
        nisa.memset(dst=self.ones_f, value=1.0)
        cos, sin = _rope_cols(POS)
        cos_h = nl.shared_constant(cos)
        sin_h = nl.shared_constant(sin)
        rot_h = nl.shared_constant(_rot_matrix())
        self.cos = _nd((D, 1), dtype=F32, buffer=nl.sbuf, name="cos")
        self.sin = _nd((D, 1), dtype=F32, buffer=nl.sbuf, name="sin")
        nisa.dma_copy(dst=self.cos, src=cos_h)
        nisa.dma_copy(dst=self.sin, src=sin_h)
        rot_f = _nd((D, D), dtype=F32, buffer=nl.sbuf, name="rot_f")
        nisa.dma_copy(dst=rot_f, src=rot_h)
        self.rot = _nd((D, D), dtype=BF16, buffer=nl.sbuf, name="rot")
        nisa.tensor_copy(dst=self.rot, src=rot_f)
        # partition index p as fp32 [128, 1]
        self.pidx = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="pidx")
        nisa.iota(dst=self.pidx, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        # rank of this logical core (lookup through rank_id register)
        lut = nl.shared_constant(np.arange(4, dtype=np.int32).reshape(4, 1))
        self.rank_i = _nd((1, 1), dtype=nl.int32, buffer=nl.sbuf, name="rank_i")
        nisa.dma_copy(dst=self.rank_i, src=lut.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                  scalar_offset=ncc.rank_id(), indirect_dim=0))
        self.rank_f = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="rank_f")
        nisa.tensor_copy(dst=self.rank_f, src=self.rank_i)
        # HBM scratch for small layout changes (column <-> row, broadcast)
        self.scr_col = _nd((P, 1), dtype=F32, buffer=nl.private_hbm, name="scr_col")
        self.scr_col2 = _nd((P, 1), dtype=F32, buffer=nl.private_hbm, name="scr_col2")
        self.scr_row = _nd((1, TOPK), dtype=F32, buffer=nl.private_hbm, name="scr_row")
        # cross-rank gather buffers (see gather_ranks)
        self.gi = 0
        if XCHG == "pin":
            # SBUF all_gather writes straight into the peers' dst; the two
            # per-core traces allocate differently, so pin the dst to the same
            # address on every core, outside the compiler's dynamic range use,
            # and ping-pong two of them (exchange N+2 cannot start anywhere
            # before this core has consumed exchange N's result).
            self.gbuf = [nl.ndarray((P, NR * HT), dtype=F32, buffer=nl.sbuf, name=f"gbuf{i}",
                                    address=(0, GBUF_ADDR + i * NR * HT * 4))
                         for i in range(2)]
        elif XCHG == "arslot":
            # slot masks: msk[:, r] = (rank == r) on every partition
            rs = _nd((1, 1), dtype=F32, buffer=nl.private_hbm, name="scr_rank")
            nisa.dma_copy(dst=rs, src=self.rank_f)
            rcol = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="rank_col")
            nisa.dma_copy(dst=rcol, src=rs.ap(pattern=[[0, P], [1, 1]], offset=0))
            self.msk = _nd((P, NR), dtype=F32, buffer=nl.sbuf, name="rank_msk")
            for r in range(NR):
                nisa.tensor_scalar(dst=self.msk[:, r:r + 1], data=rcol, op0=nl.equal,
                                   operand0=float(r))


def load_cols(src_1d, offset, T, dtype=BF16, name="cols"):
    """DMA a length-128*T HBM vector (at element offset) into cols layout."""
    t = _nd((P, T), dtype=dtype, buffer=nl.sbuf, name=name)
    nisa.dma_copy(dst=t, src=src_1d.ap(pattern=[[1, P], [P, T]], offset=offset))
    return t


def rmsnorm_cols(c: Ctx, x, w, T, name):
    """bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), x/w in cols layout [128, T]."""
    sq = _nd((P, T), dtype=F32, buffer=nl.sbuf, name=name + "_sq")
    nisa.tensor_tensor(dst=sq, data1=x, data2=x, op=nl.multiply)
    ss = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name=name + "_ss")
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1)
    tot = _nd((P, 1), dtype=F32, buffer=nl.psum, name=name + "_tot")
    nisa.nc_matmul(dst=tot, stationary=c.ones_f, moving=ss)
    ms = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name=name + "_ms")
    nisa.tensor_scalar(dst=ms, data=tot, op0=nl.multiply, operand0=1.0 / (P * T),
                       op1=nl.add, operand1=EPS)
    rstd = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name=name + "_rstd")
    nisa.activation(dst=rstd, op=nl.rsqrt, data=ms)
    t = _nd((P, T), dtype=BF16, buffer=nl.sbuf, name=name + "_t")
    nisa.tensor_scalar(dst=t, data=x, op0=nl.multiply, operand0=rstd)
    out = _nd((P, T), dtype=BF16, buffer=nl.sbuf, name=name + "_out")
    nisa.tensor_tensor(dst=out, data1=t, data2=w, op=nl.multiply)
    return out


def bcast_cols(c: Ctx, y, T, name):
    """cols layout [128, T] -> bcast layout [128, T*128] (bf16), via diag @ ones."""
    yf = _nd((P, T), dtype=F32, buffer=nl.sbuf, name=name + "_yf")
    nisa.tensor_copy(dst=yf, src=y)
    xb = _nd((P, T * P), dtype=BF16, buffer=nl.sbuf, name=name + "_xb")
    for g in range((T + 3) // 4):
        n = min(4, T - 4 * g)
        diag = _nd((P, n * P), dtype=BF16, buffer=nl.sbuf, name=name + "_diag")
        for j in range(n):
            t = 4 * g + j
            nisa.tensor_scalar(dst=diag[:, j * P:(j + 1) * P], data=c.ident,
                               op0=nl.multiply, operand0=yf[:, t:t + 1])
        ps = _nd((P, n * P), dtype=F32, buffer=nl.psum, name=name + "_ps")
        nisa.nc_matmul(dst=ps, stationary=c.ones_bf, moving=diag)
        nisa.tensor_copy(dst=xb[:, g * 4 * P:g * 4 * P + n * P], src=ps)
    return xb


def matvec(w_hbm, base, T, K, xb, y, name, tb=8, scalar_offset=None, indirect_dim=0,
           rows=P, col0=0, rs=None):
    """y[p, col0+t] = sum_k W[t*128+p, k] * xb[p, k] for t < T (fp32 accumulate).

    W rows start at element offset ``base`` of ``w_hbm``; each row has K
    contiguous elements.  With ``scalar_offset`` the base additionally moves
    by scalar_offset * stride(indirect_dim) at runtime (expert selection).
    """
    rs = K if rs is None else rs
    for t0 in range(0, T, tb):
        n = min(tb, T - t0)
        wt = _nd((P, n, K), dtype=BF16, buffer=nl.sbuf, name=name + "_w")
        pattern = [[rs, rows], [P * rs, n], [1, K]]
        if scalar_offset is None:
            src = w_hbm.ap(pattern=pattern, offset=base + t0 * P * rs)
        else:
            src = w_hbm.ap(pattern=pattern, offset=base + t0 * P * rs,
                           scalar_offset=scalar_offset, indirect_dim=indirect_dim)
        nisa.dma_copy(dst=wt[0:rows], src=src)
        for j in range(n):
            junk = _nd((P, K), dtype=BF16, buffer=nl.sbuf, name=name + "_junk")
            col = col0 + t0 + j
            nisa.scalar_tensor_tensor(dst=junk[0:rows], data=wt[0:rows, j, :], op0=nl.multiply,
                                      operand0=1.0, op1=nl.multiply, operand1=xb[0:rows],
                                      reduce_op=nl.add, reduce_res=y[0:rows, col:col + 1])


class PeIn:  # noqa: D101
    """TensorE matvec input built from a cols-layout vector x [128, C] (K = 128*C).

    Partition p = g*C + c of a weight block holds, for 128 rows, the 128
    contiguous k of chunk c (k = c*128 + j); S[p, j, g'] = x[c*128 + j] if
    g' == g else 0 (block diagonal), so nc_matmul(stationary=block[:, :, j],
    moving=S[:, j, :]) accumulated over j gives y in cols layout directly.
    """

    def __init__(self, c: Ctx, xcols, C, name):
        self.C = C
        self.G = pe_groups(C)
        NP = self.G * C
        a = _nd((P, NP), dtype=BF16, buffer=nl.sbuf, name=name + "_a")
        for g in range(self.G):
            nisa.tensor_copy(dst=a[:, g * C:(g + 1) * C], src=xcols)
        x2 = _nd((NP, P), dtype=BF16, buffer=nl.psum, name=name + "_x2")
        nisa.nc_transpose(dst=x2, data=a, engine=nisa.engine.tensor)
        io = _nd((NP, self.G), dtype=F32, buffer=nl.sbuf, name=name + "_io")
        nisa.iota(dst=io, pattern=[[-C, self.G]], offset=0, channel_multiplier=1)
        m1 = _nd((NP, self.G), dtype=F32, buffer=nl.sbuf, name=name + "_m1")
        nisa.tensor_scalar(dst=m1, data=io, op0=nl.greater_equal, operand0=0.0)
        m2 = _nd((NP, self.G), dtype=F32, buffer=nl.sbuf, name=name + "_m2")
        nisa.tensor_scalar(dst=m2, data=io, op0=nl.less, operand0=float(C))
        mask = _nd((NP, self.G), dtype=F32, buffer=nl.sbuf, name=name + "_mask")
        nisa.tensor_tensor(dst=mask, data1=m1, data2=m2, op=nl.multiply)
        self.S = _nd((NP, P, self.G), dtype=BF16, buffer=nl.sbuf, name=name + "_S")
        for g in range(self.G):
            nisa.tensor_scalar(dst=self.S[:, :, g], data=x2, op0=nl.multiply,
                               operand0=mask[:, g:g + 1])


def pe_tiles(w_hbm, base, T, rs, scalar_offset=None, indirect_dim=0):
    """Row-tile descriptors (w, offset of row 0, row stride, dyn offset, dim) of T tiles."""
    return [(w_hbm, base + t * P * rs, rs, scalar_offset, indirect_dim) for t in range(T)]


def pe_groups(C):
    return min(P // C, 16)


def pe_load(tiles, C, name, rows=P):
    """DMA the weight blocks of matvec_pe (can be issued early: a prefetch)."""
    G = pe_groups(C)
    T = len(tiles)
    blks = []
    for t0 in range(0, T, G):
        g = min(G, T - t0)
        blk = _nd((g * C, rows, P), dtype=BF16, buffer=nl.sbuf, name=name + "_blk")
        for gi in range(g):
            w_hbm, off, rs, so, idim = tiles[t0 + gi]
            pattern = [[P, C], [rs, rows], [1, P]]
            if so is None:
                src = w_hbm.ap(pattern=pattern, offset=off)
            else:
                src = w_hbm.ap(pattern=pattern, offset=off, scalar_offset=so, indirect_dim=idim)
            nisa.dma_copy(dst=blk[gi * C:(gi + 1) * C], src=src)
        blks.append((t0, g, blk))
    return blks


def matvec_pe(tiles, xin: PeIn, y, name, col0=0, rows=P, pre=None):
    """y[p, col0+t] = sum_k W_t[p, k] x[k] for each 128-row tile t on TensorE.

    tiles: list from pe_tiles (tiles may come from different tensors); each
    row holds K = 128*xin.C contiguous elements used.  fp32 PSUM accumulation.
    pre: the blocks from an earlier pe_load of the same tiles (prefetch).
    """
    C = xin.C
    assert xin.G == pe_groups(C)
    blks = pe_load(tiles, C, name, rows) if pre is None else pre
    for t0, g, blk in blks:
        NPg = g * C
        ps = _nd((rows, g), dtype=F32, buffer=nl.psum, name=name + "_ps")
        for j in range(P):
            nisa.nc_matmul(dst=ps, stationary=blk[:, :, j], moving=xin.S[0:NPg, j, 0:g],
                           accumulate=(j > 0))
        nisa.tensor_copy(dst=y[0:rows, col0 + t0:col0 + t0 + g], src=ps)


def all_reduce_sbuf(c: Ctx, src, shape, op, name):
    dst = _nd(shape, dtype=F32, buffer=nl.sbuf, name=name)
    ncc.all_reduce(srcs=[src], dsts=[dst], op=op, replica_group=c.rg)
    return dst


def gather_ranks(c: Ctx, src, name):
    """All-gather a [128, 16] fp32 SBUF tile from the NR ranks -> [128, NR*16] (rank-major).

    XCHG="pin": ncc.all_gather into a pinned ping-pong SBUF buffer.
    XCHG="arslot": all_reduce(add) of a zero tile holding src in this rank's
    slot; x + 0 is exact, so the result is the bitwise gather.
    """
    if XCHG == "pin":
        g = c.gbuf[c.gi % 2]
        c.gi += 1
        ncc.all_gather(srcs=[src], dsts=[g], replica_group=c.rg, collective_dim=1)
        return g
    if XCHG == "plain":   # db1a3ed's form (hung on device in j37); control only
        g = _nd((P, NR * HT), dtype=F32, buffer=nl.sbuf, name=name + "_g")
        ncc.all_gather(srcs=[src], dsts=[g], replica_group=c.rg, collective_dim=1)
        return g
    z = _nd((P, NR * HT), dtype=F32, buffer=nl.sbuf, name=name + "_z")
    for r in range(NR):
        nisa.tensor_scalar(dst=z[:, r * HT:(r + 1) * HT], data=src, op0=nl.multiply,
                           operand0=c.msk[:, r:r + 1])
    return all_reduce_sbuf(c, z, (P, NR * HT), nl.add, name + "_g")


def exchange_sum(c: Ctx, partial, name):
    """Cross-rank sum of a [128, 16] fp32 SBUF tile (replaces all_reduce add).

    One all-gather plus local adds in fixed rank order ((r0 + r1) + r2) + r3, so
    every rank (and both physical cores) computes the bitwise-identical sum.
    """
    g = gather_ranks(c, partial, name)
    acc = g[:, 0:HT]
    for r in range(1, NR):
        s = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name=f"{name}_s{r}")
        nisa.tensor_tensor(dst=s, data1=acc, data2=g[:, r * HT:(r + 1) * HT], op=nl.add)
        acc = s
    return acc


def exchange(c: Ctx, mine, shape, name, dtype=F32):
    """Send this core's tile to the other physical core; return the other's tile."""
    other = _nd(shape, dtype=dtype, buffer=nl.sbuf, name=name)
    nisa.sendrecv(src=mine, dst=other, send_to_rank=c.oth, recv_from_rank=c.oth, pipe_id=0)
    return other


def fold(c: Ctx, mine, shape, op, name):
    """op(mine, other core's tile) on both cores."""
    dst = _nd(shape, dtype=F32, buffer=nl.sbuf, name=name)
    nisa.sendrecv_compute(src=mine, dst=dst, send_to_rank=c.oth, recv_from_rank=c.oth,
                          reduce_op=op)
    return dst


def fold_scalar(c: Ctx, v, op, fill, name):
    z = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name=name + "_pad")
    nisa.memset(dst=z, value=fill)
    nisa.tensor_copy(dst=z[0:1, 0:1], src=v)
    r = fold(c, z, (P, HT), op, name)
    return r[0:1, 0:1]


def col_to_row(c: Ctx, col, scr, name):
    """[128, 1] fp32 column -> [1, 128] fp32 row through an HBM scratch."""
    nisa.dma_copy(dst=scr, src=col)
    row = _nd((1, P), dtype=F32, buffer=nl.sbuf, name=name)
    nisa.dma_copy(dst=row, src=scr.ap(pattern=[[P, 1], [1, P]], offset=0))
    return row


# ----------------------------------------------------------------------------
# Phases
# ----------------------------------------------------------------------------

def phase_embed(token, embed):
    tok = _nd((1, 1), dtype=nl.int32, buffer=nl.sbuf, name="tok")
    nisa.dma_copy(dst=tok, src=token)
    x = _nd((P, HT), dtype=BF16, buffer=nl.sbuf, name="x_embed")
    nisa.dma_copy(dst=x, src=embed.ap(pattern=[[1, P], [P, HT]], offset=0,
                                      scalar_offset=tok, indirect_dim=0))
    return x


def phase_rmsnorm(c: Ctx, x, w_hbm, l, name):
    w = load_cols(w_hbm, l * H, HT, name=name + "_w")
    return rmsnorm_cols(c, x, w, HT, name)


def qkv_tiles(c: Ctx, wq, wk, wv, l):
    HQ = QH // 2
    return (pe_tiles(wq, l * QH * D * H + c.pid * HQ * D * H, HQ, H)
            + pe_tiles(wk if c.pid == 0 else wv, l * D * H, 1, H))


def wo_tiles(c: Ctx, wo, l):
    HH = HT // 2
    return pe_tiles(wo, l * H * QH * D + c.pid * HH * P * QH * D, HH, QH * D)


def prefetch_attn(c: Ctx, wq, wk, wv, wo, l):
    """Issue layer l's q/k/v and o_proj weight DMAs now (TensorE path only)."""
    pre = {}
    if c.pe["qkv"]:
        pre["qkv"] = pe_load(qkv_tiles(c, wq, wk, wv, l), HT, "wqkv")
    if c.pe["wo"]:
        pre["wo"] = pe_load(wo_tiles(c, wo, l), QH, "wo")
    return pre


def phase_qkv(c: Ctx, xb, wq, wk, wv, l, pre=None):
    """q [128(d), 8(h)], k [128, 1], v [128, 1] (fp32 sums of bf16 products).

    Core 0 computes q heads 0-3 and k, core 1 q heads 4-7 and v; then the
    halves are exchanged so both cores hold all of q, k, v.
    """
    HQ = QH // 2
    part = _nd((P, HQ + 1), dtype=F32, buffer=nl.sbuf, name="qkv_part")
    wkv = wk if c.pid == 0 else wv
    if c.pe["qkv"]:
        matvec_pe(qkv_tiles(c, wq, wk, wv, l), xb, part, "wqkv", pre=(pre or {}).get("qkv"))
    else:
        matvec(wq, l * QH * D * H + c.pid * HQ * D * H, HQ, H, xb, part, "wq", col0=0)
        matvec(wkv, l * D * H, 1, H, xb, part, "wkv", col0=HQ)
    other = exchange(c, part, (P, HQ + 1), "qkv_oth")
    lo, hi = (part, other) if c.pid == 0 else (other, part)
    qkv_bf = _nd((P, QH + 2), dtype=BF16, buffer=nl.sbuf, name="qkv_bf")
    nisa.tensor_copy(dst=qkv_bf[:, 0:HQ], src=lo[:, 0:HQ])
    nisa.tensor_copy(dst=qkv_bf[:, HQ:QH], src=hi[:, 0:HQ])
    nisa.tensor_copy(dst=qkv_bf[:, QH:QH + 1], src=lo[:, HQ:HQ + 1])
    nisa.tensor_copy(dst=qkv_bf[:, QH + 1:QH + 2], src=hi[:, HQ:HQ + 1])
    return qkv_bf


def phase_qk_norm_rope(c: Ctx, qkv_bf, qn, kn, l, k_out, v_out):
    """Per-head RMSNorm of q and k, RoPE at POS, and the KV write outputs."""
    NQ = QH + 1
    sq = _nd((P, NQ), dtype=F32, buffer=nl.sbuf, name="qk_sq")
    nisa.tensor_tensor(dst=sq, data1=qkv_bf[:, 0:NQ], data2=qkv_bf[:, 0:NQ], op=nl.multiply)
    tot = _nd((P, NQ), dtype=F32, buffer=nl.psum, name="qk_tot")
    nisa.nc_matmul(dst=tot, stationary=c.ones_f, moving=sq)
    ms = _nd((P, NQ), dtype=F32, buffer=nl.sbuf, name="qk_ms")
    nisa.tensor_scalar(dst=ms, data=tot, op0=nl.multiply, operand0=1.0 / D,
                       op1=nl.add, operand1=EPS)
    rstd = _nd((P, NQ), dtype=F32, buffer=nl.sbuf, name="qk_rstd")
    nisa.activation(dst=rstd, op=nl.rsqrt, data=ms)
    t = _nd((P, NQ), dtype=BF16, buffer=nl.sbuf, name="qk_t")
    nisa.tensor_tensor(dst=t, data1=qkv_bf[:, 0:NQ], data2=rstd, op=nl.multiply)
    wq_col = load_cols(qn, l * D, 1, name="qn_w")
    wk_col = load_cols(kn, l * D, 1, name="kn_w")
    wq_f = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="qn_wf")
    wk_f = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="kn_wf")
    nisa.tensor_copy(dst=wq_f, src=wq_col)
    nisa.tensor_copy(dst=wk_f, src=wk_col)
    qk = _nd((P, NQ), dtype=BF16, buffer=nl.sbuf, name="qk_n")
    nisa.tensor_scalar(dst=qk[:, 0:QH], data=t[:, 0:QH], op0=nl.multiply, operand0=wq_f)
    nisa.tensor_scalar(dst=qk[:, QH:NQ], data=t[:, QH:NQ], op0=nl.multiply, operand0=wk_f)
    # RoPE: q*cos + rot_half(q)*sin, each product rounded to bf16
    rot_ps = _nd((P, NQ), dtype=F32, buffer=nl.psum, name="rot_ps")
    nisa.nc_matmul(dst=rot_ps, stationary=c.rot, moving=qk)
    rot = _nd((P, NQ), dtype=BF16, buffer=nl.sbuf, name="rot_bf")
    nisa.tensor_copy(dst=rot, src=rot_ps)
    t1 = _nd((P, NQ), dtype=BF16, buffer=nl.sbuf, name="rope_t1")
    nisa.tensor_scalar(dst=t1, data=qk, op0=nl.multiply, operand0=c.cos)
    t2 = _nd((P, NQ), dtype=BF16, buffer=nl.sbuf, name="rope_t2")
    nisa.tensor_scalar(dst=t2, data=rot, op0=nl.multiply, operand0=c.sin)
    qkr = _nd((P, QH + 2), dtype=BF16, buffer=nl.sbuf, name="qkr")
    nisa.tensor_tensor(dst=qkr[:, 0:NQ], data1=t1, data2=t2, op=nl.add)
    nisa.tensor_copy(dst=qkr[:, NQ:NQ + 1], src=qkv_bf[:, NQ:NQ + 1])
    # KV write outputs [48, 1, 128]
    nisa.dma_copy(dst=k_out.ap(pattern=[[1, P], [1, 1]], offset=l * D), src=qkr[:, QH:QH + 1])
    nisa.dma_copy(dst=v_out.ap(pattern=[[1, P], [1, 1]], offset=l * D), src=qkr[:, QH + 1:QH + 2])
    return qkr


def phase_attention(c: Ctx, qkr, kcache, vcache, l):
    """GQA decode attention of 8 heads over 128 cached positions + the new one.

    Returns o in cols layout [128(d), 8(h)] bf16 (o[h*128+d]).
    """
    kc = _nd((P, D), dtype=BF16, buffer=nl.sbuf, name="kc")
    nisa.dma_copy(dst=kc, src=kcache.ap(pattern=[[D, CTX], [1, D]], offset=l * CTX * D))
    vc = _nd((P, D), dtype=BF16, buffer=nl.sbuf, name="vc")
    nisa.dma_copy(dst=vc, src=vcache.ap(pattern=[[D, CTX], [1, D]], offset=l * CTX * D))
    kt_ps = _nd((D, CTX), dtype=BF16, buffer=nl.psum, name="kt_ps")
    nisa.nc_transpose(dst=kt_ps, data=kc, engine=nisa.engine.tensor)
    kt = _nd((D, CTX), dtype=BF16, buffer=nl.sbuf, name="kt")
    nisa.tensor_copy(dst=kt, src=kt_ps)
    sc_ps = _nd((QH, CTX + 1), dtype=F32, buffer=nl.psum, name="sc_ps")
    nisa.nc_matmul(dst=sc_ps[:, 0:CTX], stationary=qkr[:, 0:QH], moving=kt)
    nisa.nc_matmul(dst=sc_ps[:, CTX:CTX + 1], stationary=qkr[:, 0:QH], moving=qkr[:, QH:QH + 1])
    sc = _nd((QH, CTX + 1), dtype=BF16, buffer=nl.sbuf, name="sc")
    nisa.tensor_copy(dst=sc, src=sc_ps)
    sc2 = _nd((QH, CTX + 1), dtype=BF16, buffer=nl.sbuf, name="sc2")
    nisa.tensor_scalar(dst=sc2, data=sc, op0=nl.multiply, operand0=float(D ** -0.5))
    mx = _nd((QH, 1), dtype=F32, buffer=nl.sbuf, name="att_mx")
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=sc2, axis=1)
    negm = _nd((QH, 1), dtype=F32, buffer=nl.sbuf, name="att_negm")
    nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
    e = _nd((QH, CTX + 1), dtype=F32, buffer=nl.sbuf, name="att_e")
    nisa.activation(dst=e, op=nl.exp, data=sc2, bias=negm, scale=1.0)
    ssum = _nd((QH, 1), dtype=F32, buffer=nl.sbuf, name="att_sum")
    nisa.tensor_reduce(dst=ssum, op=nl.add, data=e, axis=1)
    rs = _nd((QH, 1), dtype=F32, buffer=nl.sbuf, name="att_rs")
    nisa.reciprocal(dst=rs, data=ssum)
    pr = _nd((QH, CTX + 1), dtype=BF16, buffer=nl.sbuf, name="att_p")
    nisa.tensor_scalar(dst=pr, data=e, op0=nl.multiply, operand0=rs)
    # transposes for the PV matmul (s on partitions)
    pt_ps = _nd((CTX, QH), dtype=BF16, buffer=nl.psum, name="pt_ps")
    nisa.nc_transpose(dst=pt_ps, data=pr[:, 0:CTX], engine=nisa.engine.tensor)
    pt = _nd((CTX, QH), dtype=BF16, buffer=nl.sbuf, name="pt")
    nisa.tensor_copy(dst=pt, src=pt_ps)
    pn_ps = _nd((1, QH), dtype=BF16, buffer=nl.psum, name="pn_ps")
    nisa.nc_transpose(dst=pn_ps, data=pr[:, CTX:CTX + 1], engine=nisa.engine.tensor)
    pn = _nd((1, QH), dtype=BF16, buffer=nl.sbuf, name="pn")
    nisa.tensor_copy(dst=pn, src=pn_ps)
    vr_ps = _nd((1, D), dtype=BF16, buffer=nl.psum, name="vr_ps")
    nisa.nc_transpose(dst=vr_ps, data=qkr[:, QH + 1:QH + 2], engine=nisa.engine.tensor)
    vr = _nd((1, D), dtype=BF16, buffer=nl.sbuf, name="vr")
    nisa.tensor_copy(dst=vr, src=vr_ps)
    o_ps = _nd((D, QH), dtype=F32, buffer=nl.psum, name="o_ps")
    nisa.nc_matmul(dst=o_ps, stationary=vc, moving=pt, accumulate=False)
    nisa.nc_matmul(dst=o_ps, stationary=vr, moving=pn, accumulate=True)
    o = _nd((D, QH), dtype=BF16, buffer=nl.sbuf, name="att_o")
    nisa.tensor_copy(dst=o, src=o_ps)
    return o


def phase_o_proj(c: Ctx, o, wo, l, pre=None):
    """Core pid computes output rows [1024*pid, 1024*pid+1024); halves exchanged."""
    HH = HT // 2
    yh = _nd((P, HH), dtype=F32, buffer=nl.sbuf, name="wo_yh")
    base = l * H * QH * D + c.pid * HH * P * QH * D
    if c.pe["wo"]:
        matvec_pe(wo_tiles(c, wo, l), PeIn(c, o, QH, "oin"), yh, "wo", pre=(pre or {}).get("wo"))
    else:
        ob = bcast_cols(c, o, QH, "ob")
        matvec(wo, base, HH, QH * D, ob, yh, "wo")
    other = exchange(c, yh, (P, HH), "wo_oth")
    y = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name="wo_y")
    nisa.tensor_copy(dst=y[:, c.pid * HH:(c.pid + 1) * HH], src=yh)
    nisa.tensor_copy(dst=y[:, c.oth * HH:(c.oth + 1) * HH], src=other)
    return y


def phase_residual_add(c: Ctx, x, partial, name):
    """x + bf16(sum over ranks of partial), rounded to bf16."""
    red = exchange_sum(c, partial, name + "_ar")
    rb = _nd((P, HT), dtype=BF16, buffer=nl.sbuf, name=name + "_rb")
    nisa.tensor_copy(dst=rb, src=red)
    xn = _nd((P, HT), dtype=BF16, buffer=nl.sbuf, name=name + "_x")
    nisa.tensor_tensor(dst=xn, data1=x, data2=rb, op=nl.add)
    return xn


def phase_router(c: Ctx, xb, wrt, l):
    """fp32 router logits, top-8, softmax; returns local expert ids, counts, probs."""
    rl = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="rl")
    matvec(wrt, l * NE * H, 1, H, xb, rl, "wrt")
    row = col_to_row(c, rl, c.scr_col, "rl_row")
    vals = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_v")
    nisa.max8(dst=vals, src=row)
    idx = _nd((1, TOPK), dtype=nl.uint32, buffer=nl.sbuf, name="top_i")
    nisa.nc_find_index8(dst=idx, data=row, vals=vals)
    negm = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="top_negm")
    nisa.tensor_scalar(dst=negm, data=vals[:, 0:1], op0=nl.multiply, operand0=-1.0)
    e = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_e")
    nisa.activation(dst=e, op=nl.exp, data=vals, bias=negm, scale=1.0)
    s = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="top_s")
    nisa.tensor_reduce(dst=s, op=nl.add, data=e, axis=1)
    rs = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="top_rs")
    nisa.reciprocal(dst=rs, data=s)
    probs = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_p")
    nisa.tensor_scalar(dst=probs, data=e, op0=nl.multiply, operand0=rs)
    # local expert index = global - 32*rank; owned when 0 <= local < 32
    idx_f = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_if")
    nisa.tensor_copy(dst=idx_f, src=idx)
    r32 = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="r32")
    nisa.tensor_scalar(dst=r32, data=c.rank_f, op0=nl.multiply, operand0=float(EL))
    loc = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_loc")
    nisa.tensor_scalar(dst=loc, data=idx_f, op0=nl.subtract, operand0=r32)
    ge = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_ge")
    nisa.tensor_scalar(dst=ge, data=loc, op0=nl.greater_equal, operand0=0.0)
    lt = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_lt")
    nisa.tensor_scalar(dst=lt, data=loc, op0=nl.less, operand0=float(EL))
    own = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_own")
    nisa.tensor_tensor(dst=own, data1=ge, data2=lt, op=nl.multiply)
    cnt = _nd((1, TOPK), dtype=nl.int32, buffer=nl.sbuf, name="top_cnt")
    nisa.tensor_copy(dst=cnt, src=own)
    locc = _nd((1, TOPK), dtype=F32, buffer=nl.sbuf, name="top_locc")
    nisa.tensor_scalar(dst=locc, data=loc, op0=nl.maximum, operand0=0.0,
                       op1=nl.minimum, operand1=float(EL - 1))
    eidx = _nd((1, TOPK), dtype=nl.int32, buffer=nl.sbuf, name="top_eidx")
    nisa.tensor_copy(dst=eidx, src=locc)
    # probabilities broadcast to all partitions through HBM
    nisa.dma_copy(dst=c.scr_row, src=probs)
    pb = _nd((P, TOPK), dtype=F32, buffer=nl.sbuf, name="top_pb")
    nisa.dma_copy(dst=pb, src=c.scr_row.ap(pattern=[[0, P], [1, TOPK]], offset=0))
    return eidx, cnt, pb


def phase_expert(c: Ctx, xin, wg, wu, wd, l, e_tile, prob_col, acc, s):
    """acc += prob * (Wd_e[:, half] @ h[half]), h = bf16(silu(bf16(Wg_e x)) * bf16(Wu_e x)).

    Core pid owns intermediate rows [384*pid, 384*pid+384): its gate/up rows and
    the matching input columns of the down projection, so acc is a partial sum
    over the two cores (folded once per layer in phase_moe).
    """
    IH = IT // 2
    gu = _nd((P, 2 * IH), dtype=F32, buffer=nl.sbuf, name=f"gu{s}")
    off = l * EL * I * H + c.pid * IH * P * H
    if c.pe["gu"]:
        tiles = (pe_tiles(wg, off, IH, H, e_tile, 1) + pe_tiles(wu, off, IH, H, e_tile, 1))
        matvec_pe(tiles, xin[1], gu, f"wgu{s}")
    else:
        matvec(wg, off, IH, H, xin[0], gu, f"wg{s}", scalar_offset=e_tile, indirect_dim=1, col0=0)
        matvec(wu, off, IH, H, xin[0], gu, f"wu{s}", scalar_offset=e_tile, indirect_dim=1,
               col0=IH)
    gu_bf = _nd((P, 2 * IH), dtype=BF16, buffer=nl.sbuf, name=f"gub{s}")
    nisa.tensor_copy(dst=gu_bf, src=gu)
    sg = _nd((P, IH), dtype=BF16, buffer=nl.sbuf, name=f"silu{s}")
    nisa.activation(dst=sg, op=nl.silu, data=gu_bf[:, 0:IH])
    hcol = _nd((P, IH), dtype=BF16, buffer=nl.sbuf, name=f"hcol{s}")
    nisa.tensor_tensor(dst=hcol, data1=sg, data2=gu_bf[:, IH:2 * IH], op=nl.multiply)
    dn = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name=f"dn{s}")
    dbase = l * EL * H * I + c.pid * IH * P
    if c.pe["down"]:
        matvec_pe(pe_tiles(wd, dbase, HT, I, e_tile, 1), PeIn(c, hcol, IH, f"hin{s}"), dn,
                  f"wd{s}")
    else:
        hb = bcast_cols(c, hcol, IH, f"hb{s}")
        matvec(wd, dbase, HT, IH * P, hb, dn, f"wd{s}", scalar_offset=e_tile, indirect_dim=1,
               rs=I)
    nisa.scalar_tensor_tensor(dst=acc, data=dn, op0=nl.multiply, operand0=prob_col,
                              op1=nl.add, operand1=acc)


def phase_moe(c: Ctx, xin, wg, wu, wd, eidx, cnt, pb, l):
    acc = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name="moe_acc")
    nisa.memset(dst=acc, value=0.0)
    for s in range(TOPK):
        reg = nisa.register_alloc()
        nisa.register_load(reg, cnt[0:1, s:s + 1])

        def body(i, s=s):
            phase_expert(c, xin, wg, wu, wd, l, eidx[0:1, s:s + 1], pb[:, s:s + 1], acc, s)

        nl.fori_loop(0, reg, body)
    return fold(c, acc, (P, HT), nl.add, "moe_fold")


VH = VT // 2   # 148 full vocab tiles per core; core 1 also takes the 96-row tail


def phase_lm_head(c: Ctx, xb, lm_head, logits_out):
    """Core pid computes vocab tiles [148*pid, 148*pid+148) (+ the tail on core 1)."""
    t0 = c.pid * VH
    lg = _nd((P, VH + 1), dtype=F32, buffer=nl.sbuf, name="lg")
    nisa.memset(dst=lg[:, VH:VH + 1], value=NEG)
    if c.pe["lm"]:
        matvec_pe(pe_tiles(lm_head, t0 * P * H, VH, H), xb, lg, "lm")
        if c.pid == 1:
            matvec_pe(pe_tiles(lm_head, VT * P * H, 1, H), xb, lg, "lmt", col0=VH, rows=VTAIL)
    else:
        matvec(lm_head, t0 * P * H, VH, H, xb, lg, "lm")
        if c.pid == 1:
            matvec(lm_head, VT * P * H, 1, H, xb, lg, "lmt", rows=VTAIL, col0=VH)
    lg_bf = _nd((P, VH + 1), dtype=BF16, buffer=nl.sbuf, name="lg_bf")
    nisa.tensor_copy(dst=lg_bf, src=lg)
    lgf = _nd((P, VH + 1), dtype=F32, buffer=nl.sbuf, name="lgf")
    nisa.tensor_copy(dst=lgf, src=lg_bf)
    nisa.dma_copy(dst=logits_out.ap(pattern=[[1, P], [P, VH]], offset=t0 * P), src=lgf[:, 0:VH])
    if c.pid == 1:
        nisa.dma_copy(dst=logits_out.ap(pattern=[[1, VTAIL], [1, 1]], offset=VT * P),
                      src=lgf[0:VTAIL, VH:VH + 1])
    return lgf


def phase_argmax(c: Ctx, lgf, tok_out):
    """Global argmax over the full vocab (first index on ties), on every rank."""
    # this core's local vocab index n = pid*148*128 + t*128 + p (+ rank*V)
    m8 = _nd((P, 8), dtype=F32, buffer=nl.sbuf, name="am_m8")
    nisa.max8(dst=m8, src=lgf)
    i8 = _nd((P, 8), dtype=nl.uint32, buffer=nl.sbuf, name="am_i8")
    nisa.nc_find_index8(dst=i8, data=lgf, vals=m8)
    tf = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="am_tf")
    nisa.tensor_copy(dst=tf, src=i8[:, 0:1])
    # n = t*128 + p + rank*V
    rv = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="am_rv")
    nisa.tensor_scalar(dst=rv, data=c.rank_f, op0=nl.multiply, operand0=float(V),
                       op1=nl.add, operand1=float(c.pid * VH * P))
    nloc = _nd((P, 1), dtype=F32, buffer=nl.sbuf, name="am_nloc")
    nisa.scalar_tensor_tensor(dst=nloc, data=tf, op0=nl.multiply, operand0=float(P),
                              op1=nl.add, operand1=c.pidx)
    vrow = col_to_row(c, m8[:, 0:1], c.scr_col, "am_vrow")
    nrow0 = col_to_row(c, nloc, c.scr_col2, "am_nrow0")
    nrow = _nd((1, P), dtype=F32, buffer=nl.sbuf, name="am_nrow")
    nisa.tensor_scalar(dst=nrow, data=nrow0, op0=nl.add, operand0=rv)
    lmax = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="am_lmax")
    nisa.tensor_reduce(dst=lmax, op=nl.maximum, data=vrow, axis=1)
    cmax = fold_scalar(c, lmax, nl.maximum, NEG, "am_cmax")
    # first index of this rank's max (over both cores): cand = eq ? n : BIG
    eq = _nd((1, P), dtype=F32, buffer=nl.sbuf, name="am_eq")
    nisa.tensor_scalar(dst=eq, data=vrow, op0=nl.equal, operand0=cmax)
    # cand = eq ? n : BIG  ==  (n - BIG) * eq + BIG
    cand = _nd((1, P), dtype=F32, buffer=nl.sbuf, name="am_cand")
    nisa.scalar_tensor_tensor(dst=cand, data=nrow, op0=nl.subtract, operand0=BIG,
                              op1=nl.multiply, operand1=eq)
    nisa.tensor_scalar(dst=cand, data=cand, op0=nl.add, operand0=BIG)
    lmin = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="am_lmin")
    nisa.tensor_reduce(dst=lmin, op=nl.minimum, data=cand, axis=1)
    cmin = fold_scalar(c, lmin, nl.minimum, BIG, "am_cmin")
    # one all-gather of (rank max, rank first index) pairs, resolved identically
    # on every rank: global max, then the smallest index among ranks holding it
    z = _nd((P, HT), dtype=F32, buffer=nl.sbuf, name="am_pad")
    nisa.memset(dst=z, value=0.0)
    nisa.tensor_copy(dst=z[0:1, 0:1], src=cmax)
    nisa.tensor_copy(dst=z[0:1, 1:2], src=cmin)
    g = gather_ranks(c, z, "am")
    m4 = _nd((1, NR), dtype=F32, buffer=nl.sbuf, name="am_m4")
    i4 = _nd((1, NR), dtype=F32, buffer=nl.sbuf, name="am_i4")
    for r in range(NR):
        nisa.tensor_copy(dst=m4[0:1, r:r + 1], src=g[0:1, r * HT:r * HT + 1])
        nisa.tensor_copy(dst=i4[0:1, r:r + 1], src=g[0:1, r * HT + 1:r * HT + 2])
    gmax = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="am_gmax")
    nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=m4, axis=1)
    eq4 = _nd((1, NR), dtype=F32, buffer=nl.sbuf, name="am_eq4")
    nisa.tensor_scalar(dst=eq4, data=m4, op0=nl.equal, operand0=gmax)
    c4 = _nd((1, NR), dtype=F32, buffer=nl.sbuf, name="am_c4")
    nisa.scalar_tensor_tensor(dst=c4, data=i4, op0=nl.subtract, operand0=BIG,
                              op1=nl.multiply, operand1=eq4)
    nisa.tensor_scalar(dst=c4, data=c4, op0=nl.add, operand0=BIG)
    gmin = _nd((1, 1), dtype=F32, buffer=nl.sbuf, name="am_gmin")
    nisa.tensor_reduce(dst=gmin, op=nl.minimum, data=c4, axis=1)
    # low 32-bit word of the int64 output (as the bootstrap): an int32 view
    # wider than one element fails neuronx-cc's bounds check (j24), and a
    # torch-side .view(int64) is an extra device op the launch audit rejects (j28)
    gi = _nd((1, 1), dtype=nl.int32, buffer=nl.sbuf, name="am_gi")
    nisa.tensor_copy(dst=gi, src=gmin)
    nisa.dma_copy(dst=tok_out.ap(pattern=[[1, 1], [1, 1]], offset=0, dtype=nl.int32), src=gi)


# ----------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------

PREFETCH = True
PE_ALL = {"qkv": True, "wo": True, "gu": True, "down": True, "lm": True}
PE_NONE = {k: False for k in PE_ALL}


def make_kernel(layers=tuple(range(48)), n_layers_out=48, pe=None):
    layers = tuple(layers)
    # VectorE (dual-core) beat the TensorE block-diagonal path on device (j25:
    # ~190 vs ~135 GB/s per rank incl. launch overhead), so it is the default.
    pe = dict(PE_NONE if pe is None else pe)

    @nki.jit
    def qwen3_moe_step(token, ln1, ln2, fnorm, wq, wk, wv, wo, qn, kn, wrt, wg, wu, wd,
                       embed, lm_head, kcache, vcache):
        _TLS.n = 0   # same tensor names in both per-core traces
        assert nl.num_programs() == 2, "kernel expects LNC=2"
        c = Ctx(pe)
        logits_out = nl.ndarray((V,), dtype=F32, buffer=nl.shared_hbm, name="logits_out")
        tok_out = nl.ndarray((1, 1), dtype=nl.int64, buffer=nl.shared_hbm, name="tok_out")
        k_out = nl.ndarray((n_layers_out, 1, D), dtype=BF16, buffer=nl.shared_hbm, name="k_out")
        v_out = nl.ndarray((n_layers_out, 1, D), dtype=BF16, buffer=nl.shared_hbm, name="v_out")

        x = phase_embed(token, embed)
        pre = None
        for li, l in enumerate(layers):
            # ---- attention block ----
            xn = phase_rmsnorm(c, x, ln1, l, "rms1")
            xin1 = PeIn(c, xn, HT, "pin1") if pe["qkv"] else bcast_cols(c, xn, HT, "xb1")
            qkv_bf = phase_qkv(c, xin1, wq, wk, wv, l, pre)
            qkr = phase_qk_norm_rope(c, qkv_bf, qn, kn, l, k_out, v_out)
            o = phase_attention(c, qkr, kcache, vcache, l)
            y = phase_o_proj(c, o, wo, l, pre)
            x = phase_residual_add(c, x, y, "attn_res")
            # ---- MoE block ----
            xn2 = phase_rmsnorm(c, x, ln2, l, "rms2")
            xb2 = bcast_cols(c, xn2, HT, "xb2")
            eidx, cnt, pb = phase_router(c, xb2, wrt, l)
            # cross-phase prefetch: next layer's attention weights stream during this MoE
            pre = (prefetch_attn(c, wq, wk, wv, wo, layers[li + 1])
                   if PREFETCH and li + 1 < len(layers) else None)
            xin2 = (xb2, PeIn(c, xn2, HT, "pin2") if pe["gu"] else None)
            acc = phase_moe(c, xin2, wg, wu, wd, eidx, cnt, pb, l)
            x = phase_residual_add(c, x, acc, "moe_res")
        xf = phase_rmsnorm(c, x, fnorm, 0, "rmsf")
        xbf = PeIn(c, xf, HT, "pinf") if pe["lm"] else bcast_cols(c, xf, HT, "xbf")
        lgf = phase_lm_head(c, xbf, lm_head, logits_out)
        phase_argmax(c, lgf, tok_out)
        return logits_out, tok_out, k_out, v_out

    return qwen3_moe_step


ARG_ORDER = ("ln1", "ln2", "fnorm", "wq", "wk", "wv", "wo", "qn", "kn", "wrt", "wg", "wu", "wd",
             "embed", "lm_head", "kcache", "vcache")
