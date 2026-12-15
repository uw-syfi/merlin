"""The sharded QSA cache's exact counting threshold (`qsa_sharded.count_threshold`) as one NKI kernel for the
sparse B = 4 / 8 decode fronts. Plain functions: `qsa_sharded` applies `nki.jit` once per gid width at import and
launches on the LNC2 grid (`[2]`).

`count_threshold_g{12,14,15,16}(cv, cg)`: cv / cg [R, 2048] fp32 (R = B * Tq rows of all-gathered candidate values /
gids, gids < 2^gid_bits) -> out [R, 3] fp32 (shared HBM): column 0 the 512th largest value thr (bit for bit, a zero as
+0.0), column 1 on = (thr > _NEG) as 1.0 / 0.0, column 2 G* (count_threshold's (thr, on, g_star)).

Layout (contiguous loads, no permute): program p takes rows [p R/2, (p + 1) R/2); local row b owns the PB = 128 / (R/2)
partitions [b PB, (b + 1) PB), each holding F = 2048 / PB contiguous candidates of the row (cv.reshape(R PB, F) rows),
so every per-row scalar (thresholds, counts, digits) is a per-partition [128, 1] tile replicated over the row's
partitions. A count is one Vector compare against all thresholds of a digit at once ([128, nj, F] 0/1 bf16), one
free-axis sum (bf16 partials <= F <= 64, exact) and one Tensor-engine matmul with the block-diagonal ones matrix M
(M[p, p'] = 1 iff p, p' hold the same row) that leaves each row's total (fp32 PSUM, <= 2,048, exact) on every partition
of the row.

Algorithm = count_threshold_r16 (radix 16): the order-preserving key of each value (after -0.0 -> +0.0) is split into
16-bit halves hi / lo (`_key16`, here from the int32 bit pattern by bitwise AND); per 4-bit digit the 2^w - 1
thresholds base + j 2^sh are counted at once and the digit is the number of thresholds whose (monotone) predicate
holds: kh = the largest k with #(hi >= k) >= 512 (4 digits), kl = the largest l with #(hi > kh) + #(ll >= l) >= 512
(ll = lo where hi == kh else -1; 4 digits), G* = the largest g with #(tg < g) < need (tg = gid where key == (kh, kl)
and on, else 2^17; ceil(gid_bits / 4) digits). The last kh and kl digits count one more threshold (j = 16) so that
#(hi > kh) and #(ll > kl) (for need = 512 - #(cv > thr)) come from the same pass. thr is rebuilt exactly from
(kh, kl) by integer bit assembly (the key is a bijection on the canonical values) and clamped like count_threshold's
amax over a _NEG fill (thr = max(value, _NEG)), on = thr > _NEG. Every value compared is an exact fp32 integer below
2^17. The one input on which thr differs from count_threshold's: all 2,048 candidates equal and below _NEG
(count_threshold returns the value, here _NEG); a decode front never has it (its fill is _NEG itself).
"""

import nki.isa as nisa
import nki.language as nl

PMAX = 128
NCAND = 2048
KSEL = 512.0
GBIG = 2.0 ** 17                     # qsa_sharded._GID_BIG: tie-gid fill of a candidate that is not tied
NEG = -1e30                          # ops/qsa._NEG (fp32 -1.0000000150474662e30)
R16 = 4                              # bits per digit
NJ = 16                              # threshold columns (15 per digit + the extra j = 16 of the last kh / kl digit)


def _digits(bits: int, step: int = R16):
    """qsa_sharded._digits: descending (shift, width) digits covering `bits` bits; the top digit takes the rest."""
    top = bits % step or step
    s = bits - top
    out = [(s, top)]
    while s > 0:
        s -= step
        out.append((s, step))
    return out


def _count_body(cv, cg, gid_bits):
    R, N = cv.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    RP = R // nprog                  # rows of this program
    PB = PMAX // RP                  # partitions per row
    F = N // PB                      # candidates per partition (contiguous)
    assert N == NCAND and R % nprog == 0 and PMAX % RP == 0 and N % PB == 0, (R, N, nprog)
    out = nl.ndarray((R, 3), dtype=nl.float32, buffer=nl.shared_hbm)

    v = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    g = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=v, src=cv.ap(pattern=[[F, PMAX], [1, F]], offset=pid * PMAX * F))
    nisa.dma_copy(dst=g, src=cg.ap(pattern=[[F, PMAX], [1, F]], offset=pid * PMAX * F))

    # constants: J[:, j] = j + 1; JS[s][:, j] = (j + 1) 2^s; M = block-diagonal ones (PB x PB blocks)
    ji = nl.ndarray((PMAX, NJ), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, NJ]], offset=1, channel_multiplier=0)
    jf = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf, src=ji)
    shifts = sorted({sh for sh, _ in _digits(16) + _digits(gid_bits)})
    js = {}
    for sh in shifts:
        t = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=jf, op0=nl.multiply, operand0=float(1 << sh))
        js[sh] = t
    di = nl.ndarray((PMAX, PMAX), dtype=nl.int32, buffer=nl.sbuf)        # p - PB * (p' // PB)
    nisa.iota(dst=di, pattern=[[-PB, RP], [0, PB]], offset=0, channel_multiplier=1)
    m1 = nl.ndarray((PMAX, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m1, data=di, op0=nl.greater_equal, operand0=0.0)
    ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=ones, data=di, op0=nl.less, operand0=float(PB), op1=nl.multiply, operand1=m1)

    # key halves (count_threshold: -0.0 -> +0.0, then _key16): hi, lo in [0, 65536), exact fp32 integers
    vi = v.view(nl.int32)
    t1 = nl.ndarray((PMAX, F), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t1, data=vi, op0=nl.bitwise_and, operand0=-65536)
    hr = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)       # signed high half k (|k| <= 2^15)
    nisa.tensor_scalar(dst=hr, data=t1, op0=nl.multiply, operand0=1.0 / 65536)
    lo_i = nl.ndarray((PMAX, F), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=vi, op0=nl.bitwise_and, operand0=65535)
    neg = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg, data=hr, op0=nl.less, operand0=0.0)
    a = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=a, data=hr, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=-32769.0)
    nisa.tensor_tensor(dst=a, data1=a, data2=neg, op=nl.multiply)
    hi1 = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)       # neg ? -1 - k : k + 32768
    nisa.scalar_tensor_tensor(dst=hi1, data=hr, op0=nl.add, operand0=32768.0, op1=nl.add, operand1=a)
    b = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b, data=lo_i, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=65535.0)
    nisa.tensor_tensor(dst=b, data1=b, data2=neg, op=nl.multiply)
    lo1p = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)      # (neg ? 65535 - lo : lo) + 1
    nisa.scalar_tensor_tensor(dst=lo1p, data=b, op0=nl.add, operand0=1.0, op1=nl.add, operand1=lo_i)
    z1 = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)        # -0.0 is the only key (32767, 65535)
    nisa.tensor_scalar(dst=z1, data=lo1p, op0=nl.equal, operand0=65536.0)
    z = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=z, data=hi1, op0=nl.equal, operand0=32767.0, op1=nl.multiply, operand1=z1)
    hi = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)        # -> +0.0's key (32768, 0)
    nisa.tensor_tensor(dst=hi, data1=hi1, data2=z, op=nl.add)
    lop = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)       # lo + 1 in [1, 65536]
    nisa.scalar_tensor_tensor(dst=lop, data=z, op0=nl.multiply, operand0=-65535.0, op1=nl.add, operand1=lo1p)
    gm = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)        # gid - 2^17 in [-2^17, 0)
    nisa.tensor_scalar(dst=gm, data=g, op0=nl.subtract, operand0=GBIG)

    mask = nl.ndarray((PMAX, NJ, F), dtype=nl.bfloat16, buffer=nl.sbuf)
    thr = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.sbuf)
    part = nl.ndarray((PMAX, NJ), dtype=nl.bfloat16, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.sbuf)
    dg = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)

    def bc_data(t, nj):              # [P, F] -> [P, nj, F] (repeat over the thresholds)
        return t.ap(pattern=[[F, PMAX], [0, nj], [1, F]], offset=0)

    def bc_thr(t, nj):               # [P, NJ] -> [P, nj, F] (repeat over the candidates)
        return t.ap(pattern=[[NJ, PMAX], [1, nj], [0, F]], offset=0)

    def count(data, base, sh, nj, op, tot):
        """tot[:, j] = #{candidates c of the row : data[c] op base + (j + 1) 2^sh}, j < nj, on every partition."""
        nj_m = nj + (nj & 1)  # even width <= NJ (avoids odd-width bf16 nc_matmul moving / PSUM dst silicon hazard)
        nisa.tensor_scalar(dst=thr[:, 0:nj_m], data=js[sh][:, 0:nj_m], op0=nl.add, operand0=base)
        nisa.tensor_tensor(dst=mask[:, 0:nj_m, :], data1=bc_data(data, nj_m), data2=bc_thr(thr, nj_m), op=op)
        nisa.tensor_reduce(dst=part[:, 0:nj_m], op=nl.add, data=mask[:, 0:nj_m, :], axis=2)
        nisa.nc_matmul(dst=tot[:, 0:nj_m], stationary=ones, moving=part[:, 0:nj_m])

    def digit(tot, nj, op, rhs, base, sh):
        """base += 2^sh * #{j < nj : tot[:, j] op rhs} (the digit: the predicate holds for j = 1 .. digit only)."""
        nisa.tensor_scalar_reduce(dst=junk[:, 0:nj], data=tot[:, 0:nj], op0=op, operand0=rhs, reduce_op=nl.add,
                                  reduce_res=dg)
        nisa.scalar_tensor_tensor(dst=base, data=dg, op0=nl.multiply, operand0=float(1 << sh), op1=nl.add,
                                  operand1=base)

    # kh: the largest k with #(hi >= k) >= 512 (#(hi - kh >= j 2^sh)); the last digit also counts j = 16
    kh = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=kh, value=0.0)
    dh = _digits(16)
    for i, (sh, w) in enumerate(dh):
        last = i == len(dh) - 1
        tot = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.psum)
        count(hi, kh, sh, NJ if last else (1 << w) - 1, nl.greater_equal, tot)
        digit(tot, (1 << w) - 1, nl.greater_equal, KSEL, kh, sh)
    # above = #(hi > kh) = #(hi >= kh_base + digit + 1): column `digit` of the last pass
    dp1 = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=dp1, data=dg, op0=nl.add, operand0=1.0)
    above = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=jf, op0=nl.equal, operand0=dp1, op1=nl.multiply, operand1=tot,
                              reduce_op=nl.add, reduce_res=above)
    rem = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)       # 512 - above
    nisa.tensor_scalar(dst=rem, data=above, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=KSEL)
    # llp = ll + 1 = (hi == kh) ? lo + 1 : 0
    llp = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=llp, data=hi, op0=nl.equal, operand0=kh, op1=nl.multiply, operand1=lop)
    # kl: the largest l with above + #(ll >= l) >= 512 (#(llp - kl > j 2^sh)); the last digit also counts j = 16
    kl = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=kl, value=0.0)
    for i, (sh, w) in enumerate(dh):
        last = i == len(dh) - 1
        tot2 = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.psum)
        count(llp, kl, sh, NJ if last else (1 << w) - 1, nl.greater, tot2)
        digit(tot2, (1 << w) - 1, nl.greater_equal, rem, kl, sh)
    nisa.tensor_scalar(dst=dp1, data=dg, op0=nl.add, operand0=1.0)
    gt = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)        # #(ll > kl)
    nisa.scalar_tensor_tensor(dst=junk, data=jf, op0=nl.equal, operand0=dp1, op1=nl.multiply, operand1=tot2,
                              reduce_op=nl.add, reduce_res=gt)
    need = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)      # 512 - #(cv > thr) >= 1
    nisa.tensor_tensor(dst=need, data1=rem, data2=gt, op=nl.subtract)

    # thr = the value of key (kh, kl): bits = hs 2^16 | ls with (hs, ls) = (kh - 32768, kl) if kh >= 32768 else
    # (-1 - kh, 65535 - kl); hs 2^16 and ls are exact in fp32 and int32, the OR assembles the 32 bits
    res = nl.ndarray((PMAX, 3), dtype=nl.float32, buffer=nl.sbuf)
    resi = res.view(nl.int32)
    pos = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pos, data=kh, op0=nl.greater_equal, operand0=32768.0)
    e1 = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=e1, data=kh, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-32767.0)
    nisa.scalar_tensor_tensor(dst=e1, data=e1, op0=nl.multiply, operand0=pos, op1=nl.subtract, operand1=kh)
    hs = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hs, data=e1, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=65536.0)
    e2 = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=e2, data=kl, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-65535.0)
    nisa.scalar_tensor_tensor(dst=e2, data=e2, op0=nl.multiply, operand0=pos, op1=nl.subtract, operand1=kl)
    ls = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ls, data=e2, op0=nl.add, operand0=65535.0)
    nisa.tensor_tensor(dst=resi[:, 0:1], data1=hs, data2=ls, op=nl.bitwise_or)
    # count_threshold's thr is amax(key == K* ? cv : _NEG) = max(value, _NEG) (the 512th value itself only when all
    # 2,048 candidates are equal); max with _NEG is exact (it returns one of its inputs)
    nisa.tensor_scalar(dst=res[:, 0:1], data=res[:, 0:1], op0=nl.maximum, operand0=NEG)
    nisa.tensor_scalar(dst=res[:, 1:2], data=res[:, 0:1], op0=nl.greater, operand0=NEG)
    # tg - 2^17 = (key == (kh, kl) and on) ? gid - 2^17 : 0; klp = on ? kl + 1 : -1 (llp >= 0 never matches)
    klp = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=klp, data=kl, op0=nl.add, operand0=2.0, op1=nl.multiply, operand1=res[:, 1:2])
    nisa.tensor_scalar(dst=klp, data=klp, op0=nl.subtract, operand0=1.0)
    tgm = nl.ndarray((PMAX, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tgm, data=llp, op0=nl.equal, operand0=klp, op1=nl.multiply, operand1=gm)
    # G*: the largest g with #(tg < g) < need (#(tgm - (gs - 2^17) < j 2^sh)); gsm = gs - 2^17
    gsm = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=gsm, value=-GBIG)
    for sh, w in _digits(gid_bits):
        tot3 = nl.ndarray((PMAX, NJ), dtype=nl.float32, buffer=nl.psum)
        count(tgm, gsm, sh, (1 << w) - 1, nl.less, tot3)
        digit(tot3, (1 << w) - 1, nl.less, need, gsm, sh)
    nisa.tensor_scalar(dst=res[:, 2:3], data=gsm, op0=nl.add, operand0=GBIG)
    # one partition per row (local row b: partition b PB) -> out rows [pid RP, (pid + 1) RP)
    for b in range(RP):
        r = pid * RP + b
        nisa.dma_copy(dst=out[r:r + 1, 0:3], src=res[b * PB:b * PB + 1, 0:3])
    return out


# one module-level kernel per gid width: nki.jit caches by function, not by closure value
def count_threshold_g12(cv, cg):
    return _count_body(cv, cg, 12)


def count_threshold_g14(cv, cg):
    return _count_body(cv, cg, 14)


def count_threshold_g15(cv, cg):
    return _count_body(cv, cg, 15)


def count_threshold_g16(cv, cg):
    return _count_body(cv, cg, 16)


KERNELS = {12: count_threshold_g12, 14: count_threshold_g14, 15: count_threshold_g15, 16: count_threshold_g16}
