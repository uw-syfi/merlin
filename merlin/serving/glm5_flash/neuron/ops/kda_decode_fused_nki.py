"""KDA decode as ONE fused NKI kernel (round 17; plan 9 iteration 2: its queues reordered): the in-projection, round
11's conv / gate / recurrence / gated RMSNorm, and the o_proj, for B rows of the rank's heads (`kda.kda_decode` default
impl "nki"; see kda.md "Fused decode kernel (round 17)", "Plan 9"). Plain function: the caller applies `nki.jit` and
launches it on the LNC2 grid (`[2]`); program p owns heads [p * Hp, (p + 1) * Hp) (Hp = Hl / 2) of all B rows.

`kda_decode_fused_tkg(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t)` ->
(part [P, B, 4096] fp32, new_conv [B, 3, 3C] bf16, new_ssm [B, Hl, 128, 128] fp32, yinx [B, Hl + 256] bf16)

    x          [B, 4096] bf16              the layer input rows (the TP all-gather output)
    w_in_t     [P, NT, 128, 32 * 128] bf16 the in-projection, per program NT = 2 + 3 Hp n-tiles of 128 output channels in
                                           use order (f_a, g_a, then q | k | v of each of the program's heads),
                                           each tile k-major: w_in_t[p, t, k, kt * 128 + n] = w_in[row(p, t, n), 128 kt
                                           + k] (8 KiB contiguous per partition; `kda.decode_in_layout`)
    w_b_t      [P, 128, 32 * Hp] bf16      the b rows of program p's heads: w_b_t[p, k, kt * Hp + h] = w_in[3C + p Hp +
                                           h, 128 kt + k]
    conv_rows  [S, 3 * 3C] bf16            the conv pool [S, 3, 3C] viewed 2-D (one slot per row; read only)
    ssm_rows   [S, Hl * 128 * 128] fp32    the ssm pool [S, Hl, 128, 128] viewed 2-D (read only)
    slots      [1, B] int32                each row's slot, clamped to [0, S - 1] by the caller (oob_mode error)
    conv_t     [128, Hl, 12] fp32          the conv taps channel-major: conv_t[c, h, 3 t + s] = conv[t, s C + 128 h + c]
    f_bt, g_bt [128, Hl, 128] bf16         f_b / g_b transposed: f_bt[j, h, c] = f_b[128 h + c, j]
    aux        [128, 2 Hl + 1] fp32        round 11's (`kda.decode_kernel_args`): dt_bias channel-major, exp(A_log)
                                           replicated, o_norm channel-major
    o_proj_t   [Hl, 128, 4096] bf16        o_proj per head, transposed: o_proj_t[h, c, o] = o_proj[o, 128 h + c]

    part[p]    = program p's o_proj partial over its heads, fp32 (the caller sums the two programs' partials in fp32
                 before the TP reduce-scatter)
    new_conv   = [conv[1:], qkv] (exact bf16 values: the last 3 raw q | k | v projections)
    new_ssm    = the state after the step
    yinx       = the b | f_a | g_a columns of yin (yin's q | k | v columns are new_conv[:, 2]): for the self-test

Numerics: from `yin` on exactly round 11's kernel (`kda_decode_nki.py`, the reference is the COMPILED torch decode block:
kda.md "Numerical reference (round 10)"): fp32 conv in torch's tap order, SiLU, fp32 l2norm, the gate products f_b(f_a)
and g_b(g_a) kept fp32, the fp32 recurrence and state, the gated RMSNorm, one bf16 rounding of z. yin itself is ONE bf16
rounding of the fp32 PSUM sum over the 32 k-tiles (accumulated in k order): weight tile [128 k, 128 n] the stationary,
x^T [128 k, B] (bit-exact bf16 TensorE transposes of x) the moving, so q | k | v, f_a and g_a come out channel-major
(tap 3 of the conv window, the gate operands) with no staging. The b rows broadcast to every partition exactly (a bf16
0/1 selector matmul). o_proj: z (bf16, channel-major, the stationary [128 ch, B]) against o_proj^T tiles (the moving
[128 ch, 512 out]), fp32 PSUM accumulation over the program's heads in head order -> program p's fp32 partial.

Streams and SBUF: the in-projection tiles (1 MiB each) stream through a ring of RING = 6 slots [128, 4096] bf16 (48 KiB
per partition; round 17: 4; x is staged in the last slot for its transposes, before that slot's first tile), each tile's
DMA issued right after the matmuls of the tile it replaces. At Hl 2 (one head per program: the latency layout's TP32,
engine/l64.py) a program has NT = 5 tiles, fewer than RING: the ring then has one slot per tile (`NR`), no refill
follows the last tile, so the o_proj^T heads load right behind it, and x^T's PSUM columns are padded to even at an odd
B (the 1-row step). At Hl >= 4 and even B (every "dp" call) none of this applies: the same instructions as before. Plan 9 iteration 2 (the j53 NTFF: the in-order queues
stalled the weight stream at 30-40 us and the o_proj^T loads ran at 146-185 us), with every instruction and operand
unchanged:
  OPROJ_EARLY  the o_proj^T heads (8 KiB per partition each) load into Hp ring slots of their own (RING + Hp slots,
               +32 KiB per partition), issued right after the last in-projection tile's DMA (round 17: into the ring
               slots as the last tiles release them, so they waited on those tiles' matmuls);
  CONV_LATE    the conv windows' channel-major transposes and the new conv state's old-tap stores (both wait on the
               rows' conv slot reads, 20 -> 50 us) are emitted after the in-projection loop (round 17: before it, so
               TensorE, and through the gate the GpSimd DMA queue, waited on the slot reads);
  GATE_VEC     the gate's fp32 multiply by exp(A_log) runs on VectorE (round 17: GpSimd, whose in-order queue also
               issues the weight tiles' DMAs);
  DYN_SPLIT    the scalar-offset conv slot and state reads alternate the SP and ACT HWDGE queues by row (conv) and by
               (row + head) (states) (round 17: SP, ACT only for the first 8 rows' states; j76: SP was 81% busy at B
               32, ~0.6 us DMA_DIRECT2D + ~0.3 us TENSOR_LOAD per read).
Slot and state reads keep round 11's forms (scalar-offset HWDGE reads); the states sit in a ring of NSB = 8 rows (16
KiB per partition), row b >= 8's read issued right after row b - 8's store (the per-row S update is in place); k rows
(for the outer products) are built 4 rows at a time into a 2-group ring, u rows through a 3-slot ring, o into a
compact [128, B, Hp] tile. Resident SBUF (every allocation; `sbuf_plan`): 123.1 KiB per partition at B 8, 130.4 KiB at
B 16, 145.0 KiB at B 32 (round 17: 75.1 / 82.4 / 97.0 KiB).

DMA forms (glmflash/neuron/NOTES.md device-safety rules; trace-time checks in
glmflash/neuron/tests/test_kda_decode_fused_nki.py, source checks in tests/test_round17_static.py): runtime offsets only
on HBM sources read by HWDGE `dma_copy` (`dge_mode=hwdge`, SP / ACT queues) from the two 2-D pool views [S, row] with
`indirect_dim=0`, a dedicated [1, 1] int32 SBUF offset tile per row (written by `tensor_copy` from the slots tile
before its DMAs) and a two-level pattern whose partition step is non-zero and which stays inside one row (round 11's
reads: the conv slot [[C, 9], [1, 128 Hp]] at offset 128 h0, each head's state [[128, 128], [1, 128]] at offset (h0 + h)
128^2). Every other DMA (x, the weights, aux, the slots, every store) is a static `dma_copy` of the default form; every
write goes to the kernel's own outputs at static offsets; no dma_transpose, no vector offset, no stride-0 partition
pattern, no compute instruction at a runtime offset, no write to a kernel input.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
D = 128  # head dim (k = v = 128)
KCONV = 4  # conv taps: 3 state rows + the current input
NTAP = KCONV - 1
NSEG = 3  # q | k | v
STG = KCONV * NSEG  # conv window entries per (row, channel): (tap, q|k|v)
RH = 8  # rows per conv staging half: 8 x 9 = 72 partitions
B_MAX = 32  # rows per call (decode rows per DP group; HANDOFF: B <= 32, no new caps)
HP_MAX = 4  # heads per program: head h's single-partition operands start at partition 32 h (quadrant rule)
QUAD = 32
RING = 6  # in-projection ring slots of [128, 4096] bf16 (plan 9 it 2: 6, j76 -5% at B 16; round 17: 4)
NSB = 8  # state ring rows
GR = 16  # plan 8 stage B: rows per group (row j <-> partition 32 h + j; its o on 32 h + 16 + j)
NUB = 3  # plan 8 stage B: block-diagonal u-row ring slots
O_SEL = "pe"  # plan 8 stage B: how each row's o rows reach the group's o tile: "pe" (one selector fp32 matmul per
#               row accumulating in the group's PSUM tile; j22 kernel B 16 164.7 us) or "vec" (4 masked VectorE
#               quadrant ops per row; j22: 187.0 us, VectorE-bound)
READ_ROW = True  # plan 8 stage A (j13 NTFF: 64 per-head state reads kept SP / ACT busy to 110 us, and the state
#                  writes wait for every read): ONE scalar-offset read per row (the state write's pattern), all on SP
CONV_EARLY = True  # plan 8 stage A (j13 NTFF: the rows' conv writes sat behind the RMSNorm square on ACT, a 10 us
#                    tail): every row's conv write issued as soon as its taps are built, before the recurrence
NSB_ALL = 16  # plan 8 stage A: every row's state resident for B <= NSB_ALL (+16 KiB per partition at B 16)
KG = 4  # rows per k-row group (one PSUM bank of fp32 transposes)
NZ = 3  # u-row ring slots
OCH = 512  # o_proj output columns per PSUM bank (fp32)
EPS_L2 = 1e-6
EPS_NORM = 1e-5
LOWER = -5.0  # gate lower bound
OPROJ_EARLY = True  # plan 9 it 2: o_proj^T in ring slots of its own, loaded right after the last in-projection tile
CONV_LATE = True  # plan 9 it 2: conv-window transposes and old-tap stores after the in-projection loop
GATE_VEC = True  # plan 9 it 2: the gate's exp(A_log) multiply on VectorE, not GpSimd
DYN_SPLIT = True  # plan 9 it 2: the scalar-offset reads alternate the SP / ACT HWDGE queues (round 17: SP but rows < 8)
IP_QUEUE = "hw"  # plan 20 it 2: the in-place writes' queue: "hw" (SP / ACT HWDGE, j90), "swdge" (GpSimd software DGE),
#                  "default" (no dge_mode / engine: the compiler's choice)
QSCALE_INV2 = float(D)  # rsqrt(128 (ss + eps)) = 128^-0.5 rsqrt(ss + eps): the q scale folded into the norm
# Plan 7 (glm-gpu-01): stage B's DMA queues and issue order re-planned (`kda_decode_fused_tkg_ip_q`), every compute
# instruction and operand unchanged (bitwise stage B). One letter per fix, `q` of `_fused_decode`:
#   T  the o_proj^T loads on HWDGE (SP / ACT alternating; stage B: GpSimd SWDGE, behind the RMSNorm rsqrt in GpSimd's
#      in-order stream), the partial staging ring 2 -> 4 slots (+4 KiB per partition)
#   S  the partial stores on HWDGE, alternating SP / ACT (stage B: GpSimd SWDGE; j18 measured T as T + S)
#   C  the conv slot reads' ACT half issued before ACT's first gate activation: one exact bf16 -> fp32 ACT copy per
#      row half from the conv staging into the gate's sigmoid output gs, which the sigmoid then overwrites (WAW). j18
#      NTFF: the compiler put the gate sigmoid's table load and wait first on ACT, so ACT's reads ran 31.9-47.4 us
#      after SP's (19.4-32.5) and TensorE waited 13.5 us on the conv-window transposes inside the in-projection
#   O  the slots load on SP HWDGE and the [1, 1] offset tiles written by GpSimd at the kernel start (stage B: the
#      compiler put the copies on VectorE after the first yin evacuations, so the conv slot reads issued late)
#   R  rows >= Q_R_UPFRONT's state reads issued after the in-projection (alternating SP / ACT), each slot first
#      touched by one tiny exact ACT write from the last tile's PSUM (a true WAW dependency: the read overwrites it)
#   V  the recurrence setup's memsets and 0 / 1 mask multiplies (SELD, KB) on VectorE (stage B: GpSimd)
#   W  (control) the state writes alternate SP / ACT by row (stage B: SP)
#   G  (with T) the o_proj^T loads issued after the last in-projection tile's matmuls, gated by one tiny ACT write into
#      each slot (overwritten by the load: WAW). j21 NTFF (T + C): the compiler issued head 0's 1 MiB load first on SP
#      (15.6 us), the conv slot reads then started at 32.7 us (j18 T+S+O+R+V: 19.4), and at B 8 T lost 3.5-5 us
# j18 (one core, kernel alone, B 16): ip_b 164.8 us, T+S 152.7, T+S+O 155.8, T+S+O+R 156.3, T+S+O+R+V 159.6, W 175.3
# (all bitwise): O, R, V and W are measured losses and stay off; the letters are kept for the record. j21 (B 8 / 16 /
# 32): ip_b 122.9 / 164.4 / 316.7, T 126.4 / 151.7 / 315.7, T+S 127.5 / 152.7 / 316.1, T+C 127.5 / 150.5 / 315.8, C
# 122.9 / 163.1 / 318.2, T+S+C 128.0 / 153.6 / 315.3. j22: ip_b 122.9 / 164.9 / 316.8, T 126.4 / 151.4 / 316.3, T+G
# 126.9 / 152.6 / 314.6, T+C+G 127.2 / 150.0 / 316.3 (phase B 16: 188.2 -> 176.9; B 8: 152.5 -> 154.5): ip_q = T+C+G.
#   P  (issue 18) every in-projection weight tile and o_proj^T head as WSPLIT column chunks [128, 4096 / WSPLIT],
#      each its own DMA on the tile's queue (the default GpSimd SWDGE; o_proj^T: T's). One DMA moves ~230 GB/s per
#      program whatever its queue; device micro-benchmark (14 tiles of 1 MiB per program, LNC2 grid): one DMA per
#      tile 64.0 us, 2 chunks 44.4, 4 chunks 35.3 (SWDGE) / 34.8 (HWDGE SP / ACT, which costs SP / ACT ~0.8 us of
#      issue per chunk); a partition split 80.8
#   N  (issue 18) one partial staging slot per o_proj 512-column chunk (8: +8 KiB per partition at B <= 32; stage B
#      2, T 4): no PSUM evacuation waits on an earlier chunk's store. Device (one LNC2 core, synthetic shard, bitwise
#      over 4 chained steps): stage B B 2 / 4 / 8 / 16 / 32 98.8 / 106.8 / 118.8 / 153.7 / 326.5 us vs 107.5 / 115.7
#      / 121.4 / 155.9 / 328.9 (ip_q 107.0 / - / 127.7 / 154.7 / 323.1); with T (ip_q) B 2 / 16 / 32 104.3 / 155.9 /
#      323.5; the chains at B 4 (stage B queues): quad 114.5 vs 116.5, pair 110.8 vs 112.7. Measured losses, not kept
#      (B 8, stage B + N): the partial stored per 4 / 8 chunks 119.6 / 121.3; the state writes split over SP / ACT by
#      head 121.7 (stage B 121.4), over SP / GpSimd SWDGE 130.9, odd rows on SWDGE 129.8, alternating SP / ACT by row
#      119.7 (stage B + N + per-4 stores 119.8)
#   F  (issue 18) the recurrence's matmul operands in bf16 (one PE pass instead of fp32's): mm1's m (MS) and a bf16
#      copy of each row's state (ScalarE, one rounding, before its mm1), the u / o rows (URB), the k rows (KB) and the
#      o selectors (SELD, 0 / 1: exact); PSUM and the state update stay fp32. Not bitwise: vs the fp32 kernel (B 16,
#      synthetic shard) partial rel 3.1e-3, state rel 8.5e-4, no growth over 32 chained steps. Not in chain mode (a
#      chain row reads the state its predecessor updated). Served (opt-in) at B >= `kda.DECODE_BF16_MIN_B` (`ip_q_bf`)
ONEZERO = True  # issue 18: the 0 / 1 stationaries (`ones`, SELD) flagged is_stationary_onezero (fewer fp32 PE
#                passes); bitwise (device, one LNC2 core, outputs and both pools over 4 chained steps). us before ->
#                after: ip_n B 2 / 8 98.5 -> 98.3, 119.1 -> 117.6; ip_q B 16 / 32 154.8 -> 151.6, 323.6 -> 323.5;
#                quad B 4 (ip_b) 114.8 -> 114.7, B 16 (ip_q) 185.7 -> 182.6; pair B 4 (ip_b) 110.4 -> 111.5
Q_R_UPFRONT = 4  # plan 7 R: rows whose state reads stay at the kernel start
WSPLIT = 8  # issue 18 P: column chunks per weight tile
P_DGE = "none"  # issue 18 P: the chunks' descriptor generation: "none" (precomputed by the runtime: no per-chunk issue
#                 cost on GpSimd / SP / ACT), "swdge" (the default queue's GpSimd DGE, ~0.8 us of GpSimd per chunk)
Q_LETTERS = "TSCGORVWPNF"


def tile_names(Hp: int) -> list:
    """The in-projection n-tiles of one program in stream order: "fa", "ga", then (h, s) for each head h and q | k | v
    s. The gate operands come first (their small chains run while q / k / v stream); the last tile is a q | k | v one,
    so the o_proj^T refill of its slot (a GpSimd-queue DMA trigger) waits for nothing the conv does not wait for."""
    return ["fa", "ga"] + [(h, s) for h in range(Hp) for s in range(NSEG)]


def state_rows(B: int, stage=None) -> int:
    """Rows of the state ring: NSB (round 11 .. plan 20), or (plan 8 stage A, in place) every row for B <= NSB_ALL."""
    return B if stage is not None and B <= NSB_ALL else min(B, NSB)


def nps_slots(q: str, hidden: int = 4096) -> int:
    """Partial staging slots of the o_proj: 2 (stage B), 4 (plan 7 T), one per 512-column chunk (issue 18 N: no copy
    waits on an earlier chunk's store)."""
    return hidden // OCH if "N" in q else (4 if "T" in q else 2)


def sbuf_plan(B: int, Hl: int = 8, hidden: int = 4096, stage=None, q: str = "") -> dict:
    """Bytes per partition of every SBUF tile the kernel allocates (all of them; none is freed early): {name: bytes}.
    The tests check the sum against the allocations a traced call makes. stage: None (plan 9 / plan 20's body), "A"
    (plan 8: + the per-row conv write staging, all states resident for B <= 16). q: plan 7's fixes (T: 4 partial
    staging slots)."""
    Hp = Hl // 2
    NQ = Hp * D
    KT = hidden // PMAX
    nsb = state_rows(B, stage)
    nh = (B + RH - 1) // RH
    f4, b2, i4 = 4, 2, 4
    nring = min(RING, 2 + NSEG * Hp) + (Hp if OPROJ_EARLY else 0)  # plan 9 it 2: + the o_proj^T slots
    plan = dict(ring=nring * KT * D * b2, slots=B * i4, offs=B * i4, stage=nh * NQ * b2, wct=Hp * STG * f4,
                aux=(2 * Hl + 1) * f4, fbT=Hp * D * b2, gbT=Hp * D * b2, wb=KT * Hp * b2, states=nsb * Hp * D * f4,
                ones=PMAX * f4, eye=Hp * f4, eye1=Hp * f4, sel=Hp * PMAX * b2, Zk=KG * PMAX * f4,
                KR=2 * KG * D * f4, Z=NZ * PMAX * f4, UR=2 * D * f4, O=B * Hp * f4, xT=KT * B * b2, b16=B * b2,
                F=Hp * B * STG * b2, fgT=2 * B * b2, BETA=Hp * B * f4, gpb=Hp * B * f4, gt=Hp * B * f4,
                ga=Hp * B * f4, gs=Hp * B * f4, EG=Hp * B * f4, acc=Hp * B * NSEG * f4, tmp=Hp * B * NSEG * f4,
                Y=Hp * B * NSEG * f4, sq=Hp * B * 2 * f4, sse=Hp * B * 2 * f4, rn=Hp * B * 2 * f4,
                QK=Hp * B * 2 * f4, qkp=Hp * B * f4, MV=Hp * B * 2 * f4, WV=Hp * B * 2 * f4, neb=Hp * B * f4,
                qe=Hp * B * f4, qbk=Hp * B * f4, yr=NSEG * NQ * b2, bT=Hp * b2, fgr=D * b2, osq=B * Hp * f4,
                mse=B * Hp * f4, rs=B * Hp * f4, gbb=Hp * B * f4, sgt=Hp * B * f4, z1=B * Hp * f4,
                z2=B * Hp * f4, zb=B * Hp * b2, ps=nps_slots(q, hidden) * OCH * f4)
    if stage is not None:  # plan 8 stage A: taps 1..3 of each row token-major, per half
        plan["wtap"] = nh * NQ * b2
        plan["F3"] = Hp * B * NTAP * NSEG * b2
    if stage == "B":  # plan 8 stage B: the batched-head recurrence's tiles instead of the per-head ones
        ng = (B + GR - 1) // GR
        NC = QUAD * Hp
        for k in ("Zk", "KR", "Z", "UR"):
            del plan[k]
        plan.update(sk4=Hp * GR * f4, so4=Hp * GR * f4, SELK=GR * f4, SELO=GR * f4, MS=ng * NC * f4, KC=ng * NC * f4,
                    WC=ng * NC * f4, KB=B * D * f4, BV2=ng * D * f4, URB=NUB * Hp * D * f4, krg=ng * D * f4)
        if O_SEL == "pe":
            plan.update(eye128=PMAX * f4, SELD=GR * NC * f4, OBS=Hp * D * f4)
        else:
            plan["OR"] = 2 * D * f4
        if "F" in q:  # issue 18 F (one-row kernels): the matmul operands bf16, + each row's state as bf16
            rb = 2
            plan.update(MS=ng * NC * rb, KB=B * D * rb, URB=NUB * Hp * D * rb, SBb=nsb * Hp * D * rb)
            if O_SEL == "pe":
                plan["SELD"] = GR * NC * rb
    return plan


def kda_decode_fused_tkg(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 9's kernel (impl "nki" of `kda.kda_decode`): -> (part, new_conv, new_ssm, yinx); the caller writes the
    pools."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, False)


def kda_decode_fused_tkg_ip(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 8 stage B (the engine's decode: `kda.kda_decode_in_place`): stage A's pool I/O (`kda_decode_fused_tkg_ip_a`)
    with the recurrence batched over each row's heads: per row ONE fp32 matmul with the row's 4 states as the moving
    side ([128, 512]) against a group stationary of the rows' [m_u, m_o] columns, ONE block-diagonal fp32 outer
    product (stationary: row b's k rows, moving: its block-diagonal u rows) and ONE selector fp32 matmul gathering its o
    rows (O_SEL "pe"); k, beta v and o move between layouts by fp32 transposes per 16-row group. The same products and
    contractions with the TensorE operand roles swapped: the state and partial may differ from stage A's in the last
    ulps (device j22: state <= 1.4e-8 rel, partial <= 6e-6 rel after 4 chained steps; fp32 state, gate products and
    recurrence kept; kda.DECODE_IN_PLACE_TOL) -> (part, yq [B, 3C] bf16, yinx). The pools are written IN PLACE and
    torch is not told: the caller's region must not read the pools after the kernel (kda.md "Plan 20")."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B")


def kda_decode_fused_tkg_ip_q(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 (glm-gpu-01; impl "ip_q"): stage B (`kda_decode_fused_tkg_ip`) with its DMA queues and issue order
    re-planned: T, C, G (Q_LETTERS's comment); the same compute instructions and operands, bitwise stage B -> (part,
    yq, yinx). j22 (one core, layer 4 tp 8, kernel alone B 8 / 16 / 32): 127.2 / 150.0 / 316.3 us vs stage B 122.9 /
    164.9 / 316.8; the composed decode phase 154.5 / 176.9 / 347.0 vs 152.5 / 188.2 / 352.5."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCG")


def kda_decode_fused_tkg_ip_q_t(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fix T alone."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="T")


def kda_decode_fused_tkg_ip_q_ts(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fixes T and S (j18's "T")."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TS")


def kda_decode_fused_tkg_ip_q_tc(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fixes T and C."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TC")


def kda_decode_fused_tkg_ip_q_c(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fix C alone."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="C")


def kda_decode_fused_tkg_ip_q_tg(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fixes T and G."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TG")


def kda_decode_fused_tkg_ip_q_tcg(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 7 arm (probe only): stage B with fixes T, C and G."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCG")


def kda_decode_fused_tkg_ip_a(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 8 stage A, RETAINED (impl "ip_a": the bitwise control of stage B): plan 20's in-place kernel with its pool
    I/O taken off the recurrence's queues, every compute instruction and operand unchanged (bitwise plan 20's and the
    copy path's, device j13 / j22): ONE scalar-offset conv write per row (taps 1..3 token-major, built by bit-exact
    bf16 transposes of the channel-major window F) on ACT, issued as soon as its taps are built (CONV_EARLY); ONE state
    read per row (READ_ROW) and the state writes on SP; every state resident for B <= NSB_ALL; the recurrence's
    PSUM->SBUF copies on VectorE (plan 20: ACT, behind the write triggers) -> (part, yq, yinx)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="A")


def kda_decode_fused_tkg_ip_a_chain(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                    o_proj_t):
    """Stage A (`kda_decode_fused_tkg_ip_a`) in chain mode over all B rows (the latency layout's MTP verify at Hl 2,
    `kda_hl2.chain_kernel`): the rows are consecutive positions of ONE request. Row 0 reads the conv taps and the state
    of slots[0, 0] (every slots[0, b] equals it; only read); row b > 0 starts from row b - 1's post-row state (one SBUF
    state tile, updated row after row) and its conv window's old taps are row b - 1's taps 1..3 (exact bf16 copies);
    row b's post-row conv taps and state are stored into slots_out[0, b] (the per-row snapshots, distinct from the
    input slot). Every compute instruction and operand is stage A's for the row; the rows' recurrences run in row order
    (no software pipelining across rows) -> (part, yq, yinx)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="A", slots_out=slots_out, chain=x.shape[0])


def kda_decode_fused_tkg_ip_p20(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Plan 20's in-place kernel, RETAINED (impl "ip_p20": the bench's / probe's / tests' control; not on the
    production path): the same kernel storing the new conv / ssm state straight into the pools at the rows' slots
    (three scalar-offset HWDGE writes per row: taps 1-2 of the slot staging, the current q | k | v, the state;
    IP_QUEUE) -> (part, yq [B, 3C] bf16 (the current q | k | v = the new conv state's last tap, for the self-test's
    yin), yinx). Every value is the copy path's (device jobs j90 / j93 / j99: pools bitwise)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True)


def kda_decode_fused_tkg_ip_q_pair(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                   o_proj_t):
    """glm-8k1k-i15-gpu-mtp plan 4 stage 3 (the C 128 MTP k = 1 verify): the served kernel (`_ip_q`, stage B with plan
    7's queue fixes) in PAIR mode. Rows 2 i and 2 i + 1 are consecutive positions of ONE request (slots[2 i] ==
    slots[2 i + 1], the request's current KDA slot, which the kernel only reads). Row 2 i starts from that slot's conv
    taps and state; row 2 i + 1 starts from row 2 i's post-row state (the same SBUF state tile, updated in place) and
    its conv window's old taps are row 2 i's taps 1..3 (exact bf16 copies: its window holds row 2 i's q | k | v). Row
    b's post-row conv taps and state are stored into slot slots_out[b] (row 2 i: the post-token-1 snapshot for a
    rejected draft; row 2 i + 1: the state after both). Every compute instruction and operand is stage B's for the row
    (the same math as two sequential one-row steps; the PSUM / matmul shapes are the B-row call's) -> (part, yq,
    yinx)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCG", slots_out=slots_out)


def kda_decode_fused_tkg_ip_q_quad(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                   o_proj_t):
    """glm-8k1k-c8-mtp plan 1 (the MTP k = 3 verify): `kda_decode_fused_tkg_ip_q_pair` generalized to CHAINS of 4 rows:
    rows 4 i .. 4 i + 3 are consecutive positions of ONE request (slots[4 i ..] all the request's current KDA slot,
    read once up front); row 4 i + r (r >= 1) starts from row 4 i + r - 1's post-row state (the chain's one SBUF state
    tile, updated row after row) and its conv window's old taps are row 4 i + r - 1's taps 1..3 (exact bf16 copies, in
    row order). Row b's post-row conv taps and state are stored into slots_out[b] (rows 4 i .. 4 i + 2: the snapshots
    for a rejection after 0 / 1 / 2 accepted drafts; row 4 i + 3: the state after all four, which may be the input
    slot itself: every state is read before any store). The same math as four sequential one-row steps -> (part, yq,
    yinx)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCG", slots_out=slots_out, chain=4)


def kda_decode_fused_tkg_ip_q_p(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Issue 18 probe arm (measured loss, kept for the record; Q_LETTERS's P): ip_q (T, C, G) with P (the weight tiles
    and o_proj^T heads as WSPLIT column chunks). Device (one LNC2 core, synthetic shard, bitwise ip over 4 chained steps,
    outputs and both pools): B 8 / 16 141.6-145.1 / 166.8-182.3 us vs ip_q 127.8 / 154.7 (the chunk DMAs' issue or
    trigger cost lands on GpSimd / SP / ACT in order with the kernel's own work; the in-projection does not end
    earlier)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCGP")


def kda_decode_fused_tkg_ip_n(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Issue 18 (served at B <= `kda.DECODE_IP_SMALL_B`, `kda.served_ip_kernel_name`): stage B
    (`kda_decode_fused_tkg_ip`) with N (Q_LETTERS: one partial staging slot per o_proj chunk), the same compute
    instructions and operands, bitwise stage B -> (part, yq, yinx). Device: B 2 / 4 / 8 98.8 / 106.8 / 118.8 us vs
    stage B 107.5 / 115.7 / 121.4 and ip_q 107.0 / - / 127.7."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="N")


def kda_decode_fused_tkg_ip_q_bf(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    """Issue 18 (opt-in, served at B >= `kda.DECODE_BF16_MIN_B` > 0, `kda.served_ip_kernel_name`): ip_q (T, C, G) with
    F (the recurrence's matmul operands bf16, Q_LETTERS) -> (part, yq, yinx). Device (one LNC2 core, synthetic
    shard): B 16 / 32 140.9 / 297.6 us vs ip_q 151.5 / 323.9; within `kda.DECODE_IN_PLACE_TOL_BF16` of ip_q (not
    bitwise)."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="TCGF")


def kda_decode_fused_tkg_ip_b_pair(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                   o_proj_t):
    """Issue 18 (served at B <= `kda.CHAIN_SMALL_B`): `kda_decode_fused_tkg_ip_q_pair` on stage B's own queues with N
    (no other plan 7 letter), as "ip_n" against "ip_q" for one-row steps: the same compute instructions and operands
    (q only moves DMA queues / issue order / staging slots) -> (part, yq, yinx). Device B 4: 110.8 us (without N
    112.7) vs ip_q_pair 122.4."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="N", slots_out=slots_out)


def kda_decode_fused_tkg_ip_b_quad(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                   o_proj_t):
    """Issue 18 (served at B <= `kda.CHAIN_SMALL_B`): `kda_decode_fused_tkg_ip_q_quad` on stage B's own queues with N
    -> (part, yq, yinx). Device B 4: 114.5 us (without N 116.5) vs ip_q_quad 126.6."""
    return _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                         stage="B", q="N", slots_out=slots_out, chain=4)


def _fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, in_place,
                  stage=None, q="", slots_out=None, chain=2):
    """stage None: plan 9's body (copy outputs) / plan 20's (in place). stage "A" (in place only): plan 8's I/O
    decoupling (see `kda_decode_fused_tkg_ip`); every compute instruction and operand as stage None. q (stage B only):
    plan 7's queue / issue-order fixes, letters of Q_LETTERS (see its comment); bitwise stage B. slots_out: chain mode,
    chains of `chain` rows (stage B: `kda_decode_fused_tkg_ip_q_pair` / `_quad`; stage A: one chain of all B rows,
    `kda_decode_fused_tkg_ip_a_chain`)."""
    B, HID = x.shape
    NS, CW = conv_rows.shape
    NS2, SW = ssm_rows.shape
    Hl = conv_t.shape[1]
    C = Hl * D
    C3 = NSEG * C
    NA = aux.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Hl % nprog == 0 and Hl // nprog <= HP_MAX,
                  f"kda_decode_fused_tkg splits the {Hl} heads over {nprog} programs, at most {HP_MAX} each")
    Hp = Hl // nprog
    h0 = pid * Hp
    NQ = Hp * D  # the program's channels of each of q, k, v
    KT = HID // PMAX  # in-projection k-tiles
    TW = KT * D  # one in-projection tile per partition: KT k-tiles x 128 output channels
    NT = 2 + NSEG * Hp
    NR = min(RING, NT)  # ring slots: RING, or (Hl 2, the latency layout's TP32: NT 5) one per tile
    WB = Hl + 2 * D  # yin's b | f_a | g_a columns
    kernel_assert(HID % PMAX == 0 and tuple(w_in_t.shape) == (nprog, NT, PMAX, TW)
                  and tuple(w_b_t.shape) == (nprog, PMAX, KT * Hp),
                  f"kda_decode_fused_tkg in-projection layouts: x {tuple(x.shape)}, w_in_t {tuple(w_in_t.shape)}, "
                  f"w_b_t {tuple(w_b_t.shape)}")
    kernel_assert(tuple(conv_t.shape) == (D, Hl, STG) and tuple(f_bt.shape) == (D, Hl, D)
                  and tuple(g_bt.shape) == (D, Hl, D) and tuple(aux.shape) == (PMAX, 2 * Hl + 1)
                  and tuple(o_proj_t.shape) == (Hl, D, HID),
                  f"kda_decode_fused_tkg weights: conv_t {tuple(conv_t.shape)}, f_bt {tuple(f_bt.shape)}, g_bt "
                  f"{tuple(g_bt.shape)}, aux {tuple(aux.shape)}, o_proj_t {tuple(o_proj_t.shape)}")
    kernel_assert(CW == NTAP * C3 and SW == Hl * D * D and NS2 == NS and tuple(slots.shape) == (1, B),
                  f"kda_decode_fused_tkg pools / slots: conv {tuple(conv_rows.shape)}, ssm {tuple(ssm_rows.shape)}, "
                  f"slots {tuple(slots.shape)}")
    kernel_assert(0 < B <= B_MAX, f"kda_decode_fused_tkg needs 1 <= B <= {B_MAX} rows, got B={B}")
    kernel_assert(Hp <= NR, f"kda_decode_fused_tkg ring: {NT} tiles, {Hp} heads, {NR} slots")
    kernel_assert(stage is None or in_place, "kda_decode_fused_tkg: plan 8's stages are in-place kernels")
    pair = slots_out is not None  # gpu-mtp plan 4: pair mode (`kda_decode_fused_tkg_ip_q_pair`); c8-mtp plan 1: chains
    NCH = chain if pair else 1  # of NCH rows (2: the pair kernel, 4: `kda_decode_fused_tkg_ip_q_quad`; stage A: B)
    kernel_assert(not pair or ((stage == "B" or (stage == "A" and NCH == B and B <= NSB_ALL)) and NCH >= 2
                               and B % NCH == 0 and B // NCH <= NSB_ALL and tuple(slots_out.shape) == (1, B)),
                  "kda_decode_fused_tkg chain mode: stage B (B a multiple of the chain, B / chain <= NSB_ALL) or stage A "
                  "(one chain of 2 <= B <= NSB_ALL rows), slots_out [1, B]")
    kernel_assert((not q or stage == "B") and set(q) <= set(Q_LETTERS),
                  "kda_decode_fused_tkg: plan 7's queue fixes apply to stage B")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    OZ = dict(is_stationary_onezero=ONEZERO)  # issue 18: the 0 / 1 stationaries
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar  # the HWDGE trigger queues (SP, ACT) of the scalar-offset reads
    names = tile_names(Hp)

    def dq(kind, i=0):  # plan 7: a static DMA's queue arguments: the default form, or (T / O) HWDGE SP / ACT by i
        if {"oproj": "T", "part": "S", "slots": "O"}[kind] not in q:
            return {}
        return dict(dge_mode=hw, engine=sp if i % 2 == 0 else aq)

    part = nl.ndarray((nprog, B, HID), dtype=f32, buffer=nl.shared_hbm)
    if in_place:  # plan 20: the current q | k | v (yin's first 3C columns) instead of the new state
        yq = nl.ndarray((B, C3), dtype=bf16, buffer=nl.shared_hbm)
    else:
        new_conv = nl.ndarray((B, NTAP, C3), dtype=bf16, buffer=nl.shared_hbm)
        new_ssm = nl.ndarray((B, Hl, D, D), dtype=f32, buffer=nl.shared_hbm)

    def ip_q(b, kind=None):  # plan 20: the dma_copy queue arguments of row b's in-place writes (IP_QUEUE)
        if stage is not None:  # plan 8 stage A: the state writes on SP, the conv writes on ACT (two separate chains)
            if kind == "ssm" and "W" in q:  # plan 7 control W: the state writes alternate SP / ACT by row
                return dict(dge_mode=hw, engine=aq if b % 2 else sp)
            return dict(dge_mode=hw, engine=sp if kind == "ssm" else aq)
        if IP_QUEUE == "swdge":
            return dict(dge_mode=nisa.dge_mode.swdge)
        if IP_QUEUE == "default":
            return {}
        return dict(dge_mode=hw, engine=aq if DYN_SPLIT and b % 2 else sp)  # the reads' alternation
    yinx = nl.ndarray((B, WB), dtype=bf16, buffer=nl.shared_hbm)

    # ================= slots: one dedicated [1, 1] offset tile per row (written before the row's DMAs)
    sl_sb = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots.ap(pattern=[[B, 1], [1, B]], offset=0), **dq("slots"))
    offs = []
    oeng = dict(engine=pool) if "O" in q else {}  # plan 7 O: GpSimd (idle at the start), not the compiler's VectorE
    for b in range(B):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=sl_sb[0:1, b:b + 1], **oeng)  # the device-proven form (round 8's open-pool reads)
        offs.append(ob)
    offs_w = offs  # the in-place writes' slots (pair mode: slots_out)
    if pair:
        so_sb = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=so_sb, src=slots_out.ap(pattern=[[B, 1], [1, B]], offset=0), **dq("slots"))
        offs_w = []
        for b in range(B):
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=so_sb[0:1, b:b + 1], **oeng)
            offs_w.append(ob)

    # ================= the weight ring: x staged in the last slot; the first in-projection tiles into the others
    ring = nl.ndarray((PMAX, NR + (Hp if OPROJ_EARLY else 0), TW), dtype=bf16, buffer=nl.sbuf)  # + o_proj^T slots
    XS = NR - 1
    nisa.dma_copy(dst=ring[0:B, XS, :], src=x.ap(pattern=[[HID, B], [1, HID]], offset=0))

    def load_split(dst_slot, src, base, ncol, kw=None):  # issue 18 P: WSPLIT column chunks, each its own DMA
        cw = ncol // WSPLIT
        for i in range(WSPLIT):
            nisa.dma_copy(dst=ring[:, dst_slot, i * cw:(i + 1) * cw],
                          src=src.ap(pattern=[[ncol, PMAX], [1, cw]], offset=base + i * cw),
                          **(kw or ({"dge_mode": nisa.dge_mode.none} if P_DGE == "none" else {})))

    def load_tile(t):  # in-projection tile t of this program into ring slot t % NR (8 KiB per partition)
        if "P" in q:
            load_split(t % NR, w_in_t, (pid * NT + t) * PMAX * TW, TW)
            return
        nisa.dma_copy(dst=ring[:, t % NR, :], src=w_in_t.ap(pattern=[[TW, PMAX], [1, TW]],
                                                            offset=(pid * NT + t) * PMAX * TW))

    # o_proj^T of head i: its own slot NR + i (plan 9 it 2), or (round 17) the slot of in-projection tile NT-4+i
    oslot = [NR + i if OPROJ_EARLY else (NT - NR + i) % NR for i in range(Hp)]

    def load_oproj(i):  # o_proj^T of the program's head i into its slot (8 KiB per partition)
        if "P" in q:
            load_split(oslot[i], o_proj_t, (h0 + i) * D * HID, HID)
            return
        nisa.dma_copy(dst=ring[:, oslot[i], :], src=o_proj_t.ap(pattern=[[HID, D], [1, HID]],
                                                                 offset=(h0 + i) * D * HID), **dq("oproj", i))

    for t in range(NR - 1):
        load_tile(t)

    # ================= conv windows: each row's 3 state taps by one scalar-offset read, token-major staging
    # [(row, tap, q|k|v), channel] per half of <= RH rows (round 11)
    halves = [(r0, min(RH, B - r0)) for r0 in range(0, B, RH)]
    stages = []
    for r0, nr in halves:
        st = nl.ndarray((nr * NTAP * NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
        for r in range(nr):
            p0 = r * NTAP * NSEG
            eng = aq if DYN_SPLIT and (r0 + r) % 2 else sp  # plan 9 it 2: SP and ACT (j76: SP issue-bound)
            nisa.dma_copy(dst=st[p0:p0 + NTAP * NSEG, :],
                          src=conv_rows.ap(pattern=[[C, NTAP * NSEG], [1, NQ]], offset=h0 * D,
                                           scalar_offset=offs[r0 + r], indirect_dim=0),
                          dge_mode=hw, engine=eng)
        stages.append(st)

    # ================= small inputs (load-time layouts: channel-major conv taps, f_b^T / g_b^T, the b rows)
    wct = nl.ndarray((D, Hp, STG), dtype=f32, buffer=nl.sbuf)  # [ch, h, (t, s)]
    nisa.dma_copy(dst=wct, src=conv_t.ap(pattern=[[Hl * STG, D], [1, Hp * STG]], offset=h0 * STG))
    auxt = nl.ndarray((PMAX, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=auxt, src=aux.ap(pattern=[[NA, PMAX], [1, NA]], offset=0))
    fbT = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)  # [j, h, ch]
    nisa.dma_copy(dst=fbT, src=f_bt.ap(pattern=[[Hl * D, D], [1, Hp * D]], offset=h0 * D))
    gbT = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=gbT, src=g_bt.ap(pattern=[[Hl * D, D], [1, Hp * D]], offset=h0 * D))
    wb = nl.ndarray((PMAX, KT * Hp), dtype=bf16, buffer=nl.sbuf)  # [k, (kt, h)]
    nisa.dma_copy(dst=wb, src=w_b_t.ap(pattern=[[KT * Hp, PMAX], [1, KT * Hp]], offset=pid * PMAX * KT * Hp))

    # ================= state reads: each head of a row by its own scalar-offset read into a ring of NSB rows; the
    # first NSB rows here (alternating the SP / ACT queues), row b >= NSB right after row b - NSB's store (SP)
    nsb = B // NCH if pair else state_rows(B, stage)  # plan 8 stage A: every state resident for B <= NSB_ALL (pair
    # mode: one state tile per request, every one resident)
    SB = nl.ndarray((D, nsb, Hp, D), dtype=f32, buffer=nl.sbuf)  # [k, slot, h, v]

    def sidx(b):  # row b's state tile (pair mode: the pair's one tile, updated row after row)
        return b // NCH if pair else b % nsb

    def load_state(b, eng):  # (pair mode: b is the pair's first row)
        if stage is not None and READ_ROW:  # plan 8 stage A: the row's Hp heads by one read (the write's pattern)
            if "R" not in q:  # plan 8: SP; plan 7 R: the caller's queue
                eng = sp
            nisa.dma_copy(dst=SB[:, sidx(b), :, :],
                          src=ssm_rows.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D,
                                          scalar_offset=offs[b], indirect_dim=0),
                          dge_mode=hw, engine=eng)
            return
        for h in range(Hp):
            if DYN_SPLIT:  # plan 9 it 2: (row, head) alternates SP / ACT (j76: SP ~0.6 + 0.3 us per read, 81% busy)
                eng = sp if (b + h) % 2 == 0 else aq
            nisa.dma_copy(dst=SB[:, b % nsb, h, :],
                          src=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D, scalar_offset=offs[b],
                                          indirect_dim=0),
                          dge_mode=hw, engine=eng)

    nup = min(nsb, Q_R_UPFRONT) if "R" in q else nsb  # plan 7 R: the other rows' reads after the in-projection
    kernel_assert(not pair or nup == nsb, "pair mode reads every pair's state up front (no plan 7 R)")
    for b in range(nup):
        load_state(NCH * b if pair else b, sp if b % 2 == 0 else aq)

    # ================= the new conv state's old taps [conv[1:]]: exact bf16 copies (static writes)
    def conv_old_taps():
        if stage is not None:  # plan 8 stage A: one write per row of taps 1..3 (`conv_write`), in the recurrence
            return
        for (r0, nr), st in zip(halves, stages):
            for r in range(nr):
                if in_place:  # plan 20: taps 1, 2 -> the slot's taps 0, 1
                    nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, (NTAP - 1) * NSEG], [1, NQ]], offset=h0 * D,
                                                   scalar_offset=offs[r0 + r], indirect_dim=0),
                                  src=st[r * NTAP * NSEG + NSEG:(r + 1) * NTAP * NSEG, :], **ip_q(r0 + r))
                    continue
                nisa.dma_copy(dst=new_conv.ap(pattern=[[C, (NTAP - 1) * NSEG], [1, NQ]],
                                              offset=(r0 + r) * NTAP * C3 + h0 * D),
                              src=st[r * NTAP * NSEG + NSEG:(r + 1) * NTAP * NSEG, :])

    if not CONV_LATE:
        conv_old_taps()

    # ================= constants
    ones = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
    nisa.memset(dst=ones, value=1.0)
    eye1 = nl.ndarray((Hp, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eye1, value=1.0)
    eye = nl.ndarray((Hp, Hp), dtype=f32, buffer=nl.sbuf)  # [Hp, Hp] identity (GpSimd affine_select, as mhc_nki)
    nisa.affine_select(dst=eye, pattern=[[-1, Hp]], channel_multiplier=1, on_true_tile=eye1, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    sel = nl.ndarray((Hp, Hp, PMAX), dtype=bf16, buffer=nl.sbuf)  # sel[h', h, :] = (h' == h): the b selectors
    nisa.tensor_copy(dst=sel, src=eye.expand_dim(2).broadcast(2, PMAX), engine=vec)
    if stage != "B":
        Zk = nl.ndarray((D, KG, PMAX), dtype=f32, buffer=nl.sbuf)  # [k, j, 32 h] = k of (row 4 g + j, h); else 0
        nisa.memset(dst=Zk, value=0.0, engine=pool)
        KR = nl.ndarray((PMAX, 2, KG, D), dtype=f32, buffer=nl.sbuf)  # [32 h, g % 2, j, :] = k of (row 4 g + j, h)
        Z = nl.ndarray((D, NZ, PMAX), dtype=f32, buffer=nl.sbuf)  # [v, b % NZ, 32 h] = u of (b, h); zero elsewhere
        nisa.memset(dst=Z, value=0.0, engine=pool)
        UR = nl.ndarray((PMAX, 2, D), dtype=f32, buffer=nl.sbuf)  # [32 h, b % 2, :] = u of (b, h)
        Zkv = Zk.reshape((D, KG, HP_MAX, QUAD))
        Zv = Z.reshape((D, NZ, HP_MAX, QUAD))
    O = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)  # [v, b, h] = o of (b, h)

    # ================= x^T (bit-exact bf16 TensorE transposes of the staged rows), then the last first tile
    # (B odd, the latency layout's 1-row step: x^T's PSUM columns padded to even, bf16 PSUM transposes must start
    # 4-byte aligned)
    pxT = nl.ndarray((PMAX, KT, B + B % 2), dtype=bf16, buffer=nl.psum)
    for kt in range(KT):
        nisa.nc_transpose(dst=pxT[:, kt, 0:B], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)
    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]
    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:B], engine=vec)
    load_tile(NR - 1)  # into the staging slot, after the transposes read it
    if OPROJ_EARLY and NT == NR:  # Hl 2: no ring refill follows; o_proj^T right behind the last tile
        for i in range(Hp):
            load_oproj(i)

    # ================= the conv windows' state taps channel-major (bit-exact bf16 transposes): F[ch, h, b, (t, s)]
    F = nl.ndarray((D, Hp, B, STG), dtype=bf16, buffer=nl.sbuf)

    def conv_windows():
        for (r0, nr), st in zip(halves, stages):
            pt = nl.ndarray((D, Hp, nr * NTAP * NSEG), dtype=bf16, buffer=nl.psum)
            for h in range(Hp):
                nisa.nc_transpose(dst=pt[:, h, :], data=st[:, h * D:(h + 1) * D], engine=tens)
            nisa.tensor_copy(dst=F[:, :, r0:r0 + nr, 0:NTAP * NSEG], src=pt.reshape((D, Hp, nr, NTAP * NSEG)),
                             engine=vec)

    if not CONV_LATE:
        conv_windows()
    Fv = F.reshape((D, Hp, B, KCONV, NSEG))

    # ================= b = the b rows' projection [Hp, B] (fp32 PSUM over the k-tiles, one bf16 rounding), then
    # beta = sigmoid(b) on every partition (exact bf16 0/1 selector matmuls)
    pbm = nl.ndarray((Hp, B), dtype=f32, buffer=nl.psum)
    for kt in range(KT):
        nisa.nc_matmul(dst=pbm, stationary=wb[:, kt * Hp:(kt + 1) * Hp], moving=xT[:, kt, :])
    b16 = nl.ndarray((Hp, B), dtype=bf16, buffer=nl.sbuf)  # yin's b (bf16)
    nisa.tensor_copy(dst=b16, src=pbm, engine=vec)
    pb = nl.ndarray((PMAX, Hp, B), dtype=f32, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_matmul(dst=pb[:, h, :], stationary=sel[:, h, :], moving=b16)
    BETA = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=BETA, op=nl.sigmoid, data=pb)

    # ================= the in-projection: tile t's 32 matmuls (weight tile stationary, x^T moving, fp32 PSUM in k
    # order), one bf16 rounding into its channel-major destination; the next DMA into the released slot
    fgT = nl.ndarray((D, 2, B), dtype=bf16, buffer=nl.sbuf)  # [j, f_a | g_a, b]
    gpb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    EG = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # exp(g), g = -5 sigmoid(.)
    gbb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    sgt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

    def gate():  # e^g = exp(-5 sigmoid(exp(A_log) (f_b f_a + dt_bias))), channel-major, the fp32 product
        pg = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=pg[:, h, :], stationary=fbT[:, h, :], moving=fgT[:, 0, :])
        nisa.tensor_copy(dst=gpb, src=pg, engine=act)
        gt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gt, data1=gpb, data2=auxt[:, h0:h0 + Hp].expand_dim(2).broadcast(2, B), op=nl.add,
                           engine=vec)
        ga = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ga, data1=gt, data2=auxt[:, Hl + h0:Hl + h0 + Hp].expand_dim(2).broadcast(2, B),
                           op=nl.multiply, engine=vec if GATE_VEC else pool)
        gs = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        if "C" in q:  # plan 7 C: ACT's conv slot reads before its first gate activation (exact copies, overwritten)
            for i, ((r0, nr), st) in enumerate(zip(halves, stages)):
                nisa.tensor_copy(dst=gs[0:nr * NTAP * NSEG, i, 0:1], src=st[:, 0:1], engine=act)
        nisa.activation(dst=gs, op=nl.sigmoid, data=ga)
        nisa.activation(dst=EG, op=nl.exp, data=gs, scale=LOWER)

    def out_gate():  # sigmoid(g_b g_a), channel-major (the fp32 product)
        pgb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=pgb[:, h, :], stationary=gbT[:, h, :], moving=fgT[:, 1, :])
        nisa.tensor_copy(dst=gbb, src=pgb, engine=act)
        nisa.activation(dst=sgt, op=nl.sigmoid, data=gbb)

    for t, nm in enumerate(names):
        slot = t % NR
        pt = nl.ndarray((PMAX, B), dtype=f32, buffer=nl.psum)
        for kt in range(KT):
            nisa.nc_matmul(dst=pt, stationary=ring[:, slot, kt * D:(kt + 1) * D], moving=xT[:, kt, :])
        if nm == "fa":
            dst = fgT[:, 0, :]
        elif nm == "ga":
            dst = fgT[:, 1, :]
        else:
            dst = F[:, nm[0], :, NTAP * NSEG + nm[1]]  # tap 3 of the conv window (the current q | k | v)
        nisa.tensor_copy(dst=dst, src=pt, engine=vec)  # yin: one bf16 rounding of the fp32 sum
        if t + NR < NT:
            load_tile(t + NR)
            if OPROJ_EARLY and t + NR == NT - 1 and "G" not in q:
                for i in range(Hp):  # right behind the last in-projection tile in the same queue
                    load_oproj(i)
        elif not OPROJ_EARLY and t - (NT - NR) < Hp:
            load_oproj(t - (NT - NR))
        if nm == "fa":
            gate()
        elif nm == "ga":
            out_gate()

    if "G" in q:  # plan 7 G: the o_proj^T loads behind the last tile's matmuls. Each slot's first element is written
        # from that tile's PSUM (then overwritten by the load: WAW), so SP / ACT cannot issue them at the kernel start
        for i in range(Hp):
            nisa.tensor_copy(dst=ring[0:1, oslot[i], 0:1], src=pt[0:1, 0:1], engine=act)
            load_oproj(i)

    if nup < nsb:  # plan 7 R: rows nup.. read behind the weight stream. Each slot's first element is written from the
        # last tile's PSUM (exact fp32 copy) so its read waits on the last tile's matmuls (WAW), then overwrites it
        nisa.tensor_copy(dst=SB[0:1, nup:nsb, 0, 0], src=pt[0:1, 0:nsb - nup], engine=act)
        for b in range(nup, nsb):
            load_state(b, sp if b % 2 == 0 else aq)

    if CONV_LATE:  # the conv slot reads landed long before the last in-projection tile
        conv_windows()
        conv_old_taps()
    if pair:  # row 2 i + 1's old taps 0..2 = row 2 i's taps 1..3 (its conv state after the row; exact copies; chains:
        # row b's from row b - 1's, in row order)
        for b in [b for b in range(B) if b % NCH]:
            nisa.tensor_copy(dst=F[:, :, b, 0:NTAP * NSEG], src=F[:, :, b - 1, NSEG:STG], engine=vec)

    # ================= causal conv (fp32, torch's tap order) + SiLU: Y[ch, h, b, q|k|v]
    WC = wct.reshape((D, Hp, KCONV, NSEG))
    acc = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    tmp = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=WC[:, :, 0, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, 0, :],
                       op=nl.multiply, engine=vec)
    for t in range(1, KCONV):
        nisa.tensor_tensor(dst=tmp, data1=WC[:, :, t, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, t, :],
                           op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp, op=nl.add, engine=vec)
    Y = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=Y, op=nl.silu, data=acc)

    # ================= l2norm of q (x 128^-0.5) and k: replicated sums of squares (fp32 ones-matmul), GpSimd rsqrt
    sq = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=Y[:, :, :, 0:2])
    pss = nl.ndarray((D, Hp * B * 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pss, stationary=ones, moving=sq.reshape((D, Hp * B * 2)), **OZ)
    pssv = pss.reshape((D, Hp, B, 2))
    sse = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sse[:, :, :, 0], data=pssv[:, :, :, 0], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                       operand1=QSCALE_INV2, engine=vec)
    nisa.tensor_scalar(dst=sse[:, :, :, 1], data=pssv[:, :, :, 1], op0=nl.add, operand0=EPS_L2, engine=vec)
    rn = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    QK = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)  # [ch, h, b, q | k], normalized (q scaled)
    nisa.tensor_tensor(dst=QK, data1=Y[:, :, :, 0:2], data2=rn, op=nl.multiply, engine=vec)
    Q, K, V = QK[:, :, :, 0], QK[:, :, :, 1], Y[:, :, :, 2]

    # ================= q.k (replicated sum), the moving columns MV = [m_u, m_o] and the additive terms WV = [beta v,
    # (q.k) beta v] (round 11)
    qkp = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qkp, data1=Q, data2=K, op=nl.multiply, engine=vec)
    pqk = nl.ndarray((D, Hp * B), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pqk, stationary=ones, moving=qkp.reshape((D, Hp * B)), **OZ)
    pqkv = pqk.reshape((D, Hp, B))
    MV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    WV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    neb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # -beta e^g
    nisa.scalar_tensor_tensor(dst=neb, data=EG, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=BETA)
    nisa.tensor_tensor(dst=MV[:, :, :, 0], data1=K, data2=neb, op=nl.multiply, engine=vec)  # m_u = -beta k e^g
    qe = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qe, data1=Q, data2=EG, op=nl.multiply, engine=vec)
    qbk = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qbk, data1=pqkv, data2=MV[:, :, :, 0], op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=MV[:, :, :, 1], data1=qe, data2=qbk, op=nl.add, engine=vec)  # m_o = q e^g - (q.k) beta k e^g
    nisa.tensor_tensor(dst=WV[:, :, :, 0], data1=BETA, data2=V, op=nl.multiply, engine=vec)  # beta v
    nisa.tensor_tensor(dst=WV[:, :, :, 1], data1=pqkv, data2=WV[:, :, :, 0], op=nl.multiply, engine=vec)

    # ================= new conv tap 3 and yin's b | f_a | g_a, token-major (bit-exact bf16 transposes; static writes)
    yr = nl.ndarray((B, NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
    for s in range(NSEG):
        py = nl.ndarray((B, NQ), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=py[:, h * D:(h + 1) * D], data=F[:, h, :, NTAP * NSEG + s], engine=tens)
        nisa.tensor_copy(dst=yr[:, s, :], src=py, engine=vec)
    wtap = []
    if stage is not None:  # plan 8 stage A: taps 1..3 of each half's rows token-major [(row, tap - 1, q|k|v), ch]
        F3 = nl.ndarray((D, Hp, B, NTAP * NSEG), dtype=bf16, buffer=nl.sbuf)  # F's taps 1..3, contiguous (exact)
        nisa.tensor_copy(dst=F3, src=F[:, :, :, NSEG:STG], engine=vec)
        for r0, nr in halves:  # (bit-exact bf16 transposes of F's taps 1..3: the slot staging's taps 1, 2 and yr)
            pw = nl.ndarray((nr * NTAP * NSEG, NQ), dtype=bf16, buffer=nl.psum)
            for h in range(Hp):
                nisa.nc_transpose(dst=pw[:, h * D:(h + 1) * D],
                                  data=F3[:, h, r0:r0 + nr, :].reshape((D, nr * NTAP * NSEG)), engine=tens)
            wt = nl.ndarray((nr * NTAP * NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wt, src=pw, engine=vec)
            wtap.append(wt)

    def conv_write(b):  # plan 8 stage A: row b's taps 1..3 -> the slot's taps 0..2 (the slot read's own pattern)
        r = b % RH
        nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, NTAP * NSEG], [1, NQ]], offset=h0 * D, scalar_offset=offs_w[b],
                                       indirect_dim=0),
                      src=wtap[b // RH][r * NTAP * NSEG:(r + 1) * NTAP * NSEG, :], **ip_q(b, "conv"))

    if stage is not None and CONV_EARLY:
        for b in range(B):
            conv_write(b)

    if in_place:  # plan 20: the current q | k | v -> the slot's tap 2, one write per row; and to yq (static)
        nisa.dma_copy(dst=yq.ap(pattern=[[C3, B], [C, NSEG], [1, NQ]], offset=h0 * D), src=yr)
        for b in range(B if stage is None else 0):
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[NTAP * C3, 1], [C, NSEG], [1, NQ]],
                                           offset=(NTAP - 1) * C3 + h0 * D, scalar_offset=offs[b], indirect_dim=0),
                          src=yr[b:b + 1, :, :], **ip_q(b + 1))
    else:
        nisa.dma_copy(dst=new_conv.ap(pattern=[[NTAP * C3, B], [C, NSEG], [1, NQ]], offset=(NTAP - 1) * C3 + h0 * D),
                      src=yr)
    pbt = nl.ndarray((B, Hp), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=pbt, data=b16, engine=tens)
    bT = nl.ndarray((B, Hp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bT, src=pbt, engine=vec)
    nisa.dma_copy(dst=yinx.ap(pattern=[[WB, B], [1, Hp]], offset=h0), src=bT)
    for s in range(2):  # f_a / g_a (both programs hold both): program p writes f_a (p = 0) or g_a (p = 1)
        if s % nprog != pid:
            continue
        pf = nl.ndarray((B, D), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pf, data=fgT[:, s, :], engine=tens)
        fgr = nl.ndarray((B, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fgr, src=pf, engine=vec)
        nisa.dma_copy(dst=yinx.ap(pattern=[[WB, B], [1, D]], offset=Hl + s * D), src=fgr)

    # ================= the recurrence, software-pipelined over rows (round 11's per-row steps; fresh PSUM tiles per
    # row: the compiler infers each tile's first-write / accumulate flags, NOTES.md round 8)
    def k_group(g):  # k of rows 4 g .. 4 g + 3 on partitions 32 h (fp32 transposes, exact) -> KR[:, g % 2]
        b0 = g * KG
        nb = min(KG, B - b0)
        nisa.tensor_copy(dst=Zkv[:, 0:nb, 0:Hp, 0], src=K[:, :, b0:b0 + nb].permute((0, 2, 1)), engine=vec)
        pk = nl.ndarray((PMAX, KG, D), dtype=f32, buffer=nl.psum)
        for j in range(nb):
            nisa.nc_transpose(dst=pk[:, j, :], data=Zk[:, j, :], engine=tens)
        nisa.tensor_copy(dst=KR[:, g % 2, 0:nb, :], src=pk[:, 0:nb, :], engine=act if stage is None else vec)

    def mm1_uo(b):
        # [m_u, m_o]^T S for every head (S stationary, two moving columns), then u = beta v - beta kS into Z (column
        # 32 h) and o = (q.k) beta v + qS - (q.k) beta kS into O
        kq = nl.ndarray((D, Hp, 2), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=kq[:, h, :], stationary=SB[:, sidx(b), h, :], moving=MV[:, h, b, :])
        nisa.tensor_tensor(dst=Zv[:, b % NZ, 0:Hp, 0], data1=kq[:, :, 0], data2=WV[:, :, b, 0], op=nl.add,
                           engine=vec)
        nisa.tensor_tensor(dst=O[:, b, :], data1=kq[:, :, 1], data2=WV[:, :, b, 1], op=nl.add, engine=vec)

    def u_rows(b):  # u of head h on partition 32 h (fp32 transpose, exact) -> UR[:, b % 2]
        pu = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pu, data=Z[:, b % NZ, :], engine=tens)
        nisa.tensor_copy(dst=UR[:, b % 2, :], src=pu, engine=act if stage is None else vec)

    def update(b):  # S <- e^g o S + k u^T in place (outer product: K = 1 fp32 matmul at partition 32 h), store
        pd = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.psum)
        g2, j = (b // KG) % 2, b % KG
        for h in range(Hp):
            p = QUAD * h
            nisa.nc_matmul(dst=pd[:, h, :], stationary=KR[p:p + 1, g2, j, :], moving=UR[p:p + 1, b % 2, :])
        s_ = sidx(b)
        for h in range(Hp):
            nisa.scalar_tensor_tensor(dst=SB[:, s_, h, :], data=SB[:, s_, h, :], op0=nl.multiply,
                                      operand0=EG[:, h, b:b + 1], op1=nl.add, operand1=pd[:, h, :])
        store_row(b, s_)

    def store_row(b, s_):  # the new state of row b (in place: + stage A / B's conv taps); the slot's next read
        if in_place:  # plan 20: the state into the row's slot
            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D,
                                          scalar_offset=offs_w[b], indirect_dim=0),
                          src=SB[:, s_, :, :], **ip_q(b, "ssm"))
            if stage is not None and not CONV_EARLY:
                conv_write(b)
        else:
            nisa.dma_copy(dst=new_ssm.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=(b * Hl + h0) * D * D),
                          src=SB[:, s_, :, :])
        if b + nsb < B and not pair:
            load_state(b + nsb, sp)  # the next row of this slot, after the store read it

    zb = nl.ndarray((D, B, Hp), dtype=bf16, buffer=nl.sbuf)  # z, channel-major [ch, b, h]

    def rmsnorm_z():  # gated RMSNorm (fp32) over every row's o -> z bf16
        osq = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=O)
        pms = nl.ndarray((D, B * Hp), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pms, stationary=ones, moving=osq.reshape((D, B * Hp)), **OZ)
        mse = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse.reshape((D, B * Hp)), data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add,
                           operand1=EPS_NORM, engine=vec)
        rs = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        z1 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z1, data1=O, data2=rs, op=nl.multiply, engine=vec)
        z2 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z2, data=z1, op0=nl.multiply, operand0=auxt[:, 2 * Hl:2 * Hl + 1], engine=vec)
        nisa.tensor_tensor(dst=zb, data1=z2, data2=sgt.permute((0, 2, 1)), op=nl.multiply, engine=vec)

    def recurrence():  # round 11 .. stage A: per row 4 S-stationary matmuls, 4 K = 1 outer products, k / u transposes
        k_group(0)
        for i in range(-2, B):  # step i: mm1 + u / o of row i + 2, u rows of row i + 1, update + store of row i
            g = (i + 3) // KG
            if i >= 1 and (i + 3) % KG == 0 and g * KG < B:
                k_group(g)  # after row 4 g - 5's update (its KR slot), before row 4 g's
            if i + 2 < B:
                mm1_uo(i + 2)
            if i + 2 == B - 1:
                rmsnorm_z()  # every row's o is in O: the norm runs under the last rows' updates (round 11: after them)
            if 0 <= i + 1 < B:
                u_rows(i + 1)
            if i >= 0:
                update(i)

    def recurrence_chain():  # stage A chain mode: rows in order, each row's mm1 after the previous row's state update
        for b in range(B):
            if b % KG == 0:
                k_group(b // KG)
            mm1_uo(b)
            if b == B - 1:
                rmsnorm_z()
            u_rows(b)
            update(b)

    def recurrence_b():  # plan 8 stage B: per row ONE S-moving fp32 matmul and ONE block-diagonal outer product
        # rows in groups of GR = 16 (row j of a group <-> partition 32 h + j of head h's quadrant; 32 h + 16 + j: o)
        groups = [(r0, min(GR, B - r0)) for r0 in range(0, B, GR)]
        ng = len(groups)
        NC = QUAD * Hp  # stationary columns / output partitions of mm1 (head h's quadrant: 32 h .. 32 h + 31)
        # selectors: SELK[p, j] = (p % 32 == j), SELO[p, j] = (p % 32 == 16 + j) on the Hp quadrants (exact 0 / 1)
        sk4 = nl.ndarray((PMAX, Hp, GR), dtype=f32, buffer=nl.sbuf)
        so4 = nl.ndarray((PMAX, Hp, GR), dtype=f32, buffer=nl.sbuf)
        nisa.affine_select(dst=sk4, pattern=[[-QUAD, Hp], [-1, GR]], channel_multiplier=1,
                           on_true_tile=ones[:, 0:Hp * GR].reshape((PMAX, Hp, GR)), on_false_value=0.0,
                           cmp_op=nl.equal, offset=0)
        nisa.affine_select(dst=so4, pattern=[[-QUAD, Hp], [-1, GR]], channel_multiplier=1,
                           on_true_tile=ones[:, 0:Hp * GR].reshape((PMAX, Hp, GR)), on_false_value=0.0,
                           cmp_op=nl.equal, offset=-GR)
        SELK = nl.ndarray((PMAX, GR), dtype=f32, buffer=nl.sbuf)
        SELO = nl.ndarray((PMAX, GR), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=SELK, src=sk4[:, 0, :], engine=vec)
        nisa.tensor_copy(dst=SELO, src=so4[:, 0, :], engine=vec)
        for h in range(1, Hp):
            nisa.tensor_tensor(dst=SELK, data1=SELK, data2=sk4[:, h, :], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=SELO, data1=SELO, data2=so4[:, h, :], op=nl.add, engine=vec)
        # per group: the mm1 stationary MS [k, 32 h + 16 u + j] = (m_u | m_o)[k] of (row j, h); the k rows KB[32 h + j,
        # b, :] = k of (b, h) masked to row b (zero on every other partition); the additive rows BV2 [32 h + j] = beta
        # v, [32 h + 16 + j] = (q.k) beta v (fp32 transposes, exact)
        RB = bf16 if ("F" in q and not pair) else f32  # issue 18 F: the recurrence matmuls' operand dtype
        MS = nl.ndarray((D, ng, NC), dtype=RB, buffer=nl.sbuf)
        seng = vec if "V" in q else pool  # plan 7 V: the setup's memsets and 0 / 1 mask multiplies on VectorE
        nisa.memset(dst=MS, value=0.0, engine=seng)
        KC = nl.ndarray((D, ng, NC), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=KC, value=0.0, engine=seng)
        WC = nl.ndarray((D, ng, NC), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=WC, value=0.0, engine=seng)
        KB = nl.ndarray((NC, B, D), dtype=RB, buffer=nl.sbuf)
        BV2 = nl.ndarray((NC, ng, D), dtype=f32, buffer=nl.sbuf)
        if RB is bf16:  # F: each row's state as bf16, mm1's moving operand
            SBb = nl.ndarray((D, nsb, Hp, D), dtype=bf16, buffer=nl.sbuf)
        URB = nl.ndarray((NC, NUB, Hp * D), dtype=RB, buffer=nl.sbuf)  # u (and o) rows, block-diagonal; else 0
        nisa.memset(dst=URB, value=0.0, engine=seng)
        if O_SEL == "pe":  # SELD[:, j, :] = the identity masked to rows 32 h + 16 + j (exact 0 / 1)
            eye128 = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
            nisa.affine_select(dst=eye128, pattern=[[-1, PMAX]], channel_multiplier=1, on_true_tile=ones,
                               on_false_value=0.0, cmp_op=nl.equal, offset=0)
            SELD = nl.ndarray((PMAX, GR, NC), dtype=RB, buffer=nl.sbuf)
            for j in range(min(GR, B)):
                nisa.tensor_scalar(dst=SELD[:, j, :], data=eye128[:, 0:NC], op0=nl.multiply,
                                   operand0=SELO[:, j:j + 1], engine=seng)
            OBS = nl.ndarray((NC, Hp * D), dtype=f32, buffer=nl.sbuf)  # the group's o rows (PSUM copy)
            pos = [None] * ng
        else:
            OR = nl.ndarray((NC, 2, D), dtype=f32, buffer=nl.sbuf)  # o rows of a group [32 h + 16 + j, :]; else 0
            nisa.memset(dst=OR, value=0.0, engine=seng)

        def group_prep(g):
            r0, nr = groups[g]
            msv = MS[:, g, :].reshape((D, Hp, 2, GR))
            for u in range(2):
                nisa.tensor_copy(dst=msv[:, :, u, 0:nr], src=MV[:, :, r0:r0 + nr, u], engine=vec)
            wcv = WC[:, g, :].reshape((D, Hp, 2, GR))
            for u in range(2):
                nisa.tensor_copy(dst=wcv[:, :, u, 0:nr], src=WV[:, :, r0:r0 + nr, u], engine=vec)
            kcv = KC[:, g, :].reshape((D, Hp, QUAD))
            nisa.tensor_copy(dst=kcv[:, :, 0:nr], src=K[:, :, r0:r0 + nr], engine=vec)
            pkr = nl.ndarray((NC, D), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=pkr, data=KC[:, g, :], engine=tens)
            krg = nl.ndarray((NC, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=krg, src=pkr, engine=vec)
            for j in range(nr):  # KB[:, r0 + j] = the group's k rows masked to row j (GpSimd: SBUF only, off-path)
                nisa.tensor_scalar(dst=KB[:, r0 + j, :], data=krg, op0=nl.multiply, operand0=SELK[0:NC, j:j + 1],
                                   engine=seng)
            pbv = nl.ndarray((NC, D), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=pbv, data=WC[:, g, :], engine=tens)
            nisa.tensor_copy(dst=BV2[:, g, :], src=pbv, engine=vec)

        def mm1_b(b):  # P [32 h + 16 u + j', (h', v)] = (m_u | m_o of row j')^T S_h' of row b; u / o: rows j, 16 + j
            g, j = b // GR, b % GR
            pq = nl.ndarray((NC, Hp * D), dtype=f32, buffer=nl.psum)
            SM = SB
            if RB is bf16:  # F: the row's state rounded to bf16 once (ScalarE), mm1's moving operand
                nisa.tensor_copy(dst=SBb[:, sidx(b), :, :], src=SB[:, sidx(b), :, :], engine=act)
                SM = SBb
            nisa.nc_matmul(dst=pq, stationary=MS[:, g, :], moving=SM[:, sidx(b), :, :].reshape((D, Hp * D)))
            for h in range(Hp):  # u = beta v + m_u^T S, o = (q.k) beta v + m_o^T S on the diagonal block (exact adds)
                q0 = QUAD * h
                nisa.tensor_tensor(dst=URB[q0:q0 + QUAD, b % NUB, h * D:(h + 1) * D],
                                   data1=pq[q0:q0 + QUAD, h * D:(h + 1) * D], data2=BV2[q0:q0 + QUAD, g, :], op=nl.add,
                                   engine=vec)

        def o_acc(b):  # o of row b into the group's o rows (x 1 on row 16 + j, x 0 elsewhere: exact); 1-partition
            g, j = b // GR, b % GR  # accesses must start on a quadrant (neuronx-cc), hence the masked quadrant op
            if O_SEL == "pe":  # rows 32 h + 16 + j of URB (block h: o; other blocks 0) into the group's PSUM tile
                if j == 0:
                    pos[g] = nl.ndarray((NC, Hp * D), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pos[g], stationary=SELD[:, j, :], moving=URB[:, b % NUB, :], **OZ)
                return
            for h in range(Hp):
                q0 = QUAD * h
                nisa.scalar_tensor_tensor(dst=OR[q0:q0 + QUAD, g % 2, :],
                                          data=URB[q0:q0 + QUAD, b % NUB, h * D:(h + 1) * D], op0=nl.multiply,
                                          operand0=SELO[q0:q0 + QUAD, j:j + 1], op1=nl.add,
                                          operand1=OR[q0:q0 + QUAD, g % 2, :])

        def o_out(g):  # the group's o rows channel-major into O (one fp32 transpose, exact)
            r0, nr = groups[g]
            if O_SEL == "pe":  # (one fp32 transpose per head of the group's o rows)
                nisa.tensor_copy(dst=OBS, src=pos[g], engine=vec)
                pt = nl.ndarray((D, Hp, NC), dtype=f32, buffer=nl.psum)
                for h in range(Hp):
                    nisa.nc_transpose(dst=pt[:, h, :], data=OBS[:, h * D:(h + 1) * D], engine=tens)
                for h in range(Hp):
                    p = QUAD * h + GR
                    nisa.tensor_copy(dst=O[:, r0:r0 + nr, h], src=pt[:, h, p:p + nr], engine=vec)
                return
            po = nl.ndarray((D, NC), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=po, data=OR[:, g % 2, :], engine=tens)
            nisa.tensor_copy(dst=O[:, r0:r0 + nr, :],
                             src=po.reshape((D, Hp, QUAD))[:, :, GR:GR + nr].permute((0, 2, 1)), engine=vec)

        def update_b(b):  # S <- e^g o S + k u^T: ONE outer product for the 4 heads (stationary: row b's k rows)
            pd = nl.ndarray((D, Hp * D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pd, stationary=KB[:, b, :], moving=URB[:, b % NUB, :])
            s_ = sidx(b)
            for h in range(Hp):
                nisa.scalar_tensor_tensor(dst=SB[:, s_, h, :], data=SB[:, s_, h, :], op0=nl.multiply,
                                          operand0=EG[:, h, b:b + 1], op1=nl.add, operand1=pd[:, h * D:(h + 1) * D])
            store_row(b, s_)

        for g in range(ng):
            group_prep(g)
        if pair:  # row 2 i + 1's mm1 after row 2 i's update (its state); the next pair's first mm1 ahead of it
            mm1_b(0)
            for i in range(B):
                o_acc(i)
                update_b(i)
                if (i + 1) % NCH:  # the chain's next row (after this row's update); before the chain's last row,
                    mm1_b(i + 1)  # the next chain's first row ahead of it (NCH 2: the pair order)
                    if (i + 1) % NCH == NCH - 1 and i + 2 < B:
                        mm1_b(i + 2)
                if i % GR == GR - 1 or i == B - 1:
                    o_out(i // GR)
            rmsnorm_z()
            return
        for i in range(-1, B):  # step i: mm1 + u / o rows of row i + 1, outer product + update + store of row i
            if i + 1 < B:
                mm1_b(i + 1)
            if i >= 0:
                o_acc(i)
                update_b(i)
                if i % GR == GR - 1 or i == B - 1:
                    o_out(i // GR)
        rmsnorm_z()

    if stage == "B":
        recurrence_b()
    elif pair:
        recurrence_chain()
    else:
        recurrence()

    # ================= o_proj: z^T [B, ch] x o_proj^T [ch, 512 out] per head, fp32 PSUM over the heads (head
    # order) -> program p's fp32 partial, stored per 512-column chunk
    NPS = nps_slots(q, HID)  # plan 7 T: 4 staging slots (the stores' round trip no longer paces the copies)
    PS = nl.ndarray((B, NPS, OCH), dtype=f32, buffer=nl.sbuf)
    for c in range(HID // OCH):
        po = nl.ndarray((B, OCH), dtype=f32, buffer=nl.psum)
        for i in range(Hp):
            nisa.nc_matmul(dst=po, stationary=zb[:, :, i], moving=ring[:, oslot[i], c * OCH:(c + 1) * OCH])
        nisa.tensor_copy(dst=PS[:, c % NPS, :], src=po, engine=vec if c % 2 == 0 else act)
        nisa.dma_copy(dst=part.ap(pattern=[[HID, B], [1, OCH]], offset=pid * B * HID + c * OCH), src=PS[:, c % NPS, :],
                      **dq("part", c))
    if in_place:
        return part, yq, yinx
    return part, new_conv, new_ssm, yinx


# ===================================================================================================================
# plan 9: ROUND 17'S KERNEL, RETAINED (impl "nki_r17": the bench's and the tests' comparison; not on the production
# path). Verbatim round 17 (its constants renamed RING_R17 / B_MAX_R17). Keep this section last: the tests' bf16-gate
# variant (the tests' compiled-torch helpers) patches only the production kernel above it.
RING_R17 = 4
B_MAX_R17 = 32


def kda_decode_fused_tkg_r17(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t):
    B, HID = x.shape
    NS, CW = conv_rows.shape
    NS2, SW = ssm_rows.shape
    Hl = conv_t.shape[1]
    C = Hl * D
    C3 = NSEG * C
    NA = aux.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Hl % nprog == 0 and Hl // nprog <= HP_MAX,
                  f"kda_decode_fused_tkg_r17 splits the {Hl} heads over {nprog} programs, at most {HP_MAX} each")
    Hp = Hl // nprog
    h0 = pid * Hp
    NQ = Hp * D  # the program's channels of each of q, k, v
    KT = HID // PMAX  # in-projection k-tiles
    TW = KT * D  # one in-projection tile per partition: KT k-tiles x 128 output channels
    NT = 2 + NSEG * Hp
    WB = Hl + 2 * D  # yin's b | f_a | g_a columns
    kernel_assert(HID % PMAX == 0 and tuple(w_in_t.shape) == (nprog, NT, PMAX, TW)
                  and tuple(w_b_t.shape) == (nprog, PMAX, KT * Hp),
                  f"kda_decode_fused_tkg_r17 in-projection layouts: x {tuple(x.shape)}, w_in_t {tuple(w_in_t.shape)}, "
                  f"w_b_t {tuple(w_b_t.shape)}")
    kernel_assert(tuple(conv_t.shape) == (D, Hl, STG) and tuple(f_bt.shape) == (D, Hl, D)
                  and tuple(g_bt.shape) == (D, Hl, D) and tuple(aux.shape) == (PMAX, 2 * Hl + 1)
                  and tuple(o_proj_t.shape) == (Hl, D, HID),
                  f"kda_decode_fused_tkg_r17 weights: conv_t {tuple(conv_t.shape)}, f_bt {tuple(f_bt.shape)}, g_bt "
                  f"{tuple(g_bt.shape)}, aux {tuple(aux.shape)}, o_proj_t {tuple(o_proj_t.shape)}")
    kernel_assert(CW == NTAP * C3 and SW == Hl * D * D and NS2 == NS and tuple(slots.shape) == (1, B),
                  f"kda_decode_fused_tkg_r17 pools / slots: conv {tuple(conv_rows.shape)}, ssm "
                  f"{tuple(ssm_rows.shape)}, slots {tuple(slots.shape)}")
    kernel_assert(0 < B <= B_MAX_R17, f"kda_decode_fused_tkg_r17 needs 1 <= B <= {B_MAX_R17} rows, got B={B}")
    kernel_assert(NT >= RING_R17 and Hp <= RING_R17,
                  f"kda_decode_fused_tkg_r17 ring: {NT} tiles, {Hp} heads, {RING_R17} slots")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar  # the HWDGE trigger queues (SP, ACT) of the scalar-offset reads
    names = tile_names(Hp)

    part = nl.ndarray((nprog, B, HID), dtype=f32, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((B, NTAP, C3), dtype=bf16, buffer=nl.shared_hbm)
    new_ssm = nl.ndarray((B, Hl, D, D), dtype=f32, buffer=nl.shared_hbm)
    yinx = nl.ndarray((B, WB), dtype=bf16, buffer=nl.shared_hbm)

    # ================= slots: one dedicated [1, 1] offset tile per row (written before the row's DMAs)
    sl_sb = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots.ap(pattern=[[B, 1], [1, B]], offset=0))
    offs = []
    for b in range(B):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=sl_sb[0:1, b:b + 1])  # the device-proven form (round 8's open-pool reads)
        offs.append(ob)

    # ================= the weight ring: x staged in the last slot; the first in-projection tiles into the others
    ring = nl.ndarray((PMAX, RING_R17, TW), dtype=bf16, buffer=nl.sbuf)
    XS = RING_R17 - 1
    nisa.dma_copy(dst=ring[0:B, XS, :], src=x.ap(pattern=[[HID, B], [1, HID]], offset=0))

    def load_tile(t):  # in-projection tile t of this program into ring slot t % RING_R17 (8 KiB per partition)
        nisa.dma_copy(dst=ring[:, t % RING_R17, :], src=w_in_t.ap(pattern=[[TW, PMAX], [1, TW]],
                                                              offset=(pid * NT + t) * PMAX * TW))

    oslot = [(NT - RING_R17 + i) % RING_R17 for i in range(Hp)]  # o_proj^T of head i: the slot of tile NT-4+i

    def load_oproj(i):  # o_proj^T of the program's head i into the slot its last in-projection tile released
        nisa.dma_copy(dst=ring[:, oslot[i], :], src=o_proj_t.ap(pattern=[[HID, D], [1, HID]],
                                                                 offset=(h0 + i) * D * HID))

    for t in range(RING_R17 - 1):
        load_tile(t)

    # ================= conv windows: each row's 3 state taps by one scalar-offset read, token-major staging
    # [(row, tap, q|k|v), channel] per half of <= RH rows (round 11)
    halves = [(r0, min(RH, B - r0)) for r0 in range(0, B, RH)]
    stage = []
    for r0, nr in halves:
        st = nl.ndarray((nr * NTAP * NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
        for r in range(nr):
            p0 = r * NTAP * NSEG
            nisa.dma_copy(dst=st[p0:p0 + NTAP * NSEG, :],
                          src=conv_rows.ap(pattern=[[C, NTAP * NSEG], [1, NQ]], offset=h0 * D,
                                           scalar_offset=offs[r0 + r], indirect_dim=0),
                          dge_mode=hw, engine=sp)
        stage.append(st)

    # ================= small inputs (load-time layouts: channel-major conv taps, f_b^T / g_b^T, the b rows)
    wct = nl.ndarray((D, Hp, STG), dtype=f32, buffer=nl.sbuf)  # [ch, h, (t, s)]
    nisa.dma_copy(dst=wct, src=conv_t.ap(pattern=[[Hl * STG, D], [1, Hp * STG]], offset=h0 * STG))
    auxt = nl.ndarray((PMAX, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=auxt, src=aux.ap(pattern=[[NA, PMAX], [1, NA]], offset=0))
    fbT = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)  # [j, h, ch]
    nisa.dma_copy(dst=fbT, src=f_bt.ap(pattern=[[Hl * D, D], [1, Hp * D]], offset=h0 * D))
    gbT = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=gbT, src=g_bt.ap(pattern=[[Hl * D, D], [1, Hp * D]], offset=h0 * D))
    wb = nl.ndarray((PMAX, KT * Hp), dtype=bf16, buffer=nl.sbuf)  # [k, (kt, h)]
    nisa.dma_copy(dst=wb, src=w_b_t.ap(pattern=[[KT * Hp, PMAX], [1, KT * Hp]], offset=pid * PMAX * KT * Hp))

    # ================= state reads: each head of a row by its own scalar-offset read into a ring of NSB rows; the
    # first NSB rows here (alternating the SP / ACT queues), row b >= NSB right after row b - NSB's store (SP)
    nsb = min(B, NSB)
    SB = nl.ndarray((D, nsb, Hp, D), dtype=f32, buffer=nl.sbuf)  # [k, slot, h, v]

    def load_state(b, eng):
        for h in range(Hp):
            nisa.dma_copy(dst=SB[:, b % nsb, h, :],
                          src=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D, scalar_offset=offs[b],
                                          indirect_dim=0),
                          dge_mode=hw, engine=eng)

    for b in range(nsb):
        load_state(b, sp if b % 2 == 0 else aq)

    # ================= the new conv state's old taps [conv[1:]]: exact bf16 copies (static writes)
    for (r0, nr), st in zip(halves, stage):
        for r in range(nr):
            nisa.dma_copy(dst=new_conv.ap(pattern=[[C, (NTAP - 1) * NSEG], [1, NQ]],
                                          offset=(r0 + r) * NTAP * C3 + h0 * D),
                          src=st[r * NTAP * NSEG + NSEG:(r + 1) * NTAP * NSEG, :])

    # ================= constants
    ones = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
    nisa.memset(dst=ones, value=1.0)
    eye1 = nl.ndarray((Hp, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eye1, value=1.0)
    eye = nl.ndarray((Hp, Hp), dtype=f32, buffer=nl.sbuf)  # [Hp, Hp] identity (GpSimd affine_select, as mhc_nki)
    nisa.affine_select(dst=eye, pattern=[[-1, Hp]], channel_multiplier=1, on_true_tile=eye1, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    sel = nl.ndarray((Hp, Hp, PMAX), dtype=bf16, buffer=nl.sbuf)  # sel[h', h, :] = (h' == h): the b selectors
    nisa.tensor_copy(dst=sel, src=eye.expand_dim(2).broadcast(2, PMAX), engine=vec)
    Zk = nl.ndarray((D, KG, PMAX), dtype=f32, buffer=nl.sbuf)  # [k, j, 32 h] = k of (row 4 g + j, h); zero elsewhere
    nisa.memset(dst=Zk, value=0.0, engine=pool)
    KR = nl.ndarray((PMAX, 2, KG, D), dtype=f32, buffer=nl.sbuf)  # [32 h, g % 2, j, :] = k of (row 4 g + j, h)
    Z = nl.ndarray((D, NZ, PMAX), dtype=f32, buffer=nl.sbuf)  # [v, b % NZ, 32 h] = u of (b, h); zero elsewhere
    nisa.memset(dst=Z, value=0.0, engine=pool)
    UR = nl.ndarray((PMAX, 2, D), dtype=f32, buffer=nl.sbuf)  # [32 h, b % 2, :] = u of (b, h)
    O = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)  # [v, b, h] = o of (b, h)
    Zkv = Zk.reshape((D, KG, HP_MAX, QUAD))
    Zv = Z.reshape((D, NZ, HP_MAX, QUAD))

    # ================= x^T (bit-exact bf16 TensorE transposes of the staged rows), then the last first tile
    pxT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.psum)
    for kt in range(KT):
        nisa.nc_transpose(dst=pxT[:, kt, :], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)
    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]
    nisa.tensor_copy(dst=xT, src=pxT, engine=vec)
    load_tile(RING_R17 - 1)  # into the staging slot, after the transposes read it

    # ================= the conv windows' state taps channel-major (bit-exact bf16 transposes): F[ch, h, b, (t, s)]
    F = nl.ndarray((D, Hp, B, STG), dtype=bf16, buffer=nl.sbuf)
    for (r0, nr), st in zip(halves, stage):
        pt = nl.ndarray((D, Hp, nr * NTAP * NSEG), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=pt[:, h, :], data=st[:, h * D:(h + 1) * D], engine=tens)
        nisa.tensor_copy(dst=F[:, :, r0:r0 + nr, 0:NTAP * NSEG], src=pt.reshape((D, Hp, nr, NTAP * NSEG)), engine=vec)
    Fv = F.reshape((D, Hp, B, KCONV, NSEG))

    # ================= b = the b rows' projection [Hp, B] (fp32 PSUM over the k-tiles, one bf16 rounding), then
    # beta = sigmoid(b) on every partition (exact bf16 0/1 selector matmuls)
    pbm = nl.ndarray((Hp, B), dtype=f32, buffer=nl.psum)
    for kt in range(KT):
        nisa.nc_matmul(dst=pbm, stationary=wb[:, kt * Hp:(kt + 1) * Hp], moving=xT[:, kt, :])
    b16 = nl.ndarray((Hp, B), dtype=bf16, buffer=nl.sbuf)  # yin's b (bf16)
    nisa.tensor_copy(dst=b16, src=pbm, engine=vec)
    pb = nl.ndarray((PMAX, Hp, B), dtype=f32, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_matmul(dst=pb[:, h, :], stationary=sel[:, h, :], moving=b16)
    BETA = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=BETA, op=nl.sigmoid, data=pb)

    # ================= the in-projection: tile t's 32 matmuls (weight tile stationary, x^T moving, fp32 PSUM in k
    # order), one bf16 rounding into its channel-major destination; the next DMA into the released slot
    fgT = nl.ndarray((D, 2, B), dtype=bf16, buffer=nl.sbuf)  # [j, f_a | g_a, b]
    gpb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    EG = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # exp(g), g = -5 sigmoid(.)
    gbb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    sgt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

    def gate():  # e^g = exp(-5 sigmoid(exp(A_log) (f_b f_a + dt_bias))), channel-major, the fp32 product
        pg = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=pg[:, h, :], stationary=fbT[:, h, :], moving=fgT[:, 0, :])
        nisa.tensor_copy(dst=gpb, src=pg, engine=act)
        gt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gt, data1=gpb, data2=auxt[:, h0:h0 + Hp].expand_dim(2).broadcast(2, B), op=nl.add,
                           engine=vec)
        ga = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ga, data1=gt, data2=auxt[:, Hl + h0:Hl + h0 + Hp].expand_dim(2).broadcast(2, B),
                           op=nl.multiply, engine=pool)
        gs = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=gs, op=nl.sigmoid, data=ga)
        nisa.activation(dst=EG, op=nl.exp, data=gs, scale=LOWER)

    def out_gate():  # sigmoid(g_b g_a), channel-major (the fp32 product)
        pgb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=pgb[:, h, :], stationary=gbT[:, h, :], moving=fgT[:, 1, :])
        nisa.tensor_copy(dst=gbb, src=pgb, engine=act)
        nisa.activation(dst=sgt, op=nl.sigmoid, data=gbb)

    for t, nm in enumerate(names):
        slot = t % RING_R17
        pt = nl.ndarray((PMAX, B), dtype=f32, buffer=nl.psum)
        for kt in range(KT):
            nisa.nc_matmul(dst=pt, stationary=ring[:, slot, kt * D:(kt + 1) * D], moving=xT[:, kt, :])
        if nm == "fa":
            dst = fgT[:, 0, :]
        elif nm == "ga":
            dst = fgT[:, 1, :]
        else:
            dst = F[:, nm[0], :, NTAP * NSEG + nm[1]]  # tap 3 of the conv window (the current q | k | v)
        nisa.tensor_copy(dst=dst, src=pt, engine=vec)  # yin: one bf16 rounding of the fp32 sum
        if t + RING_R17 < NT:
            load_tile(t + RING_R17)
        elif t - (NT - RING_R17) < Hp:
            load_oproj(t - (NT - RING_R17))
        if nm == "fa":
            gate()
        elif nm == "ga":
            out_gate()

    # ================= causal conv (fp32, torch's tap order) + SiLU: Y[ch, h, b, q|k|v]
    WC = wct.reshape((D, Hp, KCONV, NSEG))
    acc = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    tmp = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=WC[:, :, 0, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, 0, :],
                       op=nl.multiply, engine=vec)
    for t in range(1, KCONV):
        nisa.tensor_tensor(dst=tmp, data1=WC[:, :, t, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, t, :],
                           op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp, op=nl.add, engine=vec)
    Y = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=Y, op=nl.silu, data=acc)

    # ================= l2norm of q (x 128^-0.5) and k: replicated sums of squares (fp32 ones-matmul), GpSimd rsqrt
    sq = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=Y[:, :, :, 0:2])
    pss = nl.ndarray((D, Hp * B * 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pss, stationary=ones, moving=sq.reshape((D, Hp * B * 2)))
    pssv = pss.reshape((D, Hp, B, 2))
    sse = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sse[:, :, :, 0], data=pssv[:, :, :, 0], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                       operand1=QSCALE_INV2, engine=vec)
    nisa.tensor_scalar(dst=sse[:, :, :, 1], data=pssv[:, :, :, 1], op0=nl.add, operand0=EPS_L2, engine=vec)
    rn = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    QK = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)  # [ch, h, b, q | k], normalized (q scaled)
    nisa.tensor_tensor(dst=QK, data1=Y[:, :, :, 0:2], data2=rn, op=nl.multiply, engine=vec)
    Q, K, V = QK[:, :, :, 0], QK[:, :, :, 1], Y[:, :, :, 2]

    # ================= q.k (replicated sum), the moving columns MV = [m_u, m_o] and the additive terms WV = [beta v,
    # (q.k) beta v] (round 11)
    qkp = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qkp, data1=Q, data2=K, op=nl.multiply, engine=vec)
    pqk = nl.ndarray((D, Hp * B), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pqk, stationary=ones, moving=qkp.reshape((D, Hp * B)))
    pqkv = pqk.reshape((D, Hp, B))
    MV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    WV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    neb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # -beta e^g
    nisa.scalar_tensor_tensor(dst=neb, data=EG, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=BETA)
    nisa.tensor_tensor(dst=MV[:, :, :, 0], data1=K, data2=neb, op=nl.multiply, engine=vec)  # m_u = -beta k e^g
    qe = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qe, data1=Q, data2=EG, op=nl.multiply, engine=vec)
    qbk = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qbk, data1=pqkv, data2=MV[:, :, :, 0], op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=MV[:, :, :, 1], data1=qe, data2=qbk, op=nl.add, engine=vec)  # m_o = q e^g - (q.k) beta k e^g
    nisa.tensor_tensor(dst=WV[:, :, :, 0], data1=BETA, data2=V, op=nl.multiply, engine=vec)  # beta v
    nisa.tensor_tensor(dst=WV[:, :, :, 1], data1=pqkv, data2=WV[:, :, :, 0], op=nl.multiply, engine=vec)

    # ================= new conv tap 3 and yin's b | f_a | g_a, token-major (bit-exact bf16 transposes; static writes)
    yr = nl.ndarray((B, NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
    for s in range(NSEG):
        py = nl.ndarray((B, NQ), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=py[:, h * D:(h + 1) * D], data=F[:, h, :, NTAP * NSEG + s], engine=tens)
        nisa.tensor_copy(dst=yr[:, s, :], src=py, engine=vec)
    nisa.dma_copy(dst=new_conv.ap(pattern=[[NTAP * C3, B], [C, NSEG], [1, NQ]], offset=(NTAP - 1) * C3 + h0 * D),
                  src=yr)
    pbt = nl.ndarray((B, Hp), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=pbt, data=b16, engine=tens)
    bT = nl.ndarray((B, Hp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bT, src=pbt, engine=vec)
    nisa.dma_copy(dst=yinx.ap(pattern=[[WB, B], [1, Hp]], offset=h0), src=bT)
    for s in range(2):  # f_a / g_a (both programs hold both): program p writes f_a (p = 0) or g_a (p = 1)
        if s % nprog != pid:
            continue
        pf = nl.ndarray((B, D), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pf, data=fgT[:, s, :], engine=tens)
        fgr = nl.ndarray((B, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fgr, src=pf, engine=vec)
        nisa.dma_copy(dst=yinx.ap(pattern=[[WB, B], [1, D]], offset=Hl + s * D), src=fgr)

    # ================= the recurrence, software-pipelined over rows (round 11's per-row steps; fresh PSUM tiles per
    # row: the compiler infers each tile's first-write / accumulate flags, NOTES.md round 8)
    def k_group(g):  # k of rows 4 g .. 4 g + 3 on partitions 32 h (fp32 transposes, exact) -> KR[:, g % 2]
        b0 = g * KG
        nb = min(KG, B - b0)
        nisa.tensor_copy(dst=Zkv[:, 0:nb, 0:Hp, 0], src=K[:, :, b0:b0 + nb].permute((0, 2, 1)), engine=vec)
        pk = nl.ndarray((PMAX, KG, D), dtype=f32, buffer=nl.psum)
        for j in range(nb):
            nisa.nc_transpose(dst=pk[:, j, :], data=Zk[:, j, :], engine=tens)
        nisa.tensor_copy(dst=KR[:, g % 2, 0:nb, :], src=pk[:, 0:nb, :], engine=act)

    def mm1_uo(b):
        # [m_u, m_o]^T S for every head (S stationary, two moving columns), then u = beta v - beta kS into Z (column
        # 32 h) and o = (q.k) beta v + qS - (q.k) beta kS into O
        kq = nl.ndarray((D, Hp, 2), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=kq[:, h, :], stationary=SB[:, b % nsb, h, :], moving=MV[:, h, b, :])
        nisa.tensor_tensor(dst=Zv[:, b % NZ, 0:Hp, 0], data1=kq[:, :, 0], data2=WV[:, :, b, 0], op=nl.add,
                           engine=vec)
        nisa.tensor_tensor(dst=O[:, b, :], data1=kq[:, :, 1], data2=WV[:, :, b, 1], op=nl.add, engine=vec)

    def u_rows(b):  # u of head h on partition 32 h (fp32 transpose, exact) -> UR[:, b % 2]
        pu = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pu, data=Z[:, b % NZ, :], engine=tens)
        nisa.tensor_copy(dst=UR[:, b % 2, :], src=pu, engine=act)

    def update(b):  # S <- e^g o S + k u^T in place (outer product: K = 1 fp32 matmul at partition 32 h), store
        pd = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.psum)
        g2, j = (b // KG) % 2, b % KG
        for h in range(Hp):
            p = QUAD * h
            nisa.nc_matmul(dst=pd[:, h, :], stationary=KR[p:p + 1, g2, j, :], moving=UR[p:p + 1, b % 2, :])
        s_ = b % nsb
        for h in range(Hp):
            nisa.scalar_tensor_tensor(dst=SB[:, s_, h, :], data=SB[:, s_, h, :], op0=nl.multiply,
                                      operand0=EG[:, h, b:b + 1], op1=nl.add, operand1=pd[:, h, :])
        nisa.dma_copy(dst=new_ssm.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=(b * Hl + h0) * D * D),
                      src=SB[:, s_, :, :])
        if b + nsb < B:
            load_state(b + nsb, sp)  # the next row of this slot, after the store read it

    zb = nl.ndarray((D, B, Hp), dtype=bf16, buffer=nl.sbuf)  # z, channel-major [ch, b, h]

    def rmsnorm_z():  # gated RMSNorm (fp32) over every row's o -> z bf16
        osq = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=O)
        pms = nl.ndarray((D, B * Hp), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pms, stationary=ones, moving=osq.reshape((D, B * Hp)))
        mse = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse.reshape((D, B * Hp)), data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add,
                           operand1=EPS_NORM, engine=vec)
        rs = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        z1 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z1, data1=O, data2=rs, op=nl.multiply, engine=vec)
        z2 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z2, data=z1, op0=nl.multiply, operand0=auxt[:, 2 * Hl:2 * Hl + 1], engine=vec)
        nisa.tensor_tensor(dst=zb, data1=z2, data2=sgt.permute((0, 2, 1)), op=nl.multiply, engine=vec)

    k_group(0)
    for i in range(-2, B):  # step i: mm1 + u / o of row i + 2, u rows of row i + 1, update + store of row i
        g = (i + 3) // KG
        if i >= 1 and (i + 3) % KG == 0 and g * KG < B:
            k_group(g)  # after row 4 g - 5's update (its KR slot), before row 4 g's
        if i + 2 < B:
            mm1_uo(i + 2)
        if i + 2 == B - 1:
            rmsnorm_z()  # every row's o is in O: the norm runs under the last rows' updates (round 11: after them)
        if 0 <= i + 1 < B:
            u_rows(i + 1)
        if i >= 0:
            update(i)


    # ================= o_proj: z^T [B, ch] x o_proj^T [ch, 512 out] per head, fp32 PSUM over the heads (head
    # order) -> program p's fp32 partial, stored per 512-column chunk
    PS = nl.ndarray((B, 2, OCH), dtype=f32, buffer=nl.sbuf)
    for c in range(HID // OCH):
        po = nl.ndarray((B, OCH), dtype=f32, buffer=nl.psum)
        for i in range(Hp):
            nisa.nc_matmul(dst=po, stationary=zb[:, :, i], moving=ring[:, oslot[i], c * OCH:(c + 1) * OCH])
        nisa.tensor_copy(dst=PS[:, c % 2, :], src=po, engine=vec if c % 2 == 0 else act)
        nisa.dma_copy(dst=part.ap(pattern=[[HID, B], [1, OCH]], offset=pid * B * HID + c * OCH), src=PS[:, c % 2, :])
    return part, new_conv, new_ssm, yinx
