"""Prefill routed-expert kernel over FP8 block-scaled experts (round 15's kernel with a sliced 32 KiB panel, round 16;
round 18: the row loops' data movement restructured from an on-device profile; `moe.routed_fp8_prefill`; see moe.md
"Prefill FP8 grouped-GEMM kernel (rounds 15-16)" and "Round 18: on-device profile and the row-loop restructure").

Round 18 (on-device NTFF of round 16's kernel at M 16384, layer 3, critical rank: 8.94 ms, TensorE active ~43% of the
span): a row-loop iteration ends with an engine barrier and a DMA drain, and round 16's iterations were bound by a DMA
latency chain, not by TensorE. A gate|up iteration (20.6 us, matmuls done at 8.9 us) first read both tiles' row ids
(HWDGE), then issued the next tile's 1 MiB rows gather behind the routing-weight gather; the rows landed ~4 us after the
matmuls ended and the next tile's transposes, their PSUM evacuation and the h scatter followed. A down iteration (17 us)
ended with the read-modify-write's scatter of the tile's output rows. This kernel keeps every instruction that computes
a value (same operands, same order of accumulation, same engines) and changes only data movement:
    - the row ids are carried one tile ahead (the weight phase reads the slot's first two tiles' ids; each row
      iteration copies next -> current and reads the tile after next), so the next tile's rows gather is the
      iteration's first DMA and lands under the matmuls (gate|up and down);
    - the down phase's write-back of a tile's output rows (old + y, now written to `olds`) is deferred to the next
      iteration, where it overlaps the matmuls (an expert's tiles partition its rows, so it never meets that
      iteration's gather), and the slice's last tile is written back by one static scatter after its row loop
      (`idd_old` -1 before the loop: an inactive slot writes nothing).

`moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips)` is one EP rank's FFN partial at prefill sizes:
the shared-expert partial `sh` plus, for every routed (row, local expert), the expert's clamped SwiGLU MLP of the row
scaled by its routing weight. Each ACTIVE local expert's FP8 bytes stream from HBM once per call and every 128x128
block is dequantized once on chip (no BF16 copy of any expert in HBM); every 128-row tile of the expert's routed rows
runs through the dequantized weights (grouped GEMM: the weights are the 512-wide moving operand, the tile's rows the
stationary). Plain function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

Round 16 (SBUF budget): round 15 dequantized a program's whole gate|up half into one resident BF16 panel [128, 32 kb,
2, 1024] (128 KiB per partition; 176 KiB of buffers in all), which compiled standalone but not inside a production
region ([NCC_IGCA040] SBUF allocate at M 4096, a spill across loop bodies [NCC_INLA001] at M 16384). This kernel keeps
round 15's mapping, per-element arithmetic, DMA forms and LNC2 split and dequantizes each active expert's FP8 bytes once
into a panel of PANEL_KIB (32 KiB) per partition: gate|up in I-slices (SLICE_GU gate + SLICE_GU up columns of the
program's I-half; 4 slices at I 2048) and down in H-slices (SLICE_DN columns of the program's H-half; 2 slices at
H 4096), and runs every routed 128-row tile of the slot through each slice. The slices partition the expert's bytes
(each byte read once per call) and change only the loop order: every h element is still one PSUM accumulation group
over all of H (kb ascending), every y element one group over all of I (ib ascending), out = sh then the slots in slot
order, so the output equals round 15's element for element. Resident SBUF (`sbuf_plan`): ~72 KiB per partition at the
production shapes (round 18: ~76 KiB with the 4 KiB write-back tile `olds`), independent of M (SBUF_BUDGET 96 KiB is
the hard cap the tests check).

Inputs (HBM):
    x       [M, H] bf16          the gathered MoE input rows (any M >= 1; the engine routes 1024 < M <= 16384 here)
    sh      [M, H] fp32          the shared-expert partial of this rank (`moe.shared_partial`): out starts from it
    aff     [M*E_L, 1] fp32      routing weight (incl. x2.5) of row t for local slot e at t*E_L + e (0 = unselected)
    w_gu    [E_L, H*2I] fp8      local experts' gate|up, input-major [H, 2I] per row (cols 0..I-1 gate^T, I.. up^T): the
                                 shard tensor `w_gu` [E_L, H, 2I] viewed 2-D (no copy)
    w_gu_s  [E_L, KB*2*IB] fp32  its 128x128 block scales [kb, gate|up col block] (`w_gu_s` [E_L, 32, 32] viewed 2-D)
    w_dn    [E_L, I*H] fp8       down^T [I, H] per row (`w_dn` viewed 2-D)
    w_dn_s  [E_L, IB*NBH] fp32   its block scales [ib, h block] (`w_dn_s` [E_L, 16, 32] viewed 2-D)
    tok     [NTr, 128] int32     the expert-contiguous 128-row tiles (`moe.prefill_tiles`): expert e's routed rows in
                                 ascending order fill tiles [first_e, first_e + nt_e), -1 pads; tile first_e + nt_e is
                                 its all -1 sentinel (the row loop's last prefetch reads it); every later row is -1
    trips   [3*E_L, 1] int32     per slot e: active_e (0 / 1), nt_e = ceil(rows_e / 128), first_e
Outputs (shared HBM): out [M, H] fp32 = sh + the routed sum (this rank's FFN partial: the caller reduce-scatters it);
h0, h1, h2 [M, I] bf16 = the h exchange scratch planes (returned only so that they are kernel outputs; never read by the
caller). The planes are separate tensors, not one [3M, I] tensor with a static plane offset: a -1 pad id must address
memory outside the tensor (row -1 of a plane at a static offset is the previous plane's last row, a valid address that
`oob_mode.skip` would not skip; NOTES.md round 15).

Work split (LNC2, no cross-program sum): for every active expert, program p computes gate|up for the intermediate half
[p*I/2, (p+1)*I/2) of all the expert's rows, slice by slice, and writes h (bf16) to the scratch rows of those rows
(plane e % 3, columns p*I/2 + k*SLICE_GU of slice k); one `core_barrier` per expert slot; then program p computes the
down projection over the full I for the hidden half [p*H/2, (p+1)*H/2), slice by slice, and read-modify-writes those
output columns of the rows (disjoint per program). Every weight byte of an active expert is read once per call (12.58 MB
per program at H 4096, I 2048); inactive experts read none.

Numerics (the compiled torch routed-expert math, `moe._expert_mlp_rows` with `dequant_blk(.., bf16)` weights; round 15's
instructions, unchanged):
    W      = bf16(fp8 x s) for every element (fp8 -> fp32 exact, one fp32 multiply by the block scale, one rounding:
             bitwise `moe.dequant_blk(w, s, bf16)`), once per call per active expert;
    gu     = x_rows @ W_gu, bf16 operands, fp32 PSUM accumulation over all of H (kb ascending; gate and up of an
             I-slice side by side in one 2 KiB PSUM bank);
    h      = bf16(silu(min(gate, 10)) * clamp(up, -10, 10) * aff), all fp32, ONE rounding (aff a per-partition column:
             the rows sit on partitions);
    y      = h @ W_dn, fp32 PSUM over all of I (ib ascending);
    out    = sh, then out[row] += y_e[row] in fp32 for the local experts in slot order (each program its own columns:
             the accumulation order is fixed, so the output is bitwise deterministic).
Bit-accurate bf16 TensorE transposes give the rows' x^T and h^T stationaries.

Loops (single-level `nl.fori_loop`s with `register_load`ed trip counts, sequential, never nested; two trip registers
reused by every loop), per slot s (static):
    for k < I/2 / SLICE_GU (4):
      GUw(s,k)  trip active_s: load tile first_s's rows (gather issued first), the slice's block scales (partition 0,
                nkilib's `nc_stream_shuffle` broadcast), stream the slice's FP8 bytes (static DMAs of GU_KB_DMA block
                rows of gate and up each, through a RING-slot staging ring) and dequantize each block once into the
                panel [128 h, KB, gate SLICE_GU | up SLICE_GU] (VectorE: one `tensor_tensor` per ring slot with a
                stride-0 broadcast of the block scales; ScalarE: one `activation` copy x scale per block), then the
                tile's 32 transposes -> x^T;
      GU(s,k)   trip nt_s: one 128-row tile per iteration (below);
    core_barrier(h plane s % 3)   (static: both programs, every slot)
    for k < H/2 / SLICE_DN (2):
      DNw(s-1,k) trip active: load tile first_{s-1}'s h rows (plane (s-1) % 3), the slice's block scales, stream the
                slice's down bytes (DN_IB_DMA block rows per DMA) and dequantize them into the panel [128 i, IB,
                SLICE_DN] (the same panel memory: GU(s, *) is done), then the tile's 16 transposes -> h^T;
      DN(s-1,k) trip nt: one tile per iteration (below).
  The init copy out <- sh (static DMAs, this program's columns) is issued first; its `core_barrier(out)` sits right
  before DNw(0, 0), the first read-modify-write.
  The down phase of slot s-1 runs after the gate|up phase of slot s, so its in-loop prefetch never reads a plane that
  is still being written, and three scratch planes make one barrier per slot sufficient: program p writes plane s % 3
  (GU(s, *)) only after the barrier of slot s-1, which the other program reaches only after its DN(s-3, *).
  GU(s,k) iteration (tile j; ids of tiles j / j+1 carried in, cgn = tile j+2): gather tile j+1's rows (SWDGE, pads /
  the sentinel skipped) first; gather tile j's routing weights for slot s (address row*E_L + s); ids j <- j+1, read
  tile j+2's ids (HWDGE scalar-offset read), cgn + 1 (clamped to tok's last row); 32 matmuls (x^T stationary, the
  panel's 2*SLICE_GU-wide gate|up row of kb moving) into one PSUM bank; SwiGLU x routing weight; scatter the slice's h
  columns to the scratch rows; tile j+1's 32 transposes (after every matmul read x^T).
  DN(s,k) iteration: write back tile j-1 (olds -> its output rows; -1 ids in the first iteration); gather tile j's old
  output rows (the slice's columns of this program) and tile j+1's h rows; ids j-1 <- j <- j+1, read tile j+2's ids;
  down matmuls in 512-wide chunks, olds = old + y (VectorE, fp32); tile j+1's 16 transposes. After the loop: write back
  the slice's last tile.
  Iterations do not overlap (each ends with an engine barrier and a DMA drain), so the next tile's rows and transposes
  are prefetched inside the iteration and its ids one iteration earlier; the expert's last iteration prefetches its
  sentinel tile (nothing is gathered; its stale transposes are never used: the next weight phase loads the slot's first
  tiles again).
  Two rules of neuronx-cc's coloring allocator (NOTES.md round 16): every tile a row loop reads but only a weight loop
  (0 or 1 trips) writes (the panel, x^T, h^T) gets one full memset before the loops, so its live range starts at the
  kernel and not at the start of the enclosing region (the KDA prefill layer region failed [NCC_IGCA040] without it);
  and the loop-carried x^T is written last in its body (an offset tile written after it was placed on its bytes:
  BIRSim [NCC_ISIM019]).

Plan 16 (open run; `moe_fp8_prefill_ipy` / `_ipye` / `_ipz`, flags `dbuf` / `xkeep` on top of plan 4's `_ipx`):
  - dbuf: two 32 KiB panels (~108 KiB of resident SBUF; cap SBUF_BUDGET_DBUF). The phases (gate|up slices, down slices)
    keep `_ipx`'s order and phase i uses panel i % 2. Each phase's first row tile is peeled out of its `fori_loop` (the
    row body traced once more as static code; the loop then runs max(nt - 1, 0) iterations, a trip tile computed in
    the kernel), and the next phase's weight stream + dequant (scales, FP8 DMAs, VectorE / ScalarE dequant into the
    other panel) is issued in the same static block, so the compiler interleaves it with the peeled tile's matmuls
    instead of running it between two loops (a row loop's iterations end with an engine barrier and a DMA drain, so
    work placed before a loop cannot overlap it). An inactive slot's peeled tile runs on its sentinel (every id -1:
    the gathers and scatters skip it).
  - xkeep: gate|up slice 0 stores each tile's x^T (its 32 bit-accurate transposes, unchanged) to the HBM scratch `xs`
    (per program, one row per tile index in the slot, HWDGE scalar-offset write from xT); slices 1.. load it back by
    one contiguous HWDGE scalar-offset read per tile (the first tile's in the static block, the next tile's as the
    row iteration's prefetch, copied rows -> xT at its end), instead of a 1 MiB SWDGE rows gather + 32 transposes + 4
    PSUM evacuations per tile and slice. The matmuls read the same x^T bytes, so the output is bitwise `_ipx`'s.

DMA forms (device-proven only, round 15's): static DMAs (default form) for the weights, scales, trip counts and the
init copy; HWDGE `dma_copy` reads of `tok` with an SBUF [1, 1] int32 `scalar_offset` counter (memset / static load,
advanced by `tensor_scalar` +1 after its reads), `indirect_dim=0` and a two-level pattern [[1, 128], [1, 1]] inside
one row (round 6 / nkilib); nkilib's vector-offset gathers / scatters (SWDGE, `oob_mode.skip` for the -1 pads) of x rows,
routing weights (nkilib's `calculate_expert_affinities` address form), scratch rows and output rows, each from a
[128, 1] int32 offset tile written by `tensor_copy`; their static offsets are column offsets inside a row (never a row
offset: a -1 pad must address memory before the tensor). No stride-0 partition pattern (the scales reach every partition
by nkilib's `nc_stream_shuffle` broadcast), no compute instruction at a runtime offset, every buffer a loop writes
allocated before the loops, PSUM tiles allocated inside each loop body.
"""

import math

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions; also the FP8 scale block edge and the row-tile height
PSUM_FMAX = 512  # fp32 elements of one 2 KB PSUM bank per partition: the moving-operand chunk width
NSCR = 3  # h scratch planes (slot s uses plane s % 3): one core barrier per slot (module docstring)
TG = 8  # bf16 transposes per PSUM tile (8 x [128, 128] bf16 = one 2 KB bank)
LIMIT = 10.0  # clamped SwiGLU: gate <= 10, up in [-10, 10]
ICH = 2048  # rows per init DMA (out <- sh)
SLICE_GU = 256  # gate (and up) columns of one gate|up I-slice: the panel row of kb is [gate 256 | up 256] (one bank)
SLICE_DN = 1024  # columns of one down H-slice: the panel [128 i, IB, 1024]
GU_KB_DMA = 4  # gate|up block rows per weight DMA (one ring slot: 4 x (256 + 256) FP8 bytes per partition)
DN_IB_DMA = 2  # down block rows per weight DMA (one ring slot: 2 x 1024 FP8 bytes per partition)
RING = 4  # FP8 staging slots
GU_R = 2  # plan 19: kb rows per [128 x 4 KiB] gate|up tile of w_gu (`moe.GU_TILE_ROWS`)
PANEL_KIB = 32  # the BF16 weight panel per partition at the production shapes (H 4096, I 2048)
# i15-gpu plan 1 (pc "wa", `moe_pc`): row scale s = max(amax x fl32(1 / 240), 2^-100) (240: the Trainium e4m3 maximum)
INV_RANGE = 1.0 / 240.0
S_FLOOR = 2.0 ** -100
SBUF_BUDGET = 96 * 1024  # bytes per partition: the hard cap on the kernel's resident SBUF (round 16 handoff)
# plan 16 (`dbuf`: a second 32 KiB panel): the cap of the double-buffered kernels (~108 KiB at the production shapes;
# trn2 has 192 KiB per partition; the production FFN / self-test / layer regions compile with it: ops/moe.md "plan 16")
SBUF_BUDGET_DBUF = 150 * 1024

# dequant work split per weight unit (one ring slot): the VectorE takes one tensor_tensor per unit (all its blocks,
# stride-0 scale broadcast), the ScalarE one activation per block; units go to the engine with the smaller modeled
# finish time (ns: per-instruction overhead + per-element cost per partition). VectorE: neuronx-cc's perf-sim gives
# 690 ns per 1024-element unit (2 elements / cycle at 0.96 GHz + overhead); ScalarE: 1 element / cycle at 1.2 GHz +
# ~100 cycles per instruction (Trainium2 arch / NKI perf guide; the perf-sim models ~384 ns per 128-element block,
# pessimistic like its GpSimd model). Round 16: 16-block units, 6 of every 8 on VectorE.
V_FIXED, V_ELEM = 90.0, 0.6
S_FIXED, S_ELEM = 85.0, 0.84


def dequant_plan(n_units: int, blocks: int) -> list:
    """Engine of every dequant unit ("v" / "s"): greedy on the modeled finish times (a static schedule)."""
    tv = ts = 0.0
    plan = []
    for _ in range(n_units):
        cv = tv + V_FIXED + V_ELEM * blocks * PMAX
        cs = ts + blocks * (S_FIXED + S_ELEM * PMAX)
        if cv <= cs:
            plan.append("v")
            tv = cv
        else:
            plan.append("s")
            ts = cs
    return plan


def shapes(H: int, I: int) -> dict:
    """The kernel's static tiling for hidden H and expert intermediate I (independent of M and of the routing)."""
    KB, IB = H // PMAX, I // PMAX
    Ih, Hh = I // 2, H // 2
    SG, SD = min(SLICE_GU, Ih), min(SLICE_DN, Hh)
    KBD, IBD = math.gcd(KB, GU_KB_DMA), math.gcd(IB, DN_IB_DMA)
    GW, DW = 2 * SG, min(PSUM_FMAX, SD)
    return dict(KB=KB, IB=IB, NBH=H // PMAX, Ih=Ih, Hh=Hh, IBh=Ih // PMAX, NBh=Hh // PMAX, SG=SG, SD=SD,
                SGB=SG // PMAX, SDB=SD // PMAX, NKG=Ih // SG, NKD=Hh // SD, KBD=KBD, IBD=IBD, GW=GW, DW=DW,
                NCD=SD // DW, RW=max(KBD * GW, IBD * SD), PL=max(KB * GW, (I // PMAX) * SD),
                NSC=max(KB * 2 * (SG // PMAX), IB * (SD // PMAX)))


def pc_shapes(H: int, I: int) -> dict:
    """i15-gpu plan 1 (pc): CW fp32 channel scales per scale tile (the wider of a gate|up and a down slice), NHB h^T
    scratch blocks per row (pc "wa": per gate|up slice (program p, slice k) its SGB h^T blocks + 1 row-amax block, at
    block (p NKG + k)(SGB + 1)), TGQ fp8 transposes per PSUM tile (16 x [128, 128] fp8 = one 2 KiB bank)."""
    s = shapes(H, I)
    return dict(CW=max(s["GW"], s["SD"]), NHB=2 * s["NKG"] * (s["SGB"] + 1), TGQ=2 * TG)


def sbuf_plan(H: int, I: int, EL: int = 9, defer_h: bool = False, dbuf: bool = False, xkeep: bool = False,
              pair: bool = False, ring: int = RING, hkeep: bool = False, pc=None) -> dict:
    """Bytes per partition of every SBUF buffer the kernel allocates (all before its loops; none depends on M):
    {name: bytes}. The tests check the sum against SBUF_BUDGET and against the allocations a traced call makes.
    defer_h (plan 4's `moe_fp8_prefill_ipd` / `_ipx`): + the previous gate|up tile's row ids `idh_old`.
    dbuf (plan 16's `moe_fp8_prefill_ipy`): + the second panel `panel1` and one [1, 1] int32 trip tile per slot
    (max(nt_e - 1, 0): the row loop after the peeled first tile). xkeep (`_ipz`): + the x^T scratch counter `cx`.
    pair (`_ipp`): + the second x^T / h^T buffers and two [1, 1] trip tiles per slot (pairs, odd tile); "pad"
    (`_ipq`): one trip tile per slot. ring (plan 6 of i15, `_ipr` / `_ipr12`): FP8 staging slots (default RING).
    hkeep (i15 plan 35, `_iprh` / `_iprbh`): no h rows tile `hrows`, no h scatter offsets `vh` / `idh_old`; + the h^T
    staging tile `hst` [128, SG / 128, 128] bf16 and the h^T scratch counters `ch` / `cdh`."""
    s = shapes(H, I)
    b16, f32, f8, i32 = 2, 4, 1, 4
    plan = dict(panel=s["PL"] * b16, ring=ring * s["RW"] * f8, sc=s["NSC"] * f32, srow=s["NSC"] * f32,
                rows=H * b16, xT=s["KB"] * PMAX * b16, sg=s["SG"] * f32, su=s["SG"] * f32, hb=s["SG"] * b16,
                hrows=I * b16, hT=s["IB"] * PMAX * b16, old=s["SD"] * f32, olds=s["SD"] * f32)
    for n in ("aw",):
        plan[n] = f32
    for n in ("ids_cur", "ids_nx", "addr", "vx", "va", "vh", "idd_cur", "idd_nx", "idd_old", "vo", "vg", "vn", "cg",
              "cgn", "cd", "cdn"):
        plan[n] = i32
    if defer_h:
        plan["idh_old"] = i32
    plan["trips"] = 2 * EL * i32  # active_e and nt_e per slot, one [1, 1] tile each
    if dbuf:
        plan["panel1"] = s["PL"] * b16
        plan["trips"] += EL * i32  # max(nt_e - 1, 0) per slot
    if xkeep:
        plan["cx"] = i32
    if pair:
        plan["xTb"] = s["KB"] * PMAX * b16
        plan["hTb"] = s["IB"] * PMAX * b16
        plan["trips"] += (1 if pair == "pad" else 2) * EL * i32
    if hkeep:
        for n in ("hrows", "vh", "idh_old"):
            plan.pop(n, None)
        plan["hst"] = s["SGB"] * PMAX * b16
        plan["ch"] = plan["cdh"] = i32
    if pc:  # i15-gpu plan 1: FP8 panels (no ring, no dequant), per-panel channel scales, the scale terms
        q = pc_shapes(H, I)
        plan.pop("ring")
        plan["panel"] = s["PL"] * f8
        if dbuf:
            plan["panel1"] = s["PL"] * f8
        plan.pop("sc")
        plan["cs0"] = plan["cs1"] = q["CW"] * f32
        plan["srow"] = q["CW"] * f32
        plan.pop("sg")
        plan.pop("su")
        plan["sgu"] = s["GW"] * f32  # the scaled gate|up evacuation
        plan["sg"] = plan["su"] = s["SG"] * f32
        plan["ytmp"] = s["DW"] * f32  # the scaled down evacuation
        if pc == "wa":
            plan["xT"] = s["KB"] * PMAX * f8
            if pair:
                plan["xTb"] = s["KB"] * PMAX * f8
            plan["rowsq"] = H * f8  # the next tile's quantized rows
            plan["rabs"] = H * b16  # |rows| (the amax operand)
            plan["rowsb"] = H * b16  # gate|up slice 0: the rows two tiles ahead
            plan["ids_n2"] = i32
            plan["xam"] = plan["xinv"] = plan["sxa"] = plan["sxb"] = f32  # amax, 1/s, the scales of xT / xTb
            plan["habs"] = s["SG"] * b16
            plan["pam"] = f32
            plan["ones"] = plan["pab"] = PMAX * b16
            plan["onesf"] = PMAX * f32
            plan["cq"] = i32
            plan["hst"] = (s["SGB"] + 1) * PMAX * b16
            plan["hT"] = q["NHB"] * PMAX * b16
            if pair:
                plan["hTb"] = q["NHB"] * PMAX * b16
            for j in "ab":  # per h^T buffer: its quantized h^T, the row-amax / scale / 1/scale rows, the scale column
                plan["hq" + j] = s["IB"] * PMAX * f8
                plan["amr" + j] = plan["invT" + j] = PMAX * f32
                plan["scol" + j] = plan["sT" + j] = f32
    return plan


def sbuf_budget(dbuf: bool = False) -> int:
    """The cap on `sbuf_plan`'s sum for a kernel variant (bytes per partition)."""
    return SBUF_BUDGET_DBUF if dbuf else SBUF_BUDGET


def moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=False, static_weights=False,
                    defer_h=False, split_wdma=False, dbuf=False, xkeep=False, pair=False, peel2=False, ring=RING,
                    lookahead=False, hkeep=False, pc=None):
    """The kernel (module docstring). `in_place` (open run, plan 4: `moe_fp8_prefill_ip`): accumulate onto `sh` itself
    and return it as `out` (no `out` tensor, no init copy out <- sh, no `core_barrier(out)`); the caller hands `sh` over
    (it is never read again: `moe.routed_fp8_prefill`). `static_weights` (`moe_fp8_prefill_ipw`): the weight phases run
    as static code (no 0/1-trip loop around them; an inactive slot streams its weights into the panel and its row loops
    run no iteration). `defer_h` (`_ipd`): a gate|up row iteration scatters the PREVIOUS tile's h (its ids carried in
    `idh_old`) right after the next rows gather, under its matmuls, instead of ending with its own scatter; the slice's
    last tile is scattered by one static DMA after the loop (as round 18's down write-back). `split_wdma` (`_ipx`): every
    odd weight DMA of a weight phase goes on the Sync engine's HWDGE queue (the even ones stay on the GpSimd queue).
    `dbuf` ("late" / "early"; plan 16, `_ipy` / `_ipye`; needs static_weights): two panels; each phase's first row tile is peeled out of its row
    loop as static code (the loop runs max(nt - 1, 0) iterations), and the NEXT phase's weight stream + dequant into the
    other panel is issued in the same static block, so it overlaps the peeled tile's matmuls, SwiGLU / adds and
    transposes instead of running between two loops (module docstring "Plan 16").
    `xkeep` (plan 16, `_ipz`; needs dbuf): gate|up slice 0 stores every tile's x^T (bit-accurate TensorE transposes, as
    before) to an HBM scratch `xs` (per program, by the tile's index in its slot) and slices 1..3 load it back by one
    contiguous HWDGE read per tile instead of the rows gather + 32 transposes + their PSUM evacuation (the x^T bytes
    are the same: every matmul operand is unchanged); the loaded tile is copied rows -> xT at the iteration's end.
    `pair` (plan 16, `_ipp`; needs dbuf): the row loops run two tiles per iteration (a second x^T / h^T buffer: the
    first tile's matmuls read xT and its successor's x^T goes to xTb, the second's read xTb and fill xT), so half the
    iterations end with a barrier and a tile's SwiGLU / adds / transposes overlap the next tile's matmuls; an odd
    remaining tile runs in a 0/1-trip loop of the one-tile body; "pad" (`_ipq`): no odd-tile loop, an odd remainder's
    last two-tile iteration runs its second tile on the slot's sentinel tile.
    `peel2` (i15 plan 6, `_ipr`; needs pair="pad"): each phase's static block runs the two-tile body on tiles 0 and 1
    (tile 1 = the slot's sentinel when nt <= 1: the second tile's ids are read at first_e + active_e, so an inactive
    slot reads its own sentinel twice and never the next slot's first tile) and the loop runs
    (max(nt - 2, 0) + 1) >> 1 two-tile iterations, so the next phase's weight stream + dequant overlaps two tiles'
    matmuls instead of one. `ring` (i15 plan 6): FP8 staging slots (default RING 4); with ring != RING the slot of
    weight DMA u of phase i is (i x units + u) % ring (16 = two whole phases: the next phase's 8 weight DMAs never wait
    on a dequant of the current one).
    `lookahead` (i15 plan 6 follow-up, `_ips` / `_ipsq`; needs dbuf and ring >= two phases' weight DMAs): the FP8
    weight DMAs run two phases ahead and the dequant one: phase i's static block issues phase i + 2's DMAs into the
    ring half phase i used (dequantized in block i - 1) and dequantizes phase i + 1 from the other half (its DMAs were
    issued in block i - 1), so a block's stream and dequant no longer chain (the same bytes, scales and dequant
    instructions: bitwise).
    `hkeep` (i15 plan 35, `_iprh` / `_iprbh`; needs xkeep and pair): the h exchange is h^T, not h rows. Every gate|up
    row iteration transposes its tile's h columns (hb, the slice's SG columns: SG / 128 bit-accurate TensorE transposes,
    one PSUM evacuation on ScalarE) into the staging tile `hst` and the NEXT iteration (or the slice's tail) writes it
    by one HWDGE scalar-offset DMA to the h^T scratch plane (one row per tile index in the slot, [128 i, IB, 128 rows]
    in hT's SBUF layout; row 0 takes a slice's first, empty, deferred write; tile t is row t + 1), at the program's
    columns ib = p IB/2 + k SG/128 + j. Each down slice then reads a tile's h^T back with one contiguous HWDGE
    scalar-offset read (straight into hTb / hT, as xkeep's pair path) instead of the h rows gather + IB transposes +
    their evacuations. The h values, the transposes and so every matmul operand are the same bytes, in the same
    order: the output is bitwise the parent's (`_ipr` / `_iprb`).
    `pc` (i15-gpu plan 1, `_iprbq` "wa" / `_iprbw` "w"; needs hkeep, no lookahead): the experts are per-output-channel
    FP8 (`moe_pc.reencode`): w_gu_s / w_dn_s are then the channel scales w_gu_c [E_L, 2I] (natural gate | up column
    order) / w_dn_c [E_L, H] fp32. Each phase's FP8 bytes stream straight into an FP8 panel (no ring, no dequant) and
    the slice's channel scales into the panel's scale tile (`cs`, on every partition); TensorE reads the FP8 panel as
    the moving operand. "w": BF16 x^T / h^T stationaries, every K block of a PSUM tile in one accumulation group,
    evacuated as psum x c. "wa": the rows are e4m3 with one scale per row (`moe_pc` module docstring): gate|up slice 0
    quantizes each gathered tile (amax of |x| per row, s = max(amax / 240, 2^-100), x x 1/s -> e4m3, half VectorE /
    half ScalarE) and builds its x^T by FP8 TensorE transposes; x^T (fp8) and s go to the HBM scratch for slices 1..;
    the gate|up matmuls run in the double-row FP8 mode (K 256 per instruction, KB / 2 per PSUM tile), evacuated as
    (psum x s[row]) x c[col]. Each gate|up slice also writes its rows' partial amax of |h| (a [128, 128] broadcast block,
    transposed with h) beside its h^T blocks; a down tile max-combines the 2 NKG partials (both programs), quantizes its
    h^T by 1/s_h (a row vector on every partition) to e4m3, runs double-row matmuls over I and evacuates
    (psum x s_h[row]) x c[col] before the read-modify-write add.
    Defaults: round 18's kernel, unchanged."""
    M, H = x.shape
    EL = w_gu.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(nprog == 2, f"moe_fp8_prefill runs on the LNC2 grid (two programs), got {nprog}")
    kernel_assert(M >= 1 and H % (2 * PMAX) == 0, f"moe_fp8_prefill needs M >= 1, H % 256 == 0: {M}, {H}")
    kernel_assert(w_gu.shape[1] % H == 0, f"w_gu {tuple(w_gu.shape)} vs H={H}")
    I2 = w_gu.shape[1] // H
    I = I2 // 2
    kernel_assert(I % (2 * PMAX) == 0 and tuple(w_dn.shape) == (EL, I * H),
                  f"w_gu / w_dn must be [E_L, H*2I] / [E_L, I*H] with I % 256 == 0: {tuple(w_gu.shape)} / "
                  f"{tuple(w_dn.shape)}")
    S = shapes(H, I)
    KB, IB, NBH, Ih, Hh, IBh, NBh = S["KB"], S["IB"], S["NBH"], S["Ih"], S["Hh"], S["IBh"], S["NBh"]
    SG, SD, SGB, SDB, NKG, NKD = S["SG"], S["SD"], S["SGB"], S["SDB"], S["NKG"], S["NKD"]
    KBD, IBD, GW, DW, NCD, RW, PL, NSC = S["KBD"], S["IBD"], S["GW"], S["DW"], S["NCD"], S["RW"], S["PL"], S["NSC"]
    kernel_assert(Ih % SG == 0 and SG % PMAX == 0 and GW <= PSUM_FMAX and Hh % SD == 0 and SD % PMAX == 0
                  and SD % DW == 0, f"slices: I/2={Ih} % {SG}, H/2={Hh} % {SD}")
    if pc:  # i15-gpu plan 1: per-output-channel scales
        kernel_assert(pc in ("w", "wa") and hkeep and not lookahead, "pc ('w' / 'wa') needs hkeep, no lookahead")
        kernel_assert(tuple(w_gu_s.shape) == (EL, I2) and tuple(w_dn_s.shape) == (EL, H),
                      f"channel scales must be [E_L, {I2}] / [E_L, {H}], got {tuple(w_gu_s.shape)} / "
                      f"{tuple(w_dn_s.shape)}")
        kernel_assert(KB % 2 == 0 and IB % 2 == 0, "the double-row FP8 matmuls need KB, IB even")
    else:
        kernel_assert(tuple(w_gu_s.shape) == (EL, KB * 2 * IB) and tuple(w_dn_s.shape) == (EL, IB * NBH),
                      f"scales must be [E_L, {KB * 2 * IB}] / [E_L, {IB * NBH}], got {tuple(w_gu_s.shape)} / "
                      f"{tuple(w_dn_s.shape)}")
    kernel_assert(tuple(sh.shape) == (M, H) and tuple(aff.shape) == (M * EL, 1),
                  f"sh [M, H] / aff [M*E_L, 1]: {tuple(sh.shape)} / {tuple(aff.shape)}")
    kernel_assert(tok.shape[1] == PMAX and tok.shape[0] >= EL + 1 and tuple(trips.shape) == (3 * EL, 1),
                  f"tok [NTr, 128] / trips [3*E_L, 1]: {tuple(tok.shape)} / {tuple(trips.shape)}")
    kernel_assert(not dbuf or static_weights, "dbuf needs static_weights")
    kernel_assert(not xkeep or dbuf, "xkeep needs dbuf")
    kernel_assert(not pair or dbuf, "pair needs dbuf")
    kernel_assert(not peel2 or pair == "pad", "peel2 needs pair='pad'")
    kernel_assert(not hkeep or (xkeep and pair), "hkeep needs xkeep and pair")
    kernel_assert(not lookahead or (dbuf and ring >= 2 * max(shapes(H, I)["KB"] // shapes(H, I)["KBD"],
                                                            shapes(H, I)["IB"] // shapes(H, I)["IBD"])),
                  "lookahead needs dbuf and a ring of two phases' weight DMAs")
    kernel_assert(sum(sbuf_plan(H, I, EL, defer_h, dbuf, xkeep, pair, ring, hkeep, pc).values()) <= sbuf_budget(dbuf),
                  f"SBUF plan over {sbuf_budget(dbuf)} B per partition")
    NTr = tok.shape[0]
    kernel_assert(KBD % GU_R == 0 and I2 == 4 * Ih, f"the gate|up tiles need KBD % {GU_R} == 0: KBD={KBD}")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # Trainium e4m3 bytes (`common.to_trn_e4m3`, |w| <= 224)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    bf16 = x.dtype
    f32, i32 = nl.float32, nl.int32
    V, Sc, T = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    skip = nisa.oob_mode.skip

    kernel_assert(sh.dtype == f32 or (in_place and sh.dtype == bf16),
                  f"sh must be fp32 (or bf16 in place: i15 plan 30's `_iprb`), got {sh.dtype}")
    if in_place:
        out = sh  # plan 4: the routed sum accumulates onto the shared partial itself (returned as the output)
    else:
        out = nl.ndarray((M, H), dtype=f32, buffer=nl.shared_hbm)
    od = out.dtype  # i15 plan 30: the read-modify-write tiles in out's dtype (bf16: fp32 PSUM added, one rounding)
    # plan 16 (xkeep): x^T of the slot's tiles by their index in the slot (a slot has <= ceil(M / 128) tiles, + its
    # sentinel's index, which the last row iteration prefetches): program p's rows [p NX, (p + 1) NX), one tile per row
    # [128 partitions x (KB x 128)] in xT's SBUF layout
    NX = -(-M // PMAX) + 1
    wa = pc == "wa"
    Q = pc_shapes(H, I)
    CW, NHB, TGQ = Q["CW"], Q["NHB"], Q["TGQ"]
    RL = NHB * PMAX if wa else I  # h^T scratch elements per partition of one row (pc "wa": + the amax blocks)
    if hkeep:  # i15 plan 35: h^T planes, row t + 1 = tile t of the slot [128 i x (IB x 128 rows)]; row 0 a dump
        hs = [nl.ndarray((NX + 1, PMAX * RL), dtype=bf16, buffer=nl.shared_hbm) for _ in range(NSCR)]
    else:
        hs = [nl.ndarray((M, I), dtype=bf16, buffer=nl.shared_hbm) for _ in range(NSCR)]  # h scratch planes (docstring)
    xdt = fp8 if wa else bf16  # x^T stationaries (pc "wa": e4m3)
    xs = nl.ndarray((2 * NX, PMAX * H), dtype=xdt, buffer=nl.shared_hbm) if xkeep else None
    # pc "wa": the row scale of every x^T scratch row (program p's rows [p NX, (p + 1) NX), 128 rows each)
    sxs = nl.ndarray((2 * NX, PMAX), dtype=f32, buffer=nl.shared_hbm) if wa else None
    # pc "wa" (hqkeep): every tile's e4m3 h^T and its row scales, stored by down slice 0 (program p's rows
    # [p (NX + 1), (p + 1)(NX + 1)), tile t at row t + 1), read back by the other down slices
    hqh = nl.ndarray((2 * (NX + 1), PMAX * IB * PMAX), dtype=fp8, buffer=nl.shared_hbm) if wa else None
    hsc = nl.ndarray((2 * (NX + 1), PMAX), dtype=f32, buffer=nl.shared_hbm) if wa else None

    # ---- every buffer a loop writes is allocated here, before the loops (`sbuf_plan` lists them; M-independent)
    pdt = fp8 if pc else bf16  # pc: the panel holds the FP8 bytes themselves
    panel = nl.ndarray((PMAX, PL), dtype=pdt, buffer=nl.sbuf)  # gate|up slice [kb, g, SG] / down slice [ib, SD]
    panels = (panel, nl.ndarray((PMAX, PL), dtype=pdt, buffer=nl.sbuf)) if dbuf else (panel,)  # plan 16: two
    NR = ring  # FP8 staging slots (RING; i15 plan 6: 12 / 16)
    if pc:  # i15-gpu plan 1: no staging ring, no block scales; one channel-scale tile per panel
        ring = sc = None
        cs = tuple(nl.ndarray((PMAX, CW), dtype=f32, buffer=nl.sbuf) for _ in range(2))
        srow = nl.ndarray((1, CW), dtype=f32, buffer=nl.sbuf)  # scale staging (partition 0)
    else:
        ring = nl.ndarray((PMAX, NR * RW), dtype=fp8, buffer=nl.sbuf)  # FP8 staging: one weight DMA per slot
        sc = nl.ndarray((PMAX, NSC), dtype=f32, buffer=nl.sbuf)  # the slice's block scales on every partition
        srow = nl.ndarray((1, NSC), dtype=f32, buffer=nl.sbuf)  # scale staging (partition 0)
        cs = None
    # gate|up phase
    rows = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # the next tile's gathered rows
    xT = nl.ndarray((PMAX, KB, PMAX), dtype=xdt, buffer=nl.sbuf)  # the tile's x^T [h % 128, kb, row]
    if pc:
        sgu = nl.ndarray((PMAX, GW), dtype=f32, buffer=nl.sbuf)  # the scaled gate | up of the tile's rows
        ytmp = nl.ndarray((PMAX, DW), dtype=f32, buffer=nl.sbuf)  # the scaled down chunk
    if wa:
        rowsq = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)  # the tile's rows x 1/s, e4m3
        rowsb = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # gate|up slice 0: rows two tiles ahead (B)
        ids_n2 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # ... and the row ids two tiles ahead
        rabs = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # |rows|
        xam = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        xinv = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sxa = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # the row scales of the tile in xT
        sxb = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # ... in xTb
        habs = nl.ndarray((PMAX, SG), dtype=bf16, buffer=nl.sbuf)
        pam = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # the slice's partial row amax of |h|
        ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
        onesf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        cq = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # the quantized h^T scratch row counter
        pab = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # pab[r, :] = pam[r] (transposed with h)
    sg = nl.ndarray((PMAX, SG), dtype=f32, buffer=nl.sbuf)
    su = nl.ndarray((PMAX, SG), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((PMAX, SG), dtype=bf16, buffer=nl.sbuf)  # h of the tile's rows, the slice's columns
    aw = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # the tile's routing weights for the slot
    ids_cur = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    ids_nx = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    addr = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    vx = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # vector-offset tiles (one per DMA, nkilib's form)
    va = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    if not hkeep:
        vh = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    if defer_h and not hkeep:
        idh_old = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # the previous gate|up tile's row ids (-1: none)
    # down phase
    hrows = None if hkeep else nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf)  # the next tile's h rows (both halves)
    if hkeep:  # i15 plan 35: the previous tile's h^T columns (its deferred write); h^T scratch row counters
        hst = nl.ndarray((PMAX, SGB + (1 if wa else 0), PMAX), dtype=bf16, buffer=nl.sbuf)  # pc "wa": + amax block
        ch = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # gate|up: the row the pending hst goes to
        cdh = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # down: the row of the next tile to read
    NHT = NHB if wa else IB  # blocks of an h^T buffer (pc "wa": the scratch row's layout, amax blocks included)
    hT = nl.ndarray((PMAX, NHT, PMAX), dtype=bf16, buffer=nl.sbuf)  # the tile's h^T [i % 128, ib, row]
    if pair:  # plan 16: the second tile of a two-tile row iteration
        xTb = nl.ndarray((PMAX, KB, PMAX), dtype=xdt, buffer=nl.sbuf)
        hTb = nl.ndarray((PMAX, NHT, PMAX), dtype=bf16, buffer=nl.sbuf)
    if wa:  # per h^T buffer (hT, hTb): its e4m3 h^T, the combined row amax / scale / 1/scale rows, the scale column
        hqs = {}
        for key in ("a", "b"):
            hqs[key] = dict(hq=nl.ndarray((PMAX, IB, PMAX), dtype=fp8, buffer=nl.sbuf),
                            amr=nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf),
                            sT=nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf),  # 1 / s_h as a column
                            invT=nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf),
                            scol=nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf))
    old = nl.ndarray((PMAX, SD), dtype=od, buffer=nl.sbuf)  # the tile's output rows, the slice's columns
    olds = nl.ndarray((PMAX, SD), dtype=od, buffer=nl.sbuf)  # old + y of the previous tile (its deferred write-back)
    idd_cur = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    idd_nx = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    idd_old = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # the previous tile's row ids (-1: nothing pending)
    vo = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    vg = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    vn = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    # tile counters (SBUF [1, 1] int32 scalar offsets): first / second tile of a slot (weight phases) and the tile two
    # ahead of the current one (row loops), of the gate|up and the down phase
    cg = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    cgn = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    cd = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    cdn = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    cx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) if xkeep else None  # the tile's index in its slot (x^T scratch)

    # gathers skip pad rows: keep every row buffer finite (later tiles leave real rows); the counters start valid
    nisa.memset(dst=rows, value=0.0)
    if not hkeep:
        nisa.memset(dst=hrows, value=0.0)
    else:
        nisa.memset(dst=hst, value=0.0)  # carried into the next gate|up iteration (its deferred write)
        nisa.memset(dst=ch, value=0)
        nisa.memset(dst=cdh, value=2)
    nisa.memset(dst=old, value=0.0)
    nisa.memset(dst=olds, value=0.0)
    nisa.memset(dst=aw, value=0.0)
    # the tiles a row loop reads but only a weight loop writes get one full write before the loops: a weight loop
    # runs 0 or 1 times, so without it the row loops' reads reach the kernel's entry and the coloring allocator keeps
    # these tiles live from the start of the enclosing region (in the KDA prefill layer region the panel then blocked
    # the attention kernels' SBUF: [NCC_IGCA040]; NOTES.md round 16)
    for pn in panels:
        nisa.memset(dst=pn, value=0.0)
    nisa.memset(dst=xT, value=0.0)
    nisa.memset(dst=hT, value=0.0)
    if pair:
        nisa.memset(dst=xTb, value=0.0)
        nisa.memset(dst=hTb, value=0.0)
    if defer_h:  # hb is carried into the next gate|up iteration (its deferred scatter) and read before written there
        nisa.memset(dst=hb, value=0.0)
    if pc:  # the channel scales are written by the static blocks and read by the row loops (the rule above)
        for t_ in cs:
            nisa.memset(dst=t_, value=0.0)
    if wa:
        for t_ in (sxa, sxb):
            nisa.memset(dst=t_, value=1.0)
        nisa.memset(dst=rowsb, value=0.0)
        nisa.memset(dst=ids_n2, value=-1)
        nisa.memset(dst=ones, value=1.0)
        nisa.memset(dst=onesf, value=1.0)
        nisa.memset(dst=cq, value=1)
        for Q_ in hqs.values():  # written by the static blocks (slices 1..: the first tile) and read by the row loops
            nisa.memset(dst=Q_["hq"], value=0.0)
            nisa.memset(dst=Q_["scol"], value=1.0)
    for t_ in (ids_cur, ids_nx, idd_cur, idd_nx):  # carried row ids (written by the weight and the row loops)
        nisa.memset(dst=t_, value=-1)
    for c in (cg, cd):
        nisa.memset(dst=c, value=0)
    for c in (cgn, cdn):
        nisa.memset(dst=c, value=1)

    # trip counts: active_e and nt_e of every slot, one [1, 1] tile each (loaded into a trip register before each loop);
    # issued before the init copy (round 18: behind it on the same queue they landed ~0.93 ms into the call at M 16384)
    trip_sb = []
    for j in range(2 * EL):
        t_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_, src=trips.ap(pattern=[[1, 1], [1, 1]], offset=j))
        trip_sb.append(t_)
    if dbuf:  # trip_sb[2 E_L + e] = max(nt_e - 1, 0): the row loop after the peeled first tile (peel2: nt_e - 2)
        for e in range(EL):
            t_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=t_, data=trip_sb[EL + e], op0=nl.add, operand0=-2 if peel2 else -1, op1=nl.maximum,
                               operand1=0, engine=V)
            trip_sb.append(t_)
    if pair == "pad":  # trip_sb[3 E_L + e] = (m_e + 1) >> 1: two-tile iterations, an odd m_e's last one on the sentinel
        for e in range(EL):
            t_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=t_, data=trip_sb[2 * EL + e], op0=nl.add, operand0=1, engine=V)
            nisa.tensor_scalar(dst=t_, data=t_, op0=nl.right_shift, operand0=1, engine=V)  # (a shift is not an op1)
            trip_sb.append(t_)
    elif pair:  # trip_sb[3 E_L + e] = m_e >> 1 (two-tile iterations), trip_sb[4 E_L + e] = m_e & 1 (the odd tile)
        for op in (nl.right_shift, nl.bitwise_and):
            for e in range(EL):
                t_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=t_, data=trip_sb[2 * EL + e], op0=op, operand0=1, engine=V)
                trip_sb.append(t_)

    # out[:, this program's columns] <- sh (the shared-expert partial); its core barrier comes right before the first
    # down phase (the first read-modify-write). Round 18's profile: every DMA of the kernel but the HWDGE tok reads goes
    # through one queue (qGpSimdDynamic), so this copy (128 MiB per program at M 16384, ~0.86 ms) delays the first
    # weight phase's DMAs; on the ScalarE's HWDGE queue it blocks the ScalarE instead (measured), so it stays here
    for r0 in range(0, M if not in_place else 0, ICH):  # in place: out is sh, nothing to copy
        n = min(ICH, M - r0)
        nisa.dma_copy(dst=out.ap(pattern=[[H, n], [1, Hh]], offset=r0 * H + p * Hh),
                      src=sh.ap(pattern=[[H, n], [1, Hh]], offset=r0 * H + p * Hh))

    # ---------------------------------------------------------------- helpers (traced into the loop bodies)

    def read_ids(dst, counter):
        """Row ids of the tile at `counter` (HWDGE read of one tok row by an SBUF scalar offset): [128, 1] int32."""
        nisa.dma_copy(dst=dst, src=tok.ap(pattern=[[1, PMAX], [1, 1]], offset=0, scalar_offset=counter,
                                          indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)

    def step(c, src=None):
        """c <- (src or c) + 1, clamped to tok's last row (a read two tiles ahead of a slot's last tile may pass the
        tile list's end; its ids are never used)."""
        nisa.tensor_scalar(dst=c, data=c if src is None else src, op0=nl.add, operand0=1, op1=nl.minimum,
                           operand1=NTr - 1, engine=V)

    def first_ids(e, cur_ids, nxt_ids, c0, c2):
        """Row ids of the slot's first two tiles (first_e = trips[2*E_L + e], and first_e + 1: a tile of the slot or its
        sentinel) into cur_ids / nxt_ids, and the counter c2 of the tile after them (first_e + 2) for the row loop.
        peel2: the second tile is first_e + active_e (an inactive slot's first tile IS its sentinel, and the static
        two-tile block must not run the next slot's first tile), then c2 + 1."""
        nisa.dma_copy(dst=c0, src=trips.ap(pattern=[[1, 1], [1, 1]], offset=2 * EL + e))
        read_ids(cur_ids, c0)
        if peel2:
            nisa.tensor_tensor(dst=c2, data1=c0, data2=trip_sb[e], op=nl.add, engine=V)
        else:
            step(c2, c0)
        read_ids(nxt_ids, c2)
        step(c2)

    def gather_rows(dst, src, cols, ids, off, ofs):
        """dst[r, :] <- src[ids[r], ofs:ofs + cols] by the vector offsets copied into `off`; -1 (any address before
        the tensor) skipped. `ofs` is a column offset inside a row (< row - cols + 1), never a row offset."""
        nisa.tensor_copy(dst=off, src=ids)
        nisa.dma_copy(dst=dst, src=src.ap(pattern=[[src.shape[1], PMAX], [1, cols]], offset=ofs, vector_offset=off,
                                          indirect_dim=0),
                      oob_mode=skip)

    def transpose_rows(dst, src, nblk):
        """dst[:, b, :] <- (src[:, 128 b : 128 (b + 1)])^T for b < nblk (bit-accurate bf16 TensorE transposes, TG per
        PSUM tile, evacuated alternately by VectorE / ScalarE)."""
        for g0 in range(0, nblk, TG):
            n = min(TG, nblk - g0)
            pt = nl.ndarray((PMAX, TG, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(n):
                b = g0 + j
                nisa.nc_transpose(dst=pt[:, j, :], data=src[:, b * PMAX:(b + 1) * PMAX], engine=T)
            nisa.tensor_copy(dst=dst[:, g0:g0 + n, :], src=pt[:, 0:n, :], engine=V if (g0 // TG) % 2 == 0 else Sc)

    def broadcast_scales(n, dst=None):
        """dst[q, 0:n] <- srow[0, 0:n] for every partition q (nkilib's stream_shuffle_broadcast form; dst: sc)."""
        dst = sc if dst is None else dst
        for q in range(PMAX // 32):
            nisa.nc_stream_shuffle(src=srow[0:1, 0:n], dst=dst[32 * q:32 * (q + 1), 0:n], shuffle_mask=[0] * 32)

    def cs_of(pan):
        """pc: the channel-scale tile that goes with panel `pan`."""
        return cs[0] if pan is panels[0] else cs[1]

    def sx_of(xbuf):
        """pc "wa": the row-scale column that goes with x^T buffer `xbuf` (xT / xTb)."""
        return sxa if xbuf is xT else sxb

    def quant_x(dst, sxd, rows=rows):
        """pc "wa": the tile in `rows` -> its row scales sxd [128, 1] and dst = (rows x 1/s)^T in e4m3 [128 h, KB, 128
        rows]: |rows| (ScalarE), the row amax (VectorE: two halving bf16 max steps, then a max-reduce of the H / 4
        columns left; exact), s = max(amax x fl32(1/240), 2^-100), 1/s (VectorE reciprocal), rows x 1/s -> e4m3
        (VectorE), then TG FP8 TensorE transposes per PSUM bank (16-bit PSUM elements), evacuated alternately by
        VectorE / ScalarE (exact)."""
        nisa.activation(dst=rabs, op=nl.abs, data=rows)
        h2, h4 = H // 2, H // 4
        nisa.tensor_tensor(dst=rabs[:, 0:h2], data1=rabs[:, 0:h2], data2=rabs[:, h2:H], op=nl.maximum, engine=V)
        nisa.tensor_tensor(dst=rabs[:, 0:h4], data1=rabs[:, 0:h4], data2=rabs[:, h4:h2], op=nl.maximum, engine=V)
        nisa.tensor_reduce(dst=xam, op=nl.maximum, data=rabs[:, 0:h4], axis=(1,))
        nisa.tensor_scalar(dst=sxd, data=xam, op0=nl.multiply, operand0=INV_RANGE, op1=nl.maximum, operand1=S_FLOOR,
                           engine=V)
        nisa.reciprocal(dst=xinv, data=sxd)
        nisa.tensor_scalar(dst=rowsq, data=rows, op0=nl.multiply, operand0=xinv, engine=V)
        for g0 in range(0, KB, TG):
            n = min(TG, KB - g0)
            # FP8 transpose mode writes 16-bit PSUM elements (the e4m3 byte, then a zero byte): every other byte of
            # a [128, TG, 2 x 128] fp8 PSUM tile (one 2 KiB bank)
            pt = nl.ndarray((PMAX, TG, 2 * PMAX), dtype=fp8, buffer=nl.psum)
            for j in range(n):
                b = g0 + j
                nisa.nc_transpose(dst=pt.ap(pattern=[[TG * 2 * PMAX, PMAX], [2, PMAX]], offset=j * 2 * PMAX),
                                  data=rowsq[:, b * PMAX:(b + 1) * PMAX], engine=T)
            nisa.tensor_copy(dst=dst[:, g0:g0 + n, :],
                             src=pt.ap(pattern=[[TG * 2 * PMAX, PMAX], [2 * PMAX, n], [2, PMAX]], offset=0),
                             engine=V if (g0 // TG) % 2 == 0 else Sc)

    def make_xT(dst):
        """The x^T of the tile in `rows` into dst (xT / xTb): bit-accurate bf16 transposes, or pc "wa": quant_x."""
        if wa:
            quant_x(dst, sx_of(dst))
        else:
            transpose_rows(dst, rows, KB)

    def sxs_ap(c=None):
        """pc "wa": program p's row-scale scratch row of the tile at counter c (None: the slot's first tile) as
        [128 partitions, 1] (the `tok` row read form)."""
        kw = dict(scalar_offset=c, indirect_dim=0) if c is not None else {}
        return sxs.ap(pattern=[[1, PMAX], [1, 1]], offset=p * NX * PMAX, **kw)

    def dequant(eng, dst_off, src_off, sc_col, nblk, panel=panel):
        """panel[:, dst_off + 128 b + c] <- bf16(ring[:, src_off + 128 b + c] x sc[:, sc_col + b]) for b < nblk,
        c < 128: fp8 -> fp32 exact, one fp32 multiply, one rounding (bitwise `moe.dequant_blk(.., bf16)`)."""
        if eng == "v":
            nisa.tensor_tensor(dst=panel.ap(pattern=[[PL, PMAX], [PMAX, nblk], [1, PMAX]], offset=dst_off),
                               data1=ring.ap(pattern=[[NR * RW, PMAX], [PMAX, nblk], [1, PMAX]], offset=src_off),
                               data2=sc[:, sc_col:sc_col + nblk].expand_dim(2).broadcast(2, PMAX), op=nl.multiply,
                               engine=V)
        else:  # ScalarE: copy(data * scale + bias), bias -0.0 (the exact additive identity: an FP8 -0 stays -0)
            for b in range(nblk):
                nisa.activation(dst=panel[:, dst_off + b * PMAX:dst_off + (b + 1) * PMAX], op=nl.copy,
                                data=ring[:, src_off + b * PMAX:src_off + (b + 1) * PMAX],
                                scale=sc[:, sc_col + b:sc_col + b + 1], bias=-0.0)

    def xs_ap(c=None):
        """Program p's x^T scratch row of the tile at counter c (HWDGE scalar offset; None: the slot's first tile), as
        [128 partitions, KB, 128] (xT's layout)."""
        kw = dict(scalar_offset=c, indirect_dim=0) if c is not None else {}
        return xs.ap(pattern=[[H, PMAX], [PMAX, KB], [1, PMAX]], offset=p * NX * PMAX * H, **kw)

    def xs_step():
        """cx <- cx + 1, clamped to the scratch's last tile index."""
        nisa.tensor_scalar(dst=cx, data=cx, op0=nl.add, operand0=1, op1=nl.minimum, operand1=NX - 1, engine=V)

    def copy_rows_to_xT():
        """xT <- the x^T tile loaded into `rows` (8 [128, 128] blocks per instruction, alternately VectorE / ScalarE,
        as transpose_rows' evacuations)."""
        for g0 in range(0, KB, TG):
            n = min(TG, KB - g0)
            nisa.tensor_copy(dst=xT[:, g0:g0 + n, :], src=rows.ap(pattern=[[H, PMAX], [PMAX, n], [1, PMAX]],
                                                                  offset=g0 * PMAX),
                             engine=V if (g0 // TG) % 2 == 0 else Sc)

    def wq(u):
        """The queue of weight DMA u of a phase: GpSimd's (default form), or the Sync HWDGE for odd u (split_wdma)."""
        return dict(dge_mode=hw, engine=nisa.engine.sync) if split_wdma and u % 2 else {}

    def scatter_h(plane, k, ids):
        """plane[ids[r], p*Ih + k*SG : + SG] <- hb[r] (-1 ids skipped)."""
        nisa.tensor_copy(dst=vh, src=ids)
        nisa.dma_copy(dst=plane.ap(pattern=[[I, PMAX], [1, SG]], offset=p * Ih + k * SG, vector_offset=vh,
                                   indirect_dim=0),
                      src=hb, oob_mode=skip)

    def ht_ap(plane, c=None, ib0=0, nib=NHT):
        """h^T plane row at counter c (HWDGE scalar offset; None: row 1, the slot's first tile), ib blocks
        [ib0, ib0 + nib), as [128 i, nib, 128 rows] (hT's layout: 2 nib x 128 contiguous bytes per partition; pc "wa":
        the row holds NHB blocks, the slices' h^T blocks and amax blocks)."""
        kw = dict(scalar_offset=c, indirect_dim=0) if c is not None else {}
        return plane.ap(pattern=[[RL, PMAX], [PMAX, nib], [1, PMAX]],
                        offset=(0 if c is not None else PMAX * RL) + ib0 * PMAX, **kw)

    def ht_step(c):
        """c <- c + 1, clamped to the h^T plane's last row (NX)."""
        nisa.tensor_scalar(dst=c, data=c, op0=nl.add, operand0=1, op1=nl.minimum, operand1=NX, engine=V)

    def ht_write(plane, k):
        """plane[row ch, ib p IB/2 + k SG/128 ..] <- hst (the previous gate|up tile's h^T columns; row 0: none), ch + 1."""
        if wa:  # the slice's SGB h^T blocks + its amax block, at block (p NKG + k)(SGB + 1)
            nisa.dma_copy(dst=ht_ap(plane, ch, (p * NKG + k) * (SGB + 1), SGB + 1), src=hst, dge_mode=hw,
                          engine=nisa.engine.sync)
        else:
            nisa.dma_copy(dst=ht_ap(plane, ch, p * IBh + k * SGB, SGB), src=hst, dge_mode=hw, engine=nisa.engine.sync)
        ht_step(ch)

    def ht_stage():
        """hst <- hb^T (the tile's h, the slice's columns: SG / 128 bit-accurate transposes, one ScalarE evacuation).
        pc "wa": + block SGB = pab^T, pab[r, :] = max_j |hb[r, j]| (the slice's partial row amax of |h|: ScalarE |hb|,
        VectorE max, ScalarE ones x amax, all exact on bf16 values): every partition of the block holds the row vector."""
        nst = SGB + (1 if wa else 0)
        if wa:
            nisa.activation(dst=habs, op=nl.abs, data=hb)
            nisa.tensor_reduce(dst=pam, op=nl.maximum, data=habs, axis=(1,))
            nisa.activation(dst=pab, op=nl.copy, data=ones, scale=pam)
        pt = nl.ndarray((PMAX, TG, PMAX), dtype=bf16, buffer=nl.psum)
        for j in range(SGB):
            nisa.nc_transpose(dst=pt[:, j, :], data=hb[:, j * PMAX:(j + 1) * PMAX], engine=T)
        if wa:
            nisa.nc_transpose(dst=pt[:, SGB, :], data=pab, engine=T)
        nisa.tensor_copy(dst=hst, src=pt[:, 0:nst, :], engine=Sc)

    GU_UNIT, DN_UNIT = KBD * 2 * SGB, IBD * SDB  # blocks per ring slot (16 / 16 at the production shapes)
    GU_PLAN = dequant_plan(KB // KBD, GU_UNIT)
    DN_PLAN = dequant_plan(IB // IBD, DN_UNIT)

    # ---------------------------------------------------------------- weight phases (trip count active_e: 0 or 1)

    def gu_first(e):
        """The slot's first two tiles' row ids (the row loop reads one tile ahead) and the first tile's rows. pc "wa"
        (gate|up slice 0 reads two tiles ahead): + the third tile's ids (the tile after the second) and the second
        tile's rows into rowsb."""
        first_ids(e, ids_cur, ids_nx, cg, cgn)
        gather_rows(rows, x, H, ids_cur, vx, 0)
        if wa:
            read_ids(ids_n2, cgn)
            step(cgn)
            gather_rows(rowsb, x, H, ids_nx, vx, 0)

    def ring_slot(ph, u, units):
        """The ring slot of weight DMA u of phase ph: u % RING (round 16), or rotating over phases (ring != RING)."""
        return ((ph * units if NR != RING else 0) + u) % NR

    def gu_stream(e, k, pan, ph=0, part=None):
        """Slice k of slot e's gate|up: its block scales and every FP8 byte once, dequantized into `pan` (ph: the
        phase's index, for the ring slots). part (i15 plan 6, lookahead): "dma" only the FP8 DMAs into the ring,
        "deq" only the scales + dequant from the ring (its DMAs issued earlier), None both.
        pc: the slice's channel scales [gate SG | up SG] into the panel's scale tile, the FP8 bytes straight into
        the panel (the ring's DMA pattern with the panel's partition stride: the same bytes in the same places)."""
        if pc:
            nisa.dma_copy(dst=srow[0:1, 0:GW], src=w_gu_s.ap(pattern=[[I2, 1], [I, 2], [1, SG]],
                                                              offset=e * I2 + p * Ih + k * SG))
            broadcast_scales(GW, cs_of(pan))
            for u in range(KB // KBD):
                kb0 = u * KBD
                nisa.dma_copy(dst=pan.ap(pattern=[[PL, PMAX], [GU_R * GW, KBD // GU_R], [SG, 2 * GU_R], [1, SG]],
                                         offset=kb0 * GW),
                              src=wg.ap(pattern=[[GU_R * 2 * Ih, PMAX], [PMAX * GU_R * 2 * Ih, KBD // GU_R],
                                                 [Ih, 2 * GU_R], [1, SG]],
                                        offset=e * H * I2 + p * (H * I2 // 2) + (kb0 // GU_R) * PMAX * GU_R * 2 * Ih
                                        + k * SG),
                              **wq(u))
            return
        if part != "dma":
            # slice k's block scales [kb, g, j] = w_gu_s[e, kb, g*IB + p*IBh + k*SGB + j], on every partition
            nisa.dma_copy(dst=srow[0:1, 0:KB * 2 * SGB],
                          src=w_gu_s.ap(pattern=[[KB * 2 * IB, 1], [2 * IB, KB], [IB, 2], [1, SGB]],
                                        offset=e * KB * 2 * IB + p * IBh + k * SGB))
            broadcast_scales(KB * 2 * SGB)
        # every FP8 byte of the slice once: KBD block rows (gate and up) per ring slot, dequantized at once
        for u in range(KB // KBD):
            r, kb0 = ring_slot(ph, u, KB // KBD), u * KBD
            # plan 19: w_gu holds [128 x 4 KiB] tiles (`moe.relayout_gu`; per expert [p, j, k, kk, g, I/2]: kb = GU_R j +
            # kk); (kk, g) merge into one stride-I/2 dimension, so the ring receives the same bytes in the same order
            if part == "deq":
                dequant(GU_PLAN[u], kb0 * GW, r * RW, kb0 * 2 * SGB, GU_UNIT, pan)
                continue
            nisa.dma_copy(dst=ring.ap(pattern=[[NR * RW, PMAX], [GU_R * GW, KBD // GU_R], [SG, 2 * GU_R], [1, SG]],
                                      offset=r * RW),
                          src=wg.ap(pattern=[[GU_R * 2 * Ih, PMAX], [PMAX * GU_R * 2 * Ih, KBD // GU_R],
                                             [Ih, 2 * GU_R], [1, SG]],
                                    offset=e * H * I2 + p * (H * I2 // 2) + (kb0 // GU_R) * PMAX * GU_R * 2 * Ih + k * SG),
                          **wq(u))
            if part is None:
                dequant(GU_PLAN[u], kb0 * GW, r * RW, kb0 * 2 * SGB, GU_UNIT, pan)

    def gu_weights(e, k):
        def body(_):
            # the first tile's rows (the gather overlaps the weight stream), x^T at the end
            gu_first(e)
            gu_stream(e, k, panel)
            transpose_rows(xT, rows, KB)

        return body

    def dn_first(e, k=0):
        """The slot's first two tiles' row ids and the first tile's h rows (plane e % 3). pc "wa": slice 0 also starts
        the quantized h^T scratch counter at row 1; slices 1.. load the first tile's e4m3 h^T + scales (row 1) instead
        of its h^T and read on from row 2."""
        first_ids(e, idd_cur, idd_nx, cd, cdn)
        if wa and k > 0:
            nisa.dma_copy(dst=hqs["a"]["scol"], src=hq_ap("s"), dge_mode=hw, engine=nisa.engine.sync)
            nisa.dma_copy(dst=hqs["a"]["hq"], src=hq_ap("q"), dge_mode=hw, engine=nisa.engine.sync)
            nisa.memset(dst=cq, value=2)
            return
        if hkeep:  # i15 plan 35: the first tile's h^T (row 1), the next read at row 2
            nisa.dma_copy(dst=hT, src=ht_ap(hs[e % NSCR]), dge_mode=hw, engine=nisa.engine.sync)
            nisa.memset(dst=cdh, value=2)
            if wa:  # slice 0: the first tile quantized here, stored at row 1; the row loop stores from row 2
                quant_h(hT, hqs["a"])
                nisa.dma_copy(dst=hq_ap("s"), src=hqs["a"]["scol"], dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=hq_ap("q"), src=hqs["a"]["hq"], dge_mode=hw, engine=nisa.engine.sync)
                nisa.memset(dst=cq, value=2)
        else:
            gather_rows(hrows, hs[e % NSCR], I, idd_cur, vn, 0)

    def dn_stream(e, k, pan, ph=0, part=None):
        """Slice k of slot e's down projection: its block scales and every FP8 byte once, dequantized into `pan`
        (part: as gu_stream; pc: as gu_stream, the slice's SD channel scales and FP8 bytes)."""
        if pc:
            nisa.dma_copy(dst=srow[0:1, 0:SD], src=w_dn_s.ap(pattern=[[H, 1], [1, SD]], offset=e * H + p * Hh + k * SD))
            broadcast_scales(SD, cs_of(pan))
            for u in range(IB // IBD):
                ib0 = u * IBD
                nisa.dma_copy(dst=pan.ap(pattern=[[PL, PMAX], [SD, IBD], [1, SD]], offset=ib0 * SD),
                              src=wd.ap(pattern=[[H, PMAX], [PMAX * H, IBD], [1, SD]],
                                        offset=e * I * H + ib0 * PMAX * H + p * Hh + k * SD), **wq(u))
            return
        if part != "dma":
            # slice k's block scales [ib, jb] = w_dn_s[e, ib, p*NBh + k*SDB + jb], on every partition
            nisa.dma_copy(dst=srow[0:1, 0:IB * SDB],
                          src=w_dn_s.ap(pattern=[[IB * NBH, 1], [NBH, IB], [1, SDB]],
                                        offset=e * IB * NBH + p * NBh + k * SDB))
            broadcast_scales(IB * SDB)
        for u in range(IB // IBD):
            r, ib0 = ring_slot(ph, u, IB // IBD), u * IBD
            if part == "deq":
                dequant(DN_PLAN[u], ib0 * SD, r * RW, ib0 * SDB, DN_UNIT, pan)
                continue
            nisa.dma_copy(dst=ring.ap(pattern=[[NR * RW, PMAX], [SD, IBD], [1, SD]], offset=r * RW),
                          src=wd.ap(pattern=[[H, PMAX], [PMAX * H, IBD], [1, SD]],
                                    offset=e * I * H + ib0 * PMAX * H + p * Hh + k * SD), **wq(u))
            if part is None:
                dequant(DN_PLAN[u], ib0 * SD, r * RW, ib0 * SDB, DN_UNIT, pan)

    def dn_weights(e, k):
        def body(_):
            # the first tile's h rows (the gather overlaps the weight stream), h^T at the end
            dn_first(e)
            dn_stream(e, k, panel)
            transpose_rows(hT, hrows, IB)

        return body

    # ---------------------------------------------------------------- row loops (trip count nt_e)

    def gu_rows(e, k, panel=panel, xk=None, xc=None, xn=None):
        """xk (plan 16, xkeep): "w" stores this tile's x^T to the scratch (slice 0), "r" prefetches the next tile's
        x^T from it (slices 1..), None: round 18's rows gather + transposes. xc / xn (plan 16, pair): this tile's x^T
        buffer and the one its successor's x^T goes to (default both xT: the successor's x^T overwrites it at the
        end; distinct: the "r" prefetch lands in xn directly, no rows copy)."""
        plane = hs[e % NSCR]
        xc = xT if xc is None else xc
        xn = xT if xn is None else xn
        direct = xn is not xc  # pair: the successor's x^T has its own buffer

        def body(_):
            # round 18: the next tile's ids were read one iteration ahead, so its rows gather is the iteration's first
            # DMA and lands while the matmuls run (round 16 read both tiles' ids here first: the gather, then the
            # transposes, sat on the iteration's critical path; ops/moe.md "Round 18")
            if xk == "r" and not direct:  # the next tile's x^T, stored by slice 0 (the sentinel's index: stale)
                nisa.dma_copy(dst=rows.ap(pattern=[[H, PMAX], [PMAX, KB], [1, PMAX]], offset=0), src=xs_ap(cx),
                              dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            elif xk == "r" and xn is not xT:  # pair, first tile: straight into xTb (not loop-carried)
                nisa.dma_copy(dst=xn, src=xs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            elif xk == "r":
                pass  # pair, second tile: into the loop-carried xT, last in the body (below)
            else:
                gather_rows(rows, x, H, ids_nx, vx, 0)  # the next tile's rows (prefetch; the sentinel gathers nothing)
            if xk == "w":  # this tile's x^T (read by this iteration's matmuls too) to the scratch, at its index
                nisa.dma_copy(dst=xs_ap(cx), src=xc, dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            if hkeep:  # i15 plan 35: the previous tile's h^T columns, under this tile's matmuls
                ht_write(plane, k)
            elif defer_h:  # the previous tile's h (hb), under this tile's matmuls; then this tile's ids are "previous"
                scatter_h(plane, k, idh_old)
                nisa.tensor_copy(dst=idh_old, src=ids_cur)
            # this tile's routing weights for slot e: aff[row * E_L + e] (pads -> -1 -> skipped)
            # (an int32 multiply-add is the `tensor_scalar_addr` address pattern: neuronx-cc runs it on GpSimd)
            nisa.tensor_scalar(dst=addr, data=ids_cur, op0=nl.multiply, operand0=EL, op1=nl.add, operand1=e)
            nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1, engine=V)
            nisa.tensor_copy(dst=va, src=addr)
            nisa.dma_copy(dst=aw, src=aff.ap(pattern=[[1, PMAX], [1, 1]], offset=0, vector_offset=va, indirect_dim=0),
                          oob_mode=skip)
            if not defer_h and not hkeep:
                nisa.tensor_copy(dst=vh, src=ids_cur)  # this tile's h scatter offsets
            # ids one tile ahead: cur <- next, next <- tok[cgn] (the tile after it), cgn + 1
            nisa.tensor_copy(dst=ids_cur, src=ids_nx)
            read_ids(ids_nx, cgn)
            step(cgn)
            # gate | up of slice k side by side in one PSUM bank: one accumulation group over all of H (kb ascending)
            pgu = nl.ndarray((PMAX, GW), dtype=f32, buffer=nl.psum)
            for kb in range(KB):
                nisa.nc_matmul(dst=pgu, stationary=xc[:, kb, :], moving=panel[:, kb * GW:(kb + 1) * GW],
                               accumulate=kb > 0)
            # h = bf16(silu(min(gate, 10)) * clamp(up, -10, 10) * aff), fp32, one rounding
            nisa.tensor_scalar(dst=sg, data=pgu[:, 0:SG], op0=nl.minimum, operand0=LIMIT, engine=V)
            nisa.activation(dst=sg, op=nl.silu, data=sg)
            nisa.tensor_scalar(dst=su, data=pgu[:, SG:GW], op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum,
                               operand1=LIMIT, engine=V)
            nisa.tensor_tensor(dst=sg, data1=sg, data2=su, op=nl.multiply, engine=V)
            nisa.tensor_scalar(dst=hb, data=sg, op0=nl.multiply, operand0=aw, engine=V)
            if hkeep:  # i15 plan 35: this tile's h^T columns (written by the next iteration / the slice's tail)
                ht_stage()
            elif not defer_h:
                nisa.dma_copy(dst=plane.ap(pattern=[[I, PMAX], [1, SG]], offset=p * Ih + k * SG, vector_offset=vh,
                                           indirect_dim=0),
                              src=hb, oob_mode=skip)
            # the next tile's x^T (every matmul above has read xT), LAST in the body: xT is carried into the next
            # iteration, and an SBUF tile written after it in the body was placed on xT's bytes (BIRSim
            # [NCC_ISIM019] at H 4096 with >= 2 tiles per expert; NOTES.md round 16)
            if xk == "r" and not direct:
                copy_rows_to_xT()
            elif xk == "r" and xn is xT:  # pair, second tile: the next pair's first tile, after this tile's matmuls
                nisa.dma_copy(dst=xT, src=xs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            elif xk != "r":
                transpose_rows(xn, rows, KB)

        return body

    def dn_rows(e, k, panel=panel, hc=None, hn=None):
        """hc / hn (plan 16, pair): this tile's h^T buffer and its successor's (default both hT)."""
        plane = hs[e % NSCR]
        hc = hT if hc is None else hc
        hn = hT if hn is None else hn

        def body(_):
            # round 18 (ids read one tile ahead): the next tile's h rows first (its transposes are the PE's next work
            # after the matmuls), this tile's output rows, then the previous tile's write-back (deferred from its
            # iteration, where it ended the critical path; its rows are disjoint from this tile's: an expert's tiles
            # partition its rows; -1 ids in the first iteration: nothing)
            if not hkeep:
                gather_rows(hrows, plane, I, idd_nx, vn, 0)  # the next tile's h rows (prefetch)
            else:  # i15 plan 35: the next tile's h^T, straight into its buffer (pair; the loop-carried hT at the end)
                kernel_assert(hn is not hc, "hkeep runs the two-tile body only")
                if hn is not hT:
                    nisa.dma_copy(dst=hn, src=ht_ap(plane, cdh), dge_mode=hw, engine=nisa.engine.sync)
                    ht_step(cdh)
            gather_rows(old, out, SD, idd_cur, vg, p * Hh + k * SD)  # this tile's output rows, the slice's columns
            write_back(k)
            # ids one tile ahead: old <- cur, cur <- next, next <- tok[cdn], cdn + 1
            nisa.tensor_copy(dst=idd_old, src=idd_cur)
            nisa.tensor_copy(dst=idd_cur, src=idd_nx)
            read_ids(idd_nx, cdn)
            step(cdn)
            for n in range(NCD):
                py = nl.ndarray((PMAX, DW), dtype=f32, buffer=nl.psum)
                for ib in range(IB):
                    o = ib * SD + n * DW
                    nisa.nc_matmul(dst=py, stationary=hc[:, ib, :], moving=panel[:, o:o + DW], accumulate=ib > 0)
                nisa.tensor_tensor(dst=olds[:, n * DW:(n + 1) * DW], data1=old[:, n * DW:(n + 1) * DW], data2=py,
                                   op=nl.add, engine=V)
            if not hkeep:
                transpose_rows(hn, hrows, IB)  # the next tile's h^T (every matmul above has read hT)
            elif hn is hT:  # pair, second tile: the next pair's first tile's h^T, last in the body
                nisa.dma_copy(dst=hT, src=ht_ap(plane, cdh), dge_mode=hw, engine=nisa.engine.sync)
                ht_step(cdh)

        return body

    DR = nisa.matmul_perf_mode.double_row

    def gu_rows_pc(e, k, panel=panel, xk=None, xc=None, xn=None):
        """i15-gpu plan 1: `gu_rows` (hkeep, pair: the two-tile body's halves) on the FP8 panel. "wa": e4m3 x^T
        (xk "w" also stores the tile's row scales, xk "r" loads them with its x^T), double-row matmuls, the gate|up
        evacuation (psum x s[row]) x c[col]; "w": BF16 x^T, psum x c[col]. The SwiGLU and the h^T staging as before
        (+ the partial amax block, "wa")."""
        plane = hs[e % NSCR]
        xc = xT if xc is None else xc
        xn = xT if xn is None else xn
        csl = cs_of(panel)

        def body(_):
            if xk == "r" and xn is not xT:  # pair, first tile: the next tile's x^T (and scales) straight into xTb
                if wa:
                    nisa.dma_copy(dst=sx_of(xn), src=sxs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=xn, src=xs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            elif xk == "w" and wa:  # two tiles ahead: the rows after the next (A after B, B after A), and the next
                # tile's x^T quantized now from the rows the previous half gathered (its chain overlaps the matmuls)
                gather_rows(rows if xn is not xT else rowsb, x, H, ids_n2, vx, 0)
                quant_x(xn, sx_of(xn), rowsb if xn is not xT else rows)
            elif xk != "r":
                gather_rows(rows, x, H, ids_nx, vx, 0)  # the next tile's rows (prefetch; the sentinel gathers nothing)
            if xk == "w":  # this tile's x^T (and row scales) to the scratch, at its index
                if wa:
                    nisa.dma_copy(dst=sxs_ap(cx), src=sx_of(xc), dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=xs_ap(cx), src=xc, dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            ht_write(plane, k)  # the previous tile's h^T columns, under this tile's matmuls
            nisa.tensor_scalar(dst=addr, data=ids_cur, op0=nl.multiply, operand0=EL, op1=nl.add, operand1=e)
            nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1, engine=V)
            nisa.tensor_copy(dst=va, src=addr)
            nisa.dma_copy(dst=aw, src=aff.ap(pattern=[[1, PMAX], [1, 1]], offset=0, vector_offset=va, indirect_dim=0),
                          oob_mode=skip)
            nisa.tensor_copy(dst=ids_cur, src=ids_nx)
            if xk == "w" and wa:  # ids two ahead: cur <- next <- next2 <- tok[cgn]
                nisa.tensor_copy(dst=ids_nx, src=ids_n2)
                read_ids(ids_n2, cgn)
            else:
                read_ids(ids_nx, cgn)
            step(cgn)
            # gate | up of slice k side by side in one PSUM bank: one accumulation group over all of H
            pgu = nl.ndarray((PMAX, GW), dtype=f32, buffer=nl.psum)
            if wa:  # double-row FP8: K 256 (kb pair) per instruction
                for j in range(KB // 2):
                    nisa.nc_matmul(dst=pgu, stationary=xc[:, 2 * j:2 * j + 2, :],
                                   moving=panel.ap(pattern=[[PL, PMAX], [GW, 2], [1, GW]], offset=2 * j * GW),
                                   perf_mode=DR, accumulate=j > 0)
                nisa.activation(dst=sgu, op=nl.copy, data=pgu, scale=sx_of(xc))  # psum x s[row] (ScalarE)
                nisa.tensor_tensor(dst=sgu, data1=sgu, data2=csl[:, 0:GW], op=nl.multiply, engine=V)
            else:
                for kb in range(KB):
                    nisa.nc_matmul(dst=pgu, stationary=xc[:, kb, :], moving=panel[:, kb * GW:(kb + 1) * GW],
                                   accumulate=kb > 0)
                nisa.tensor_tensor(dst=sgu, data1=pgu, data2=csl[:, 0:GW], op=nl.multiply, engine=V)
            # h = bf16(silu(min(gate, 10)) * clamp(up, -10, 10) * aff), fp32, one rounding
            nisa.tensor_scalar(dst=sg, data=sgu[:, 0:SG], op0=nl.minimum, operand0=LIMIT, engine=V)
            nisa.activation(dst=sg, op=nl.silu, data=sg)
            nisa.tensor_scalar(dst=su, data=sgu[:, SG:GW], op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum,
                               operand1=LIMIT, engine=V)
            nisa.tensor_tensor(dst=sg, data1=sg, data2=su, op=nl.multiply, engine=V)
            nisa.tensor_scalar(dst=hb, data=sg, op0=nl.multiply, operand0=aw, engine=V)
            ht_stage()
            # the next tile's x^T, LAST in the body (the loop-carried xT; NOTES.md round 16)
            if xk == "r" and xn is xT:  # pair, second tile: the next pair's first tile
                if wa:
                    nisa.dma_copy(dst=sxa, src=sxs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=xT, src=xs_ap(cx), dge_mode=hw, engine=nisa.engine.sync)
                xs_step()
            elif xk != "r" and not wa:
                make_xT(xn)

        return body

    def hq_ap(dt, c=None, src=None):
        """pc "wa": program p's quantized h^T scratch row of the tile at counter c (None: row 1, the slot's first tile)
        in `hqh` ([128 i, IB, 128 rows] e4m3, hq's layout) or its row-scale column in `hsc` ([128, 1] fp32)."""
        kw = dict(scalar_offset=c, indirect_dim=0) if c is not None else {}
        if dt == "q":
            return hqh.ap(pattern=[[IB * PMAX, PMAX], [PMAX, IB], [1, PMAX]],
                          offset=p * (NX + 1) * PMAX * IB * PMAX + (0 if c is not None else PMAX * IB * PMAX), **kw)
        return hsc.ap(pattern=[[1, PMAX], [1, 1]], offset=p * (NX + 1) * PMAX + (0 if c is not None else PMAX), **kw)

    def hq_step():
        nisa.tensor_scalar(dst=cq, data=cq, op0=nl.add, operand0=1, op1=nl.minimum, operand1=NX, engine=V)

    def quant_h(hc, Qh):
        """pc "wa": the tile in h^T buffer hc -> Qh["hq"] (e4m3 h^T, ib order) and Qh["scol"] (its row scales as a
        column): the row amax of |h| = max of the 2 NKG partial blocks (VectorE reduce over the strided blocks; every
        partition holds the row vector), its column form (one fp32 transpose of partition 0's row), s_h = max(amax x
        fl32(1/240), 2^-100) and 1/s_h on the column, 1/s_h back as a row on every partition (ScalarE ones x 1/s_h,
        one fp32 transpose, read from PSUM), h^T x 1/s_h -> e4m3 per slice (VectorE)."""
        nisa.tensor_reduce(dst=Qh["amr"], op=nl.maximum,
                           data=hc.ap(pattern=[[NHB * PMAX, PMAX], [1, PMAX], [(SGB + 1) * PMAX, 2 * NKG]],
                                      offset=SGB * PMAX), axis=(2,))
        pa = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pa, data=Qh["amr"][0:1, :], engine=T)
        nisa.tensor_scalar(dst=Qh["scol"], data=pa, op0=nl.multiply, operand0=INV_RANGE, op1=nl.maximum,
                           operand1=S_FLOOR, engine=V)
        nisa.reciprocal(dst=Qh["sT"][:, 0:1], data=Qh["scol"])
        nisa.activation(dst=Qh["invT"], op=nl.copy, data=onesf, scale=Qh["sT"][:, 0:1])
        pi = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pi, data=Qh["invT"], engine=T)
        for pk in range(2 * NKG):  # the slices' h^T blocks x 1/s_h[row] -> e4m3, in ib order
            nisa.tensor_tensor(dst=Qh["hq"][:, pk * SGB:(pk + 1) * SGB, :],
                               data1=hc[:, pk * (SGB + 1):pk * (SGB + 1) + SGB, :],
                               data2=pi.expand_dim(1).broadcast(1, SGB), op=nl.multiply, engine=V)

    def dn_rows_pc(e, k, panel=panel, hc=None, hn=None):
        """i15-gpu plan 1: `dn_rows` (hkeep, pair) on the FP8 panel. "wa": down slice 0 quantizes each tile's h^T
        (`quant_h`) and stores the e4m3 h^T + its row scales to an HBM scratch by tile index (row t + 1); slices 1..
        load them back by one contiguous HWDGE read each (hqkeep: one quantization per tile); double-row matmuls over I,
        y = (psum x s_h[row]) x c[col] (ScalarE scale, VectorE channel multiply); "w": BF16 h^T, y = psum x c[col];
        then olds = old + y (one rounding)."""
        plane = hs[e % NSCR]
        hc = hT if hc is None else hc
        hn = hT if hn is None else hn
        csl = cs_of(panel)
        rd = wa and k > 0  # hqkeep: this slice reads the quantized h^T of slice 0

        def body(_):
            kernel_assert(hn is not hc, "hkeep runs the two-tile body only")
            Qc = hqs["a" if hc is hT else "b"] if wa else None
            Qn = hqs["a" if hn is hT else "b"] if wa else None
            if wa and rd:  # the next tile's e4m3 h^T + scales (both halves load at the top: a half of slack)
                nisa.dma_copy(dst=Qn["scol"], src=hq_ap("s", cq), dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=Qn["hq"], src=hq_ap("q", cq), dge_mode=hw, engine=nisa.engine.sync)
                hq_step()
            elif wa:  # slice 0: the next tile's h^T, quantized now (its chain overlaps this tile's matmuls), stored
                nisa.dma_copy(dst=hn, src=ht_ap(plane, cdh), dge_mode=hw, engine=nisa.engine.sync)
                ht_step(cdh)
                quant_h(hn, Qn)
                nisa.dma_copy(dst=hq_ap("s", cq), src=Qn["scol"], dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=hq_ap("q", cq), src=Qn["hq"], dge_mode=hw, engine=nisa.engine.sync)
                hq_step()
            elif hn is not hT:  # the next tile's h^T straight into hTb
                nisa.dma_copy(dst=hn, src=ht_ap(plane, cdh), dge_mode=hw, engine=nisa.engine.sync)
                ht_step(cdh)
            gather_rows(old, out, SD, idd_cur, vg, p * Hh + k * SD)  # this tile's output rows, the slice's columns
            write_back(k)
            nisa.tensor_copy(dst=idd_old, src=idd_cur)
            nisa.tensor_copy(dst=idd_cur, src=idd_nx)
            read_ids(idd_nx, cdn)
            step(cdn)
            for n in range(NCD):
                py = nl.ndarray((PMAX, DW), dtype=f32, buffer=nl.psum)
                if wa:
                    for j in range(IB // 2):
                        nisa.nc_matmul(dst=py, stationary=Qc["hq"][:, 2 * j:2 * j + 2, :],
                                       moving=panel.ap(pattern=[[PL, PMAX], [SD, 2], [1, DW]],
                                                       offset=2 * j * SD + n * DW),
                                       perf_mode=DR, accumulate=j > 0)
                    nisa.activation(dst=ytmp, op=nl.copy, data=py, scale=Qc["scol"])  # psum x s_h[row]
                    nisa.tensor_tensor(dst=ytmp, data1=ytmp, data2=csl[:, n * DW:(n + 1) * DW], op=nl.multiply,
                                       engine=V)
                else:
                    for ib in range(IB):
                        o = ib * SD + n * DW
                        nisa.nc_matmul(dst=py, stationary=hc[:, ib, :], moving=panel[:, o:o + DW], accumulate=ib > 0)
                    nisa.tensor_tensor(dst=ytmp, data1=py, data2=csl[:, n * DW:(n + 1) * DW], op=nl.multiply,
                                       engine=V)
                nisa.tensor_tensor(dst=olds[:, n * DW:(n + 1) * DW], data1=old[:, n * DW:(n + 1) * DW], data2=ytmp,
                                   op=nl.add, engine=V)
            if hn is hT and not wa:  # pair, second tile: the next pair's first tile, last in the body
                nisa.dma_copy(dst=hT, src=ht_ap(plane, cdh), dge_mode=hw, engine=nisa.engine.sync)
                ht_step(cdh)

        return body

    def write_back(k):
        """out[rows of idd_old, the slice's columns] <- olds (the tile whose old + y the last row iteration computed;
        -1 ids skipped)."""
        nisa.tensor_copy(dst=vo, src=idd_old)
        nisa.dma_copy(dst=out.ap(pattern=[[H, PMAX], [1, SD]], offset=p * Hh + k * SD, vector_offset=vo,
                                 indirect_dim=0),
                      src=olds, oob_mode=skip)

    # two trip registers, reused by every loop (weight loops / row loops alternate, so consecutive loops never share
    # one): each is reloaded from the slot's [1, 1] trip tile right before its loop
    regs = (nisa.register_alloc(), nisa.register_alloc())

    def run(j, body, reg):
        nisa.register_load(dst=reg, src=trip_sb[j])
        nl.fori_loop(0, reg, body)

    def run_w(j, body, reg):  # a weight phase: a 0/1-trip loop (round 18) or static code (static_weights)
        if static_weights:
            body(0)
        else:
            run(j, body, reg)

    def load_first():
        """The slot's first tile's x^T (and pc "wa": its row scales), stored by gate|up slice 0."""
        if wa:
            nisa.dma_copy(dst=sxa, src=sxs_ap(), dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=xT, src=xs_ap(), dge_mode=hw, engine=nisa.engine.sync)

    if dbuf:  # plan 16: the double-buffered panel and the peeled first tile (module docstring "Plan 16")
        run_dbuf(EL, NKG, NKD, panels, gu_first, gu_stream, gu_rows_pc if pc else gu_rows, dn_first, dn_stream,
                 dn_rows_pc if pc else dn_rows, transpose_rows,
                 write_back, scatter_h, hs, trip_sb, regs, idh_old if defer_h and not hkeep else None, idd_old, xT,
                 rows, hT, hrows, KB, IB, defer_h, early=dbuf == "early",
                 xk=(cx, load_first, first_ids, ids_cur, ids_nx, cg, cgn) if xkeep else None,
                 make_xT=make_xT,
                 pair=(xTb, hTb) if pair else None, pad=pair == "pad", peel2=peel2, lookahead=lookahead,
                 hk=(lambda: nisa.memset(dst=ch, value=0), ht_write) if hkeep else None)
        return (out, hs[0], hs[1], hs[2]) + ((xs,) if xkeep else ()) + ((sxs, hqh, hsc) if wa else ())
    for s in range(EL + 1):
        if s < EL:
            for k in range(NKG):
                run_w(s, gu_weights(s, k), regs[0])
                if defer_h:
                    nisa.memset(dst=idh_old, value=-1)  # nothing pending (an inactive slot's loop runs no iteration)
                run(EL + s, gu_rows(s, k), regs[1])
                if defer_h:
                    scatter_h(hs[s % NSCR], k, idh_old)  # the slice's last tile
            nisa.core_barrier(hs[s % NSCR], (0, 1))
        if s > 0:
            if s == 1 and not in_place:
                nisa.core_barrier(out, (0, 1))  # the init copy is complete before the first read-modify-write
            for k in range(NKD):
                nisa.memset(dst=idd_old, value=-1)  # nothing pending (an inactive slot's loops run no iteration)
                run_w(s - 1, dn_weights(s - 1, k), regs[0])
                run(EL + s - 1, dn_rows(s - 1, k), regs[1])
                write_back(k)  # the slice's last tile
    return out, hs[0], hs[1], hs[2]


def run_dbuf(EL, NKG, NKD, panels, gu_first, gu_stream, gu_rows, dn_first, dn_stream, dn_rows, transpose_rows,
             write_back, scatter_h, hs, trip_sb, regs, idh_old, idd_old, xT, rows, hT, hrows, KB, IB, defer_h,
             early=False, xk=None, pair=None, pad=False, peel2=False, lookahead=False, hk=None, make_xT=None):
    """Plan 16's phase sequence (`dbuf`). The phases are those of the static-weights kernel in the same order (per slot
    s: gate|up slices k of s, the core barrier of plane s % 3, then the down slices of slot s - 1); phase i uses panel
    i % 2. Per phase, one static block: the first tile's ids / rows and their transposes, the peeled first row
    iteration (the row body itself, traced once more as static code), then the NEXT phase's weight stream + dequant
    into the other panel (its last reader, phase i - 1's row loop, has ended); then the row loop over the remaining
    max(nt - 1, 0) tiles and the phase's tail (the last tile's deferred h scatter / write-back). Every value-producing
    instruction is the static-weights kernel's (the peeled iteration is iteration 0 of its loop), so the output is
    bitwise the same. `early`: the next phase's stream is issued first in the block (before the first tile's ids),
    else after the peeled iteration (program order only: the compiler's scheduler interleaves the block). `xk`
    (xkeep): gate|up slice 0 stores x^T per tile, slices 1.. load the first tile's x^T from the scratch (no rows gather,
    no transposes) and their rows loops prefetch it. `pair` ((xTb, hTb)): the remaining tiles run two per iteration
    (m >> 1 iterations of the two-tile body, then m & 1 of the one-tile body; m = max(nt - 1, 0)). `pad`: (m + 1) >> 1
    two-tile iterations and no odd-tile loop: an odd m's last iteration runs its second tile on the slot's sentinel
    (every id -1: its gathers / scatters skip; its first half's deferred h scatter / write-back happens as usual).
    `peel2` (i15 plan 6, with pad): the static block runs the two-tile body on tiles 0 and 1 (tile 1 the sentinel when
    nt <= 1) before the next phase's stream, and the loop runs (max(nt - 2, 0) + 1) >> 1 two-tile iterations (the
    trip tile max(nt - 2, 0) is computed in the kernel); every tile's instructions are ipq's in the same order.
    `hk` (i15 plan 35, hkeep: (reset ch, ht_write)): a gate|up phase starts its h^T counter at the dump row and its tail
    writes the last tile's h^T (no h scatter); a down phase's first tile's h^T is read by `dn_first` (no transposes)."""
    phases = []
    for s in range(EL + 1):
        if s < EL:
            phases += [("gu", s, k) for k in range(NKG)]
            phases.append(("bar", s, None))
        if s > 0:
            phases += [("dn", s - 1, k) for k in range(NKD)]
    work = [ph for ph in phases if ph[0] != "bar"]

    def stream(i, part=None):
        if i >= len(work):
            return
        kind, e, k = work[i]
        (gu_stream if kind == "gu" else dn_stream)(e, k, panels[i % 2], i, part)

    if lookahead:  # i15 plan 6: DMAs two phases ahead, dequant one ahead (phase i + 2's DMAs in block i)
        stream(0, "dma")
        stream(1, "dma")
        stream(0, "deq")
    else:
        stream(0)
    i = 0
    for kind, e, k in phases:
        if kind == "bar":
            nisa.core_barrier(hs[e % NSCR], (0, 1))
            continue
        pan = panels[i % 2]
        if lookahead:  # first in the block: phase i + 2's FP8 DMAs (into the ring half phase i's bytes left)
            stream(i + 2, "dma")
        elif early and i + 1 < len(work):
            stream(i + 1)
        if kind == "gu":
            if xk is not None and k > 0:
                cx, load_first, first_ids, ids_cur, ids_nx, cg, cgn = xk
                first_ids(e, ids_cur, ids_nx, cg, cgn)
                load_first()  # the slot's first tile's x^T, stored by slice 0
                nisa.memset(dst=cx, value=1)
            else:
                gu_first(e)
                if make_xT is not None:  # (i15-gpu plan 1: pc "wa" quantizes the rows; else the transposes)
                    make_xT(xT)
                else:
                    transpose_rows(xT, rows, KB)
                if xk is not None:
                    nisa.memset(dst=xk[0], value=0)
            if hk is not None:
                hk[0]()  # the h^T counter at the dump row (nothing pending)
            elif defer_h:
                nisa.memset(dst=idh_old, value=-1)
            mode = None if xk is None else ("r" if k > 0 else "w")
            body = gu_rows(e, k, pan, mode)
            if pair is not None:
                halves = (gu_rows(e, k, pan, mode, xT, pair[0]), gu_rows(e, k, pan, mode, pair[0], xT))
        else:
            nisa.memset(dst=idd_old, value=-1)
            dn_first(e, k)
            if hk is None:
                transpose_rows(hT, hrows, IB)
            body = dn_rows(e, k, pan)
            if pair is not None:
                halves = (dn_rows(e, k, pan, hT, pair[1]), dn_rows(e, k, pan, pair[1], hT))
        if peel2:  # tiles 0 and 1 (the second the sentinel when nt <= 1: nothing written for it)
            halves[0](0)
            halves[1](0)
        else:
            body(0)  # the peeled first tile (an inactive slot: its sentinel, every id -1, nothing written)
        if lookahead:
            stream(i + 1, "deq")
        elif not early and i + 1 < len(work):
            stream(i + 1)
        if pair is None:
            reg = regs[i % 2]  # consecutive loops never share a trip register
            nisa.register_load(dst=reg, src=trip_sb[2 * EL + e])  # max(nt_e - 1, 0)
            nl.fori_loop(0, reg, body)
        else:
            def pair_body(_, h=halves):
                h[0](0)
                h[1](0)

            reg = regs[i % 2] if pad else regs[1]  # consecutive loops never share a trip register
            nisa.register_load(dst=reg, src=trip_sb[3 * EL + e])  # m_e >> 1 / (m_e + 1) >> 1 two-tile iterations
            # (peel2: m_e = max(nt_e - 2, 0))
            nl.fori_loop(0, reg, pair_body)
            if not pad:
                nisa.register_load(dst=regs[0], src=trip_sb[4 * EL + e])  # m_e & 1: the odd tile
                nl.fori_loop(0, regs[0], body)
        if kind == "gu":
            if hk is not None:
                hk[1](hs[e % NSCR], k)  # the slice's last tile's h^T
            elif defer_h:
                scatter_h(hs[e % NSCR], k, idh_old)  # the slice's last tile
        else:
            write_back(k)  # the slice's last tile
        i += 1


def moe_fp8_prefill_ip(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Plan 4 (open run): round 18's kernel accumulating onto `sh` in place (no init copy out <- sh: ~0.86 ms per call
    at M 16384 on the kernel's one dynamic DMA queue, ops/moe.md "What is left"). Returns (sh, h0, h1, h2); every
    value-producing instruction is round 18's, so `out` is bitwise round 18's."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True)


def moe_fp8_prefill_ipw(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """`moe_fp8_prefill_ip` with static weight phases (no 0/1-trip loop and its exit barrier around each of the 54
    weight phases; an inactive slot streams its weights for nothing). Bitwise round 18's output."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True)


def moe_fp8_prefill_ipd(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """`moe_fp8_prefill_ipw` with the gate|up h scatter deferred by one iteration (`defer_h`). Bitwise round 18's
    output (the same value-producing instructions; only the scatter's issue point moves)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True)


def moe_fp8_prefill_ipx(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """`moe_fp8_prefill_ipd` with the weight DMAs split over the GpSimd and the Sync HWDGE queues (`split_wdma`)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True)


def moe_fp8_prefill_ipy(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Plan 16: `moe_fp8_prefill_ipx` with a double-buffered weight panel and each phase's first row tile peeled out of
    its loop, so the next phase's weight stream + dequant overlaps it (`dbuf`). Bitwise `_ipx`'s (and round 18's)
    output."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late")


def moe_fp8_prefill_ipye(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """`moe_fp8_prefill_ipy` with the next phase's weight stream issued first in each static block (`dbuf="early"`)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="early")


def moe_fp8_prefill_ipz(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Plan 16: `moe_fp8_prefill_ipy` keeping every tile's x^T across the gate|up slices (`xkeep`: stored once by slice
    0 to an HBM scratch, loaded back by slices 1..3). Bitwise `_ipx`'s output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True)


def moe_fp8_prefill_ipp(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Plan 16: `moe_fp8_prefill_ipz` with two row tiles per loop iteration (`pair`). Bitwise `_ipx`'s output.
    Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair=True)


def moe_fp8_prefill_ipq(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Plan 16: `moe_fp8_prefill_ipp` without the odd-tile loop (`pair="pad"`: an odd remainder's last two-tile
    iteration runs its second tile on the sentinel). Bitwise `_ipx`'s output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad")


def moe_fp8_prefill_ipr(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 6: `moe_fp8_prefill_ipq` with a two-tile pair peeled into each phase's static block (`peel2`: tile 1 the
    sentinel when the slot has <= 1 tile) and a 16-slot FP8 ring rotating over phases (`ring=16`: two phases' weight
    DMAs, ~144 KiB resident SBUF), so the next phase's stream + dequant overlaps two tiles' matmuls. Bitwise `_ipq`'s
    (and `_ipx`'s) output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16)


def moe_fp8_prefill_iprb(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 30: `moe_fp8_prefill_ipr` on a BF16 shared partial `sh` (in place): the down phase's read-modify-write
    tiles `old` / `olds` are bf16, VectorE adds the fp32 PSUM y onto the bf16 old row in fp32 and rounds once to bf16
    per (row, local slot) touch; every other instruction is `_ipr`'s. Returns (sh, h0, h1, h2, xs), sh bf16."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16)


def moe_fp8_prefill_ipr12(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 6: `moe_fp8_prefill_ipr` with a 12-slot FP8 ring (`ring=12`, ~136 KiB resident SBUF: the fallback if a
    region does not compile with 16). Bitwise `_ipq`'s output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=12)


def moe_fp8_prefill_ips(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 6 follow-up: `moe_fp8_prefill_ipr` (two tiles peeled, 16-slot ring) with the FP8 weight DMAs issued two
    phases ahead and the dequant one phase ahead (`lookahead`): a static block's stream and dequant overlap instead of
    chaining. Bitwise `_ipq`'s output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16,
                           lookahead=True)


def moe_fp8_prefill_ipsq(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 6 follow-up: `moe_fp8_prefill_ipq` (one tile peeled) with a 16-slot ring and the weight DMAs two phases
    ahead (`lookahead`). Bitwise `_ipq`'s output. Returns (sh, h0, h1, h2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", ring=16, lookahead=True)


def moe_fp8_prefill_iprh(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 35: `moe_fp8_prefill_ipr` with the h exchange kept as h^T (`hkeep`: each gate|up tile transposes its h
    columns once and stores them to an HBM h^T scratch by tile index; both down slices read a tile's h^T back with one
    contiguous HWDGE read instead of the h rows gather + 16 transposes). Bitwise `_ipr`'s output. Returns (sh, hT0,
    hT1, hT2, xs)."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise); hkeep
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16,
                           hkeep=True)


def moe_fp8_prefill_iprbh(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """i15 plan 35: `moe_fp8_prefill_iprb` (BF16 shared partial in place) with the h exchange kept as h^T (`hkeep`, as
    `_iprh`). Bitwise `_iprb`'s output. Returns (sh, hT0, hT1, hT2, xs), sh bf16."""
    # plan 19: the core reads w_gu in [128 x 4 KiB] tiles (GU_R kb rows). The NKI compile cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise); hkeep, bf16
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16,
                           hkeep=True)


def moe_fp8_prefill_iprbq(x, sh, aff, w_gu, w_gu_c, w_dn, w_dn_c, tok, trips):
    """i15-gpu plan 1: `moe_fp8_prefill_iprbh` (BF16 shared partial in place, h^T kept) on per-output-channel FP8
    experts with e4m3 rows (`pc="wa"`: one dynamic scale per token row for x and h, double-row FP8 TensorE matmuls,
    row scale x channel scale applied once on the PSUM evacuation; `moe_pc`). w_gu_c [E_L, 2I] / w_dn_c [E_L, H] fp32
    channel scales. Returns (sh, hT0, hT1, hT2, xs, sxs), sh bf16."""
    # i15-gpu plan 1: pc "wa" (FP8 panels read from the [128 x 4 KiB] GU_R gate|up tiles, e4m3 x^T / h^T, double-row
    # matmuls, channel scales); the NKI compile cache
    # keys an entry point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_c, w_dn, w_dn_c, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16,
                           hkeep=True, pc="wa")


def moe_fp8_prefill_iprbw(x, sh, aff, w_gu, w_gu_c, w_dn, w_dn_c, tok, trips):
    """i15-gpu plan 1: `moe_fp8_prefill_iprbq` with BF16 rows (`pc="w"`: the FP8 panel read by TensorE as the moving
    operand against BF16 x^T / h^T, every K block in one PSUM group, psum x c[col]): the W-only arm of the plan's
    microbench. Returns (sh, hT0, hT1, hT2, xs), sh bf16."""
    # i15-gpu plan 1: pc "w" (FP8 panels from the GU_R gate|up tiles, BF16 stationaries, channel scales); the NKI compile
    # cache keys an entry
    # point by ITS OWN source only, so a core change must also change this text (stale NEFFs otherwise)
    return moe_fp8_prefill(x, sh, aff, w_gu, w_gu_c, w_dn, w_dn_c, tok, trips, in_place=True, static_weights=True,
                           defer_h=True, split_wdma=True, dbuf="late", xkeep=True, pair="pad", peel2=True, ring=16,
                           hkeep=True, pc="w")
