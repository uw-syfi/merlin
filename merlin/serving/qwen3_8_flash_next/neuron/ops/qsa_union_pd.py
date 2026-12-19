"""The P/D prefill engine's sparse QSA prefill back over 10-row tile unions (plan 45): glue, launches, the host
oracle, the startup self-test and the bench's mask generators.

`qsa_union_pd_nki` holds the kernels (see its docstring): plan 19's union prep, a per-program flat trip stream with the
selection as a per-trip 0 / 1 tile (`qsa_union_plan_pd`) and the attention (`qsa_union_attn_pd`), whose trip adds
the mask into the Q.K^T PSUM group with a K = 11 matmul. Numerics are the masked scan's (`qsa_sharded_masked_nki`):
bf16 Q.K^T / P.V operands, fp32 PSUM and statistics (visible logits bitwise the scan's), p rounded to bf16 at the
running max, online softmax per KT-key trip, and the same (o, m, l) contract written in the scan's layout, merged by
the unchanged `qsa_sharded._merge`.

Layout: one KV head of 12 query heads per rank, its context split over `shards` ranks (kv_shards; the P/D prefill
engine runs TP4 with shards 2, the colocated AGENTX_2CHIP TP8 with shards 4). Local group lg of shard s is global
group (lg // 8) 8 shards + 8 s + lg % 8. `shards` defaults to `qsa_sharded.KV_SHARDS` (what the engine's module
runs with); the kernels take it as a static shape.

PD_BACK = "union" is the back the stage-2 dispatch would serve ("scan": the masked scan, the named control).
Positions of a chunk are consecutive (prefill: start + arange(T)), which the per-tile position base relies on.

Two key halves (plan 60): the prep packs a slot as (g << 10) | word < 2^24, so one kernel pass takes at most MAX_NL =
2^14 local groups (131,072 tokens at kv_shards 2). A context of 2 MAX_NL groups (the 262,144 bucket) runs the unchanged
kernels once per key half at the one-pass shapes of C / 2 (`union_half_outputs`) and joins the two partial states
exactly (`merge_halves`); a row with nothing visible in half 1 (every row at position < C / 2) keeps its half-0
(o, m, l) bit for bit, which is the C / 2 bucket's one-pass result on the same rows. On the device the halves run in
regions of their own (the split form: half 0's kernels, then half 1's with the join; j231 / j235): two kernel sets at
identical shapes in one region share storage.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import gdn as G
from . import qsa as Q
from . import qsa_sharded as S

PD_BACK = "union"       # "union": these kernels; "scan": the masked scan (control)
PD_KT = 1024            # keys per trip (1024 or 2048)
PD_BARRIER = True       # union_partials: o / m / l through NKI HBM copies (`union_attn_outputs`; j177)
PD_OUT_BARRIER = True   # union_back: its output through an NKI HBM copy (the region stays bound-check free; round 2)
# the attention's served variant: "pe" (batched K / V row gathers + TensorE K^T) or "full" (K^T by indirect DMA
# transposes: j193 6.07 vs 5.46 ms at 2048 x 100k, its compute-only form no faster, so not served);
# QSA_UNION_PD_VARIANT overrides it
PD_VARIANT = os.environ.get("QSA_UNION_PD_VARIANT", "pe")
TR, HQ, PR, D = 10, 12, 120, 256
MF, KMAX = 4, 5136      # qsa_union_pd_nki.MF / KMAX
BIG, PADROW = 2.0 ** 22, (1 << 24) - 1  # qsa_union_pd_nki.BIG (unselected group bias) / PADROW
RINGS = {1024: 4, 2048: 2}   # qsa_union_pd_nki.RINGS: trips per iteration by KT
KERNELS = ("qsa_union_prep_pd", "qsa_union_plan_pd", "qsa_union_attn_pd")
VARIANTS = {"full": 1, "nodma": 2, "gather": 3, "slots": 4, "pe": 5}  # qsa_union_attn_pd's variant shape [b, v]
# the attention's store form (variant shape [b, v]; every trip stores, non-final trips to a sink row past the tiles,
# every DMA at oob_mode error, except r3 / gskip): "syncpk" (served) a sink row per program, m / l as one transposed
# [2, 120] tile, the sync queue (j205: union back K1024 7.32 ms at 2048 x 100k); "act" = syncpk from the Activation
# queue (j205: the hang's sequence clean twice, 7.74 ms); "actel" = act with m / l per element (10.6 ms); "sink"
# one shared sink row, m / l per element, the sync queue (f26c446: j200 runs the hang's sequence clean, union back
# K1024 13.3 ms at 2048 x 100k); "r3" the kernels as j193 - j198 ran them (non-final stores skipped out of bounds at
# row NTP, gathers at oob_mode skip: the round-3 hang's control, never served); "gskip" sink with the gathers at
# oob_mode skip (never served); QSA_UNION_PD_OOB overrides it for every attention build of the process
OOB_FORMS = {"sink": 1, "r3": 2, "gskip": 3, "act": 4, "actel": 5, "syncpk": 6}
PD_OOB = os.environ.get("QSA_UNION_PD_OOB", "syncpk")
MAX_NL = 1 << 14        # local groups per kernel pass: the prep's packed slot (g << WBITS) | word < 2^24 (WBITS 10)
# How `pad_rows_unselected` forms its per-row pad flag (the masked_fill itself is the same in both, so the masked bias
# is bit for bit the same): "wt" compares positions viewed [W, Tw] with seq_end [W, 1]; "rows" gathers each row's
# seq_end by its window index (arange(T) // Tw) and compares [T] with [T]. At W 4 (plan 70's chunk back) neuronx-cc
# tiles "wt"'s masked_fill of gb [2048, 16384] bf16 on 4 SBUF partitions (the predicate's W axis): its 64 MiB load and
# 64 MiB store run at 13-22 GB/s, 8.3 ms per mask by the compiler's DMA estimate (6 ms measured in j299's profile: the
# 262k back 23.4 ms per QSA layer, two masks, vs 11.4 unmasked in j289); "rows" gets 128-partition tiles, 0.48 ms.
# W 1 (the window back) is tiled on 128 partitions either way (0.12 ms: j291's +0.6 ms per step). The engine reads it
# when it builds its regions; FLASHNEXT_PAD_MASK_FORM=rows serves the row form (read at import, so the supervisor
# and its ranks agree).
PAD_MASK_FORM_ENV = "FLASHNEXT_PAD_MASK_FORM"
PAD_MASK_FORMS = ("wt", "rows")
PAD_MASK_FORM = os.environ.get(PAD_MASK_FORM_ENV, "wt")
if PAD_MASK_FORM not in PAD_MASK_FORMS:
    raise ValueError(f"{PAD_MASK_FORM_ENV}={PAD_MASK_FORM!r}: one of {PAD_MASK_FORMS}")


# the prep's (core barrier, program-1 delay) forms (qsa_union_pd_nki.PREP_BARRIER / PREP_DELAY_OPS): (True, 0) is
# what qsa_union_prep_pd serves; the others are plan 62's controls (no barrier: Job D's prep; delay: test-only skew)
PREP_FORMS = ((True, False), (False, False), (True, True), (False, True))
PREP_FORM = None  # (barrier, delayed) for union_kernels(): None the served prep; the tail diagnosis sets its control


def _make_kernels():
    """({name: wrap_nki(nki.jit()(kernel))}, {(barrier, delay): the prep variant's}); empty on a CPU-only host. Built at
    import time (defining an nki.jit kernel while dynamo traces fails)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_union_pd_nki as UK
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}, {}
    preps = {}
    for b, d in PREP_FORMS:
        dly = UK.PREP_DELAY_OPS if d else 0
        preps[(b, d)] = wrap_nki(nki.jit()(UK.prep_variant(UK.PREP_LOOKUP, barrier=b, delay=dly)))
    return {n: wrap_nki(nki.jit()(getattr(UK, n))) for n in KERNELS}, preps


_JIT, _PREP_JIT = _make_kernels()


def union_kernels(grid: int = 2, prep=None) -> dict:
    """{name: launcher on the LNC2 grid} of the device kernels. prep (barrier, delayed) or PREP_FORM: the prep
    kernel's variant (`PREP_FORMS`, built at import) in place of the served qsa_union_prep_pd."""
    if not _JIT:
        raise RuntimeError("qsa_union_pd: the NKI kernels need nki and libtorch_neuronx_lite (device image)")
    K = {n: k[grid] for n, k in _JIT.items()}
    prep = prep if prep is not None else PREP_FORM
    if prep is not None:
        K["qsa_union_prep_pd"] = _PREP_JIT[(bool(prep[0]), bool(prep[1]))][grid]
    return K


# ----------------------------------------------------------------------------- geometry (mirrors the kernel file)
def prep_geometry(T: int, NL: int):
    """`qsa_union_pd_nki.prep_geometry` without importing nki: (NT, NTP, K, RT)."""
    NT = (T + TR - 1) // TR
    NTP = NT + NT % 2
    K = min(NL, KMAX)
    return NT, NTP, K, 4 * ((K + 511) // 512 + 1)


def plan_geometry(NTP: int, RT: int, U: int, NSUB: int):
    """`qsa_union_pd_nki.plan_geometry`: (NJ, TMX, NIT, KF)."""
    NJ = NTP // 2
    TMX = RT // NSUB
    nit = (NJ * (TMX - 1) + U - 1) // U + 3
    KF = (nit * U + 127) // 128 * 128
    return NJ, TMX, KF // U, KF


def geom_arg(shards: int, kt: int, device):
    """The plan kernel's static shape operand [shards, U, NSUB] (contents unused)."""
    return torch.zeros(shards, RINGS[kt], kt // 512, dtype=torch.int32, device=device)


def variant_arg(variant: str, device, oob: str | None = None):
    """The attention's static shape operand [b, v] (contents unused): b the out-of-bounds form (`OOB_FORMS`, None:
    PD_OOB), v the variant (`VARIANTS`)."""
    return torch.zeros(OOB_FORMS[oob or PD_OOB], VARIANTS[variant], dtype=torch.int32, device=device)


# ----------------------------------------------------------------------------- local addressing for any shard count
def local_group_ids_ks(n_local: int, shard, shards: int, device="cpu"):
    lg = torch.arange(n_local, device=device)
    return (lg // 8) * (8 * shards) + shard.view(1).long().to(device) * 8 + lg % 8


def local_positions_ks(n_tok: int, shard, shards: int, device="cpu"):
    lt = torch.arange(n_tok, device=device)
    j = (lt // Q.BLOCK_SIZE) * shards + shard.view(1).long().to(device)
    return j * Q.BLOCK_SIZE + lt % Q.BLOCK_SIZE


def open_group_local_ks(positions, shard, shards: int):
    """positions [B, Tq] -> fp32 [B, Tq, 1]: the row's open group as a local index on this shard, -1 when another
    shard owns it (`qsa_sharded.open_group_local` for any shard count)."""
    gid = (positions.long() + 1) // Q.RATIO
    og_local, owner = (gid // (8 * shards)) * 8 + gid % 8, (gid // 8) % shards
    mine = owner == shard.view(1, 1).long().to(owner.device)
    return torch.where(mine, og_local, torch.full_like(og_local, -1)).to(torch.float32)[..., None]


def group_bias_ks(sel, positions, shard, shards: int):
    """bool [Tq, NL] selection (complete visible groups) -> the front's group bias [Tq, NL] bf16 (0 selected or the
    row's open group on its owner, else GROUP_BIAS)."""
    Tq = sel.shape[0]
    return S.group_bias(sel.view(1, Tq, -1), open_group_local_ks(positions.view(1, Tq), shard, shards))[0]


# ----------------------------------------------------------------------------- glue and launches
def union_glue(q12, lbt, positions, gmask, shard, shards: int | None = None, k_scale: float = 1.0):
    """The kernels' torch operands for q12 [Tq, 12, D] (the KV head's gathered q), lbt [1, LB], positions [1, Tq]
    (consecutive) and gmask (bool group mask or the front's group bias): gb [Tq, NL] bf16, lbt [1, LB] int32, q
    [NTP, 120 * 256] bf16 (scaled by k_scale/16, zero rows past Tq; tile t = rows 10 t .. 10 t + 9) and pbase [1, 1]
    fp32 (prel of row 0: position - 32 * shard)."""
    shards = shards or S.KV_SHARDS
    Tq, H, Dh = q12.shape
    NL = lbt.shape[-1] * 8
    _, NTP, _, _ = prep_geometry(Tq, NL)
    if gmask.dtype == torch.bool:
        gmask = S.group_bias(gmask.reshape(1, Tq, NL), open_group_local_ks(positions.view(1, Tq), shard, shards))
    gb = gmask.reshape(Tq, NL).to(torch.bfloat16)
    qs = (q12 * (k_scale / math.sqrt(Dh))).to(q12.dtype)                 # 1/16: exact in bf16 when k_scale == 1.0
    pad = NTP * TR - Tq
    if pad:
        qs = torch.cat([qs, torch.zeros(pad, H, Dh, dtype=qs.dtype, device=qs.device)], 0)
    p0 = positions.reshape(-1)[:1].to(torch.int32)
    pbase = (p0 - shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE).to(torch.float32).view(1, 1)  # exact (< 2^24)
    return gb.contiguous(), lbt.reshape(1, -1).to(torch.int32).contiguous(), qs.reshape(NTP, PR * Dh), pbase


def union_attn_outputs(o, m, l, Tq: int, barrier: bool = PD_BARRIER):
    """The attention's o [NTP + s, 120 * 256], m, l [NTP + s, 120] (s sink rows) -> o [Tq, 12, D], m, l [Tq, 12]: dense
    prefixes.
    barrier (device): each through an NKI HBM->HBM copy (`gdn.fusion_barrier`), so the merge reads dense buffers.
    j177: without it neuronx-cc fused the merge's reads of the prefix views into per-element DMA (union_merge
    11.0 ms at T 2048, the scan's merge <= 0.8 ms), and the union back region (kernels + merge in one NEFF) hung
    on every rank (execution timeout); plan 23's j138 / 89cbbef the same."""
    o, m, l = o.view(-1, HQ, D)[:Tq], m.view(-1, HQ)[:Tq], l.view(-1, HQ)[:Tq]
    if barrier and G._HBM_COPY is not None and o.device.type != "cpu":
        o, m, l = (G.fusion_barrier(t) for t in (o, m, l))
    return o, m, l


def pad_rows_unselected(gb, positions, seq_end, form: str | None = None):
    """Plan 62 (g): gb [T, NL] (the union operands' group bias: 0 selected, else GROUP_BIAS) with every PAD row --
    position >= its window's seq_end (`Engine._window_inputs`: positions start + arange, the n_valid real rows
    first) -- selecting nothing, its open group included (GROUP_BIAS on the whole row). positions [T] or [1, T]: W
    windows of T / W consecutive rows each; seq_end [W] (W = 1: one window; plan 70's chunk back: W windows).

    A tile's union is the union of its 10 rows' groups, sorted by the rows' bit words, and cut into trips of KT
    keys. Without this, the pad rows that share the last real row's tile set that union's order and trip split, so
    the tile's real rows' per-trip maxima and bf16 p rounding follow what the pads select. Pads sit past the
    request (positions seq_end .. start + T - 1) and see groups whose block-table entries are NULL. The prefill
    pool sends every discarded write to NULL (kv_sink off), so those groups' contents, and the pads' selections,
    vary run to run. That is j244 / j254 / j262 - j270's in-context difference. In the simulator, other pad
    selections change only that tile's real rows (a 31-row tail: row 30, rel ~1.7e-3) and leave every other row
    bitwise. With the mask, every real row's union is its tile's real rows' alone, so its output is bitwise
    independent of anything a pad row selects.

    A pad-only tile has an empty union. It gets one padding trip (the plan's max(ceil(ucnt / SPT), 1)) and ends with
    o = l = 0, m = NEG (the empty-tile contract). n_iter, one value that both programs read, stays >= 1, so both
    LNC2 programs still run the same trip count.

    form (None: PAD_MASK_FORM): how the per-row flag is formed, "wt" ([W, Tw] against [W, 1]) or "rows" (each row's
    seq_end gathered by its window index, [T] against [T]). The flags are the same integers compared, so the two
    forms' outputs are bit for bit equal; only the compiled layout differs (PAD_MASK_FORM)."""
    T = gb.shape[0]
    W = seq_end.numel()
    if (form or PAD_MASK_FORM) == "rows":
        widx = torch.arange(T, device=positions.device) // (T // W)
        pad = positions.reshape(T) >= seq_end.reshape(W).to(positions.dtype).index_select(0, widx)
    else:
        pad = positions.reshape(W, T // W) >= seq_end.reshape(W, 1).to(positions.dtype)
    return gb.masked_fill(pad.reshape(T, 1), S.GROUP_BIAS)


def pad_mask_self_test(device, T: int, W: int, NL: int, compile_fn=None, log=print, seed: int = 6271) -> dict:
    """Device check of `pad_rows_unselected`'s forms at the chunk back's shape (T rows = W windows, NL groups: the
    widest the engine masks, full width before a key-half split): a bias of 0 / GROUP_BIAS / -0.0 entries, windows at
    distinct depths with a full window, 31- / 7-row tails and an all-pad window (W > 1), each form compiled in a region
    of its own -> its output bit for bit the host's "wt" mask. Raises RuntimeError naming the form and the first
    differing rows; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    Tw = T // W
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(0, 1000, (T, NL), generator=g, dtype=torch.int16)
    z, big, nz = (torch.tensor(x, dtype=torch.bfloat16) for x in (0.0, S.GROUP_BIAS, -0.0))
    gb = torch.where(r < 5, nz, torch.where(r < 20, z, big))                     # -0.0 copied bit for bit
    starts = [7 + 4099 * w for w in range(W)]
    n = ([Tw] + [31, 7, 0] * W)[:W] if W > 1 else [31]
    pos = torch.cat([torch.arange(s, s + Tw, dtype=torch.int64) for s in starts])
    seq = torch.tensor([s + k for s, k in zip(starts, n)], dtype=torch.int64)
    want = pad_rows_unselected(gb, pos, seq, form="wt")
    bits = lambda t: t.contiguous().view(torch.int16)  # noqa: E731
    stats = {}

    def f_wt(gb_, pos_, seq_):
        return pad_rows_unselected(gb_, pos_, seq_, form="wt")

    def f_rows(gb_, pos_, seq_):
        return pad_rows_unselected(gb_, pos_, seq_, form="rows")

    dg, dp, ds = gb.to(device), pos.to(device), seq.to(device)
    for form, fn in (("wt", f_wt), ("rows", f_rows)):
        got = cf(fn)(dg, dp, ds).cpu()
        if not torch.equal(bits(got), bits(want)):
            bad = (bits(got) != bits(want)).any(-1).nonzero().view(-1)
            raise RuntimeError(f"pad mask self-test failed (form {form!r}, T {T} = {W} x {Tw}, NL {NL}, real rows {n}):"
                               f" {bad.numel()} rows differ from the host's mask (first {bad[:8].tolist()})")
        stats[form] = "bitwise"
    log(f"pad mask self-test passed (T {T} = {W} x {Tw}, NL {NL}, real rows {n}): {stats}")
    return stats


def union_kernel_outputs(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards: int | None = None,
                         kt: int = PD_KT, kernels=None, variant: str | None = None, oob: str | None = None,
                         seq_end=None, k_scale: float = 1.0):
    """glue + prep + plan + attention: the kernel's o [NTP + s, 120 * 256], m, l [NTP + s, 120] (fp32; rows past Tq
    of tiles 0 .. NTP - 1 empty: m = NEG, l = o = 0; rows NTP .. the kernel's sink rows, garbage: s = 2 for the
    per-program forms act / actel / syncpk, 1 for sink / gskip, 0 for r3) for q12 [Tq, 12, D]. seq_end [1] (plan 62
    (g), `pad_rows_unselected`): rows at positions >= seq_end select nothing; None: every row as given."""
    shards = shards or S.KV_SHARDS
    K = kernels or union_kernels()
    gb, lb, qx, pbase = union_glue(q12, lbt, positions, gmask, shard, shards, k_scale=k_scale)
    if seq_end is not None:
        gb = pad_rows_unselected(gb, positions, seq_end)
    rec, ucnt = K["qsa_union_prep_pd"](gb, lb)
    recG, metaF, Vf, n_iter = K["qsa_union_plan_pd"](rec, ucnt, pbase, geom_arg(shards, kt, q12.device))
    return K["qsa_union_attn_pd"](qx, k_pool, v_pool, recG, metaF, Vf, n_iter,
                                  variant_arg(variant or PD_VARIANT, q12.device, oob))


def union_partials(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards: int | None = None, kt: int = PD_KT,
                   kernels=None, variant: str | None = None, oob: str | None = None, seq_end=None):
    """The union kernels' per-shard partials (o [Tq, 12, D], m, l [Tq, 12], fp32) for q12 [Tq, 12, D]; variant
    (`VARIANTS`) "pe" (served: batched gathers + TensorE K^T), "full" (K^T by DMA transposes) or "slots" (per-slot
    gathers); oob the store form (`OOB_FORMS`, None: PD_OOB); seq_end: `union_kernel_outputs`'."""
    o, m, l = union_kernel_outputs(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards, kt, kernels, variant,
                                   oob, seq_end)
    return union_attn_outputs(o, m, l, q12.shape[0])


def union_back(q, cache, lbt, positions, gmask, shard, ag, rs, shards: int | None = None, kt: int = PD_KT,
               out_barrier: bool = PD_OUT_BARRIER, variant: str | None = None):
    """Sparse prefill back over tile unions, then the scan's fp32 LSE merge (`qsa_sharded._merge`, unchanged): the
    signature and output of `qsa_sharded.attention_masked_nki` plus `shards`. q [1, Tq, hl, D] -> [1, Tq, hl, D].

    The merge runs on the kernel's padded rows ((NTP + s) * 10 with the s sink rows: views of its outputs, no prefix
    slice for neuronx-cc to fuse into the merge's reads, so no o / m / l copies; the merge is row-wise, so the sinks'
    garbage stays in rows past Tq) and its output is cut to Tq. out_barrier (device): that
    output goes through an NKI HBM copy (`gdn.fusion_barrier`) so the caller's gate / o_proj cannot fuse with the
    merge's l division: fused, neuronx-cc lowers it with indirect memcpys and marks the NEFF
    `neff_feature_indirect_memcpy_bound_check` (not the hang's cause: j193 ran the fused region in a fresh process).
    The round-3 hang (the odd physical core stopping inside the attention with a sequencer BAD_OPCODE once the
    self-test and the bench pieces had run in the process: j177 / j182 / j193 / j198) is what the attention's sink
    row addresses: its o / m / l stores no longer skip out of bounds (qsa_union_pd_nki's module docstring)."""
    B, Tq, hl, Dh = q.shape
    assert B == 1, "prefill: one request chunk"
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = union_kernel_outputs(S._gather_q(q[0], ag), cache["k"], cache["v"], lbt, positions, gmask, shard,
                                   shards, kt, variant=variant, k_scale=ks)
    return union_merge(o, m, l, Tq, ag, rs, q.dtype, out_barrier, v_scale=vs).view(B, Tq, hl, Dh)


def half_operands(lbt, positions, gb, shards: int, half: int):
    """Key half `half` of a two-half context (NL = 2 NLh local groups, NLh <= MAX_NL): its block table columns
    lbt [1, LB] -> [:, :LB / 2] or [:, LB / 2:], its positions [1, Tq] (half 1: shifted by 32 shards LB / 2: its local
    block 0 is the shard's global block shards LB / 2, so every key position the plan kernel derives moves with the
    rows' positions, kpos(g) - prel unchanged; pbase may go negative, exact in fp32 for |values| < 2^24) and its group
    bias columns gb [Tq, NL] -> [:, :NLh] or [:, NLh:]. Only the plan kernel reads positions (pbase), the prep reads
    the bias and the block table. Half 0's operands are the C / 2 bucket's one-pass operands on the same rows."""
    LBh, NLh = lbt.shape[-1] // 2, gb.shape[-1] // 2
    assert lbt.shape[-1] % 2 == 0 and NLh <= MAX_NL, f"two key halves of {gb.shape[-1]} local groups: each <= {MAX_NL}"
    if half == 0:
        return lbt[:, :LBh], positions, gb[:, :NLh]
    return lbt[:, LBh:], positions - Q.BLOCK_SIZE * shards * LBh, gb[:, NLh:]


def union_half_outputs(q12, k_pool, v_pool, lbt, positions, gb, shard, half: int, shards: int | None = None,
                       kt: int = PD_KT, kernels=None, variant: str | None = None, oob: str | None = None,
                       seq_end=None):
    """One key half of the two-half back: `union_kernel_outputs` at the one-pass shapes of C / 2 on `half_operands`
    (gb: the group bias [Tq, NL] at full width, bf16) -> its padded o, m, l.

    On the device each half's kernel set runs in a compiled region of its own (the split form, plan 60): two kernel
    sets at identical shapes in one region (one NEFF) share storage: half 1's attention never wrote the o / m / l the
    region read (j225 / j231: group-bias bytes 0x4A804A80 there), with distinct entry names and artifacts too (j235,
    form one 0/8); a region per half passed every self-test on every rank (j231 da, j235 split 8/8).

    seq_end [1] (plan 62 (g)): `pad_rows_unselected` on the full-width bias at the rows' own positions, before the
    column split, so both halves see the same masked rows."""
    shards = shards or S.KV_SHARDS
    if seq_end is not None:
        gb = pad_rows_unselected(gb, positions.reshape(1, -1), seq_end)
    lb, pos, g = half_operands(lbt.reshape(1, -1), positions.reshape(1, -1), gb, shards, half)
    return union_kernel_outputs(q12, k_pool, v_pool, lb, pos, g, shard, shards, kt, kernels, variant, oob)


def union_half1_merged(q12, k_pool, v_pool, lbt, positions, gb, shard, o0, m0, l0, shards: int | None = None,
                       kt: int = PD_KT, kernels=None, variant: str | None = None, oob: str | None = None,
                       seq_end=None):
    """Half 1's kernels and the exact join with half 0's padded (o0, m0, l0) (`merge_halves`): the second region of
    the split form (one kernel set; half 0's outputs are region inputs). seq_end: `union_half_outputs`'."""
    return merge_halves(o0, m0, l0, *union_half_outputs(q12, k_pool, v_pool, lbt, positions, gb, shard, 1, shards,
                                                        kt, kernels, variant, oob, seq_end))


def union_kernel_outputs_halves(q12, k_pool, v_pool, lbt, positions, gmask, shard, shards: int | None = None,
                                kt: int = PD_KT, kernels=None, variant: str | None = None, oob: str | None = None,
                                seq_end=None):
    """`union_kernel_outputs` over a context of NL = 2 NLh local groups, NLh <= MAX_NL (the 262,144 bucket at
    kv_shards 2), by two passes of the unchanged kernels at the one-pass shapes of C / 2 (`union_half_outputs`),
    joined by `merge_halves`; as ONE function: the host / simulator composition and the diagnostics' "one" form.
    Never compile it as one device region (`union_half_outputs`: the halves share storage there, j231 / j235); the
    engine serves the split form (`qsa_sharded.prefill_back_h0` / `_h1`, a region per half).

    The group bias is built at full width first (from a bool mask: with the row's open group, as `union_glue`), then
    split by columns (`half_operands`). Half 0's call is the C / 2 bucket's one-pass call on the same rows: the same
    operands at the same shapes. A row with no visible key in half 1 (l1 = 0: every row at position < C / 2, whose
    selection and open-group tail lie in half 0) keeps half 0's (o, m, l) bit for bit (`merge_halves`). A shallow
    tile's half 1 has an empty union: one padding trip per tile (V = 0), written m = NEG, l = o = 0.

    -> o [NTP + s, 120 * 256], m, l [NTP + s, 120] (fp32, the padded rows of `union_kernel_outputs`)."""
    shards = shards or S.KV_SHARDS
    Tq = q12.shape[0]
    NL = lbt.shape[-1] * (Q.BLOCK_SIZE // Q.RATIO)
    if gmask.dtype == torch.bool:
        gmask = S.group_bias(gmask.reshape(1, Tq, NL), open_group_local_ks(positions.view(1, Tq), shard, shards))
    gb = gmask.reshape(Tq, NL).to(torch.bfloat16)
    h0 = union_half_outputs(q12, k_pool, v_pool, lbt, positions, gb, shard, 0, shards, kt, kernels, variant, oob,
                            seq_end)
    return union_half1_merged(q12, k_pool, v_pool, lbt, positions, gb, shard, *h0, shards, kt, kernels, variant, oob,
                              seq_end)


def merge_halves(o0, m0, l0, o1, m1, l1):
    """Exact fp32 join of two partial softmax states over disjoint key sets, the kernels' (o, m, l) per (row, head):
    o [N, 120 * 256], m, l [N, 120] (the algebra of the cross-shard `qsa_sharded._merge`).

    Where l1 == 0 (half 1 saw no key: m1 = NEG, o1 = 0) the result is (o0, m0, l0) by a select, bit for bit; the exp
    computed beside it is discarded (for such a row it may be exp(0)). Else m = max(m0, m1): the side holding m is
    not scaled, the other is multiplied by exp(m_other - m) <= 1 in fp32 (0 for a side with no key: exp(NEG - m)).
    A row with no key in either half keeps m = NEG, l = o = 0 (half 0's)."""
    N = m0.shape[0]
    c = m0 >= m1
    m = torch.where(c, m0, m1)
    s = torch.exp(torch.where(c, m1 - m0, m0 - m1))
    l = torch.where(c, l0 + s * l1, s * l0 + l1)
    o0v, o1v, sv = o0.view(N, PR, D), o1.view(N, PR, D), s[..., None]
    o = torch.where(c[..., None], o0v + sv * o1v, sv * o0v + o1v)
    e = l1 == 0
    return torch.where(e[..., None], o0v, o).view(o0.shape), torch.where(e, m0, m), torch.where(e, l0, l)


def union_merge(o, m, l, Tq: int, ag, rs, dtype, out_barrier: bool = PD_OUT_BARRIER, v_scale: float = 1.0):
    """The kernel's padded o / m / l -> this rank's heads [Tq, hl, D] in dtype: `qsa_sharded._merge` on all of their
    rows ((NTP + s) * 10 with the s sink rows, views), cut to Tq, then (device, out_barrier) an NKI HBM copy
    (`union_back`)."""
    N = o.shape[0] * TR
    out = S._merge(m.view(N, HQ), l.view(N, HQ), o.view(N, HQ, D), ag, rs)[:Tq]
    if v_scale != 1.0:
        out = out * v_scale
    out = out.to(dtype)  # [Tq, hl, D]
    if out_barrier and G._HBM_COPY is not None and out.device.type != "cpu":
        out = G.fusion_barrier(out)
    return out


# ----------------------------------------------------------------------------- host oracle
def sparse_partials_ref(q12, Kf, Vf, gmask, positions, shard, shards: int, chunk: int = 64):
    """Host fp32 reference of one shard's sparse-prefill partials over the selected tokens only (`attention_masked`'s
    token mask for any shard count: the selected local groups whole, the row's open group as its causal tail on its
    owner), for q12 [Tq, 12, D], the rank's own K / V tokens Kf, Vf [S, D] (local order, fp32) and gmask (bool or
    the front's bias). -> m, l [Tq, 12], o [Tq, 12, D] (`qsa_sharded._partial`: p rounded to bf16 at the row's
    global max). Cost scales with the selection, not with S."""
    Tq = q12.shape[0]
    Sn = Kf.shape[0]
    NL = Sn // Q.RATIO
    pos = positions.reshape(Tq).long()
    og = open_group_local_ks(positions.view(1, Tq), shard, shards).view(Tq).long()
    og = torch.where(og < NL, og, torch.full_like(og, -1))
    gm = gmask.reshape(Tq, NL)
    sel = gm.clone() if gm.dtype == torch.bool else (gm == 0)
    rows = torch.arange(Tq)
    sel[rows[og >= 0], og[og >= 0]] = False                             # the open group: its tail below
    gpos = local_positions_ks(Sn, shard, shards)
    ms, ls, os_ = [], [], []
    for i in range(0, Tq, chunk):
        j = min(Tq, i + chunk)
        idx = []
        for r in range(i, j):
            g = sel[r].nonzero().flatten()
            t = (g[:, None] * Q.RATIO + torch.arange(Q.RATIO)[None, :]).flatten()
            if og[r] >= 0:
                tl = og[r] * Q.RATIO + torch.arange(Q.RATIO)
                t = torch.cat([t, tl[gpos[tl] <= pos[r]]])
            idx.append(t)
        W = max(1, max(len(t) for t in idx))
        I = torch.zeros(j - i, W, dtype=torch.long)
        M = torch.zeros(j - i, W, dtype=torch.bool)
        for k, t in enumerate(idx):
            I[k, :len(t)] = t
            M[k, :len(t)] = True
        m, l, o = S._partial(q12[i:j], Kf[I], Vf[I], M)
        ms.append(m), ls.append(l), os_.append(o)
    return S._cat(ms), S._cat(ls), S._cat(os_)


UNION_TOL = {"rel_l2": 3e-3, "m_abs": 1e-3, "l_rel": 1e-3}
HALF_TOL = {**UNION_TOL, "rel_l2": 1e-3}  # the two-half back against the host fp32 reference (plan 60)
WINDOWS_TOL = 1e-2  # rel-L2 of the served window region's merged output (bf16) against the host (`_windows_check`)


def partials_stats(o, m, l, ro, rm, rl) -> dict:
    """Kernel partials (o, m, l) against reference ones: rel-L2 of o / l, max |m| and relative l error over rows with
    a key in the reference, rows without one, rows whose having a key differs."""
    ok = rl > 0
    on, kn = ro / rl.clamp_min(1e-30)[..., None], o / l.clamp_min(1e-30)[..., None]
    base = {"empty": int((~ok).sum()), "key_rows_differ": int(((l > 0) != ok).sum()),
            "finite": bool(torch.isfinite(kn).all())}
    if not bool(ok.any()):
        return {"rel_l2": 0.0, "m_abs": 0.0, "l_rel": 0.0, **base}
    return {"rel_l2": float((kn - on)[ok].norm() / on[ok].norm().clamp_min(1e-30)),
            "m_abs": float((m - rm)[ok].abs().max()), "l_rel": float(((l - rl) / rl.clamp_min(1e-30))[ok].abs().max()),
            **base}


def check_partials(o, m, l, ro, rm, rl, what: str, tol: dict | None = None) -> dict:
    """`partials_stats` against tol (None: UNION_TOL) plus the empty-row contract (m <= -1e28, l = o = 0); raises
    RuntimeError with both sides on a mismatch."""
    tol = tol or UNION_TOL
    st = partials_stats(o, m, l, ro, rm, rl)
    if not all(st[k] <= v for k, v in tol.items()) or not st["finite"] or st["key_rows_differ"]:
        bad = (~torch.isclose(o, ro, rtol=1e-2, atol=1e-2)).any(-1).nonzero()[:4].tolist()
        raise RuntimeError(f"qsa union pd self-test failed ({what}): {st}, tolerance {tol}; first bad (row, "
                           f"head) {bad}; kernel m {m.flatten()[:4].tolist()} l {l.flatten()[:4].tolist()}, reference "
                           f"m {rm.flatten()[:4].tolist()} l {rl.flatten()[:4].tolist()}")
    e = ~(rl > 0)
    if not (bool((m[e] <= -1e28).all()) and float(l[e].abs().sum()) == 0.0 and float(o[e].abs().sum()) == 0.0):
        raise RuntimeError(f"qsa union pd self-test failed ({what}, empty rows): kernel m {m[e][:4].tolist()}, |l| "
                           f"{float(l[e].abs().sum())}, |o| {float(o[e].abs().sum())}; reference m = -1e30, l = o = 0")
    return st


# ----------------------------------------------------------------------------- selections
def union_selection(positions, shard, NL: int, shards: int, seed: int = 7):
    """Adversarial causal group masks [Tq, NL] bool (the open groups not included: the bias adds them). Only complete
    visible groups (4 gid + 3 <= p) are selected, at most 512 per row. Tile 0 (rows 0-9): nothing (open groups only,
    rows whose open group is on another shard see nothing); tile 1: disjoint sets of up to 512 groups per row (the
    largest union, 10 x 512 when visible); tile 2: one 512-group set on every row; tile 3: a single group on every
    row; other rows by r % 6: 0 the most recent 512 visible groups, 1 a random 512, 2 a random 64, 3 nothing, 4 the
    first 8 and last 8 visible, 5 the previous row's."""
    g = torch.Generator().manual_seed(seed)
    Tq = positions.numel()
    pos = positions.reshape(Tq).long()
    gid = local_group_ids_ks(NL, shard, shards).long()                   # increasing in the local index
    nv = (4 * gid[None, :] + 3 <= pos[:, None]).sum(-1)                  # visible complete groups per row
    sel = torch.zeros(Tq, NL, dtype=torch.bool)
    ar = torch.arange(NL)
    for r in range(Tq):
        n = int(nv[r])
        if n == 0:
            continue
        t, k = divmod(r, 10)
        if t == 0:
            continue
        if t == 1:
            sel[r, ar[k::10][:512]] = True
        elif t == 2:
            sel[r, torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1))[:512]] = True
        elif t == 3:
            sel[r, n // 2] = True
        else:
            c = r % 6
            if c == 0:
                sel[r, max(0, n - 512):n] = True
            elif c == 1:
                sel[r, torch.randperm(n, generator=g)[:512]] = True
            elif c == 2:
                sel[r, torch.randperm(n, generator=g)[:64]] = True
            elif c == 4:
                sel[r, :min(8, n)] = True
                sel[r, max(0, n - 8):n] = True
            elif c == 5:
                sel[r] = sel[r - 1]
        sel[r, n:] = False
    return sel


def halves_selection(positions, shard, NL: int, shards: int, seed: int = 7):
    """`union_selection` with key-half cases for a context of NL = 2 NLh local groups (plan 60): tile 1's disjoint
    512-group sets (the largest union: 10 x 512 plus the open groups, up to 10 x 513) split between the halves, 256
    from each where half 1 has that many visible groups (else the rest from half 0); tile 4's rows select only half-1
    groups (512 random visible ones; nothing when none is visible), so half 1 holds a row's whole selection. Rows
    with nothing, open groups only, rows empty on the shard and selections spanning both halves (the first and last
    8 visible groups) come from `union_selection`."""
    sel = union_selection(positions, shard, NL, shards, seed)
    Tq = positions.numel()
    NLh = NL // 2
    pos = positions.reshape(Tq).long()
    gid = local_group_ids_ks(NL, shard, shards).long()
    nv = (4 * gid[None, :] + 3 <= pos[:, None]).sum(-1)
    ar = torch.arange(NL)
    g = torch.Generator().manual_seed(seed + 3)
    for r in list(range(10, min(Tq, 20))) + list(range(40, min(Tq, 50))):
        n = int(nv[r])
        sel[r] = False
        if r < 20:
            hi = ar[NLh + r - 10:max(n, NLh):10][:256]
            lo = ar[r - 10:min(n, NLh):10][:512 - len(hi)]
            sel[r, torch.cat([lo, hi])] = True
        elif n > NLh:
            sel[r, NLh + torch.randperm(n - NLh, generator=g)[:512]] = True
    return sel


def halves_cases(T: int, C: int):
    """(name, start, shard) of the two-half self-test at (T, C), C / 2 = H: chunks ending at H on shard 0 (the last
    row's open group is half 1's local group 0 there, with no visible token) and unaligned on shard 1 (shallow: every
    row bitwise the one-pass union of the C / 2 bucket), straddling H on both shards (shallow rows bitwise, the
    others against the reference, half 1's pbase negative), deep chunks ending at 11 C / 16 (180,224 at 262k) on
    shard 0 and 15 C / 16 (245,760) on shard 1, and one at the bucket's end on shard 1."""
    H = C // 2
    return (("shallow_s0", H - T, 0), ("shallow_s1", H - T - 1003, 1), ("straddle_s1", H - T // 2, 1),
            ("straddle_s0", H - T // 2 + 7, 0), ("deep_s0", 11 * C // 16 - T, 0), ("deep_s1", 15 * C // 16 - T, 1),
            ("end_s1", C - T, 1))


def _bits_i32(t):
    return t.contiguous().view(torch.int32)


def _halves_check(T: int, C: int, shards: int, run_h, run_1, dv, host, nblk: int, g, device, what: str) -> dict:
    """The two-half back at (T, C) on each `halves_cases` chunk with `halves_selection` masks: against the host fp32
    reference at HALF_TOL (no row differing in having a key; empty rows m = NEG, l = o = 0), and its rows at
    positions < C / 2 against the one-pass union of the C / 2 bucket on half 0's operands (run_1), bit for bit
    (o, m, l). Raises RuntimeError with both sides on a mismatch."""
    NL, LB = C // (Q.RATIO * shards), C // (Q.BLOCK_SIZE * shards)
    H = C // 2
    out = {}
    for i, (name, start, sh) in enumerate(halves_cases(T, C)):
        shard = torch.tensor([sh], dtype=torch.int64)
        pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
        lbt[0, 1::7] = lbt[0, 0]                                         # repeated blocks
        lbt[0, LB // 2 - 1] = lbt[0, LB // 2] = lbt[0, LB - 1] = nblk - 1  # the pool's last block at the halves' edges
        sel = halves_selection(pos, shard, NL, shards, seed=T + C + i)
        gb = group_bias_ks(sel, pos, shard, shards)
        q12 = (torch.randn(T, HQ, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
        Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
        Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
        rm, rl, ro = sparse_partials_ref(q12, Kf, Vf, gb, pos, shard, shards)
        del Kf, Vf
        bits = _pack_mask(gb == 0)
        qd, sd, pd = q12.to(device), shard.to(device), pos.to(device)
        o, m, l = (t.cpu() for t in run_h(qd, dv["k"], dv["v"], lbt.to(device), pd, bits.to(device), sd))
        st = check_partials(o, m, l, ro, rm, rl, f"{what}, two halves, {name} (start {start}, shard {sh})", HALF_TOL)
        rows = pos.view(T) < H
        st["shallow_rows"] = int(rows.sum())
        if bool(rows.any()):
            o1, m1, l1 = (t.cpu() for t in run_1(qd, dv["k"], dv["v"], lbt[:, :LB // 2].contiguous().to(device), pd,
                                                 bits[:, :NL // 16].contiguous().to(device), sd))
            diff = [int((_bits_i32(a[rows]) != _bits_i32(b[rows])).sum()) for a, b in ((o, o1), (m, m1), (l, l1))]
            st["shallow_bit_diff"] = sum(diff)
            if any(diff):
                bad = (_bits_i32(o[rows]) != _bits_i32(o1[rows])).any(-1).nonzero()[:4].tolist()
                raise RuntimeError(
                    f"qsa union pd self-test failed ({what}, two halves, {name}: rows at position < {H} not bitwise "
                    f"the one-pass union of the {H} bucket): differing elements o / m / l {diff}; first bad (row, head) "
                    f"{bad}; two halves m {m[rows].flatten()[:4].tolist()} l {l[rows].flatten()[:4].tolist()}, one "
                    f"pass m {m1[rows].flatten()[:4].tolist()} l {l1[rows].flatten()[:4].tolist()}")
        out[name] = st
    return out


def _windows_check(T: int, C: int, W: int, shards: int, run_w, dv, host, nblk: int, g, device, what: str) -> dict:
    """W windows of T rows at the one-pass shape (T, C) in one region (run_w: q [W, T, 12 / shards, D], block tables
    [W, LB], positions [W, T], selection bits [W, T, NL / 8], shard -> [W T, 12 / shards, D] in q's dtype): window w
    on its own block table, chunk (ending at C - (W - w) 1009, consecutive windows overlapping in depth as varlen
    windows of different requests do) and `union_selection`; each window against the host fp32 reference merged as
    the region merges (`qsa_sharded._merge`, the same stand-in collectives) within WINDOWS_TOL (the region's output
    is rounded to q's dtype; the partials' own tolerance is the one-pass check's), no row differing in having a key.
    A window whose kernels' outputs were shared with another window's differs by orders of magnitude (j225 / j231:
    rel-L2 14.9 or inf). Raises RuntimeError on a mismatch."""
    assert S.KV_SHARDS == shards, f"windows check: qsa_sharded's q gather / merge run at {S.KV_SHARDS} shards"
    NL, LB = C // (Q.RATIO * shards), C // (Q.BLOCK_SIZE * shards)
    hl = HQ // shards
    shard = torch.tensor([1], dtype=torch.int64)
    ag = lambda t: torch.cat([t] * shards, 0)  # noqa: E731 - the region's stand-ins
    rs = lambda t: t[: t.shape[0] // shards] * 1.0  # noqa: E731
    qs, lbts, poss, bitss, refs = [], [], [], [], []
    for w in range(W):
        start = C - T - (W - w) * 1009
        pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
        lbt[0, 1::7] = lbt[0, 0]                                         # repeated blocks
        lbt[0, LB // 2 + w] = nblk - 1                                   # the pool's last block
        sel = union_selection(pos, shard, NL, shards, seed=T + C + 31 * w)
        gb = group_bias_ks(sel, pos, shard, shards)
        q = (torch.randn(T, hl, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
        Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
        Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
        rm, rl, ro = sparse_partials_ref(S._gather_q(q, ag), Kf, Vf, gb, pos, shard, shards)
        del Kf, Vf
        refs.append(S._merge(rm, rl, ro, ag, rs))                       # [T, hl, D] fp32
        qs.append(q), lbts.append(lbt[0]), poss.append(pos[0]), bitss.append(_pack_mask(gb == 0))
    out = run_w(torch.stack(qs).to(device), dv["k"], dv["v"], torch.stack(lbts).to(device),
                torch.stack(poss).to(device), torch.stack(bitss).to(device), shard.to(device)).cpu().float()
    st = {}
    for w in range(W):
        y, r = out[w * T:(w + 1) * T], refs[w]
        rel = float((y - r).norm() / r.norm().clamp_min(1e-30))
        keys = int(((y.abs().amax((-1, -2)) > 0) != (r.abs().amax((-1, -2)) > 0)).sum())
        st[f"w{w}"] = {"rel_l2": rel, "key_rows_differ": keys}
        if not (rel <= WINDOWS_TOL) or keys:
            raise RuntimeError(f"qsa union pd self-test failed ({what}, window {w}): rel-L2 {rel:.3e} (tolerance "
                               f"{WINDOWS_TOL}), rows differing in having a key {keys}; device "
                               f"{y.flatten()[:4].tolist()}, host {r.flatten()[:4].tolist()}")
    return {"rel_l2": max(v["rel_l2"] for v in st.values()), "key_rows_differ": 0, "windows": st}


PAD_ROWS_CASES = (31, 7, 0)  # plan 62 (g): real rows of the partial window (31: j244's request 2 tail; 0: all pads)


def _pad_rows_check(T: int, C: int, shards: int, run, dv, host, nblk: int, g, device, what: str,
                    tol: dict | None = None) -> dict:
    """Plan 62 (g), the served pad mask (`pad_rows_unselected`) on one window of T rows at the one-pass shape (T, C)
    for each n in PAD_ROWS_CASES: n real rows (`union_selection`) and T - n pad rows. The pads get two different
    selections, A and B (~512 random visible groups per row, including groups past the real rows' end), and run
    takes (q12, k, v, lbt, pos, selection bits, shard, seq_end) -> o, m, l [T, 12, ...], with seq_end = start + n.
    - The real rows' o / m / l under B are bitwise those under A, so the real rows are pad-selection invariant.
    - They are bitwise the same kernels on the host-masked selection (every pad row GROUP_BIAS, seq_end start + T,
      so the device masks nothing): the reference no pad can move. The device mask is the host's.
    - They are within the host fp32 reference (`check_partials`, real rows).
    - Every pad row is empty: m <= -1e28, l = o = 0. n = 0 is the all-pad window, every tile empty.
    The split back (C > MAX_NL local groups) runs here through its two regions (half 0, then half 1 and the join),
    tol HALF_TOL; its rows sit at C - T - 517, deep in key half 1, so both halves' unions see the pads.
    Raises RuntimeError on a mismatch."""
    NL, LB = C // (Q.RATIO * shards), C // (Q.BLOCK_SIZE * shards)
    shard = torch.tensor([1], dtype=torch.int64)
    start = C - T - 517
    pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
    lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
    q12 = (torch.randn(T, HQ, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
    Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
    Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
    real_sel = union_selection(pos, shard, NL, shards, seed=T + C + 77)
    gid = local_group_ids_ks(NL, shard, shards).long()
    vis = 4 * gid[None, :] + 3 <= pos.view(T, 1)                         # complete visible groups per row

    def pads(seed):
        r = torch.rand(T, NL, generator=torch.Generator().manual_seed(seed))
        return vis & (r < 512.0 / vis.sum(-1, keepdim=True).clamp_min(1))

    pa, pb = pads(C + 1), pads(C + 2)
    dq, dl, dp, dsh = q12.to(device), lbt.to(device), pos.to(device), shard.to(device)

    def go(sel, n_end):
        gb = group_bias_ks(sel, pos, shard, shards)
        return [t.cpu() for t in run(dq, dv["k"], dv["v"], dl, dp, _pack_mask(gb == 0).to(device), dsh,
                                     torch.tensor([n_end], dtype=torch.int64).to(device))]

    stats = {}
    for n in PAD_ROWS_CASES:
        real = torch.arange(T).view(T, 1) < n
        A = go(torch.where(real, real_sel, pa), start + n)
        B = go(torch.where(real, real_sel, pb), start + n)
        gbm = pad_rows_unselected(group_bias_ks(torch.where(real, real_sel, pa), pos, shard, shards), pos,
                                  torch.tensor([start + n]))
        bits = _pack_mask(gbm == 0).to(device)
        R = [t.cpu() for t in run(dq, dv["k"], dv["v"], dl, dp, bits, dsh,
                                  torch.tensor([start + T], dtype=torch.int64).to(device))]
        tag = f"{what}, {n} real rows of {T}"
        for name, X in (("other pad selections", B), ("the host-masked reference", R)):
            bad = [k for k, a, b in zip("oml", A, X) if not torch.equal(a[:n], b[:n])]
            if bad:
                raise RuntimeError(f"qsa union pd self-test failed ({tag}): the real rows' {bad} differ under "
                                   f"{name} (the pad mask must make them pad-selection invariant, bit for bit)")
        o, m, l = A
        if not (bool((m[n:] <= -1e28).all()) and float(l[n:].abs().sum()) == 0.0
                and float(o[n:].abs().sum()) == 0.0):
            raise RuntimeError(f"qsa union pd self-test failed ({tag}, pad rows): m {m[n:].flatten()[:4].tolist()}, "
                               f"|l| {float(l[n:].abs().sum())}, |o| {float(o[n:].abs().sum())}; want m = -1e30, "
                               f"l = o = 0")
        st = {"pad_rows": T - n, "invariant": True}
        if n:
            rm, rl, ro = sparse_partials_ref(q12[:n], Kf, Vf, gbm[:n], pos[:, :n], shard, shards)
            st.update(check_partials(o[:n], m[:n], l[:n], ro, rm, rl, tag, tol))
        stats[f"n{n}"] = st
    return stats


U10_J94 = 1065.0         # mean 10-row union of j94's real masks at kv_shards 2, end 90,112 (plan 45's re-shard)
U10_EXP = 0.115          # U_10 grows as end^0.115 (j94 at 90,112 and 204,800)
U10_SIGMA = 0.2          # lognormal spread of the per-tile union (j94: p90 / mean ~1.26)


def fitted_selection(T: int, end: int, shard: int, shards: int, NL: int, seed: int = 11, per_row: int = 256,
                     scale: float = 1.0):
    """Synthetic causal masks [T, NL] bool fitted to j94's kv_shards 2 union curve: per 10-row tile a target union
    U_t ~ lognormal(mean U10_J94 (end / 90,112)^U10_EXP, sigma U10_SIGMA), a pool W_t of visible groups sized so
    that 10 rows drawing `per_row` groups uniformly from it cover U_t, and each row's selection drawn from W_t (rows
    from consecutive positions end - T .. end - 1). The kernels' cost depends on the per-tile unions, which this
    matches; not on which groups. scale: multiplies the target union (2: a random-scores worst case)."""
    rng = np.random.default_rng(seed + 7919 * shard + end)
    pos = np.arange(end - T, end)
    lg = np.arange(NL)
    gid = (lg // 8) * (8 * shards) + 8 * shard + lg % 8
    mean = scale * U10_J94 * (end / 90112.0) ** U10_EXP
    mu = math.log(mean) - U10_SIGMA ** 2 / 2
    sel = np.zeros((T, NL), dtype=bool)
    for t in range((T + TR - 1) // TR):
        r0, r1 = t * TR, min(T, t * TR + TR)
        nvis = int((4 * gid + 3 <= pos[r0]).sum())
        k = min(per_row, nvis)
        if k == 0:
            continue
        target = min(float(np.exp(mu + U10_SIGMA * rng.standard_normal())), float(nvis))
        lo, hi = float(k), float(max(nvis, k))                       # pool size w: w (1 - (1 - k / w)^10) = target
        for _ in range(40):
            w = 0.5 * (lo + hi)
            if w * (1 - (1 - k / w) ** (r1 - r0)) < target:
                lo = w
            else:
                hi = w
        W = rng.choice(nvis, size=max(k, min(nvis, int(round(hi)))), replace=False)
        for r in range(r0, r1):
            sel[r, rng.choice(W, size=k, replace=False)] = True
    return torch.from_numpy(sel)


def reshard_ks4_to_ks2(bits4: dict, s2: int, NL4: int):
    """j94's masks at kv_shards 4 (bool [T, NL4] per ks4 shard) -> kv_shards 2 shard s2 (bool [T, 2 NL4]): ks2
    shard s2 owns the blocks of ks4 shards s2 and s2 + 2; ks4 local group lg4 of shard s4 is global block
    j = 4 (lg4 // 8) + s4, which is ks2 local group (j // 2) 8 + lg4 % 8."""
    T = next(iter(bits4.values())).shape[0]
    out = np.zeros((T, 2 * NL4), dtype=bool)
    lg4 = np.arange(NL4)
    for s4 in (s2, s2 + 2):
        j = 4 * (lg4 // 8) + s4
        out[:, (j // 2) * 8 + lg4 % 8] = bits4[s4]
    return out


def j94_masks_ks2(path, end: int, s2: int):
    """j94's layer-3 group-bias zeros re-sharded to kv_shards 2 shard s2: (bool [T, NL2] incl. open groups, start,
    C)."""
    f = np.load(path)
    b4 = {s: np.unpackbits(f[f"e{end}_s{s}_L3"], axis=-1, bitorder="big").astype(bool) for s in range(4)}
    NL4 = b4[0].shape[1]
    return reshard_ks4_to_ks2(b4, s2, NL4), int(f[f"e{end}_start"]), int(f[f"e{end}_C"])


# ----------------------------------------------------------------------------- self-test
def _pack_mask(sel):
    """bool [T, NL] -> uint8 [T, NL / 8], bit j of byte i = column 8 i + j (the self-test's compact device input)."""
    T, NL = sel.shape
    w = (1 << torch.arange(8, dtype=torch.int32)).view(1, 1, 8)
    return (sel.view(T, NL // 8, 8).to(torch.int32) * w).sum(-1).to(torch.uint8)


def _unpack_bias(bits):
    """uint8 [T, NL / 8] (`_pack_mask`) -> the group bias [T, NL] bf16 (0 selected, GROUP_BIAS else), in-graph with
    shifts, masks and arithmetic only (no bool compares: neuronx-cc NCC_IRAC901)."""
    T, W = bits.shape
    x = bits.to(torch.int32)
    b = torch.stack([torch.bitwise_and(torch.bitwise_right_shift(x, j), 1) for j in range(8)], dim=-1)
    return ((1 - b).to(torch.float32) * S.GROUP_BIAS).to(torch.bfloat16).view(T, W * 8)


SELF_TEST_SHAPES = ((2048, 131072), (128, 65536))
PREP_DRAWS = 16          # startup draws of the prep kernel per shape (plan 56: its block lookup is a GpSimd gather)
PREP_SEED = 5601


def prep_draws(T: int, C: int, shards: int, n: int, seed: int = PREP_SEED, nblk: int = 60000) -> list:
    """n seeded prep inputs at (T, C): [(tag, sel [T, NL] bool, lbt [1, NL / 8] int32)] (numpy). By draw i % 4: the
    fitted causal masks (`fitted_selection`, j94's union curve) at scale 1 and 2, the adversarial `union_selection`,
    iid ~512 groups per row; each with a random table of ids in [1, nblk)."""
    NL = C // (Q.RATIO * shards)
    rng = np.random.default_rng(seed + T + C)
    out = []
    for i in range(n):
        kind = i % 4
        if kind < 2:
            sel = fitted_selection(T, C - 7 * i, i % 2, shards, NL, seed=seed + 100 + i, scale=1.0 + kind).numpy()
        elif kind == 2:
            pos = torch.arange(C - T - 3 * i, C - 3 * i).view(1, T)
            sel = union_selection(pos, torch.tensor([i % 2]), NL, shards, seed=seed + 200 + i).numpy()
        else:
            sel = rng.random((T, NL)) < 512.0 / NL
        lbt = rng.integers(1, nblk, (1, NL // 8)).astype(np.int32)
        out.append((f"T{T}xC{C}.d{i}k{kind}", sel, lbt))
    return out


def prep_check(sel, lbt, rec, ucnt) -> dict:
    """The prep kernel's records rec [NTP RT, 256] / union sizes ucnt [NTP, 1] (numpy) against the numpy model of
    sel [T, NL] bool / lbt [1, NL / 8]: per tile the union's size, its group set, each slot's group row
    lbt[g >> 3] 8 + (g & 7) and PADROW past the union. {} when right; else the counts, the bad rows read as g & 7 (a
    block id read as 0) and the first bad tiles."""
    T, NL = sel.shape
    NT, NTP, K, RT = prep_geometry(T, NL)
    W = np.zeros((NTP, NL), np.int64)
    for t in range(NT):
        for r in range(min(TR, T - TR * t)):
            W[t] |= sel[TR * t + r].astype(np.int64) << r
    U = (W > 0).sum(1)
    bad = dict(ucnt=int((ucnt.reshape(NTP, -1)[:, 0] != U).sum()), sets=0, rows=0, rows_g7=0, pad=0, tiles=[])
    rec = rec.reshape(NTP, RT * 128, 2)
    for t in range(NTP):
        u = int(U[t])
        g, row = rec[t, :u, 1].astype(np.int64) >> 10, rec[t, :, 0].astype(np.int64)
        if not np.array_equal(np.sort(g), np.nonzero(W[t])[0]):
            bad["sets"] += 1
            bad["tiles"].append(t)
            continue
        wrong = row[:u] != lbt[0][g >> 3].astype(np.int64) * 8 + (g & 7)
        npad = int((row[u:] != PADROW).sum())
        if wrong.any() or npad:
            bad["rows"] += int(wrong.sum())
            bad["rows_g7"] += int((row[:u][wrong] == (g[wrong] & 7)).sum())
            bad["pad"] += npad
            bad["tiles"].append(t)
    bad["tiles"] = bad["tiles"][:8]
    return bad if (bad["ucnt"] or bad["sets"] or bad["rows"] or bad["pad"]) else {}


def prep_self_test(device, shapes=SELF_TEST_SHAPES, shards: int = 2, draws: int = PREP_DRAWS, compile_fn=None,
                   prep=None, log=print) -> dict:
    """Device startup check of the prep kernel alone (`qsa_union_prep_pd` at its built PREP_LOOKUP, the engine's
    launch) on `draws` seeded inputs per (T, C) of `shapes` (`prep_draws`) against the numpy model (`prep_check`):
    plan 56's many-draw guard on its in-kernel block lookup, the GpSimd gather form that read block 0 for some
    selections in the decode attention. prep: the launcher (default: the device kernel on the LNC2 grid). Raises
    RuntimeError naming the draw on a mismatch; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    run = cf(prep or union_kernels()["qsa_union_prep_pd"])
    n = 0
    for T, C in shapes:
        for tag, sel, lbt in prep_draws(T, C, shards, draws):
            gb = torch.from_numpy(np.where(sel, 0.0, BIG).astype(np.float32)).to(torch.bfloat16)
            rec, ucnt = run(gb.to(device), torch.from_numpy(lbt).to(device))
            bad = prep_check(sel, lbt, rec.cpu().numpy(), ucnt.cpu().numpy())
            if bad:
                raise RuntimeError(f"qsa union pd prep self-test: draw {tag} (shards {shards}) differs from the "
                                   f"numpy model: {bad}")
            n += 1
    out = dict(prep_draws=n, shapes=[list(s) for s in shapes])
    log(f"qsa union pd prep self-test passed: {out}")
    return out


def pass_shapes(shapes, shards: int = 2) -> tuple:
    """The prep kernel's launch shapes for the union back at `shapes` (T, C): C itself up to MAX_NL local groups; a
    wider C runs as two key halves of C / 2's kernels (plan 60's split back: 262,144 at kv_shards 2 -> 131,072), so
    its prep launches at C / 2 (the prep refuses NL > MAX_NL: packed slot values < 2^24). Deduplicated, in order."""
    out = []
    for T, C in shapes:
        s = (T, C if C // (Q.RATIO * shards) <= MAX_NL else C // 2)
        if s not in out:
            out.append(s)
    return tuple(out)


def union_pd_self_test(device, shapes=SELF_TEST_SHAPES, shards: int = 2, kts=(PD_KT,), compile_fn=None, log=print,
                       cache=None, variant: str | None = None, oob: str | None = None,
                       halves_mode: str = "split", windows: int = 1, prep_draws: int = PREP_DRAWS,
                       pad_rows: bool = False, kv_dtype=torch.bfloat16) -> dict:
    """Device startup check of the union back (prep, plan and attention at each KT of `kts`) at each (T, C) of
    `shapes` against the host fp32 reference (`sparse_partials_ref`) on adversarial causal selections
    (`union_selection`: an empty tile union on the shard, the largest union (10 disjoint 512-group sets), one 512-set
    on every row, a single group per row, rows with 512 / 64 / no groups, open groups only, the previous row's set), a
    chunk at the bucket's end on shard 1 and an unaligned one on shard 0, the pool's last block and repeated blocks in
    the table. Per shape: o / l within rel-L2 UNION_TOL["rel_l2"], m within UNION_TOL["m_abs"], l within
    UNION_TOL["l_rel"] relative; a row with nothing visible: m <= -1e28, l = o = 0. cache: one layer's QSA pools
    (device, empty: filled on the device, read back for the reference and zeroed again); None: pools of its own. The
    device inputs are the pools, q (bf16) and the selection as bits (a compiled region keeps its inputs alive).
    variant / oob: the attention's build (None: PD_VARIANT / PD_OOB; the P/D engine passes its fixed build,
    `qsa_sharded.union_pd_self_test`). A shape of more than MAX_NL local groups (2 MAX_NL: 262,144 at kv_shards 2)
    runs the two-half back on every `halves_cases` chunk (`_halves_check`: the host reference at HALF_TOL, and the
    rows at position < C / 2 bitwise the one-pass union of the C / 2 bucket); stats keys "<T>x<C>_kt<KT>_<case>".
    halves_mode "split" (the engine's form, `qsa_sharded.prefill_back_h0` / `_h1`): half 0's kernels in a region
    (`union_half_outputs`), half 1's kernels and the join in a second (`union_half1_merged`); "one": both halves in
    one region (`union_kernel_outputs_halves`; the diagnostics' form: it fails on the device, j231 / j235).
    windows W > 1: also the served one-pass region shape (`_windows_check`): W windows of T rows at the widest
    one-pass shape of `shapes` in ONE region, each window's kernels and the cross-shard merge (`union_merge`, single
    rank stand-in collectives) as the engine's window back runs them, every window against the host reference.
    pad_rows (plan 62 (g), the engine's EngineConfig.union_pad_rows): also `_pad_rows_check` at the widest one-pass
    shape (partial and all-pad windows under the pad mask: real rows bitwise pad-selection invariant, pad rows empty).
    First the prep kernel alone on `prep_draws` seeded inputs per shape (`prep_self_test`; 0: none). Raises
    RuntimeError with both sides on a mismatch; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    prep = prep_self_test(device, pass_shapes(shapes, shards), shards, prep_draws, compile_fn, log=log) if prep_draws \
        else None
    g = torch.Generator().manual_seed(2468)
    engine_pool = cache is not None
    if not engine_pool:
        cache = Q.new_cache(max(C // (Q.BLOCK_SIZE * shards) for _, C in shapes) + 97, 1, device=device, dtype=kv_dtype)
    dv = {k: cache[k] for k in ("k", "v", "comp")}
    nblk = dv["k"].shape[0]
    S._fill_pools(dv, compile_fn)
    host = {k: dv[k].cpu() for k in ("k", "v")}
    stats = {}
    runs, runs_h, runs_w, runs_p, runs_hp = {}, {}, {}, {}, {}
    halves = any(C // (Q.RATIO * shards) > MAX_NL for _, C in shapes)
    for kt in kts:
        def dev_fn(q12, k, v, lbt, pos, bits, shard, kt=kt):
            return union_partials(q12, k, v, lbt, pos, _unpack_bias(bits), shard, shards, kt, variant=variant,
                                  oob=oob)

        def dev_fn_h(q12, k, v, lbt, pos, bits, shard, kt=kt):
            o, m, l = union_kernel_outputs_halves(q12, k, v, lbt, pos, _unpack_bias(bits), shard, shards, kt,
                                                  variant=variant, oob=oob)
            return union_attn_outputs(o, m, l, q12.shape[0])

        def h0_fn(q12, k, v, lbt, pos, bits, shard, kt=kt):
            return union_half_outputs(q12, k, v, lbt, pos, _unpack_bias(bits), shard, 0, shards, kt, variant=variant,
                                      oob=oob)

        def h1_fn(q12, k, v, lbt, pos, bits, shard, o0, m0, l0, kt=kt):
            return union_attn_outputs(*union_half1_merged(q12, k, v, lbt, pos, _unpack_bias(bits), shard, o0, m0, l0,
                                                          shards, kt, variant=variant, oob=oob), q12.shape[0])

        def win_fn(q, k, v, lbt, pos, bits, shard, kt=kt):
            ag = lambda t: torch.cat([t] * shards, 0)  # noqa: E731 - single-rank stand-ins of the KV group's
            rs = lambda t: t[: t.shape[0] // shards] * 1.0  # noqa: E731 - all-gather / reduce-scatter
            ys = []
            for w in range(q.shape[0]):  # the engine's window back: per window glue, kernels, merge
                o, m, l = union_kernel_outputs(S._gather_q(q[w], ag), k, v, lbt[w:w + 1], pos[w:w + 1],
                                               _unpack_bias(bits[w]), shard, shards, kt, variant=variant, oob=oob)
                ys.append(union_merge(o, m, l, q.shape[1], ag, rs, q.dtype))
            return torch.cat(ys, 0)
        runs[kt] = cf(dev_fn)
        if windows > 1:
            runs_w[kt] = cf(win_fn)
        if pad_rows:
            def pad_fn(q12, k, v, lbt, pos, bits, shard, seq_end, kt=kt):
                return union_partials(q12, k, v, lbt, pos, _unpack_bias(bits), shard, shards, kt, variant=variant,
                                      oob=oob, seq_end=seq_end)
            runs_p[kt] = cf(pad_fn)
        if halves and halves_mode == "split":
            h0f, h1f = cf(h0_fn), cf(h1_fn)
            runs_h[kt] = lambda *a, h0f=h0f, h1f=h1f: h1f(*a, *h0f(*a))
            if pad_rows:  # plan 62 (g): the split back's two regions with the pad mask (the 262,144 bucket)
                def h0p_fn(q12, k, v, lbt, pos, bits, shard, seq_end, kt=kt):
                    return union_half_outputs(q12, k, v, lbt, pos, _unpack_bias(bits), shard, 0, shards, kt,
                                              variant=variant, oob=oob, seq_end=seq_end)

                def h1p_fn(q12, k, v, lbt, pos, bits, shard, seq_end, o0, m0, l0, kt=kt):
                    return union_attn_outputs(*union_half1_merged(q12, k, v, lbt, pos, _unpack_bias(bits), shard, o0,
                                                                  m0, l0, shards, kt, variant=variant, oob=oob,
                                                                  seq_end=seq_end), q12.shape[0])
                h0p, h1p = cf(h0p_fn), cf(h1p_fn)
                runs_hp[kt] = lambda *a, h0p=h0p, h1p=h1p: h1p(*a, *h0p(*a))
        elif halves:
            runs_h[kt] = cf(dev_fn_h)
    n = -1
    for T, C in shapes:
        NL, LB = C // (Q.RATIO * shards), C // (Q.BLOCK_SIZE * shards)
        if NL > MAX_NL:
            for kt in kts:
                for name, st in _halves_check(T, C, shards, runs_h[kt], runs[kt], dv, host, nblk, g, device,
                                              f"T {T}, C {C}, shards {shards}, KT {kt}").items():
                    stats[f"{T}x{C}_kt{kt}_{name}"] = st
                if kt in runs_hp:
                    stats[f"{T}x{C}_kt{kt}_pad_rows"] = _pad_rows_check(
                        T, C, shards, runs_hp[kt], dv, host, nblk, g, device,
                        f"T {T}, C {C}, shards {shards}, KT {kt}, two halves, pad mask", HALF_TOL)
            continue
        n += 1
        shard = torch.tensor([1 if n % 2 == 0 else 0], dtype=torch.int64)
        start = C - T if n % 2 == 0 else C - T - 1003
        pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
        lbt[0, 1::7] = lbt[0, 0]                                         # repeated blocks
        lbt[0, LB // 2] = nblk - 1                                       # the pool's last block
        sel = union_selection(pos, shard, NL, shards, seed=T + C)
        gb = group_bias_ks(sel, pos, shard, shards)
        q12 = (torch.randn(T, HQ, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
        Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
        Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
        rm, rl, ro = sparse_partials_ref(q12, Kf, Vf, gb, pos, shard, shards)
        for kt, run in runs.items():
            o, m, l = (t.cpu() for t in run(q12.to(device), dv["k"], dv["v"], lbt.to(device), pos.to(device),
                                             _pack_mask(gb == 0).to(device), shard.to(device)))
            stats[f"{T}x{C}_kt{kt}"] = check_partials(o, m, l, ro, rm, rl, f"T {T}, C {C}, shards {shards}, KT {kt}")
    one = [(T, C) for T, C in shapes if C // (Q.RATIO * shards) <= MAX_NL]
    if windows > 1 and one:
        T, C = max(one, key=lambda tc: (tc[1], tc[0]))
        for kt, run in runs_w.items():
            stats[f"{windows}x{T}x{C}_kt{kt}_windows"] = _windows_check(
                T, C, windows, shards, run, dv, host, nblk, g, device, f"{windows} windows x T {T}, C {C}, shards "
                f"{shards}, KT {kt}, one region")
    if pad_rows and one:
        T, C = max(one, key=lambda tc: (tc[1], tc[0]))
        for kt, run in runs_p.items():
            stats[f"{T}x{C}_kt{kt}_pad_rows"] = _pad_rows_check(T, C, shards, run, dv, host, nblk, g, device,
                                                                f"pad rows, T {T}, C {C}, shards {shards}, KT {kt}")
    if engine_pool:  # hand the engine its pools back as allocated: all zero
        S._fill_pools(dv, compile_fn, zero=True)
        if any(bool(t.cpu().any()) for t in dv.values()):
            raise RuntimeError("qsa union pd self-test: the engine's QSA pools are not zero after the test")
    log(f"qsa union pd self-test passed (shards {shards}, {nblk}-block {'engine' if engine_pool else 'test'} pools): "
        f"{stats}")
    if prep is not None:
        stats["prep"] = prep
    return stats
