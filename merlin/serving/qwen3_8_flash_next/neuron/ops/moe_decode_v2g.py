"""Engine side of plan 86's v2g decode MoE block (the kernel: moe_decode_v2g_nki.py). With moe_routed
"fused_decode_v2g" (engine/decode_pd.fused_moe_block routed "fused_v2g"), ONE launch per MoE block does the whole
decode MoE block of an EP rank:
  - the padded-row fill;
  - plan 65's routed sum, with overflow trips over each program's hot expert;
  - the rank's shared-expert slice;
  - the bf16 add.
v2 instead runs XLA glue around its launch: fill_padded, the kernel, the torch shared expert, then the fp32 add and
the cast.

Stage 1 (j304, us per launch, rank-launch chains):

  | case                | v2 block | v2g |
  |---------------------|----------|-----|
  | T 384, typical routes | 414.6 | 312.1 |
  | T 384, hot routes     | 565.3 | 357.0 |
  | T 192, typical routes | 353.5 | 268.6 |

Parts:
  - `block`: the served launch of instance `tag` (decode_pd.v2_tag: i(layer mod 4) for the decoder layers, m1 / m2 for
    the MTP passes). Its fill index is built in the graph from the step input moe_live (`fill_index_dev`: fixed-shape
    int ops on T values, the rows decode_pd.fill_padded selects), and the shared slice comes from the layer's
    f_sh_gt / f_sh_dn (`device_shared`, built once at load).
  - `self_test`: the startup check at every decode row count, run after v2's own checks (decode_pd.fused_self_test
    v2g). It checks against the v2 path and the fp32 block reference on the same device:
      - bitwise: the fill index against the host's; ids against v2r1's; the routed sum of the fill-only build
        (s4f_dbg) against v2r1's on the filled rows; padded rows against their source rows; repeats; live rows under
        other garbage in the padded rows. The in-kernel schedule (dbg row) must equal the host model, on both
        programs alike.
      - v2r1's ids against the XLA router's (fp32 logits), on the rows whose top-11 fp32 logits are clear: every
        adjacent gap >= TIE_GAP. A difference on a near-tie row is reported, not graded: the kernel's PSUM and
        XLA's matmul sum in different orders. j308 rank 8's crafted fallback rows held 28 near-tie rows at T 384
        (min gap 1.7e-5), and one of them flipped.
      - accuracy against the fp32 block reference R (routed on the checkpoint's own bytes + the fp32 shared slice),
        relative to v2's (S0) on the same rows. v2g is graded on its own error, never on its distance from v2:
          - ref_delta = sqrt(rel(v2g, R)^2 - rel(S0, R)^2) < TOL_REF_DELTA (8e-3): the error v2g adds to v2's, in
            quadrature. v2g's design adds bf16 roundings that v2's XLA glue does not have: the shared slice's
            intermediates, its gate logit (amplified by |z| (1 - sigmoid z)), and the shared output before the bf16
            add. Each adds ~1.1e-3 RMS. On 258 device cases (j309 / j311 / j313; 32 ranks; T 64 / 128 / 384;
            random / hot / fallback), ref_delta had a median of 1.2e-3 and a max of 4.0e-3, so the bar is 2x the
            max. A wrong pair, fill or shared column moves it by >= 1e-2.
          - row_excess_ref < ROW_EXCESS_REF (3e-2): the largest per-row excess of v2g's error over S0's, each row's
            error over max(|R_row|, the median |R_row|), so near-zero rows do not inflate it. It catches a defect on
            one row that the norms average away. By the triangle inequality it is at most the old v2-distance row
            metric, which reached 1.9e-2 on device.
        Reported only: rel(v2g, S0) and its largest row, and their ratio to sqrt(rel(v2g, R)^2 + rel(S0, R)^2), the
        distance two independent errors would have. By the triangle inequality, rel(v2g, S0) <= rel(v2g, R) +
        rel(S0, R), so bounding it adds nothing over the two errors. Its bar failed for no defect: j313's T 64
        random case reached 7.5e-3 against stage 1's 6e-3, with the two errors ~5e-3 each, nearly independent, and
        ref_delta 2.7e-3 / 4.0e-3. The fixed 1e-3 excess bar (excess = sqrt(e^2 + delta^2) - e) was fragile too: it
        grows as v2's own error e shrinks, which happens at small T when few rows route to the rank's experts.
    Cases:
      - real-scale random rows, the last quarter of each group's rows padded with garbage and one idle group;
      - crafted rows from the router's own weights at every T > 128 (`crafted_rows`): "hot" (both programs past one
        tile, few non-hot rows: hot trips) and "fallback" (the rows spread over one program's experts: full trips).
        The host schedule of the device router's routes must show the trips the case is for, so the trips' code runs
        at startup on the served weights;
      - no live row (fidx all -1).
    Then the in-region form (decode_pd.v2_region_check on the v2g launch) at every decode row count: every instance
    chained in one region, bitwise equal to single launches, plus the region NEFF's per-core scratch check.
    The engine passes every decode row count the served engine launches v2g at. For AGENTX_PD16_B16_V2G
    (PD_DECODE_8C_B16_V2G: buckets (8, 16), MTP k 2, 8 groups) those are: T 192 / 384 for the verify forward and MTP
    pass 1 (B x 3 rows per group), T 64 / 128 for MTP pass 2 (B rows per group). The prefill-like forwards run
    the dense form.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

NPROG = 2  # the kernel's LNC2 grid
TAGS = ("i0", "i1", "i2", "i3", "m1", "m2")  # default K<=2 tags (checked by V2_REGIONS / v2g self-test)
COARSE_TAGS = ("i4", "i5", "i6", "i7", "i8", "i9", "i10", "i11")  # block8 (i0..i7) & block12 (i0..i11) B03 tags
MTP_EXTRA_TAGS = ("m3", "m4", "m5", "m6")  # extra MTP draft passes for K=3..6 (decode_pd.v2_tag)
ALL_TAGS = TAGS + COARSE_TAGS + MTP_EXTRA_TAGS
SLICE2_TAGS = tuple(f"{t}b" for t in ALL_TAGS)  # second slice when T > MAX_T (1024): distinct qualname inside a region
# The served pair (E2E11b, j754): s13_v2 below SERVED_LARGE_MIN_T world rows, s13a_v2 from it (B24 K=3: T 576 / 768;
# MTP passes and B16 T <= 512 stay on s13_v2). Both use the v2 weight layout. Benches A/B other pairs via `select`.
SERVED_DEFAULT = "s13_v2"
SERVED_LARGE_DEFAULT = "s13a_v2"
SERVED_LARGE_MIN_T_DEFAULT = 576
# plan 127: the start-up self-test's control pair, today's unpipelined kernels (below / from SERVED_LARGE_MIN_T)
PIPE_CONTROL_DEFAULT = ("s11_sc_sty_v2", "s12c_v2")


def served_spec(name: str | None = None) -> tuple[str, str, bool, bool]:
    """Resolve (served, check, v2_layout, hot2) for a v2g served variant name (default `SERVED_DEFAULT`)."""
    s = (SERVED_DEFAULT if name is None else name).strip()
    if s not in K3.VARIANTS:
        raise ValueError(f"unknown v2g variant {s!r}; expected one of {sorted(K3.VARIANTS)}")
    v2_lay = K3.VARIANTS[s].get("wlay") == "v2"
    chk = "s5f_v2_dbg" if v2_lay else "s5f_dbg"
    hot2 = bool(K3.VARIANTS[s].get("hot2", False))
    return s, chk, v2_lay, hot2


SERVED, CHECK, SERVED_V2_LAYOUT, SERVED_HOT2 = served_spec()


def served_large_spec(served: str | None = None, name: str | None = None,
                      min_t: int | None = None) -> tuple[str, int]:
    """Resolve the large-T served variant `(variant, min_t)` (default `SERVED_LARGE_DEFAULT` from
    `SERVED_LARGE_MIN_T_DEFAULT` world rows; "" or the base variant itself disables it). Raises `ValueError` on an
    unknown variant or a `wlay` mismatch vs `served` (the pair shares one weight layout: zero extra HBM)."""
    base = SERVED if served is None else served
    raw = (SERVED_LARGE_DEFAULT if name is None else name).strip()
    mt = SERVED_LARGE_MIN_T_DEFAULT if min_t is None else int(min_t)
    if not raw or raw == base:
        return "", mt
    if raw not in K3.VARIANTS:
        raise ValueError(f"unknown v2g large variant {raw!r}; expected one of {sorted(K3.VARIANTS)}")
    bw = K3.VARIANTS[base].get("wlay", "r1")
    lw = K3.VARIANTS[raw].get("wlay", "r1")
    if lw != bw:
        raise ValueError(f"v2g large variant {raw!r} has wlay={lw!r} != SERVED {base!r} wlay={bw!r} "
                         "(must share layout to avoid extra HBM)")
    return raw, mt


SERVED_LARGE, SERVED_LARGE_MIN_T = served_large_spec()
# V13 (plan 127): a served variant pipelines its overflow units; the self-test then adds a >= 2-trip hot case
PIPE_UNI = bool(K3.VARIANTS[SERVED].get("pipe_uni")) or bool(SERVED_LARGE
                                                            and K3.VARIANTS[SERVED_LARGE].get("pipe_uni"))
# plan 127: with a pipelined served variant every start-up self-test case at its T also runs today's served
# (unpipelined) kernel, the control pair (instance "ct"), and the served variant on a second NEFF (instance "i1",
# compiled apart): both bit for bit the served launch's rows and ids


def pipe_control_spec(served: str | None = None, pair: tuple | None = None) -> tuple[str, str]:
    """(small, large) control variants (default `PIPE_CONTROL_DEFAULT`); each must share `served`'s weight layout
    and be unpipelined."""
    base = SERVED if served is None else served
    pair = tuple(PIPE_CONTROL_DEFAULT if pair is None else pair)
    if len(pair) != 2 or any(v not in K3.VARIANTS for v in pair):
        raise ValueError(f"v2g control pair {pair!r}: two variants (below / from SERVED_LARGE_MIN_T)")
    bw = K3.VARIANTS[base].get("wlay", "r1")
    if any(K3.VARIANTS[v].get("wlay", "r1") != bw or K3.VARIANTS[v].get("pipe_uni") for v in pair):
        raise ValueError(f"v2g control pair {pair!r}: unpipelined variants with SERVED {base!r}'s wlay {bw!r}")
    return pair


PIPE_CONTROL = pipe_control_spec() if PIPE_UNI else ()
SH_KEYS = ("sh_gate", "sh_up", "sh_down", "sh_gate_w")
# stage 1's fold criterion (probe_pd/p86.py, j304): against S0 (the v2 block) and the fp32 block reference
# the served criterion (module docstring): v2g's own error against the fp32 block reference, beyond v2's
TOL_REF_DELTA, ROW_EXCESS_REF = 8e-3, 3e-2


def _make_kernels(variant: str | None = None) -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:  # CPU hosts: the host functions below still work
        return {}
    v = SERVED if variant is None else variant
    h = K3.source_hash()
    out = {t: wrap_nki(nki.jit(K3.entry(v, f"{t}_{h}"))) for t in ALL_TAGS + SLICE2_TAGS}
    if variant is None:
        out[CHECK] = wrap_nki(nki.jit(K3.entry(CHECK, f"st_{h}")))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails
_KERNELS_LARGE = _make_kernels(SERVED_LARGE) if SERVED_LARGE else {}


def _make_control(pair: tuple) -> dict:
    """The self-test's control kernels (plan 127): {"small": pair[0], "large": pair[1]}, instance "ct"."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    h = K3.source_hash()
    return {k: wrap_nki(nki.jit(K3.entry(v, f"ct_{h}"))) for k, v in zip(("small", "large"), pair)}


_KERNELS_CTL = _make_control(PIPE_CONTROL) if PIPE_CONTROL else {}
_SELECTED = {(SERVED, SERVED_LARGE): (_KERNELS, _KERNELS_LARGE)}  # select()'s kernel tables per served pair


def selection() -> dict:
    """The served pair in force (the bench's switch evidence)."""
    return dict(served=SERVED, large=SERVED_LARGE, large_min_t=SERVED_LARGE_MIN_T, pipe_uni=PIPE_UNI)


def select(served: str, large: str = "") -> dict:
    """Bench only (plan 127's --v2g-ab arms in bench_pd_decode): make (served, large) this process's served pair (the
    same weight layout as the loaded one; SERVED_LARGE_MIN_T and the self-test's CHECK kept). Call it outside any
    trace: the decode programs traced after it launch the pair's kernels, the ones compiled before keep theirs.
    Returns the previous selection()."""
    global SERVED, SERVED_HOT2, SERVED_LARGE, PIPE_UNI, _KERNELS, _KERNELS_LARGE
    prev = selection()
    s, _chk, lay, hot2 = served_spec(served)
    if lay != SERVED_V2_LAYOUT:
        raise ValueError(f"v2g select: {s!r}'s weight layout differs from the loaded one ({SERVED!r})")
    lg, _ = served_large_spec(s, name=large, min_t=SERVED_LARGE_MIN_T)
    if (s, lg) not in _SELECTED:
        k = _make_kernels(s)
        if CHECK in _KERNELS:
            k[CHECK] = _KERNELS[CHECK]
        _SELECTED[s, lg] = (k, _make_kernels(lg) if lg else {})
    _KERNELS, _KERNELS_LARGE = _SELECTED[s, lg]
    SERVED, SERVED_HOT2, SERVED_LARGE = s, hot2, lg
    PIPE_UNI = bool(K3.VARIANTS[s].get("pipe_uni")) or bool(lg and K3.VARIANTS[lg].get("pipe_uni"))
    return prev


# ------------------------------------------------------------------------------------------- served launch
def device_shared(m: dict, device) -> dict:
    """The layer's shared slice in the kernel's layout (`moe_decode_v2g_nki.shared_slice` of a rank's
    shard_moe_sliced dict m) on device: {"f_sh_gt": [H, 2 Is + 1], "f_sh_dn": [Is, H]} bf16."""
    gt, dn = K3.shared_slice(*(m[k] for k in SH_KEYS))
    return {"f_sh_gt": gt.to(device), "f_sh_dn": dn.to(device)}


def fill_index_dev(live, groups: int):
    """decode_pd.fill_sources as fixed-shape torch ops (traced into the MoE block's region; the same ops on the host):
    live [T] fp32 (1.0 live / 0.0 padded) -> int32 [T, 1]: a row's own index when live, else its group's first row
    when that row is live, else the first live group's first row, else -1 (no live row anywhere: the kernel zeroes
    it). The ops mirror fill_padded's (cumsum one-hot of the first live group, selects)."""
    T = live.shape[0]
    N = T // groups
    assert N * groups == T, (T, groups)
    lv = (live > 0.5).view(groups, N)
    idx = torch.arange(T, dtype=torch.int32, device=live.device).view(groups, N)
    first = idx[:, 0]
    has = lv[:, 0]
    one = has & (torch.cumsum(has.to(torch.int32), 0) == 1)  # the first live group (one-hot)
    g0 = (one.to(torch.int32) * first).sum(dtype=torch.int32)  # its first row (0 when none)
    any_live = has.any()
    fb_any = torch.where(any_live, g0, torch.full_like(g0, -1))
    fb = torch.where(has, first, fb_any.expand_as(first))
    return torch.where(lv, idx, fb[:, None]).to(torch.int32).reshape(T, 1).contiguous()


def _kernel_for(T: int, tag: str):
    """Select the compiled served entry for `T` world rows (`_KERNELS_LARGE` when enabled and `T >= SERVED_LARGE_MIN_T`)."""
    tbl = _KERNELS_LARGE if (_KERNELS_LARGE and T >= SERVED_LARGE_MIN_T) else _KERNELS
    return tbl[tag]


def run(x, fidx, op: dict, sh: tuple, tag: str = "i0"):
    """Device launch of the served entry, instance `tag`: x [T, H] bf16 (the world-gathered rows as the all-gather
    left them, padded rows unfilled), fidx [T, 1] int32, op the f_* operand dict (decode_pd.fused_op), sh (sh_gt,
    sh_dn) -> (y [T, H] bf16 = the rank's partial MoE output, ids [T, 10] int32)."""
    T = x.shape[0] if fidx is None else fidx.shape[0]
    return _kernel_for(T, tag)[NPROG](*K3.args(x, op, fidx=fidx, sh=sh))


def served_at(T: int) -> str:
    """The served variant a launch of T world rows runs (`_kernel_for`'s choice)."""
    return SERVED_LARGE if (_KERNELS_LARGE and T >= SERVED_LARGE_MIN_T) else SERVED


def run_control(x, fidx, op: dict, sh: tuple):
    """Plan 127's self-test control: today's served (unpipelined) kernel at x's T (PIPE_CONTROL; instance "ct")."""
    T = x.shape[0] if fidx is None else fidx.shape[0]
    k = _KERNELS_CTL["large" if (_KERNELS_LARGE and T >= SERVED_LARGE_MIN_T) else "small"]
    return k[NPROG](*K3.args(x, op, fidx=fidx, sh=sh))


def run_check(x, fidx, op: dict):
    """Device launch of the self-test's fill-only build (CHECK): (y routed sum bf16, ids, dbg [nprog, DBG_W])."""
    return _KERNELS[CHECK][NPROG](*K3.args(x, op, fidx=fidx))


def block(x, op: dict, sh: tuple, live, groups: int, tag: str = "i0", fidx=None):
    """decode_pd.fused_moe_block's routed "fused_v2g": the rank's partial MoE output [T, H] bf16 in ONE launch for
    T <= MAX_T (1024: B16 K=2/3/4 T=384/512/640, B24 K=2/3 T=576/768, B32 K=2/3 T=768/1024 — loads all local FP8
    expert weights ONCE per layer!), or two equal slices with distinct qualnames (`tag` and `f"{tag}b"`) reading
    directly from `x [T, H]` for 1024 < T <= 2048 (T % 4 == 0). Optional precomputed `fidx` ([T, 1] int32 from
    `fill_index_dev(live, groups)`) lets the decode forward compute it once per step instead of 48 times."""
    T = x.shape[0]
    xc = x.contiguous()
    if T <= K3.MAX_T:
        if fidx is None:
            fidx = fill_index_dev(live, groups)
        return run(xc, fidx, op, sh, tag)[0]
    if T <= 2 * K3.MAX_T and T % 4 == 0:
        from ..engine import decode_pd as DP

        half = T // 2
        xf = DP.fill_padded(xc, live, groups)
        fidx_id = torch.arange(half, dtype=torch.int32, device=xc.device).reshape(half, 1).contiguous()
        y0 = run(xf[:half].contiguous(), fidx_id, op, sh, tag)[0]
        y1 = run(xf[half:].contiguous(), fidx_id, op, sh, f"{tag}b")[0]
        return torch.cat([y0, y1], 0)
    raise ValueError(f"fused_moe_block v2g: {T} rows > {K3.MAX_T} (must be <= {2 * K3.MAX_T} and divisible by 4)")


# ------------------------------------------------------------------------------------------- self-test helpers
def _bits_rows(a, b) -> int:
    """Rows of a and b (bf16 / int) that differ in any bit."""
    if a.dtype in (torch.bfloat16, torch.float16):
        a, b = a.view(torch.int16), b.view(torch.int16)
    return int((a != b).any(1).sum())


def _rel(y, ref, rows) -> tuple:
    """Frobenius rel and the largest row rel of y against ref over the rows `rows` (bool [T]) whose ref is non-zero."""
    y, ref = y.float()[rows], ref.float()[rows]
    on = ref.norm(dim=1) > 0
    if not bool(on.any()):
        return 0.0, 0.0
    y, ref = y[on], ref[on]
    rel = float((y - ref).norm() / ref.norm().clamp_min(1e-30))
    return rel, float(((y - ref).norm(dim=1) / ref.norm(dim=1)).max())


def ref_metrics(y, s0, ref, rows) -> dict:
    """v2g's (y) and v2's (s0) errors against the fp32 reference over the rows `rows` (bool [T]) whose reference is
    non-zero, and the criterion's measures (module docstring): ref_delta, row_excess_ref (graded), ref_excess,
    rel_s0, row_max_s0, s0_vs_indep (reported)."""
    y, s0, ref = y.float()[rows], s0.float()[rows], ref.float()[rows]
    on = ref.norm(dim=1) > 0
    if not bool(on.any()):
        return dict(rel_ref=0.0, rel_ref_s0=0.0, ref_delta=0.0, ref_excess=0.0, row_excess_ref=0.0, rel_s0=0.0,
                    row_max_s0=0.0, s0_vs_indep=0.0)
    y, s0, ref = y[on], s0[on], ref[on]
    rn = ref.norm(dim=1)
    g, e = float((y - ref).norm() / rn.norm()), float((s0 - ref).norm() / rn.norm())
    floor = rn.clamp_min(float(rn.median()))
    row_ex = ((y - ref).norm(dim=1) - (s0 - ref).norm(dim=1)) / floor
    rel_s0, row_s0 = _rel(y, s0, torch.ones(len(y), dtype=torch.bool))
    ind = (g * g + e * e) ** 0.5
    return dict(rel_ref=g, rel_ref_s0=e, ref_delta=max(g * g - e * e, 0.0) ** 0.5, ref_excess=g - e,
                row_excess_ref=float(row_ex.max()), rel_s0=rel_s0, row_max_s0=row_s0,
                s0_vs_indep=rel_s0 / ind if ind > 0 else 0.0)


def block_reference(xf, tw, tid, host: dict) -> torch.Tensor:
    """fp32 reference of the whole block on the filled rows xf: the routed experts on the checkpoint's own bytes
    (moe.routed_fp8_reference) plus the shared slice in fp32 (sigmoid gate)."""
    g = {k: host["sh"][k].float() for k in SH_KEYS}
    x32 = xf.float()
    sh32 = (F.silu(x32 @ g["sh_gate"]) * (x32 @ g["sh_up"])) @ g["sh_down"]
    sh32 = torch.sigmoid(x32 @ g["sh_gate_w"].t()) * sh32
    return moe_ops.routed_fp8_reference(xf, tw.float(), tid.long(), host["ref"], host["es"]).float() + sh32


TIE_GAP = 1e-3  # fp32 logits: a top-11 adjacent gap below it is a near-tie (accumulation order: ~1e-5 here)
HOT_NA_MAX, FALLBACK_NA_MIN = 96, 141  # crafted rows' host schedule: non-hot rows well below / above one 128-row tile


def crafted_rows(T: int, kind: str, gate, es: int, EL: int, seed: int, margin: float = 2.0, rounds: int = 12,
                 hot2: bool = SERVED_HOT2):
    """Rows [T, H] bf16 (every row live) moved along the router weights (`gate` [E, H], physical order) until the
    host model of the kernel's schedule on their routes takes the trips `kind` is for. Returns (rows, the local
    experts used).
      - kind "hot": rows [0, 7T/8) take local expert a (program 0) and rows [3T/8, T) local expert a + 1 (program 1);
        the rank's other local experts are lowered out of the rows' top 10. Accepted when there are hot1 trips, no
        hot2/full trips, and every program's non-hot rows <= HOT_NA_MAX.
      - kind "hot_x2" (V13): the "hot" rows, accepted only with >= 2 hot1 trips (one hot expert's slot reloaded
        across pipelined trips; needs T - T // 8 > 2 * PMAX, i.e. T >= 296).
      - kind "hot2": all rows take two local experts of program 0 (plus rows [T/4, T) one of program 1); all other
        local experts are lowered out. Accepted when there are hot2 trips, no hot1/full trips, max nA1 >= FALLBACK_NA_MIN,
        and max nA2 <= HOT_NA_MAX.
      - kind "fallback": rows split evenly across cyclic pairs of every local expert of program q (so even removing
        any 2 hot experts leaves (NE - 1)/NE >= 7T/8 non-hot rows). Accepted when there are full trips and max nA >=
        FALLBACK_NA_MIN.
    A planned expert's logit is lifted to `margin` above the row's 10th logit, an unplanned one lowered to `margin`
    below its 11th (moves along that expert's weight row: the top-10 softmax keeps every weight far from underflow).
    If `rounds` rounds do not get there, the next expert tuple (hot / hot2) or program (fallback) is tried."""
    W = gate.float()
    E, H = W.shape
    unit = W / (W * W).sum(1, keepdim=True)  # a move of d along unit[e] changes logit e by d
    if kind in ("hot", "hot_x2"):
        picks = [(2 * k, 2 * k + 1) for k in range(EL // 2)]
    elif kind == "hot2":
        picks = [(2 * k, 2 * ((k + 1) % (EL // 2)), 2 * k + 1) for k in range(EL // 2)]
    elif kind == "fallback":
        picks = [tuple(range(q, EL, 2)) for q in (0, 1)]
    else:
        raise ValueError(kind)
    s = None
    for pi, pick in enumerate(picks):
        g = torch.Generator().manual_seed(seed + pi)
        x = torch.randn(T, H, generator=g)
        plan = torch.zeros(T, E, dtype=torch.bool)
        other = torch.zeros(E, dtype=torch.bool)
        if kind in ("hot", "hot_x2"):
            plan[:T - T // 8, es + pick[0]] = True
            plan[3 * T // 8:, es + pick[1]] = True
            other[[es + e for e in range(EL) if e not in pick]] = True
        elif kind == "hot2":
            plan[:, es + pick[0]] = True
            plan[:, es + pick[1]] = True
            plan[T // 4:, es + pick[2]] = True
            other[[es + e for e in range(EL) if e not in pick]] = True
        else:
            np = len(pick)
            for j, e in enumerate(pick):
                sl = slice(j * T // np, (j + 1) * T // np)
                plan[sl, es + e] = True
                plan[sl, es + pick[(j + 1) % np]] = True
        for _ in range(rounds):
            lg = x @ W.t()
            v = lg.topk(11, dim=1).values
            top = torch.zeros(T, E, dtype=torch.bool).scatter_(1, lg.topk(10, dim=1).indices, True)
            up = (v[:, 9:10] + margin - lg).clamp_min(0.0) * plan
            down = (lg - (v[:, 10:11] - margin)).clamp_min(0.0) * (top & other)
            x = x + up @ unit - down @ unit
            xb = x.to(torch.bfloat16)
            tw, ids, _ = moe_ops.moe_router_torch_topk_first(xb, gate)
            s = K3.schedule(ids, es, EL, topk_w=tw, hot2=hot2)
            if kind in ("hot", "hot_x2"):
                ok = (s["hot1_trips"] >= (2 if kind == "hot_x2" else 1) and s["hot2_trips"] == 0
                      and s["full_trips"] == 0 and max(s["nA"]) <= HOT_NA_MAX)
            elif kind == "hot2":
                ok = (s["hot2_trips"] >= 1 and s["hot1_trips"] == 0 and s["full_trips"] == 0
                      and max(s["nA1"]) >= FALLBACK_NA_MIN and max(s["nA2"]) <= HOT_NA_MAX)
            else:
                ok = s["full_trips"] >= 1 and s["hot_trips"] == 0 and max(s["nA"]) >= FALLBACK_NA_MIN
            if ok:
                return xb, pick
    raise RuntimeError(f"v2g self-test: no crafted {kind} rows at T={T} take the planned trips (last schedule "
                       f"{s and s['dbg']})")


def near_tie_rows(x, gate, k: int = moe_ops.TOP_K) -> torch.Tensor:
    """[T] bool: rows whose ordered top-k ids are ambiguous in fp32 (some adjacent gap of the top k + 1 logits, the
    set boundary included, below TIE_GAP). x [T, H], gate [E, H] (any order: the values decide)."""
    v = (x.float() @ gate.float().t()).topk(k + 1, dim=1).values
    return (v[:, :-1] - v[:, 1:]).min(1).values < TIE_GAP


# ------------------------------------------------------------------------------------------- the startup self-test
def self_test(w: dict, device, rows, groups: int, run_fn, host: dict, log=print, shared: str = "torch") -> list:
    """The v2g startup check (module docstring) on the rank's first layer (device weights w, the host operands
    decode_pd kept: host["ref"] / ["wpc"] / ["sh"] / ["gate"] / ["es"]) at every decode row count `rows`, after v2's own
    checks. run_fn(fn, *args) compiles fn (one region) and returns its outputs on the host. Raises RuntimeError with
    the metrics on a failed case; returns the per-case metrics."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF

    if "sh" not in host:
        raise RuntimeError("v2g self-test: no host shared slice kept (fused_device_weights(v2g=True))")
    op_d = DP.fused_op(w)
    sh_d = (w["f_sh_gt"], w["f_sh_dn"])
    gate_d = w["gate"]
    es, EL = host["es"], int(op_d["c_dn"].shape[0])

    v2_lay = bool(w.get("f_v2_layout", SERVED_V2_LAYOUT))
    fn_v2 = MF.run_v2 if v2_lay else MF.run_v2r1

    def f_ref(x, live, gate):  # the v2 path: fill_padded + v2/v2r1 (2 slices if T > 512) + torch shared + add (S0)
        xf = DP.fill_padded(x, live, groups)
        T_ = xf.shape[0]
        if T_ <= DP.V2_MAX_T:
            y2, i2 = fn_v2(xf, op_d, "i0")
            s0 = DP.fused_moe_block(x, w, live, groups, shared, kernel=lambda xs, op: (y2, i2), routed="fused_v2")
        else:
            half = T_ // 2
            ya, ia = fn_v2(xf[:half].contiguous(), op_d, "i0")
            yb, ib = fn_v2(xf[half:].contiguous(), op_d, "i0b")
            y2, i2 = torch.cat([ya, yb], 0), torch.cat([ia, ib], 0)
            slices = iter([(ya, ia), (yb, ib)])
            s0 = DP.fused_moe_block(x, w, live, groups, shared, kernel=lambda xs, op: next(slices), routed="fused_v2")
        tw, tid, _ = moe_ops.moe_router_torch_topk_first(xf, gate)
        return s0, y2, i2, tid, tw, xf

    def f_g(x, live):  # the served launch as the engine runs it (fill index from moe_live in the graph)
        fidx = fill_index_dev(live, groups)
        y, ids = run(x, fidx, op_d, sh_d, "i0")
        return y, ids, fidx

    def f_chk(x, live):  # fill only + the schedule row
        return run_check(x, fill_index_dev(live, groups), op_d)

    def f_g2(x, live):  # plan 127: the served launch on a second NEFF (instance i1: its own qualname, compiled apart)
        return run(x, fill_index_dev(live, groups), op_d, sh_d, "i1")

    def f_ctl(x, live):  # plan 127: today's served (unpipelined) kernel at this T
        return run_control(x, fill_index_dev(live, groups), op_d, sh_d)

    def case(name, T, x, live, x2=None):
        t0 = time.time()
        lv = live > 0.5
        xd, ld = x.to(device), live.to(device)
        s0, y2, i2, tid, tw, xf = run_fn(f_ref, xd, ld, gate_d)
        y4, i4, fidx = run_fn(f_g, xd, ld)
        yc, ic, dbg = run_fn(f_chk, xd, ld)
        src = DP.fill_sources(live, groups)
        # the host schedule of the kernel's own routes (v2r1's ids; the router's weights when the ids are the router's)
        same = torch.equal(i2.long(), tid.long())
        want = K3.schedule(i2.long(), es, EL, topk_w=tw if same else None, hot2=SERVED_HOT2)
        d = dbg.long()
        flip = (i2.long() != tid.long()).any(1)
        tie = near_tie_rows(xf, host["gate"])
        m = dict(case=name, T=T, live_rows=int(lv.sum()),
                 fidx_differ=int((fidx.view(-1).long() != src).sum()),
                 v2_ids_vs_router=int((flip & ~tie).sum()), near_tie_rows=int(tie.sum()),
                 near_tie_flips=int((flip & tie).sum()),
                 ids_vs_v2=_bits_rows(i4.long(), i2.long()),
                 chk_bits_vs_v2=_bits_rows(yc, y2), chk_ids_vs_v2=_bits_rows(ic.long(), i2.long()),
                 dbg_vs_host=int(d[0].tolist() != want["dbg"]), dbg_programs_differ=int(not torch.equal(d[0], d[1])),
                 hot_trips=want["hot_trips"], hot1_trips=want["hot1_trips"], hot2_trips=want["hot2_trips"],
                 full_trips=want["full_trips"],
                 nonfinite=int(not bool(torch.isfinite(y4.float()).all())),
                 pad_rows_not_source=_bits_rows(y4[src >= 0], y4[src[src >= 0]]),
                 zero_rows_nonzero=int((y4[src < 0].float() != 0).any(1).sum()) if bool((src < 0).any()) else 0)
        m["repeat_rows_differ"] = _bits_rows(run_fn(f_g, xd, ld)[0], y4)
        if PIPE_UNI and K3.VARIANTS[served_at(T)].get("pipe_uni"):  # plan 127: today's kernel and a second NEFF
            yk, ik = run_fn(f_ctl, xd, ld)
            y5, i5 = run_fn(f_g2, xd, ld)
            m.update(pipe=served_at(T), control=PIPE_CONTROL[int(T >= SERVED_LARGE_MIN_T and bool(_KERNELS_LARGE))],
                     ctl_rows_differ=_bits_rows(yk, y4), ctl_ids_differ=_bits_rows(ik.long(), i4.long()),
                     neff2_rows_differ=_bits_rows(y5, y4), neff2_ids_differ=_bits_rows(i5.long(), i4.long()))
        if x2 is not None:  # other garbage in the padded rows: every row bitwise the same (padded rows are copies)
            m["garbage_rows_differ"] = _bits_rows(run_fn(f_g, x2.to(device), ld)[0], y4)
        if bool(lv.any()):
            m.update(ref_metrics(y4, s0, block_reference(xf, tw, tid, host), lv))
        else:  # no live row: every row zero on both paths (reported: a -0 / +0 difference is not an error)
            m["rows_bitwise_s0"] = T - _bits_rows(y4, s0)
        m["secs"] = round(time.time() - t0, 1)
        zero = ("fidx_differ", "ids_vs_v2", "chk_bits_vs_v2", "chk_ids_vs_v2", "dbg_programs_differ", "nonfinite",
                "pad_rows_not_source", "repeat_rows_differ", "garbage_rows_differ", "ctl_rows_differ", "ctl_ids_differ",
                "neff2_rows_differ", "neff2_ids_differ")
        if bool(lv.any()):  # zero rows (no live row): the router's tie order and their exact zeros are reported only
            zero += ("v2_ids_vs_router", "dbg_vs_host", "zero_rows_nonzero")
        ok = all(m.get(k, 0) == 0 for k in zero)
        if "ref_delta" in m:
            ok = ok and m["ref_delta"] < TOL_REF_DELTA and m["row_excess_ref"] < ROW_EXCESS_REF
        if name in ("hot", "hot_x2"):  # the case must take the trips it is for (the host model of the router's routes)
            m["coverage"] = (want["hot1_trips"] >= (2 if name == "hot_x2" else 1) and want["hot2_trips"] == 0
                             and want["full_trips"] == 0)
        elif name == "hot2":
            m["coverage"] = want["hot2_trips"] >= 1 and want["hot1_trips"] == 0 and want["full_trips"] == 0
        elif name == "fallback":
            m["coverage"] = want["full_trips"] >= 1 and want["hot_trips"] == 0
        ok = ok and m.get("coverage", True)
        if not ok:
            raise RuntimeError(f"fused decode MoE v2g self-test failed at T={T} case {name}: {m}; schedule device "
                               f"{d.tolist()} host {want['dbg']}")
        return m

    out = []
    H = gate_d.shape[1]
    for i, T in enumerate(rows):
        g = torch.Generator().manual_seed(600 + i)
        N = T // groups
        x = (torch.randn(T, H, generator=g) * (1 + 3 * torch.rand(T, 1, generator=g))).to(torch.bfloat16)
        live = torch.ones(T)
        npad = max(N // 4, 1) if N > 1 else 0
        for gg in range(groups):  # decode_pd.fused_self_test's garbage padding: NaN, the last row 1e4, an idle group
            if npad:
                live[gg * N + N - npad:(gg + 1) * N] = 0.0
                x[gg * N + N - npad:(gg + 1) * N] = float("nan")
                x[(gg + 1) * N - 1] = 1e4
        if groups > 1:
            live[(groups - 1) * N:] = 0.0
            x[(groups - 1) * N:] = float("nan")
        x2 = x.clone()
        x2[live < 0.5] = (torch.randn(int((live < 0.5).sum()), H, generator=g) * 50).to(torch.bfloat16)
        out.append(case("random", T, x, live, x2))
        if T > K3.PMAX:
            kinds = ("hot", "hot2", "fallback") if SERVED_HOT2 else ("hot", "fallback")
            if PIPE_UNI and T - T // 8 > 2 * K3.PMAX:  # V13: a hot expert's slot reloaded across >= 2 pipelined trips
                kinds += ("hot_x2",)
            for k, kind in enumerate(kinds):
                xc, pick = crafted_rows(T, kind, host["gate"], es, EL, seed=700 + 10 * i + k, hot2=SERVED_HOT2)
                out.append(dict(case(kind, T, xc, torch.ones(T)), experts=list(pick)))
    T = max(rows)
    out.append(case("no_live", T, torch.full((T, H), float("nan"), dtype=torch.bfloat16), torch.zeros(T)))
    log("fused decode MoE v2g self-test passed: " + ", ".join(
        f"T={m['T']} {m['case']} ref_delta {m.get('ref_delta', 0):.1e} row_excess {m.get('row_excess_ref', 0):.1e} "
        f"rel_s0 {m.get('rel_s0', 0):.2e} "
        f"trips {m['hot1_trips']}h1/{m['hot2_trips']}h2/{m['full_trips']}f "
        f"ties {m['near_tie_flips']}/{m['near_tie_rows']}"
        + (f" = {m['control']} (2 NEFFs)" if "control" in m else "")
        for m in out))
    for T in rows:  # the served decode steps run their instances in regions at every row count (j313: T 64 is one)
        out += region_check(T, op_d, sh_d, run_fn, device, H, log=log)
    return out


class _RegionShim:
    """decode_pd.v2_region_check's kernel module: run_v2r1(x, op, tag) -> the v2g served launch of instance tag on x's
    rows as they are (every row live: fidx the identity)."""

    def __init__(self, sh):
        self.sh = sh

    def run_v2r1(self, x, op, tag):
        fidx = torch.arange(x.shape[0], dtype=torch.int32, device=x.device).reshape(-1, 1)
        return run(x, fidx, op, self.sh, tag)


def region_check(T: int, op_d: dict, sh_d: tuple, run_fn, device, H: int, log=print) -> list:
    """The in-region form of the v2g launch at T rows: decode_pd.v2_region_check (per tag group, one compiled region
    chaining every instance, bitwise equal to single launches; the region NEFF's per-core scratch) on `run`."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    try:
        out = DP.v2_region_check(T, op_d, run_fn, device, H, _RegionShim(sh_d),
                                 log=lambda s: log(s.replace("MoE v2 in-region", "MoE v2g in-region")))
    except RuntimeError as e:
        raise RuntimeError(f"v2g: {e}") from e
    for m in out:
        m["case"] = "v2g_region"
    return out
