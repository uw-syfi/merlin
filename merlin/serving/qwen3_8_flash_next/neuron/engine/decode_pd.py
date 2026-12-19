"""PD_DECODE_8C (plan 56): the 8-chip disaggregated decode engine's own pieces. The engine is the served Engine with
profile PD_DECODE_8C (attention TP4 x DP8, MoE EP32, kv_shards 2, MTP k = 2); this module holds what that profile adds:

- the fused decode MoE layer (EngineConfig.impls moe_routed "fused_decode"): plan 50's round-1 kernel
  (ops/moe_decode_fused_r1_nki.py, its OOB-safe form of 1021925: every DMA at oob_mode error; j204 463.7 us per layer at
  EP32 with collectives) does router + exact top-10 + the rank's FP8 x8pc experts + the routed sum in ONE NKI launch on
  the world-gathered rows, between the engine's all-gather and reduce-scatter (program.py `world_block`), in every
  decode-like forward (verify, MTP passes 1 and 2: <= 192 rows, one launch). The prefill-like forwards (the bench's
  context-building prefill and MTP prefill: 4,096 gathered rows) run the same operands as fixed-shape XLA ops
  (`dense_routed`): j210's prefill layer region with the kernel on 16 consecutive 256-row slices failed neuronx-cc
  (NCC_INLA001) on every rank and bucket. (`fused_routed` keeps the sliced form for T > 256: its glue is tested.) The
  experts are held once, re-encoded x8pc at load (`fused_device_weights`; the checkpoint's block-scaled bytes are
  dropped), and the shared expert (its I_s / world slice on every gathered row) is added in fp32 as `moe_block` does.
- padded rows (plan 49's rule; the round-1 kernel has no valid-row mask: round 2's masked kernel failed j204's router
  self-test): a padded row's x (step input moe_live = 0.0: a decode batch's padding requests, a prefill chunk's pad
  tail, an idle group) is replaced by its chip's first live row (`fill_padded`; a chip with no live row takes the
  first live chip's), so the kernel's routing never reads pool garbage and the padded rows' outputs (dropped by the
  engine: they only reach their own rows) are finite. Unlike plan 49's masked kernels, the padded rows (copies of
  live rows) DO enter the kernel's expert schedule (counts, tiles), and the kernel sums a token's experts in an order
  that depends on that schedule: every fused-MoE call of this engine (the verify forward, MTP passes 1 and 2) is
  batch-composition dependent (a live row's sum depends on which rows are live and how many padded rows copy whom),
  but not on the padded rows' memory. Bitwise determinism (D1 == D2) is claimed for identical compositions only. The
  prefill-like forwards' dense path has no expert schedule: its rows are independent.
- moe_routed "fused_decode_v2" (plan 65 stage 2): the same block with plan 65's v2 kernel
  (ops/moe_decode_fused_v2_nki.py, r1's weight layout: the same f_* operands) in ONE launch for T <= 512 world rows
  (B12 / B16 verify: 288 / 384; j253: 271.7 us at 384 vs r1's two launches ~522), one qualname per in-region
  instance: tag i(layer mod 4) for the decoder layers (a "block" region holds 4 consecutive MoE layers), m1 / m2 for
  MTP passes 1 / 2 (`v2_tag`). Its live rows are bitwise independent of the batch composition (union-tile schedule,
  fp32 sums per row in a fixed expert order); padded rows are still filled (`fill_padded`: finite inputs).
- moe_routed "fused_decode_v2g" (plan 86 stage 2; ops/moe_decode_v2g.py, kernel ops/moe_decode_v2g_nki.py): the whole
  block in ONE launch per MoE block: the fill (row gathers by a fill index the graph builds from moe_live), v2's
  routed sum with overflow trips over each program's hot expert, the shared slice (f_sh_gt / f_sh_dn, built at load)
  and the bf16 add. Same instances (`v2_tag`); ids and routed sums bitwise v2's; j304 per launch at T 384: 414.6 ->
  312.1 us on typical routes, 565.3 -> 357.0 us on hot ones. Its startup self-test runs after v2's (v2 is its
  reference: `fused_self_test` v2g).
- the startup self-test of that kernel at every row count the run uses (`fused_self_test`).
- G1 (EngineConfig.impls gdn_decode "g1", plan 46's ops/gdn_layer_nki.gdn_core_tkg: in_proj + the deferred MTP state
  commit + the L-token core + out_proj in one NKI launch per GDN layer, -94.5 us per layer on device at TP4 B8 L3,
  j178 / j183). Its pools per GDN layer: the window gdn_win [S, 3 + L, C] (rows 0..2 the taps before the previous
  verify step, rows 3.. its L inputs, channels program-major) and the pending record gdn_pend [S, P 128 PW] next to
  the shared ssm pool (S_base, [HV, k, v] as the engine's); the classic conv pool stays the prefill's. A request's
  GDN state lives in its home slot slots[0] (no candidate slots: the PLE conv keeps them); the step input g1_* is
  (home slot, conv read row slot W6 + acc, conv write row, one-hot of acc) with acc = Request.g1_acc, the previous
  verify step's committed token count (0 fresh from prefill, a + 1 after a verify with a accepted drafts): the kernel
  folds the previous step's record at entry. The prefill's last chunk writes the window's rows 0..2 from the classic
  conv state (`g1_window_from_conv`); a prefill after a G1 decode step is refused (the classic pools are stale). A
  batch of B > 4 requests runs padded to a multiple of 4 (the kernel's fold tiles: B10 -> 12, padded requests on
  scratch slot 0 with acc 0). EngineConfig.g1_drop_classic drops the classic in / out projection layouts
  (qkvzba / out, 1.04 GB per rank at TP4) after the G1 ones are built; a prefill rebuilds them in-graph from
  g1_wi / g1_wo (`g1_classic_proj`: pure permutations of the same bf16 values, exact). gdn_g1_variant "g1_main"
  (main's profiles) runs origin/main's kernel (ops/gdn_layer_main_nki.py, a verbatim copy) through main's call: one
  launch per layer, no B03 tags, no chunks (`g1_gdn`).
- the PLE window (EngineConfig.ple_window, with G1): the PLE conv pool keeps Ls + L rows per slot, the state before
  the previous verify step (Ls rows) then that step's L conv inputs; a verify reads rows [acc, acc + Ls) of the home
  slot (the state after the acc committed tokens, the same Request.g1_acc as G1; step input ple_rows) and writes all
  Ls + L rows back; a prefill chunk reads and writes rows 0..Ls-1 (acc 0). No candidate slots are left:
  slots_per_request 1 (`ple_window_*`).

The KV / state import record (Phase 3) lives in pd_record.py (no torch at import: the prefill side imports it too).
"""

from __future__ import annotations

import contextlib
import io
import json
import tarfile
import time

import numpy as np
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

FUSED_IMPL = "fused_decode"
FUSED_V2_IMPL = "fused_decode_v2"  # plan 65's v2 kernel, one launch per MoE block (T <= V2_MAX_T)
FUSED_V2G_IMPL = "fused_decode_v2g"  # plan 86: the whole block (fill + v2 hot trips + shared + add) in one launch
FUSED_IMPLS = (FUSED_IMPL, FUSED_V2_IMPL, FUSED_V2G_IMPL)
FUSED_T = 256  # moe_decode_fused_r1_nki.MAX_T: rows per kernel launch (T even, T / 2 <= 128 per LNC2 program)
V2_MAX_T = 512  # moe_decode_fused_v2_nki.MAX_T
V2G_MAX_T = 1024  # moe_decode_v2g_nki.MAX_T (single launch for B24 K=2/3 T=576/768 & B32 K=3 T=1024)
FUSED_KEYS = ("f_gate_t", "f_e0", "f_w_gu", "f_c_gu", "f_w_dn", "f_c_dn")
DROP_KEYS = ("w_gu", "w_gu_s", "w_down", "w_down_s")  # the checkpoint's block-scaled FP8 experts: not kept
# the expert kernel's own tolerance (moe_fp8x8.x8_self_test / plan 50's p50 `x8_ok`): Frobenius rel < TOL_EMU and every
# live row < 5 TOL_EMU against the gu-numerics emulation; rel < TOL_REF and every row < 2 TOL_REF against the fp32
# reference on the checkpoint's own bytes; rows without a local expert exactly 0
TOL_EMU, TOL_REF = 1e-2, 0.08
_HOST_TEST: dict = {}  # the first converted layer's host operands (the self-test's references)


def release_host_test() -> int:
    """Drop the self-test's host operands once it has run (Engine, after fused_self_test): the first layer's FP8
    experts, their per-channel copies and kernel operands stay in host memory for the rank's life otherwise (plan
    62's residual: private memory every decode rank holds at ready). Returns the tensor bytes released."""
    n = 0
    stack = list(_HOST_TEST.values())
    while stack:
        v = stack.pop()
        if isinstance(v, torch.Tensor):
            n += v.numel() * v.element_size()
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
    _HOST_TEST.clear()
    return n


def uses_fused(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") in FUSED_IMPLS


def uses_v2(ecfg) -> bool:
    """The v2 kernel family (v2, v2g): decode rows only, v2's self-test (v2g's reference)."""
    return ecfg.impls.get("moe_routed") in (FUSED_V2_IMPL, FUSED_V2G_IMPL)


def uses_v2g(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == FUSED_V2G_IMPL


def uses_v2_layout(ecfg) -> bool:
    """True when the engine stores f_w_gu / f_w_dn in partition-major v2 layout (`moe_decode_fused.v2_operands`,
    0 extra HBM bytes): active when moe_routed == 'fused_decode_v2g' and `moe_decode_v2g.SERVED_V2_LAYOUT`."""
    if not uses_v2g(ecfg):
        return False
    try:
        return bool(_v2g().SERVED_V2_LAYOUT)
    except ModuleNotFoundError:  # a host without nki: the served pair (moe_decode_v2g.SERVED_DEFAULT) is v2-layout
        return True
def routed_of(impl: str) -> str:
    """fused_moe_block's routed form of a moe_routed impl value."""
    return {FUSED_V2_IMPL: "fused_v2", FUSED_V2G_IMPL: "fused_v2g"}.get(impl, "fused")


def v2_launch_rows(T: int, v2g: bool = False) -> int:
    """World rows of one v2 / v2g kernel launch for T gathered rows.
    v2g runs T <= V2G_MAX_T (1024) in ONE launch (B24 K=2/3 T=576/768, B32 K=3 T=1024); v2 splits 512 < T <= 1024."""
    lim = V2G_MAX_T if v2g else V2_MAX_T
    return T // 2 if lim < T <= 2 * lim and T % 4 == 0 else T


def v2_tag(layer, prefix: str = "", stride: int = 4) -> str:
    """The v2 / v2g instance of a MoE block: i(layer mod stride) for decoder layer `layer` (stride=4 for 'block',
    8 for 'block8', 12 for 'block12' so every in-region MoE launch has a distinct B03 __qualname__ while middle blocks
    share one template), m1 for MTP pass 1, m2..m6 for MTP passes 2..6 (the decode chain's stages prefixed 'p2.'..)."""
    if isinstance(layer, int):
        return f"i{layer % stride}"
    if prefix:
        p = prefix.rstrip(".")
        if p.startswith("p") and p[1:].isdigit():
            return f"m{p[1:]}"
        return "m2"
    return "m1"


def _mf():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF

    return MF


def _v2g():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

    return V2G


# ------------------------------------------------------------------------------------------ weights
def fused_host_operands(m: dict) -> dict:
    """The kernel operands of one rank's layer (host): moe_decode_fused.fused_operands on the rank's FP8 experts
    (shard_moe_sliced's w_gu / w_gu_s / w_down / w_down_s in Trainium e4m3 + block scales, gate [E, H] in physical
    order, expert_start)."""
    MF = _mf()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD

    w = dict(gate=m["gate"], expert_start=int(m["expert_start"]), **{k: m[k] for k in DROP_KEYS})
    wpc = FD.pc_weights(w)
    return dict(op=MF.fused_operands(w, wpc), wpc=wpc)


def fused_device_weights(m: dict, device, keep_host: bool = False, v2g: bool = False,
                         v2_layout: bool = False) -> dict:
    """Host MoE dict of one rank (weights.shard_moe_sliced) -> the device dict of the fused path: the router gate and
    the shared expert as moe_ops.to_device does (BF16), the kernel operands f_* in their own dtypes (gate_t BF16, e0
    int32, x8pc experts float8_e4m3fn, scales fp32), no block-scaled experts. keep_host: remember this layer's host
    operands for `fused_self_test` (the first layer). v2g (moe_routed "fused_decode_v2g"): also the shared slice in
    the v2g kernel's layout (f_sh_gt [H, 2 I_s + 1] / f_sh_dn [I_s, H], ~0.3 MB per layer; the prefill-like forwards
    keep reading sh_*), and with keep_host the host sh_* (the v2g self-test's fp32 reference). v2_layout: store
    f_w_gu / f_w_dn partition-major contiguous (`moe_decode_fused.v2_operands`, the v2g decode kernel's layout)."""
    h = fused_host_operands(m)
    op = _mf().v2_operands(h["op"]) if v2_layout else h["op"]
    rest = {k: v for k, v in m.items() if k not in DROP_KEYS}
    d = moe_ops.to_device(rest, device)
    for k, v in op.items():
        d[f"f_{k}"] = v.contiguous().to(device)
    d["f_v2_layout"] = bool(v2_layout)
    if v2g:
        d.update(_v2g().device_shared(m, device))
    if keep_host and not _HOST_TEST:
        _HOST_TEST.update(h, ref={k: m[k] for k in DROP_KEYS}, gate=m["gate"].to(torch.bfloat16),
                          es=int(m["expert_start"]))
        if v2g:
            _HOST_TEST["sh"] = {k: m[k].to(torch.bfloat16) for k in _v2g().SH_KEYS}
    return d


def fused_op(w: dict) -> dict:
    """The device operand dict moe_decode_fused.run_r1 takes, from the engine's layer weights (f_* keys)."""
    return {k[2:]: w[k] for k in FUSED_KEYS}


# ------------------------------------------------------------------------------------------ the MoE block
def fill_padded(rows, live, groups: int):
    """rows [T, H] world-gathered (`groups` contiguous groups of T / groups rows: the DP groups, or every rank's copy
    of its group's rows; a group has a live row iff its first row is live), live [T] fp32 (1.0 live / 0.0 padded) ->
    rows with every padded row replaced by its group's first row, or by the first live group's first row when its
    group has none (zeros when no row is live). Elementwise selects only (no row gather), static shapes, no host
    read; a live row is bitwise unchanged."""
    T, H = rows.shape
    N = T // groups
    assert N * groups == T, (T, groups)
    lv = (live > 0.5).view(groups, N)
    r3 = rows.view(groups, N, H)
    first = r3[:, 0]                                                     # [groups, H]
    has = lv[:, 0]
    one = has & (torch.cumsum(has.to(torch.int32), 0) == 1)              # the first live group (one-hot)
    any_first = torch.where(one[:, None], first, torch.zeros_like(first)).float().sum(0).to(rows.dtype)  # exact
    fb = torch.where(has[:, None], first, any_first[None, :])
    return torch.where(lv[..., None], r3, fb[:, None, :]).reshape(T, H)


def fill_sources(live, groups: int) -> torch.Tensor:
    """Host: the row each row of `fill_padded` holds (itself, its group's first row, the first live group's first
    row; -1: zeros) -> [T] int64."""
    T = live.shape[0]
    N = T // groups
    lv = (live > 0.5).view(groups, N)
    has = lv[:, 0]
    g0 = int(has.nonzero()[0]) if bool(has.any()) else -1
    src = torch.arange(T).view(groups, N).clone()
    for g in range(groups):
        fb = g * N if bool(has[g]) else (g0 * N if g0 >= 0 else -1)
        src[g][~lv[g]] = fb
    return src.reshape(T)


def fused_routed(x, w: dict, kernel=None, v2: bool = False, tag: str = "i0"):
    """The rank's routed sum [T, H] BF16 of world-gathered rows x [T, H] (T even): round 1, one fused-kernel launch
    per FUSED_T-row slice; v2, ONE launch of v2 instance `tag` (T <= V2_MAX_T). kernel(x_slice, op) -> (y, ids):
    default the round-1 / v2 entry on the LNC2 grid."""
    op = fused_op(w)
    T = x.shape[0]
    assert T % 2 == 0, T
    if v2:
        if T <= V2_MAX_T:
            kfn = kernel or (lambda xs, op: _mf().run_v2r1(xs, op, tag))
            return kfn(x.contiguous(), op)[0]
        if T <= 2 * V2_MAX_T and T % 4 == 0:
            half = T // 2
            k0 = kernel or (lambda xs, op: _mf().run_v2r1(xs, op, tag))
            k1 = kernel or (lambda xs, op: _mf().run_v2r1(xs, op, f"{tag}b"))
            return torch.cat([k0(x[:half].contiguous(), op)[0], k1(x[half:].contiguous(), op)[0]], 0)
        raise ValueError(f"fused_routed v2: {T} rows > {V2_MAX_T} (must be <= {2 * V2_MAX_T} and divisible by 4)")
    kernel = kernel or (lambda xs, op: _mf().run_r1(xs, op))
    ys = [kernel(x[t0:t0 + FUSED_T].contiguous(), op)[0] for t0 in range(0, T, FUSED_T)]
    return ys[0] if len(ys) == 1 else torch.cat(ys, 0)


def _block_scale(y, s):
    """y [T, n * 128] fp32 times per-128-column scales s [n] (static reshape, no gather)."""
    T, C = y.shape
    return (y.view(T, C // 128, 128) * s.float().view(1, C // 128, 1)).view(T, C)


def dense_routed(x, w: dict, router: str = "torch_topk_first", v2_layout: bool | None = None):
    """The rank's routed sum [T, H] fp32 of world-gathered rows x [T, H] on the fused path's own device operands (f_*),
    as fixed-shape XLA ops, no NKI kernel: the XLA router (the fused kernel's top-10 ids equal it bitwise: plan 50 j189,
    the S1 self-test), the rank's E_L local experts dense over every row (affinity 0 for rows not routed there), each
    expert's x8pc FP8 gate/up and down weights read as BF16 (exact; un-permuted in-graph when v2_layout=True) with
    their per-128-column fp32 scales, h = silu(g) u rounded to BF16, fp32 sums. x is not quantized (the kernel's token
    FP8 step is the one numeric difference from moe_decode_fused.routed_emulation). Rows are independent (no expert
    schedule, so no batch-composition dependence). Prefill-like forwards use it (the bench's context build and MTP
    prefill): j210, the prefill layer region holding 16 fused-kernel launches (4,096 world rows in 256-row slices)
    failed neuronx-cc with NCC_INLA001 on every rank and bucket, while the one-launch decode regions compiled."""
    tw, tid, _ = moe_ops.IMPLS["moe_router"][router](x, w["gate"])
    EL = w["f_w_gu"].shape[0]
    T, H = x.shape
    I = w["f_w_dn"].shape[1] // H
    v2_lay = bool(w.get("f_v2_layout", False)) if v2_layout is None else bool(v2_layout)
    lid = tid.to(torch.int32) - w["f_e0"].view(1, 1)                                  # [T, K] local expert ids
    ar = torch.arange(EL, dtype=torch.int32, device=x.device)
    aff = (tw.float().unsqueeze(-1) * (lid.unsqueeze(-1) == ar).float()).sum(1)       # [T, E_L] fp32
    xb = x.to(torch.bfloat16)
    out = None
    for e in range(EL):
        if v2_lay:
            wg_e = w["f_w_gu"][e].to(torch.bfloat16).view(128, H // 128, 2 * I).permute(1, 0, 2).reshape(H, 2 * I)
            wd_e = w["f_w_dn"][e].to(torch.bfloat16).view(128, I // 128, H).permute(1, 0, 2).reshape(I, H)
        else:
            wg_e = w["f_w_gu"][e].view(H, 2 * I).to(torch.bfloat16)
            wd_e = w["f_w_dn"][e].view(I, H).to(torch.bfloat16)
        g = _block_scale(torch.matmul(xb, wg_e).float(), w["f_c_gu"][e])
        h = (torch.nn.functional.silu(g[:, :I]) * g[:, I:]).to(torch.bfloat16)
        y = _block_scale(torch.matmul(h, wd_e).float(), w["f_c_dn"][e])
        y = y * aff[:, e:e + 1]
        out = y if out is None else out + y
    return out


def fused_moe_block(x, w: dict, live, groups: int, shared: str = "torch", kernel=None, routed: str = "fused",
                    tag: str = "i0", fidx=None, v2_layout: bool | None = None):
    """The partial MoE output [T, H] of one rank (moe_block's contract) on the fused path: padded rows filled
    (`fill_padded`), the routed sum (routed "fused": plan 50's kernel on 256-row slices, the decode-like forwards;
    "fused_v2": plan 65's v2 instance `tag` in one launch; "dense": `dense_routed`, the prefill-like forwards), plus
    the shared expert's slice on every (filled) row in fp32, rounded once. routed "fused_v2g" (plan 86): all of it in
    one launch of v2g instance `tag` (the torch shared expert's numerics in the kernel; f_sh_gt / f_sh_dn), with
    optional precomputed `fidx` hoisted once per decode step."""
    assert routed in ("fused", "fused_v2", "fused_v2g", "dense"), routed
    if routed == "fused_v2g":
        return _v2g().block(x, fused_op(w), (w["f_sh_gt"], w["f_sh_dn"]), live, groups, tag, fidx=fidx).to(x.dtype)
    xf = fill_padded(x, live, groups)
    out = (dense_routed(xf, w, v2_layout=v2_layout) if routed == "dense"
           else fused_routed(xf, w, kernel, v2=routed == "fused_v2", tag=tag).float())
    if w.get("sh_gate") is not None:
        out = out + moe_ops.IMPLS["shared_expert"][shared](xf, w["sh_gate"], w["sh_up"], w["sh_down"],
                                                          w["sh_gate_w"]).float()
    return out.to(x.dtype)


# ------------------------------------------------------------------------------------------ self-test
def _x8_metrics(y, emu, ref, live) -> dict:
    """p50.x8_metrics restricted to the rows `live` (bool [T])."""
    y, emu, ref = y.float()[live], emu.float()[live], ref.float()[live]
    on = ref.norm(dim=1) > 0
    r = dict(nonfinite=float(not bool(torch.isfinite(y).all())), dead_rows_nonzero=float((y[~on] != 0).sum()),
             live_rows=float(on.sum()))
    for nm, b in (("emu", emu), ("ref", ref)):
        r[f"rel_{nm}"] = float((y - b).norm() / b.norm().clamp_min(1e-30))
        rows = (y - b).norm(dim=1)[on] / b.norm(dim=1)[on]
        r[f"row_max_{nm}"] = float(rows.max()) if bool(on.any()) else 0.0
    return r


def _x8_ok(m: dict) -> bool:
    return (m["nonfinite"] == 0 and m["dead_rows_nonzero"] == 0 and m["rel_emu"] < TOL_EMU
            and m["row_max_emu"] < 5 * TOL_EMU and m["rel_ref"] < TOL_REF and m["row_max_ref"] < 2 * TOL_REF)


def fused_self_test(w: dict, device, rows=(192, 64, 32, 256), groups: int = 8, run=None, log=print, v2: bool = False,
                    decode_rows=None, v2g: bool = False, v2g_rows=None) -> list:
    """Device startup check of the fused decode MoE kernel on the rank's first layer (its device weights `w`; the host
    operands the conversion kept) at every world-gathered row count of the run (`rows`; each a multiple of `groups`),
    before serving or timing:
      - real-scale random rows, the last quarter of each group's rows padded with garbage (NaN, then 1e4) and live = 0
        on them, through `fill_padded` + the kernel (one compiled region, as the engine runs it);
      - the kernel's top-10 ids bitwise equal (same order) to the XLA router's on the device (fp32 logits, top-10,
        softmax: moe_router_torch_topk_first) on the filled rows;
      - its routed sum within the expert kernel's tolerance (`_x8_ok`) of the gu-numerics emulation on the x8pc bytes
        and of the fp32 reference on the checkpoint's own bytes, on the live rows; every row finite;
      - every output row finite (the padded rows' copies of their source rows included; reported: how many padded
        rows' outputs differ from their source rows');
      - plan 49's garbage padding: the same live rows with other garbage (random values) in the padded rows give
        bitwise the same live outputs;
      - report only (`concentrated_routing`, the last entry): at the largest row count the run's decode uses, every
        row a copy of one of 4 source rows, so each routed expert holds >= T / 4 rows (past one 32-row tile): rows
        off the emulation (a capacity drop of a (row, expert) pair would show there; the schedule's tile bound is
        sum_e ceil(c_e / R) <= E_L + T 10 / R, so none is expected) and the copies' spread (one source row's outputs
        at different tiles / programs: the kernel's batch-composition dependence, bitwise and relative).
    v2 (moe_routed "fused_decode_v2"): the same checks on the v2 kernel (instance i0, one launch per T), then
    `v2_region_check` at the largest decode row count (decode_rows: the rows the decode steps run, default `rows`):
    the engine's in-region form, every v2 instance in a chain of launches in one compiled region, bitwise equal to
    single launches, with the region NEFF's per-core scratch (def.json) checked.
    v2g (moe_routed "fused_decode_v2g", with v2): then plan 86's check of the v2g launch against the v2 path at every
    decode row count (`moe_decode_v2g.self_test`: bitwise ids / routed sums / fill / schedule, the fp32-reference
    criterion of j304, hot and fallback trips on crafted rows, its in-region form).
    Raises RuntimeError with both sides on a mismatch; returns the per-case metrics."""
    MF = _mf()
    if not _HOST_TEST:
        raise RuntimeError("fused_self_test: no host operands kept (fused_device_weights(keep_host=True))")
    if run is None:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        def run(fn, *args):
            return [t.cpu() for t in rt.compile(fn)(*args)]

    H = _HOST_TEST
    op_d = fused_op(w)
    v2_lay = bool(w.get("f_v2_layout", False))
    gate_d = w["gate"]
    out = []

    def dev_fn(x, live, gate):
        xf = fill_padded(x, live, groups)
        if v2:
            y, ids = MF.run_v2(xf, op_d, "i0") if v2_lay else MF.run_v2r1(xf, op_d, "i0")
        else:
            y, ids = MF.run_r1(xf, op_d)
        tw, tid, _ = moe_ops.moe_router_torch_topk_first(xf, gate)
        return y, ids, tid, tw, xf

    for i, T in enumerate(rows):
        t0 = time.time()
        g = torch.Generator().manual_seed(500 + i)
        N = T // groups
        x = (torch.randn(T, gate_d.shape[1], generator=g) * (1 + 3 * torch.rand(T, 1, generator=g))).to(torch.bfloat16)
        live = torch.ones(T)
        npad = max(N // 4, 1) if N > 1 else 0
        for gg in range(groups):
            if npad:
                live[gg * N + N - npad:(gg + 1) * N] = 0.0
                x[gg * N + N - npad:(gg + 1) * N] = float("nan")
                x[(gg + 1) * N - 1] = 1e4
        if groups > 1:  # one idle group: every row padded (its rows take the first live group's first row)
            live[(groups - 1) * N:] = 0.0
            x[(groups - 1) * N:] = float("nan")
        y, ids, tid, tw, xf = run(dev_fn, x.to(device), live.to(device), gate_d)
        lv = live > 0.5
        # plan 49's garbage-padding check: other garbage (random values) in the padded rows, the live rows bitwise
        # equal (the fill makes every padded row a copy of a live row, so the kernel's schedule and the live rows'
        # sums do not depend on the padded rows' memory)
        x2 = x.clone()
        x2[~lv] = (torch.randn(int((~lv).sum()), x.shape[1], generator=g) * 50).to(torch.bfloat16)
        y2 = run(dev_fn, x2.to(device), live.to(device), gate_d)[0]
        xf_h = fill_padded(x, live, groups)
        if not torch.equal(xf.view(torch.int16), xf_h.view(torch.int16)):
            raise RuntimeError(f"fused MoE self-test T={T}: device fill_padded differs from the host's")
        if not bool(torch.isfinite(xf_h.float()).all()):
            raise RuntimeError(f"fused MoE self-test T={T}: a filled row is not finite")
        emu = MF.routed_emulation(xf_h, tw.float(), tid.long(), H["wpc"], H["es"], "gu").bfloat16()
        ref = moe_ops.routed_fp8_reference(xf_h, tw.float(), tid.long(), H["ref"], H["es"])
        m = dict(T=T, rows_ids_differ=int((ids.long() != tid.long()).any(1).sum()),
                 **_x8_metrics(y, emu, ref, lv))
        src = fill_sources(live, groups)
        m["pad_rows_not_source"] = int((y.view(torch.int16) != y[src].view(torch.int16)).any(1).sum())
        m["all_finite"] = bool(torch.isfinite(y.float()).all())
        m["live_rows_differ_garbage"] = int((y[lv].view(torch.int16) != y2[lv].view(torch.int16)).any(1).sum())
        m["secs"] = round(time.time() - t0, 1)
        out.append(m)
        # pad_rows_not_source is reported, not graded: a padded row repeats its source row's input, but the kernel
        # may place the two copies in different row tiles (their outputs are dropped either way)
        ok = m["rows_ids_differ"] == 0 and _x8_ok(m) and m["all_finite"] and m["live_rows_differ_garbage"] == 0
        if not ok:
            r = int(((y.float() - emu.float()).norm(dim=1) / emu.float().norm(dim=1).clamp_min(1e-30))
                    .masked_fill(~lv, -1).argmax())
            raise RuntimeError(f"fused decode MoE self-test failed at T={T}: {m}; row {r}: kernel "
                               f"{y[r, :6].tolist()} emulation {emu[r, :6].tolist()} ids {ids[r].tolist()} "
                               f"router {tid[r].tolist()}")
    log(f"fused decode MoE ({'plan 65 v2' if v2 else 'plan 50 r1'}) self-test passed: " + ", ".join(
        f"T={m['T']} rel_emu {m['rel_emu']:.2e} rel_ref {m['rel_ref']:.2e}" for m in out))
    dec = list(decode_rows or ()) or [T for T in rows if T < FUSED_T] or list(rows)
    out.append(concentrated_routing(max(dec), dev_fn, run, device, gate_d, H, MF))
    log(f"fused decode MoE concentrated routing (report): {out[-1]}")
    if v2:
        out += v2_region_check(max(dec), op_d, run, device, gate_d.shape[1], MF, log=log, v2_layout=v2_lay)
    if v2g:
        out += _v2g().self_test(w, device, sorted(v2g_rows or dec), groups, run, H, log=log)
    return out


V2_REGIONS = (("i0", "i1", "i2", "i3"), ("m1", "m2"))  # a decode "block" region's 4 MoE layers; the MTP passes
TINY = 2.0 ** -100  # chain coupling: x_j = X_j + 2^-100 y_{j-1} (launch j waits for j - 1; X_j's values kept)


def neff_core_vars(path) -> dict:
    """The per-core internal ("virtual") vars of a compiled NEFF (a 1024-byte header, then a tar with one
    sgNN/def.json per physical core of the logical core): {"sgs", "core0_only", "core1_only", "core1_spills"} (name ->
    bytes; names without the ":" prefix and "_sg0000" suffix). An LNC2 kernel's shared scratch is one buffer when core
    1's program names core 0's var (a "remote" entry, not virtual) and two when core 1 defines its own: core1_only
    non-empty (plan 65's j247 / j251: each core then saw only its own rows of the "shared" tables). The allocator's
    spill buffers (names with "spill", any case: "_spill_6711_i1", "-t9456_i1_SpillSave2"; private to a program by
    construction) are listed apart: core 1 may spill where core 0 does not (host compiles of B16 decode regions)."""
    with open(path, "rb") as f:
        t = tarfile.open(fileobj=io.BytesIO(f.read()[1024:]), mode="r:*")
    sgs = sorted({n.split("/")[0] for n in t.getnames() if n.startswith("sg") and n.endswith("/def.json")})
    defs = []
    for sg in sgs:
        d = json.load(t.extractfile(f"{sg}/def.json"))
        defs.append({k.split(":")[-1].replace("_sg0000", ""): v.get("size") for k, v in d["var"].items()
                     if v.get("type") == "virtual"})
    a, c = (defs + [{}, {}])[:2]
    c1 = {k: v for k, v in c.items() if k not in a}
    return dict(sgs=sgs, core0_only={k: v for k, v in a.items() if k not in c},
                core1_only={k: v for k, v in c1.items() if "spill" not in k.lower()},
                core1_spills={k: v for k, v in c1.items() if "spill" in k.lower()})


@contextlib.contextmanager
def neff_capture(what: str = ""):
    """The NEFF paths the lite backend builds executables from inside the block (fresh compiles and compile-cache
    hits alike; nothing off the device runtime, or when dynamo reuses an executable it already built). what: a
    label for the caller's stand-ins (tests)."""
    got = []
    try:
        from libtorch_neuronx_lite.compile import backend as B

        real = B.build_executable
    except (ImportError, AttributeError):
        yield got
        return

    def rec(*a, **k):
        got.append(k.get("neff_filename", a[1] if len(a) > 1 else None))
        return real(*a, **k)

    B.build_executable = rec
    try:
        yield got
    finally:
        B.build_executable = real


def v2_region_check(T: int, op_d: dict, run, device, H: int, MF, regions=V2_REGIONS, log=print,
                    capture=neff_capture, v2_layout: bool = False) -> list:
    """fused_self_test's in-region form of the v2 kernel at T world rows: per tag group of `regions`, one compiled
    region chains a launch of each instance (x_j = X_j + 2^-100 y_{j-1}: real-scale random X, the region also returns
    the x_j it fed), and every launch's y / ids must equal bitwise a single launch (its own region) on that x_j. The
    region NEFF's def.json: no internal var that core 1's program defines and core 0's does not (`neff_core_vars`),
    graded when the single-launch NEFF has none either (both NEFFs captured: on the device runtime); the counts
    are reported either way. Raises RuntimeError on a failed case."""
    run_v2_fn = MF.run_v2 if (v2_layout and hasattr(MF, "run_v2")) else MF.run_v2r1

    def single(x):
        return run_v2_fn(x, op_d, "i0")

    out, s_vars = [], None
    for k, tags in enumerate(regions):
        def chain(xs, tags=tags):
            h, ys, ids, xin = None, [], [], []
            for j, tg in enumerate(tags):
                x = xs[j] if h is None else xs[j] + h * TINY
                y, i = run_v2_fn(x, op_d, tg)
                h = y
                ys.append(y)
                ids.append(i)
                xin.append(x)
            return torch.stack(ys), torch.stack(ids), torch.stack(xin)

        t0 = time.time()
        g = torch.Generator().manual_seed(900 + k)
        n = len(tags)
        xs = (torch.randn(n, T, H, generator=g) * (1 + 3 * torch.rand(n, T, 1, generator=g))).to(torch.bfloat16)
        with capture("region") as r_neff:
            ys, ids, xin = run(chain, xs.to(device))
        m = dict(case="v2_region", T=T, tags="/".join(tags), y_rows_differ=0, ids_rows_differ=0)
        for j in range(n):
            with capture("single") as s_neff:
                y1, i1 = run(single, xin[j].contiguous().to(device))
            if s_neff and s_vars is None:
                s_vars = neff_core_vars(s_neff[-1])
            m["y_rows_differ"] += int((ys[j].view(torch.int16) != y1.view(torch.int16)).any(1).sum())
            m["ids_rows_differ"] += int((ids[j].long() != i1.long()).any(1).sum())
        r_vars = neff_core_vars(r_neff[-1]) if r_neff else None
        m["region_neff_sgs"] = len(r_vars["sgs"]) if r_vars else None
        m["region_core1_own"] = sorted(r_vars["core1_only"].items()) if r_vars else None
        m["single_core1_own"] = sorted(s_vars["core1_only"].items()) if s_vars else None
        graded = bool(r_vars and s_vars and len(s_vars["sgs"]) >= 2 and not s_vars["core1_only"])
        m["neff_graded"] = graded
        m["secs"] = round(time.time() - t0, 1)
        out.append(m)
        if m["y_rows_differ"] or m["ids_rows_differ"] or (graded and r_vars["core1_only"]):
            raise RuntimeError(f"fused decode MoE v2 in-region self-test failed at T={T}: {m}")
        log(f"fused decode MoE v2 in-region self-test passed: {m}")
    return out


def concentrated_routing(T: int, dev_fn, run, device, gate_d, H: dict, MF) -> dict:
    """fused_self_test's report-only case: T rows, row t a copy of source row t mod 4, all live."""
    g = torch.Generator().manual_seed(777)
    src = (torch.randn(4, gate_d.shape[1], generator=g) * (1 + 3 * torch.rand(4, 1, generator=g))).to(torch.bfloat16)
    x = src[torch.arange(T) % 4].contiguous()
    live = torch.ones(T)
    y, ids, tid, tw, xf = run(dev_fn, x.to(device), live.to(device), gate_d)
    emu = MF.routed_emulation(x, tw.float(), tid.long(), H["wpc"], H["es"], "gu").float()
    yf = y.float()
    err = (yf - emu).norm(dim=1) / emu.norm(dim=1).clamp_min(1e-30)
    on = emu.norm(dim=1) > 0
    first = yf[torch.arange(T) % 4]
    spread = (yf - first).norm(dim=1) / first.norm(dim=1).clamp_min(1e-30)
    return dict(case="concentrated_routing", T=T, local_rows=int(on.sum()),
                rows_ids_differ=int((ids.long() != tid.long()).any(1).sum()),
                rows_off_emulation=int((err[on] > 5 * TOL_EMU).sum()),
                row_max_emu=round(float(err[on].max()), 5) if bool(on.any()) else 0.0,
                copies_not_bitwise=int((y.view(torch.int16) != y[torch.arange(T) % 4].view(torch.int16)).any(1).sum()),
                copy_spread_max=round(float(spread[on].max()), 6) if bool(on.any()) else 0.0)


# ------------------------------------------------------------------------------------------ G1 GDN decode core
G1_IMPL = "g1"
G1_NPROG = 2  # the LNC2 grid of gdn_core_tkg


def uses_g1(ecfg) -> bool:
    return (getattr(ecfg, "impls", None) or {}).get("gdn_decode") == G1_IMPL


def _gl():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

    return GL


def g1_max_batch(L: int, variant: str = "g1") -> int:
    """Max requests per single gdn_core_tkg launch.
    - Default / non-streamed variants (`g1`, `d2h..d2h9_*`): N = B * L <= 128 and W6 * B = (3 + L) * B <= 128,
      multiple of 4 when > 4 (B <= 20 for L = 3; B <= 16 for L = 4, 5; B <= 12 for L = 6). `d2h9_ring8` keeps the
      split 2x12 path at B = 24 because holding all 24 SB0+KRd/URd live spilled SBUF on silicon (j573/j574).
    - Zero-spill streamed micro-batch variants (`gdn_layer.G1_SINGLE_LAUNCH_VARIANTS`: `d2h10_stream*`): conv/recur
      and commit stream in <= 8-request tiles (`W6 * 8 <= 128`, peak SBUF <= 78 KB/part), so `N = B * L <= 128`
      applies, capped at 32 requests and floored to a multiple of 8 when >= 16 (B <= 32 for L = 3, 4; B <= 24 for
      L = 5; B <= 16 for L = 6)."""
    if variant in _gl().G1_SINGLE_LAUNCH_VARIANTS and 8 * (3 + L) <= 128:
        m = min(32, 128 // L)
        if m >= 16:
            return (m // 8) * 8
        return m if m <= 4 else (m // 4) * 4
    m = min(128 // L, 128 // (3 + L))
    return m if m <= 4 else (m // 4) * 4


def g1_batch(B: int) -> int:
    """Requests one gdn_core_tkg launch runs for B: B <= 4, else B rounded up to a multiple of 4 (its fold tiles)."""
    return B if B <= 4 else -(-B // 4) * 4


def g1_device_weights(g: dict, dims, device) -> dict:
    """The g1_* kernel operands of one rank's GDN layer (host `shard_gdn_weights` dict g) on device, plus g1_perm
    (the program-major channel order of the window rows: `gdn_layer.core_channel_perm`)."""
    GL = _gl()
    d = {k: v.to(device) for k, v in GL.prep_core_weights(g, dims, G1_NPROG).items()}
    d["g1_perm"] = GL.core_channel_perm(dims, G1_NPROG).to(device)
    return d


def g1_classic_proj(wi, wo, dims, nprog: int = G1_NPROG) -> tuple:
    """The classic in / out projection layouts (qkvzba [conv_dim + HV dv + 2 HV, H] = [q | k | v | z | b | a] rows,
    out [H, HV dv]) of one rank's GDN layer from its G1 layouts (wi [P, 128, H/128 WP], wo [P, 128, HV HO]): the
    inverse of gdn_layer.prep_core_weights' permutations (bf16 in, bf16 out: exact). Torch ops only: runs on the host
    or traced into a region (the prefill GDN under g1_drop_classic)."""
    D = 128
    H, hk, hv = dims.hidden, dims.hk, dims.hv
    kp, hp = hk // nprog, hv // nprog
    sizes = [kp * D, kp * D, hp * D, hp * D, hp, hp]  # program p's rows: q_p | k_p | v_p | z_p | b_p | a_p
    WP = sum(sizes)
    parts: list = [[] for _ in sizes]
    for p in range(nprog):
        wp = wi[p].reshape(D, H // D, WP).permute(1, 0, 2).reshape(H, WP).t()  # [WP, H]
        for j, t in enumerate(torch.split(wp, sizes, 0)):
            parts[j].append(t)
    qkvzba = torch.cat([torch.cat(ps, 0) for ps in parts], 0)
    HO = H // nprog
    out = torch.cat([wo[p].reshape(D, hv, HO).permute(2, 1, 0).reshape(HO, hv * D) for p in range(nprog)], 0)
    return qkvzba, out


def g1_classic(w: dict, dims) -> dict:
    """A GDN layer's weight dict with qkvzba / out present: as is, or rebuilt from the G1 layouts (g1_drop_classic)."""
    if "qkvzba" in w:
        return w
    qkvzba, out = g1_classic_proj(w["g1_wi"], w["g1_wo"], dims)
    return dict(w, qkvzba=qkvzba, out=out)


def g1_drop_classic(d: dict) -> dict:
    """Drop a GDN layer's classic in / out projection layouts (the G1 ones must be there)."""
    assert "g1_wi" in d and "g1_wo" in d, sorted(d)
    d.pop("qkvzba")
    d.pop("out")
    return d


def g1_host_weights(w: dict, dims) -> dict:
    """The host `shard_gdn_weights` dict of one rank's layer from its device dict (prepare_gdn_weights: qkvzba split
    back into qkv / z / b / a; rebuilt from the G1 layouts under g1_drop_classic): the G1 self-test's operands."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops

    if "qkvzba" not in w:
        w = dict(w, **dict(zip(("qkvzba", "out"), g1_classic_proj(w["g1_wi"].cpu(), w["g1_wo"].cpu(), dims))))
    qkv, z, b, a = (t.cpu() for t in gdn_ops.in_proj_parts(w["qkvzba"], dims.conv_dim, dims.hv, dims.dv))
    return dict(qkv=qkv, z=z, b=b, a=a, **{k: w[k].cpu() for k in ("conv", "A_log", "dt_bias", "norm", "out")})


def g1_new_pools(num_slots: int, dims, L: int, device, conv_dtype) -> tuple:
    """Zeroed (window [S, 3 + L, C] in the conv pool's dtype, pend [S, P 128 PW] fp32): slot-indexed, so the engine's
    slot reset / copy / snapshot handle them as every state pool."""
    GL = _gl()
    win = torch.zeros(num_slots, GL.NTAP + L, dims.conv_dim, dtype=conv_dtype, device=device)
    pend = torch.zeros(num_slots, G1_NPROG * GL.D * GL.pend_width(dims, L, G1_NPROG), dtype=torch.float32,
                       device=device)
    return win, pend


def g1_inputs(slots: list, acc: list, B: int, L: int, num_slots: int) -> dict:
    """Host: the step inputs g1_slots / g1_crd / g1_cwr [1, g1_batch(B)] int32 and g1_sel [1, g1_batch(B) (L + 1)]
    fp32 of a verify step whose real requests have home slots `slots` and previous accepted counts `acc` (padded
    requests: scratch slot 0, acc 0)."""
    Bp = g1_batch(B)
    n = len(slots)
    sl = torch.tensor(list(slots) + [0] * (Bp - n), dtype=torch.int64)
    ac = torch.tensor(list(acc) + [0] * (Bp - n), dtype=torch.int64)
    s, crd, cwr, sel = _gl().core_indices(sl, ac, L, num_slots)
    return {"g1_slots": s, "g1_crd": crd, "g1_cwr": cwr, "g1_sel": sel}


def g1_static(slots: list, B: int, L: int, num_slots: int) -> dict:
    """Token-independent G1 inputs (`g1_slots`, `g1_cwr`): depend only on each request's home slot (unchanged across
    single-slot verify steps), so `decode_prepare` caches them on device (-2 H2Ds on the inter-step critical path)."""
    Bp = g1_batch(B)
    W6 = _gl().NTAP + L
    s = torch.tensor(list(slots) + [0] * (Bp - len(slots)), dtype=torch.int64).reshape(1, -1).clamp(
        0, num_slots - 1).to(torch.int32)
    return {"g1_slots": s, "g1_cwr": s * W6}


def g1_dynamic(slots: list, acc: list, B: int, L: int, num_slots: int) -> dict:
    """Token-dependent G1 inputs (`g1_crd`, `g1_sel`): depend on previous step's committed count `acc`."""
    Bp = g1_batch(B)
    n = len(slots)
    W6 = _gl().NTAP + L
    L1 = L + 1
    max_s = num_slots - 1
    crd = np.zeros(Bp, dtype=np.int32)
    sel = np.zeros((Bp, L1), dtype=np.float32)
    for i in range(n):
        si = int(slots[i])
        if si < 0:
            si = 0
        elif si > max_s:
            si = max_s
        ai = int(acc[i])
        if ai < 0:
            ai = 0
        elif ai > L:
            ai = L
        crd[i] = si * W6 + ai
        sel[i, ai] = 1.0
    if n < Bp:
        sel[n:, 0] = 1.0
    return {"g1_crd": torch.from_numpy(crd).view(1, Bp), "g1_sel": torch.from_numpy(sel).view(1, Bp * L1)}


def g1_tag(layer, chunk: int = 0, stride: int = 4) -> str:
    """B03-distinct gdn_core_tkg instance tag for GDN layer `layer` (mod `stride` inside a decode block region:
    4 -> g0..g2, 8 -> g0..g2/g4..g6, 12 -> g0..g2/g4..g6/g8..g10) and sub-batch chunk `chunk` (0 -> '', 1 -> 'b',
    2 -> 'c'). Same tag order in every middle block region preserves 100% region template reuse while guaranteeing
    zero duplicate NKI __qualname__ inside any block region."""
    base = f"g{layer % stride}" if isinstance(layer, int) else ""
    if chunk == 0:
        return base
    sfx = ("", "b", "c")[chunk] if chunk < 3 else f"c{chunk}"
    return f"{base}{sfx}" if base else f"c{chunk}"


def g1_gdn(x, w: dict, win, ssm, pend, sl, crd, cwr, sel, L: int, core=None, tag: str | None = None,
           variant: str = "g1"):
    """The rank's GDN out_proj partial [B L, H] of a verify step's rows x [B L, H] through gdn_core_tkg (the pools
    read and written in place: window viewed [S W6, C], ssm [S, HV 128 128]); x padded with zero rows to the inputs'
    batch (g1_batch), the padded rows dropped. When Bp > g1_max_batch(L) (e.g. B = 24 / 32 where (3 + L) * B > 128),
    splits cleanly along the independent request axis into valid multiple-of-4 sub-batches, giving each chunk a
    distinct B03 __qualname__ tag (e.g. g0 / g0b) so no NKI symbol repeats inside one compiled block region.
    core(x, w, conv_rows, ssm_rows, pend, sl, crd, cwr, sel): default gdn_layer.gdn_core (the device kernel).
    variant "g1_main" (main's profiles): origin/main's call, one launch of gdn_layer.gdn_core_main (main's kernel and
    name; no tag, no chunks)."""
    use_default = core is None
    N, H = x.shape
    Bp = sl.shape[-1]
    S = win.shape[0]
    xp = x if Bp * L == N else torch.cat([x, x.new_zeros(Bp * L - N, H)], 0)
    conv_v = win.view(S * win.shape[1], win.shape[2])
    ssm_v = ssm.view(S, -1)
    if variant == _gl().G1_MAIN:
        return (core or _gl().gdn_core_main)(xp, w, conv_v, ssm_v, pend, sl, crd, cwr, sel)[:N]
    core = core or _gl().gdn_core
    mb = g1_max_batch(L, variant=variant)

    def _call(xc, slc, crdc, cwrc, selc, ci: int):
        if use_default:
            t = (tag if ci == 0 else f"{tag}{('b', 'c')[ci - 1] if ci <= 2 else f'c{ci}'}") if tag else (
                "" if ci == 0 else f"c{ci}")
            return core(xc, w, conv_v, ssm_v, pend, slc, crdc, cwrc, selc, variant=variant, tag=t)
        return core(xc, w, conv_v, ssm_v, pend, slc, crdc, cwrc, selc)

    if Bp <= mb:
        return _call(xp, sl, crd, cwr, sel, 0)[:N]
    # Split Bp into <= mb sub-batches (prefer equal chunks when divisible by 4, e.g. 24 -> 12+12, 32 -> 16+16)
    nch = -(-Bp // mb)
    if Bp % nch == 0 and (Bp // nch <= 4 or (Bp // nch) % 4 == 0):
        sizes = [Bp // nch] * nch
    else:
        sizes = []
        rem = Bp
        while rem > 0:
            c = min(mb, rem)
            sizes.append(c)
            rem -= c
    ys = []
    b0 = 0
    for ci, c in enumerate(sizes):
        b1 = b0 + c
        ys.append(_call(xp[b0 * L:b1 * L].contiguous(), sl[:, b0:b1].contiguous(), crd[:, b0:b1].contiguous(),
                        cwr[:, b0:b1].contiguous(), sel[:, b0 * (L + 1):b1 * (L + 1)].contiguous(), ci))
        b0 = b1
    return torch.cat(ys, 0)[:N]


def g1_window_from_conv(win, conv, slot, perm):
    """The window's rows 0..2 of `slot` ([1] int64) from the classic conv state conv[slot] [C, 3] (rank order) in
    program-major order: the state a fresh-from-prefill request's first G1 step reads (acc 0). In place, as a whole
    slot row written by index (the torch GDN path's `pool[slots] = state` form); rows 3.. are kept."""
    sl = slot.reshape(-1)
    taps = conv.index_select(0, sl).index_select(1, perm)  # [1, C, 3]
    win[sl] = torch.cat([taps.transpose(1, 2).to(win.dtype), win.index_select(0, sl)[:, 3:]], 1)


def ple_window_rows(slots: list, acc: list, B: int, Ls: int, W: int) -> torch.Tensor:
    """Host: the step input ple_rows [B Ls] int64, the flat rows (pool viewed [S W, C], W = Ls + L rows per slot)
    of each request's committed PLE state, rows [acc, acc + Ls) of its home slot (padded requests: scratch slot 0,
    acc 0)."""
    base = np.zeros((B, 1), dtype=np.int64)
    n = len(slots)
    for i in range(n):
        base[i, 0] = slots[i] * W + acc[i]
    out = np.empty((B, Ls), dtype=np.int64)
    np.add(base, np.arange(Ls, dtype=np.int64), out=out)
    return torch.from_numpy(out).view(-1)


def ple_window_state(pool, rows, B: int):
    """The committed states [B, Ls, C] of a verify step's requests from the window pool [S, Ls + L, C]."""
    S, W, C = pool.shape
    return pool.view(S * W, C).index_select(0, rows).view(B, -1, C)


def ple_window_write(pool, slots, state, conv_in):
    """pool[slots] = [state | conv_in] ([B, Ls + L, C]: the next verify reads rows [acc, acc + Ls)); padded requests
    all write scratch slot 0 (as the candidate path's padded out_slots)."""
    pool[slots.reshape(-1)] = torch.cat([state.to(conv_in.dtype), conv_in], 1).to(pool.dtype)


def g1_perm_of(conv_pool, ssm_pool):
    """The program-major channel order of a rank's G1 window from its classic GDN pools' shapes (conv [S, C, 3], ssm
    [S, HV, 128, 128]: C = (2 HK + HV) 128)."""
    from types import SimpleNamespace

    hv = ssm_pool.shape[1]
    hk = (conv_pool.shape[1] // _gl().D - hv) // 2
    return _gl().core_channel_perm(SimpleNamespace(hk=hk, hv=hv), G1_NPROG)


def g1_self_test(w: dict, dims, device, B: int, L: int, conv_dtype, log=print, ssm_dtype=torch.float32,
                 variant: str = "g1") -> dict:
    """Device startup check of gdn_core_tkg at the engine's launch batch (min(g1_batch(B), g1_max_batch(L, variant))
    requests, L tokens), pool dtypes, and DMA variant: gdn_layer.core_self_test (chained steps with varying accepted
    counts, a padded row, a reused slot, against the torch decode path and its own fp64 fold) on the rank's first GDN
    layer."""
    tb = g1_batch(B) if variant == _gl().G1_MAIN else min(g1_batch(B), g1_max_batch(L, variant=variant))
    return _gl().core_self_test(g1_host_weights(w, dims), dims, device, B=tb, L=L, conv_dtype=conv_dtype,
                                ssm_dtype=ssm_dtype, variant=variant, log=log)


# ------------------------------------------------------------------------------------------ MTP protocol self-test
MTP_TEST_ARMS = ("exact", "replay", "zero", "short")
CLEAR_MARGIN = 1.0  # logits: the oracle's clear bar (checks_agentx); a difference below it is a near-tie
STRONG_MARGIN = 4.0
ORACLE_ROWS = 32  # rows per margin-oracle `_debug_logits` call (one compiled shape)
# Qwen3.8 ids of 128 space-prefixed lowercase words ("Ġwould", "Ġyear", ...; vocab.json ids 1000..1777): a copy
# period of these has no newline / code / special-token pull (j215: random ids in [1000, 20000) such as
# "////////////////////////////////" and "MSG" left "\n\n" / "\n" / "<think>" within 1 logit of the copy).
COPY_WORDS = (
    1000, 1007, 1010, 1017, 1018, 1028, 1040, 1048, 1056, 1064, 1066, 1067, 1070, 1083, 1092, 1103, 1105, 1118, 1120,
    1122, 1132, 1133, 1142, 1144, 1151, 1156, 1172, 1179, 1208, 1220, 1228, 1236, 1238, 1245, 1248, 1287, 1301, 1304,
    1308, 1318, 1319, 1324, 1325, 1331, 1332, 1345, 1350, 1353, 1362, 1366, 1375, 1379, 1387, 1396, 1406, 1412, 1414,
    1420, 1423, 1428, 1429, 1432, 1438, 1439, 1440, 1441, 1442, 1455, 1472, 1483, 1484, 1495, 1496, 1500, 1503, 1518,
    1521, 1527, 1528, 1529, 1532, 1534, 1546, 1558, 1562, 1575, 1576, 1578, 1581, 1585, 1593, 1594, 1599, 1602, 1603,
    1608, 1614, 1622, 1623, 1626, 1627, 1637, 1647, 1654, 1660, 1664, 1669, 1675, 1680, 1683, 1684, 1691, 1696, 1698,
    1699, 1704, 1716, 1724, 1727, 1732, 1735, 1738, 1744, 1746, 1752, 1754, 1761, 1777,
)


def copy_prompt(period: int, reps: int, seed: int, lo: int = 1000, hi: int = 20000, head: int = 0,
                pool=None) -> list:
    """`reps` copies of a seeded period of `period` DISTINCT ids (from `pool`, else from [lo, hi): ordinary text tokens,
    no specials), then the period's first `head` ids. The greedy continuation copies the period on (an induction
    pattern; distinct ids make every next-token lookup unambiguous), from mid-period with head > 0 (no period boundary
    within the next period - head tokens)."""
    g = torch.Generator().manual_seed(seed)
    src = list(pool) if pool is not None else list(range(lo, hi))
    assert period <= len(src), (period, len(src))
    per = [src[i] for i in torch.randperm(len(src), generator=g)[:period].tolist()]
    return per * reps + per[:head]


def oracle_margins(eng, prompts: list, trajs: list, T: int, C: int) -> list:
    """The self-test's margin oracle: per group g, per request b, per position j of the trajectory trajs[g][b] (the
    prefill's y0, then the emitted tokens) the full-vocab (top-1 - top-2 logit margin, top-1 id) of the engine's
    PREFILL path, teacher-forced: one chunk prompt + trajs[g][b][:-1] per group per step (`prefill_step(hold=)`: the
    target's final streams, already an output (the MTP prefill's input), so no region recompiles), the final mix +
    lm_head at rows len(prompt) - 1 + j (`_debug_logits`, ORACLE_ROWS rows per call), each TP rank's local top-2
    merged over the TP group and every group's margins gathered over the world (gloo: every rank decides alike). Every
    rank of the engine calls it (collective)."""
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    G, tp = eng.n_groups, eng.ecfg.tp
    n = len(trajs[0][0])
    assert n <= ORACLE_ROWS and all(len(p) + n - 1 <= T for p in prompts), (n, T)
    dist_on = dist.is_available() and dist.is_initialized()
    own = torch.zeros(len(prompts), n, 3, dtype=torch.float64)  # this rank's group: (top-1 id, top-1, top-2)
    for b, p in enumerate(prompts):
        reqs = [eng.new_request(group=g) for g in range(G)]
        try:
            eng.prefill_step([(reqs[g], list(p) + list(trajs[g][b][:n - 1])) for g in range(G)], T=T, C=C,
                             hold=(eng.hidden,))
            t = eng.last_env[eng.hidden]
            if tp > 1 and prog.seq_parallel(eng.ecfg, "prefill") and t.shape[0] * tp == T:  # token-sharded streams
                parts = [torch.empty_like(t.cpu()) for _ in range(tp)]
                dist.all_gather(parts, t.cpu().contiguous(), group=eng._tpg)
                t = torch.cat(parts).to(eng.dev)
            rows = [len(p) - 1 + j for j in range(n)]
            idx = torch.tensor(rows + [0] * (ORACLE_ROWS - n), dtype=torch.int64).to(eng.dev)
            lg = eng._dbg(t, eng.static_env["w.final_hc"], eng.static_env["w.head"], idx, eng.cfg.rms_norm_eps,
                          eng.cfg.hc_count).float().cpu()[:n]  # [n, V / tp]: this rank's vocab shard
            v, i = lg.topk(2, dim=-1)
            cand = torch.stack([v.double(), (i + getattr(eng, "tp_rank", 0) * lg.shape[1]).double()], -1)  # [n,2,2]
            if tp > 1 and dist_on:
                parts = [torch.empty_like(cand) for _ in range(tp)]
                dist.all_gather(parts, cand.contiguous(), group=eng._tpg)
                cand = torch.cat(parts, 1)  # [n, 2 tp, 2]
            top = cand[..., 0].topk(2, dim=-1)
            own[b, :, 0] = cand[..., 1].gather(1, top.indices[:, :1]).squeeze(1)
            own[b, :, 1:] = top.values
        finally:
            eng.last_env = None
            for r in reqs:
                eng.release(r)
    if G > 1 and dist_on:  # rank g * tp holds group g's
        parts = [torch.empty_like(own) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, own)
        grp = [parts[g * tp] for g in range(G)]
    else:
        grp = [own] * G
    return [[[(float(x[j, 1] - x[j, 2]), int(x[j, 0])) for j in range(n)] for x in gm] for gm in grp]


def mtp_self_test(eng, n_tokens: int = 24, n_req: int = 2, period: int = 61, reps: int = 7, seed: int = 56,
                  step=None, log=print, B: int | None = None, head: int = 20, margins="engine") -> dict:
    """Device check of the MTP decode protocol against exact acceptance, before serving or benchmarking: forced
    acceptance (`decode_step(accept=)`, FLASHNEXT_MTP_ACCEPT=synthetic) and an imported request's short first verify
    ([y1, d1]: the prefill engine sends one draft, pd_record). Every DP group decodes the same n_req `copy_prompt`
    requests (COPY_WORDS, period 61 x 7 + 20: the copy runs mid-period; fresh requests per arm, greedy, until each
    emitted n_tokens) in four arms:
      exact:  the served rule (d_j accepted iff it equals y_{j-1});
      replay: accept= the exact arm's own per-step counts: bitwise the exact arm's tokens AND drafts (same commits);
      zero:   accept=0 every step (every draft forced out, one token per step): the exact arm's tokens. The drafts
              it was handed must still be good (d1 == the emitted token at >= the exact arm's rate - 0.25): MTP pass 1
              drafting from the wrong row would not show in the tokens;
      short:  the first verify with drafts [d1] only: the exact arm's tokens;
    and every group's tokens equal group 0's (identical requests). A trajectory is the prefill's y0 then the emitted
    tokens (token 0 = y0). Greedy tokens do not depend on the acceptance schedule, but they are not bitwise across
    batch compositions (the fused decode MoE's expert sum order follows the batch's schedule; groups sit at different
    rows of the gathered batch), so a near-tie can flip: margin-aware, each comparison's first difference is graded
    by the margin oracle (`oracle_margins`: the prefill path's top-1 - top-2 logit margin at that position, the
    minimum over both trajectories' groups): a difference at margin >= CLEAR_MARGIN (1 logit) is a protocol failure
    (wrong KV / state slot / position committed), one below it a near-tie, reported apart (`near_ties`; it ends that
    comparison). margins: "engine" (the oracle on a real engine; none on an engine without `_debug_logits`), None
    (no oracle: every difference fails), or a callable (eng, prompts, trajs, T, C) -> oracle_margins' result. The
    report's `oracle` also grades the exact arm against the oracle's top-1 (clear agreement, misses at margin >=
    STRONG_MARGIN: report only). Runs on every rank of the engine (collective forwards; every rank sees every group's
    ids and margins, so every rank decides alike); needs the engine's prefill shape (one chunk at the smallest context
    bucket) and decode shape (bucket B, default the max decode bucket) warmed. step: the decode step to check (default
    eng.decode_step; same signature). Returns the report; raises RuntimeError on any failure (the report rides on the
    exception as `self_test_report`)."""
    step = step or eng.decode_step
    G, k = eng.n_groups, eng.ecfg.mtp_k
    assert k > 0, "mtp_self_test needs MTP (mtp_k > 0)"
    B = B or max(eng.ecfg.decode_buckets)
    assert n_req <= B and B in eng.ecfg.decode_buckets, (n_req, B)
    T = max(eng.ecfg.prefill_buckets)
    prompts = [copy_prompt(period, reps, seed + i, head=head, pool=COPY_WORDS) for i in range(n_req)]
    assert all(len(p) + n_tokens <= T for p in prompts), "one prefill chunk per prompt (and per oracle chunk)"
    C = min(eng.ecfg.context_buckets)
    rep = {"n_tokens": n_tokens, "n_req": n_req, "groups": G, "prompt_len": len(prompts[0]), "arms": {}}
    exact_counts: list = []

    def run(arm):
        reqs = [[eng.new_request(group=g) for _ in range(n_req)] for g in range(G)]
        try:
            for i in range(n_req):  # one request per group per prefill step
                eng.prefill_step([(reqs[g][i], prompts[i]) for g in range(G)], T=T, C=C)
            y0 = [[r.next_tok for r in rs] for rs in reqs]
            if arm == "short":
                for rs in reqs:
                    for r in rs:
                        r.drafts = list(r.drafts[:1])
            em = [[[] for _ in range(n_req)] for _ in range(G)]
            drafts, counts, d1_hit, d1_n = [], [], 0, 0
            n = 0
            while min(len(e) for eg in em for e in eg) < n_tokens:
                if n > 4 * n_tokens:
                    raise RuntimeError(f"mtp_self_test {arm}: no progress after {n} steps")
                handed = [[list(r.drafts) for r in rs] for rs in reqs]
                if arm == "replay":
                    acc = exact_counts[n] if n < len(exact_counts) else [[0] * n_req for _ in range(G)]
                elif arm == "zero":
                    acc = [[0] * n_req for _ in range(G)]
                else:
                    acc = None
                out = step(reqs, B=B, accept=acc)
                counts.append([[len(o) - 1 for o in og] for og in out])
                drafts.append(handed)
                for g in range(G):
                    for b, o in enumerate(out[g]):
                        if handed[g][b]:
                            d1_n += 1
                            d1_hit += int(handed[g][b][0] == o[0])
                        em[g][b] += o
                n += 1
            return dict(tokens=[[[y0[g][b]] + e[:n_tokens] for b, e in enumerate(eg)] for g, eg in enumerate(em)],
                        steps=n, counts=counts, drafts=drafts, d1_rate=d1_hit / max(d1_n, 1))
        finally:
            for rs in reqs:
                for r in rs:
                    eng.release(r)

    t0 = time.time()
    res = {}
    for arm in MTP_TEST_ARMS:
        res[arm] = run(arm)
        if arm == "exact":
            exact_counts[:] = res[arm]["counts"]
        rep["arms"][arm] = dict(steps=res[arm]["steps"], d1_rate=round(res[arm]["d1_rate"], 3),
                                tokens_head=res[arm]["tokens"][0][0][:8])
    want = res["exact"]["tokens"]
    if margins == "engine":
        margins = oracle_margins if getattr(eng, "_dbg", None) is not None else None
    M = None
    if margins is not None:
        t1 = time.time()
        M = margins(eng, prompts, want, T, C)
        rep["oracle_seconds"] = round(time.time() - t1, 1)
    bad, ties = [], []

    def grade(what, got, ref, mg_groups, b):
        if got == ref:
            return
        i = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
        x, y = (got[i] if i < len(got) else None), (ref[i] if i < len(ref) else None)
        mg = min(M[g][b][i][0] for g in mg_groups) if M is not None and i < len(M[0][b]) else None
        if mg is None or mg >= CLEAR_MARGIN:
            bad.append(f"{what} first differs at token {i}: {x} vs {y}" + ("" if mg is None else
                                                                             f" (oracle margin {mg:.2f})"))
        else:
            ties.append(dict(what=what, token=i, got=x, ref=y, margin=round(mg, 3)))

    for g in range(1, G):
        for b in range(n_req):
            grade(f"exact: group {g} request {b} vs group 0", want[g][b], want[0][b], (0, g), b)
    for arm in MTP_TEST_ARMS[1:]:
        for g in range(G):
            for b in range(n_req):
                grade(f"{arm}: group {g} request {b}", res[arm]["tokens"][g][b], want[g][b], (g,), b)
    if res["replay"]["drafts"] != res["exact"]["drafts"]:
        bad.append("replay: drafts differ from the exact arm's (the same commits must give the same drafts)")
    if res["zero"]["d1_rate"] < res["exact"]["d1_rate"] - 0.25:
        bad.append(f"zero: d1 hit rate {res['zero']['d1_rate']:.3f} << exact {res['exact']['d1_rate']:.3f} "
                   "(MTP pass 1 drafts from the wrong row under forced acceptance)")
    if M is not None:  # the exact arm against the oracle's top-1 (report only: decode vs prefill numerics)
        pos = [(M[g][b][j], want[g][b][j]) for g in range(G) for b in range(n_req) for j in range(len(want[g][b]))]
        clear = [(m, t) for m, t in pos if m[0] >= CLEAR_MARGIN]
        ms = [m[0] for m, _ in pos]
        rep["oracle"] = dict(min_margin=round(min(ms), 3),
                             low_margin_positions=f"{sum(x < CLEAR_MARGIN for x in ms)}/{len(ms)}",
                             clear_agree=f"{sum(m[1] == t for m, t in clear)}/{len(clear)}",
                             strong_misses=sum(m[1] != t for m, t in pos if m[0] >= STRONG_MARGIN),
                             margins_g0=[[round(m, 2) for m, _ in M[0][b]] for b in range(n_req)])
    cs = [c for st in res["exact"]["counts"] for og in st for c in og]
    rep.update(passed=not bad, problems=bad[:20], near_ties=ties[:40], n_near_ties=len(ties),
               margin_graded=M is not None, seconds=round(time.time() - t0, 1),
               exact_al=round(1 + sum(cs) / max(len(cs), 1), 3))
    if bad:
        e = RuntimeError("MTP protocol self-test failed: " + "; ".join(bad[:4]))
        e.self_test_report = rep
        raise e
    orc = rep.get("oracle") or {}
    log(f"MTP protocol self-test passed ({', '.join(MTP_TEST_ARMS)}; {G} groups x {n_req} requests, {n_tokens} "
        f"tokens; exact AL {rep['exact_al']}, d1 rate exact {rep['arms']['exact']['d1_rate']} zero "
        f"{rep['arms']['zero']['d1_rate']}; {len(ties)} near-tie differences (margin < {CLEAR_MARGIN}); oracle min "
        f"margin {orc.get('min_margin')}, low-margin positions {orc.get('low_margin_positions')}) "
        f"in {rep['seconds']} s")
    return rep


# ------------------------------------------------------------------------------------------ decode numerics probe
NUMERICS_COMPS = ("mirror", "full")  # and "solo" (only group 0 busy: idle groups' decode rows)
NUMERICS_MODES = ("exact", "all", "rej", "rej_good")
PROBE_TOPK = 8  # top ids kept per prediction for the cross comparisons (decode vs decode, oracle vs oracle)
PROBE_GARBAGE = 30000  # rejected rows' tokens in mode "rej" (not in COPY_WORDS)


def _full_logits(eng, lg):
    """This rank's vocab shard [N, V / tp] -> the full-vocab logits [N, V] fp32 on the host (gathered over the TP
    group; every rank of the group calls it with the same N)."""
    import torch.distributed as dist

    lg = lg.float().cpu().contiguous()
    if eng.ecfg.tp > 1 and dist.is_available() and dist.is_initialized():
        parts = [torch.empty_like(lg) for _ in range(eng.ecfg.tp)]
        dist.all_gather(parts, lg, group=eng._tpg)
        lg = torch.cat(parts, 1)
    return lg


def probe_sequences(n_req: int, period: int, reps: int, seed: int, head: int, n_ref: int):
    """The numerics probe's prompts (the self-test's `copy_prompt`s over COPY_WORDS) and each prompt's copy
    continuation (n_ref tokens: the period carried on), the trajectory every decode run is teacher-forced along."""
    prompts, refs = [], []
    P = period * reps + head
    for i in range(n_req):
        seq = copy_prompt(period, reps + 1 + -(-(head + n_ref) // period), seed + i, pool=COPY_WORDS)
        prompts.append(seq[:P])
        refs.append(seq[P:P + n_ref])
    return prompts, refs


def oracle_logits(eng, prompts: list, refs: list, n: int, T: int, C: int) -> list:
    """Teacher-forced PREFILL logits of this rank's DP group (full vocab): per probe b a [n + 1, V] tensor whose row i
    is the prediction of refs[b][i] after prompt + refs[b][:i] (chunk rows len(prompt) - 1 + i; every group prefills
    the same chunk in one step, `oracle_margins`' path). Collective: every rank calls it."""
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    G, tp = eng.n_groups, eng.ecfg.tp
    assert n + 1 <= ORACLE_ROWS and all(len(p) + n <= T for p in prompts), (n, T)
    out = []
    for b, p in enumerate(prompts):
        reqs = [eng.new_request(group=g) for g in range(G)]
        try:
            eng.prefill_step([(reqs[g], list(p) + list(refs[b][:n])) for g in range(G)], T=T, C=C,
                             hold=(eng.hidden,))
            t = eng.last_env[eng.hidden]
            if tp > 1 and prog.seq_parallel(eng.ecfg, "prefill") and t.shape[0] * tp == T:  # token-sharded streams
                parts = [torch.empty_like(t.cpu()) for _ in range(tp)]
                dist.all_gather(parts, t.cpu().contiguous(), group=eng._tpg)
                t = torch.cat(parts).to(eng.dev)
            rows = [len(p) - 1 + i for i in range(n + 1)]
            idx = torch.tensor(rows + [0] * (ORACLE_ROWS - len(rows)), dtype=torch.int64).to(eng.dev)
            lg = eng._dbg(t, eng.static_env["w.final_hc"], eng.static_env["w.head"], idx, eng.cfg.rms_norm_eps,
                          eng.cfg.hc_count)
            out.append(_full_logits(eng, lg.float().cpu()[:n + 1]))
        finally:
            eng.last_env = None
            for r in reqs:
                eng.release(r)
    return out


def _top(x, k: int = PROBE_TOPK) -> list:
    v, i = x.topk(k)
    return [i.tolist(), [round(float(a), 4) for a in v]]


def _copy_margin(x, tok: int) -> float:
    """x[tok] - the best other logit (> 0: tok is the top-1)."""
    y = x.clone()
    y[tok] = float("-inf")
    return float(x[tok] - y.max())


def prediction_stats(dec, orc, tok: int) -> dict:
    """One position's decode logits `dec` against the oracle's `orc` (full vocab fp32), the forced next token tok:
    dmax max |dec - orc| over the vocab; dmarg the shift of the oracle's top-1 - top-2 gap in the decode logits;
    om / dm the oracle's / decode's own top-1 - top-2 margins; agree (same top-1); ocopy / dcopy the copy margins
    (tok's logit - the best other: > 0 when tok is the top-1); otop / dtop the top PROBE_TOPK (ids, logits)."""
    o = orc.topk(2)
    o1, o2 = int(o.indices[0]), int(o.indices[1])
    d = dec.topk(2)
    return dict(dmax=round(float((dec - orc).abs().max()), 4),
                dmarg=round(float((dec[o1] - dec[o2]) - (orc[o1] - orc[o2])), 4),
                om=round(float(o.values[0] - o.values[1]), 4), dm=round(float(d.values[0] - d.values[1]), 4),
                agree=int(d.indices[0]) == o1, ocopy=round(_copy_margin(orc, tok), 4),
                dcopy=round(_copy_margin(dec, tok), 4), otop=_top(orc), dtop=_top(dec))


def _probe_run(eng, comp: str, mode: str, prompts, refs, fillers, n: int, B: int, T: int, C: int, orc) -> dict:
    """One teacher-forced decode run (module docstring of `numerics_probe`); returns this rank's group's
    predictions [(b, i, row j, step, after_reject, n_live, stats)] and every group's per-step acceptance."""
    G, k, own = eng.n_groups, eng.ecfg.mtp_k, eng.own
    L = k + 1
    nq = len(prompts)
    act = [0] if comp == "solo" else list(range(G))
    nf = len(fillers) if comp == "full" else 0
    srcs = list(fillers[:nf]) + list(prompts)
    reqs = [[eng.new_request(group=g) for _ in srcs] if g in act else [] for g in range(G)]
    pos = [[0] * nq for _ in range(G)]
    rej = [[False] * nq for _ in range(G)]
    preds, accs, y0_ok = [], [], []

    def force(g, b):
        r, p = reqs[g][nf + b], pos[g][b]
        r.next_tok = refs[b][p]
        r.drafts = (list(refs[b][p + 1:p + 1 + k]) if mode != "rej"
                    else [PROBE_GARBAGE + (p * k + j) % 97 for j in range(k)])

    try:
        for i in range(len(srcs)):
            eng.prefill_step([(reqs[g][i], srcs[i]) if reqs[g] else None for g in range(G)], T=T, C=C)
        for g in act:
            for b in range(nq):
                y0_ok.append(reqs[g][nf + b].next_tok == refs[b][0])
                force(g, b)
        fa = None if mode == "exact" else (k if mode == "all" else 0)
        step = 0
        while any(pos[g][b] < n for g in act for b in range(nq)):
            if step > 2 * n + 4:
                raise RuntimeError(f"numerics probe {comp}/{mode}: no progress after {step} steps")
            acc = [[None] * nf + [fa] * nq if g in act else [] for g in range(G)]
            out, tr = eng.decode_step(reqs, B=B, C=C, accept=acc, trace="logits")
            if reqs[own]:
                lg = _full_logits(eng, tr["logits_local"][nf * L:(nf + nq) * L])
                for b in range(nq):
                    a = len(out[own][nf + b]) - 1
                    for j in range(a + 1):
                        i = pos[own][b] + j + 1
                        if i <= n:
                            preds.append((b, i, j, step, rej[own][b], len(reqs[own]),
                                          prediction_stats(lg[b * L + j], orc[b][i], refs[b][i])))
            accs.append([[len(out[g][nf + b]) - 1 for b in range(nq)] if g in act else [] for g in range(G)])
            for g in act:
                for b in range(nq):
                    a = len(out[g][nf + b]) - 1
                    rej[g][b] = a < k
                    pos[g][b] += a + 1
                    force(g, b)
            step += 1
    finally:
        for rs in reqs:
            for r in rs:
                eng.release(r)
    return dict(preds=preds, accept=accs, y0_ok=all(y0_ok), steps=len(accs))


def _qs(v) -> dict:
    v = sorted(v)
    if not v:
        return dict(n=0)

    def q(p):
        return round(v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))], 3)

    return dict(n=len(v), p50=q(0.5), p90=q(0.9), p99=q(0.99), max=round(v[-1], 3))


def _pair(x, y) -> tuple:
    """Two predictions of one position (top-PROBE_TOPK lists): max |logit difference| over their common top ids, and
    the difference of their own top-1 - top-2 margins."""
    a, b = dict(zip(*x)), dict(zip(*y))
    common = set(a) & set(b)
    dl = max((abs(a[t] - b[t]) for t in common), default=float("nan"))
    return dl, abs((x[1][0] - x[1][1]) - (y[1][0] - y[1][1]))


def numerics_summary(res: dict, oracle_top: dict, G: int, n: int) -> dict:
    """The probe's report from every group's runs `res[comp][mode][g]` (`_probe_run` results) and oracle tops
    `oracle_top[g][b][i]`."""
    S = dict(vs_oracle={}, cross_group={}, cross_mode={}, cross_comp={}, oracle_cross_group={})
    thirds = [(1, n // 3), (n // 3 + 1, 2 * n // 3), (2 * n // 3 + 1, n)]

    def mean(v):
        return round(sum(v) / len(v), 3) if v else None

    def idx(run):
        return {(p[0], p[1]): p for p in run["preds"]}

    for comp, modes in res.items():
        for mode, runs in modes.items():
            ps = [p for g, run in runs.items() for p in run["preds"]]
            st = [p[6] for p in ps]
            S["vs_oracle"][f"{comp}/{mode}"] = dict(
                dmax=_qs([s["dmax"] for s in st]), dmarg=_qs([abs(s["dmarg"]) for s in st]),
                top1_agree=f"{sum(s['agree'] for s in st)}/{len(st)}",
                copy_top1=dict(decode=f"{sum(s['dcopy'] > 0 for s in st)}/{len(st)}",
                               oracle=f"{sum(s['ocopy'] > 0 for s in st)}/{len(st)}"),
                copy_margin_mean=dict(decode=mean([s["dcopy"] for s in st]), oracle=mean([s["ocopy"] for s in st])),
                dmarg_by_third=[mean([abs(p[6]["dmarg"]) for p in ps if lo <= p[1] <= hi]) for lo, hi in thirds],
                dmarg_after_reject=dict(yes=mean([abs(p[6]["dmarg"]) for p in ps if p[4]]),
                                        no=mean([abs(p[6]["dmarg"]) for p in ps if not p[4]])),
                dmarg_by_row=[mean([abs(p[6]["dmarg"]) for p in ps if p[2] == j]) for j in range(3)],
                y0_ok=all(run["y0_ok"] for run in runs.values()),
                steps=max((run["steps"] for run in runs.values()), default=0))
            if len(runs) > 1 and 0 in runs:  # identical inputs in every group: the group placement's noise
                base = idx(runs[0])
                dl, dm = [], []
                for g, run in runs.items():
                    if g == 0:
                        continue
                    for key, p in idx(run).items():
                        if key in base:
                            x, y = _pair(p[6]["dtop"], base[key][6]["dtop"])
                            dl.append(x)
                            dm.append(y)
                S["cross_group"][f"{comp}/{mode}"] = dict(dlogit_top=_qs([x for x in dl if x == x]), dmargin=_qs(dm))
        for m1, m2 in (("rej", "rej_good"), ("all", "rej_good"), ("exact", "rej_good")):
            if m1 in modes and m2 in modes:
                dl, dm = [], []
                for g, run in modes[m1].items():
                    other = idx(modes[m2].get(g) or dict(preds=[]))
                    for key, p in idx(run).items():
                        if key in other:
                            x, y = _pair(p[6]["dtop"], other[key][6]["dtop"])
                            dl.append(x)
                            dm.append(y)
                S["cross_mode"][f"{comp}/{m1}-{m2}"] = dict(dlogit_top=_qs([x for x in dl if x == x]), dmargin=_qs(dm))
    for c1, c2 in (("mirror", "solo"), ("full", "solo"), ("full", "mirror")):
        for mode in NUMERICS_MODES:
            r1 = ((res.get(c1) or {}).get(mode) or {}).get(0)
            r2 = ((res.get(c2) or {}).get(mode) or {}).get(0)
            if r1 and r2:
                o = idx(r2)
                pr = [_pair(p[6]["dtop"], o[key][6]["dtop"]) for key, p in idx(r1).items() if key in o]
                S["cross_comp"][f"{c1}-{c2}/{mode}"] = dict(dlogit_top=_qs([x for x, _ in pr if x == x]),
                                                            dmargin=_qs([y for _, y in pr]))
    if len(oracle_top) > 1:
        pr = [_pair(oracle_top[g][b][i], oracle_top[0][b][i]) for g in oracle_top if g != 0
              for b in range(len(oracle_top[0])) for i in range(len(oracle_top[0][b]))]
        S["oracle_cross_group"] = dict(dlogit_top=_qs([x for x, _ in pr if x == x]), dmargin=_qs([y for _, y in pr]))
    return S


def numerics_probe(eng, n_tokens: int = 24, n_req: int = 2, period: int = 61, reps: int = 7, seed: int = 56,
                   head: int = 20, B: int | None = None, comps=NUMERICS_COMPS, modes=NUMERICS_MODES,
                   log=print) -> dict:
    """Device diagnostic of the decode path's numerics (report only, raises nothing on a numeric result): is a
    divergence between batch compositions / MTP schedules near-tie noise or a verify / rollback bug? Every decode run
    is TEACHER-FORCED along one fixed trajectory per probe request (the copy continuation of the self-test's
    `copy_prompt`: after each step the request's next token and drafts are reset to the trajectory's), so every
    position of every run is comparable; each committed verify row's full-vocab logits are compared with the
    teacher-forced PREFILL logits of the same position (`oracle_logits`, the request's own group). Modes (accept=):
      exact:    drafts = the trajectory's next k tokens, exact acceptance (rows reject where the model disagrees);
      all:      the same drafts, all k forced accepted (no rejected row, three positions per step);
      rej:      garbage drafts (PROBE_GARBAGE ids), forced 0 (two rejected rows every step: a rolled-back row's
                state leaking into the GDN / conv / PLE / KV would show here and in rej - rej_good);
      rej_good: the trajectory's drafts, forced 0 (the same rollbacks, correct tokens): one position per step, row 0,
                the plain-decode path within the MTP step.
    Compositions: mirror (every group, the probe requests only), full (every group, B - n_req exact-acceptance
    filler requests first, the probes at the last rows), solo (on request: only group 0 busy). A run that raises is
    reported (`errors`) and the others go on. There is no MTP-off decode region (G1 and the PLE window are built for
    L = k + 1 rows): rej_good is plain decode's path inside the MTP step (row 0 committed, one token per step). The
    report
    (`numerics_summary`): per comp/mode the distribution of max |dlogit| over the vocab (dmax) and of the oracle
    top-1 - top-2 gap's shift (dmarg) against the oracle, top-1 agreement, the copy-token accuracy of decode vs
    oracle, dmarg by thirds of the trajectory (growth), after a rejected step or not, by verify row; cross_group (the
    same inputs in every group: the placement's noise), cross_mode (rej / all / exact vs rej_good, per group),
    cross_comp (group 0 across compositions) and oracle_cross_group (the prefill path's own placement noise), each
    as max |dlogit| over the common top-PROBE_TOPK ids and the margin difference. Needs the prefill (T = max
    prefill bucket, C = min context bucket) and decode (bucket B) shapes warmed; collective (every rank)."""
    import torch.distributed as dist

    t0 = time.time()
    G, k, tp = eng.n_groups, eng.ecfg.mtp_k, eng.ecfg.tp
    assert k > 0, "numerics_probe needs MTP (mtp_k > 0)"
    B = B or max(eng.ecfg.decode_buckets)
    T = max(eng.ecfg.prefill_buckets)
    C = min(eng.ecfg.context_buckets)
    assert n_req <= B
    prompts, refs = probe_sequences(n_req, period, reps, seed, head, n_tokens + 2 * k + 2)
    fillers = [copy_prompt(period, reps, seed + 100 + j, head=head, pool=COPY_WORDS) for j in range(B - n_req)]
    orc = oracle_logits(eng, prompts, refs, n_tokens, T, C)
    mine = dict(runs={}, oracle_top=[[_top(orc[b][i]) for i in range(n_tokens + 1)] for b in range(n_req)])
    errors = {}
    for comp in comps:
        for mode in modes:
            t1 = time.time()
            try:
                run = _probe_run(eng, comp, mode, prompts, refs, fillers, n_tokens, B, T, C, orc)
            except Exception as e:  # noqa: BLE001 - report only: the other runs go on
                errors[f"{comp}/{mode}"] = f"{type(e).__name__}: {str(e)[:300]}"
                run = dict(preds=[], accept=[], y0_ok=False, steps=0)
            mine["runs"].setdefault(comp, {})[mode] = run
            log(f"numerics probe {comp}/{mode}: {run['steps']} steps in {time.time() - t1:.1f} s"
                + (f" ERROR {errors[f'{comp}/{mode}']}" if f"{comp}/{mode}" in errors else ""))
    if G > 1 and dist.is_available() and dist.is_initialized():
        allr = [None] * dist.get_world_size()
        dist.all_gather_object(allr, mine)
        grp = {g: allr[g * tp] for g in range(G)}
    else:  # one process: only this rank's group was observed
        grp = {eng.own: mine}
    res = {comp: {mode: {g: grp[g]["runs"][comp][mode] for g in grp if grp[g]["runs"][comp][mode]["preds"]}
                  for mode in modes} for comp in comps}
    rep = numerics_summary(res, {g: grp[g]["oracle_top"] for g in grp}, G, n_tokens)
    rep.update(n_tokens=n_tokens, n_req=n_req, B=B, groups=G, prompt_len=len(prompts[0]), errors=errors,
               seconds=round(time.time() - t0, 1),
               accept={f"{c}/{m}": res[c][m][min(res[c][m])]["accept"] if res[c][m] else None
                       for c in comps for m in modes},
               preds_g0={f"{c}/{m}": [[p[0], p[1], p[2], p[4], p[6]["dmax"], p[6]["dmarg"], p[6]["om"],
                                       p[6]["dm"], p[6]["dcopy"], p[6]["ocopy"]] for p in res[c][m][0]["preds"]]
                         for c in comps for m in modes if 0 in res[c][m]})
    return rep


# ------------------------------------------------------------------------------------------ KV / state hand-off record
def _qsa_layer_keys(pools: dict) -> list:
    """(record layer key, pool name) of every QSA pool: main-stack layers by id, then "mtp"."""
    ks = [k[len("qsa_cache.L"):] for k in pools if k.startswith("qsa_cache.L")]
    main = sorted(int(k) for k in ks if k != "mtp")
    return [(str(i), f"qsa_cache.L{i}") for i in main] + ([("mtp", "qsa_cache.Lmtp")] if "mtp" in ks else [])


def _state_keys(pools: dict) -> list:
    """(record name, pool name) of every state pool (GDN conv / ssm, PLE conv)."""
    out = []
    for k in sorted(pools):
        if k.startswith("gdn_conv.L"):
            out.append((f"gdn.{k[len('gdn_conv.L'):]}.conv", k))
        elif k.startswith("gdn_ssm.L"):
            out.append((f"gdn.{k[len('gdn_ssm.L'):]}.ssm", k))
        elif k.startswith("ple_conv.L"):
            out.append((f"ple.{k[len('ple_conv.L'):]}.conv", k))
    return out


def export_request(pools: dict, r, c0: int, c1: int, shard: int, kv_shards: int, tp: int, tp_rank: int,
                   meta: dict | None = None) -> tuple[dict, dict]:
    """One core's record (pd_record) of request r's delta [c0, c1) from its pools (host or device tensors; the
    arrays come back on the host): the core's owned blocks of [c0, c1) of every QSA pool (k / v rows at positions
    >= c1 and compressed groups not complete below c1 zeroed), the open group's owned raw keys from the ring (p % R of
    the pool's ring width R), and the request slot's GDN / PLE state. meta: the request fields the engine does not
    hold (session, y1, drafts, sampling, seed); ngram_ctx and the geometry are filled here."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    S = kv_shards
    jb = PR.owned_blocks(c0, c1, shard, S)
    pp = PR.open_positions(c1, shard, S)
    loc = torch.tensor([r.blocks[j] // S for j in jb], dtype=torch.long)
    tok = torch.tensor([[32 * j + i for i in range(PR.BLOCK)] for j in jb], dtype=torch.long).view(len(jb), PR.BLOCK)
    tmask = ((tok >= c0) & (tok < c1)).view(len(jb), PR.BLOCK, 1, 1)
    glast = torch.tensor([[32 * j + 4 * g + 3 for g in range(PR.GPB)] for j in jb], dtype=torch.long).view(len(jb),
                                                                                                         PR.GPB)
    gmask = ((glast >= c0) & (glast < c1 // PR.RATIO * PR.RATIO)).view(len(jb), PR.GPB, 1)
    arrays = {}
    for L, pn in _qsa_layer_keys(pools):
        c = pools[pn]
        dev = c["k"].device
        li = loc.to(dev)
        k, v, comp = (c[x].index_select(0, li).cpu() for x in ("k", "v", "comp"))
        arrays[f"kv.{L}.blocks"] = torch.tensor(jb, dtype=torch.long)
        arrays[f"kv.{L}.k"] = torch.where(tmask, k, torch.zeros_like(k))
        arrays[f"kv.{L}.v"] = torch.where(tmask, v, torch.zeros_like(v))
        arrays[f"kv.{L}.comp"] = torch.where(gmask, comp, torch.zeros_like(comp))
        R = c["raw"].shape[1]
        rs = torch.tensor([(r.blocks[p // PR.BLOCK] // S) * R + p % R for p in pp], dtype=torch.long)
        arrays[f"raw.{L}.pos"] = torch.tensor(pp, dtype=torch.long)
        arrays[f"raw.{L}.keys"] = c["raw"].view(-1, PR.IDX_DIM).index_select(0, rs.to(dev)).cpu()
    for name, pn in _state_keys(pools):
        arrays[name] = pools[pn][r.slot].cpu().clone()
    m = dict(version=PR.VERSION, rid=r.rid, session=None, c0=c0, c1=c1, y1=r.next_tok, drafts=list(r.drafts),
             ngram_ctx=list(r.ngram_ctx), temperature=0.0, top_k=0, top_p=1.0, seed=0, tp=tp, kv_shards=S,
             tp_rank=tp_rank)
    m.update(meta or {})
    return m, arrays


def import_request(pools: dict | None, alloc, meta: dict, arrays: dict | None, shard: int, prefix=None):
    """A record (pd_record) into fresh blocks and slots of `alloc` (the request's DP group's allocator: every rank calls
    this for every imported request, so the replicated allocators agree; pools / arrays: the own group's ranks only,
    None elsewhere). KV rows go to the decode allocator's blocks (local id = global // kv_shards; no re-layout), the
    open group's raw keys to ring entry p % R of the decode pools' ring width R (8 at MTP k = 2, 4 on the prefill
    side), the state to the request's slot r.slot (= slots[0]). c0 > 0: `prefix` (the shared blocks of [0, c0), as
    Alloc.new_request) must cover it; a partial first block merges owner-only (only positions >= c0 and groups ending
    at or past c0 are written). Returns the Request (seq_len c1, next_tok y1, drafts)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    c0, c1, S = int(meta["c0"]), int(meta["c1"]), int(meta["kv_shards"])
    assert S == alloc.shards, (S, alloc.shards)
    r = alloc.new_request(prefix=prefix)
    assert r.seq_len == c0 // PR.BLOCK * PR.BLOCK if c0 else r.seq_len == 0, (r.seq_len, c0)
    if c0 % PR.BLOCK and c0 // PR.BLOCK < len(r.blocks):  # the partial block is written: it must be the request's own
        raise ValueError(f"import at c0={c0}: a shared partial block cannot be merged (32-aligned prefixes only)")
    alloc.ensure_blocks(r, c1)
    r.seq_len = c1
    r.next_tok = int(meta["y1"])
    r.drafts = [int(d) for d in meta["drafts"]]
    r.ngram_ctx = [int(t) for t in meta["ngram_ctx"]]
    if pools is None:
        return r
    jb = PR.owned_blocks(c0, c1, shard, S)
    loc = torch.tensor([r.blocks[j] // S for j in jb], dtype=torch.long)
    tok = torch.tensor([[32 * j + i for i in range(PR.BLOCK)] for j in jb], dtype=torch.long).view(len(jb), PR.BLOCK)
    tmask = (tok >= c0).view(len(jb), PR.BLOCK, 1, 1)
    glast = torch.tensor([[32 * j + 4 * g + 3 for g in range(PR.GPB)] for j in jb], dtype=torch.long).view(len(jb),
                                                                                                         PR.GPB)
    gmask = (glast >= c0).view(len(jb), PR.GPB, 1)
    for L, pn in _qsa_layer_keys(pools):
        c = pools[pn]
        dev = c["k"].device
        li = loc.to(dev)
        assert [int(x) for x in arrays[f"kv.{L}.blocks"]] == jb, (L, jb)
        for x, msk in (("k", tmask), ("v", tmask), ("comp", gmask)):
            old = c[x].index_select(0, li)
            c[x][li] = torch.where(msk.to(dev), arrays[f"kv.{L}.{x}"].to(dev, c[x].dtype), old)
        if "comp_slot" in c and getattr(r, "comp_slot", 0) > 0:
            if c0 > 0:
                pre_jb = PR.owned_blocks(0, c0 // PR.BLOCK * PR.BLOCK, shard, S)
                if pre_jb:
                    pre_loc = torch.tensor([r.blocks[j] // S for j in pre_jb], dtype=torch.long, device=dev)
                    pre_lb = torch.tensor([j // S for j in pre_jb], dtype=torch.long, device=dev)
                    c["comp_slot"][r.comp_slot, pre_lb] = c["comp"].index_select(0, pre_loc)
            if jb:
                lb_d = torch.tensor([j // S for j in jb], dtype=torch.long, device=dev)
                c["comp_slot"][r.comp_slot, lb_d] = c["comp"].index_select(0, li)
        R = c["raw"].shape[1]
        pp = [int(p) for p in arrays[f"raw.{L}.pos"]]
        if pp:
            rs = torch.tensor([(r.blocks[p // PR.BLOCK] // S) * R + p % R for p in pp], dtype=torch.long).to(dev)
            c["raw"].view(-1, PR.IDX_DIM)[rs] = arrays[f"raw.{L}.keys"].to(dev, c["raw"].dtype)
    for name, pn in _state_keys(pools):
        dst, src = pools[pn], arrays[name].to(pools[pn].device, pools[pn].dtype)
        if tuple(dst.shape[1:]) == tuple(src.shape):
            dst[r.slot] = src
        else:  # the PLE window (ple_window): the record's Ls state rows into rows 0..Ls-1 (acc 0)
            dst[r.slot, :src.shape[0]] = src
    for pn in [k for k in pools if k.startswith("gdn_win.L")]:  # G1: the window's rows 0..2 from the imported conv
        i = pn[len("gdn_win.L"):]
        conv, ssm = pools[f"gdn_conv.L{i}"], pools[f"gdn_ssm.L{i}"]
        slot = torch.tensor([r.slot], dtype=torch.long, device=conv.device)
        g1_window_from_conv(pools[pn], conv, slot, g1_perm_of(conv, ssm).to(conv.device))
    return r
