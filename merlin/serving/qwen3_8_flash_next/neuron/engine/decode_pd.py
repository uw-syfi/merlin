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
- the startup self-test of that kernel at every row count the run uses (`fused_self_test`).

The KV / state import record (Phase 3) lives in pd_record.py (no torch at import: the prefill side imports it too).
"""

from __future__ import annotations

import time

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

FUSED_IMPL = "fused_decode"
FUSED_T = 256  # moe_decode_fused_r1_nki.MAX_T: rows per kernel launch (T even, T / 2 <= 128 per LNC2 program)
FUSED_KEYS = ("f_gate_t", "f_e0", "f_w_gu", "f_c_gu", "f_w_dn", "f_c_dn")
DROP_KEYS = ("w_gu", "w_gu_s", "w_down", "w_down_s")  # the checkpoint's block-scaled FP8 experts: not kept
# the expert kernel's own tolerance (moe_fp8x8.x8_self_test / plan 50's p50 `x8_ok`): Frobenius rel < TOL_EMU and every
# live row < 5 TOL_EMU against the gu-numerics emulation; rel < TOL_REF and every row < 2 TOL_REF against the fp32
# reference on the checkpoint's own bytes; rows without a local expert exactly 0
TOL_EMU, TOL_REF = 1e-2, 0.08
_HOST_TEST: dict = {}  # the first converted layer's host operands (the self-test's references)


def uses_fused(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == FUSED_IMPL


def _mf():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF

    return MF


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


def fused_device_weights(m: dict, device, keep_host: bool = False) -> dict:
    """Host MoE dict of one rank (weights.shard_moe_sliced) -> the device dict of the fused path: the router gate and
    the shared expert as moe_ops.to_device does (BF16), the kernel operands f_* in their own dtypes (gate_t BF16, e0
    int32, x8pc experts float8_e4m3fn, scales fp32), no block-scaled experts. keep_host: remember this layer's host
    operands for `fused_self_test` (the first layer)."""
    h = fused_host_operands(m)
    rest = {k: v for k, v in m.items() if k not in DROP_KEYS}
    d = moe_ops.to_device(rest, device)
    for k, v in h["op"].items():
        d[f"f_{k}"] = v.contiguous().to(device)
    if keep_host and not _HOST_TEST:
        _HOST_TEST.update(h, ref={k: m[k] for k in DROP_KEYS}, gate=m["gate"].to(torch.bfloat16),
                          es=int(m["expert_start"]))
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


def fused_routed(x, w: dict, kernel=None):
    """The rank's routed sum [T, H] BF16 of world-gathered rows x [T, H] (T even): one fused-kernel launch per
    FUSED_T-row slice. kernel(x_slice, op) -> (y, ids): default the round-1 entry on the LNC2 grid."""
    kernel = kernel or (lambda xs, op: _mf().run_r1(xs, op))
    op = fused_op(w)
    T = x.shape[0]
    assert T % 2 == 0, T
    ys = [kernel(x[t0:t0 + FUSED_T].contiguous(), op)[0] for t0 in range(0, T, FUSED_T)]
    return ys[0] if len(ys) == 1 else torch.cat(ys, 0)


def _block_scale(y, s):
    """y [T, n * 128] fp32 times per-128-column scales s [n] (static reshape, no gather)."""
    T, C = y.shape
    return (y.view(T, C // 128, 128) * s.float().view(1, C // 128, 1)).view(T, C)


def dense_routed(x, w: dict, router: str = "torch_topk_first"):
    """The rank's routed sum [T, H] fp32 of world-gathered rows x [T, H] on the fused path's own device operands (f_*),
    as fixed-shape XLA ops, no NKI kernel: the XLA router (the fused kernel's top-10 ids equal it bitwise: plan 50 j189,
    the S1 self-test), the rank's E_L local experts dense over every row (affinity 0 for rows not routed there), each
    expert's x8pc FP8 gate/up and down weights read as BF16 (exact) with their per-128-column fp32 scales, h = silu(g) u
    rounded to BF16, fp32 sums. x is not quantized (the kernel's token FP8 step is the one numeric difference from
    moe_decode_fused.routed_emulation). Rows are independent (no expert schedule, so no batch-composition
    dependence). Prefill-like forwards use it (the bench's context build and MTP prefill): j210, the prefill layer
    region holding 16 fused-kernel launches (4,096 world rows in 256-row slices) failed neuronx-cc with NCC_INLA001
    on every rank and bucket, while the one-launch decode regions compiled."""
    tw, tid, _ = moe_ops.IMPLS["moe_router"][router](x, w["gate"])
    EL = w["f_w_gu"].shape[0]
    T, H = x.shape
    I = w["f_w_dn"].shape[1] // H
    lid = tid.to(torch.int32) - w["f_e0"].view(1, 1)                                  # [T, K] local expert ids
    ar = torch.arange(EL, dtype=torch.int32, device=x.device)
    aff = (tw.float().unsqueeze(-1) * (lid.unsqueeze(-1) == ar).float()).sum(1)       # [T, E_L] fp32
    xb = x.to(torch.bfloat16)
    out = None
    for e in range(EL):
        g = _block_scale(torch.matmul(xb, w["f_w_gu"][e].view(H, 2 * I).to(torch.bfloat16)).float(), w["f_c_gu"][e])
        h = (torch.nn.functional.silu(g[:, :I]) * g[:, I:]).to(torch.bfloat16)
        y = _block_scale(torch.matmul(h, w["f_w_dn"][e].view(I, H).to(torch.bfloat16)).float(), w["f_c_dn"][e])
        y = y * aff[:, e:e + 1]
        out = y if out is None else out + y
    return out


def fused_moe_block(x, w: dict, live, groups: int, shared: str = "torch", kernel=None, routed: str = "fused"):
    """The partial MoE output [T, H] of one rank (moe_block's contract) on the fused path: padded rows filled
    (`fill_padded`), the routed sum (routed "fused": plan 50's kernel on 256-row slices, the decode-like forwards;
    "dense": `dense_routed`, the prefill-like forwards), plus the shared expert's slice on every (filled) row in fp32,
    rounded once."""
    xf = fill_padded(x, live, groups)
    out = dense_routed(xf, w) if routed == "dense" else fused_routed(xf, w, kernel).float()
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


def fused_self_test(w: dict, device, rows=(192, 64, 32, 256), groups: int = 8, run=None, log=print) -> list:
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
        bitwise the same live outputs.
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
    gate_d = w["gate"]
    out = []

    def dev_fn(x, live, gate):
        xf = fill_padded(x, live, groups)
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
    log("fused decode MoE (plan 50 r1) self-test passed: " + ", ".join(
        f"T={m['T']} rel_emu {m['rel_emu']:.2e} rel_ref {m['rel_ref']:.2e}" for m in out))
    return out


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
            c[x].index_copy_(0, li, torch.where(msk.to(dev), arrays[f"kv.{L}.{x}"].to(dev, c[x].dtype), old))
        R = c["raw"].shape[1]
        pp = [int(p) for p in arrays[f"raw.{L}.pos"]]
        if pp:
            rs = torch.tensor([(r.blocks[p // PR.BLOCK] // S) * R + p % R for p in pp], dtype=torch.long).to(dev)
            c["raw"].view(-1, PR.IDX_DIM).index_copy_(0, rs, arrays[f"raw.{L}.keys"].to(dev, c["raw"].dtype))
    for name, pn in _state_keys(pools):
        pools[pn][r.slot] = arrays[name].to(pools[pn].device, pools[pn].dtype)
    return r
