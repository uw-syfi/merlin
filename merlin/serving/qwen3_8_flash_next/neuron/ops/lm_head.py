"""Host/device wrapper for `lm_head_nki.py`: the fused LNC2 streaming BF16 `lm_head + local argmax` and
`lm_head + local top-k` kernels behind head impl `lm_head_argmax` "nki_wt" (ops/head.py `lm_head_argmax_nki_wt`,
ops/sampling.py `lm_head_local_topk`).

The weight is the pre-transposed pure BF16 `lm_head_t [H, V_l]` (engine/weights.py transposes `lm_head` when the
profile selects "nki_wt" and the kernels import, `transposed_weight`). Served schedules:
  - argmax: `lm_head_argmax_wt_v2048_hw` (`V_TILE=2048`, 8-deep dual-queue HWDGE `sync` / `scalar`): the MTP draft
    heads and every greedy head;
  - local top-k: `lm_head_local_topk_wt_k{24,32,64}` (`V_TILE=2048`, exact top-`K_PAD` candidates per tile): the
    sampled target head (decode sample_k 20 -> k24, prefill sample_k 64 -> k64).
`lm_head_nki.py` also holds the schedules the A/B did not select (`wt_v2048`, `wt_v2048_mix`, `wt_v1024`, `wt_v512`,
`direct`, `local_topk_wt_k64_mix`); this wrapper builds only the served entries.

Plan 151 (EngineConfig.lm_head_world "mtp"): the MTP draft heads over the world vocab slices run the served argmax
schedule (`ARGMAX_SCHEDULE`) on each rank's pre-transposed world slice `lm_head_t_world [H, V / world]` (ops/head.py
"world-vocab heads"); `world_self_test` is their start-up check (Engine.lm_head_world_self_test) and
`release_programs` releases what it compiled and loaded.

Strict contract (`CONTRACT-agentx.md:109-113`): `lm_head` weights are ALWAYS pure BF16 (zero FP8 quantization).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path

import torch

PMAX = 128
TOPK_V_TILE = 2048
MAX_LOCAL_TOPK = 64
ARGMAX_ENTRY = "lm_head_argmax_wt_v2048_hw"
ARGMAX_SCHEDULE = ARGMAX_ENTRY.removeprefix("lm_head_argmax_")  # "wt_v2048_hw" (plan 151: the world heads'
# stage kinds and self-test name it, head.world_variant)
TOPK_ENTRIES = {24: "lm_head_local_topk_wt_k24", 32: "lm_head_local_topk_wt_k32", 64: "lm_head_local_topk_wt_k64"}
ENTRIES = (ARGMAX_ENTRY, *TOPK_ENTRIES.values())


def source_hash() -> str:
    ops = Path(__file__).resolve().parent
    return hashlib.sha256((ops / "lm_head_nki.py").read_bytes()).hexdigest()[:10]


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import lm_head_nki as K
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    tag = source_hash()
    out = {}
    for name in ENTRIES:
        fn = getattr(K, name)
        fn.__qualname__ = f"{name}_{tag}"
        out[name] = wrap_nki(nki.jit(fn))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def lnc(nprog: int | None = None) -> int:
    p = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")) if nprog is None else int(nprog)
    return 2 if p >= 2 else 1


def available() -> bool:
    """True iff the kernels imported (nki + libtorch_neuronx_lite)."""
    return bool(_KERNELS)


def transposed_weight(impl: str) -> bool:
    """True iff head impl `impl` runs on the transposed `lm_head_t [H, V_l]`: "nki_wt" where the kernels import (a
    host without them keeps `lm_head [V_l, H]` and the impl's BF16 torch fallback)."""
    return impl == "nki_wt" and available()


def prepare_weight_t(w: torch.Tensor) -> torch.Tensor:
    """Pre-transpose pure BF16 `lm_head [V_l, H]` -> contiguous `lm_head_t [H, V_l]` (zero FP8)."""
    assert w.ndim == 2 and w.dtype == torch.bfloat16, f"lm_head must be 2D BF16, got {tuple(w.shape)} {w.dtype}"
    return w.t().contiguous()


def k_pad_for(k: int) -> int:
    if 1 <= k <= 24:
        return 24
    if k <= 32:
        return 32
    if k <= 64:
        return 64
    raise ValueError(f"lm_head_local_topk_nki supports 1 <= k <= 64, got k={k}")


def local_topk_entry(k: int) -> str:
    return TOPK_ENTRIES[k_pad_for(k)]


def can_use_argmax(x: torch.Tensor, w_t: torch.Tensor, *, allow_cpu: bool = False,
                   nprog: int | None = None) -> bool:
    """True iff shapes, BF16 dtypes, and LNC geometry fit `lm_head_argmax_nki` (`w_t [H, V_l]`)."""
    if not _KERNELS:
        return False
    if not allow_cpu and x.device.type == "cpu":
        return False
    if x.ndim != 2 or w_t.ndim != 2 or x.dtype != torch.bfloat16 or w_t.dtype != torch.bfloat16:
        return False
    N, H = x.shape
    if N < 1 or H < PMAX or H % PMAX != 0 or w_t.shape[0] != H:
        return False
    V_l = w_t.shape[1]
    p = lnc(nprog)
    if V_l % p != 0:
        return False
    V_p = V_l // p
    return V_p >= 2 and V_p % 2 == 0


def can_use_local_topk(x: torch.Tensor, w_t: torch.Tensor, k: int, *, allow_cpu: bool = False,
                       nprog: int | None = None) -> bool:
    """True iff shapes, BF16 dtypes, and `k <= 64` fit `lm_head_local_topk_nki` (`w_t [H, V_l]`)."""
    if not _KERNELS:
        return False
    if not (1 <= k <= MAX_LOCAL_TOPK):
        return False
    if not allow_cpu and x.device.type == "cpu":
        return False
    if x.ndim != 2 or w_t.ndim != 2 or x.dtype != torch.bfloat16 or w_t.dtype != torch.bfloat16:
        return False
    N, H = x.shape
    Hw, V_l = w_t.shape
    p = lnc(nprog)
    if N < 1 or H < PMAX or H % PMAX != 0 or Hw != H or V_l % p != 0:
        return False
    V_p = V_l // p
    if V_p % 8 != 0:
        return False
    kp = k_pad_for(k)
    tail = ((V_p - 1) % TOPK_V_TILE) + 1
    return tail >= kp


def _run_argmax_chunk(xc: torch.Tensor, w: torch.Tensor, vs_2d: torch.Tensor, entry: str, p: int):
    m = xc.shape[0]
    if m % 2 == 1:
        xc_in = torch.cat([xc, xc[:1]], dim=0).contiguous()
    else:
        xc_in = xc.contiguous()
    out_v, out_i = _KERNELS[entry][p](xc_in, w, vs_2d)
    return out_v[0, :m].contiguous(), out_i[0, :m].contiguous()


def lm_head_argmax_nki(x: torch.Tensor, w_t: torch.Tensor, vocab_start: torch.Tensor, *,
                       nprog: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LNC2 BF16 `lm_head + local argmax` -> `(max_val [N] fp32, global_idx [N] int32)` on `w_t [H, V_l]`.

    Exact lowest-ID tie-breaking across columns, V-tiles, and LNC2 cores (matches `torch.max` / `argmax_combine`).
    Handles arbitrary `N >= 1` (chunks `> 128` rows and pads odd chunks by 1 row internally).
    """
    if w_t.shape[0] != x.shape[1]:
        raise ValueError(f"lm_head_argmax_nki expects w_t [H, V_l] with H={x.shape[1]}, got {tuple(w_t.shape)}")
    entry = ARGMAX_ENTRY
    p = lnc(nprog)
    vs_2d = vocab_start.to(torch.int32).reshape(1, 1).contiguous()
    w_c = w_t.contiguous()
    N = x.shape[0]
    if N <= PMAX:
        return _run_argmax_chunk(x, w_c, vs_2d, entry, p)
    vs, is_ = [], []
    for r0 in range(0, N, PMAX):
        v, i = _run_argmax_chunk(x[r0:r0 + PMAX], w_c, vs_2d, entry, p)
        vs.append(v)
        is_.append(i)
    return torch.cat(vs, dim=0), torch.cat(is_, dim=0)


def _run_topk_chunk(xc: torch.Tensor, w_t: torch.Tensor, vs_2d: torch.Tensor, k: int, entry: str, p: int):
    m = xc.shape[0]
    if m % 2 == 1:
        xc_in = torch.cat([xc, xc[:1]], dim=0).contiguous()
    else:
        xc_in = xc.contiguous()
    cand_v, cand_i = _KERNELS[entry][p](xc_in, w_t, vs_2d)
    if m != xc_in.shape[0]:
        cand_v = cand_v[:m]
        cand_i = cand_i[:m]
    v, j = torch.topk(cand_v, k, dim=-1, sorted=False)
    i = torch.gather(cand_i, -1, j)
    return v, i


def lm_head_local_topk_nki(x: torch.Tensor, w_t: torch.Tensor, k: int, vocab_start: torch.Tensor, *,
                           nprog: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LNC2 BF16 `lm_head + local top-k` -> `(values [N, k] fp32, global_ids [N, k] int32)`.

    Stage 1 runs in NKI (streams `w_t [H, V_l]` once, extracts per-tile top-`K_PAD` via `max8` + `nc_match_replace8`,
    zero `nc_n_gather`, zero `[N, V_l]` HBM logits); stage 2 selects exact top-`k` from the compact candidate tensor.
    """
    entry = local_topk_entry(k)
    p = lnc(nprog)
    vs_2d = vocab_start.to(torch.int32).reshape(1, 1).contiguous()
    w_c = w_t.contiguous()
    N = x.shape[0]
    if N <= PMAX:
        return _run_topk_chunk(x, w_c, vs_2d, k, entry, p)
    vs, is_ = [], []
    for r0 in range(0, N, PMAX):
        v, i = _run_topk_chunk(x[r0:r0 + PMAX], w_c, vs_2d, k, entry, p)
        vs.append(v)
        is_.append(i)
    return torch.cat(vs, dim=0), torch.cat(is_, dim=0)


# ============================================================================================= parity self-test
def _golden_argmax(x: torch.Tensor, w: torch.Tensor, vocab_start: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated logits of BF16 `(x, w)` + deterministic lowest-ID argmax."""
    logits = torch.matmul(x.float(), w.float().t())
    v, i = torch.max(logits, dim=-1)
    return v, i.to(torch.int32) + int(vocab_start)


def _golden_topk(x: torch.Tensor, w: torch.Tensor, k: int, vocab_start: int) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.matmul(x.float(), w.float().t())
    v, i = torch.topk(logits, k, dim=-1, sorted=True)
    return v, i.to(torch.int32) + int(vocab_start)


def make_tie_test_weights(V_l: int, H: int, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Construct `(x [6, H] bf16, w [V_l, H] bf16, expected_tie_indices)` exercising EVERY tie-break boundary
    for any `H >= 128` (`H % 128 == 0`) and `V_l >= 1024`:
      row 0: intra-tile tie within tile 0 (cols 7 and 311 -> must pick 7)
      row 1: cross-tile tie on LNC core 0 (cols 19 and c1_hi -> must pick 19)
      row 2: cross-core tie between LNC core 0 and core 1 (cols 13 and V_l//2 + 5 -> must pick 13)
      row 3: tail-tile winner on LNC core 1 (col V_l - 3 -> must pick V_l - 3)
      row 4: all-equal zero row (all logits 0.0 -> must pick 0)
      row 5: negative-only logits with cross-core tie (cols 42 and V_l//2 + 100 -> must pick 42)
    """
    assert H >= 128 and H % 128 == 0 and V_l >= 1024 and V_l % 2 == 0, (V_l, H)
    g = torch.Generator().manual_seed(seed)
    V_p = V_l // 2
    x = torch.zeros(6, H, dtype=torch.bfloat16)
    w = (torch.randn(V_l, H, generator=g) * 0.05).clamp(-0.25, 0.25).to(torch.bfloat16)

    # Plant unit-norm directions in orthogonal 16-col slices within 0:96 so planted peaks (+16.0) strictly dominate
    # clamped noise (<= 4.0) for any H >= 128.
    x[0, 0:16] = 1.0
    w[7, :] = 0.0
    w[311, :] = 0.0
    w[7, 0:16] = 1.0
    w[311, 0:16] = 1.0

    c1_hi = 2067 if V_p > 2067 else (V_p - 2)
    x[1, 16:32] = 1.0
    w[19, :] = 0.0
    w[c1_hi, :] = 0.0
    w[19, 16:32] = 1.0
    w[c1_hi, 16:32] = 1.0

    x[2, 32:48] = 1.0
    w[13, :] = 0.0
    w[V_p + 5, :] = 0.0
    w[13, 32:48] = 1.0
    w[V_p + 5, 32:48] = 1.0

    x[3, 48:64] = 1.0
    w[V_l - 3, :] = 0.0
    w[V_l - 3, 48:64] = 1.0

    # Row 4: x[4] is all 0.0 -> all logits == 0.0 -> lowest index 0 must win

    # Row 5: every row has negative logit (-32.0), except tied winners 42 and V_p + 100 (-4.0 -> 42 must win)
    x[5, 80:96] = -1.0
    w[:, 80:96] = 2.0
    w[42, 80:96] = 0.25
    w[V_p + 100, 80:96] = 0.25

    expected = {0: 7, 1: 19, 2: 13, 3: V_l - 3, 4: 0, 5: 42}
    return x.contiguous(), w.contiguous(), expected


def lm_head_self_test(run_fn=None, *, device=None, V_l: int = 4736, H: int = 256, N: int = 16,
                      k: int = 20, vocab_start: int = 62080, nprog: int | None = None) -> dict:
    """Verify exact FP32-golden parity of the served entries (`max_val` rel err < 1e-4, 100% argmax incl. ties,
    exact local_topk at `k` and 64). `run_fn(fn, *args)` can wrap `rt.compile` on Trainium2 or call directly on
    CPU/sim."""
    if run_fn is None:
        run_fn = lambda fn, *a: fn(*a)
    to_dev = (lambda t: t.to(device)) if device is not None else (lambda t: t)

    g = torch.Generator().manual_seed(42)
    x = (torch.randn(N, H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(V_l, H, generator=g) * 0.1).to(torch.bfloat16)
    w_t = prepare_weight_t(w)
    vs = torch.tensor([vocab_start], dtype=torch.int32)

    ref_v, ref_i = _golden_argmax(x, w, vocab_start)
    xt, wt_d, vs_d = to_dev(x), to_dev(w_t), to_dev(vs)

    # Explicit tie-breaking test (intra-tile, cross-tile, cross-core, tail, all-zero, negative-only).
    # Pad `x_tie` [6, H] to `N` rows (when N >= 6) so device runs reuse the exact `(N, H)` compiled NEFF!
    x_tie6, w_tie, exp_tie = make_tie_test_weights(V_l, H)
    if N > 6:
        pad_idx = torch.arange(N) % 6
        x_tie = x_tie6[pad_idx].contiguous()
    else:
        x_tie = x_tie6
    w_tie_t = prepare_weight_t(w_tie)
    ref_tv, ref_ti = _golden_argmax(x_tie, w_tie, vocab_start)
    for r, want_loc in exp_tie.items():
        assert int(ref_ti[r]) == vocab_start + want_loc, (r, int(ref_ti[r]), vocab_start + want_loc)
    xtd, wttd = to_dev(x_tie), to_dev(w_tie_t)

    report = {"argmax": {}, "ties": {}, "local_topk": {}}

    def _call(xa, wa, vsa):
        return lm_head_argmax_nki(xa, wa, vsa, nprog=nprog)

    _call.__qualname__ = "lm_head_self_test_argmax_wt_v2048_hw"
    got_v, got_i = run_fn(_call, xt, wt_d, vs_d)
    gv, gi = got_v.cpu().float(), got_i.cpu().to(torch.int32)
    rel = float((gv - ref_v).norm() / ref_v.norm().clamp_min(1e-12))
    max_abs = float((gv - ref_v).abs().max())
    agree = float((gi == ref_i).float().mean())
    report["argmax"][ARGMAX_ENTRY] = {"rel_err": rel, "max_abs": max_abs, "argmax_agree": agree,
                                      "ok": (rel < 1e-4) and (agree == 1.0)}

    got_tv, got_ti = run_fn(_call, xtd, wttd, vs_d)
    gtv, gti = got_tv.cpu().float(), got_ti.cpu().to(torch.int32)
    rel_t = float((gtv - ref_tv).norm() / ref_tv.norm().clamp_min(1e-12))
    exact_ties = bool(torch.equal(gti[:6], ref_ti[:6]))
    report["ties"][ARGMAX_ENTRY] = {"rel_err": rel_t, "exact_ties": exact_ties,
                                    "got": gti[:6].tolist(), "ref": ref_ti[:6].tolist(),
                                    "ok": (rel_t < 1e-4) and exact_ties}

    # Local top-k parity (the requested `k` and `k=64`)
    topk_cases = []
    for kk in (k, 64):
        if kk not in topk_cases and can_use_local_topk(x, w_t, kk, allow_cpu=True, nprog=nprog):
            topk_cases.append(kk)
    if topk_cases:
        ref_logits = torch.matmul(x.float(), w.float().t())
    for kk in topk_cases:
        ref_kv, ref_ki_loc = torch.topk(ref_logits, kk, dim=-1, sorted=True)
        ref_ki = ref_ki_loc.to(torch.int32) + int(vocab_start)

        def _call_k(xa, wa, vsa, _k=kk):
            return lm_head_local_topk_nki(xa, wa, _k, vsa, nprog=nprog)

        _call_k.__qualname__ = f"lm_head_self_test_topk_k{kk}"
        got_kv, got_ki = run_fn(_call_k, xt, wt_d, vs_d)
        gkv, gki = got_kv.cpu().float(), got_ki.cpu().to(torch.int32)
        gkv_s, ord_g = torch.sort(gkv, dim=-1, descending=True)
        gki_s = torch.gather(gki, -1, ord_g)
        rel_k = float((gkv_s - ref_kv).norm() / ref_kv.norm().clamp_min(1e-12))
        exact_top1 = bool(torch.equal(gki_s[:, 0], ref_ki[:, 0]))
        unique_ok = all(len(set(gki_s[r].tolist())) == kk for r in range(N))
        # Verify every selected ID has golden logit within 1e-4 of the exact rank-k cutoff (1-ULP boundary-tie safe)
        got_loc = (gki_s - int(vocab_start)).long().clamp(0, V_l - 1)
        got_ref_vals = ref_logits.gather(-1, got_loc)
        min_gap = float((got_ref_vals - ref_kv[:, kk - 1:kk]).min())
        set_match = all(set(gki_s[r].tolist()) == set(ref_ki[r].tolist()) for r in range(N))
        ok_k = (rel_k < 1e-4) and exact_top1 and unique_ok and (set_match or min_gap >= -1e-4)
        report["local_topk"][local_topk_entry(kk)] = {
            "rel_err": rel_k, "exact_top1": exact_top1, "set_match": set_match,
            "min_cutoff_gap": min_gap, "ok": ok_k,
        }

    all_ok = (
        all(v["ok"] for v in report["argmax"].values())
        and all(v["ok"] for v in report["ties"].values())
        and all(v["ok"] for v in report["local_topk"].values())
    )
    report["ok"] = all_ok
    return report


# ====================================================================== plan 151: world-vocab heads, start-up check
def world_tie_spec(V: int, world: int, tp: int, H: int, nprog: int = 2) -> dict:
    """Planted exact ties for the world-vocab heads (plan 151) over a vocab of V ids: world slices of V/world ids, TP
    slices of V/tp, LNC programs of half a slice, the kernel's 2048-column V-tiles. Each case is one row direction
    (16 hidden columns): x 1.0 on them, w 1.0 on them for the case's planted ids (logit exactly 16.0, every other id
    0.0), so the expected id is the lowest planted id. Plus an all-zero row (every logit 0.0: id 0) and a negative-only
    row (its direction dense 2.0 over every vocab row, 0.25 for its two planted ids, x -1.0: logits -32.0 / -4.0).
    Returns {"x": [n, H] BF16, "ids": [n] int32, "max": [n] fp32, "planted": [(cols, ids)], "neg": (cols, ids),
    "names": [n]}. Cases whose ids fall outside [0, V) or collide are dropped (small test vocabularies)."""
    Vw, Vt = V // world, V // tp
    raw = [((Vw - 1, Vw), "world slice 0|1"), ((Vt - 1, Vt), "TP slice 0|1 (world slice tp|tp+1)"),
           ((2047, 2048), "V-tile edge"), ((Vw // nprog - 1, Vw // nprog), "world slice LNC program edge"),
           ((Vt // nprog - 1, Vt // nprog), "TP slice LNC program edge"), ((2 * Vt - 1, 2 * Vt), "TP slice 1|2"),
           (((world - 1) * Vw + 2047, (world - 1) * Vw + 2048), "last world slice V-tile edge"),
           ((V - 2, V - 1), "vocab tail"), ((0, V - 1), "vocab extremes"),
           ((5 * Vw + 100, 20 * Vw + 100), "two groups' slices"), ((Vt - 1, Vt, Vw), "three slices"),
           ((V - 1,), "last id alone"), ((Vw + 3,), "world slice 1 alone"),
           ((9 * Vw + 5, 9 * Vw + 300), "intra-tile tie, world slice 9"), ((2 * Vw - 1, 2 * Vw), "world slice 1|2"),
           ((17 * Vw + Vw // nprog - 1, 17 * Vw + Vw // nprog), "world slice 17 LNC program edge")]
    cases = []
    for ids, nm in raw:
        if all(0 <= v < V for v in ids) and len(set(ids)) == len(ids) and (tuple(ids), nm) not in cases:
            cases.append((tuple(ids), nm))
    n = len(cases) + 2
    assert H >= 16 * n, (H, n)
    x = torch.zeros(n, H, dtype=torch.bfloat16)
    planted, exp_i, exp_v, names = [], [], [], []
    for k, (ids, nm) in enumerate(cases):
        cols = slice(16 * k, 16 * k + 16)
        x[k, cols] = 1.0
        planted.append((cols, ids))
        exp_i.append(min(ids))
        exp_v.append(16.0)
        names.append(nm)
    exp_i.append(0)  # row n - 2: all zero
    exp_v.append(0.0)
    names.append("all-zero row (every id ties at 0.0)")
    kneg = n - 1
    neg_cols = slice(16 * kneg, 16 * kneg + 16)
    neg_ids = tuple(sorted({min(42, V - 1), min(3 * Vt + 100, V - 2)}))
    x[kneg, neg_cols] = -1.0
    exp_i.append(neg_ids[0])
    exp_v.append(-4.0)
    names.append("negative-only logits")
    return {"x": x, "ids": torch.tensor(exp_i, dtype=torch.int32), "max": torch.tensor(exp_v, dtype=torch.float32),
            "planted": planted, "neg": (neg_cols, neg_ids), "names": names}


def world_tie_weight(spec: dict, v0: int, v1: int, H: int, transposed: bool = True) -> torch.Tensor:
    """The planted-tie lm_head rows [v0, v1) of `world_tie_spec`: BF16 [H, v1 - v0] (transposed) or [v1 - v0, H]."""
    w = torch.zeros(H, v1 - v0, dtype=torch.bfloat16)
    ncols, nids = spec["neg"]
    w[ncols, :] = 2.0
    for cols, ids in spec["planted"]:
        for v in ids:
            if v0 <= v < v1:
                w[cols, v - v0] = 1.0
    for v in nids:
        if v0 <= v < v1:
            w[ncols, v - v0] = 0.25
    return w if transposed else w.t().contiguous()


TREE_CASES = ("every slice equal (slice 0)", "-0.0 low slices, +0.0 high (slice 0's -0.0)",
              "+0.0 low slices, -0.0 high (slice 0's +0.0)", "-0.0 at slice 3 ties +0.0 at slice 9 over negatives",
              "equal maxima at slices a < b (slice a)", "strict maximum in the last slice (id V - 1)",
              "negative-only, equal -1e-30 at slices 12 and 30", "subnormal at the last slice over +0.0",
              "a tie at 3e38 (slices 5, 6)", "random N(0, 1)")


def world_tree_spec(world: int, tp: int, R: int, N: int, V: int, seed: int = 151) -> dict:
    """Synthetic world packs for the combine alone (plan 151, after j777): every world slice's `head.world_pack` output
    [world, 2, R, N] fp32 (values; ids s V/world + [0, V/world) as fp32 values), NaN-free, with one `TREE_CASES`
    pattern per column (column c: case c % 10) planting exact ties (the lowest slice = the lowest id wins), -0.0 vs
    +0.0 (a tie: the lower slice's bits), negative-only and subnormal maxima, a 3e38 tie and the last id V - 1. Dup
    packs (R = world) repeat each group's first row block over its tp copies, as served. Returns {"packs", "ids" [R, N]
    int32, "max" [R, N] fp32: the first maximum over the slices (torch.argmax's), "case" [R, N] int64}."""
    g = torch.Generator().manual_seed(seed + 977 * N + R)
    C, Vw = R * N, V // world
    v = torch.randn(world, C, generator=g)
    ids = (torch.arange(world).reshape(world, 1) * Vw + torch.randint(0, Vw, (world, C), generator=g)).to(torch.int64)
    case = torch.arange(C) % len(TREE_CASES)
    for c in range(C):
        k, a = int(case[c]), (c // len(TREE_CASES)) % (world // 2)
        if k == 0:
            v[:, c] = 1.5
        elif k == 1:
            v[:world // 2, c], v[world // 2:, c] = -0.0, 0.0
        elif k == 2:
            v[:world // 2, c], v[world // 2:, c] = 0.0, -0.0
        elif k == 3:
            v[:, c] = -1.0
            v[3, c], v[9, c] = -0.0, 0.0
        elif k == 4:
            v[:, c] = v[:, c].clamp(max=3.0)
            v[a, c] = v[a + world // 2, c] = 7.25
        elif k == 5:
            v[:, c] = v[:, c].clamp(max=3.0)
            v[world - 1, c], ids[world - 1, c] = 5.0, V - 1
        elif k == 6:
            v[:, c] = -2.5
            v[12 % world, c] = v[30 % world, c] = -1e-30
        elif k == 7:
            v[:, c] = 0.0
            v[world - 1, c] = 1e-45
        elif k == 8:
            v[:, c] = v[:, c].clamp(max=3.0)
            v[5 % world, c] = v[6 % world, c] = 3e38
    if R == world:  # dup: every copy of a group's rows is the same block (the combine reads each group's first)

        def dup(t):
            return t.reshape(-1, R // tp, 1, tp * N)[..., :N].expand(-1, R // tp, tp, N).reshape(-1, C).clone()

        v, ids, case = dup(v), dup(ids), dup(case.reshape(1, C)).reshape(C)
    r = torch.argmax(v, 0, keepdim=True)  # the first maximum (-0.0 == +0.0: the lower slice)
    packs = torch.stack([v, ids.to(torch.float32)], 1).reshape(world, 2, R, N)
    return {"packs": packs, "ids": torch.gather(ids, 0, r).reshape(R, N).to(torch.int32),
            "max": torch.gather(v, 0, r).reshape(R, N), "case": case.reshape(R, N)}


def _tp_local_argmax(x, w: dict, impl: str):
    """Today's greedy TP head step of lm_head_argmax impl `impl` (`program._Builder.head`, flag off): x [N, H] against
    the TP slice -> (max_v, id). "nki_wt": the kernel on lm_head_t where it fits, else the BF16 GEMM +
    argmax_local_bf16 (`_head_nki_wt`); other impls: the impl on lm_head (`_head_gathers`)."""
    from . import head as head_ops

    if impl == "nki_wt":
        if "lm_head_t" in w:
            return head_ops.lm_head_argmax_nki_wt(x, w["lm_head_t"], w["vocab_start"])
        return head_ops.argmax_local_bf16(torch.nn.functional.linear(x, w["lm_head"]), w["vocab_start"])
    return head_ops.IMPLS["lm_head_argmax"][impl](x, w["lm_head"], w["vocab_start"])


def tp_combine_host(gath: torch.Tensor, tp: int) -> tuple[torch.Tensor, torch.Tensor]:
    """gath [world, 2, N] int32 on the host (every rank's TP-slice step over its group's N rows, rank-major: the max's
    fp32 bits, its id) -> (ids [world, N] int32, max [world, N] fp32), row r = group r // tp: today's `argmax_combine`
    over the group's tp slices (the first maximum = the lowest slice = the lowest id) and the world `ids.ag` layout."""
    W, _, N = gath.shape
    vals = gath[:, 0].contiguous().view(torch.float32).reshape(W // tp, tp, N)
    ids = gath[:, 1].reshape(W // tp, tp, N)
    r = torch.argmax(vals, dim=1, keepdim=True)
    return (torch.gather(ids, 1, r)[:, 0].repeat_interleave(tp, 0),
            torch.gather(vals, 1, r)[:, 0].repeat_interleave(tp, 0))


LITE_NB = "libtorch_neuronx_lite.compile.native_backend"


def loaded_programs() -> list:
    """The cache keys of the programs (NEFFs) the lite backend holds loaded in this process, in load order: its
    `native_backend._EXECUTORS`, one Executor per cache key, which the backend never evicts. [] where the backend is
    not imported (a CPU host): it is looked up here, never imported."""
    ex = getattr(sys.modules.get(LITE_NB), "_EXECUTORS", None)
    return list(ex) if isinstance(ex, dict) else []


def release_programs(codes=(), keys=()) -> dict:
    """Release what a finished start-up check compiled and loaded, and nothing else (plan 151: j781's world self-test
    left its 13 compiled pieces loaded, ~31 MB of device memory per rank, after `del` + gc.collect()):
    - `codes`: dynamo's compiled graphs of each code object (`reset_code`: its cache entries). Their transformed code
      then dies, and with it the `__compiled_fn_*` globals dynamo installed in the code's module and the backend
      artifacts those hold. `del` + gc frees none of it: dynamo's orig_code_map holds each original code object for
      as long as one of its cache entries lives, and the entries live in that code object;
    - `keys`: the lite backend's Executor of each NEFF (`native_backend._EXECUTORS` and its execute metadata), popped
      under the backend's lock and dropped in load order outside it: the NEFF unloads with its last reference. The
      backend's cache-key / compiler-flags guard stays.
    Never a global reset (no torch._dynamo.reset()): every other code object keeps its cache entries and every other
    NEFF stays loaded. Returns the counts (codes, their cache entries, executors) and errors: a failed release leaves
    device memory, never a wrong program (the caller's verdict does not depend on it)."""
    import gc

    out = dict(codes=0, cache_entries=0, executors=0, errors=[])
    try:
        from torch._C._dynamo import eval_frame as ef
        from torch._dynamo import convert_frame

        entries = getattr(ef, "_debug_get_cache_entry_list", None)
        with getattr(convert_frame, "compile_lock", None) or contextlib.nullcontext():
            for code in codes:
                out["cache_entries"] += len(entries(code)) if entries is not None else 0
                ef.reset_code(code)
                out["codes"] += 1
    except Exception as e:  # noqa: BLE001 - recorded: device memory stays, nothing else changes
        out["errors"].append(f"dynamo: {type(e).__name__}: {str(e)[:300]}")
    gc.collect()  # the released graphs' cycles (GraphModules): nothing can call into an executor popped below
    nb = sys.modules.get(LITE_NB)
    execs, meta = getattr(nb, "_EXECUTORS", None), getattr(nb, "_EXECUTE_METADATA", None)
    if keys and isinstance(execs, dict):
        held = []
        try:
            with getattr(nb, "_EXECUTORS_LOCK", None) or contextlib.nullcontext():
                for k in keys:
                    held.append(execs.pop(k, None))
                    if isinstance(meta, dict):
                        meta.pop(k, None)
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"executors: {type(e).__name__}: {str(e)[:300]}")
        out["executors"] = sum(x is not None for x in held)
        for i in range(len(held)):  # each NEFF unloads here, in load order
            held[i] = None
    return out


def world_self_test(head_w: dict, *, world: int, tp: int, rank: int, group_rows, ag_world, compile_fn=None,
                    device=None, impl: str = "nki_wt", seed: int = 151, int_rows: bool = False, log=None) -> dict:
    """Plan 151's start-up check (Engine.lm_head_world_self_test; every rank at once: it holds the collectives).

    For each per-group row count N in `group_rows` (the heads' N: B and B x L per decode bucket), on this rank's
    device and its world / TP slices (`head_w`: "lm_head_t_world", "vocab_start_world" and the TP slice "lm_head_t" or
    "lm_head", "vocab_start"), the world head exactly as served (`head_ops.world_rows_part` + world all-gather,
    `head_ops.world_local_argmax` with lm_head_argmax impl `impl`'s variant (`head_ops.world_variant`), `world_pack`,
    world all-gather, `world_combine`) against today's TP head (the TP slice's local argmax of `impl` on the device,
    every rank's result gathered over the world, and
    today's `argmax_combine` over each group's tp slices on the host: `tp_combine_host`, exact by construction):
    every DP group's ids and full-vocab max values bit for bit, the gathered rows byte for byte (read back: the host
    compares their bytes), and the device's combine against the host's `world_combine` of the same gathered packs (a
    fault in the combine vs one upstream). Three passes per N: the real weights on seeded random rows (every 7th row
    all zero: every id ties at 0.0) against today's TP head; `world_tie_spec`'s planted exact ties (slice, TP slice,
    V-tile and LNC program edges, all-zero and negative-only rows) on a synthetic world slice against their exact
    answer (the lowest planted id, its logit); `world_tree_spec`'s synthetic packs through the combine piece alone
    (exact-equal maxima, -0.0 vs +0.0, negative-only, subnormal, the last id: the tie rule bit for bit, j777) against
    the first maximum computed on the host. Only the world slice is synthesized (39.7 MB at V/32), never a TP slice.
    Each compiled piece holds one collective (B05)
    and is read back before the next runs: a device error names its N, pass and piece. Every rank's mismatch count is
    gathered: on any mismatch every rank prints its differences and raises RuntimeError (no fallback). Past the last
    collective (pass or mismatch) the test releases what it compiled and loaded, and nothing else (`release_programs`:
    its four pieces' dynamo graphs and the NEFFs their own calls loaded; report["released"]). Returns the report.
    int_rows: the real-weight rows in {-1, 0, 1} instead of N(0, 1) (CPU emulation: exact integer logits)."""
    import gc
    import time
    import types

    from . import head as head_ops

    t0 = time.perf_counter()
    run = compile_fn or (lambda f: f)
    dev = device if device is not None else head_w["lm_head_t_world"].device
    ref_mode = impl  # today's TP head: the head impl's TP slice step (report and log: "vs TP <impl>")
    variant = head_ops.world_variant(impl)
    dp, g, t = world // tp, rank // tp, rank % tp
    Vw = head_w["lm_head_t_world"].shape[1]
    H = head_w["lm_head_t_world"].shape[0]
    tp_t = "lm_head_t" in head_w
    Vt = head_w["lm_head_t"].shape[1] if tp_t else head_w["lm_head"].shape[0]
    V = Vw * world
    assert Vt * tp == V and V <= head_ops.WORLD_ID_LIMIT, (Vt, tp, V)
    tp_rank = torch.tensor([t], dtype=torch.int64).to(dev)
    dp_rank = torch.tensor([g], dtype=torch.int64).to(dev)

    def f_rows(xg, tpr, wt, vs):  # one collective (world): the rows; the kernel consumes them (and they come back:
        # the host compares their bytes, no dtype view on the device: j777)
        xw = ag_world(head_ops.world_rows_part(xg, tp, tpr))
        v, i = head_ops.world_local_argmax(xw, wt, vs, variant)
        n_blk = dp if xg.shape[0] % tp == 0 else world
        return head_ops.world_pack(v, i, n_blk), xw

    def f_comb(pk, dpr):  # one collective (world): the packed pairs (they come back too: the host's combine check)
        allp = ag_world(pk)
        own, out, mx = head_ops.world_combine(allp, tp, dpr)
        return own, out, mx, allp

    def f_ref(xg, w4, vs4):  # one collective (world): today's TP slice step on every rank (the host combines)
        w = {"vocab_start": vs4, ("lm_head_t" if tp_t else "lm_head"): w4}
        v, i = _tp_local_argmax(xg, w, ref_mode)
        return ag_world(torch.stack([v.contiguous().view(torch.int32), i.to(torch.int32)], 0).reshape(1, 2, -1))

    def f_flags(n):  # one collective (world): every rank's mismatch count
        return ag_world(n.reshape(1, -1))

    def fresh(f, nm):  # its own code object: dynamo keeps the compiled graphs per code object (released at the end)
        q = f"lm_head_world_self_test_{nm}_{variant or 'torch'}"
        return types.FunctionType(f.__code__.replace(co_name=q, co_qualname=q), f.__globals__, q, f.__defaults__,
                                  f.__closure__)

    fns = [fresh(f, nm) for f, nm in ((f_rows, "rows"), (f_comb, "comb"), (f_ref, "ref"), (f_flags, "flags"))]
    progs = []  # the programs the pieces' own calls loaded (lite executors new in a call), in load order: released at
    # the end; a program loaded before a call (one the test shares) is never this test's

    def owned(c):
        def call(*args):
            k0 = set(loaded_programs())
            try:
                return c(*args)
            finally:
                progs.extend(k for k in loaded_programs() if k not in k0)

        return call

    c_rows, c_comb, c_ref, c_flags = (owned(run(fn)) for fn in fns)

    spec = world_tie_spec(V, world, tp, H)
    syn_w = world_tie_weight(spec, rank * Vw, (rank + 1) * Vw, H).to(dev)
    real = (head_w["lm_head_t_world"], head_w["vocab_start_world"],
            head_w["lm_head_t"] if tp_t else head_w["lm_head"], head_w["vocab_start"])
    syn = (syn_w, head_w["vocab_start_world"])
    gen = torch.Generator().manual_seed(seed)
    report = dict(variant=variant or "torch", ref_mode=ref_mode, rows={}, planted_cases=len(spec["names"]),
                  tree_cases=len(TREE_CASES), V=V, world_slice=Vw, tp_slice=Vt)
    bad_total, details = 0, []
    for N in sorted(set(int(n) for n in group_rows)):
        sliced = N % tp == 0
        M = dp * N
        x_real = (torch.randint(-1, 2, (M, H), generator=gen) if int_rows
                  else torch.randn(M, H, generator=gen)).to(torch.bfloat16)
        x_real[::7] = 0
        pick = torch.arange(M) % spec["x"].shape[0]
        x_tie, e_ids, e_max = spec["x"][pick].contiguous(), spec["ids"][pick], spec["max"][pick]
        row = {}
        for nm, x_all, wts in (("real", x_real, real), ("ties", x_tie, syn)):
            xg = x_all[g * N:(g + 1) * N].contiguous()
            x_ref = x_all if sliced else x_all.reshape(dp, N, H).repeat_interleave(tp, 0).reshape(world * N, H)
            step = "rows (world_rows_part, world all-gather, the kernel, world_pack)"
            try:  # each piece read back before the next: a device error names its N, pass and piece
                pk, xw = c_rows(xg.to(dev), tp_rank, wts[0], wts[1])
                rows_bad = int((xw.cpu().contiguous().view(torch.int16) != x_ref.contiguous().view(torch.int16)).sum())
                step = "combine (world all-gather, world_combine)"
                own, out, mx, allp = (x_.cpu() for x_ in c_comb(pk, dp_rank))
                if nm == "real":  # today's TP head on the same rows and weights
                    step = "TP reference (the TP slice step, world all-gather)"
                    out4, mxall4 = tp_combine_host(c_ref(xg.to(dev), wts[2], wts[3]).cpu(), tp)
                else:  # the planted answer: the lowest planted id and its exact logit, every group's rows
                    out4 = e_ids.reshape(dp, N).repeat_interleave(tp, 0)
                    mxall4 = e_max.reshape(dp, N).repeat_interleave(tp, 0)
            except Exception as e:
                msg = (f"[rank {rank}] lm_head world self-test (plan 151) N{N} {nm} pass, {step}: "
                       f"{type(e).__name__}: {str(e)[:600]}")
                if log is not None:
                    log(msg)
                raise RuntimeError(msg) from e
            own_h, out_h, mx_h = head_ops.world_combine(allp, tp, torch.tensor([g], dtype=torch.int64))
            mx_w = mx.repeat_interleave(tp, 0) if sliced else mx  # [world, N]: row r = group r // tp
            d = dict(rows_bytes_differ=rows_bad,
                     ids_differ=int((out != out4).sum()),
                     max_bits_differ=int((mx_w.view(torch.int32) != mxall4.view(torch.int32)).sum()),
                     own_vs_out=int((own != out[rank]).sum()),
                     combine_vs_host=int((own != own_h).sum() + (out != out_h).sum()
                                         + (mx.view(torch.int32) != mx_h.view(torch.int32)).sum()))
            nbad = sum(d.values())
            if nbad:
                diff = (out != out4) | (mx_w.view(torch.int32) != mxall4.view(torch.int32))
                at = diff.nonzero()[:6].tolist()
                ref_nm = "tp" if nm == "real" else "planted"
                d["first"] = [{"rank_row": r_, "n": n_, "world_id": int(out[r_, n_]), f"{ref_nm}_id": int(out4[r_, n_]),
                               "world_max": float(mx_w[r_, n_]), f"{ref_nm}_max": float(mxall4[r_, n_]),
                               **({"case": spec["names"][int(pick.reshape(dp, N)[r_ // tp, n_])]}
                                  if nm == "ties" else {})} for r_, n_ in at]
                details.append((N, nm, d))
            bad_total += nbad
            row[nm] = d
            if log is not None and rank == 0:
                log(f"[rank 0] lm_head world self-test (plan 151) N{N} {nm} pass: "
                    f"{'ok' if not nbad else {k: v for k, v in d.items() if k != 'first'}}")
        # the tree pass: synthetic packs (every rank its own world slice's) through the combine piece alone
        R_ = dp if sliced else world
        tr = world_tree_spec(world, tp, R_, N, V, seed)
        try:
            own, out, mx, allp = (x_.cpu() for x_ in c_comb(tr["packs"][rank:rank + 1].contiguous().to(dev), dp_rank))
        except Exception as e:
            msg = (f"[rank {rank}] lm_head world self-test (plan 151) N{N} tree pass, combine (world all-gather, "
                   f"world_combine): {type(e).__name__}: {str(e)[:600]}")
            if log is not None:
                log(msg)
            raise RuntimeError(msg) from e
        own_h, out_h, mx_h = head_ops.world_combine(allp, tp, torch.tensor([g], dtype=torch.int64))
        e_out = tr["ids"].repeat_interleave(tp, 0) if sliced else tr["ids"]  # [world, N]: row r = group r // tp
        e_own = (tr["ids"] if sliced else tr["ids"].reshape(dp, tp, N)[:, 0])[g]
        d = dict(pack_bits_differ=int((allp.view(torch.int32) != tr["packs"].view(torch.int32)).sum()),
                 ids_differ=int((out != e_out).sum()) + int((own != e_own).sum()),
                 max_bits_differ=int((mx.view(torch.int32) != tr["max"].view(torch.int32)).sum()),
                 own_vs_out=int((own != out[rank]).sum()),
                 combine_vs_host=int((own != own_h).sum() + (out != out_h).sum()
                                     + (mx.view(torch.int32) != mx_h.view(torch.int32)).sum()))
        nbad = sum(d.values())
        if nbad:
            grp_ids = out.reshape(-1, tp, N)[:, 0] if sliced else out  # [R, N], the packs' column order
            bad_c = ((mx.view(torch.int32) != tr["max"].view(torch.int32)) | (grp_ids != tr["ids"])).reshape(-1)
            d["first"] = [{"col": c_, "case": TREE_CASES[int(tr["case"].reshape(-1)[c_])],
                           "world_id": int(grp_ids.reshape(-1)[c_]), "want_id": int(tr["ids"].reshape(-1)[c_]),
                           "world_max": float(mx.reshape(-1)[c_]), "want_max": float(tr["max"].reshape(-1)[c_])}
                          for c_ in bad_c.nonzero()[:6, 0].tolist()]
            details.append((N, "tree", d))
        bad_total += nbad
        row["tree"] = d
        if log is not None and rank == 0:
            log(f"[rank 0] lm_head world self-test (plan 151) N{N} tree pass: "
                f"{'ok' if not nbad else {k: v for k, v in d.items() if k != 'first'}}")
        report["rows"][f"N{N}"] = dict(world_rows=M if sliced else world * N, form="sliced" if sliced else "dup",
                                       **row)
    flags = c_flags(torch.tensor([bad_total], dtype=torch.int32).to(dev)).cpu().reshape(-1).tolist()
    report["ranks_bad"] = [r_ for r_, n_ in enumerate(flags) if n_]
    report["ok"] = not report["ranks_bad"]
    report["s"] = round(time.perf_counter() - t0, 2)
    del syn_w, c_rows, c_comb, c_ref, c_flags
    t1 = time.perf_counter()  # every rank is past the test's last collective (the flags): release its programs
    rel = report["released"] = release_programs([fn.__code__ for fn in fns], progs)
    rel["s"] = round(time.perf_counter() - t1, 2)
    del fns
    gc.collect()
    if not report["ok"]:
        msg = (f"[rank {rank}] lm_head world self-test (plan 151) FAILED: ranks with mismatches {report['ranks_bad']}; "
               f"this rank: {details[:4] if details else 'none'}")
        if log is not None:
            log(msg)
        raise RuntimeError(msg)
    if log is not None:
        errs = f", release errors {rel['errors']}" if rel["errors"] else ""
        log(f"[rank {rank}] lm_head world self-test (plan 151) passed: variant {report['variant']} vs TP "
            f"{ref_mode}, N {sorted(int(n) for n in group_rows)}, {report['planted_cases']} planted cases, "
            f"{report['s']} s; released {rel['codes']} code objects ({rel['cache_entries']} graphs) and "
            f"{rel['executors']} NEFFs{errs}")
    return report
