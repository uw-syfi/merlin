"""Host/device wrapper for `lm_head_nki.py` (fused LNC2 streaming BF16 `lm_head_argmax` and `lm_head_local_topk`).

Controlled by `FLASHNEXT_LM_HEAD_NKI` (default `"off"` — opt-in until silicon A/B selects the winning schedule):
  - `"0"` / `"off"` (default): disabled (baseline `head.py` / `sampling.py` paths unchanged).
  - `"wt_v2048"` / `"1"` / `"wt"`: pre-transposed `w_t [H, V_l]` BF16, `V_TILE=2048`, 8-deep static (`dge_mode=none`).
  - `"wt_v2048_hw"`: `w_t [H, V_l]` BF16, `V_TILE=2048`, 8-deep dual-queue HWDGE (`sync`/`scalar`).
  - `"wt_v2048_mix"`: `w_t [H, V_l]` BF16, `V_TILE=2048`, 8-deep 3-queue (`none`/`sync`/`scalar`).
  - `"wt_v1024"`: `w_t [H, V_l]` BF16, `V_TILE=1024`, 8-deep static (`dge_mode=none`), 2x2 PSUM banks.
  - `"wt_v512"`: `w_t [H, V_l]` BF16, `V_TILE=512`, 8-deep static (`dge_mode=none`), 2x1 PSUM banks.
  - `"direct"`: direct `w [V_l, H]` BF16 (zero weight layout change), 4-deep static + in-SBUF PE transpose.

Strict contract (`CONTRACT-agentx.md:109-113`): `lm_head` weights are ALWAYS pure BF16 (zero FP8 quantization).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

LM_HEAD_NKI_ENV = "FLASHNEXT_LM_HEAD_NKI"
PMAX = 128
TOPK_V_TILE = 2048
MAX_LOCAL_TOPK = 64

VALID_MODES = (
    "off",
    "wt_v2048",
    "wt_v2048_hw",
    "wt_v2048_mix",
    "wt_v1024",
    "wt_v512",
    "direct",
)

ARGMAX_ENTRIES = {
    "wt_v2048": "lm_head_argmax_wt_v2048",
    "wt_v2048_hw": "lm_head_argmax_wt_v2048_hw",
    "wt_v2048_mix": "lm_head_argmax_wt_v2048_mix",
    "wt_v1024": "lm_head_argmax_wt_v1024",
    "wt_v512": "lm_head_argmax_wt_v512",
    "direct": "lm_head_argmax_direct",
}

ENTRIES = (
    "lm_head_argmax_wt_v2048",
    "lm_head_argmax_wt_v2048_hw",
    "lm_head_argmax_wt_v2048_mix",
    "lm_head_argmax_wt_v1024",
    "lm_head_argmax_wt_v512",
    "lm_head_argmax_direct",
    "lm_head_local_topk_wt_k24",
    "lm_head_local_topk_wt_k32",
    "lm_head_local_topk_wt_k64",
    "lm_head_local_topk_wt_k64_mix",
)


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


def mode(requested: str | None = None) -> str:
    """Resolve effective NKI LM head mode (default `'wt_v2048_hw'`)."""
    if not _KERNELS:
        return "off"
    raw = (os.environ.get(LM_HEAD_NKI_ENV, "wt_v2048_hw") if requested is None else str(requested)).strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return "off"
    if raw in ("1", "true", "on", "yes", "wt", "v2048"):
        return "wt_v2048"
    if raw in VALID_MODES:
        return raw
    raise ValueError(f"{LM_HEAD_NKI_ENV}={raw!r}: expected one of {VALID_MODES}")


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


def local_topk_entry(k: int, mode_str: str = "wt_v2048") -> str:
    kp = k_pad_for(k)
    if kp == 64 and mode_str == "wt_v2048_mix":
        return "lm_head_local_topk_wt_k64_mix"
    return f"lm_head_local_topk_wt_k{kp}"


def can_use_argmax(x: torch.Tensor, w: torch.Tensor, mode_str: str, *,
                   w_is_transposed: bool | None = None, allow_cpu: bool = False,
                   nprog: int | None = None) -> bool:
    """True iff shapes, BF16 dtypes, and LNC geometry fit `lm_head_argmax_nki`."""
    if mode_str == "off" or not _KERNELS or mode_str not in ARGMAX_ENTRIES:
        return False
    if not allow_cpu and x.device.type == "cpu":
        return False
    if x.ndim != 2 or w.ndim != 2 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return False
    N, H = x.shape
    if N < 1 or H < PMAX or H % PMAX != 0:
        return False
    wt = (mode_str != "direct") if w_is_transposed is None else bool(w_is_transposed)
    if wt:
        if w.shape[0] != H:
            return False
        V_l = w.shape[1]
    else:
        if w.shape[1] != H:
            return False
        V_l = w.shape[0]
    p = lnc(nprog)
    if V_l % p != 0:
        return False
    V_p = V_l // p
    return V_p >= 2 and V_p % 2 == 0


def can_use_local_topk(x: torch.Tensor, w_t: torch.Tensor, k: int, mode_str: str, *,
                       allow_cpu: bool = False, nprog: int | None = None) -> bool:
    """True iff shapes, BF16 dtypes, and `k <= 64` fit `lm_head_local_topk_nki` (requires `w_t [H, V_l]`)."""
    if mode_str in ("off", "direct") or not _KERNELS or mode_str not in VALID_MODES:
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


def lm_head_argmax_nki(x: torch.Tensor, w: torch.Tensor, vocab_start: torch.Tensor, *,
                       variant: str = "wt_v2048", w_is_transposed: bool | None = None,
                       nprog: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LNC2 BF16 `lm_head + local argmax` -> `(max_val [N] fp32, global_idx [N] int32)`.

    Exact lowest-ID tie-breaking across columns, V-tiles, and LNC2 cores (matches `torch.max` / `argmax_combine`).
    Handles arbitrary `N >= 1` (chunks `> 128` rows and pads odd chunks by 1 row internally).
    """
    if variant not in ARGMAX_ENTRIES:
        raise ValueError(f"unknown lm_head_argmax_nki variant {variant!r}; expected {tuple(ARGMAX_ENTRIES)}")
    wt = (variant != "direct") if w_is_transposed is None else bool(w_is_transposed)
    if wt and w.shape[0] != x.shape[1]:
        raise ValueError(f"variant={variant!r} expects w_t [H, V_l] with H={x.shape[1]}, got {tuple(w.shape)}")
    if not wt and w.shape[1] != x.shape[1]:
        raise ValueError(f"variant={variant!r} expects w [V_l, H] with H={x.shape[1]}, got {tuple(w.shape)}")

    entry = ARGMAX_ENTRIES[variant]
    p = lnc(nprog)
    vs_2d = vocab_start.to(torch.int32).reshape(1, 1).contiguous()
    w_c = w.contiguous()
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
                           variant: str = "wt_v2048", nprog: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LNC2 BF16 `lm_head + local top-k` -> `(values [N, k] fp32, global_ids [N, k] int32)`.

    Stage 1 runs in NKI (streams `w_t [H, V_l]` once, extracts per-tile top-`K_PAD` via `max8` + `nc_match_replace8`,
    zero `nc_n_gather`, zero `[N, V_l]` HBM logits); stage 2 selects exact top-`k` from the compact candidate tensor.
    """
    entry = local_topk_entry(k, variant)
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
                      k: int = 20, vocab_start: int = 62080, variants: tuple[str, ...] | None = None,
                      nprog: int | None = None) -> dict:
    """Verify exact FP32-golden parity (`max_val` rel err < 1e-4, 100% argmax incl. ties, exact local_topk)
    across all variants. `run_fn(fn, *args)` can wrap `rt.compile` on Trainium2 or call directly on CPU/sim."""
    if run_fn is None:
        run_fn = lambda fn, *a: fn(*a)
    if variants is None:
        variants = ("wt_v2048", "wt_v2048_hw", "wt_v2048_mix", "wt_v1024", "wt_v512", "direct")
    to_dev = (lambda t: t.to(device)) if device is not None else (lambda t: t)

    g = torch.Generator().manual_seed(42)
    x = (torch.randn(N, H, generator=g) * 0.3).to(torch.bfloat16)
    w = (torch.randn(V_l, H, generator=g) * 0.1).to(torch.bfloat16)
    w_t = prepare_weight_t(w)
    vs = torch.tensor([vocab_start], dtype=torch.int32)

    ref_v, ref_i = _golden_argmax(x, w, vocab_start)
    xt, wt_d, w_d, vs_d = to_dev(x), to_dev(w_t), to_dev(w), to_dev(vs)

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
    xtd, wttd, wtd = to_dev(x_tie), to_dev(w_tie_t), to_dev(w_tie)

    report = {"argmax": {}, "ties": {}, "local_topk": {}}
    for var in variants:
        weight_arg = w_d if var == "direct" else wt_d
        weight_tie = wtd if var == "direct" else wttd

        def _call(xa, wa, vsa, _var=var):
            return lm_head_argmax_nki(xa, wa, vsa, variant=_var, nprog=nprog)

        _call.__qualname__ = f"lm_head_self_test_argmax_{var}"
        got_v, got_i = run_fn(_call, xt, weight_arg, vs_d)
        gv, gi = got_v.cpu().float(), got_i.cpu().to(torch.int32)
        rel = float((gv - ref_v).norm() / ref_v.norm().clamp_min(1e-12))
        max_abs = float((gv - ref_v).abs().max())
        agree = float((gi == ref_i).float().mean())
        ok = (rel < 1e-4) and (agree == 1.0)
        report["argmax"][var] = {"rel_err": rel, "max_abs": max_abs, "argmax_agree": agree, "ok": ok}

        got_tv, got_ti = run_fn(_call, xtd, weight_tie, vs_d)
        gtv, gti = got_tv.cpu().float(), got_ti.cpu().to(torch.int32)
        rel_t = float((gtv - ref_tv).norm() / ref_tv.norm().clamp_min(1e-12))
        exact_ties = bool(torch.equal(gti[:6], ref_ti[:6]))
        report["ties"][var] = {"rel_err": rel_t, "exact_ties": exact_ties,
                               "got": gti[:6].tolist(), "ref": ref_ti[:6].tolist(),
                               "ok": (rel_t < 1e-4) and exact_ties}

    # Local top-k parity (covers requested `k`, `k=64`, and `wt_v2048_mix`)
    topk_cases = []
    for kk, tvar in ((k, "wt_v2048"), (64, "wt_v2048"), (64, "wt_v2048_mix")):
        if (kk, tvar) not in topk_cases and can_use_local_topk(x, w_t, kk, tvar, allow_cpu=True, nprog=nprog):
            topk_cases.append((kk, tvar))
    if topk_cases:
        ref_logits = torch.matmul(x.float(), w.float().t())
    for kk, tvar in topk_cases:
        ref_kv, ref_ki_loc = torch.topk(ref_logits, kk, dim=-1, sorted=True)
        ref_ki = ref_ki_loc.to(torch.int32) + int(vocab_start)

        def _call_k(xa, wa, vsa, _k=kk, _tv=tvar):
            return lm_head_local_topk_nki(xa, wa, _k, vsa, variant=_tv, nprog=nprog)

        _call_k.__qualname__ = f"lm_head_self_test_topk_k{kk}_{tvar}"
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
        report["local_topk"][f"k{kk}_{tvar}"] = {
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
