"""Host/device wrapper for `qsa_decode_back_nki.py` (decode QSA post-attention merge, gate, and `o_proj`).

Controlled by `FLASHNEXT_QSA_DEC_BACK_NKI`:
  - `"0"` / `"off"` (default): disabled (baseline `qsa_sharded._merge` + `qsa.qsa_output`).
  - `"rs_fused"` / `"1"`: keeps existing `ag_kv(m) + rs_kv(pack)` collectives untouched; runs `qsa_dec_scale_pack_s2`
    before `rs` and `qsa_dec_div_gate_oproj` (direct `w["o_proj"]`, zero weight layout change) after `rs`.
  - `"rs_fused_wt"`: same with pre-transposed `o_proj_t` (falls back to direct `o_proj` if absent).
  - `"rs_gate"` / `"rs_gate_wt"`: `qsa_dec_scale_pack_s2` -> `rs` -> `qsa_dec_div_gate` -> XLA `F.linear` / `y @ o_w_t`.
  - `"ag1_fused"`: **1-collective** `qsa_dec_pack_olm_s2` -> `ag_kv(olm)` (eliminates `ag_kv(m)` completely, zero
    collective-group change) -> `qsa_dec_merge_gate_oproj_s2` (direct `w["o_proj"]`).
  - `"ag1_fused_wt"`: same with pre-transposed `o_proj_t`.
  - `"ag1_gate"` / `"ag1_gate_wt"`: `qsa_dec_pack_olm_s2` -> `ag_kv(olm)` -> `qsa_dec_merge_gate_s2` -> XLA `o_proj`.
  - `"a2a_fused"` / `"a2a_fused_wt"` / `"a2a_gate"` / `"a2a_gate_wt"`: **1-collective** `a2a_kv(olm)` (half the wire
    volume of `ag1`) -> `qsa_dec_merge_gate[_oproj]_a2a_s2` (requires `a2a` callable on the `"kv"` group).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from . import qsa as Q

PROGRAMS = 2
DEC_BACK_ENV = "FLASHNEXT_QSA_DEC_BACK_NKI"
E_PACK = Q.HEAD_DIM + 8  # 264 fp32

VALID_MODES = (
    "off",
    "rs_fused", "rs_fused_wt", "rs_gate", "rs_gate_wt",
    "ag1_fused", "ag1_fused_wt", "ag1_gate", "ag1_gate_wt",
    "a2a_fused", "a2a_fused_wt", "a2a_gate", "a2a_gate_wt",
)

ENTRIES = (
    "qsa_dec_pack_olm_s2",
    "qsa_dec_scale_pack_s2",
    "qsa_dec_div_gate",
    "qsa_dec_div_gate_scaled",
    "qsa_dec_div_gate_oproj",
    "qsa_dec_div_gate_oproj_scaled",
    "qsa_dec_div_gate_oproj_wt",
    "qsa_dec_div_gate_oproj_scaled_wt",
    "qsa_dec_merge_gate_s2",
    "qsa_dec_merge_gate_scaled_s2",
    "qsa_dec_merge_gate_a2a_s2",
    "qsa_dec_merge_gate_scaled_a2a_s2",
    "qsa_dec_merge_gate_oproj_s2",
    "qsa_dec_merge_gate_oproj_scaled_s2",
    "qsa_dec_merge_gate_oproj_wt_s2",
    "qsa_dec_merge_gate_oproj_scaled_wt_s2",
    "qsa_dec_merge_gate_oproj_a2a_s2",
    "qsa_dec_merge_gate_oproj_scaled_a2a_s2",
    "qsa_dec_merge_gate_oproj_wt_a2a_s2",
    "qsa_dec_merge_gate_oproj_scaled_wt_a2a_s2",
    "qsa_dec_oproj_nki",
    "qsa_dec_oproj_nki_wt",
)


def source_hash() -> str:
    ops = Path(__file__).resolve().parent
    return hashlib.sha256((ops / "qsa_decode_back_nki.py").read_bytes()).hexdigest()[:10]


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_back_nki as K
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    tag = source_hash()
    out = {}
    for name in ENTRIES:
        fn = getattr(K, name)
        fn.__qualname__ = f"{name}_{tag}"
        out[name] = wrap_nki(nki.jit(fn))
    # Distinct B03 __qualname__ instances (q1, q2) for coarse decode regions (block8 / block12) with 2..3 QSA backs.
    for q in (1, 2):
        for nm in ("qsa_dec_pack_olm_s2", "qsa_dec_div_gate", "qsa_dec_merge_gate_a2a_s2"):
            fn = getattr(K, nm)
            def _m2(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b):
                    return f(a, b)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m2()))
        for nm in ("qsa_dec_div_gate_scaled", "qsa_dec_merge_gate_s2", "qsa_dec_merge_gate_scaled_a2a_s2",
                   "qsa_dec_div_gate_oproj", "qsa_dec_div_gate_oproj_wt",
                   "qsa_dec_merge_gate_oproj_a2a_s2", "qsa_dec_merge_gate_oproj_wt_a2a_s2"):
            fn = getattr(K, nm)
            def _m3(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b, c):
                    return f(a, b, c)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m3()))
        for nm in ("qsa_dec_scale_pack_s2", "qsa_dec_merge_gate_scaled_s2",
                   "qsa_dec_div_gate_oproj_scaled", "qsa_dec_div_gate_oproj_scaled_wt",
                   "qsa_dec_merge_gate_oproj_s2", "qsa_dec_merge_gate_oproj_wt_s2",
                   "qsa_dec_merge_gate_oproj_scaled_a2a_s2", "qsa_dec_merge_gate_oproj_scaled_wt_a2a_s2"):
            fn = getattr(K, nm)
            def _m4(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b, c, d):
                    return f(a, b, c, d)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m4()))
        for nm in ("qsa_dec_merge_gate_oproj_scaled_s2", "qsa_dec_merge_gate_oproj_scaled_wt_s2"):
            fn = getattr(K, nm)
            def _m5(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b, c, d, e):
                    return f(a, b, c, d, e)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m5()))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def mode(requested: str | None = None) -> str:
    """Resolve effective NKI decode back mode (default `'ag1_gate'`)."""
    if not _KERNELS:
        return "off"
    raw = (os.environ.get(DEC_BACK_ENV, "ag1_gate") if requested is None else str(requested)).strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return "off"
    if raw in ("1", "true", "on", "yes", "rs"):
        return "rs_fused"
    if raw in ("ag1", "ag"):
        return "ag1_fused"
    if raw == "a2a":
        return "a2a_fused"
    if raw in VALID_MODES:
        return raw
    raise ValueError(f"{DEC_BACK_ENV}={raw!r}: expected one of {VALID_MODES}")


def can_use(o: torch.Tensor, gate: torch.Tensor, o_w: torch.Tensor, mode_str: str, *,
            kv_shards: int = 2, has_a2a: bool = False, allow_cpu: bool = False) -> bool:
    """True iff shapes, dtypes, and collective capabilities fit the selected NKI decode back mode."""
    if mode_str == "off" or not _KERNELS:
        return False
    if not allow_cpu and o.device.type == "cpu":
        return False
    if o.ndim != 3 or gate.ndim != 3 or o_w.ndim != 2:
        return False
    R, H, D = o.shape
    if D != Q.HEAD_DIM or H % kv_shards != 0:
        return False
    hl = H // kv_shards
    if tuple(gate.shape) != (R, hl, D) or gate.dtype != torch.bfloat16 or o_w.dtype != torch.bfloat16:
        return False
    if o_w.shape[1] != hl * D:
        return False
    if mode_str.startswith(("ag1_", "a2a_")) and kv_shards != 2:
        return False
    if mode_str.startswith("a2a_") and not has_a2a:
        return False
    fused_oproj = "_fused" in mode_str
    if fused_oproj:
        return 1 <= R <= 128 and o_w.shape[0] % (PROGRAMS * 128) == 0
    return R % PROGRAMS == 0 and 1 <= R // PROGRAMS <= 128


def _kinst(name: str, inst: int = 0):
    return _KERNELS[f"{name}_q{inst}"] if (inst > 0 and f"{name}_q{inst}" in _KERNELS) else _KERNELS[name]


# --------------------------------------------------------------------------------------------- primitive wrappers
def pack_olm_s2(o: torch.Tensor, stats: torch.Tensor, *, inst: int = 0) -> torch.Tensor:
    """`(o [R, 2*hl, 256], stats [2, R*2*hl])` fp32 -> `olm [2, R, hl, 264]` fp32."""
    return _kinst("qsa_dec_pack_olm_s2", inst)[PROGRAMS](o.contiguous(), stats.contiguous())


def scale_pack_s2(m_all: torch.Tensor, m: torch.Tensor, l: torch.Tensor, o: torch.Tensor, *,
                  inst: int = 0) -> torch.Tensor:
    """`(m_all [2*R, H], m [R, H], l [R, H], o [R, H, 256])` fp32 -> `pack [2*R, hl, 264]` fp32."""
    return _kinst("qsa_dec_scale_pack_s2", inst)[PROGRAMS](
        m_all.contiguous(), m.contiguous(), l.contiguous(), o.contiguous()
    )


def div_gate(r: torch.Tensor, gate: torch.Tensor, v_scale: float = 1.0, *, inst: int = 0) -> torch.Tensor:
    """`r [R, hl, 264]` fp32 + `gate [R, hl, 256]` bf16 -> `y [R, hl * 256]` bf16."""
    if v_scale != 1.0:
        vs = torch.tensor([[float(v_scale)]], dtype=torch.float32, device=r.device)
        return _kinst("qsa_dec_div_gate_scaled", inst)[PROGRAMS](r.contiguous(), gate.contiguous(), vs)
    return _kinst("qsa_dec_div_gate", inst)[PROGRAMS](r.contiguous(), gate.contiguous())


def div_gate_oproj(r: torch.Tensor, gate: torch.Tensor, o_w: torch.Tensor, *,
                   v_scale: float = 1.0, wt: bool = False, inst: int = 0) -> torch.Tensor:
    """Fused post-`rs` `div + sigmoid(gate) + o_proj` -> `[R, N_out]` bf16."""
    sc_sfx = "_scaled" if v_scale != 1.0 else ""
    wt_sfx = "_wt" if wt else ""
    key = f"qsa_dec_div_gate_oproj{sc_sfx}{wt_sfx}"
    args = [r.contiguous(), gate.contiguous(), o_w.contiguous()]
    if v_scale != 1.0:
        args.append(torch.tensor([[float(v_scale)]], dtype=torch.float32, device=r.device))
    return _kinst(key, inst)[PROGRAMS](*args)


def merge_gate_s2(olm: torch.Tensor, gate: torch.Tensor, kv_shard: torch.Tensor | None = None, *,
                  v_scale: float = 1.0, a2a: bool = False, inst: int = 0) -> torch.Tensor:
    """Fused 1-collective 2-shard LSE merge + `sigmoid(gate)` -> `[R, hl * 256]` bf16."""
    sc_sfx = "_scaled" if v_scale != 1.0 else ""
    a2a_sfx = "_a2a" if a2a else ""
    key = f"qsa_dec_merge_gate{sc_sfx}{a2a_sfx}_s2"
    args = [olm.contiguous(), gate.contiguous()]
    if not a2a:
        assert kv_shard is not None
        args.append(kv_shard.reshape(1, 1).to(torch.int32).contiguous())
    if v_scale != 1.0:
        args.append(torch.tensor([[float(v_scale)]], dtype=torch.float32, device=olm.device))
    return _kinst(key, inst)[PROGRAMS](*args)


def merge_gate_oproj_s2(olm: torch.Tensor, gate: torch.Tensor, o_w: torch.Tensor,
                        kv_shard: torch.Tensor | None = None, *,
                        v_scale: float = 1.0, wt: bool = False, a2a: bool = False, inst: int = 0) -> torch.Tensor:
    """Fused 1-collective 2-shard LSE merge + `sigmoid(gate)` + `o_proj` -> `[R, N_out]` bf16."""
    sc_sfx = "_scaled" if v_scale != 1.0 else ""
    wt_sfx = "_wt" if wt else ""
    a2a_sfx = "_a2a" if a2a else ""
    key = f"qsa_dec_merge_gate_oproj{sc_sfx}{wt_sfx}{a2a_sfx}_s2"
    args = [olm.contiguous(), gate.contiguous(), o_w.contiguous()]
    if not a2a:
        assert kv_shard is not None
        args.append(kv_shard.reshape(1, 1).to(torch.int32).contiguous())
    if v_scale != 1.0:
        args.append(torch.tensor([[float(v_scale)]], dtype=torch.float32, device=olm.device))
    return _kinst(key, inst)[PROGRAMS](*args)


def oproj_nki(y: torch.Tensor, o_w: torch.Tensor, *, wt: bool = False) -> torch.Tensor:
    """Standalone LNC2 NKI `o_proj` (`[R, K] @ [N, K]^T` or `[R, K] @ [K, N]`) -> `[R, N]` bf16."""
    key = "qsa_dec_oproj_nki_wt" if wt else "qsa_dec_oproj_nki"
    return _KERNELS[key][PROGRAMS](y.contiguous(), o_w.contiguous())


# --------------------------------------------------------------------------------------------- high-level back dispatch
def merge_gate_output(m: torch.Tensor, l: torch.Tensor, o: torch.Tensor, gate: torch.Tensor,
                      o_w: torch.Tensor, kv_shard: torch.Tensor, *, ag, rs, a2a=None,
                      stats: torch.Tensor | None = None, v_scale: float = 1.0,
                      o_w_t: torch.Tensor | None = None, kv_shards: int = 2,
                      mode_str: str | None = None, inst: int = 0) -> torch.Tensor:
    """Drop-in fused replacement for `qsa_sharded._merge(m, l, o, ag, rs) -> * vs -> bf16 -> Q.qsa_output(attn, gate, o_w)`.
    Returns `[R, N_out]` bf16 (TP partial sum)."""
    eff = mode(mode_str)
    R, H, D = o.shape
    hl = H // kv_shards
    use_wt = eff.endswith("_wt") and o_w_t is not None
    wm = o_w_t if use_wt else o_w

    if eff.startswith("rs_"):
        m_all = ag(m)
        if kv_shards == 2:
            pack = scale_pack_s2(m_all.view(2 * R, H), m, l, o, inst=inst)
        else:
            M = m_all.view(kv_shards, R, H).amax(dim=0)
            sc = torch.exp(m - M)
            pack = torch.cat([o * sc[..., None], (l * sc)[..., None], torch.zeros_like(o[..., :7])], dim=-1)
            pack = pack.view(R, kv_shards, hl, E_PACK).permute(1, 0, 2, 3).contiguous().view(kv_shards * R, hl, E_PACK)
        r = rs(pack).view(R, hl, E_PACK)
        if "_fused" in eff:
            return div_gate_oproj(r, gate, wm, v_scale=v_scale, wt=use_wt, inst=inst)
        y = div_gate(r, gate, v_scale=v_scale, inst=inst)
        return torch.matmul(y, o_w_t) if use_wt else F.linear(y, o_w)

    assert kv_shards == 2, f"1-collective decode back mode {eff!r} requires kv_shards == 2, got {kv_shards}"
    st = stats if stats is not None else torch.stack([m.reshape(R * H), l.reshape(R * H)], dim=0)
    olm_local = pack_olm_s2(o, st, inst=inst)
    if eff.startswith("a2a_"):
        assert a2a is not None, f"mode {eff!r} requires a2a collective"
        olm = a2a(olm_local).view(2, R, hl, E_PACK)
        is_a2a = True
    else:
        olm = ag(olm_local).view(4, R, hl, E_PACK)
        is_a2a = False

    if "_fused" in eff:
        return merge_gate_oproj_s2(olm, gate, wm, None if is_a2a else kv_shard,
                                   v_scale=v_scale, wt=use_wt, a2a=is_a2a, inst=inst)
    y = merge_gate_s2(olm, gate, None if is_a2a else kv_shard, v_scale=v_scale, a2a=is_a2a, inst=inst)
    return torch.matmul(y, o_w_t) if use_wt else F.linear(y, o_w)


# --------------------------------------------------------------------------------------------- self-test
def _ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate, o_w, shard: int, v_scale: float = 1.0):
    """Exact CPU reference matching `qsa_sharded._merge` + `v_scale` + `to(bf16)` + `Q.qsa_output` for `kv_shards = 2`."""
    R, H, D = o0.shape
    hl = H // 2
    s_sl = slice(shard * hl, (shard + 1) * hl)
    m_all = torch.stack([m0, m1], dim=0)
    M = m_all.amax(dim=0)
    sc0 = torch.exp(m0 - M)
    sc1 = torch.exp(m1 - M)
    num = o0[:, s_sl] * sc0[:, s_sl, None] + o1[:, s_sl] * sc1[:, s_sl, None]
    den = (l0[:, s_sl] * sc0[:, s_sl] + l1[:, s_sl] * sc1[:, s_sl]).clamp_min(1e-30)
    out = num / den[..., None]
    if v_scale != 1.0:
        out = out * v_scale
    attn = out.to(torch.bfloat16)
    y = (attn.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    return y.flatten(-2), F.linear(y.flatten(-2), o_w)


def _ref_merge_gate_output_fp64(m0, l0, o0, m1, l1, o1, gate, o_w, shard: int, v_scale: float = 1.0):
    """Exact FP64 golden reference (zero intermediate BF16 rounding) for numerical attribution."""
    R, H, D = o0.shape
    hl = H // 2
    s_sl = slice(shard * hl, (shard + 1) * hl)
    m0d, l0d, o0d = m0.double(), l0.double(), o0.double()
    m1d, l1d, o1d = m1.double(), l1.double(), o1.double()
    M = torch.maximum(m0d, m1d)
    sc0 = torch.exp(m0d - M)
    sc1 = torch.exp(m1d - M)
    num = o0d[:, s_sl] * sc0[:, s_sl, None] + o1d[:, s_sl] * sc1[:, s_sl, None]
    den = (l0d[:, s_sl] * sc0[:, s_sl] + l1d[:, s_sl] * sc1[:, s_sl]).clamp_min(1e-30)
    attn = num / den[..., None]
    if v_scale != 1.0:
        attn = attn * float(v_scale)
    y = (attn * torch.sigmoid(gate.double())).flatten(-2)
    return y, F.linear(y, o_w.double())


def make_test_partials(rows: int, hl: int, hidden: int = 2560, seed: int = 1234):
    """Build realistic + adversarial 2-shard partials (`m0, l0, o0, m1, l1, o1, gate, o_w`), including:
      - normal mixed-scale rows (`|m0 - m1| ~ 0..15`),
      - row 1: shard 0 empty (`m0 = -1e29, l0 = 0, o0 = 0`), shard 1 active,
      - row 2: shard 1 empty (`m1 = -1e29, l1 = 0, o1 = 0`), shard 0 active,
      - row 3: BOTH shards empty (`m0 = m1 = -1e29, l0 = l1 = 0, o0 = o1 = 0`) -> exact 0, zero NaN/Inf,
      - row 4: extreme positive/negative logits (`m ~ +/- 40`) & large gate (`+/- 18`)."""
    g = torch.Generator().manual_seed(seed)
    H = 2 * hl
    D = Q.HEAD_DIM
    m0 = torch.randn(rows, H, generator=g) * 6.0
    m1 = torch.randn(rows, H, generator=g) * 6.0
    l0 = torch.rand(rows, H, generator=g) * 15.0 + 0.1
    l1 = torch.rand(rows, H, generator=g) * 15.0 + 0.1
    o0 = torch.randn(rows, H, D, generator=g) * l0[..., None] * 0.4
    o1 = torch.randn(rows, H, D, generator=g) * l1[..., None] * 0.4
    gate = (torch.randn(rows, hl, D, generator=g) * 2.0).to(torch.bfloat16)
    o_w = (torch.randn(hidden, hl * D, generator=g) * (1.0 / (hl * D) ** 0.5)).to(torch.bfloat16)

    if rows >= 4:
        # Row 1: shard 0 empty
        m0[1] = -1.0e29
        l0[1] = 0.0
        o0[1] = 0.0
        # Row 2: shard 1 empty
        m1[2] = -1.0e29
        l1[2] = 0.0
        o1[2] = 0.0
        # Row 3: BOTH shards empty (padded / masked row)
        m0[3] = -1.0e29
        l0[3] = 0.0
        o0[3] = 0.0
        m1[3] = -1.0e29
        l1[3] = 0.0
        o1[3] = 0.0
    if rows >= 5:
        m0[4, ::2] = 42.0
        m1[4, ::2] = -38.0
        m0[4, 1::2] = -40.0
        m1[4, 1::2] = 35.0
        gate[4, :, :128] = 18.0
        gate[4, :, 128:] = -18.0
    return m0, l0, o0, m1, l1, o1, gate, o_w


def back_self_test(device, rows: int = 64, hl: int = 6, hidden: int = 2560, v_scale: float = 1.0,
                   shards: tuple[int, ...] = (0, 1), compile_fn=None, log=print,
                   fast_mode: str | None = None) -> dict:
    """Device/simulator parity check of decode back NKI kernels vs exact reference `_merge + qsa_output`.
    When `fast_mode` is set (e.g. startup S1), compiles and verifies only the active mode's kernels."""
    cf = compile_fn or (lambda f: f)
    m0, l0, o0, m1, l1, o1, gate, o_w = make_test_partials(rows, hl, hidden, seed=9100 + rows + hl)
    o_w_t = o_w.t().contiguous()
    H = 2 * hl
    st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
    st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)

    def rel(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))

    fm = mode(fast_mode) if fast_mode is not None else None
    need_pack = fm is None or fm.startswith(("ag1_", "a2a_"))
    need_spack = fm is None or fm.startswith("rs_")

    # Build shard 0 and shard 1 packed olm & scale_pack via the NKI kernels themselves
    olm0 = olm1 = olm_all_d = None
    if need_pack:
        fn_pack = cf(lambda o_, st_: pack_olm_s2(o_, st_))
        olm0 = fn_pack(o0.to(device), st0.to(device)).cpu()
        olm1 = fn_pack(o1.to(device), st1.to(device)).cpu()
        olm_all_d = torch.cat([olm0, olm1], dim=0).to(device)  # [4, R, hl, 264]: exact ag_kv(olm) output!

    rs_sum = None
    if need_spack:
        fn_spack = cf(lambda ma_, m_, l_, o_: scale_pack_s2(ma_, m_, l_, o_))
        m_all = torch.cat([m0, m1], dim=0)
        pk0 = fn_spack(m_all.to(device), m0.to(device), l0.to(device), o0.to(device)).cpu()
        pk1 = fn_spack(m_all.to(device), m1.to(device), l1.to(device), o1.to(device)).cpu()
        rs_sum = pk0 + pk1  # [2*R, hl, 264]: slice [s*R:(s+1)*R] is exact rs_kv(pack) output for shard s!

    gate_d = gate.to(device)
    ow_d = o_w.to(device)
    owt_d = o_w_t.to(device)

    run_gate_only = (rows % PROGRAMS == 0)
    if fm is None:
        fn_dg = cf(lambda r_, g_: div_gate(r_, g_, v_scale=v_scale)) if run_gate_only else None
        fn_dgo = cf(lambda r_, g_, w_: div_gate_oproj(r_, g_, w_, v_scale=v_scale, wt=False))
        fn_dgot = cf(lambda r_, g_, wt_: div_gate_oproj(r_, g_, wt_, v_scale=v_scale, wt=True))
        fn_mg = cf(lambda oa_, g_, s_: merge_gate_s2(oa_, g_, s_, v_scale=v_scale, a2a=False)) if run_gate_only else None
        fn_mgo = cf(lambda oa_, g_, w_, s_: merge_gate_oproj_s2(oa_, g_, w_, s_, v_scale=v_scale, wt=False, a2a=False))
        fn_mgot = cf(lambda oa_, g_, wt_, s_: merge_gate_oproj_s2(oa_, g_, wt_, s_, v_scale=v_scale, wt=True, a2a=False))
        fn_mga = cf(lambda om_, g_: merge_gate_s2(om_, g_, None, v_scale=v_scale, a2a=True)) if run_gate_only else None
        fn_mgoa = cf(lambda om_, g_, w_: merge_gate_oproj_s2(om_, g_, w_, None, v_scale=v_scale, wt=False, a2a=True))
        fn_mgota = cf(lambda om_, g_, wt_: merge_gate_oproj_s2(om_, g_, wt_, None, v_scale=v_scale, wt=True, a2a=True))
        fn_op = cf(lambda y_, w_: oproj_nki(y_, w_, wt=False))
        fn_opt = cf(lambda y_, wt_: oproj_nki(y_, wt_, wt=True))
    else:
        fn_dg = cf(lambda r_, g_: div_gate(r_, g_, v_scale=v_scale)) if (run_gate_only and fm in ("rs_gate", "rs_gate_wt")) else None
        fn_dgo = cf(lambda r_, g_, w_: div_gate_oproj(r_, g_, w_, v_scale=v_scale, wt=False)) if fm == "rs_fused" else None
        fn_dgot = cf(lambda r_, g_, wt_: div_gate_oproj(r_, g_, wt_, v_scale=v_scale, wt=True)) if fm == "rs_fused_wt" else None
        fn_mg = cf(lambda oa_, g_, s_: merge_gate_s2(oa_, g_, s_, v_scale=v_scale, a2a=False)) if (run_gate_only and fm in ("ag1_gate", "ag1_gate_wt")) else None
        fn_mgo = cf(lambda oa_, g_, w_, s_: merge_gate_oproj_s2(oa_, g_, w_, s_, v_scale=v_scale, wt=False, a2a=False)) if fm == "ag1_fused" else None
        fn_mgot = cf(lambda oa_, g_, wt_, s_: merge_gate_oproj_s2(oa_, g_, wt_, s_, v_scale=v_scale, wt=True, a2a=False)) if fm == "ag1_fused_wt" else None
        fn_mga = cf(lambda om_, g_: merge_gate_s2(om_, g_, None, v_scale=v_scale, a2a=True)) if (run_gate_only and fm in ("a2a_gate", "a2a_gate_wt")) else None
        fn_mgoa = cf(lambda om_, g_, w_: merge_gate_oproj_s2(om_, g_, w_, None, v_scale=v_scale, wt=False, a2a=True)) if fm == "a2a_fused" else None
        fn_mgota = cf(lambda om_, g_, wt_: merge_gate_oproj_s2(om_, g_, wt_, None, v_scale=v_scale, wt=True, a2a=True)) if fm == "a2a_fused_wt" else None
        fn_op = fn_opt = None

    stats_out = {"rows": rows, "hl": hl, "hidden": hidden, "v_scale": v_scale, "ok": True, "shards": {}}
    for s in shards:
        y_ref, out_ref = _ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate, o_w, s, v_scale=v_scale)
        y_f64, out_f64 = _ref_merge_gate_output_fp64(m0, l0, o0, m1, l1, o1, gate, o_w, s, v_scale=v_scale)
        r_d = rs_sum[s * rows:(s + 1) * rows].contiguous().to(device) if rs_sum is not None else None
        sh_d = torch.tensor([s], dtype=torch.int64, device=device)
        olm_mine_d = torch.stack([olm0[s], olm1[s]], dim=0).contiguous().to(device) if olm0 is not None else None

        got = {}
        if fn_dgo is not None:
            got["div_gate_oproj"] = (fn_dgo(r_d, gate_d, ow_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_dgot is not None:
            got["div_gate_oproj_wt"] = (fn_dgot(r_d, gate_d, owt_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_mgo is not None:
            got["merge_gate_oproj_ag1"] = (fn_mgo(olm_all_d, gate_d, ow_d, sh_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_mgot is not None:
            got["merge_gate_oproj_wt_ag1"] = (fn_mgot(olm_all_d, gate_d, owt_d, sh_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_mgoa is not None:
            got["merge_gate_oproj_a2a"] = (fn_mgoa(olm_mine_d, gate_d, ow_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_mgota is not None:
            got["merge_gate_oproj_wt_a2a"] = (fn_mgota(olm_mine_d, gate_d, owt_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_op is not None:
            got["oproj_nki"] = (fn_op(y_ref.to(device), ow_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_opt is not None:
            got["oproj_nki_wt"] = (fn_opt(y_ref.to(device), owt_d).cpu(), out_ref, out_f64, 5e-3)
        if fn_dg is not None:
            got["div_gate"] = (fn_dg(r_d, gate_d).cpu(), y_ref, y_f64, 5e-3)
        if fn_mg is not None:
            got["merge_gate_ag1"] = (fn_mg(olm_all_d, gate_d, sh_d).cpu(), y_ref, y_f64, 5e-3)
        if fn_mga is not None:
            got["merge_gate_a2a"] = (fn_mga(olm_mine_d, gate_d).cpu(), y_ref, y_f64, 5e-3)
        s_res = {
            "_cpu_bf16_vs_fp64": {
                "y_rel": round(rel(y_ref, y_f64), 6),
                "out_rel": round(rel(out_ref, out_f64), 6),
            },
        }
        for name, (val, ref, ref64, tol) in got.items():
            finite = bool(torch.isfinite(val).all())
            empty_ok = True if rows < 4 else (float(val[3].abs().max()) == 0.0)
            err = rel(val, ref)
            err64 = rel(val, ref64)
            s_res[name] = {"rel": round(err, 6), "rel_fp64": round(err64, 6), "finite": finite,
                           "empty_zero": empty_ok}
            if not (finite and empty_ok and err <= tol):
                stats_out["ok"] = False
                raise RuntimeError(
                    f"qsa_decode_back self-test FAILED ({name}, shard={s}, R={rows}, hl={hl}, vs={v_scale}): "
                    f"rel={err:.3e}, rel_fp64={err64:.3e}, finite={finite}, empty_zero={empty_ok}"
                )
        stats_out["shards"][f"s{s}"] = s_res
    s0 = stats_out["shards"][f"s{shards[0]}"]
    ref_info = s0["_cpu_bf16_vs_fp64"]
    log(f"qsa_decode_back self-test PASSED (R={rows}, hl={hl}, vs={v_scale}, "
        f"cpu_bf16_vs_fp64=[y:{ref_info['y_rel']:.2e}, out:{ref_info['out_rel']:.2e}]): "
        + ", ".join(f"{k}={v['rel']:.2e}(f64:{v['rel_fp64']:.2e})" for k, v in s0.items() if not k.startswith("_")))
    return stats_out
