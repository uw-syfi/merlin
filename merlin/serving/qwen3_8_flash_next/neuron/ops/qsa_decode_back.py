"""Host / device wrapper of `qsa_decode_back_nki.py`: the decode QSA back's fused cross-shard LSE merge + sigmoid(gate)
of impl qsa_decode_back (`IMPLS`, kv_shards 2; `qsa_sharded.decode_back` with qsa_decode_attn "nki_fast"):
  - "off": `qsa_sharded._merge` (`ag_kv(m)` + `rs_kv(pack)`) + `qsa.qsa_output`.
  - "ag1_gate" (the 200M decode pools): ONE collective, `qsa_dec_pack_olm_s2` -> `ag_kv(olm)` (no `ag_kv(m)`) ->
    `qsa_dec_merge_gate_s2` -> XLA `o_proj`.
  - "a2a_gate_wt" (the served pool): ONE `a2a_kv(olm)` (half the wire volume of `ag1`) -> `qsa_dec_merge_gate_a2a_s2`
    -> `y @ o_proj_t` (weights.py stores the pre-transposed `o_proj_t` for "_wt", 0 extra HBM).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from . import qsa as Q

PROGRAMS = 2
E_PACK = Q.HEAD_DIM + 8  # 264 fp32

IMPLS = ("off", "ag1_gate", "a2a_gate_wt")

ENTRIES = (
    "qsa_dec_pack_olm_s2",
    "qsa_dec_merge_gate_s2",
    "qsa_dec_merge_gate_scaled_s2",
    "qsa_dec_merge_gate_a2a_s2",
    "qsa_dec_merge_gate_scaled_a2a_s2",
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
        for nm in ("qsa_dec_pack_olm_s2", "qsa_dec_merge_gate_a2a_s2"):
            fn = getattr(K, nm)
            def _m2(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b):
                    return f(a, b)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m2()))
        for nm in ("qsa_dec_merge_gate_s2", "qsa_dec_merge_gate_scaled_a2a_s2"):
            fn = getattr(K, nm)
            def _m3(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b, c):
                    return f(a, b, c)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m3()))
        for nm in ("qsa_dec_merge_gate_scaled_s2",):
            fn = getattr(K, nm)
            def _m4(f=fn, tn=f"{nm}_q{q}_{tag}"):
                def _k(a, b, c, d):
                    return f(a, b, c, d)
                _k.__name__ = _k.__qualname__ = tn
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m4()))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def mode(impl: str = "off") -> str:
    """The decode back that impl qsa_decode_back `impl` (`IMPLS`) runs: "off" on a host without the kernels."""
    if impl not in IMPLS:
        raise ValueError(f"qsa_decode_back {impl!r}: expected one of {IMPLS}")
    return impl if _KERNELS else "off"


def can_use(o: torch.Tensor, gate: torch.Tensor, o_w: torch.Tensor | None, mode_str: str, *,
            kv_shards: int = 2, has_a2a: bool = False, allow_cpu: bool = False,
            o_w_t: torch.Tensor | None = None) -> bool:
    """True iff shapes, dtypes, and collective capabilities fit the decode back `mode_str` (kv_shards 2).
    Supports HBM-neutral pre-transposed `o_w_t` when `o_w` is `None` (popped at load on decode)."""
    if mode_str == "off" or not _KERNELS or kv_shards != 2:
        return False
    if not allow_cpu and o.device.type == "cpu":
        return False
    if o.ndim != 3 or gate.ndim != 3:
        return False
    use_wt = mode_str.endswith("_wt") and o_w_t is not None
    w_eff = o_w_t if use_wt else o_w
    if w_eff is None or w_eff.ndim != 2 or w_eff.dtype != torch.bfloat16:
        return False
    R, H, D = o.shape
    if D != Q.HEAD_DIM or H % kv_shards != 0:
        return False
    hl = H // kv_shards
    if tuple(gate.shape) != (R, hl, D) or gate.dtype != torch.bfloat16:
        return False
    if (w_eff.shape[0] if use_wt else w_eff.shape[1]) != hl * D:
        return False
    if mode_str.startswith("a2a_") and not has_a2a:
        return False
    return R % PROGRAMS == 0 and 1 <= R // PROGRAMS <= 128


def _kinst(name: str, inst: int = 0):
    return _KERNELS[f"{name}_q{inst}"] if (inst > 0 and f"{name}_q{inst}" in _KERNELS) else _KERNELS[name]


# --------------------------------------------------------------------------------------------- primitive wrappers
def pack_olm_s2(o: torch.Tensor, stats: torch.Tensor, *, inst: int = 0) -> torch.Tensor:
    """`(o [R, 2*hl, 256], stats [2, R*2*hl])` fp32 -> `olm [2, R, hl, 264]` fp32."""
    return _kinst("qsa_dec_pack_olm_s2", inst)[PROGRAMS](o.contiguous(), stats.contiguous())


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


# --------------------------------------------------------------------------------------------- high-level back dispatch
def merge_gate_output(m: torch.Tensor, l: torch.Tensor, o: torch.Tensor, gate: torch.Tensor,
                      o_w: torch.Tensor | None, kv_shard: torch.Tensor, *, ag, a2a=None,
                      stats: torch.Tensor | None = None, v_scale: float = 1.0,
                      o_w_t: torch.Tensor | None = None, mode_str: str = "ag1_gate", inst: int = 0) -> torch.Tensor:
    """Drop-in fused replacement (kv_shards 2) for `qsa_sharded._merge(m, l, o, ag, rs) -> * vs -> bf16 ->
    Q.qsa_output(attn, gate, o_w)` in decode back `mode_str` ("ag1_gate" / "a2a_gate_wt"). Returns `[R, N_out]` bf16
    (TP partial sum). Supports HBM-neutral `o_w=None, o_w_t=<tensor>`."""
    R, H, D = o.shape
    hl = H // 2
    use_wt = mode_str.endswith("_wt") and o_w_t is not None
    st = stats if stats is not None else torch.stack([m.reshape(R * H), l.reshape(R * H)], dim=0)
    olm_local = pack_olm_s2(o, st, inst=inst)
    is_a2a = mode_str.startswith("a2a_")
    if is_a2a:
        assert a2a is not None, f"mode {mode_str!r} requires a2a collective"
        olm = a2a(olm_local).view(2, R, hl, E_PACK)
    else:
        olm = ag(olm_local).view(4, R, hl, E_PACK)
    y = merge_gate_s2(olm, gate, None if is_a2a else kv_shard, v_scale=v_scale, a2a=is_a2a, inst=inst)
    return torch.matmul(y, o_w_t) if (use_wt or o_w is None) else F.linear(y, o_w)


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
    """Device/simulator parity check of the decode back NKI kernels vs exact reference `_merge + qsa_output`: the
    pack (`pack_olm_s2`), then the merge + gate of `fast_mode` ("ag1_gate": `merge_gate_s2`; "a2a_gate_wt":
    `merge_gate_a2a_s2`; None: both) on even rows."""
    cf = compile_fn or (lambda f: f)
    m0, l0, o0, m1, l1, o1, gate, o_w = make_test_partials(rows, hl, hidden, seed=9100 + rows + hl)
    st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
    st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)

    def rel(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))

    fm = mode(fast_mode) if fast_mode is not None else None

    # Build shard 0 and shard 1 packed olm via the NKI kernel itself
    fn_pack = cf(lambda o_, st_: pack_olm_s2(o_, st_))
    olm0 = fn_pack(o0.to(device), st0.to(device)).cpu()
    olm1 = fn_pack(o1.to(device), st1.to(device)).cpu()
    olm_all_d = torch.cat([olm0, olm1], dim=0).to(device)  # [4, R, hl, 264]: exact ag_kv(olm) output!

    gate_d = gate.to(device)
    run_gate = (rows % PROGRAMS == 0)
    fn_mg = cf(lambda oa_, g_, s_: merge_gate_s2(oa_, g_, s_, v_scale=v_scale, a2a=False)) \
        if (run_gate and fm in (None, "ag1_gate")) else None
    fn_mga = cf(lambda om_, g_: merge_gate_s2(om_, g_, None, v_scale=v_scale, a2a=True)) \
        if (run_gate and fm in (None, "a2a_gate_wt")) else None

    stats_out = {"rows": rows, "hl": hl, "hidden": hidden, "v_scale": v_scale, "ok": True, "shards": {}}
    for s in shards:
        y_ref, out_ref = _ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate, o_w, s, v_scale=v_scale)
        y_f64, out_f64 = _ref_merge_gate_output_fp64(m0, l0, o0, m1, l1, o1, gate, o_w, s, v_scale=v_scale)
        sh_d = torch.tensor([s], dtype=torch.int64, device=device)
        olm_mine_d = torch.stack([olm0[s], olm1[s]], dim=0).contiguous().to(device)

        got = {}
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
