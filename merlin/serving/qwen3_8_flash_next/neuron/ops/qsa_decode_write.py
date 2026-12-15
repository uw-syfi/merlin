"""Host/device wrapper for `qsa_decode_write_nki.py` (decode QSA post-GEMM norm/RoPE/raw-gather/compress/scatter write).

Controlled by `FLASHNEXT_QSA_DEC_WRITE_NKI`:
  - `"1"` / `"kvrc"` (default): legacy split NKI `raw_gather` + in-place `k, v, raw, comp` scatter write (`kvrc`).
  - `"kvr"`: legacy split NKI `raw_gather` + in-place `k, v, raw` scatter write, keeping `comp` on XLA `cache_write`
    (also selected automatically when `scores_impl == "torch"`, whose `gather_context(cache["comp"])` reads `comp`
    via XLA without a dependency on `q_idx`).
  - `"fused"` / `"fused_kvrc"`: single fused LNC2 NKI kernel `qsa_dec_post_proj_write` (SWDGE `vector_offset`
    scatters) replacing slots + rope_lookup + q/k/q_idx norm & RoPE + raw_gather + MTP hit/compress + 4-pool scatter.
  - `"fused_hwdge"`: same fused kernel using dual-queue `scalar_offset` HWDGE scatters (for silicon A/B vs SWDGE).
  - `"fused_kvr"`: same fused kernel returning `(comp, comp_wslots)` for XLA `cache_write(comp)` (also used when
    `requested == "kvr"` under `FLASHNEXT_QSA_DEC_WRITE_NKI=fused*`).
  - `"0"` / `"off"`: disabled (pure PyTorch/XLA `cache_write` with single-`lbt`-gather index math).

Optional `FLASHNEXT_QSA_DEC_QKV_NKI`:
  - `"matmul_wt"` (default): `torch.matmul(x, w["qkv_idx_proj_t"])` when pre-transposed `w["qkv_idx_proj_t"]` is
    provided (-9.3 us/L vs XLA `F.linear` on decode; 0 extra HBM when `weights.py` pops `qkv_idx_proj`).
  - `"0"` / `"flin"`: XLA `F.linear(x, w["qkv_idx_proj"])`.
  - `"1"` / `"nki"`: runs `qsa_dec_qkv_gemm(x, w["qkv_idx_proj_t"])`.
"""

from __future__ import annotations

import os

import torch

from . import qsa as Q

PROGRAMS = 2
DEC_WRITE_ENV = "FLASHNEXT_QSA_DEC_WRITE_NKI"
DEC_QKV_NKI_ENV = "FLASHNEXT_QSA_DEC_QKV_NKI"
GPB = Q.BLOCK_SIZE // Q.RATIO
FUSED_MODES = ("fused", "fused_hwdge", "fused_kvr")


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_write_nki as K
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    out = {
        "raw_gather": wrap_nki(nki.jit(K.qsa_dec_raw_gather)),
        "write_kvrc": wrap_nki(nki.jit(K.qsa_dec_cache_write_kvrc)),
        "write_kvrc_scaled": wrap_nki(nki.jit(K.qsa_dec_cache_write_kvrc_scaled)),
        "write_kvr": wrap_nki(nki.jit(K.qsa_dec_cache_write_kvr)),
        "write_kvr_scaled": wrap_nki(nki.jit(K.qsa_dec_cache_write_kvr_scaled)),
        "post_kvrc_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_s2)),
        "post_kvrc_scaled_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_scaled_s2)),
        "post_kvr_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvr_s2)),
        "post_kvr_scaled_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvr_scaled_s2)),
        "post_kvrc_hwdge_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_hwdge_s2)),
        "post_kvrc_scaled_hwdge_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2)),
        "post_kvrc_cs_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_cs_s2)),
        "post_kvrc_scaled_cs_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_scaled_cs_s2)),
        "post_kvrc_hwdge_cs_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_hwdge_cs_s2)),
        "post_kvrc_scaled_hwdge_cs_s2": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_scaled_hwdge_cs_s2)),
        "post_kvrc_s4": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_s4)),
        "post_kvrc_scaled_s4": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvrc_scaled_s4)),
        "post_kvr_s4": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvr_s4)),
        "post_kvr_scaled_s4": wrap_nki(nki.jit(K.qsa_dec_post_proj_write_kvr_scaled_s4)),
        "qkv_gemm": wrap_nki(nki.jit(K.qsa_dec_qkv_gemm)),
    }
    # Distinct B03 __qualname__ instances (q1, q2) for coarse decode regions (block8 / block12) with 2..3 QSA fronts.
    for q in (1, 2):
        for nm, fn in (("post_kvrc_s2", K.qsa_dec_post_proj_write_kvrc_s2),
                       ("post_kvrc_hwdge_s2", K.qsa_dec_post_proj_write_kvrc_hwdge_s2)):
            def _m13(f=fn, tag=f"{fn.__name__}_q{q}"):
                def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                       k_pool, v_pool, raw_pool, comp_pool):
                    return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                             k_pool, v_pool, raw_pool, comp_pool)
                _k.__name__ = _k.__qualname__ = tag
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m13()))
        for nm, fn in (("post_kvrc_scaled_s2", K.qsa_dec_post_proj_write_kvrc_scaled_s2),
                       ("post_kvrc_scaled_hwdge_s2", K.qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2)):
            def _m14(f=fn, tag=f"{fn.__name__}_q{q}"):
                def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                       k_pool, v_pool, raw_pool, comp_pool, inv_kv):
                    return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                             k_pool, v_pool, raw_pool, comp_pool, inv_kv)
                _k.__name__ = _k.__qualname__ = tag
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m14()))
        for nm, fn in (("post_kvrc_cs_s2", K.qsa_dec_post_proj_write_kvrc_cs_s2),
                       ("post_kvrc_hwdge_cs_s2", K.qsa_dec_post_proj_write_kvrc_hwdge_cs_s2)):
            def _m15(f=fn, tag=f"{fn.__name__}_q{q}"):
                def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                       k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots):
                    return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                             k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots)
                _k.__name__ = _k.__qualname__ = tag
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m15()))
        for nm, fn in (("post_kvrc_scaled_cs_s2", K.qsa_dec_post_proj_write_kvrc_scaled_cs_s2),
                       ("post_kvrc_scaled_hwdge_cs_s2", K.qsa_dec_post_proj_write_kvrc_scaled_hwdge_cs_s2)):
            def _m16(f=fn, tag=f"{fn.__name__}_q{q}"):
                def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                       k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots, inv_kv):
                    return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                             k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots, inv_kv)
                _k.__name__ = _k.__qualname__ = tag
                return _k
            out[f"{nm}_q{q}"] = wrap_nki(nki.jit(_m16()))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def mode(requested: str | bool = "auto") -> str:
    """Resolve effective NKI decode write mode: `'kvrc'`, `'kvr'`, `'fused'`, `'fused_hwdge'`, `'fused_kvr'`, `'off'`."""
    if not _KERNELS:
        return "off"
    if requested in (False, "0", "off"):
        return "off"
    if requested in ("1", "kvrc"):
        return "kvrc"
    if requested in FUSED_MODES:
        return requested
    env_raw = os.environ.get(DEC_WRITE_ENV, "fused").strip().lower()
    if env_raw in ("0", "false", "off", "no"):
        return "off"
    if env_raw == "kvr":
        env_m = "kvr"
    elif env_raw in ("1", "true", "on", "kvrc", "yes", ""):
        env_m = "kvrc"
    elif env_raw in ("fused", "fused_kvrc", "fused_swdge"):
        env_m = "fused"
    elif env_raw == "fused_hwdge":
        env_m = "fused_hwdge"
    elif env_raw == "fused_kvr":
        env_m = "fused_kvr"
    else:
        raise ValueError(
            f"{DEC_WRITE_ENV}={env_raw!r}: expected '1'/'kvrc', 'kvr', 'fused', 'fused_hwdge', 'fused_kvr', or '0'/'off'"
        )
    if requested == "kvr":
        return "fused_kvr" if env_m in FUSED_MODES else "kvr"
    return env_m


def qkv_gemm_mode() -> str:
    """Resolve QKV GEMM mode for fused decode project-write: `'matmul_wt'` (default), `'flin'`, or `'nki'`."""
    raw = os.environ.get(DEC_QKV_NKI_ENV, "matmul_wt").strip().lower()
    if raw in ("0", "false", "off", "no", "flin"):
        return "flin"
    if raw in ("", "matmul_wt", "wt", "matmul"):
        return "matmul_wt"
    if raw in ("1", "true", "on", "yes", "nki"):
        return "nki" if _KERNELS else "matmul_wt"
    raise ValueError(f"{DEC_QKV_NKI_ENV}={raw!r}: expected 'matmul_wt', '0'/'flin', or '1'/'nki'")


def use_nki_qkv_gemm() -> bool:
    return qkv_gemm_mode() == "nki"


def can_use(k: torch.Tensor, cache: dict, mode_str: str) -> bool:
    """True iff the decode batch & pools fit the split NKI raw-gather + cache-write envelope on a Neuron device."""
    if mode_str == "off" or not _KERNELS or k.device.type == "cpu":
        return False
    R = k.shape[0]
    kp, vp, rp, cp = cache["k"], cache["v"], cache["raw"], cache["comp"]
    return (
        R % PROGRAMS == 0
        and 1 <= R // PROGRAMS <= 128
        and k.dtype == torch.bfloat16
        and kp.shape[1] == Q.BLOCK_SIZE
        and kp.shape[2] == 1
        and kp.shape[3] == Q.HEAD_DIM
        and vp.shape == kp.shape
        and rp.shape[0] == kp.shape[0]
        and rp.shape[1] % Q.RATIO == 0
        and rp.shape[2] == Q.IDX_DIM
        and cp.shape == (kp.shape[0], GPB, Q.IDX_DIM)
    )


def can_use_fused(x: torch.Tensor, w: dict, cache: dict, lbt: torch.Tensor, mode_str: str,
                  kv_shards: int = 2, allow_cpu: bool = False) -> bool:
    """True iff the decode batch, packed weights, and pools fit `qsa_dec_post_proj_write`."""
    if mode_str not in FUSED_MODES or not _KERNELS:
        return False
    if not allow_cpu and x.device.type == "cpu":
        return False
    if ("qkv_idx_proj" not in w and "qkv_idx_proj_t" not in w) or kv_shards not in (2, 4):
        return False
    if mode_str == "fused_hwdge" and kv_shards != 2:
        return False
    R = x.shape[0]
    kp, vp, rp, cp = cache["k"], cache["v"], cache["raw"], cache["comp"]
    nblk, ring = kp.shape[0], rp.shape[1]
    lb = lbt.shape[-1]
    return (
        R % PROGRAMS == 0
        and 2 <= R <= 128
        and x.dtype == torch.bfloat16
        and kp.shape[1] == Q.BLOCK_SIZE
        and kp.shape[2] == 1
        and kp.shape[3] == Q.HEAD_DIM
        and vp.shape == kp.shape
        and rp.shape[0] == nblk
        and ring % Q.RATIO == 0
        and (ring & (ring - 1)) == 0
        and rp.shape[2] == Q.IDX_DIM
        and cp.shape == (nblk, GPB, Q.IDX_DIM)
        and nblk * Q.BLOCK_SIZE < (1 << 24)
        and nblk * ring < (1 << 24)
        and R * lb < (1 << 24)
    )


def qkv_gemm(x: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
    """LNC2 NKI BF16 decode GEMM `x [R, K] @ w_t [K, W_out] -> [R, W_out] bf16`."""
    return _KERNELS["qkv_gemm"][PROGRAMS](x.contiguous(), w_t.contiguous())


def post_proj_write(all_out: torch.Tensor, w: dict, cache: dict, rope_tab: torch.Tensor,
                    positions: torch.Tensor, lbt: torch.Tensor, shard: torch.Tensor, *,
                    kv_shards: int, sink_block: int, write_comp: bool = True, hwdge: bool = False,
                    k_scale: float = 1.0, v_scale: float = 1.0, comp_slots: torch.Tensor | None = None,
                    inst: int = 0):
    """Run fused LNC2 post-GEMM QSA kernel -> `(q, q_idx, sync)` (`write_comp=True`) or
    `(q, q_idx, comp, comp_wslots, sync)` (`write_comp=False`). When `comp_slots` (`[B]` int32) and
    `cache["comp_slot"]` are provided with `write_comp=True` and `kv_shards=2`, also mirrors completed own-shard
    compressed groups into `cache["comp_slot"][slot, lb, g % 8]` (F3). `inst` (0..2) selects a B03-distinct
    `__qualname__` instance for coarse regions (`block8` / `block12`) holding multiple QSA fronts."""
    R = all_out.shape[0]
    pos_i = positions.reshape(R, 1).to(torch.int32).contiguous()
    lbt_i = lbt.reshape(R, -1).to(torch.int32).contiguous()
    sink_t = torch.full((1,), int(sink_block), dtype=torch.int32, device=all_out.device)
    shard_sink = torch.cat([shard.reshape(1).to(torch.int32), sink_t], dim=0).reshape(1, 2).contiguous()
    qn = w["q_norm"].reshape(1, Q.HEAD_DIM).contiguous()
    kn = w["k_norm"].reshape(1, Q.HEAD_DIM).contiguous()
    iq = w["idx_q_ln"].reshape(1, Q.IDX_DIM).contiguous()
    ik = w["idx_k_ln"].reshape(1, Q.IDX_DIM).contiguous()
    scaled = (k_scale != 1.0) or (v_scale != 1.0)
    write_cs = bool(write_comp and kv_shards == 2 and comp_slots is not None and "comp_slot" in cache)
    kind = "kvrc" if write_comp else "kvr"
    sc_sfx = "_scaled" if scaled else ""
    hw_sfx = "_hwdge" if (hwdge and write_comp) else ""
    cs_sfx = "_cs" if write_cs else ""
    key = f"post_{kind}{sc_sfx}{hw_sfx}{cs_sfx}_s{kv_shards}"
    if inst > 0 and f"{key}_q{inst}" in _KERNELS:
        key = f"{key}_q{inst}"
    args = [all_out.contiguous(), rope_tab.contiguous(), lbt_i, pos_i, shard_sink, qn, kn, iq, ik,
            cache["k"], cache["v"], cache["raw"]]
    if write_comp:
        args.append(cache["comp"])
    if write_cs:
        B_cs = comp_slots.numel()
        assert R % B_cs == 0, f"post_proj_write: rows {R} not divisible by comp_slots {tuple(comp_slots.shape)}"
        row_cs = comp_slots.reshape(B_cs, 1).expand(B_cs, R // B_cs).reshape(R, 1).to(torch.int32).contiguous()
        args.extend([cache["comp_slot"], row_cs])
    if scaled:
        inv_kv = torch.tensor([[1.0 / k_scale, 1.0 / v_scale]], dtype=torch.float32, device=all_out.device)
        args.append(inv_kv)
    return _KERNELS[key][PROGRAMS](*args)


def raw_gather(raw_pool: torch.Tensor, raw_gslots: torch.Tensor) -> torch.Tensor:
    """Gather `[R, 4, 128]` bf16 raw-key groups from `raw_pool` at `raw_gslots [R]` via `qsa_dec_raw_gather`."""
    R = raw_gslots.numel()
    gs = raw_gslots.reshape(1, R).to(torch.int32).contiguous()
    return _KERNELS["raw_gather"][PROGRAMS](raw_pool, gs)


def cache_write(k: torch.Tensor, v: torch.Tensor, raw_k: torch.Tensor, comp: torch.Tensor | None,
                cache: dict, kv_slots: torch.Tensor, raw_slots: torch.Tensor, comp_slots: torch.Tensor | None,
                *, write_comp: bool, k_scale: float = 1.0, v_scale: float = 1.0) -> torch.Tensor:
    """In-place NKI scatter write of decode `k, v, raw_k[, comp]` into `cache` -> `sync [2, 1]` fp32."""
    R = k.shape[0]
    k2 = k.reshape(R, Q.HEAD_DIM).contiguous()
    v2 = v.reshape(R, Q.HEAD_DIM).contiguous()
    rk2 = raw_k.reshape(R, Q.IDX_DIM).contiguous()
    ks = kv_slots.reshape(1, R).to(torch.int32).contiguous()
    rs = raw_slots.reshape(1, R).to(torch.int32).contiguous()
    scaled = (k_scale != 1.0) or (v_scale != 1.0)
    if scaled:
        inv_kv = torch.tensor([[1.0 / k_scale, 1.0 / v_scale]], dtype=torch.float32, device=k.device)
    if write_comp:
        assert comp is not None and comp_slots is not None
        c2 = comp.reshape(R, Q.IDX_DIM).contiguous()
        cs = comp_slots.reshape(1, R).to(torch.int32).contiguous()
        if scaled:
            return _KERNELS["write_kvrc_scaled"][PROGRAMS](
                k2, v2, rk2, c2, cache["k"], cache["v"], cache["raw"], cache["comp"], ks, rs, cs, inv_kv
            )
        return _KERNELS["write_kvrc"][PROGRAMS](
            k2, v2, rk2, c2, cache["k"], cache["v"], cache["raw"], cache["comp"], ks, rs, cs
        )
    if scaled:
        return _KERNELS["write_kvr_scaled"][PROGRAMS](
            k2, v2, rk2, cache["k"], cache["v"], cache["raw"], ks, rs, inv_kv
        )
    return _KERNELS["write_kvr"][PROGRAMS](k2, v2, rk2, cache["k"], cache["v"], cache["raw"], ks, rs)


def write_self_test(device, num_blocks: int = 256, rows: int = 64, ring: int = 8,
                    kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn,
                    k_scale: float = 1.0, v_scale: float = 1.0, write_comp: bool = True,
                    compile_fn=None, log=print) -> dict:
    """Device parity test: NKI `raw_gather` + `cache_write` vs reference `Q.cache_write` + 2-index gather,
    checking bit-exact equality on all 4 pools (incl. |v| > 240 FP8 clamping and untouched blocks)."""
    cf = compile_fn or (lambda f: f)
    g = torch.Generator().manual_seed(7731 + rows)
    c_ref = Q.new_cache(num_blocks, 1, device="cpu", dtype=kv_dtype, ring=ring, comp_dtype=comp_dtype)
    # Seed raw pool with non-zero patterns so raw_gather is thoroughly exercised
    c_ref["raw"].copy_((torch.randn(c_ref["raw"].shape, generator=g) * 1.5).to(torch.bfloat16))
    c_dev = {name: t.clone().to(device) for name, t in c_ref.items()}

    # Inject values > 240.0 to exercise Trainium E4M3 clamping
    k = (torch.randn(rows, 1, Q.HEAD_DIM, generator=g) * 80.0).to(torch.bfloat16)
    v = (torch.randn(rows, 1, Q.HEAD_DIM, generator=g) * 120.0).to(torch.bfloat16)
    k[0, 0, :4] = torch.tensor([300.0, -350.0, 240.0, -240.0], dtype=torch.bfloat16)
    v[0, 0, :4] = torch.tensor([500.0, -500.0, 0.0, -0.0], dtype=torch.bfloat16)
    raw_k = (torch.randn(rows, Q.IDX_DIM, generator=g) * 2.0).to(torch.bfloat16)
    comp = (torch.randn(rows, Q.IDX_DIM, generator=g) * 90.0).to(torch.bfloat16)
    comp[0, :2] = torch.tensor([300.0, -300.0], dtype=torch.bfloat16)

    # Distinct real block slots (>= 2) plus some SINK (block 1) slots
    blks = torch.arange(rows, dtype=torch.int64) % (num_blocks - 2) + 2
    kv_slots = blks * Q.BLOCK_SIZE + (torch.arange(rows) * 7) % Q.BLOCK_SIZE
    raw_slots = blks * ring + (torch.arange(rows) * 3) % ring
    comp_slots = blks * GPB + (torch.arange(rows) * 5) % GPB
    r4 = ring // Q.RATIO
    raw_gslots = blks * r4 + (torch.arange(rows) % r4)

    # CPU reference
    old_ref = c_ref["raw"].reshape(num_blocks * r4, Q.RATIO, Q.IDX_DIM)[raw_gslots]
    Q.cache_write(c_ref["k"], kv_slots, k, k_scale)
    Q.cache_write(c_ref["v"], kv_slots, v, v_scale)
    Q.cache_write(c_ref["raw"], raw_slots, raw_k)
    if write_comp:
        Q.cache_write(c_ref["comp"], comp_slots, comp)

    def dev_fn(k_, v_, rk_, cp_, k_p, v_p, r_p, c_p, ks_, rs_, cs_, gs_):
        old_ = raw_gather(r_p, gs_)
        rk_dep = rk_ + (old_.reshape(-1)[:1].float().abs() > 3.0e38).to(rk_.dtype)
        sync_ = cache_write(k_, v_, rk_dep, cp_ if write_comp else None,
                            {"k": k_p, "v": v_p, "raw": r_p, "comp": c_p},
                            ks_, rs_, cs_ if write_comp else None,
                            write_comp=write_comp, k_scale=k_scale, v_scale=v_scale)
        return old_, sync_

    old_got, sync_got = cf(dev_fn)(
        k.to(device), v.to(device), raw_k.to(device), comp.to(device),
        c_dev["k"], c_dev["v"], c_dev["raw"], c_dev["comp"],
        kv_slots.to(torch.int32).to(device), raw_slots.to(torch.int32).to(device),
        comp_slots.to(torch.int32).to(device), raw_gslots.to(torch.int32).to(device),
    )
    old_cpu = old_got.cpu()
    sync_cpu = sync_got.cpu()
    res = {
        "rows": rows, "kv_dtype": str(kv_dtype), "comp_dtype": str(comp_dtype), "write_comp": write_comp,
        "old_exact": bool(torch.equal(old_cpu.contiguous().view(torch.uint8), old_ref.contiguous().view(torch.uint8))),
        "sync_finite": bool(torch.isfinite(sync_cpu).all() and (sync_cpu.abs() < 3.0e38).all()),
    }
    for name in ("k", "v", "raw", "comp"):
        if name == "comp" and not write_comp:
            continue
        got_t = c_dev[name].cpu()
        ref_t = c_ref[name]
        if got_t.dtype == Q.FP8:
            # FP8 exact value parity (canonicalizes -0.0 == +0.0 across VectorE min/max clamp) + zero Inf/NaN bytes
            same = bool(torch.equal(got_t.float(), ref_t.float()))
            u8 = got_t.contiguous().view(torch.uint8)
            res[f"{name}_no_inf_nan"] = bool(((u8 & 0x78) == 0x78).sum().item() == 0)
        else:
            same = bool(torch.equal(got_t.contiguous().view(torch.uint8), ref_t.contiguous().view(torch.uint8)))
        res[f"{name}_exact"] = same
    res["ok"] = all(v for k_, v in res.items() if isinstance(v, bool) and k_ != "write_comp")
    log(f"qsa_decode_write self-test {'passed' if res['ok'] else 'FAILED'}: {res}")
    if not res["ok"]:
        raise RuntimeError(f"qsa_decode_write self-test failed: {res}")
    return res


def post_proj_self_test(device, num_blocks: int = 512, rows: int = 64, lb: int = 2048, ring: int = 8,
                        tp: int = 4, kv_shards: int = 2, sink_block: int = 1, shard: int = 1,
                        kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn,
                        k_scale: float = 1.0, v_scale: float = 1.0, write_comp: bool = True,
                        hwdge: bool = False, test_qkv_gemm: bool = True, test_comp_slot: bool = False,
                        compile_fn=None, log=print) -> dict:
    """Device parity test: fused `qsa_dec_post_proj_write` (and optional `qsa_dec_qkv_gemm`) vs PyTorch
    `_decode_project_write(nki_write='off')` on `q, gate, q_idx` and all 4 cache pools (incl. MTP L=4 cross-row
    group completion, SINK/padding rows, and FP8 |v| > 240 clamping)."""
    from . import qsa_sharded as SH

    cf = compile_fn or (lambda f: f)
    g = torch.Generator().manual_seed(9917 + rows + shard)
    H = 2560
    Hq = Q.NUM_HEADS // tp
    q_half = Hq * Q.HEAD_DIM

    def lin(o, i, sc=1.0):
        return (torch.randn(o, i, generator=g) * (sc / i ** 0.5)).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * Q.HEAD_DIM, H),
        "k_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "v_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H, sc=40.0),  # push |v| > 240 for FP8 clamp coverage
        "o_proj": lin(H, Q.NUM_HEADS * Q.HEAD_DIM),
        "q_norm": ln(Q.HEAD_DIM),
        "k_norm": ln(Q.HEAD_DIM),
        "idx_qk": lin(Q.IDX_PROJ_ROWS, H, sc=2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    w_cpu = Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, shard, tp))
    w_dev = {k: v.to(device) for k, v in w_cpu.items()}
    w_t_dev = w_cpu["qkv_idx_proj"].t().contiguous().to(device)

    C = lb * Q.BLOCK_SIZE * kv_shards
    rope_cpu = Q.make_rope_table(C + 64)
    rope_dev = rope_cpu.to(device)

    x_cpu = (torch.randn(rows, H, generator=g) * 2.5).to(torch.bfloat16)
    lbt_cpu = torch.randint(2, num_blocks, (rows, lb), generator=g, dtype=torch.int32)
    pos_cpu = torch.zeros(rows, dtype=torch.int64)
    # Build MTP L=4 sequences hitting pos % 4 == 3, partial open groups, unowned shards, and padding rows
    L = 4 if rows % 4 == 0 else 2
    for b in range(rows // L):
        if b == rows // L - 1 and rows >= 8:
            # Padding sequence: all SINK, pos 0
            lbt_cpu[b * L:(b + 1) * L] = sink_block
            pos_cpu[b * L:(b + 1) * L] = 0
        else:
            row_tbl = torch.randint(2 + (rows // L) * 4, num_blocks, (lb,), generator=g, dtype=torch.int32)
            # Pick starting positions so many rows own blocks and complete 4-token groups via MTP hit;
            # assign disjoint physical blocks to every sequence's active logical blocks (single writer per slot).
            blk_base = (b * 2 + (shard if b % 3 != 0 else (1 - shard)))
            p0 = min(C - L - 4, blk_base * Q.BLOCK_SIZE + (b % 4) * 3)
            for j in range(L):
                pj = p0 + j
                col = min((pj // Q.BLOCK_SIZE) // kv_shards, lb - 1)
                row_tbl[col] = 2 + b * 4 + (pj // Q.BLOCK_SIZE - blk_base)
            for j in range(L):
                lbt_cpu[b * L + j] = row_tbl
                pos_cpu[b * L + j] = p0 + j

    c_ref = Q.new_cache(num_blocks, 1, device="cpu", dtype=kv_dtype, ring=ring, comp_dtype=comp_dtype)
    c_ref["raw"].copy_((torch.randn(c_ref["raw"].shape, generator=g) * 1.5).to(torch.bfloat16))
    use_cs = bool(test_comp_slot and write_comp and kv_shards == 2)
    cs_slots_cpu = None
    if use_cs:
        nseq = rows // L
        c_ref["comp_slot"] = torch.zeros(nseq + 2, lb, GPB, Q.IDX_DIM, dtype=comp_dtype)
        cs_slots_cpu = torch.tensor(
            [0 if (b == nseq - 1 and rows >= 8) else (b + 1) for b in range(nseq)],
            dtype=torch.int32,
        )
    c_dev = {k: v.clone().to(device) for k, v in c_ref.items()}

    prev_s, prev_sink, prev_ks, prev_vs = SH.KV_SHARDS, SH.SINK_BLOCK, Q.KV_K_SCALE, Q.KV_V_SCALE
    SH.configure(kv_shards, sink=(sink_block == 1))
    Q.configure_kv_scales(k_scale, v_scale)
    try:
        shard_cpu = torch.tensor([shard], dtype=torch.int64)
        q_ref, g_ref, qi_ref = SH._decode_project_write(
            x_cpu, w_cpu, c_ref, rope_cpu, pos_cpu, lbt_cpu, shard_cpu, nki_write="off",
            comp_slots=cs_slots_cpu,
        )
        # Also compute exact reference all_out to isolate post_proj_write from GEMM rounding
        all_out_ref = torch.nn.functional.linear(x_cpu, w_cpu["qkv_idx_proj"])

        def dev_post(ao_, rt_, lbt_, pos_, sh_, qn_, kn_, iq_, ik_, kp_, vp_, rp_, cp_, *extra):
            w_ = {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_}
            c_ = {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}
            cs_arg = None
            if use_cs:
                c_["comp_slot"], cs_arg = extra
            out = post_proj_write(
                ao_, w_, c_, rt_, pos_, lbt_, sh_,
                kv_shards=kv_shards, sink_block=sink_block, write_comp=write_comp, hwdge=hwdge,
                k_scale=k_scale, v_scale=v_scale, comp_slots=cs_arg,
            )
            if write_comp:
                q_, qi_, sync_ = out
            else:
                q_, qi_, cp_v, cp_s, sync_ = out
                Q.cache_write(c_["comp"], cp_s, cp_v)
            gate_ = ao_[:, q_half:2 * q_half].contiguous().view(rows, Hq, Q.HEAD_DIM)
            return q_, gate_, qi_, sync_

        dev_args = [
            all_out_ref.to(device), rope_dev, lbt_cpu.to(device), pos_cpu.to(device), shard_cpu.to(device),
            w_dev["q_norm"], w_dev["k_norm"], w_dev["idx_q_ln"], w_dev["idx_k_ln"],
            c_dev["k"], c_dev["v"], c_dev["raw"], c_dev["comp"],
        ]
        if use_cs:
            dev_args.extend([c_dev["comp_slot"], cs_slots_cpu.to(device)])
        q_got, g_got, qi_got, sync_got = cf(dev_post)(*dev_args)
        q_c, g_c, qi_c, sync_c = q_got.cpu(), g_got.cpu(), qi_got.cpu(), sync_got.cpu()
        rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
        res = {
            "rows": rows, "hq": Hq, "kv_shards": kv_shards, "hwdge": hwdge, "write_comp": write_comp,
            "comp_slot": use_cs,
            "q_rel": rel(q_c, q_ref), "gate_exact": bool(torch.equal(g_c.view(torch.int16), g_ref.view(torch.int16))),
            "q_idx_rel": rel(qi_c, qi_ref),
            "sync_finite": bool(torch.isfinite(sync_c).all() and (sync_c.abs() < 3.0e38).all()),
        }
        # Compare pools on all real blocks >= 2 (SINK block 1 has multiple non-owner/pad writers with undefined order)
        for name in ("k", "v", "raw", "comp"):
            gt = c_dev[name].cpu()[2:]
            rt = c_ref[name][2:]
            if gt.dtype == Q.FP8:
                u8 = gt.contiguous().view(torch.uint8)
                res[f"{name}_no_inf_nan"] = bool(((u8 & 0x78) == 0x78).sum().item() == 0)
            res[f"{name}_rel"] = rel(gt, rt)
        if use_cs:
            gt_cs = c_dev["comp_slot"].cpu()[1:]
            rt_cs = c_ref["comp_slot"][1:]
            if gt_cs.dtype == Q.FP8:
                u8 = gt_cs.contiguous().view(torch.uint8)
                res["comp_slot_no_inf_nan"] = bool(((u8 & 0x78) == 0x78).sum().item() == 0)
            res["comp_slot_rel"] = rel(gt_cs, rt_cs)
        if test_qkv_gemm:
            ao_nki = cf(qkv_gemm)(x_cpu.to(device), w_t_dev).cpu()
            res["qkv_gemm_rel"] = rel(ao_nki, all_out_ref)
        ao_wt = cf(lambda x_, wt_: torch.matmul(x_, wt_))(x_cpu.to(device), w_t_dev).cpu()
        res["matmul_wt_rel"] = rel(ao_wt, all_out_ref)
        ok = (
            res["q_rel"] <= 2e-3
            and res["gate_exact"]
            and res["q_idx_rel"] <= 2e-3
            and res["sync_finite"]
            and all(res[f"{n}_rel"] <= (2e-2 if c_ref[n].dtype == Q.FP8 else 2e-3) for n in ("k", "v", "raw", "comp"))
            and all(res.get(f"{n}_no_inf_nan", True) for n in ("k", "v", "comp"))
            and (not use_cs or (res["comp_slot_rel"] <= (2e-2 if comp_dtype == Q.FP8 else 2e-3)
                                and res.get("comp_slot_no_inf_nan", True)))
            and (res.get("qkv_gemm_rel", 0.0) <= 5e-3)
            and (res["matmul_wt_rel"] <= 5e-3)
        )
        res["ok"] = ok
        log(f"qsa_dec_post_proj_write self-test {'passed' if ok else 'FAILED'}: {res}")
        if not ok:
            raise RuntimeError(f"qsa_dec_post_proj_write self-test failed: {res}")
        return res
    finally:
        SH.configure(prev_s, sink=(prev_sink == 1))
        Q.configure_kv_scales(prev_ks, prev_vs)
