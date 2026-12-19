"""Host / device wrapper of `qsa_decode_write_nki.py`: impl qsa_decode_write "fused" (the 200M decode pools).

`qsa_sharded._decode_project_write` runs ONE QKV GEMM, `torch.matmul(x, w["qkv_idx_proj_t"])` with the
pre-transposed packed weight (weights.py stores it for "fused": -9.3 us/L vs XLA `F.linear` on decode, 0 extra HBM),
else `F.linear(x, w["qkv_idx_proj"])`, then ONE fused LNC2 kernel `qsa_dec_post_proj_write` (SWDGE `vector_offset`
scatters, `post_proj_write`): slots + rope_lookup + q / k / q_idx norm and RoPE + the raw-key gather + MTP hit /
compress + the in-place `k, v, raw, comp` scatters, with F3's `comp_slots` also the `comp_slot` mirror. Outside
`can_use_fused` (CPU, other shapes) `_decode_project_write` runs its PyTorch form.
"""

from __future__ import annotations

import torch

from . import qsa as Q

PROGRAMS = 2
GPB = Q.BLOCK_SIZE // Q.RATIO
# The fused kernel's entries: post_kvrc[_scaled][_cs]_s2 (_scaled: static FP8 KV scales; _cs: the F3 comp_slot mirror).
ENTRIES = tuple(f"post_kvrc{sc}{cs}_s2" for sc in ("", "_scaled") for cs in ("", "_cs"))


def _instance(f, tag: str, scaled: bool, cs: bool):
    """A B03-distinct `__qualname__` (`tag`) instance of the entry `f`, with the entry's own operands."""
    if scaled and cs:
        def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
               k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots, inv_kv):
            return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                     k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots, inv_kv)
    elif cs:
        def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
               k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots):
            return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                     k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots)
    elif scaled:
        def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
               k_pool, v_pool, raw_pool, comp_pool, inv_kv):
            return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                     k_pool, v_pool, raw_pool, comp_pool, inv_kv)
    else:
        def _k(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
               k_pool, v_pool, raw_pool, comp_pool):
            return f(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                     k_pool, v_pool, raw_pool, comp_pool)
    _k.__name__ = _k.__qualname__ = tag
    return _k


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_write_nki as K
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    out = {}
    for name in ENTRIES:
        fn = getattr(K, f"qsa_dec_{name.replace('post_', 'post_proj_write_')}")
        out[name] = wrap_nki(nki.jit(fn))
        # Distinct B03 __qualname__ instances (q1, q2) for coarse decode regions (block8 / block12) with 2..3 QSA
        # fronts.
        for q in (1, 2):
            out[f"{name}_q{q}"] = wrap_nki(nki.jit(_instance(fn, f"{fn.__name__}_q{q}", "_scaled" in name,
                                                             "_cs" in name)))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def can_use_fused(x: torch.Tensor, w: dict, cache: dict, lbt: torch.Tensor, kv_shards: int = 2,
                  allow_cpu: bool = False) -> bool:
    """True iff the decode batch, packed weights, and pools fit `qsa_dec_post_proj_write` (kv_shards 2)."""
    if not _KERNELS or kv_shards != 2:
        return False
    if not allow_cpu and x.device.type == "cpu":
        return False
    if "qkv_idx_proj" not in w and "qkv_idx_proj_t" not in w:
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


def post_proj_write(all_out: torch.Tensor, w: dict, cache: dict, rope_tab: torch.Tensor,
                    positions: torch.Tensor, lbt: torch.Tensor, shard: torch.Tensor, *,
                    sink_block: int, k_scale: float = 1.0, v_scale: float = 1.0,
                    comp_slots: torch.Tensor | None = None, inst: int = 0):
    """Run the fused LNC2 post-GEMM QSA kernel (kv_shards 2) -> `(q, q_idx, sync)`. When `comp_slots` (`[B]` int32)
    and `cache["comp_slot"]` are provided, also mirrors completed own-shard compressed groups into
    `cache["comp_slot"][slot, lb, g % 8]` (F3). `inst` (0..2) selects a B03-distinct `__qualname__` instance for
    coarse regions (`block8` / `block12`) holding multiple QSA fronts."""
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
    write_cs = bool(comp_slots is not None and "comp_slot" in cache)
    key = f"post_kvrc{'_scaled' if scaled else ''}{'_cs' if write_cs else ''}_s2"
    if inst > 0 and f"{key}_q{inst}" in _KERNELS:
        key = f"{key}_q{inst}"
    args = [all_out.contiguous(), rope_tab.contiguous(), lbt_i, pos_i, shard_sink, qn, kn, iq, ik,
            cache["k"], cache["v"], cache["raw"], cache["comp"]]
    if write_cs:
        B_cs = comp_slots.numel()
        assert R % B_cs == 0, f"post_proj_write: rows {R} not divisible by comp_slots {tuple(comp_slots.shape)}"
        row_cs = comp_slots.reshape(B_cs, 1).expand(B_cs, R // B_cs).reshape(R, 1).to(torch.int32).contiguous()
        args.extend([cache["comp_slot"], row_cs])
    if scaled:
        inv_kv = torch.tensor([[1.0 / k_scale, 1.0 / v_scale]], dtype=torch.float32, device=all_out.device)
        args.append(inv_kv)
    return _KERNELS[key][PROGRAMS](*args)


def post_proj_self_test(device, num_blocks: int = 512, rows: int = 64, lb: int = 2048, ring: int = 8,
                        tp: int = 4, sink_block: int = 1, shard: int = 1,
                        kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn,
                        k_scale: float = 1.0, v_scale: float = 1.0, test_comp_slot: bool = False,
                        compile_fn=None, log=print) -> dict:
    """Device parity test (kv_shards 2): fused `qsa_dec_post_proj_write` vs PyTorch
    `_decode_project_write(kernel=False)` on `q, gate, q_idx` and all 4 cache pools (incl. MTP L=4 cross-row
    group completion, SINK/padding rows, and FP8 |v| > 240 clamping), and the served `matmul_wt` QKV GEMM."""
    kv_shards = 2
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
    use_cs = bool(test_comp_slot)
    cs_slots_cpu = None
    if use_cs:
        nseq = rows // L
        c_ref["comp_slot"] = torch.zeros(nseq + 2, lb, GPB, Q.IDX_DIM, dtype=comp_dtype)
        cs_slots_cpu = torch.tensor(
            [0 if (b == nseq - 1 and rows >= 8) else (b + 1) for b in range(nseq)],
            dtype=torch.int32,
        )
    c_dev = {k: v.clone().to(device) for k, v in c_ref.items()}

    prev_s, prev_sink = SH.KV_SHARDS, SH.SINK_BLOCK
    SH.configure(kv_shards, sink=(sink_block == 1))
    try:
        with Q.kv_scales_override(k_scale, v_scale):
            shard_cpu = torch.tensor([shard], dtype=torch.int64)
            q_ref, g_ref, qi_ref = SH._decode_project_write(
                x_cpu, w_cpu, c_ref, rope_cpu, pos_cpu, lbt_cpu, shard_cpu, kernel=False, comp_slots=cs_slots_cpu,
            )
            # Also compute exact reference all_out to isolate post_proj_write from GEMM rounding
            all_out_ref = torch.nn.functional.linear(x_cpu, w_cpu["qkv_idx_proj"])

            def dev_post(ao_, rt_, lbt_, pos_, sh_, qn_, kn_, iq_, ik_, kp_, vp_, rp_, cp_, *extra):
                w_ = {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_}
                c_ = {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}
                cs_arg = None
                if use_cs:
                    c_["comp_slot"], cs_arg = extra
                q_, qi_, sync_ = post_proj_write(
                    ao_, w_, c_, rt_, pos_, lbt_, sh_, sink_block=sink_block, k_scale=k_scale, v_scale=v_scale,
                    comp_slots=cs_arg,
                )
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
                "rows": rows, "hq": Hq, "kv_shards": kv_shards, "comp_slot": use_cs,
                "q_rel": rel(q_c, q_ref),
                "gate_exact": bool(torch.equal(g_c.view(torch.int16), g_ref.view(torch.int16))),
                "q_idx_rel": rel(qi_c, qi_ref),
                "sync_finite": bool(torch.isfinite(sync_c).all() and (sync_c.abs() < 3.0e38).all()),
            }
            # Compare pools on all real blocks >= 2 (SINK block 1 has several non-owner / pad writers, in no set
            # order)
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
            ao_wt = cf(lambda x_, wt_: torch.matmul(x_, wt_))(x_cpu.to(device), w_t_dev).cpu()
            res["matmul_wt_rel"] = rel(ao_wt, all_out_ref)
            ok = (
                res["q_rel"] <= 2e-3
                and res["gate_exact"]
                and res["q_idx_rel"] <= 2e-3
                and res["sync_finite"]
                and all(res[f"{n}_rel"] <= (2e-2 if c_ref[n].dtype == Q.FP8 else 2e-3)
                        for n in ("k", "v", "raw", "comp"))
                and all(res.get(f"{n}_no_inf_nan", True) for n in ("k", "v", "comp"))
                and (not use_cs or (res["comp_slot_rel"] <= (2e-2 if comp_dtype == Q.FP8 else 2e-3)
                                    and res.get("comp_slot_no_inf_nan", True)))
                and (res["matmul_wt_rel"] <= 5e-3)
            )
            res["ok"] = ok
            log(f"qsa_dec_post_proj_write self-test {'passed' if ok else 'FAILED'}: {res}")
            if not ok:
                raise RuntimeError(f"qsa_dec_post_proj_write self-test failed: {res}")
            return res
    finally:
        SH.configure(prev_s, sink=(prev_sink == 1))
