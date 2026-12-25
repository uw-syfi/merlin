"""glm-agentx-uc-c64 plan 7: the start-up self-test of a profile with moe_prefill_m8192_bf16 (C64's prefill pool), on every
rank, fail closed: the served M 8192 routed path (the map kernel + iprbh in place on a bf16 partial) against the path it
replaces (ipz on the fp32 partial, one cast) and the sparse fp32 reference, on layer 3's real shard and router.

  moe_prefill_m8192_bf16      the pool's four DP groups' 2048 rows all valid
  moe_prefill_m8192_bf16_pad  two of the four groups idle (their rows masked, as `PAD_ROWS_MASKED` serves them)
  moe_prefill_m8192_bf16_hot  every row's first choice one expert of this rank (64 tiles: the row loops' largest count)

A case fails (inf) when the served dispatch is not iprbh on the map kernel, the device mapping differs from the table's,
two calls differ, an unrouted row is not the shared partial bit for bit, a value is not finite, or the whole output's rel
against ipz + cast is above MOE_PREFILL_BF16_LIMIT; else its value is the rel err against the fp32 reference (<= TOL).
They are cases of moe_prefill_m16384 (its exit codes), after every other device case. In a module of its own, installed at
the end of selftest.py: the line numbers of selftest.py's regions are part of their compile-cache keys.
"""

from __future__ import annotations

import time

TEST = "moe_prefill_m16384"
HOT = "moe_prefill_m8192_bf16_hot"
CASES = {"moe_prefill_m8192_bf16": (2048, 2048, 2048, 2048),
         "moe_prefill_m8192_bf16_pad": (2048, 2048, 0, 0), HOT: (2048, 2048, 2048, 2048)}  # case -> valid rows per group


def _moe_prefill_m8_region(x, wts, ids, keep, sh, w):
    """glm-agentx-uc-c64 plan 7: the served M 8192 routed path of a moe_prefill_m8192_bf16 profile as
    `moe.ffn_fp8_prefill(bf16=True)` runs it after the shared shard: the map kernel on the masked routing, then the bf16
    twin in place on sh [M, H] bf16. Returns (out bf16, aff [M, 10] fp32), both contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    aff, tok, trips = moe.prefill_map(moe.keep_routing(wts, keep), ids, w)
    out = moe.routed_fp8_prefill(x, aff, moe.prefill_weights(w), sh, mapped=(tok, trips))
    return out.contiguous(), aff.view(x.shape[0], -1).contiguous()


def _moe_prefill_m8_parent_region(x, wts, ids, keep, sh, w):
    """Plan 7: the path `_moe_prefill_m8_region` replaces: ipz (by name) in place on sh [M, H] fp32, then one cast."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe

    aff, tok, trips = moe.prefill_map(moe.keep_routing(wts, keep), ids, w)
    args = moe.prefill_kernel_args(x, aff, moe.prefill_weights(w), sh, tok, trips)
    return moe._prefill_kernel("fp8_prefill_ipz")[moe.KERNEL_PROGS](*args)[0].to(torch.bfloat16).contiguous()


def make_cases(S, eng, rank: int, world: int, log, compile_fn) -> list:
    """The Cases on this rank's Engine (S: the selftest module)."""
    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    if compile_fn is None:
        from merlin.serving.glm5_flash.neuron import runtime as rt

        compile_fn = rt.compile
    ck, dev, wd_ffn = Checkpoint(eng.cfg.model_dir), eng.dev, eng.w[S.LAYER]["ffn"]
    w_ffn = moe.shard_ffn(ck, S.LAYER, rank, world, eng.cfg, scales=eng.ecfg.expert_scales,
                          decode_copies=moe.owner_on(wd_ffn))  # CPU copy of the rank's shard
    norm_w = ck.get(f"layers.{S.LAYER}.post_attention_layernorm.weight")

    def moe_prefill_m8_case(name: str):
        def fn():
            import torch

            t0 = time.monotonic()
            ns = CASES[name]
            T = max(ns)
            M = T * len(ns)
            kernel = moe.PREFILL_BF16.get(moe.prefill_kernel_name(M))
            if kernel != "fp8_prefill_iprbh" or "pf_slot_ids" not in w_ffn or not moe.map_kernel_ok(M, w_ffn):
                log(f"selftest {name}: the served M {M} dispatch is {moe.prefill_kernel_name(M)!r} (bf16 twin "
                    f"{kernel!r}), not the profile's iprbh on the map kernel")
                return float("inf")  # fail closed: the engine does not serve what the profile says
            f, parent = compile_fn(_moe_prefill_m8_region), compile_fn(_moe_prefill_m8_parent_region)
            x = S._normed_rows(M, moe.HIDDEN, seed=13900 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(14000 + M + rank)
            shb = (torch.randn(M, moe.HIDDEN, generator=g) * 0.05).to(torch.bfloat16)
            sh = shb.float()
            if name == HOT:
                hold, ex = PL.holders(S.LAYER), PL.experts(S.LAYER, rank)
                hot = next((e for i in range(len(ex)) for e in [ex[(rank + i) % len(ex)]] if len(hold[e]) == 1),
                           ex[rank % len(ex)])
                wts, ids = S.prefill_hot_routing(M, hot, seed=14200 + rank, also=PL.copy_expert(S.LAYER, rank))
            else:
                wts, ids = moe.router(x, w_ffn)  # the layer's real router on CPU
            valid = torch.cat([torch.arange(T) < n for n in ns])
            keep = valid.to(torch.float32).view(M, 1)
            aff = PL.python_prefill_affinities(moe.keep_routing(wts, keep), ids, S.LAYER, rank)
            args = [t.to(dev) for t in (x, wts, ids, keep)]
            y, aff_dev = (t.cpu() for t in f(*args, shb.to(dev, copy=True), wd_ffn))
            y2 = f(*args, shb.to(dev, copy=True), wd_ffn)[0].cpu()
            yp = parent(*args, sh.to(dev, copy=True), wd_ffn).cpu()
            exact, same = S.bits_equal(aff_dev, aff), S.bits_equal(y, y2)
            unrouted = (aff == 0).all(1)  # (every padded row included)
            sh_kept = y.dtype == torch.bfloat16 and S.bits_equal(y[unrouted], shb[unrouted])
            yf = y.float()
            finite = bool(yf.isfinite().all())
            rows = S.prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, S.MOE_PREFILL_THREADS))
            try:
                ref = S.moe_prefill_reference(x, moe.prefill_weights(w_ffn), aff, sh, rows)
            finally:
                torch.set_num_threads(threads)
            vs = S._rel(yf, yp.float()) if finite else float("inf")
            ok = exact and same and sh_kept and finite and vs <= S.MOE_PREFILL_BF16_LIMIT
            err = S._rel(yf[rows], ref) if ok else float("inf")
            log(f"selftest {name} M={M} valid rows per group {ns}: {kernel}; device mapping equals the table: {exact}; "
                f"two calls bitwise: {same}; unrouted rows ({int(unrouted.sum())}) equal bf16(sh) bit for bit: {sh_kept}; "
                f"finite {finite}; rel vs ipz + cast {vs:.3e} (limit {S.MOE_PREFILL_BF16_LIMIT}); {len(rows)} reference "
                f"rows, rel err {err:.3e} (ipz + cast {S._rel(yp.float()[rows], ref):.3e}), {time.monotonic() - t0:.1f} s")
            return err

        return fn

    return [S.Case(n, TEST, moe_prefill_m8_case(n)) for n in CASES]


def install(g: dict) -> None:
    """Append the cases to the selftest module's `device_cases` (g: its globals; called once, at its end) on an engine
    whose config has the switch; every other engine's cases are unchanged."""
    if g.get("MOE_PREFILL_M8_CASES"):
        return
    orig = g["device_cases"]

    def device_cases(eng, rank: int, world: int, log, compile_fn=None):
        import sys

        cases = orig(eng, rank, world, log, compile_fn=compile_fn)
        if getattr(eng.ecfg, "moe_prefill_m8192_bf16", False):
            cases = cases + make_cases(sys.modules[g["__name__"]], eng, rank, world, log, compile_fn)
        return cases

    device_cases.__doc__ = orig.__doc__
    g.update(device_cases=device_cases, MOE_PREFILL_M8_CASES=CASES)
