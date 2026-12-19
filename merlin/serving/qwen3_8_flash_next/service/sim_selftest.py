"""The served decode self-test in the NKI CPU simulator (plan 57, after job j233): `qsa_sharded.decode_self_test` at
the profile's decode shape (kv_shards, C, rows, num_blocks: decode_shapes.shape_key) with the sharded decode kernels
(scores, radix top-k values, count, attention) run by `nki.simulate` on the CPU, ~45 s for AGENTX_PD16. It catches a
kernel-logic regression at the served shape before the service takes the devices; it cannot catch a device-only one
(j233's 24,577-block failure passes here). It runs the decode pool's kernel set (its qsa_decode_attn / _scores /
_write / _back impls: origin/main's "nki" set for main's profiles, the 200M pools' "nki_fast" set). front_pd (plan 58's
K_F / K_S, origin/main's and the 200M pools') is not run: its kernels have their own simulator tests.

    python -m merlin.serving.qwen3_8_flash_next.service.sim_selftest --profile AGENTX_PD16

prints one JSON line: {"status": "pass" | "fail" | "skipped", ...} (exit 0 unless fail: 1)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _sim(nki, kernel):
    """`wrap_nki(nki.jit(kernel))[grid](*torch tensors)` in the simulator (torch tensors out)."""
    import ml_dtypes
    import numpy as np
    import torch

    k = nki.simulate(nki.jit(kernel))

    def np_(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.contiguous().numpy()

    class Grid:
        def __getitem__(self, grid):
            def call(*args):
                out = k[grid](*[np_(a) for a in args])
                if isinstance(out, (tuple, list)):
                    return tuple(torch.from_numpy(np.ascontiguousarray(np.asarray(o))) for o in out)
                return torch.from_numpy(np.ascontiguousarray(np.asarray(out)))
            return call
    return Grid()


def run(profile_name: str) -> dict:
    t0 = time.time()
    try:
        import nki
    except ImportError as e:
        return dict(status="skipped", reason=f"nki not importable ({e})")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from ..neuron.engine.config import EngineConfig
    from ..neuron.ops import qsa as Q
    from ..neuron.ops import qsa_decode_attn_q32_fast_nki as QF
    from ..neuron.ops import qsa_sharded as SH
    from ..neuron.ops import qsa_sharded_count_nki as KC
    from ..neuron.ops import qsa_sharded_decode_main_nki as DKM
    from ..neuron.ops import qsa_sharded_decode_nki as DK
    from ..neuron.ops.qsa_decode_select_nki import qsa_topk512v
    from .decode_shapes import shape_key
    from .profiles import PROFILES

    p = PROFILES[profile_name]
    key = shape_key(p)
    if key is None:
        return dict(status="skipped", reason="no decode pool with the sharded decode kernels")
    e = EngineConfig(**p.pool_profile("decode").engine_kwargs())
    SH.configure(e.kv_shards, sink=e.kv_sink)
    SH._DECODE_NKI = {
        "scores": _sim(nki, DK.qsa_decode_scores),
        "attn": _sim(nki, DK.qsa_decode_attn),
        "attn_gc": _sim(nki, DK.attn_variant(None, dump=False, with_g_count=True)),
        "topkv": _sim(nki, qsa_topk512v),
    }
    SH._DECODE_NKI_MAIN = {"scores": _sim(nki, DKM.qsa_decode_scores), "attn": _sim(nki, DKM.qsa_decode_attn)}
    SH._DECODE_ATTN_FAST = {
        "attn_fast": _sim(nki, QF.qsa_decode_attn_q32_fast_320_nogc),
        "attn_fast_gc": _sim(nki, QF.qsa_decode_attn_q32_fast_320),
    }
    SH._COUNT_NKI = {b: _sim(nki, KC.KERNELS[b]) for b in SH.NKI_GID_BITS}
    Q._RADIX = Q._RADIX or object()  # the radix envelope's "kernel importable" (the values entry above runs it)
    SH._FPD.front_pd_self_test = lambda *a, **k: dict(skipped="front_pd: its own simulator tests")
    SH._FPD_MAIN.front_pd_self_test = SH._FPD.front_pd_self_test
    kv, C, rows, nblk = key
    out = dict(key=list(key))
    try:
        imp = e.impls
        stats = SH.decode_self_test("cpu", C // (kv * Q.RATIO), rows=rows, log=lambda *a: None,
                                    cache=Q.new_cache(nblk, 1), attn_impl=imp.get("qsa_decode_attn", "nki"),
                                    write_impl=imp.get("qsa_decode_write", "torch"),
                                    back_impl=imp.get("qsa_decode_back", "off"),
                                    scores_impl=imp.get("qsa_decode_scores", "fused_pd"))
        out.update(status="pass", stats=stats)
    except RuntimeError as ex:
        out.update(status="fail", error=str(ex), stats=getattr(ex, "self_test_stats", {}))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default="AGENTX_PD16")
    a = ap.parse_args(argv)
    res = run(a.profile)
    print(json.dumps(res, default=str), flush=True)
    return 1 if res["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
