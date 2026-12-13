"""Plan 40: the fused GDN prefill kernel (impl "nki_wy", gdn.gdn_prefill_varlen) vs today's nki mixer, one rank.

First the device self-test (gdn.prefill_wy_self_test at T=2048 for every --tp: segments 1, 63, 64, 65, 300, 1500
packed with mid-chunk boundaries and padding (the packed layout: in-kernel row reads / writes), and one segment of
1990 tokens (the aligned layout), non-zero incoming states and a fresh slot, against the fp32 reference and the
per-segment loop of impl "nki"); a mismatch exits non-zero before any timing. Then rows -> --out (jsonl,
runtime.bench wall clock and runtime.device_bench device_ms, as bench_gdn; extra.layout says which layout ran):
  gdn_prefill_mixer   nki     one request chunk of `tokens` (today's path), every bucket a mix uses
  gdn_prefill_varlen  nki_wy  the whole mixer for a packed chunk of `tokens` with segment mix `mix` (one region);
                              packed mixes also with pad_side "y" (in_proj at N = T, then a pad of its output)
  gdn_wy_kernel       nki_wy  the kernel alone (inputs precomputed), per mix
  gdn_wy_in_proj      torch   the channel-major in_proj GEMM alone: T rows (aligned); the packed layout's
                              zero-padded rows as the mixer runs them (x rows padded to T + 256, or the output
                              padded); x rows padded to T + 131 (round 2's first form) and T + 512
  gdn_wy_out_proj     torch   out_proj of the kernel output alone
A stalled step (no progress for --stall-s) prints every thread's stack and exits non-zero.
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_prefill_wy --tp 4,8 --out /tmp/wy.jsonl
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import sys

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn import Emitter
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

MIXES = {  # name -> segment lengths (packed from token 0)
    "1": None,  # one segment of all tokens
    "2eq": 2,
    "4eq": 4,
    "6eq": 6,  # equal lengths T // n: boundaries mid-chunk unless n divides T / 128
    "6mix": list(G.WY_SELFTEST_SEGS),
}


def mix_segs(name: str, T: int):
    m = MIXES[name]
    if m is None:
        return [T]
    if isinstance(m, int):
        return [T // m] * m
    assert sum(m) <= T
    return list(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tp", default="4,8")
    ap.add_argument("--tokens", default="2048")
    ap.add_argument("--mixes", default="1,2eq,4eq,6eq,6mix")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--stall-s", type=int, default=1500, help="per-step stall timeout (s)")
    ap.add_argument("--out", default="logs/bench/gdn_prefill_wy.jsonl")
    args = ap.parse_args()

    def step():  # re-arm the stall watchdog
        faulthandler.dump_traceback_later(args.stall_s, exit=True)

    step()
    dev = rt.device(0)
    W = G.load_gdn_weights()
    tps = [int(x) for x in args.tp.split(",")]
    Ts = [int(x) for x in args.tokens.split(",")]
    em = Emitter(args.out)

    def run(fn, *a):
        out = rt.compile(lambda *b: fn(*b).contiguous())(*a)
        rt.wait(out)
        return out.cpu()

    wds = {}
    for tp in tps:
        w = G.shard_gdn_weights(W, 0, tp) if tp > 1 else W
        wds[tp] = (G.prepare_gdn_weights(w, dev, impls=("torch", "nki", "nki_wy")),
                   G.prepare_gdn_weights(w, "cpu", impls=("torch", "nki_wy")))
    if not args.no_selftest:
        for tp in tps:
            for segs in (G.WY_SELFTEST_SEGS, G.WY_SELFTEST_SEGS_1):
                step()
                dims = G.gdn_dims(tp=tp)
                try:
                    res = G.prefill_wy_self_test(wds[tp][0], dims, dev, T=2048, segs=segs, run=run)
                except Exception as e:  # noqa: BLE001
                    print(f"SELFTEST FAILED tp={tp} segs={list(segs)}: {type(e).__name__}: {e}", flush=True)
                    with open(args.out, "a") as f:
                        f.write(json.dumps({"kind": "selftest", "tp": tp, "segs": list(segs), "ok": False,
                                            "error": str(e)[:2000]}) + "\n")
                    sys.exit(3)
                with open(args.out, "a") as f:
                    f.write(json.dumps({"kind": "selftest", "tp": tp, "T": 2048, "segs": list(segs), **res}) + "\n")
    if args.selftest_only:
        faulthandler.cancel_dump_traceback_later()
        return

    gen = torch.Generator().manual_seed(0)
    for tp in tps:
        dims = G.gdn_dims(tp=tp)
        wd, wc = wds[tp]
        for T in Ts:
            x_c = torch.randn(T, dims.hidden, generator=gen).bfloat16()
            x = x_c.to(dev)
            mixes = [m for m in args.mixes.split(",")
                     if (dims.hv // 2) * G.wy_num_chunks(T, len(mix_segs(m, T))) <= 128]
            # today's path: one request chunk per bucket a mix uses (the per-segment control = sum over segments)
            buckets = sorted({max(128, (n + 127) // 128 * 128) for m in mixes for n in mix_segs(m, T)})
            for Tb in buckets:
                step()
                cp, sp = G.new_state_pools(2, dims, "cpu")
                cp.normal_(generator=gen)
                sp.normal_(generator=gen).mul_(0.02)
                em.time("gdn_prefill_mixer", "nki", "prefill", Tb, 1, tp,
                        lambda x, c, s, sl, n: G.gdn_prefill(x, wd, c, s, sl, n, dims, impl="nki"),
                        x[:Tb].contiguous(), cp.to(dev), sp.to(dev), torch.tensor([1], device=dev),
                        torch.tensor([Tb], device=dev))
            for m in mixes:
                segs = mix_segs(m, T)
                ns = len(segs)
                ctrl = sum(max(128, (n + 127) // 128 * 128) for n in segs)
                extra = {"mix": m, "segs": segs, "nchunks": G.wy_num_chunks(T, ns), "control_buckets_tokens": ctrl,
                         "layout": "packed" if ns > 1 else "aligned"}
                step()
                cp, sp = G.new_state_pools(2 + ns, dims, "cpu")
                cp.normal_(generator=gen)
                sp.normal_(generator=gen).mul_(0.02)
                L = torch.tensor(segs, dtype=torch.int64)
                sl = torch.arange(2, 2 + ns, dtype=torch.int64)
                em.time("gdn_prefill_varlen", "nki_wy", "prefill", T, ns, tp,
                        lambda x, c, s, ln, sl_: G.gdn_prefill_varlen(x, wd, c, s, ln, sl_, dims),
                        x, cp.to(dev), sp.to(dev), L.to(dev), sl.to(dev), extra={**extra, "pad_side": "x"})
                if ns > 1:
                    step()
                    em.time("gdn_prefill_varlen", "nki_wy", "prefill", T, ns, tp,
                            lambda x, c, s, ln, sl_: G.gdn_prefill_varlen(x, wd, c, s, ln, sl_, dims, pad_side="y"),
                            x, cp.to(dev), sp.to(dev), L.to(dev), sl.to(dev), extra={**extra, "pad_side": "y"})
                # the kernel alone, inputs as the mixer builds them (precomputed on the host)
                step()
                kargs, _ = G.wy_kernel_inputs(x_c, wc, cp.clone(), sp.clone(), L, sl, dims)
                kd = [a.contiguous().to(dev) for a in kargs]
                k = G._wy_kernel()

                def kern(*a, k=k):
                    return k[G.WY_GRID](*a)

                em.time("gdn_wy_kernel", "nki_wy", "prefill", T, ns, tp, kern, *kd, extra=extra)
                if m == "1":
                    step()
                    em.time("gdn_wy_in_proj", "torch", "prefill", T, 1, tp, lambda x: torch.matmul(wd["qkvzba"], x.t()),
                            x, extra={"layout": "aligned"})
                    pad = torch.nn.functional.pad
                    wq = wd["qkvzba"]
                    for name, f in (("packed_x_T+256", lambda x: torch.matmul(wq, pad(x, (0, 0, 128, 128)).t())),
                                    ("packed_y_T+256", lambda x: pad(torch.matmul(wq, x.t()), (128, 128))),
                                    ("x_T+131", lambda x: torch.matmul(wq, pad(x, (0, 0, 3, 128)).t())),
                                    ("x_T+512", lambda x: torch.matmul(wq, pad(x, (0, 0, 256, 256)).t()))):
                        step()
                        em.time("gdn_wy_in_proj", "torch", "prefill", T, 1, tp, f, x, extra={"layout": name})
                    step()
                    yh = (torch.randn(T, dims.hv * dims.dv, generator=gen) * 0.5).bfloat16().to(dev)
                    em.time("gdn_wy_out_proj", "torch", "prefill", T, 1, tp,
                            lambda y: torch.nn.functional.linear(y, wd["out"]), yh)
    faulthandler.cancel_dump_traceback_later()
    summarize(args.out)


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    ctl = {(r["tp"], r["tokens"]): r.get("device_ms") for r in rows if r.get("kind") == "gdn_prefill_mixer"}
    print("\n| tp | T | mix | pad | fused mixer device ms | kernel alone ms | today's nki (per-segment buckets) ms "
          "| ratio |")
    print("|---|---|---|---|---|---|---|---|")
    kern = {(r["tp"], r["tokens"], r.get("mix")): r.get("device_ms") for r in rows if r.get("kind") == "gdn_wy_kernel"}
    for r in rows:
        if r.get("kind") != "gdn_prefill_varlen":
            continue
        tp, T, m = r["tp"], r["tokens"], r.get("mix")
        segs = r.get("segs", [])
        try:
            c = sum(ctl[(tp, max(128, (n + 127) // 128 * 128))] for n in segs)
        except (KeyError, TypeError):
            c = None
        f = r.get("device_ms")
        ratio = f"{f / c:.2f}" if f and c else "-"
        k = kern.get((tp, T, m))
        print(f"| {tp} | {T} | {m} | {r.get('pad_side', '-')} | {f} | {k} | {c} | {ratio} |")


if __name__ == "__main__":
    main()
