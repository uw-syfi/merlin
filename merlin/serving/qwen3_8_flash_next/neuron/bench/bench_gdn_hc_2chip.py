"""GDN decode mixer and HC mix timings at the 2-chip replica's per-rank shapes (TP8: 2 K / 6 V GDN heads per rank),
and the on-device self-tests of the fused kernels at the largest of those shapes.

Run as a vibesys command job on 8 cores (two chips): the GDN family runs on the first granted core, the HC family on
the first core of the second chip (the two timing processes never share HBM). Each family process runs one region at a
time; rows go to $VIBESYS_ARTIFACTS_DIR/gdn_hc_2chip_<family>.jsonl, the first ("sources") with the SHA-256 of the
kernel modules as imported.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_hc_2chip [--families gdn,hc] [--iters 30]

GDN rows: one `gdn.gdn_decode` region (in_proj GEMM .. out_proj GEMM, state pools read and written by slot) at B = 16
requests x L = 1 / 2 / 4 tokens (1 + MTP draft tokens), per impl and conv-state pool dtype (bf16 = profiles A/B/X,
fp32 = the AgentX contract). Synthetic weights of the real shapes (TP8 rank-0 shard), fp32 ssm pool. HC rows:
`hc_mix` (with inject), `hc_combine_mix` and the final mix at N rows per rank, impl torch and nki_fused, synthetic
BF16 weights of the real shapes; `hidden` < 2560 rows time the nki_fused mix with proportionally fewer weight bytes
(the weight-read slope for the HC weight-placement decision). Timing: `runtime.device_bench` (NRT system trace,
median device ms over `iters` calls).

--hc-sets (base, prefill, slope) / --gdn-L narrow the cases.

No instruction-level profiles. An earlier --profile here (the runtime's device-profile inspection, then
`neuron-explorer capture` with NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1) left 2,554,331,136 B of `notifications` device
memory per profiled core after the process exited (job j49). No process held it, and every later job on those devices
was refused until they were reset. The timings above use only the runtime's system profile.

Safeguards: each family process compiles with its working directory in a fresh temp directory (neuronx-cc writes its
log there) and beats a heartbeat per stage; the parent kills the group and exits non-zero when no stage made progress
for --stall-s seconds, printing the last stage. A self-test mismatch or a failing case exits non-zero (after every
row is written).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path

CORES_PER_CHIP = 4  # LNC2 logical cores per Trainium2 chip
TP = 8
GDN_B = 16
GDN_L = (1, 2, 4)
HC_ROWS = (2, 4, 8, 16, 32, 64)
HC_SLOPE_HIDDEN = (256, 512, 768, 1280)  # with 2560: the nki_fused mix's time against its weight bytes
HC_PREFILL_ROWS = (512, 2048)  # prefill chunk rows: the cost of every rank mixing every row (replicated HC)
HC_SETS = ("base", "prefill", "slope")


def _cores() -> list[int]:
    out: list[int] = []
    for part in os.environ.get("NEURON_RT_VISIBLE_CORES", "0").split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return sorted(out)


def _out_dir() -> Path:
    d = Path(os.environ.get("VIBESYS_ARTIFACTS_DIR") or "bench_out")
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Beat:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        self.path.write_text(f"{time.time():.0f} {msg}\n")
        print(f"[{self.path.name}] {msg}", flush=True)


def _emit(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print("ROW " + json.dumps(row, default=str), flush=True)


def _err(e) -> str:
    return f"{type(e).__name__}: {str(e)[:400]}"


# ----------------------------------------------------------------------------------------------------- GDN cases
def _gdn_weights(seed=0, H=2560, hk=16, hv=48, d=128):
    import torch

    g = torch.Generator().manual_seed(seed)

    def rn(*s, sc):
        return (torch.randn(*s, generator=g) * sc).bfloat16()

    C = (2 * hk + hv) * d
    return {"qkv": rn(C, H, sc=H ** -0.5), "z": rn(hv * d, H, sc=H ** -0.5), "b": rn(hv, H, sc=H ** -0.5),
            "a": rn(hv, H, sc=H ** -0.5), "conv": rn(C, 4, sc=0.3),
            "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1), "dt_bias": torch.randn(hv, generator=g) * 0.5,
            "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(), "out": rn(H, hv * d, sc=(hv * d) ** -0.5)}


class GdnFamily:
    name = "gdn"

    def __init__(self, args):
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

        self.torch, self.G, self.args = torch, G, args
        self.dev = rt.device(0)
        self.dims = G.gdn_dims(tp=TP)
        self.impls = [i for i in ("torch", "nki_fused2") if i in G.IMPLS["gdn_decode"]]
        self.w = G.prepare_gdn_weights(G.shard_gdn_weights(_gdn_weights(), 0, TP), self.dev, impls=tuple(self.impls))

    def self_tests(self):
        """nki_fused2 vs torch at the largest step this profile runs (B 16 x L 4), each conv-pool dtype."""
        torch, G = self.torch, self.G
        for cd in self.args.conv_dtypes:
            base = dict(family="gdn", op="self_test", impl="nki_fused2", B=GDN_B, L=max(GDN_L), conv=cd)
            dt = torch.float32 if cd == "fp32" else torch.bfloat16
            yield base, lambda dt=dt: G.fused2_self_test(self.w, self.dims, self.dev, B=GDN_B, L=max(GDN_L),
                                                         conv_dtype=dt)

    def cases(self):
        torch, G, dims, dev = self.torch, self.G, self.dims, self.dev
        g = torch.Generator().manual_seed(0)
        for L in self.args.gdn_L:
            B = GDN_B
            S = 1 + B + B * L
            slots = torch.arange(1, B + 1)
            oslots = torch.arange(B + 1, S).reshape(B, L)
            x = torch.randn(B, L, dims.hidden, generator=g).bfloat16()
            for cd in self.args.conv_dtypes:
                for impl in self.impls:
                    cp, sp = G.new_state_pools(S, dims, "cpu", torch.float32 if cd == "fp32" else torch.bfloat16)
                    cp.copy_(torch.randn(cp.shape, generator=g).bfloat16().to(cp.dtype))
                    sp.normal_(generator=g).mul_(0.02)

                    def fn(x, c, s, sl, osl, impl=impl):
                        return G.gdn_decode(x, self.w, c, s, sl, osl, dims, impl=impl)

                    a = (x.to(dev), cp.to(dev), sp.to(dev), slots.to(dev), oslots.to(dev))
                    yield dict(family="gdn", op="gdn_decode", impl=impl, conv=cd, B=B, L=L, rows=B * L, tp=TP), fn, a


# ----------------------------------------------------------------------------------------------------- HC cases
def _hc_weights(H, final, seed=0):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

    g = torch.Generator().manual_seed(seed)
    D = hcn.HC * H
    w = {"norm": torch.randn(D, generator=g) * 0.1, "down": torch.randn(hcn.RANK, D, generator=g) * 0.02,
         "up": torch.randn(D, hcn.RANK, generator=g) * 0.02,
         "inject": None if final else torch.randn(hcn.HC, D, generator=g) * 0.02}
    return hcn.shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})


class HcFamily:
    name = "hc"

    def __init__(self, args):
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import head
        from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

        self.torch, self.hcn, self.args = torch, hcn, args
        self.dev = rt.device(0)
        self.W = {}
        for H in (hcn.HIDDEN,) + HC_SLOPE_HIDDEN:
            for final in (False, True):
                w = _hc_weights(H, final)
                self.W[(H, final, "torch")] = hcn.to_device(w, self.dev)
                self.W[(H, final, "nki_fused")] = hcn.to_device(hcn.prep_nki(w, head.lnc()), self.dev)

    def self_tests(self):
        # 1 / 16: the AgentX replica's smallest / largest decode step; 64: 16 x 4 (MTP); 130: a partial second row
        # tile; 2048: its largest prefill chunk (HC replicated: every rank mixes every row)
        rows = (1, 16, 64, 130, 2048)
        yield (dict(family="hc", op="self_test", impl="nki_fused", rows=list(rows)),
               lambda: self.hcn.nki_self_test(self.dev, self.hcn.HIDDEN, rows=rows))

    def cases(self):
        torch, hcn, dev = self.torch, self.hcn, self.dev
        g = torch.Generator().manual_seed(1)
        combine_mix_torch = hcn.make_combine_mix(hcn.hc_mix_torch)
        H = hcn.HIDDEN
        sets = self.args.hc_sets
        impls = ["torch", "nki_fused"] if "base" in sets else []
        for N in HC_ROWS:
            x = (torch.randn(N, hcn.HC * H, generator=g) * 0.5).bfloat16().to(dev)
            y = (torch.randn(N, H, generator=g) * 0.5).bfloat16().to(dev)
            ij = torch.randn(N, hcn.HC, generator=g).bfloat16().to(dev)
            for impl in impls:
                wm, wf = self.W[(H, False, impl)], self.W[(H, True, impl)]
                if impl == "torch":
                    cases = {
                        "hc_mix": (lambda x, w=wm: hcn.call_mix(hcn.hc_mix_torch, x, w), (x,)),
                        "hc_combine_mix": (lambda s, y, i, w=wm: combine_mix_torch(
                            s, y, i, w["norm"], w["down"], w["up"], w["inject"]), (x, y, ij)),
                        "hc_mix_final": (lambda x, w=wf: hcn.call_mix(hcn.hc_mix_torch, x, w)[0], (x,)),
                    }
                else:
                    cases = {
                        "hc_mix": (lambda x, w=wm: hcn.hc_mix_nki(x, w), (x,)),
                        "hc_combine_mix": (lambda s, y, i, w=wm: hcn.hc_combine_mix_nki(s, y, i, w), (x, y, ij)),
                        "hc_mix_final": (lambda x, w=wf: hcn.hc_mix_nki(x, w)[0], (x,)),
                    }
                for op, (fn, a) in cases.items():
                    yield dict(family="hc", op=op, impl=impl, rows=N, hidden=H), fn, a
        for N in HC_PREFILL_ROWS if "prefill" in sets else ():
            x = (torch.randn(N, hcn.HC * H, generator=g) * 0.5).bfloat16().to(dev)
            y = (torch.randn(N, H, generator=g) * 0.5).bfloat16().to(dev)
            ij = torch.randn(N, hcn.HC, generator=g).bfloat16().to(dev)
            wt, wn = self.W[(H, False, "torch")], self.W[(H, False, "nki_fused")]
            yield (dict(family="hc", op="hc_combine_mix", impl="torch", rows=N, hidden=H),
                   lambda s, y, i, w=wt: combine_mix_torch(s, y, i, w["norm"], w["down"], w["up"], w["inject"]),
                   (x, y, ij))
            yield (dict(family="hc", op="hc_combine_mix", impl="nki_fused", rows=N, hidden=H),
                   lambda s, y, i, w=wn: hcn.hc_combine_mix_nki(s, y, i, w), (x, y, ij))
        # weight-read slope of the nki_fused mix (same rows, smaller hidden = proportionally fewer weight bytes)
        for Hs in HC_SLOPE_HIDDEN if "slope" in sets else ():
            for N in (2, 16):
                x = (torch.randn(N, hcn.HC * Hs, generator=g) * 0.5).bfloat16().to(dev)
                w = self.W[(Hs, False, "nki_fused")]
                yield (dict(family="hc", op="hc_mix", impl="nki_fused", rows=N, hidden=Hs),
                       lambda x, w=w: hcn.hc_mix_nki(x, w), (x,))


FAMILIES = {"gdn": GdnFamily, "hc": HcFamily}


# ----------------------------------------------------------------------------------------------------- running
def _time_region(fn, args, iters, beat, label):
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    beat(f"compile {label}")
    f = rt.compile(fn)
    t0 = time.time()
    rt.wait(f(*args))
    first = time.time() - t0
    beat(f"time {label}")
    wall = rt.bench(f, *args, iters=iters, warm=3)
    dev = rt.device_bench(f, *args, iters=iters)
    shutil.rmtree(dev["prof_dir"], ignore_errors=True)
    return dict(device_ms=dev["total_median_ms"], device_p90_ms=dev["p90_ms"], launches=len(dev["neffs"]),
                wall_latency_ms=wall.latency_ms, wall_pipelined_ms=wall.pipelined_ms, first_call_s=round(first, 1))


def _sources() -> dict:
    """SHA-256 of the kernel modules and their wrappers as imported (the NKI trace cache keys on the entry
    function's source only: these name the kernels that actually ran)."""
    import hashlib

    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn, gdn_decode_nki, hc_nki, hyperconnection

    return {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (hc_nki, hyperconnection, gdn_decode_nki, gdn)}


def _run_family(name, args, beat) -> int:
    out = _out_dir() / f"gdn_hc_2chip_{name}.jsonl"
    beat(f"{name} setup")
    _emit(out, dict(family=name, op="sources", **_sources()))
    fam = FAMILIES[name](args)
    bad = []
    for base, test in fam.self_tests():
        beat(f"self-test {base}")
        row = dict(base)
        try:
            res = test()
            if name == "hc":  # per-output rel errors: keep the worst
                res = dict(max_rel=max(res.values()), n=len(res))
            row.update(res)
        except Exception as e:  # noqa: BLE001 - recorded, and fails the job after the timings
            traceback.print_exc()
            row["error"] = _err(e)
            bad.append(str(base))
        _emit(out, row)
    for base, fn, a in fam.cases():
        label = " ".join(f"{k}={v}" for k, v in base.items())
        row = dict(base)
        try:
            row.update(_time_region(fn, a, args.iters, beat, label))
        except Exception as e:  # noqa: BLE001 - one failing case must not hide the others
            traceback.print_exc()
            row["error"] = _err(e)
            bad.append(label)
        _emit(out, row)
    if bad:
        print(f"FAILED {name}: {bad}", flush=True)
    return 1 if bad else 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _family_entry(name, core, hb, args, comm_port):
    # one core per process; the runtime will not load a NEFF (even a single-core one) without a root comm id
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port}"
    os.chdir(tempfile.mkdtemp(prefix=f"bench_{name}_"))  # neuronx-cc writes its log into the working directory
    beat = _Beat(Path(hb))
    beat(f"start {name} on core {core}")
    rc = _run_family(name, args, beat)
    beat(f"done {name} rc={rc}")
    sys.exit(rc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="gdn,hc")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--conv-dtypes", default="bf16,fp32")
    ap.add_argument("--gdn-L", default=",".join(map(str, GDN_L)), help="GDN tokens per request to time")
    ap.add_argument("--hc-sets", default=",".join(HC_SETS), help=f"HC case sets among {HC_SETS}")
    ap.add_argument("--stall-s", type=float, default=1200.0, help="no stage progress for this long: exit non-zero")
    args = ap.parse_args()
    args.conv_dtypes = [c for c in args.conv_dtypes.split(",") if c]
    args.gdn_L = [int(v) for v in args.gdn_L.split(",") if v]
    args.hc_sets = [v for v in args.hc_sets.split(",") if v]
    families = [f for f in args.families.split(",") if f]
    cores = _cores()
    # one process per chip, so the two families never share HBM bandwidth
    picks = [cores[0]] + [c for c in cores if c // CORES_PER_CHIP != cores[0] // CORES_PER_CHIP][:1]
    if len(picks) < len(families):
        picks = cores[: len(families)]
    hb_dir = Path(tempfile.mkdtemp(prefix="bench_hb_"))
    ctx = mp.get_context("spawn")
    procs = {}
    for fam, core in zip(families, picks):
        p = ctx.Process(target=_family_entry, args=(fam, core, str(hb_dir / fam), args, _free_port()))
        p.start()
        procs[fam] = p
    print(f"families {families} on cores {picks[:len(families)]} (granted {cores})", flush=True)
    while any(p.exitcode is None for p in procs.values()):
        time.sleep(5)
        live = [f for f in hb_dir.iterdir() if f.is_file() and procs[f.name].exitcode is None]
        if live and time.time() - max(f.stat().st_mtime for f in live) > args.stall_s:
            print(f"STALL: no progress for {args.stall_s:.0f} s; last stage per family:", flush=True)
            for f in hb_dir.iterdir():
                print(f"  {f.name}: {f.read_text().strip()}", flush=True)
            for p in procs.values():
                if p.exitcode is None:
                    p.kill()
            return 124
    rc = 0
    for fam, p in procs.items():
        print(f"family {fam} exit {p.exitcode}", flush=True)
        rc = rc or p.exitcode or 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
