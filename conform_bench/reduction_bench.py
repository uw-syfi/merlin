"""NOT FOR MERGE. Cost of fp32 accumulation in the MoE reductions, at the served C32 shapes.

    python conform_bench/reduction_bench.py                  # 64 ranks, inside a device job
    python conform_bench/reduction_bench.py --compile-only   # neuronx-cc on every region, no device
    python conform_bench/reduction_bench.py --cpu --ranks 4 --rounds 2 --n-sync 1 --n-pipe 2   # the whole run on small
                                        # shapes: gloo, kernels in the NKI simulator, a stub in place of the compiler

Arms, one compiled region each, on layout TP16 x DP4 x EP64 with packed E4M1 experts (synthetic weights, rank-specific
routing through the real router):
  prefill_new / prefill_bf16      `moe_prefill_dense_rows_body` at 1,024 rows per group; `_bf16` is the form before
                                  fp32 accumulation: bf16 planes, bf16 plane sum, bf16 reduce-scatter
  dense_new / dense_bf16          `moe_prefill_dense_body`, the same layer on full rows (steps that also hold decode rows)
  decode{8,16,32}_new / _bf16     `moe_decode_kl_body` at 8 / 16 / 32 rows per group, with a bf16 world reduction
  decode{8,32}_dge                the new form without `dge_mode=none` on the static DMAs of the decode kernels
Every `_new` output is compared with a `_ref` arm that all-gathers the 64 partials and adds them locally in fp32. The
prefill reference runs the first 64 rows of each group, which must come out the same as inside the 1,024-row step.
Whether the collectives themselves accumulate in fp32 is fp32_probe.py's question.
Exit code 4 when an output is off.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import importlib.util
import json
import math
import os
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.update(ERGO_MOE_DECODE_1PASS="1", ERGO_MOE_DECODE_MAX_ROWS="32")  # C32's, read at import

LAYOUT = "v1cpsg8-c32-e4m1-s2000"
ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "merlin/serving/ergo/neuron/ops"
ENGINE = ROOT / "merlin/serving/ergo/neuron/engine"
sys.path.insert(0, str(ROOT))
DECODE_ROWS = (8, 16, 32)
REF_ROWS = 64  # prefill reference (all 64 partials of 1,024 rows per group would not fit)
OUT_REL = 2e-3

BF16_KERNEL = (("H), dtype=f32, buffer=nl.shared_hbm)\n        o_row", "H), dtype=bf16, buffer=nl.shared_hbm)\n        o_row"),
               ("        zt = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)",
                "        zt = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)"))
BF16_BODY = (  # two bf16 planes, their bf16 sum, a bf16 world reduction
    ("def _rows(", """def _planes_bf16(planes, T, h, sh_up_T, sh_down):
    pv = planes.view(2, T + 1, -1)
    return torch.cat([pv[0, :T] + pv[1, :T], _shared(h, sh_up_T, sh_down)], dim=-1)


def _rows("""),
    (" shared=_shared(h, sh_up_T, sh_down),", ""),
    ("f = red(both, _rows(n, eps))", "f = _rows(n, eps)(red(_planes_bf16(both, T, h, sh_up_T, sh_down)).float())"),
    ("rs_world(both)", "rs_world(_planes_bf16(both, T, h, sh_up_T, sh_down)).float()"),
    ("f = red(torch.cat([routed.float(), _shared(h, sh_up_T, sh_down).float()], dim=-1), _rows(n, eps))",
     "f = _rows(n, eps)(red(torch.cat([routed.to(torch.bfloat16), _shared(h, sh_up_T, sh_down)], dim=-1)).float())"),
    ('MD._kern("ep_prefill")', 'MD._kern("ep_prefill_bf16")'))
DGE_KERNEL = ((", dge_mode=nisa.dge_mode.none", ""),)


class CpuCompiler:
    """--cpu: stands in for the compiler. As with the real one a region called inside `precompile()` is only recorded and
    returns a placeholder (one rank alone must not run its collectives); outside it runs."""
    def __init__(self):
        self.scope, self.queued = False, []

    @contextlib.contextmanager
    def native_precompile(self):
        self.scope = True
        try:
            yield
        finally:
            self.scope = False

    def compile(self, fn):
        import torch

        def region(*a, **k):
            if self.scope:
                self.queued.append(getattr(fn, "__name__", "region"))
                return torch.empty(0)
            return fn(*a, **k)
        return region


CPU = CpuCompiler()


def layout(args):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS, LayoutConfig
    if args.ranks == 64:
        return PRESETS[LAYOUT]
    n = args.ranks  # (two DP groups)
    return LayoutConfig(name=f"cpu{n}", replicas=1, attn_tp=n // 2, attn_dp=2, moe_ep=n, dense_tp=n, lm_tp=n, cores=n)


VARIANTS = {"moe_prefill_bf16": (OPS / "moe_prefill_nki.py", BF16_KERNEL), "moe_ep_dge": (OPS / "moe_ep_nki.py", DGE_KERNEL),
            "moe_router_dge": (OPS / "moe_router_nki.py", DGE_KERNEL),
            "moe_kl_bf16": (ENGINE / "moe_kl.py", BF16_BODY), "moe_kl_dge": (ENGINE / "moe_kl.py", ())}


def prepare(args) -> None:
    """Write every module of VARIANTS into args.kernel_dir: once, by the launcher, before any rank starts. (The ranks
    wrote the same files themselves before, and one imported a file that another had just truncated.)"""
    for name, (path, edits) in VARIANTS.items():
        src = path.read_text()
        for old, new in edits:
            if old not in src:
                raise RuntimeError(f"{path.name} changed: {old!r} not found")
            src = src.replace(old, new)
        tmp = Path(args.kernel_dir) / f".{name}.tmp"
        tmp.write_text(src)
        os.replace(tmp, Path(args.kernel_dir) / f"{name}.py")


def variant(name: str, directory: str):
    """The module `name` of VARIANTS, from the file `prepare` wrote (NKI reads kernel sources from files)."""
    path, f = VARIANTS[name][0], Path(directory) / f"{name}.py"
    package = f"merlin.serving.ergo.neuron.{path.parent.name}"
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Bench:
    def __init__(self, rank, args, coll, lay, dev):
        import torch
        from merlin.serving.ergo.neuron import runtime
        from merlin.serving.ergo.neuron.engine import moe_kl
        from merlin.serving.ergo.neuron.engine.neuron_ops import Coll
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        self.torch, self.rank, self.coll, self.lay, self.dev = torch, rank, coll, lay, dev
        self.small = args.ranks < 64
        self.H, self.I, self.E = (2048, 256, 16) if self.small else (8192, 4096, 256)
        self.world, self.tp, self.dp = lay.world, lay.attn_tp, lay.attn_dp
        self.E_L = self.E // self.world
        self.g, _, self.t = lay.attn_coords(rank)
        MD.build_kernels()
        d = args.kernel_dir
        kern = {"ep_prefill_bf16": variant("moe_prefill_bf16", d).moe_ep_prefill,
                "ep_decode_dge": variant("moe_ep_dge", d).moe_ep_decode,
                "router_dge": variant("moe_router_dge", d).ergo_router}
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        for k, f in kern.items():
            MD._K[k] = wrap_nki(nki.jit(f))
        self.kl = {"new": moe_kl, "bf16": variant("moe_kl_bf16", d), "dge": variant("moe_kl_dge", d)}

        class Bf16Coll(Coll):  # the served class refuses bf16 sums
            _fp32 = staticmethod(lambda t: None)
        old = Bf16Coll.__new__(Bf16Coll)
        old.__dict__.update(coll.__dict__)
        self.colls = {"new": coll, "dge": coll, "bf16": old}
        self.compile = CPU.compile if args.cpu else runtime.compile
        if args.start_only:
            return
        self._weights()
        self.fns, self.inputs = {}, {}

    def _weights(self):
        torch = self.torch
        from merlin.serving.ergo.neuron.ops import moe_device as MD, moe_e4m1
        from merlin.serving.ergo.neuron.ops.moe_tables_nki import local_rep
        H, I, E, E_L = self.H, self.I, self.E, self.E_L
        g = torch.Generator().manual_seed(7)

        def fp8(*s):
            u8 = (torch.randn(*s, generator=g) * 40).clamp(-192, 192).to(torch.float8_e4m3fn).view(torch.uint8)
            return moe_e4m1.round_e4m1_u8(u8).view(torch.float8_e4m3fn)
        pow2 = lambda *s, lo: torch.exp2(torch.randint(lo, lo + 5, s, generator=g).float())  # noqa: E731
        up, down = fp8(E_L, H, I), fp8(E_L, I, H)
        us, ds = pow2(E_L, I, lo=-14), pow2(E_L, H, lo=-12)
        nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
        self.gate = torch.randn(H, E, generator=torch.Generator().manual_seed(5)) * H ** -0.5
        moe_e4m1.ENABLED = True
        L = MD.ep_layer_weights(up, us, down, ds, nw, self.gate.to(torch.bfloat16), torch.zeros(E), list(range(E_L)))
        L["local"] = torch.arange(self.rank * E_L, (self.rank + 1) * E_L)
        L["local_rep"] = local_rep(L["local"])
        self.L = {k: v.to(self.dev) if isinstance(v, torch.Tensor) else v for k, v in L.items()}
        gs = torch.Generator().manual_seed(100 + self.rank)
        FS = 16384 // self.world
        self.sh = tuple((torch.randn(FS, H, generator=gs) * c).to(torch.bfloat16).to(self.dev)
                        for c in (H ** -0.5, 0.02))
        self.n = {k: torch.ones(H).to(self.dev)
                  for k in ("post_attention_norm", "ffn_norm", "shared_norm", "post_ffn_norm")}
        self.n.update({k: torch.zeros(H).to(self.dev) for k in ("post_attention_residual", "post_ffn_residual")})
        self.n["router_bias"] = torch.zeros(E).to(self.dev)

    def rows(self, R: int) -> int:
        """--ranks < 64: fewer prefill rows (the arms keep their names)."""
        return min(R, 256) if self.small else R

    def make_input(self, R: int):
        torch = self.torch
        if R not in self.inputs:
            g = torch.Generator().manual_seed(1000 + self.g)
            x = torch.randn(1024, self.H, generator=g)[:R].contiguous()  # (every R: a prefix of the same rows)
            Rl = max(1, R // self.tp)
            self.inputs[R] = dict(
                x=x.to(self.dev), a=x.to(self.dev), al=x[self.t * Rl:(self.t + 1) * Rl].contiguous().to(self.dev),
                rmask=torch.ones(R, 1).to(self.dev), rm_all=torch.ones(self.dp * R, 1).to(self.dev),
                tsel=torch.arange(self.t * Rl, (self.t + 1) * Rl, dtype=torch.long).to(self.dev))
        return self.inputs[R]

    def own(self, lo: int, n: int):
        """This rank's rows as a tensor: numbers in the region would make a different graph on every rank, 64 compiles."""
        return self.torch.arange(lo, lo + n, dtype=self.torch.long).to(self.dev)

    def arm(self, kind: str, form: str, R: int):
        """The served layer body of `kind` in one compiled region -> a call without arguments."""
        R = self.rows(R)
        from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
        ref = form == "ref"
        i, kl, coll, L, n = self.make_input(R), self.kl["new" if ref else form], self.coll, self.L, self.n
        coll = self.colls.get(form, coll)
        kw = dict(top_k=8, scaling=math.sqrt(8.0), rm_all=i["rm_all"])
        if kind == "prefill":
            f = self.compile(kl.moe_prefill_dense_rows_body)
            W, _ = prefill_capacity_static(self.dp * R, self.E_L, self.lay.moe_ep, 1)
            p = functools.partial
            ag, rs, tp = p(coll.ag, name="world"), p(coll.rs, name="world"), p(coll.ag, name="attn_tp")
            if ref:
                Rl = R // self.tp
                own = self.own((self.g * self.tp + self.t) * Rl, Rl)
                rs = lambda t: self._gather_sum(t).index_select(0, own)  # noqa: E731
            return lambda: f(i["x"], i["al"], n, L["gate_b"], i["rmask"], L, *self.sh, W=W, tsel=i["tsel"],
                             ag_world=ag, rs_world=rs, ag_tp=tp, **kw)
        dense = kind == "dense"
        if dense:
            kw["W"] = prefill_capacity_static(self.dp * R, self.E_L, self.lay.moe_ep, 1)[0]
        f = self.compile(kl.moe_prefill_dense_body if dense else kl.moe_decode_kl_body)
        no_gate = self.torch.zeros(1).to(self.dev)  # (the served placeholder: the router is rebuilt from gate_b)
        own = self.own(self.g * R, R)
        red = (lambda t, then: then(self._gather_sum(t).index_select(0, own))) if ref else coll.red
        call = lambda: f(i["x"], i["a"], n, no_gate, i["rmask"], L, *self.sh, gath=coll.gath, red=red, **kw)  # noqa: E731
        return self._with_dge(call) if form == "dge" else call

    @staticmethod
    def _with_dge(call):
        from merlin.serving.ergo.neuron.ops import moe_device as MD

        def run():
            kept = {k: MD._K[k] for k in ("ep_decode", "router")}
            MD._K.update({k: MD._K[k + "_dge"] for k in kept})
            try:
                return call()
            finally:
                MD._K.update(kept)
        return run

    def _gather_sum(self, t):
        return self.coll.ag(t, "world").view(self.world, *t.shape).sum(0)


ARMS = [(k, f, 1024) for k in ("prefill", "dense") for f in ("new", "bf16")] + \
    [("decode", f, R) for R in DECODE_ROWS for f in ("new", "bf16")] + [("decode", "dge", R) for R in (8, 32)]
REFS = [(k, "ref", REF_ROWS) for k in ("prefill", "dense")] + [("decode", "ref", R) for R in DECODE_ROWS]


def arm_name(a) -> str:
    return f"{a[0]}{a[2]}_{a[1]}"


def times(fn, n_sync: int, n_pipe: int):
    """(ms per call read back each time, ms per call back to back)."""
    from merlin.serving.ergo.neuron.runtime import wait
    ts = []
    for _ in range(n_sync):
        t = time.perf_counter()
        wait(fn())
        ts.append((time.perf_counter() - t) * 1e3)
    q, t = [], time.perf_counter()
    for _ in range(n_pipe):
        q.append(fn())
        if len(q) > 4:
            wait(q.pop(0))
    wait(q[-1])
    return statistics.median(ts), (time.perf_counter() - t) * 1e3 / n_pipe


def rel(a, b) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


def precompile(rank, thunks, beat, cpu: bool = False) -> None:
    """Rank i compiles region i without running it, all at once (as warm-up's phase A); then every rank finds it cached."""
    import torch
    import torch.distributed as dist
    from libtorch_neuronx_lite.compile.native_backend import native_precompile
    if cpu:
        native_precompile, before = CPU.native_precompile, len(CPU.queued)
    beat("precompile")
    if rank < len(thunks):
        with native_precompile():
            thunks[rank]()
        if cpu and len(CPU.queued) != before + 1:
            raise RuntimeError(f"rank {rank}'s precompile reached the compiler {len(CPU.queued) - before} times, not once")
    dist.all_reduce(torch.zeros(1))


def run_rank(b: Bench, args, log, beat) -> dict:
    import torch
    import torch.distributed as dist
    failed, out = [], {}

    def worst(v: float) -> float:
        t = torch.tensor([v if math.isfinite(v) else 1e30], dtype=torch.float64)
        every = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(every, t)
        return float(max(every))
    precompile(b.rank, [lambda a=a: b.arm(*a)() for a in ARMS + REFS], beat, args.cpu)
    fns = {}
    for a in ARMS + REFS:
        beat(f"first call {arm_name(a)}")
        t = time.time()
        fns[a] = b.arm(*a)
        out[a] = fns[a]().cpu().float()  # (an eager cast on the device fails)
        log(f"{arm_name(a)} first call {time.time() - t:.1f} s")
    checks = {}
    for a in ARMS:
        kind, form, R = a
        r = (kind, "ref", R if kind == "decode" else REF_ROWS)
        checks[arm_name(a)] = worst(rel(out[a][:out[r].shape[0]], out[r]))
        log(f"CHECK {arm_name(a)} rel {checks[arm_name(a)]:.2e} against {arm_name(r)}")
        if form != "bf16" and not checks[arm_name(a)] < OUT_REL:
            failed.append(f"{arm_name(a)} is off by {checks[arm_name(a)]:.2e}")
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_self_test
    beat("prefill self-test")
    selft = worst(prefill_self_test(b.L, b.dev, 384 if b.small else 4096, tol=math.inf))
    log(f"SELF-TEST prefill kernel: worst relative error over 64 ranks {selft:.2e}; on the simulator 1.3e-4, and "
        f"1.7e-3 with one BF16 rounding")
    ms = {a: [] for a in ARMS}
    for k in range(args.rounds):
        for a in ARMS if k % 2 == 0 else ARMS[::-1]:
            beat(f"round {k} {arm_name(a)}")
            dist.all_reduce(torch.zeros(1))
            ms[a].append(times(fns[a], args.n_sync, args.n_pipe))
    rows = [dict(arm=arm_name(a), sync_ms=statistics.median(v[0] for v in ms[a]),
                 pipe_ms=statistics.median(v[1] for v in ms[a]), pipe_min=min(v[1] for v in ms[a]),
                 pipe_max=max(v[1] for v in ms[a]), rel_to_ref=checks[arm_name(a)]) for a in ARMS]
    return dict(rows=rows, prefill_self_test=selft, failed=failed)


def run(rank, args, coll, lay, dev, log, beat) -> dict:
    b = Bench(rank, args, coll, lay, dev)
    if args.start_only:
        return dict(rows=[], failed=[])
    return run_rank(b, args, log, beat)


def regions(args, coll, lay, dev) -> list:
    """(name, thunk -> compiled region call) of everything `run` launches, for --compile-only."""
    b = Bench(args.rank, args, coll, lay, dev)
    return [(arm_name(a), functools.partial(b.arm, *a)) for a in ARMS + REFS]


PEER_LOST = ("Connection closed by peer", "Connection reset", "connectFullMesh", "Broken pipe", "Socket closed",
             "recvValue failed", "Connection refused", "DistNetworkError")  # another rank left first


def _record(args, rank: int, at: str, code: int, error: str, detail: str) -> None:
    """A rank's first error, for the launcher to print once every rank is gone (`report`)."""
    f = Path(args.err_dir, f"rank{rank:02d}.json")
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(rank=rank, t=time.time(), at=at, code=code, error=error, detail=detail)))
        os.replace(tmp, f)


def _start(rank: int, port: int, cores: list, args):
    """What the served engine does before it builds a rank (runner._rank_setup), in its order: environment, torch, the
    gloo group, the backend import (it names the "neuron" device), one tensor to the device and back. -> device."""
    os.environ.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(cores[rank]),
                      NEURON_RT_DISABLE_EXECUTION_BARRIER="1")
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "300")  # (served: 1800; here below --stall-s, to get its message)
    os.environ.setdefault("NEURON_PARALLEL_COMPILE_WORKERS", str(max(2, (os.cpu_count() or 8) // 64)))  # warmup.py's
    if args.cpu and args.ranks < 64:  # NKI kernels run in its simulator
        os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1 if args.cpu else 2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401
    dev = torch.device("neuron:0")  # (with --cpu too: this line failed on the device only, ergo-bringup j6)
    from merlin.serving.ergo.neuron.engine.warmup import pin_compiler_env
    pin_compiler_env()  # before the first compile, whichever that is
    if args.cpu:
        return torch.device("cpu")
    torch.zeros(1, device=dev).cpu()
    return dev


def _child(rank: int, port: int, cores: list, args) -> None:
    import threading
    t0, state = time.time(), dict(at="start", t=time.time())

    def beat(at):
        state.update(at=at, t=time.time())

    def log(m):
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    def watch():
        while True:
            time.sleep(5)
            if time.time() - state["t"] > args.stall_s:
                _record(args, rank, state["at"], 3, f"STALL: no progress for {args.stall_s} s", "")
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()
    try:
        dev = _start(rank, port, cores, args)
        import torch
        import torch.distributed as dist
        entry = importlib.import_module(args.entry)
        os.chdir(tempfile.mkdtemp(prefix=f"red{rank}_"))  # neuronx-cc writes its logs into the working directory
        from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
        lay = layout(args)
        with torch.no_grad():
            res = entry.run(rank, args, make_coll(lay, rank, cpu=args.cpu), lay, dev, log, beat)
        if rank == 0:
            Path(args.out, args.entry + ".json").write_text(json.dumps(res, indent=1))
            for r in res["rows"]:
                print("ROW " + json.dumps(r), flush=True)
            print("RESULT " + ("FAIL " + "; ".join(res["failed"]) if res["failed"] else "PASS"), flush=True)
        dist.all_reduce(torch.zeros(1))
    except BaseException as e:  # the other ranks sit in a collective: leave at once, the launcher stops them
        import traceback
        _record(args, rank, state["at"], 5, f"{type(e).__name__}: {e}", traceback.format_exc())
        os._exit(5)
    os._exit(4 if rank == 0 and res["failed"] else 0)


def report(errors: list) -> int:
    """Print the ranks' errors, the first real one last -> its exit code. A rank that only lost its connection to
    another one is not real, unless there is nothing else."""
    from collections import Counter
    lost = [e for e in errors if any(p in e["error"] for p in PEER_LOST)]
    real = sorted((e for e in errors if e not in lost), key=lambda e: e["t"]) or sorted(lost, key=lambda e: e["t"])
    first = real[0]
    print(f"\n{len(errors)} ranks ended with an error, {len(lost)} of them because another rank had left", flush=True)
    for (at, error), n in Counter((e["at"], e["error"][:300]) for e in real).most_common(8):
        print(f"  {n} x at {at}: {error}", flush=True)
    print(f"FIRST ERROR, rank {first['rank']}:\n{first['detail'].rstrip()}", flush=True)
    print(f"CRASH rank {first['rank']} at {first['at']}: {' '.join(first['error'].split())[:1500]}", flush=True)
    return first["code"]


def supervise(ps: list, args) -> int:
    """Wait for the ranks; when one fails, stop the others, and report after the last one is gone."""
    from multiprocessing.connection import wait as any_exit
    rc, dead, live, stopped = 0, [], dict(enumerate(ps)), None
    while live:
        any_exit([p.sentinel for p in live.values()], timeout=1)
        for r, p in list(live.items()):
            if p.exitcode is None:
                continue
            live.pop(r)
            if p.exitcode == 4:  # rank 0 finished with a failed check
                rc = 4
            elif p.exitcode and (stopped is None or p.exitcode not in (-15, -9)):
                dead.append((r, p.exitcode, time.time()))
        if dead and stopped is None:
            stopped = time.time()
            time.sleep(1)  # ranks that failed for the same reason write theirs down
            for p in live.values():
                p.terminate()
        elif stopped and time.time() - stopped > 20:
            for p in live.values():
                p.kill()
    if not dead:
        return rc
    errors = [json.loads(f.read_text()) for f in sorted(Path(args.err_dir).glob("rank*.json"))]
    known = {e["rank"] for e in errors}
    errors += [dict(rank=r, t=t, at="unknown", code=5, error=f"died without a Python error, exit code {c}", detail="")
               for r, c, t in dead if r not in known]
    Path(args.out, "errors.json").write_text(json.dumps(errors, indent=1))
    return report(errors)


def compile_only(args) -> int:
    """One rank's graph of every region through neuronx-cc on a host without NeuronCores."""
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import torch
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    os.chdir(tempfile.mkdtemp(prefix="red_cc_"))
    dist.init_process_group("fake", store=FakeStore(), rank=args.rank, world_size=64)
    from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
    from libtorch_neuronx_lite.compile.native_backend import native_precompile
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
    bad = 0
    new_group = dist.new_group
    dist.new_group = lambda ranks, backend=None: new_group(ranks, backend="fake")
    with lite_compile_only(), torch.no_grad():
        lay = PRESETS[LAYOUT]
        only = [s for s in args.only.split(",") if s]
        dev = torch.device("neuron:0")
        for name, make in importlib.import_module(args.entry).regions(args, make_coll(lay, args.rank), lay, dev):
            if only and name not in only:
                continue
            t = time.time()
            try:
                with native_precompile():
                    make()()
                r = dict(ok=True)
            except Exception as e:  # noqa: BLE001 - report every region
                r, bad = dict(ok=False, error=f"{type(e).__name__}: {e}"[-900:]), bad + 1
            print("COMPILE " + json.dumps(dict(region=name, s=round(time.time() - t, 1), **r)), flush=True)
    return 1 if bad else 0


def main(argv=None, entry: str = "reduction_bench", description: str = "") -> int:
    """The launcher: 64 rank processes that call `run` of the module `entry` (or --compile-only on its `regions`)."""
    import multiprocessing as mp
    import resource
    ap = argparse.ArgumentParser(description=description or "fp32 against bf16 accumulation in the MoE reductions")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--n-sync", type=int, default=12)
    ap.add_argument("--n-pipe", type=int, default=24)
    ap.add_argument("--stall-s", type=float, default=420, help="exit when a rank makes no progress for this long")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/" + entry))
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="processes over gloo on the CPU, no device")
    ap.add_argument("--start-only", action="store_true", help="load the modules on every rank, then stop")
    ap.add_argument("--ranks", type=int, default=64, help="with --cpu: 4 runs everything on small shapes")
    ap.add_argument("--rank", type=int, default=0, help="--compile-only: whose graphs")
    ap.add_argument("--only", default="", help="--compile-only: comma list of regions")
    args = ap.parse_args(argv)
    args.entry = entry
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.kernel_dir = tempfile.mkdtemp(prefix="red_kern_")
    if hasattr(importlib.import_module(entry), "prepare"):
        importlib.import_module(entry).prepare(args)
    if args.compile_only:
        return compile_only(args)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    if args.ranks < 64 and not args.cpu:
        raise SystemExit("--ranks needs --cpu")
    vis = sorted(int(c) for c in os.environ.get("NEURON_RT_VISIBLE_CORES", "").split(",") if c.strip())
    if args.cpu:
        vis = list(range(64))
    if len(vis) < 64:
        raise SystemExit(f"needs 64 NeuronCores, NEURON_RT_VISIBLE_CORES has {len(vis)}")
    cores = [vis[PRESETS[LAYOUT].rank_to_core(r)] for r in range(64)]
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{free_port()}")
    args.err_dir = tempfile.mkdtemp(prefix="red_err_")
    port = free_port()
    ps = [mp.get_context("spawn").Process(target=_child, args=(r, port, cores[:args.ranks], args))
          for r in range(args.ranks)]
    for p in ps:
        p.start()
    return supervise(ps, args)


if __name__ == "__main__":
    sys.exit(main())
