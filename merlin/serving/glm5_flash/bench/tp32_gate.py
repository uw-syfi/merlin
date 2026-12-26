"""Would a decode pool of one 32-rank group (TP32 x DP1) step faster than the served 4 x TP8 at AgentX C32?

    python -m merlin.serving.glm5_flash.bench.tp32_gate --cases kda:32,mhc:32,v2K:32:122:1 --workdir DIR [--world 32]

Result: no. 8 requests at MTP k 3 (32 verify rows) are estimated at about 44 ms per iteration (38-53), from 38.4 ms of
static time: 35.1 simulated for the 45 layers in the best form, plus an estimated 3.3 for the drafts and the head. The
served layout measures 37.73 ms on the device (bench/step_probe.py --study c32). Simulated ms of the 45 layers, summed
from the K and D layers' added time (cases v1 / v2):

  rows                            8     16     24     32
  v1, replicated streams       21.3   28.9   41.3   48.6
  v2, streams split by rows    22.4   27.7   34.7   40.3
  v2, item-local slices (pipe 7) + 29 us per layer for the router as a kernel: 35.1 at 32 rows

Every rank runs KDA for all rows and reads a slice of every active expert, which costs more than the wait for the
busiest rank that the layout removes. Everything here is SIMULATED (neuronx-cc's perf-sim); nothing ran on a device. The
simulator reads 0.73-1.13 times the device on programs measured in both (0.89 on the one-program C1 step, case l64step:0).

A case is one compiled region on meta tensors of the real shapes, on a fake process group of --world ranks; its record
(stdout and DIR/tp32.jsonl) has the static us per physical core and each loop body's. The cases, name:int:int:..
  kda:B kdachain:B            the KDA decode kernel at 2 heads per rank: independent rows, one request's chain
  kda8:B kdaquad:B            the served 8-head forms (calibration)
  mhc:N mhcend:N mhcpre:N gsum:N   the C1 layout's mHC kernels with the sum inside; mhcrow:N  the served boundary kernel
  rs:M[:n] ag:M[:n]           an XLA reduce-scatter / all-gather of M rows over n ranks
  slice:M:NI rows64:M route1:1   the C1 layout's 1/64 expert slices
  s32:M:NI[:pipe] s32loc:M:NI    the 1/32 slice kernels (bench/tp32_slice.py), NI items
  v<1|2|3><K and D ..>:M:NI:pipe[:C]   layer blocks (bench/tp32_block.py)
  dsasite:B:C:level           the CP decode site with local stand-ins for its collectives (calibration)
  l64step:0 l64verify:k[:layers]   C1's served one-program step / verify (calibration; --world 64)"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

W = 32  # --world
D = 4096
MODULE = "merlin.serving.glm5_flash.bench.tp32_gate"
FLAGS = ("--logfile-verbose=info --internal-backend-options=--enable-perf-sim "
         "--pipeline compile SaveTemps")
PAT = re.compile(r"\((nc\d+)/sg\d+\) \[PerfSimPass\]: perf_sim: Estimated latency \(ns\), for BasicBlock (\S+), "
                 r"Function \S+, repeated \d+ times: (\d+)")


def build(name: str, a: list):
    """-> (fn, args) of case `name` with int arguments a."""
    import torch

    bf, f32, i32, u8 = torch.bfloat16, torch.float32, torch.int32, torch.uint8

    def t(*s, d=bf):
        return torch.zeros(s, dtype=d, device="meta")

    def hc():
        return dict(fnT=t(128, 4 * 32 * 24), cst128=t(128, 48, d=f32)), t(D)

    def kda_w(Hl):
        Hp = Hl // 2
        return dict(w_in_t=t(2, 2 + 3 * Hp, 128, 4096), w_b_t=t(2, 128, 32 * Hp), conv_t=t(128, Hl, 12, d=f32),
                    f_bT=t(128, Hl, 128), g_bT=t(128, Hl, 128), dec_aux=t(128, 2 * Hl + 1, d=f32),
                    o_proj_t=t(Hl, 128, 4096), A_log=t(Hl, d=f32))

    def pools(Hl, S=64):
        return t(S, 3, 3 * Hl * 128), t(S, Hl, 128, 128, d=f32)

    if name in ("kda", "kda8", "kdachain", "kdaquad"):  # kda:B at Hl 2; kda8 / kdaquad:B at Hl 8
        from ..neuron.ops import kda, kda_hl2

        B = a[0]
        Hl = 8 if name in ("kda8", "kdaquad") else 2
        w, (c, s) = kda_w(Hl), pools(Hl)
        x, sl = t(B, D), t(B, d=i32)
        if name == "kda":
            k = kda_hl2.ip_kernel()
            return (lambda x, w, c, s, sl: kda.sum_parts(k[2](*kda.decode_fused_args(x, w, c, s, sl))[0])), (x, w, c, s, sl)
        if name == "kdachain":
            k = kda_hl2.chain_kernel()
            return (lambda x, w, c, s, sl, so: kda.sum_parts(k[2](*kda_hl2.chain_args(x, w, c, s, sl, so))[0])), (
                x, w, c, s, t(1, d=i32), sl)
        if name == "kda8":
            return (lambda x, w, c, s, sl: kda.kda_decode_in_place(x, w, c, s, sl)), (x, w, c, s, sl)
        return (lambda x, w, c, s, sl, so: kda.kda_decode_in_place_chain(x, w, c, s, sl, so, 4)), (x, w, c, s, sl, t(B, d=i32))
    if name in ("mhc", "mhcend", "gsum", "mhcpre"):  # the l64 boundary kernels with the in-kernel all-reduce
        from ..neuron.ops import mhc_l64_nki as ML

        N, world = a[0], (a[1] if len(a) > 1 else W)
        if N > ML.N_MAX:
            from . import tp32_mhc

            tp32_mhc.allow_rows(N)
        ML.GATHER_WORLD = world
        ML.pre_norm_z_kernel(), ML.gather_kernels(world)
        w, nw = hc()
        part, st, cf = t(N, D, d=f32), t(N, 4, D), t(128, N, 24, d=f32)
        if name == "gsum":
            return (lambda p: ML.gsum(p, world)), (part,)
        if name == "mhcend":
            return (lambda p, s, c: ML.gpost(p, s, c, world)), (part, st, cf)
        if name == "mhcpre":
            return (lambda s, w, n: ML.pre_norm_z(s, w, n)), (st, w, nw)
        return (lambda p, s, c, w, n: ML.gpost_pre_norm_z(p, s, c, w, n, world)), (part, st, cf, w, nw)
    if name == "mhcrow":  # the served boundary kernel (distributed streams): N rows per rank
        from ..neuron.ops import mhc

        N = a[0]
        w, nw = hc()
        w.update(fn=t(24, 4 * D), base=t(24, d=f32), scale=t(3, d=f32))
        return (lambda y, s, c, w, n: mhc.hc_post_pre_norm(y, s, c, w, n, 1e-5, mix_dtype="bf16")), (
            t(N, D, d=f32), t(N, 4, D), t(128, N, 24, d=f32), w, nw)
    if name in ("rs", "ag"):  # XLA collectives over `world` ranks: rs:M fp32 rows, ag:M bf16 rows (M gathered)
        import torch.distributed as dist
        import torch.distributed._functional_collectives as fc

        M, n = a[0], (a[1] if len(a) > 1 else W)
        g = dist.group.WORLD if n == W else GROUPS[n]
        if name == "rs":
            return (lambda x: fc.reduce_scatter_tensor(x * 1.5, "sum", 0, g) + 1.0), (t(M, D, d=f32),)
        return (lambda x: fc.all_gather_tensor((x * 1.5).contiguous(), 0, g) + 1.0), (t(M // n, D),)
    if name in ("slice", "rows64", "route1"):
        from ..neuron.ops import moe_slice as MS

        R = a[0]
        tab = t(290, 128 * MS.ROWB64, d=u8)
        if name == "slice":
            NI = a[1]
            return (lambda x, tab, ids, aff: MS.slice64_partial(x, tab, ids, aff)), (t(R, D), tab, t(NI, d=i32), t(NI, R, d=f32))
        fn = MS.route_rows_partial if name == "rows64" else MS.route_slice64_partial
        return (lambda x, g, b, tab: fn(x, g, b, tab)), (t(R, D), t(128, 32 * 288), t(288, d=f32), tab)
    if name == "dsasite":
        from ..neuron.ops import dsa

        B, C, lvl = a
        dsa.ARENA_CP = 8
        dsa.set_cp_fuse(lvl)
        w, NT = dsa_w(t, 8), 90 * dsa.ARENA_PAGE

        def site(x2, q, qi, wt, w, lat, pk, base, st):
            ag = lambda z: z.unsqueeze(0).expand(8, *z.shape).reshape(8 * z.shape[0], *z.shape[1:]).contiguous()  # noqa: E731
            rs = lambda z: z.view(8, z.shape[0] // 8, *z.shape[1:]).sum(0)  # noqa: E731
            return dsa.cp_decode(x2, q, qi, wt, w, lat, pk, base, st, C, 4, ag, rs, 8)[0]

        return site, (t(B, D), t(B, 8, 256), t(B, 32, 128), t(B, 32, d=f32), w, t(NT, 512), t(NT // 4, 128), t(B, d=i32), t(B, d=i32))
    if name[0] == "v" and name[1] in "123":
        from . import tp32_block as TB

        return TB.case(t, kda_w, pools, hc, dsa_w, GROUPS, int(name[1]), name[2:], a)
    if name == "s32loc":
        from . import tp32_slice as TS

        return TS.case_loc(t, a)
    if name == "s32":
        from . import tp32_slice as TS

        return TS.case(t, a)
    if name in ("l64step", "l64verify"):  # (the docstring)
        from ..neuron.engine import l64 as L
        from ..neuron.ops import dsa, kda_hl2
        from ..neuron.ops import mhc_l64_nki as ML
        from ..neuron.ops import moe_slice as MS
        import torch.distributed as dist

        k = a[0] if name == "l64verify" else 0
        R, S, CM = k + 1, 2, 9216
        L._W.update(world=dist.group.WORLD, mtp=k > 0, rank=0)
        kda_hl2.ip_kernel(), kda_hl2.chain_kernel(), dsa.decode_iso_kernel(), ML.pre_norm_z_kernel()
        for n in (32, 64):
            ML.gather_kernels(n)
        nl_ = a[1] if len(a) > 1 else 45
        pat = "".join("D" if i >= 3 and (i - 3) % 4 == 0 else "K" for i in range(nl_))
        ws, ps = [], []
        for i, kd in enumerate(pat):
            h, nw = hc()
            att = dsa_w(t, 2) if kd == "D" else kda_w(2)
            ffn = dict(tab=t(6, 128 * MS.ROWB64, d=u8)) if i < 3 else dict(
                tab=t(290, 128 * MS.ROWB64, d=u8), gate=t(288, D), gkp=t(128, 32 * 288), bias=t(288, d=f32))
            ws.append(dict(hc=dict(attn=h, ffn=h, in_norm=nw, post_norm=nw), attn=att, ffn=ffn))
            ps.append((t(S, CM, 512), t(S, CM, 128), t(S, CM, 128), t(S, CM // 4, 128)) if kd == "D" else pools(2, 16))
        V = (154880 + 63) // 64
        wh = dict(embed=t(V, D), lm_head=t(V, D), norm=t(D), start=t(d=i32), valid=t(d=i32))
        ids, sl, st, nv = (t(R, d=i32) for _ in range(4))
        if not k:
            return (lambda ids, wh, ws, ps, sl, st, nv: L.r_step(ids, wh, 4, pat, ws, ps, sl, st, nv, CM, "bf16", 1e-5)), (
                ids, wh, ws, ps, sl, st, nv)
        return (lambda ids, wh, ws, ps, sl, st, nv, ki, ko: L.r_vstep(ids, wh, 4, pat, ws, ps, sl, st, nv, CM, "bf16", 1e-5,
                                                                   (ki, ko))), (ids, wh, ws, ps, sl, st, nv, t(1, d=i32), t(R, d=i32))
    raise SystemExit(name)


def dsa_w(t, Hl):
    """shard_dsa's shapes with BF16 projections."""
    import torch

    f = torch.float32
    return dict(q_a=t(1536, D), q_a_norm=t(1536), q_b=t(Hl * 256, 1536), kv_a=t(512, D), kv_a_norm=t(512),
                w_uk=t(Hl, 256, 512), w_uv=t(Hl, 256, 512), o=t(D, Hl * 256), idx_wq=t(4096, 1536), idx_kg=t(256, D),
                idx_wp=t(32, D), idx_kn_w=t(128), idx_kn_b=t(128), idx_ape=t(4, 128, d=f))


GROUPS: dict = {}


def child(case: str, world: int) -> None:
    global W
    W = world
    import torch.distributed as dist
    import torch.testing._internal.distributed.fake_pg as fake_pg

    name, *a = case.split(":")
    a = [int(x) for x in a]
    dist.init_process_group("fake", store=fake_pg.FakeStore(), rank=0, world_size=W)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite._compiler.compiler import CompileOptions, compile_only
    from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
    from libtorch_neuronx_lite.compile.native_backend import native_precompile
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    from ..neuron import runtime as rt

    for n in (8, 16, 32) if W > 32 else (8, 16):
        mesh = [list(range(g * n, (g + 1) * n)) for g in range(W // n)]
        for cell in mesh:
            pg = dist.new_group(cell, backend="fake")
            if 0 in cell:
                register_mesh(pg.group_name, mesh)
                GROUPS[n] = pg
    fn, args = build(name, a)
    f = rt.compile(fn)
    with compile_only(CompileOptions(target="trn2", logical_nc="2")), lite_compile_only(), native_precompile():
        f(*args)


def read(d: Path) -> dict:
    """Per module: static ns and each loop body's ns per physical core."""
    out = []
    for p in sorted(d.rglob("log-neuron-cc.txt")):
        e = {}
        for ln in p.open(errors="replace"):
            m = PAT.search(ln)
            if m:
                e[m[1], m[2]] = int(m[3]) / 1e3
        st = {n: round(sum(v for (c, b), v in e.items() if c == n and "LoopBody" not in b), 1) for n in ("nc00", "nc01")}
        lb = {f"{c}/{b}": round(v, 1) for (c, b), v in e.items() if "LoopBody" in b}
        out.append(dict(static=st, loops=lb))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--cases", default="")
    ap.add_argument("--workdir", help="a directory per case; each needs a fresh one")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=8, help="cases compiled at once")
    a = ap.parse_args()
    if a.child:
        child(a.child, a.world)
        return 0
    if not (a.workdir and a.cases):
        ap.error("--cases and --workdir are required")
    from concurrent.futures import ThreadPoolExecutor

    from .block_gate import gate_env

    root = Path(a.workdir).resolve()

    def one(case):
        d = root / case.replace(":", "_")
        env = gate_env(d, FLAGS, 1)
        t0 = time.time()
        with open(d / "out.txt", "w") as so:
            rc = subprocess.run([sys.executable, "-B", "-m", MODULE, "--child", case,
                                 "--world", str(a.world)], cwd=d, env=env, stdout=so,
                                stderr=subprocess.STDOUT).returncode
        rec = dict(case=case, rc=rc, s=round(time.time() - t0), modules=read(d / "cache"))
        if rc:
            tx = (d / "out.txt").read_text(errors="replace").splitlines()
            rec["error"] = [x[:300] for x in tx if "NCC_" in x or "Error" in x][-4:] or tx[-3:]
        print(json.dumps(rec), flush=True)
        with (root / "tp32.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rc

    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        return int(any(list(ex.map(one, [c for c in a.cases.split(",") if c]))))


if __name__ == "__main__":
    sys.exit(main())
