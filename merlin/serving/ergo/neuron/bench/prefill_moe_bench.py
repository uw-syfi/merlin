"""Where the prefill MoE layer's time goes at the served C32 shape: piece-removal, contention, balance and #223 arms.

    python -m merlin.serving.ergo.neuron.bench.prefill_moe_bench --out DIR      # 64 ranks, inside a device job
    python -m merlin.serving.ergo.neuron.bench.prefill_moe_bench --compile-only # neuronx-cc on every region, no device

One MoE layer as main serves it: `moe_kl.moe_prefill_dense_rows_body` (`pre_rowcoll=1`) on layout TP16 x DP4 x EP64,
packed E4M1 experts, pipelined item loop, balanced tables, one compiled region per layer. SP prefill pads every piece
to `neuron_ops.SP_TQ` = 1024 rows per group, so a step of 1,024 / 2,048 / 4,096 tokens runs the SAME region over
T = 4,096 gathered rows, with 1 / 2 / 4 groups holding valid rows. The `rows` of an input here are its valid rows;
the `compact` arms run the same body at T = 1,024 / 2,048 (not a served bucket) to price the padding.

Weights are synthetic (the kernels' time does not depend on weight values) and equal on every rank. Routing is forced
through the real router: the gate's columns are orthonormal and every row is built to score its 8 intended experts.
Routing inputs: `real` (skewed; `--counts-b64` gives recorded per-expert token counts, otherwise `SKEW_SHARE`, a
smooth profile), `balanced` (every expert the same token count).

ARMS (each is one region; output compared with the unmodified served layer on the same input)
  served        the served function itself; also checked against an fp32 CPU reference on sampled rows
  copy          this file's `layer_body` with nothing removed: the A/A control (same operations, its own NEFF)
  c1 .. c10     pieces removed front to back, each arm keeping the previous removals. A removed piece is replaced by
                its own output, computed beforehand by a stand-alone region. cost(piece) = arm before - arm after, so
                the costs add up to `copy` exactly and the last arm (c10) is the floor: launch + norms + gates
  loo_*         one piece removed from the full layer. loo saving < chain cost: the piece overlaps other work
  nopipe        the item loop before #102 (to connect with timings taken before it)
  sq223         the whole layer with #223's kernel edit
  p_*           each piece alone in a region (gives the removed pieces' values, and the old style of accounting)
  k_*           the expert kernel alone on the busiest rank's input, on 1 / 4 (one chip) / 8 (two chips) / 8 (one per
                chip) / 64 active ranks, and with the item count cut to 1, 2, 4, 8 (fixed cost + cost per item)

Two times per arm, both medians over rounds with the arm order reversed every other round: `sync` (read back after
each call; what a profiled step reports) and `pipe` (back-to-back calls, a few in flight; what a layer adds to an
unprofiled step). DECISIONS USE `pipe`. A difference is "unresolved" when it is below the largest of 0.05 ms, twice
|served - copy|, and the spread of `copy` between rounds.

WHAT EACH RESULT WOULD MEAN (written before any device data; ms per layer, `real` input, 4,096 rows)
  kernel      = c4 - c5             the expert kernel in place, paced by the busiest rank
  collectives = route_ag + rows_ag + reduce_scatter + final_ag
  rest        = copy - kernel - collectives (router, tables, plane_sum, shared, cat, floor)
  1. served(sync) - served(pipe) >= 1.0: a large part of the "unexplained" time is the profiler's own read-back.
  2. plane_sum + cat >= 0.5: HBM copies of [T, H] planes; accumulate straight into the reduce-scatter's input.
  3. tables >= 0.3, and loo_rows saves less than rows_ag costs: hide the tables behind the rows all-gather.
  4. k_64 / k_1 >= 1.10 on the same core, all on the busiest rank's input: the ranks contend. Seen already at 4 on one chip: HBM. Only at 64: host or
     launch. k_64 / k_1 < 1.05: contention is refuted, and a higher in-place item cost comes from waiting.
  5. kernel - k_64 >= 0.3: the kernel is slower inside the layer's region than alone in one.
  6. served(real) - served(balanced) >= 1.0: imbalance between ranks dominates; placement, not kernel tuning.
  7. copy - sq223 is #223's value here. Expected 0.1 to 0.15 (about 10 us per item).
  8. served(1,024 rows) - compact(1,024) >= 1.0: padding sets the floor of short steps; add a smaller SP bucket.
LINES (`decide`)
  STOP  rest < 0.5
  GO    rest >= 0.5 and removable >= 1.0, removable = plane_sum + cat + min(tables, rows_ag) + max(0, copy - sq223),
        unresolved terms counted as 0
  HOLD  otherwise: something is there, but less than the line; findings 4 to 6 and 8 are reported, not counted
Any arm that fails its output check is void and the bench exits non-zero.
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import math
import os
import re
import socket
import statistics
import sys
import tempfile
import time
import zlib
from pathlib import Path

LAYOUT = "v1cpsg8-c32-e4m1-s2000"
# Smooth stand-in for the skew of real prefill routing: the r-th most used expert is routed SKEW_SHARE[0] /
# (1 + r / SKEW_SHARE[1]) ** SKEW_SHARE[2] of the tokens (then scaled to 8 routes per token).
SKEW_SHARE = (0.55, 7.0, 1.6)
CHAIN = (  # (arm, values given instead of computed, final all-gather kept)
    ("copy", (), True), ("c1", ("route_loc",), True), ("c2", ("route",), True), ("c3", ("tables",), True),
    ("c4", ("tables", "rows"), True), ("c5", ("planes", "rows"), True), ("c6", ("routed", "rows"), True),
    ("c7", ("routed", "shared"), True), ("c8", ("both",), True), ("c9", ("red",), True), ("c10", ("red",), False),
)
PIECES = ("router", "route_ag", "tables", "rows_ag", "kernel", "plane_sum", "shared", "cat", "reduce_scatter",
          "final_ag")  # PIECES[i] is what CHAIN[i + 1] removes on top of CHAIN[i]
COLLECTIVES = ("route_ag", "rows_ag", "reduce_scatter", "final_ag")
LOO = (("loo_rows", ("rows",), True), ("loo_shared", ("shared",), True), ("loo_kernel", ("planes",), True),
       ("loo_final_ag", (), False))
MIN_RESOLVED_MS = 0.05
CHECK_REL = 3e-3  # an arm that is not bitwise equal may differ by bf16 rounding of the torch-lowered ops, no more


# ------------------------------------------------------------------------------------------------ decision (pure)
def decide(pipe: dict, sync: dict | None = None, spread: float = 0.0) -> dict:
    """The decision of the module docstring from {arm: ms} at the `real`, 4,096-row input. Optional keys: `balanced`,
    `served_1024`, `compact_1024`, `k_1`, `k_4`, `k_8`, `k_8spread`, `k_64`. `spread`: of `copy` between rounds."""
    noise = max(MIN_RESOLVED_MS, 2 * abs(pipe["served"] - pipe["copy"]), spread)
    arms = [a for a, _, _ in CHAIN]
    cost = {p: pipe[a] - pipe[b] for p, a, b in zip(PIECES, arms, arms[1:])}
    cost["floor"] = pipe["c10"]

    def res(v):
        return v if v >= noise else 0.0
    coll = sum(cost[p] for p in COLLECTIVES)
    rest = pipe["copy"] - cost["kernel"] - coll
    terms = dict(plane_sum=res(cost["plane_sum"]), cat=res(cost["cat"]),
                 tables_overlap=min(res(cost["tables"]), res(cost["rows_ag"])), sq223=res(pipe["copy"] - pipe["sq223"]))
    removable = sum(terms.values())
    out = dict(noise_ms=noise, cost_ms=cost, kernel_ms=cost["kernel"], collectives_ms=coll, rest_ms=rest,
               removable_ms=removable, removable_terms_ms=terms,
               verdict="STOP" if rest < 0.5 else "GO" if removable >= 1.0 else "HOLD")
    f = dict(sq223_ms=pipe["copy"] - pipe["sq223"])
    if sync:
        f["readback_ms"] = sync["served"] - pipe["served"]
    if "balanced" in pipe:
        f["imbalance_ms"] = pipe["served"] - pipe["balanced"]
    if "compact_1024" in pipe and "served_1024" in pipe:
        f["padding_at_1024_ms"] = pipe["served_1024"] - pipe["compact_1024"]
    if "k_1" in pipe and "k_64" in pipe:
        f["contention"] = {k: pipe[k] / pipe["k_1"] for k in ("k_4", "k_8", "k_8spread", "k_64") if k in pipe}
        f["in_region_ms"] = cost["kernel"] - pipe["k_64"]
    return dict(out, findings=f)


# ------------------------------------------------------------------------------------------------ routing inputs
def counts_from_b64(s: str):
    """`--counts-b64`: base64(zlib(uint16 little-endian [E])) of one layer call's tokens per expert."""
    import torch
    return torch.frombuffer(bytearray(zlib.decompress(base64.b64decode(s))), dtype=torch.int16).to(torch.int64) & 0xFFFF


def skew_counts(E: int, T: int, seed: int):
    import torch
    a, b, c = SKEW_SHARE
    share = a / (1 + torch.arange(E).float() / b) ** c
    g = torch.Generator().manual_seed(seed)
    return share[torch.randperm(E, generator=g)] * T


def route_ids(counts, T: int, seed: int, k: int = 8):
    """ids [T, k]: k distinct experts per token, expert e on about T * counts[e] * k / sum(counts) tokens (systematic
    sampling over a fresh expert order per token, so co-occurrence is random)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    p = counts.double().clamp_min(0)
    for _ in range(50):  # inclusion probabilities summing to k, none above 1
        p = (p * k / p.sum()).clamp_max(1.0)
    p = p * (k / p.sum())
    E = p.numel()
    order = torch.rand(T, E, generator=g).argsort(1)
    cum = p[order].cumsum(1)
    cum[:, -1] = k + 1.0
    u = torch.rand(T, 1, generator=g).double() + torch.arange(k).double()
    return order.gather(1, torch.searchsorted(cum, u))


def balanced_ids(T: int, E: int, seed: int, k: int = 8):
    """Every block of E / k tokens uses each expert exactly once."""
    import torch
    g = torch.Generator().manual_seed(seed)
    n = E // k
    return torch.cat([torch.randperm(E, generator=g).view(n, k) for _ in range(-(-T // n))])[:T]


def orthonormal_gate(H: int, E: int, seed: int = 5):
    import torch
    q, _ = torch.linalg.qr(torch.randn(H, E, generator=torch.Generator().manual_seed(seed)))
    return q


def rows_for(ids, Q, seed: int):
    """Unit-RMS rows [n, H] fp32 whose router scores are 1 .. 3 on `ids` and 0 on every other expert."""
    import torch
    g = torch.Generator().manual_seed(seed)
    n, H = ids.shape[0], Q.shape[0]
    s = torch.zeros(n, Q.shape[1]).scatter_(1, ids, 1 + 2 * torch.rand(n, ids.shape[1], generator=g))
    z = torch.randn(n, H, generator=g)
    z = z - (z @ Q) @ Q.T
    room = (H - s.square().sum(1, keepdim=True)).sqrt()
    return s @ Q.T + z * (room / z.norm(dim=1, keepdim=True))


# ------------------------------------------------------------------------------------------------ #223's kernel
_SQ_OLD = """            nisa.tensor_tensor(
                dst=hb[:, hh * Ih : (hh + 1) * Ih], data1=hr, data2=hr, op=nl.multiply, engine=nisa.engine.vector
            )
"""
_SQ_NEW = """            if e4m1:  # VectorE carries the 6-bit unpack: square on ScalarE (bitwise; relu's ACT table set, #151)
                for c in range(NCU):
                    nisa.activation(
                        dst=hb[:, hh * Ih + c * UW : hh * Ih + (c + 1) * UW], op=nl.square,
                        data=hr[:, c * UW : (c + 1) * UW],
                    )
            else:
                nisa.tensor_tensor(
                    dst=hb[:, hh * Ih : (hh + 1) * Ih], data1=hr, data2=hr, op=nl.multiply, engine=nisa.engine.vector
                )
"""


def sq223_source() -> str:
    """The served kernel's source with #223's edit; once #223 is merged the served kernel is returned as it is."""
    src = (Path(__file__).resolve().parents[1] / "ops" / "moe_prefill_nki.py").read_text()
    if _SQ_NEW in src:
        return src
    if src.count(_SQ_OLD) != 1:
        raise RuntimeError("moe_prefill_nki.py changed: #223's edit no longer applies")
    return src.replace(_SQ_OLD, _SQ_NEW)


def sq223_kernel(directory: str):
    """`moe_ep_prefill` with #223, from a real file (NKI reads kernel sources; its cache is keyed on the entry
    function's text, which differs from the served one)."""
    import importlib.util
    path = Path(directory) / "moe_prefill_nki_sq223.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}")
        tmp.write_text(sq223_source())
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location("moe_prefill_nki_sq223", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.moe_ep_prefill


# ------------------------------------------------------------------------------------------------ the layer, in pieces
def do_head(x, a_loc, n, rmask, tsel):
    import torch
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    eps = NO.eps_g()
    xl = x.index_select(0, tsel)
    rm_loc = rmask.index_select(0, tsel)
    a_loc = torch.where(rm_loc.view(-1, 1) > 0, a_loc, torch.zeros_like(a_loc))
    x1 = NO._gate(NO._rms(a_loc, n["post_attention_norm"], eps), xl, n["post_attention_residual"])
    return x1, NO._rms(x1, n["ffn_norm"], eps).to(NO.MM)


def do_router(hl, L):
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    return MD._kern("router_rows")[2](hl, L["gate_b"], L["bias_r"])


def do_route_ag(w8l, idsl, hl, ag_world):
    import torch
    return ag_world(torch.cat([idsl.float(), w8l.float(), hl.new_zeros(hl.shape[0], 16, dtype=torch.float32)], dim=1))


def do_tables(rg, rm, L, W):
    import torch
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    ids = torch.where(rm.view(-1, 1) > 0, rg[:, 0:8].to(torch.int32),
                      torch.full((1, 8), -1, dtype=torch.int32, device=rg.device))
    w8 = rg[:, 8:16] * rm.view(-1, 1)
    lrep = L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
    return MD._kern("prefill_tables")[2](ids.to(torch.int32), w8.float(), lrep, W=W, balance=True)


def do_kernel(h, tables, L, kern=None, pipe=True):
    from merlin.serving.ergo.neuron.ops import moe_device as MD, moe_e4m1
    ie, isrc, ni, sw = tables
    return (kern or MD._kern("ep_prefill"))[2](
        h, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], ie, isrc, ni, dn_qb=bool(L.get("lr")), slot_w=sw,
        planes_bf16=True, x_exact=True, fepi=True, pipe=pipe, **moe_e4m1.kw(L))


def do_plane_sum(planes):
    T1 = planes.shape[0] // 2
    pv = planes.view(-1, T1, planes.shape[1])
    return pv[0, :T1 - 1] + pv[1, :T1 - 1]


def do_shared(h, sh_up_T, sh_down):
    import torch
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    return torch.relu((h @ sh_up_T.T).float()).square().to(NO.MM) @ sh_down


def do_cat(routed, sh):
    import torch
    return torch.cat([routed.to(torch.bfloat16), sh], dim=-1)


def layer_body(x, a_loc, n, rmask, L, sh_up_T, sh_down, given, *, have, final_ag, W, tsel, rm_all, ag_world, rs_world,
               ag_tp, kern=None, pipe=True, emit_tables=False):
    """`moe_prefill_dense_rows_body`, same operations in the same order, with the values named in `have` taken from
    `given` and whatever only fed them left out."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    eps = NO.eps_g()
    x1, hl = do_head(x, a_loc, n, rmask, tsel)
    Hd = x.shape[1]
    after = {"tables": ("tables", "planes", "routed", "both", "red"), "planes": ("planes", "routed", "both", "red"),
             "both": ("both", "red")}

    def need(v):
        return not any(k in have for k in after[v])
    tables = given.get("tables")
    if need("tables") or emit_tables:
        if "route" in have:
            rg = given["route"]
        else:
            w8l, idsl = given["route_loc"] if "route_loc" in have else do_router(hl, L)
            rg = do_route_ag(w8l, idsl, hl, ag_world)
        tables = do_tables(rg, rm_all, L, W)
    h = None
    if "rows" in have:
        h = given["rows"]
    elif need("planes") or (need("both") and "shared" not in have):
        h = ag_world(hl)
    if "red" in have:
        red = given["red"]
    else:
        if "both" in have:
            both = given["both"]
        else:
            if "routed" in have:
                routed = given["routed"]
            else:
                routed = do_plane_sum(given["planes"] if "planes" in have else do_kernel(h, tables, L, kern, pipe))
            both = do_cat(routed, given["shared"] if "shared" in have else do_shared(h, sh_up_T, sh_down))
        red = rs_world(both)
    red = red.float()
    f = red[:, :Hd] + NO._rms(red[:, Hd:], n["shared_norm"], eps)
    y = NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x1, n["post_ffn_residual"])
    if final_ag:
        y = ag_tp(y)
    return (y,) + tuple(tables) if emit_tables else y


# ------------------------------------------------------------------------------------------------ one rank
class Bench:
    """One rank's weights, inputs and regions. `cpu`: gloo ranks and the NKI simulator, tiny model, nothing compiled."""

    def __init__(self, rank, args, coll, lay, dev, cpu):
        import torch
        from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        self.rank, self.args, self.coll, self.lay, self.dev, self.cpu = rank, args, coll, lay, dev, cpu
        self.H, self.I, self.E = (2048, 256, 16) if cpu else (8192, 4096, 256)
        self.world, self.tp, self.dp = lay.world, lay.attn_tp, lay.attn_dp
        self.E_L = self.E // self.world
        self.g, _, self.t = lay.attn_coords(rank)
        self.ag_world = functools.partial(coll.ag, name="world")
        self.rs_world = functools.partial(coll.rs, name="world")
        self.ag_tp = functools.partial(coll.ag, name="attn_tp")
        self.capacity = lambda T: prefill_capacity_static(T, self.E_L, lay.moe_ep, 1)[0]
        MD.build_kernels()
        self._weights()
        if cpu:
            self.compile = lambda f: f
        else:
            from merlin.serving.ergo.neuron import runtime
            self.compile = runtime.compile
        self.kern223 = self._wrap(sq223_kernel(args.kernel_dir))
        self.tsel = {}
        self.fns = {}
        self.torch = torch

    @staticmethod
    def _wrap(f):
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        return wrap_nki(nki.jit(f))

    def _weights(self):
        import torch
        from merlin.serving.ergo.neuron.ops import moe_device as MD, moe_e4m1
        H, I, E, E_L = self.H, self.I, self.E, self.E_L
        g = torch.Generator().manual_seed(7)  # the same on every rank: only the routing differs between ranks

        def fp8(*s):
            u8 = (torch.randn(*s, generator=g) * 40).clamp(-192, 192).to(torch.float8_e4m3fn).view(torch.uint8)
            return moe_e4m1.round_e4m1_u8(u8).view(torch.float8_e4m3fn)
        pow2 = lambda *s, lo: torch.exp2(torch.randint(lo, lo + 5, s, generator=g).float())  # noqa: E731
        up, down = fp8(E_L, H, I), fp8(E_L, I, H)
        us, ds = pow2(E_L, I, lo=-14), pow2(E_L, H, lo=-12)
        nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
        self.Q = orthonormal_gate(H, E)
        moe_e4m1.ENABLED = not self.cpu  # packed 6-bit weights as in main's C32 (needs I / 2 == 2048)
        L = MD.ep_layer_weights(up, us, down, ds, nw, self.Q.to(torch.bfloat16), torch.zeros(E), list(range(E_L)))
        assert self.cpu or (L["e4m1"] and L["e4m1_rounded"] == 0), "the device bench must run packed E4M1 weights"
        L["local"] = torch.arange(self.rank * E_L, (self.rank + 1) * E_L)
        self.ref_w = (up, us, down, ds, nw)
        self.L = {k: v.to(self.dev) if isinstance(v, torch.Tensor) else v for k, v in L.items()}
        FS = max(1, 8192 // self.world) if not self.cpu else 32
        gs = torch.Generator().manual_seed(100 + self.rank)
        self.sh_cpu = ((torch.randn(FS, H, generator=gs) * H ** -0.5).to(torch.bfloat16),
                       (torch.randn(FS, H, generator=gs) * 0.02).to(torch.bfloat16))
        self.sh = tuple(t.to(self.dev) for t in self.sh_cpu)
        names = ("post_attention_norm", "ffn_norm", "shared_norm", "post_ffn_norm")
        self.n = {k: torch.ones(H).to(self.dev) for k in names}
        self.n.update({k: torch.zeros(H).to(self.dev) for k in ("post_attention_residual", "post_ffn_residual")})

    # -------------------------------------------------------------------------------------- inputs
    def ids_for(self, routing: str, T: int):
        if routing == "balanced":
            return balanced_ids(T, self.E, 21)
        c = counts_from_b64(self.args.counts_b64) if self.args.counts_b64 else skew_counts(self.E, T, 3)
        return route_ids(c, T, 22)

    def make_input(self, routing: str, R: int, valid: int):
        """This rank's arguments of one step: R rows per group, the first `valid` of the T gathered rows real."""
        import torch
        T = self.dp * R
        ids = self.ids_for(routing, max(T, self.dp * self.args.R))[:T]  # (compact inputs: the same first rows)
        rm = (torch.arange(T) < valid).float()
        mine = slice(self.g * R, (self.g + 1) * R)
        x = rows_for(ids[mine], self.Q, 1000 + self.g)
        Rl = R // self.tp
        if R not in self.tsel:
            self.tsel[R] = torch.arange(self.t * Rl, (self.t + 1) * Rl, dtype=torch.long).to(self.dev)
        return dict(name=f"{routing}{valid}" + ("" if R == self.args.R else f"_compact{T}"), R=R, T=T, valid=valid,
                    ids=ids, rm=rm, x=x.to(self.dev), a=x[self.t * Rl:(self.t + 1) * Rl].contiguous().to(self.dev),
                    rmask=rm[mine].view(-1, 1).contiguous().to(self.dev), rm_all=rm.view(-1, 1).to(self.dev), given={})

    # -------------------------------------------------------------------------------------- regions
    def region(self, name: str, R: int):
        """(compiled function of one input dict). One region object per (name, R)."""
        key = (name, R)
        if key in self.fns:
            return self.fns[key]
        from merlin.serving.ergo.neuron.engine import moe_kl
        W, tsel, L, n, (su, sd) = self.capacity(self.dp * R), self.tsel[R], self.L, self.n, self.sh
        co = dict(ag_world=self.ag_world, rs_world=self.rs_world, ag_tp=self.ag_tp)
        layer = {a: dict(have=h, final_ag=f) for a, h, f in CHAIN + LOO}
        layer["loo_kernel"]["emit_tables"] = True
        layer["sq223"] = dict(have=(), final_ag=True, kern=self.kern223)
        layer["nopipe"] = dict(have=(), final_ag=True, pipe=False)
        if name == "served":
            f = self.compile(moe_kl.moe_prefill_dense_rows_body)
            fn = lambda i: f(i["x"], i["a"], n, L["gate_b"], i["rmask"], L, su, sd, top_k=8,  # noqa: E731
                             scaling=math.sqrt(8.0), W=W, tsel=tsel, rm_all=i["rm_all"], **co)
        elif name in layer:
            kw = layer[name]
            f = self.compile(layer_body)
            fn = lambda i: f(i["x"], i["a"], n, i["rmask"], L, su, sd,  # noqa: E731
                             {k: i["given"][k] for k in kw["have"]}, W=W, tsel=tsel, rm_all=i["rm_all"], **kw, **co)
        else:
            gv = lambda i, *k: [i["given"][v] for v in k]  # noqa: E731
            f, a = {
                "p_head": (do_head, lambda i: (i["x"], i["a"], n, i["rmask"], tsel)),
                "p_router": (do_router, lambda i: (i["given"]["head"][1], L)),
                "p_route_ag": (do_route_ag, lambda i: (*i["given"]["route_loc"], i["given"]["head"][1], self.ag_world)),
                "p_tables": (do_tables, lambda i: (i["given"]["route"], i["rm_all"], L, W)),
                "p_rows_ag": (lambda t: self.ag_world(t), lambda i: (i["given"]["head"][1],)),
                "p_kernel": (do_kernel, lambda i: (*gv(i, "rows", "tables"), L)),
                "p_kernel223": (do_kernel, lambda i: (*gv(i, "rows", "tables"), L, self.kern223)),
                "p_plane_sum": (do_plane_sum, lambda i: gv(i, "planes")),
                "p_shared": (do_shared, lambda i: (*gv(i, "rows"), su, sd)),
                "p_cat": (do_cat, lambda i: gv(i, "routed", "shared")),
                "p_reduce_scatter": (lambda t: self.rs_world(t), lambda i: gv(i, "both")),
            }[name]
            cf = self.compile(f)
            fn = lambda i: cf(*a(i))  # noqa: E731
        self.fns[key] = fn
        return fn

    PIECE_REGIONS = (("p_head", "head"), ("p_router", "route_loc"), ("p_route_ag", "route"), ("p_tables", "tables"),
                     ("p_rows_ag", "rows"), ("p_kernel", "planes"), ("p_plane_sum", "routed"), ("p_shared", "shared"),
                     ("p_cat", "both"), ("p_reduce_scatter", "red"))

    def fake_given(self, R: int) -> dict:
        """Uninitialised tensors of the removed pieces' shapes, to compile the regions before anything has run."""
        import torch
        H, T, Rl, W = self.H, self.dp * R, R // self.tp, self.capacity(self.dp * R)
        b, f, i = torch.bfloat16, torch.float32, torch.int32
        e = lambda *s, d=b: torch.empty(*s, dtype=d, device=self.dev)  # noqa: E731
        return dict(head=(e(Rl, H, d=f), e(Rl, H)), route_loc=(e(Rl, 8, d=f), e(Rl, 8, d=i)), route=e(T, 32, d=f),
                    tables=(e(W, 1, d=i), e(W, 128, d=i), e(2, 1, d=i), e(W, 128, d=f)), rows=e(T, H),
                    planes=e(2 * (T + 1), H), routed=e(T, H), shared=e(T, H), both=e(T, 2 * H), red=e(Rl, 2 * H))

    # -------------------------------------------------------------------------------------- running
    def wait(self, out):
        while isinstance(out, (tuple, list)):
            out = out[0]
        out.reshape(-1)[:1].cpu()

    def times(self, fn, inp, n_sync: int, n_pipe: int, inflight: int = 4):
        self.wait(fn(inp))
        ts = []
        for _ in range(n_sync):
            t = time.perf_counter()
            self.wait(fn(inp))
            ts.append((time.perf_counter() - t) * 1e3)
        held = []
        t = time.perf_counter()
        for _ in range(n_pipe):
            held.append(fn(inp))
            if len(held) > inflight:
                self.wait(held.pop(0))
        self.wait(held[-1])
        return statistics.median(ts), (time.perf_counter() - t) * 1e3 / n_pipe

    def capture(self, inp):
        """Fill inp["given"] by running the pieces one after another; check the routing that came out."""
        torch = self.torch
        for region, name in self.PIECE_REGIONS:
            out = self.region(region, inp["R"])(inp)
            inp["given"][name] = tuple(out) if isinstance(out, (tuple, list)) else out
            self.wait(out)
        rg = inp["given"]["route"].cpu()
        got = rg[:, :8].to(torch.int64).sort(1).values
        if not torch.equal(got, inp["ids"].sort(1).values):
            raise RuntimeError(f"{inp['name']}: the router did not pick the intended experts "
                               f"({int((got != inp['ids'].sort(1).values).any(1).sum())} rows differ)")
        inp["items"] = int(inp["given"]["tables"][2].cpu().max())

    def reference_error(self, inp, y) -> float:
        """Relative error of the served output `y` [R, H] on sampled valid rows against fp32 math on the CPU."""
        import torch.distributed as dist
        torch = self.torch
        s = torch.linspace(0, inp["valid"] - 1, 8).long()
        h = inp["given"]["rows"].cpu()[s].float()
        rg = inp["given"]["route"].cpu()[s]
        rms = lambda t: t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-12)  # noqa: E731
        up, us, down, ds, nw = self.ref_w
        routed = torch.zeros(len(s), self.H)
        for j in range(self.E_L):
            w = (rg[:, 8:16] * (rg[:, :8] == self.rank * self.E_L + j)).sum(1, keepdim=True)
            if float(w.abs().sum()):
                z = torch.relu(h @ (up[j].float() * us[j])).square()
                routed += w * rms(z @ (down[j].float() * ds[j])) * nw[j]
        su, sd = (t.float() for t in self.sh_cpu)
        shared = torch.relu(h @ su.T).square() @ sd
        both = torch.cat([routed, shared], 1)
        dist.all_reduce(both)
        f = rms(rms(both[:, :self.H] + rms(both[:, self.H:])))
        a = 0.5  # the residual gates at weight 0
        b = math.sqrt(1.5) * math.exp(-0.5 * math.log(2.0))
        own = (s // inp["R"]) == self.g
        err = torch.zeros(2, dtype=torch.float64)
        if own.any():
            loc = s[own] % inp["R"]
            v = inp["x"].cpu()[loc]
            ref = a * f[own] + b * (a * rms(v) + b * v)
            got = y.cpu()[loc].float()
            err[0], err[1] = (got - ref).square().sum(), ref.square().sum()
        dist.all_reduce(err)
        return float((err[0] / err[1]).sqrt())

    def compare(self, name, inp, out):
        """(bitwise, rel L2) of an arm's output on this rank against the served layer's."""
        torch = self.torch
        y = (out[0] if isinstance(out, (tuple, list)) else out).cpu()
        ref = inp["ref"]
        if y.shape[0] != ref.shape[0]:  # no final all-gather: this rank's own block
            Rl = y.shape[0]
            ref = ref[self.t * Rl:(self.t + 1) * Rl]
        if not torch.isfinite(y).all():
            return False, float("inf")
        rel = float((y.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-30))
        return torch.equal(y, ref), rel


def _gathered(obj):
    import torch.distributed as dist
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def used_rows(planes):
    """The kernel's output without row T of each program's plane: a scratch row nothing reads. (Padding slots carry
    index -1, which for program 1 is program 0's row T, so it holds leftovers and differs between calls.)"""
    T1 = planes.shape[0] // 2
    return planes.view(2, T1, planes.shape[1])[:, :T1 - 1]


def _digest(planes) -> str:
    import torch
    t = used_rows(planes.cpu())
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy()).hexdigest()[:16]


def layer_arms():
    return ["served"] + [a for a, _, _ in CHAIN] + [a for a, _, _ in LOO] + ["nopipe", "sq223"]


def compile_list(R: int, compact) -> list:
    return [(a, R) for a in layer_arms() + [p for p, _ in Bench.PIECE_REGIONS] + ["p_kernel223"]] + \
        [(p, r) for r in compact for p in ["served"] + [q for q, _ in Bench.PIECE_REGIONS]]


def run_rank(rank: int, args, coll, lay, dev, cpu: bool, log, beat) -> dict | None:
    """All phases on one rank. Returns the result dict on rank 0."""
    import torch
    import torch.distributed as dist
    sync = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731
    t_start = time.time()
    b = Bench(rank, args, coll, lay, dev, cpu)
    R, T = args.R, lay.attn_dp * args.R
    res = dict(meta=dict(R=R, T=T, world=lay.world, routing="recorded counts" if args.counts_b64 else "SKEW_SHARE",
                         rounds=args.rounds, n_sync=args.n_sync, n_pipe=args.n_pipe), rows=[], failed=[], phases={})

    def phase(name):
        beat(name)
        res["phases"][name] = round(time.time() - t_start, 1)
        log(f"phase {name}")

    def over_budget():
        o = [time.time() - t_start > args.budget_min * 60]
        dist.broadcast_object_list(o, src=0)
        return o[0]

    inputs = [b.make_input("real", R, T), b.make_input("real", R, T // 2), b.make_input("real", R, T // 4),
              b.make_input("balanced", R, T)]
    compact = [b.make_input("real", r, lay.attn_dp * r) for r in (R // 4, R // 2)]
    if not cpu:  # every rank compiles its share (as the engine's warm-up does); then all ranks load from the cache
        phase("compile")
        from libtorch_neuronx_lite.compile.native_backend import native_precompile
        fake = {i["R"]: dict(i, given=b.fake_given(i["R"])) for i in inputs[:1] + compact}
        with native_precompile():
            for name, r in compile_list(R, [i["R"] for i in compact])[rank::lay.world]:
                b.region(name, r)(fake[r])
        del fake
        sync()

    # ---- values of the pieces, the served output, and every arm's output check (doubles as the kernels' self-test)
    phase("check")
    check = {}
    for inp in inputs + compact:
        beat(f"check {inp['name']} pieces")
        b.capture(inp)
        inp["ref"] = b.region("served", inp["R"])(inp).cpu()
        err = b.reference_error(inp, inp["ref"])
        res["rows"].append(dict(kind="reference", input=inp["name"], rel_l2=err,
                                items=_gathered(inp["items"])))
        log(f"{inp['name']}: served vs fp32 reference rel L2 {err:.2e}")
        if not err < 1e-2:
            raise RuntimeError(f"{inp['name']}: the served layer is off its fp32 reference by {err}")
    for inp in inputs:
        for name in layer_arms():
            beat(f"check {inp['name']} {name}")
            r = _gathered(b.compare(name, inp, b.region(name, R)(inp)))
            check[inp["name"], name] = dict(bitwise=all(v[0] for v in r), rel_l2=max(v[1] for v in r))
        same = torch.equal(used_rows(b.region("p_kernel223", R)(inp).cpu()), used_rows(inp["given"]["planes"].cpu()))
        check[inp["name"], "p_kernel223"] = dict(bitwise=all(_gathered(same)), rel_l2=0.0 if same else float("inf"))
    for (i, a), c in check.items():
        if not (c["bitwise"] or c["rel_l2"] <= CHECK_REL):
            res["failed"].append(f"{i}/{a}")
        res["rows"].append(dict(kind="check", input=i, arm=a, **c))
    log(f"output checks: {len(check)} arms x inputs, failed {res['failed']}, "
        f"not bitwise {[f'{i}/{a}' for (i, a), c in check.items() if not c['bitwise']]}")

    # ---- timing, arms interleaved, order reversed every other round
    phase("time")
    work = [(i, a) for i in inputs for a in layer_arms() + [p for p, _ in b.PIECE_REGIONS] + ["p_kernel223"]] + \
        [(i, "served") for i in compact]
    acc: dict = {}
    for k in range(args.rounds):
        if over_budget():
            log(f"budget reached before round {k}")
            break
        for inp, name in (work if k % 2 == 0 else work[::-1]):
            beat(f"time {inp['name']} {name}")
            sync()
            acc.setdefault((inp["name"], name), []).append(
                b.times(b.region(name, inp["R"]), inp, args.n_sync, args.n_pipe))
    med = {}
    for key, v in acc.items():
        per_rank = _gathered([statistics.median(c) for c in zip(*v)])
        rounds = _gathered([p for _, p in v])
        s, p = max(r[0] for r in per_rank), max(r[1] for r in per_rank)  # the slowest rank paces the layer
        med[key] = (s, p)
        res["rows"].append(dict(kind="time", input=key[0], arm=key[1], sync_ms=s, pipe_ms=p, rank0=per_rank[0],
                                pipe_rounds=[max(r[k] for r in rounds) for k in range(len(v))]))

    # ---- the expert kernel alone on the busiest rank's tables: active ranks and item counts
    phase("contention")
    inp = inputs[0]
    items = _gathered(int(inp["given"]["tables"][2].cpu().max()))
    hot = items.index(max(items))
    tab = [[t.cpu() for t in inp["given"]["tables"]] if rank == hot else None]
    dist.broadcast_object_list(tab, src=hot)
    kern = b.region("p_kernel", R)
    w = lay.world
    chip = 4 if w >= 16 else 2
    sets = {"1": [0], "4": list(range(chip)), "8": list(range(2 * chip)), "8spread": list(range(0, w, chip))[:8],
            "64": list(range(w))}
    k_ms: dict = {}
    n_full = max(items)
    for n_it in [n_full] + [n for n in (1, 2, 4, 8) if n < n_full]:
        given = dict(inp["given"], tables=tuple(t.to(dev) for t in (tab[0][0], tab[0][1],
                                                                    tab[0][2].clamp_max(n_it), tab[0][3])))
        inp_k = dict(inp, given=given)
        for sname, act in (sets.items() if n_it == n_full else [(s, sets[s]) for s in ("1", "64")]):
            if over_budget():
                break
            beat(f"contention {sname} items {n_it}")
            sync()
            mine = None
            if rank in act:
                v = [b.times(kern, inp_k, args.n_sync, args.n_pipe) for _ in range(args.rounds)]
                mine = [statistics.median(c) for c in zip(*v)]
            sync()
            got = _gathered((mine, _digest(kern(inp_k)) if rank in act else None))
            on = [g[0] for g in got if g[0]]
            digests = {g[1] for g in got if g[1]}
            k_ms[n_it, sname] = (on[0], max(o[1] for o in on), digests)
            ok = len(digests) == 1 and digests == k_ms[n_it, "1"][2]
            if not ok:
                res["failed"].append(f"k_{sname}/items{n_it}")
            res["rows"].append(dict(kind="kernel", active=sname, items=n_it, core0_sync_ms=on[0][0],
                                    core0_pipe_ms=on[0][1], max_pipe_ms=max(o[1] for o in on), same_output=ok))

    phase("done")
    if rank:
        return None
    main_in = inputs[0]["name"]
    pipe = {a: med[main_in, a][1] for a in layer_arms() if (main_in, a) in med}
    if len(pipe) == len(layer_arms()):
        pipe["balanced"] = med[inputs[3]["name"], "served"][1]
        pipe["served_1024"] = med[inputs[2]["name"], "served"][1]
        pipe["compact_1024"] = med[compact[0]["name"], "served"][1]
        pipe.update({f"k_{s}": v[0][1] for (n, s), v in k_ms.items() if n == n_full})
        rounds = next(r["pipe_rounds"] for r in res["rows"]
                      if r["kind"] == "time" and (r["input"], r["arm"]) == (main_in, "copy"))
        res["decision"] = decide(pipe, {"served": med[main_in, "served"][0]}, max(rounds) - min(rounds))
        res["decision"]["findings"]["kernel_ms_per_item"] = {
            s: (k_ms[n_full, s][0][1] - k_ms[1, s][0][1]) / (n_full - 1)
            for s in ("1", "64") if n_full > 1 and (n_full, s) in k_ms and (1, s) in k_ms}
    return res


def _child(rank: int, port: int, cores: list, args) -> None:
    import threading
    cpu = args.cpu
    if cpu:
        os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    else:
        os.environ.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(cores[rank]),
                          NEURON_RT_DISABLE_EXECUTION_BARRIER="1")
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "120")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1 if cpu else int(os.environ.get("ERGO_RANK_THREADS", "2")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=args.world)
    os.chdir(tempfile.mkdtemp(prefix=f"pmoe{rank}_"))  # neuronx-cc writes its logs into the working directory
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
                print(f"STALL rank {rank}: no progress for {args.stall_s} s at {state['at']}", flush=True)
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()
    try:
        from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
        lay = make_layout(args)
        if cpu:
            dev = torch.device("cpu")
        else:
            import libtorch_neuronx_lite  # noqa: F401
            dev = torch.device("neuron:0")
            torch.zeros(1, device=dev).cpu()
        with torch.no_grad():
            res = run_rank(rank, args, make_coll(lay, rank, cpu=cpu), lay, dev, cpu, log, beat)
    except BaseException as e:  # the other ranks sit in a collective: leave at once, the launcher stops them
        import traceback
        traceback.print_exc()
        print(f"FAIL rank {rank} at {state['at']}: {type(e).__name__}: {e}", flush=True)
        os._exit(5)
    failed = 0
    if rank == 0:
        Path(args.out, "prefill_moe_bench.json").write_text(json.dumps(res, indent=1))
        for r in res["rows"]:
            print("ROW " + json.dumps(r), flush=True)
        print("DECISION " + json.dumps(res.get("decision", "incomplete: budget reached")), flush=True)
        failed = 4 if res["failed"] else 0 if "decision" in res else 6
    dist.all_reduce(torch.zeros(1))
    os._exit(failed)


def make_layout(args):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS, LayoutConfig
    if not args.cpu:
        return PRESETS[LAYOUT]
    w = args.world
    return LayoutConfig(name="cpu", replicas=1, attn_tp=w // 2, attn_dp=2, moe_ep=w, dense_tp=w, lm_tp=w, cores=w)


# ------------------------------------------------------------------------------------------------ compile only
def compile_only(args) -> int:
    """Rank 0's graph of every region through neuronx-cc on a host without NeuronCores: placeholder device tensors and
    a fake 64-rank process group. Prints the seconds each cold compile takes."""
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import torch
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    os.chdir(tempfile.mkdtemp(prefix="pmoe_cc_"))
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=args.world)
    from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
    from libtorch_neuronx_lite.compile.native_backend import native_precompile
    from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
    bad = 0
    new_group = dist.new_group
    dist.new_group = lambda ranks, backend=None: new_group(ranks, backend="fake")
    with lite_compile_only(), torch.no_grad():
        lay = make_layout(args)
        b = Bench(0, args, make_coll(lay, 0), lay, torch.device("neuron:0"), False)
        only = [s for s in args.only.split(",") if s]
        sizes = [args.R // 4, args.R // 2]
        inp = {}
        for name, R in compile_list(args.R, sizes):
            if only and name not in only:
                continue
            if R not in inp:
                inp[R] = dict(b.make_input("real", R, lay.attn_dp * R), given=b.fake_given(R))
            t = time.time()
            try:
                with native_precompile():
                    b.region(name, R)(inp[R])
                r = dict(ok=True)
            except Exception as e:  # noqa: BLE001 - report every region
                r, bad = dict(ok=False, error=f"{type(e).__name__}: {e}"[-600:]), bad + 1
            print("COMPILE " + json.dumps(dict(region=name, R=R, s=round(time.time() - t, 1), **r)), flush=True)
    return 1 if bad else 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Prefill MoE layer time by piece removal (see the module docstring)")
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--R", type=int, default=1024, help="rows per DP group (the served SP bucket)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--n-sync", type=int, default=12)
    ap.add_argument("--n-pipe", type=int, default=24)
    ap.add_argument("--counts-b64", default="", help="recorded tokens per expert: base64(zlib(uint16[256]))")
    ap.add_argument("--stall-s", type=float, default=300, help="exit when a rank makes no progress for this long")
    ap.add_argument("--budget-min", type=float, default=40, help="no new timing round after this many minutes")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/prefill_moe_bench"))
    ap.add_argument("--cpu", action="store_true", help="smoke test: tiny model, gloo ranks, NKI simulator")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--only", default="", help="--compile-only: comma list of regions")
    return ap


def main(argv=None) -> int:
    import multiprocessing as mp
    import resource
    args = parser().parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.counts_b64:
        assert re.fullmatch(r"[A-Za-z0-9+/=]+", args.counts_b64) and len(counts_from_b64(args.counts_b64)) == 256
    root = str(Path(__file__).resolve().parents[5])
    if root not in sys.path:
        sys.path.insert(0, root)
    args.kernel_dir = tempfile.mkdtemp(prefix="pmoe_kern_")
    if args.compile_only:
        return compile_only(args)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    (Path(args.kernel_dir) / "moe_prefill_nki_sq223.py").write_text(sq223_source())

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    cores = list(range(args.world))
    if not args.cpu:
        vis = sorted(int(c) for c in os.environ.get("NEURON_RT_VISIBLE_CORES", "").split(",") if c.strip())
        lay = make_layout(args)
        assert args.world == 64 and len(vis) >= 64, f"needs 64 NeuronCores, NEURON_RT_VISIBLE_CORES has {len(vis)}"
        cores = [vis[lay.rank_to_core(r)] for r in range(64)]
        os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{free_port()}")
    port = free_port()
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_child, args=(r, port, cores, args)) for r in range(args.world)]
    for p in ps:
        p.start()
    rc = 0
    while ps:
        for p in list(ps):
            p.join(timeout=0.2)
            if p.exitcode is not None:
                ps.remove(p)
                if p.exitcode:
                    rc = rc or (p.exitcode if p.exitcode > 0 else 1)
                    if p.exitcode not in (4, 6):  # (4 / 6: rank 0 finished, with a failed check / over budget)
                        for q in ps:
                            q.terminate()
    return rc


if __name__ == "__main__":
    sys.exit(main())
