"""Flash-Next engine: one process per logical core, SPMD over a gloo world group (see README.md).

    eng = Engine(EngineConfig(layers=range(48), world=32, tp=8, ep=32, dp_mode="split", mtp_k=1), rank, world)
    r = eng.new_request(group=g)
    nxt, d1 = eng.prefill_step([(r, chunk) if gg == g else None for gg in range(eng.n_groups)])
    out = eng.decode_step([[r, ...] per group])   # -> per group, per request: emitted tokens (1..k+1)

Every rank runs the same sequence of calls with the same arguments (the scheduler is replicated); a rank feeds
only its own attention-DP group's rows to the device (other groups' entries only update host bookkeeping). The next
ids are all-gathered in-graph, so every rank sees every group's tokens.

Speculative decoding (mtp_k = k > 0): every decode step is a verify step of L = k+1 tokens per request
([pending token, d1..dk]). GDN / PLE states after each of the L tokens go to the request's k+1 candidate slots;
the slot of the last accepted token becomes current. Rejected tokens' KV entries lie beyond seq_len and are
overwritten later. After the target step the MTP layer catches up on the L target rows (hidden = target final
streams, token = target output), giving d1 at the last accepted row; k-1 more single-row MTP steps give d2..dk.
"""

from __future__ import annotations

import fcntl
import gc
import logging
import os
import threading
import time
import weakref
from collections import OrderedDict

import numpy as np
import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hc_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as qsa_v2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as qsa_v27
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select as rsel_ops

from . import decode_lookahead
from . import decode_pd
from . import pd_export
from . import program as prog
from .config import EngineConfig, pick_bucket, warmed_shape
from .host_kv import HOST_KV_KINDS, HOST_KV_KINDS_NORAW, HostKV, RestoreStager, async_restore_enabled
from .host_plane import HostPlane
from .ple_host import RING_FDS_ENV, HostNgramTable, SharedEmbed
from .state import BLOCK, Alloc, Request, StateManager, bank_to_slot, copy_slot, slot_to_bank
from .weights import load_rank_weights

I64, I32 = torch.int64, torch.int32
# per-copy host tier lines (spill / restore): debug level, off unless logging is configured for it
_host_log = logging.getLogger(__name__)
_SYNC_INPUTS = __import__("os").environ.get("FLASHNEXT_SYNC_INPUTS", "0") == "1"
_SYNC_RESET = __import__("os").environ.get("FLASHNEXT_SYNC_RESET", "1") == "1"
_DEBUG_DUMP = __import__("os").environ.get("FLASHNEXT_DEBUG_DUMP", "")
# Defer prefill `ple_emb` / `ngram_ctx` (and next-step `_ple_prefetch`) until right before the first region that reads
# them (`L1.ple_post`, r3 under `layer` / r2 under `gdn_layer`) so `embed` and `L0` run while the 20 MiB PLE H2D runs.
# EngineConfig.prefill_defer_ple (the served T4096 prefill pools') turns it on; a non-empty value of this overrides.
PREFILL_DEFER_PLE_ENV = "FLASHNEXT_PREFILL_DEFER_PLE"
# The decode chain's launch path (Engine._chain_launch): its inputs that Region 0 does not read are built right before
# their first reader region (`_DEFER_*`: Region 0 launches at once while NeuronCore overlaps the remaining CPU / H2D
# prep), the PLE embed runs on a background HostPlane worker submitted right before Region 0, small (<= 1 MiB)
# transient inputs are copied into 2-slot ping-pong device buffers (no per-step `nrt_tensor_allocate` / `_free` on
# the inter-step critical path) and the chain's outputs go to a 2-slot output bank (`rt.out_reuse_scope`).
H2D_REUSE_MAX_BYTES = 1 << 20
OUT_REUSE_MAX_TAGS = 2  # keep at most 2 LRU (g, B, C, L) output banks (~<= 94 MB at C=262k + 131k)
_DEFER_SLOTS = frozenset(("slots", "out_slots"))
_DEFER_STATIC_KV = frozenset(("block_tables", "comp_slots"))
_DEFER_CHAIN_MOE_LIVE = frozenset(("chain.moe_live",))
_DEFER_PLE = frozenset(("ple_rows", "ple_emb", "ngram_ctx"))
_DEFER_POS = frozenset(("positions",))
_DEFER_HEAD = frozenset(("samp", "drafts", "ndrafts", "acc_force"))


def prefill_defer_ple_enabled(env=None, default: bool = False) -> bool:
    v = (os.environ if env is None else env).get(PREFILL_DEFER_PLE_ENV, "").strip().lower()
    return v not in ("0", "false", "no", "off") if v else default


def _ple_build_ctx_arr(ple_spec: list, B: int, L: int, nk: int, eos: int) -> np.ndarray:
    """Build `[B * L, nk]` int64 PLE n-gram contexts from lightweight `(ngram_ctx, toks)` pairs (bit-exact with
    `[(r.ngram_ctx + list(toks[:j]))[-nk:] for r, toks in rows for j in range(len(toks))]` + EOS pad)."""
    ctx_arr = np.full((B * L, nk), eos, dtype=np.int64)
    if nk == 2:
        row = 0
        for ng, toks in ple_spec:
            nt = len(toks)
            if len(ng) >= 2 and nt > 0:
                c0, c1 = ng[-2], ng[-1]
                ctx_arr[row, 0] = c0
                ctx_arr[row, 1] = c1
                if nt > 1:
                    t0 = toks[0]
                    ctx_arr[row + 1, 0] = c1
                    ctx_arr[row + 1, 1] = t0
                    prev = t0
                    for j in range(2, nt):
                        tj = toks[j - 1]
                        ctx_arr[row + j, 0] = prev
                        ctx_arr[row + j, 1] = tj
                        prev = tj
                row += nt
            else:
                ng_l = list(ng)
                for j in range(nt):
                    c = (ng_l + list(toks[:j]))[-nk:]
                    ctx_arr[row, :len(c)] = c
                    row += 1
        return ctx_arr
    row = 0
    for ng, toks in ple_spec:
        ng_l = list(ng)
        for j in range(len(toks)):
            c = (ng_l + list(toks[:j]))[-nk:]
            ctx_arr[row] = c
            row += 1
    return ctx_arr


def _ple_embed_rows(ple_host, ids_arr: np.ndarray, ple_spec: list, B: int, L: int, nk: int, eos: int):
    """Background HostPlane worker entrypoint: constructs `ctx_arr` off the main thread and embeds PLE rows."""
    return ple_host._embed(ids_arr.astype(np.int64).reshape(-1, 1),
                           _ple_build_ctx_arr(ple_spec, B, L, nk, eos), None)


def _ple_embed_rows_timed(ple_host, ids_arr: np.ndarray, ple_spec: list, B: int, L: int, nk: int, eos: int):
    """_ple_embed_rows with the job's perf_counter start / end (plan 141's bench timers, Engine.dec_tm set)."""
    t0 = time.perf_counter()
    emb = _ple_embed_rows(ple_host, ids_arr, ple_spec, B, L, nk, eos)
    return emb, t0, time.perf_counter()


def _close_ple_plane(plane) -> None:
    if plane is not None:
        try:
            plane.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup in finalizer
            pass


def _reset_slot(pools: dict, slot):
    for p in pools.values():
        p[slot] = torch.zeros_like(p[slot])
    return slot + 0


def _debug_logits(streams, w_final, w_head, rows, eps: float = 1e-6, hc: int = 4):
    fn = hc_ops.hc_mix_nki if "nki_wd" in w_final else hc_ops.hc_mix_torch
    x, _ = hc_ops.call_mix(fn, streams, w_final, eps, hc)
    xs = x.index_select(0, rows)
    if "lm_head_t" in w_head:
        return torch.matmul(xs, w_head["lm_head_t"]).float().contiguous()
    return head_ops.lm_head_torch(xs, w_head["lm_head"]).contiguous()


def make_groups(world: int, tp: int, rank: int):
    """World + contiguous TP groups. Every rank creates every cell (torch.distributed requires it) and registers
    the full partition with the lite runtime's mesh registry (as vllm-neuron's NeuronGroupCoordinator)."""
    import torch.distributed as dist

    if tp == world:
        return dist.group.WORLD, dist.group.WORLD
    return _cells(world, tp, rank), dist.group.WORLD


def _cells(world: int, size: int, rank: int):
    """Contiguous groups of `size` ranks (every rank creates every cell); returns this rank's group."""
    import torch.distributed as dist
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    mesh = [list(range(g * size, (g + 1) * size)) for g in range(world // size)]
    mine = None
    for cell in mesh:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            register_mesh(pg.group_name, mesh)
            mine = pg
    return mine


def make_kv_groups(world: int, kv_shards: int, rank: int):
    """Sharded QSA cache: the kv_shards contiguous ranks holding one KV head (4 cores = one chip at tp 8)."""
    return _cells(world, kv_shards, rank)



class HostPieces:
    """A caller's host work run in pieces between region launches (Engine.run_regions `between`): fn() does one
    piece and returns True while pieces remain (any other value: done; a plain callable is one piece)."""

    def __init__(self, fn):
        self.fn, self.more, self.pieces = fn, True, 0

    def step(self) -> None:
        if self.more:
            self.pieces += 1
            self.more = self.fn() is True

class Engine:
    _own_sampling_only = True  # decode_launch only reads sampling[self.own] (pd_decode_lookahead skips other groups)
    _decode_begin_checks_writable = True  # _decode_begin enforces assert_writable (skip duplicate loop in caller)
    # the warmed decode (B, C) shapes when the warm-up covers only some (plan 100's decode rungs: the lower
    # rungs at the served context buckets only, set by pd_rank.serve_pd): every decode step launches a warmed shape
    # (config.warmed_shape); None: the whole decode_buckets x context_buckets grid is warmed, (B, C) as picked
    decode_grid = None

    def __init__(self, ecfg: EngineConfig, rank: int, world: int, device=None, group=None, log=print):
        assert world == ecfg.world, (world, ecfg.world)
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.dev = device or rt.device(0)
        tpg, wg = make_groups(world, ecfg.tp, rank)
        self.kv_shards = ecfg.kv_shards
        qsa_ops.configure_kv_scales(ecfg.kv_k_scale, ecfg.kv_v_scale)
        qsa_ops.configure_ring_gather(ecfg.impls.get("qsa_ring_gather", "flat"))  # once per process, like the scales
        if ecfg.kv_shards > 1:  # process-global shard count of the sharded QSA ops (4 at tp 8, 2 at tp 4)
            qsa_sh.configure(ecfg.kv_shards, sink=ecfg.kv_sink)
        if ecfg.impls.get("qsa_decode_scores") == "fused_pd_v4":  # the 200M front's L per row count: this engine's
            qsa_sh._FPD.configure_rows(ecfg.decode_buckets, ecfg.mtp_k + 1)  # buckets (B4 verify vs B12 pass 2)
        self.window = ecfg.prefill_window if ecfg.prefill_varlen == "window" else 0
        self.kv_shard = (rank % ecfg.tp) % self.kv_shards
        kvg = make_kv_groups(world, self.kv_shards, rank) if self.kv_shards > 1 else None
        # plan 104: the V2.7 union back's K_PREP_V2 split between a kv_shard's two ranks (its exchange runs over the
        # TP group: no new group)
        self.prep_pair = qsa_v2.prep_pair_active(ecfg)
        prog.set_groups(tpg, wg, kvg)
        self._tpg = tpg
        self.lay = prog.layout_of(ecfg)
        self.tp_rank = rank % ecfg.tp
        self.n_groups = ecfg.dp if self.lay.split else 1
        self.own = rank // ecfg.tp if self.lay.split else 0
        t0 = time.time()
        W = load_rank_weights(ecfg, rank, self.dev, log=log)
        self.cfg = W["cfg"]
        self.weights = W
        # host n-gram table (ple_table "host"): the PLE layer's rows are gathered on the host every step
        ple_layers = [i for i, lw in W["layers"].items() if "ple" in lw]
        self.ple_host = None
        if ecfg.ple_table == "host" and ple_layers:
            if len(ple_layers) > 1:  # one step input ple_emb: the checkpoint has a single PLE layer
                raise ValueError(f"ple_table 'host' supports one PLE layer, got {ple_layers}")
            self.ple_host = HostNgramTable(ecfg.model_dir, self.cfg, ple_layers[0])
            if self.tp_rank == 0:  # one reader per TP group: the page cache is shared
                self.ple_host.prefetch()
        self.ple_shared = None  # the TP group's shared window-step rows (SharedEmbed), prefill window engines
        self.ple_resident = None  # make_resident's report once its startup thread finished
        self._ple_lock_fd = None
        self._build = None  # prefill_windows' input-build timers while it builds (build_split)
        self.build_split = None
        # PLE prefetch (plan 57 Job E, prefill window engines with host PLE rows; FLASHNEXT_PLE_PREFETCH=0: off): the
        # scheduler sets ple_next = its prediction of this group's next window step [(window, tokens, ctx)] before
        # prefill_windows, which embeds this rank's share of it on the table's prefetch thread once its own inputs
        # are built; the next build reuses the rows of every window that matches exactly (HostNgramTable.embed_windows)
        self.ple_prefetch_on = False
        self.ple_next = None
        if self.ple_host is not None:
            self._ple_setup(ecfg, log)
        self.fused_moe_self_test = None
        self.esplit_pd_self_test = None
        self.host_test_released = None  # bytes of the MoE self-test's host operands dropped after it (ready report)
        if decode_pd.uses_fused(ecfg):  # PD_DECODE_8C: plan 50's fused decode MoE kernel, device self-test
            # at every world-gathered row count it runs: per decode bucket B the verify / MTP pass-1 step (B x (k + 1)
            # rows per group) and MTP pass 2 (B rows per group), and a full 256-row slice (the bench's prefill
            # chunks); padded rows per group when moe_pad_rows pads them (B10's 30 rows -> 32)
            # (v2: the decode rows only, no prefill-like forward launches it; plus its in-region form at the largest)
            G = self.n_groups
            v2 = decode_pd.uses_v2(ecfg)
            v2g = decode_pd.uses_v2g(ecfg)
            raw_dec = sorted({self.lay.slice_rows(b * n) * G for b in ecfg.decode_buckets for n in (ecfg.mtp_k + 1, 1)})
            dec = sorted({decode_pd.v2_launch_rows(T, v2g=False) if v2 else T for T in raw_dec})
            dec_v2g = sorted({decode_pd.v2_launch_rows(T, v2g=True) for T in raw_dec}) if v2g else None
            fr = dec if v2 else sorted(set(dec) | {decode_pd.FUSED_T})
            self.fused_moe_self_test = decode_pd.fused_self_test(
                W["layers"][next(iter(W["layers"]))]["moe"], self.dev, rows=tuple(fr), groups=G,
                log=lambda m: log(f"[rank {rank}] {m}"), v2=v2, decode_rows=tuple(dec) if v2 else None,
                v2g=v2g, v2g_rows=tuple(dec_v2g) if v2g else None)  # plan 86: v2g against v2 after v2's checks
            freed = self.host_test_released = decode_pd.release_host_test()  # not needed again (plan 62 residual)
            gc.collect()
            log(f"[rank {rank}] fused MoE self-test host operands released: {freed / 1e9:.2f} GB")
        elif moe_prefill_v2.uses(ecfg):  # moe_routed fp8_prefill_v24: device self-test on every rank (its checks
            # hold collectives): K1, K2, the experts and the world block, then the V2.6 arm against v25_ovl_pre_r1
            assert self.window, "moe_routed fp8_prefill_v24: the varlen window prefill (prefill_varlen 'window')"
            self.prefill_v2_self_test = moe_prefill_v2.self_test(
                W["layers"][next(iter(W["layers"]))]["moe"], self.dev, world, rank,
                max(ecfg.prefill_buckets) // ecfg.tp * world, ag=lambda x: prog._all_gather(x, "world"),
                rs=lambda x: prog._reduce_scatter(x, "world"), ar=lambda x: prog._all_reduce(x, "world"),
                log=lambda m: log(f"[rank {rank}] {m}"), v24=moe_prefill_v2.uses_v24(ecfg))
            freed = self.host_test_released = decode_pd.release_host_test()
            log(f"[rank {rank}] prefill_v2 MoE self-test host operands released: {freed / 1e9:.2f} GB")
        elif moe_esplit_pd.uses(ecfg):  # plan 55's prefill MoE arm: device self-test at the step's world rows
            # (the window prefill's sequence-parallel slices gathered over the world: 8192 at PD_PREFILL_4C), every
            # rank (its checks hold collectives)
            assert self.window, "moe_routed fp8_esplit_pd: the varlen window prefill (prefill_varlen 'window')"
            self.esplit_pd_self_test = moe_esplit_pd.self_test(
                W["layers"][next(iter(W["layers"]))]["moe"], self.dev, world, rank,
                max(ecfg.prefill_buckets) // ecfg.tp * world, ag=lambda x: prog._all_gather(x, "world"),
                rs=lambda x: prog._reduce_scatter(x, "world"), ar=lambda x: prog._all_reduce(x, "world"),
                log=lambda m: log(f"[rank {rank}] {m}"))
            if moe_esplit_pd.uses_x8(ecfg):  # plan 72's arm: its kernels bitwise against the arm just checked
                self.esplit_pd_self_test["x8"] = moe_esplit_pd.self_test_x8(
                    W["layers"][next(iter(W["layers"]))]["moe"], self.dev, world, rank,
                    max(ecfg.prefill_buckets) // ecfg.tp * world, ag=lambda x: prog._all_gather(x, "world"),
                    rs=lambda x: prog._reduce_scatter(x, "world"), ar=lambda x: prog._all_reduce(x, "world"),
                    log=lambda m: log(f"[rank {rank}] {m}"))
            # the arm loads through decode_pd.fused_device_weights(keep_host=True) and its self-test reads those host
            # operands: drop them now, before plan 62's RAM guard measures the tree at ready (~0.6 GB+ per rank)
            freed = self.host_test_released = decode_pd.release_host_test()
            log(f"[rank {rank}] esplit MoE self-test host operands released: {freed / 1e9:.2f} GB")
        elif W["format"] == "fp8":  # in-graph FP8 dequantization: device self-test before serving
            moe_ops.fp8_self_test(W["layers"][next(iter(W["layers"]))]["moe"], self.dev, log=log)
            routed = ecfg.impls.get("moe_routed")
            if getattr(moe_ops.IMPLS["routed_experts"].get(routed), "fp8_native", False):  # new kernel: self-test
                # every prefill bucket (each runs the gathered prefill kernel, or the grouped dequant off the 128
                # grid), the decode edges; host fp32 references, nothing large enters a compiled region
                rows = {1, max(ecfg.decode_buckets), *ecfg.prefill_buckets}
                if self.window:  # varlen windows: the world-gathered prefill rows (PD_PREFILL_4C: 8192 at EP16)
                    rows.add(max(ecfg.prefill_buckets) // ecfg.tp * world)
                rows = sorted(rows)
                moe_ops.fp8_routed_self_test(W["layers"][next(iter(W["layers"]))]["moe"], self.dev, rows=rows,
                                             routed=routed, log=log)
        if ecfg.impls.get("hc_mix") in hc_ops.NKI_LAYOUTS:  # new kernels: device self-test before serving
            # at this engine's smallest and largest decode steps and its largest prefill chunk (HC is replicated:
            # every rank mixes every row)
            hc_ops.nki_self_test(self.dev, self.cfg.hidden_size, log=log, rows=tuple(sorted({
                min(ecfg.decode_buckets), max(ecfg.decode_buckets) * (ecfg.mtp_k + 1), max(ecfg.prefill_buckets)})),
                impl=ecfg.impls["hc_mix"])
        self.lm_head_world_report = None
        if getattr(ecfg, "lm_head_world", "0") != "0":
            # plan 151: the world-vocab heads bit for bit today's TP heads at every head row count this engine runs,
            # on the served kernel variant (raises on any mismatch, every rank alike)
            self.lm_head_world_report = self.lm_head_world_self_test(log=log)
        self.comp_slot_on = qsa_sh._FPD.comp_slot_enabled(ecfg)
        self.state = StateManager(ecfg, self.cfg, W, self.dev, self.n_groups, self.own)
        if ecfg.impls.get("gdn_decode") == "nki_fused2":  # new kernel: device self-test before serving
            # at the largest decode step this engine runs (its largest bucket x 1 + MTP draft tokens) and its own
            # conv-pool and ssm-pool dtypes
            gl = next(lw["gdn"] for lw in W["layers"].values() if "gdn" in lw)
            conv = next(p for k, p in self.state.pools.items() if k.startswith("gdn_conv."))
            ssm = next(p for k, p in self.state.pools.items() if k.startswith("gdn_ssm."))
            gdn_ops.fused2_self_test(gl, gdn_ops.gdn_dims(self.cfg, ecfg.tp), self.dev, B=max(ecfg.decode_buckets),
                                     L=ecfg.mtp_k + 1, conv_dtype=conv.dtype, ssm_dtype=ssm.dtype, log=log)
        if ecfg.impls.get("gdn_prefill") in ("nki_wy", "nki_wy_fused"):  # plan 40 / B2: self-test at step shape
            gl = next(lw["gdn"] for lw in W["layers"].values() if "gdn" in lw)
            conv = next(p for k, p in self.state.pools.items() if k.startswith("gdn_conv."))
            ssm = next(p for k, p in self.state.pools.items() if k.startswith("gdn_ssm."))
            Tp = max(ecfg.prefill_buckets)
            gdn_ops.prefill_wy_window_self_test(gl, gdn_ops.gdn_dims(self.cfg, ecfg.tp), self.dev, T=Tp,
                                                Tw=self.window or Tp, conv_dtype=conv.dtype, ssm_dtype=ssm.dtype,
                                                impl=ecfg.impls.get("gdn_prefill"), log=log)
        self.g1_self_test = None
        if decode_pd.uses_g1(ecfg):  # plan 46's G1 decode core: device self-test at this engine's batch and pool dtypes
            gl = next(lw["gdn"] for lw in W["layers"].values() if "gdn" in lw)
            conv = next(p for k, p in self.state.pools.items() if k.startswith("gdn_conv."))
            ssm = next(p for k, p in self.state.pools.items() if k.startswith("gdn_ssm."))
            self.g1_self_test = decode_pd.g1_self_test(gl, gdn_ops.gdn_dims(self.cfg, ecfg.tp), self.dev,
                                                       B=max(ecfg.decode_buckets), L=ecfg.mtp_k + 1,
                                                       conv_dtype=conv.dtype, ssm_dtype=ssm.dtype,
                                                       variant=ecfg.gdn_g1_variant, log=log)
        self.qsa_decode_self_test = None
        if ecfg.sharded_decode_kernels:  # new kernels: device self-test at the largest decode shape before serving
            # on one QSA layer's own (still empty) pools: the engine's pool shape and no test pools left allocated
            # (compiled regions keep their inputs alive); rows >= 9 for the self-test's special rows
            pools = next(p for k, p in self.state.pools.items() if k.startswith("qsa_cache."))
            self.qsa_decode_self_test = qsa_sh.decode_self_test(
                self.dev, ecfg.max_pos // (ecfg.kv_shards * qsa_ops.RATIO), rows=self.decode_test_rows(),
                compile_fn=rt.compile, log=log, cache=pools, attn_impl=ecfg.impls.get("qsa_decode_attn", "torch"),
                write_impl=ecfg.impls.get("qsa_decode_write", "torch"),
                back_impl=ecfg.impls.get("qsa_decode_back", "off"),
                scores_impl=ecfg.impls.get("qsa_decode_scores", "torch"))
            gc.collect()
        self.qsa_ranksplit_self_test = None
        if qsa_sh._FPD.ranksplit_active(ecfg):
            # plan 106: the decode verify front's K_F rank split (each TP rank of a kv_shard its KV head's half of the
            # rows + one TP all-gather) bit for bit today's front (groups, vmask, K_S's inputs) at the engine's split
            # rows (B16 / B24 x L) and its largest context, on one QSA layer's own pools (every rank at once: it holds
            # the collectives; prints both sides and raises on a mismatch)
            L_v = ecfg.mtp_k + 1
            rs_rows = qsa_sh._FPD.ranksplit_rows(ecfg.decode_buckets, L_v)
            pools = next((p for k, p in self.state.pools.items() if k.startswith("qsa_cache.")), None)
            if rs_rows and pools is not None and "comp_slot" in pools:
                self.qsa_ranksplit_self_test = qsa_sh._FPD.ranksplit_self_test(
                    self.dev, ecfg.max_pos // (ecfg.kv_shards * qsa_ops.RATIO), rs_rows, L_v, tp_rank=self.tp_rank,
                    kv_shard=self.kv_shard, ag_kv=prog._ag_kv, ag_tp=prog._ag_tp, compile_fn=rt.compile,
                    log=lambda m: log(f"[rank {rank}] {m}"), cache=pools)
                gc.collect()
            else:
                log(f"[rank {rank}] qsa_front_split 'rank': no split front served (decode buckets "
                    f"{ecfg.decode_buckets} x L {L_v}); every decode front keeps today's K_F")
        env = {"w.head": prog.tensors_only(W["head"]), "w.final_hc": prog.tensors_only(W["final_hc"])}
        layers = dict(W["layers"])
        if "mtp" in W:
            layers["mtp"] = W["mtp"]
        for i, lw in layers.items():
            for k in ("attn_hc", "mlp_hc", "gdn", "qsa", "ple", "pre", "final_hc"):
                if k in lw:
                    env[f"w.L{i}.{k}"] = prog.tensors_only(lw[k])
            m = dict(lw["moe"])
            m["expert_start"] = torch.tensor([m["expert_start"]], dtype=I64).to(self.dev)
            env[f"w.L{i}.moe"] = prog.tensors_only(m)
        env.update(self.state.pools)
        # padded prefill rows run at positions up to start + T - 1 (start + n <= max_pos): pad the table
        env["rope_tab"] = qsa_ops.make_rope_table(ecfg.max_pos + max(ecfg.prefill_buckets)).to(self.dev)
        env["tp_rank"] = torch.tensor([self.tp_rank], dtype=I64).to(self.dev)
        env["kv_shard"] = torch.tensor([self.kv_shard], dtype=I64).to(self.dev)
        if getattr(ecfg, "lm_head_world", "0") != "0":  # plan 151: the world heads' combine keeps its group's ids
            env["dp_rank"] = torch.tensor([self.own], dtype=I64).to(self.dev)
        if ecfg.kv_shards > 1:  # the rank's fp32 local gid table over the largest context (decode fronts slice it)
            n_local = ecfg.max_pos // (ecfg.kv_shards * qsa_ops.RATIO)
            env["qsa_gid"] = qsa_sh.gid_table(n_local, self.kv_shard).to(self.dev)
        self.row_select_self_test = None
        row_sel = getattr(ecfg, "row_select", "index")
        if row_sel == "dma":
            # plan 165 route c: the decode MoE world row gather takes this rank's quarter without index_select(0,
            # tp_rank), by rank_select.rank_block on the static per-rank index tp_index (int32 [1, 1], the NKI
            # kernel's dynamic-offset HBM -> HBM DMAs of the quarter), built here once, beside tp_rank (no per-step
            # H2D). Start-up check (every rank alike, no collective): the kernel's side bit for bit index_select and
            # the host's quarter at every row count the gather slices, on planted bit patterns (+-0.0, +-inf, NaN
            # payloads, subnormals); raises on any mismatch or error (the engine does not start)
            env["tp_index"] = rsel_ops.rank_index(ecfg.tp, self.tp_rank).to(self.dev)
            self.row_select_self_test = rsel_ops.self_test(
                self.dev, self.row_select_rows(), self.cfg.hidden_size, ecfg.tp, compile_fn=rt.compile,
                log=lambda m: log(f"[rank {rank}] {m}"))
        self.static_env = env
        self._static_keys = frozenset(env)
        kv_dt = torch.float8_e4m3fn if ecfg.kv_dtype == "fp8" else torch.bfloat16
        comp_dt = torch.float8_e4m3fn if ecfg.comp_dtype == "fp8" else torch.bfloat16
        sparse = sorted(C // (ecfg.kv_shards * qsa_ops.RATIO) for C in ecfg.context_buckets if not qsa_sh.dense(C))
        if (ecfg.kv_shards > 1 and ecfg.impls.get("qsa_select") in qsa_sh.SELECT_LOCAL and sparse
                and ecfg.impls.get("qsa_front") != "chunk_v27"):
            # sparse prefill fronts emit the group bias by an NKI kernel: startup self-test at every sparse bucket the
            # engine serves (raises on a mismatch with the torch formula)
            widths = sorted(set(sparse))
            front_rows = (self.window,) if self.window else None  # varlen windows: the front runs per window
            for nl_ in widths:
                qsa_sh.bias_self_test(self.dev, nl_, compile_fn=rt.compile, front_rows=front_rows,
                                      local=qsa_sh.pf_route(qsa_sh.SELECT_LOCAL[ecfg.impls["qsa_select"]], nl_),
                                      comp_dtype=comp_dt)
            log(f"[rank {rank}] qsa prefill group-bias kernel self-test passed (groups {widths}, select "
                f"{ecfg.impls['qsa_select']})")
        if ecfg.kv_shards == 2 and sparse and ecfg.impls.get("qsa_prefill_attn") != "union_v27":
            qsa_sh.masked_self_test(self.dev, max(ecfg.context_buckets), T=self.window or max(ecfg.prefill_buckets),
                                    shard=self.kv_shard, compile_fn=rt.compile, kv_dtype=kv_dt,
                                    log=lambda m: log(f"[rank {rank}] {m}"))
        union_c = [C for C in ecfg.context_buckets if qsa_sh.union_pd_ok(C) or qsa_sh.union_pd_split(C)]
        if ecfg.kv_shards > 1 and ecfg.impls.get("qsa_prefill_attn") == "union_pd" and union_c:
            # plan 45's union back (sparse prefill back at C >= UNION_PD_MIN_C): startup self-test at the engine's
            # chunk rows and every union bucket it serves, the two-half buckets in the split form they run in (plan
            # 60), and the window back's region shape: every window of a step in one region; with
            # EngineConfig.union_pad_rows also the pad-row mask (plan 62 (g)) (raises on a mismatch)
            qsa_sh.union_pd_self_test(self.dev, self.window or max(ecfg.prefill_buckets), set(union_c),
                                      compile_fn=rt.compile, log=lambda m: log(f"[rank {rank}] {m}"),
                                      windows=max(ecfg.prefill_buckets) // self.window if self.window else 1,
                                      kv_dtype=kv_dt, pad_rows=bool(getattr(ecfg, "union_pad_rows", False)))
        if self.window and ecfg.kv_shards == 2 and ecfg.impls.get("qsa_front") == "chunk_v27" and sparse:
            # Production Hybrid V2.7 QSA prefill: self-test 16k masked_chunk (if served) + widest hybrid union bucket
            if any(C < qsa_sh.UNION_PD_MIN_C for C in ecfg.context_buckets if not qsa_sh.dense(C)):
                qsa_v27.prefill_v27_self_test(self.dev, 2048, T=max(ecfg.prefill_buckets), window=self.window,
                                              shard=self.kv_shard, compile_fn=rt.compile,
                                              log=lambda m: log(f"[rank {rank}] {m}"), strict=True,
                                              kv_dtype=kv_dt, comp_dtype=comp_dt, mode="hybrid")
            if max(sparse) > 2048:
                qsa_v27.prefill_v27_self_test(self.dev, max(sparse), T=max(ecfg.prefill_buckets), window=self.window,
                                              shard=self.kv_shard, compile_fn=rt.compile,
                                              log=lambda m: log(f"[rank {rank}] {m}"), strict=True,
                                              kv_dtype=kv_dt, comp_dtype=comp_dt, mode="hybrid")
        self.back_stq_selftest = None
        if self.window and ecfg.kv_shards == 2 and sparse and ecfg.impls.get("qsa_back") == "chunk_v27":
            # plan 138: the union back's K_ATTN_V2 stq revision against rev 8 on the same
            # K_PREP_V2 + K_PLAN_V2 outputs, bit for bit on (o, m, l) over the NTP tiles, at the engine's rows and
            # every union bucket it serves, on the served K / V pool shape (the served NEFFs), with partial windows,
            # clean and with a Sort-2 overflow tile per half (raises on any difference; no fallback)
            stq_nl = sorted({C // (ecfg.kv_shards * qsa_ops.RATIO) for C in ecfg.context_buckets
                             if not qsa_sh.dense(C) and C >= qsa_sh.UNION_PD_MIN_C})
            if stq_nl:
                self.back_stq_selftest = qsa_v2.union_attn_stq_self_test(
                    self.dev, max(ecfg.prefill_buckets), self.window, stq_nl, self.kv_shard, compile_fn=rt.compile,
                    log=lambda m: log(f"[rank {rank}] {m}"), strict=True, kv_dtype=kv_dt,
                    pool_blocks=ecfg.num_blocks)
        if self.prep_pair and sparse:
            # plan 104: the pair split of K_PREP_V2 (each rank of a kv_shard the fast pass on its KV head's half of the
            # windows + one TP all-gather of the rows K_PLAN_V2 reads + the exact fallback re-run on both ranks) bit
            # for bit the full call: ucnt, every rec row K_PLAN_V2 reads, and K_PLAN_V2 + K_ATTN_V2's (o, m, l), clean,
            # with an overflow tile per half and with one in half 0 only, at the engine's rows and its largest union
            # bucket (the widest block table), and
            # the served composition (the KV head's q gather + the union kernels, whose q stays live across the
            # pair's all-gather) on (o, m, l) (every rank at once: it holds the collectives; raises on a mismatch)
            T_pp = max(ecfg.prefill_buckets)
            union_nl = sorted({C // (ecfg.kv_shards * qsa_ops.RATIO) for C in ecfg.context_buckets
                               if not qsa_sh.dense(C) and C >= qsa_sh.UNION_PD_MIN_C})
            W_pp = T_pp // self.window
            if union_nl and qsa_v2.prep_pair_trim_ok(T_pp, W_pp):
                qsa_v2.prep_pair_self_test(self.dev, T_pp, self.window, union_nl[-1], self.kv_shard, self.tp_rank,
                                           prog._ag_tp, q_gather=prog._ag_kv, compile_fn=rt.compile, kv_dtype=kv_dt,
                                           log=lambda m: log(f"[rank {rank}] {m}"), strict=True)
            else:
                log(f"[rank {rank}] plan 104's pair split: no pair shape served "
                    f"(T {T_pp}, window {self.window}, union groups {union_nl}); every union back keeps the full "
                    f"K_PREP_V2")
        if ecfg.impls.get("qsa_select") == "nki_radix":
            # startup self-test of the radix select kernel at the widest decode shape (raises on a mismatch)
            qsa_ops.radix_self_test(self.dev, max(ecfg.context_buckets) // qsa_ops.RATIO, compile_fn=rt.compile)
            log(f"[rank {rank}] qsa nki_radix select self-test passed")
        self.last_layer = f"L{list(W['layers'])[-1]}.out"
        rsag = self.lay.split and ecfg.tp_collective == "reduce_scatter_all_gather"
        # MTP input: target final streams, every row; window mode (pd_mtp): each rank's own rows (its window)
        self.hidden = "hidden.full" if rsag and not self.window else self.last_layer
        self.mtp_hidden = None if self.window else "Lmtp.full" if rsag else "Lmtp.out"  # None: no draft step follows
        # plan 81 (EngineConfig.mtp_front_only, the 200M prefill pools'): on a window step where no request's delta
        # ends, the MTP step runs its front-only key (prog.MTP_FRONT_KEY); mtp_front_steps counts those steps
        self.mtp_front_only = bool(ecfg.pd_mtp and self.window and getattr(ecfg, "mtp_front_only", False))
        self.mtp_front_steps, self.mtp_front_last = 0, None
        self._stages: dict = {}
        self._region_cache: dict = {}
        self._release: dict = {}  # per region list: the outputs each region reads last (prog.release_schedule)
        self._templates: dict = {}
        slot_pools = {k: v for k, v in self.state.pools.items() if k.startswith(("gdn_", "ple_"))}
        self._slot_pools = slot_pools
        self._reset = rt.compile(_reset_slot)
        self._copy = rt.compile(copy_slot)
        # snapshot bank (state.py): separate tensors, read and written only by these two copy regions
        self._bank_pools = self.state.bank
        self._to_bank = rt.compile(slot_to_bank) if self._bank_pools else None
        self._from_bank = rt.compile(bank_to_slot) if self._bank_pools else None
        self._dbg = rt.compile(_debug_logits)
        # host-DRAM KV tier (host_kv.py): this rank's own shard of spilled blocks and its slice of spilled states
        self.host = None
        if ecfg.host_kv_bytes:
            caches = {k: p for k, p in self.state.pools.items() if k.startswith("qsa_cache.")}
            for k, c in caches.items():  # every block-indexed pool row must move with its block
                assert set(c) == set(HOST_KV_KINDS), f"{k}: pool kinds {sorted(c)}, the host tier spills {HOST_KV_KINDS}"
            kinds = HOST_KV_KINDS if ecfg.host_kv_raw else HOST_KV_KINDS_NORAW  # no-raw: plan 62 (host_kv.py)
            kv = [caches[k][kind] for k in sorted(caches) for kind in kinds]
            self.host = HostKV(kv, slot_pools, self._bank_pools, shard=self.kv_shard, shards=self.kv_shards,
                               budget_bytes=ecfg.host_kv_bytes, reserve_bytes=ecfg.host_kv_reserve_bytes,
                               device=self.dev, compile_fn=rt.compile, wait_fn=rt.wait, log=log,
                               thp=ecfg.host_kv_thp, coded=ecfg.host_codec)
        self._stager = None  # host_stager: async host restores (plan 62, FLASHNEXT_PD_ASYNC_RESTORE)
        # wait on the latest output every this many regions (NRT's 63-execution queue cap), then drop the outputs
        # no later region reads (prog.run_region_list). Prefill waits after every region: with a wait every 2+
        # regions the runtime keeps ~0.95 MB per chunk token allocated after the step (1.95 GB at T=2048, reused by
        # later steps; released only by a step that waits after every region), against +42 MB peak at 1 (dry run
        # j77, AGENTX_2CHIP); the cost is 10-15% of the prefill step (T=1024 at C=65536: 781 ms vs 680 ms at 4)
        self.sync_every = 24
        self.prefill_sync_every = 1
        # prefill waits lagged by this many regions (prog.run_region_list `lag`; 0: wait on the region just
        # launched, which empties the core's queue at every wait: ~1.5 ms of idle device per region, 94 ms per
        # T=1024 step in dry run j105, against 9 ms at lag 4). Every region is still waited on, in order, so lag
        # holds none of the memory a wait every 2+ regions leaves behind (j105: 0 MB at lag 2-8, 242 MB at 2).
        self.prefill_wait_lag = ecfg.prefill_wait_lag
        self.timing = None  # when a list, host dispatch time per region is appended
        self.forwards: list = []  # per-forward records of the current step (for the serving timeline)
        self.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        self.launches = 0  # NEFF executions launched by this rank (profiled-window attribution)
        self.progress = None  # optional callback(region name) after every region call (service start-up watchdog)
        # when a list, every forward appends ("R", phase, k, region name, t launch start, t after the region's call
        # and its wait) per region and ("W", phase, t start, t end) per wait inside run_region_list (perf_counter s):
        # the P/D prefill pool's sampled region timeline
        self.region_trace = None
        # service/flight.FlightRecorder (the P/D ranks' shared flight record, plan 57 Job G'): every region launch,
        # every wait (run_region_list's and the readback) and the decode / window step's bucket; None: nothing
        self.flight = None
        self._hold: list = []  # CPU sources of in-flight host->device copies
        self._dump: list = []
        self.weight_bytes = _weight_bytes(W)
        self.pool_bytes = self.state.pool_bytes()
        self.kv_pool_bytes = self.state.kv_pool_bytes()
        self.bank_bytes = self.state.bank_bytes()
        log(f"[rank {rank}] engine ready ({time.time() - t0:.0f}s): layout {ecfg.layout()} granularity "
            f"{ecfg.granularity} (decode {ecfg.granularity_for('decode')}) weights {self.weight_bytes / 2**30:.2f} "
            f"GiB pools {self.pool_bytes / 2**30:.2f} GiB snapshot bank {self.bank_bytes / 2**30:.3f} GiB host tier "
            f"{(self.host.cap_units * self.host.unit_bytes / 2**30) if self.host else 0:.2f} GiB")

    # ------------------------------------------------------------------ regions
    def stage_list(self, key):
        """The stage list of forward `key` = (phase, L), or ("prefill", 1, "h2") / ("mtp_prefill", 1, "h2"):
        `prefill_key` / `mtp_prefill_key`'s split back."""
        if key not in self._stages:
            phase, L = key[:2]
            if phase == prog.CHAIN_PHASE:  # the MTP decode step as one device chain (plan 56 job 2)
                self._stages[key] = prog.build_chain_stages(self.ecfg, self.cfg, self.weights, L)
            elif phase.startswith("mtp"):
                self._stages[key] = prog.build_mtp_stages(self.ecfg, self.cfg, self.weights, phase,
                                                          split_back="h2" in key[2:], front_only="front" in key[2:])
            else:
                self._stages[key] = prog.build_stages(self.ecfg, self.cfg, self.weights, phase, L,
                                                      split_back="h2" in key[2:])
        return self._stages[key]

    def prefill_key(self, C: int) -> tuple:
        """The target prefill forward's key at context bucket C: ("prefill", 1, "h2") where the union back runs in
        two key halves (plan 60: varlen windows, kv_shards 2, impl qsa_prefill_attn union_pd, a `qsa_sh.
        union_pd_split` bucket, 262,144 at kv_shards 2): its stage list cuts each window's QSA back into a region per
        key half (prog._Builder.back_split_stages); else ("prefill", 1). Regions and templates are cached per key."""
        if (getattr(self, "window", None) and self.ecfg.kv_shards > 1  # engines built by __new__ (stubs) have none
                and self.ecfg.impls.get("qsa_prefill_attn") == "union_pd" and qsa_sh.union_pd_split(C)):
            return ("prefill", 1, "h2")
        return ("prefill", 1)

    def mtp_prefill_key(self, C: int) -> tuple:
        """The MTP prefill step's key at context bucket C: with EngineConfig.mtp_split_back (the 200M prefill
        pools'), ("mtp_prefill", 1, "h2") where the target's is split (`prefill_key`: the window step at a
        `qsa_sh.union_pd_split` bucket), so the MTP layer's QSA back runs the same two key halves
        (prog.build_mtp_stages split_back; the one-back list keeps the masked scan there: 62.1 ms against ~11.4 ms per
        split layer at 262,144, plan-pfx); else ("mtp_prefill", 1)."""
        if not getattr(self.ecfg, "mtp_split_back", False):
            return ("mtp_prefill", 1)
        return ("mtp_prefill",) + self.prefill_key(C)[1:]

    def mtp_front_step(self, plan, follow) -> bool:
        """Plan 81: True when the window step `plan` (per DP group, per window None | (req, chunk, start, ctx)) ends no
        request's delta: every request's last window in the step is followed by follow[rid] (its delta continues after
        the step), so prefill_windows discards every window's d1 and the MTP step needs only its front (the MTP layer's
        cache writes): prog.MTP_FRONT_KEY. Off (False) without the switch (`mtp_front_only`). Every rank passes the
        same windows and follow, so the pool's ranks pick the same key."""
        if not getattr(self, "mtp_front_only", False):
            return False
        follow = follow or {}
        for gp in plan:
            for w, it in enumerate(gp):
                if it is None:
                    continue
                nxt = gp[w + 1] if w + 1 < len(gp) else None
                if not (nxt is not None and nxt[0] is it[0]) and follow.get(it[0].rid) is None:
                    return False
        return True

    def mtp_front_only_self_test(self, log=None) -> dict | None:
        """Plan 81's startup guard (P/D prefill with the front-only MTP step on): every DP group prefills a two-window
        prompt in two steps, a non-final step (its delta continues: follow) then the final one, twice: with the
        front-only MTP step off, then on (its first step runs prog.MTP_FRONT_KEY), the first run's requests held so
        the second writes other blocks. The target ids, every group's d1, this rank's MTP layer cache rows (k / v /
        raw / comp of the request's blocks on its KV shard, full blocks: every row written; read on the host) and
        its hand-off record's arrays (export_request: every layer's KV, the "mtp" layer's included, and the state)
        must be bit-identical and exactly one step front-only, else RuntimeError (the rank refuses to serve). Full
        windows: no pad row shares a tile with a real row. None when the switch is off (or no P/D window prefill
        with pd_mtp)."""
        if not getattr(self, "mtp_front_only", False):
            return None
        t0 = time.perf_counter()
        Tw, W, S = self.window, max(self.ecfg.prefill_buckets) // self.window, self.ecfg.kv_shards
        assert Tw % qsa_ops.BLOCK_SIZE == 0, Tw
        g0 = torch.Generator().manual_seed(81)
        toks = [torch.randint(1000, self.cfg.vocab_size - 1, (2 * Tw,), generator=g0).tolist()
                for _ in range(self.n_groups)]
        pool = self.state.pools["qsa_cache.Lmtp"]
        runs, held, steps0 = [], [], self.mtp_front_steps
        try:
            for k, on in enumerate((False, True)):
                self.mtp_front_only = on
                reqs = [self.new_request(group=g, rid=-3000 - 10 * k - g) for g in range(self.n_groups)]
                held += reqs
                pad = [None] * (W - 1)
                self.prefill_windows([[(r, toks[g][:Tw])] + pad for g, r in enumerate(reqs)],
                                     follow={r.rid: toks[g][Tw] for g, r in enumerate(reqs)})
                ids, _ = self.prefill_windows([[(r, toks[g][Tw:])] + pad for g, r in enumerate(reqs)])
                mine = [b // S for b in reqs[self.own].blocks if b % S == self.kv_shard]
                idx = torch.tensor(mine, dtype=I64)
                rows = {n: t.cpu().index_select(0, idx) for n, t in pool.items()}  # one pool tensor on the host
                _, arrays = self.export_request(reqs[self.own], 0, dict(session=None))  # what the decode receives
                rows |= {f"record.{n}": torch.as_tensor(a) for n, a in arrays.items()}
                runs.append(dict(ids=[x[0] for x in ids], d1=[list(r.drafts) for r in reqs], blocks=mine, rows=rows))
        finally:
            self.mtp_front_only = True
            for r in held:
                self.release(r)
        off, on = runs
        def same(a, b):  # bit for bit (byte views: NaN payloads and -0.0 count)
            return (a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype
                    and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)))

        bad = [n for n in off["rows"] | on["rows"] if not same(off["rows"].get(n), on["rows"].get(n))]
        front = self.mtp_front_steps - steps0
        rep = dict(ok=False, front_steps=front, blocks=len(on["blocks"]), disjoint=not set(off["blocks"]) &
                   set(on["blocks"]), cache_differs=bad, ids_equal=off["ids"] == on["ids"],
                   d1_equal=off["d1"] == on["d1"], d1=on["d1"], s=round(time.perf_counter() - t0, 2))
        rep["ok"] = (not bad and rep["ids_equal"] and rep["d1_equal"] and front == 1 and rep["disjoint"]
                     and all(len(d) == 1 for d in on["d1"]))
        if not rep["ok"]:
            raise RuntimeError(f"MTP front-only self-test (plan 81): the front-only step differs from the full one: "
                               f"{rep}")
        if log is not None:
            log(f"[rank {self.rank}] MTP front-only self-test passed: {rep}")
        return rep

    def final_outputs(self, key):
        if key[0] == prog.CHAIN_PHASE:
            return ("chain.out",)
        if key[0].startswith("mtp"):
            return ("mtp.next_ids",) + ((self.mtp_hidden,) if self.mtp_hidden else ())
        return ("next_ids", self.hidden) if "mtp" in self.weights else ("next_ids",)

    def regions(self, key, granularity=None, extra=()):
        """The compiled region list of forward `key` at `granularity` (default: the phase's, EngineConfig
        .granularity_for). extra: stage outputs added to the final outputs (`_held_internal`: held names that are
        internal to a region at this granularity, such as the last layer's streams under block regions): a variant
        list, cached apart; its regions with an unchanged signature reuse the base list's compiled templates."""
        g = granularity or self.ecfg.granularity_for(key[0])
        extra = tuple(extra)
        ck = (g, key) + ((extra,) if extra else ())
        if ck not in self._region_cache:
            tmpl = self._templates.setdefault((g, key), {})
            fo = self.final_outputs(key) + extra
            regs = prog.group_regions(self.stage_list(key), g, fo)
            if moe_esplit_pd.uses(self.ecfg):  # one layer's esplit kernels per region (j231)
                moe_esplit_pd.check_regions(regs)
            if moe_prefill_v2.uses(self.ecfg):  # one layer's V2 kernels per region (j231)
                moe_prefill_v2.check_regions(regs)
            if getattr(self.ecfg, "direct_aot", False):  # the 200M pools' DirectAOT, its static-dict fast path
                static = getattr(self, "_static_keys", None)
                comp = [prog.compile_region(r, templates=tmpl, static_names=static, direct_aot=True) for r in regs]
            else:  # main's runtime.compile
                comp = [prog.compile_region(r, templates=tmpl) for r in regs]
            self._region_cache[ck] = comp
            self._release[ck] = prog.release_schedule(regs, fo)
        return self._region_cache[ck]

    def direct_aot_stats(self) -> dict:
        """Aggregate DirectAOT hit/compile/fallback statistics across all compiled regions in this engine."""
        return prog.direct_aot_stats(r for regs in self._region_cache.values() for r in regs)

    def granularity_of(self, key, n: int) -> str:
        """The region granularity of forward `key` on n rows per group: the phase's (EngineConfig.granularity_for),
        except a verify step (or a device chain, which starts with one) whose MoE rows are padded (Layout.padded:
        PD_DECODE_8C's B10, 30 rows -> 32 per group, T = 256) at "block", which runs at "block_front" (one more cut
        per QSA layer, before its front: 25 verify regions).
        j221 and its host repro: every block region [L3 back .. L7 front] at B10 failed neuronx-cc with NCC_INLA001
        (`_nki_identity_bfloat16 is overlapping with must-pinned memloc DynamicDMAScratchLoc`, the second LNC2 core's
        module), the decode front (fused_pd, or the nki scores / radix / count kernels) with four fused-MoE launches
        at T = 256 in one region; the same region with three launches (the first block), without the front (the last
        block) or with XLA routed experts compiles, and so does B8 (T = 192). The B8 "step" chain (one region: every
        front and MoE launch of the step) fails the same way on the host."""
        g = self.ecfg.granularity_for(key[0])
        if g in ("block", "block12_fast0") and key[0] in ("decode", prog.CHAIN_PHASE) and self.lay.padded(n):
            return "block_front"
        return g

    def region_outputs(self, key, granularity=None) -> set:
        """Names that are region outputs (or final outputs) of forward `key`'s base region list."""
        return {n for r in self.regions(key, granularity) for n in r.outputs} | set(self.final_outputs(key))

    def _held_internal(self, key, g, hold) -> tuple:
        """The names of `hold` that a stage writes but no region of the base list outputs (internal to a region)."""
        if not hold:
            return ()
        outs = self.region_outputs(key, g)
        made = {w for s in self.stage_list(key) for w in s.writes}
        return tuple(n for n in dict.fromkeys(hold) if n in made and n not in outs)

    def set_granularity(self, granularity: str, decode: str | None = None):
        """Every forward at `granularity`, or decode-like forwards at `decode` when given."""
        self.ecfg.granularity = granularity
        self.ecfg.decode_granularity = decode

    def run_regions(self, key, inputs: dict, keep: bool = False, hold=(), between: "HostPieces | None" = None,
                    between_after: int = 0) -> dict:
        """One forward of `key` on `inputs`: the env of weights, pools, inputs, the final outputs and the outputs
        still live at the end. Intermediate outputs are dropped once their last reader has run
        (prog.run_region_list); keep: hold every region output (per-layer traces, debug dumps, calibration); hold:
        names kept to the end of the step (the dry run's checksum of the last layer's streams, the bench's logits
        rows): a held name internal to a region at this granularity runs the step on a variant region list that
        outputs it (`regions(extra=...)`; one more compiled region, the one that makes it). between (HostPieces):
        one piece of the caller's host work after each region launch from region `between_after` on, while the
        regions queued behind the lagged wait run (a prefill run_regions drains its queue before it returns).
        Deferred inputs (`_deferred_inputs`: the decode chain's launch path, a prefill window step's deferred PLE) are
        built right before their first reader region. On an engine with such a launch path (`deferred_launch`) every
        step keeps a copy of its inputs (and the deferred ones) to the next step, pins the previous step's until its
        own regions are enqueued (their frees overlap the step's tail) and computes the protected names only when a
        region list settles; other engines keep the inputs themselves (main's path)."""
        deferred = getattr(self, "_deferred_inputs", None)
        if deferred is not None:
            self._deferred_inputs = None
        if isinstance(key, str):  # slice API: "prefill" / "decode"
            key = (key, 1)
        if "moe_live" not in inputs:
            # every row live (warm-up idle steps, synthetic / calibration inputs, decode_bench): the same shape,
            # dtype and device as the steps' masks (`_moe_live`), so warm-up compiles the graphs real steps run
            n = inputs["positions"].shape[0]
            inputs = inputs | {"moe_live": self._moe_live([True] * self.n_groups, n, key[0])}
        env = dict(self.static_env)
        env.update(inputs)
        if _SYNC_INPUTS:
            for t in inputs.values():
                rt.wait(t)
        fast = deferred is not None or key[0] == prog.CHAIN_PHASE or self.deferred_launch
        if fast:
            # the previous step's `_keep` stays alive until every region of this step is enqueued (`finally:` below),
            # so freeing its dynamic device tensors (`nrt_tensor_free`) overlaps the long execution tail instead of
            # delaying Region 0 or the short `R0 -> R1` gap
            prev_keep = self.__dict__.get("_keep")  # noqa: F841 - pins previous _keep alive until finally
            keep_in = self._keep = dict(inputs)  # with the deferred inputs, referenced until the next step
        else:
            self._keep = inputs  # host->device input copies stay referenced until the next step
        tl = self.timing
        t_all = time.perf_counter()
        pos = inputs.get("positions")
        n_rows = pos.shape[0] if pos is not None else (inputs["ids"].shape[0] if "ids" in inputs else 0)
        g = self.granularity_of(key, n_rows)  # decode at block: 13 regions, no wait
        extra = self._held_internal(key, g, hold)  # e.g. the last layer's streams under block regions
        regs = self.regions(key, g, extra)
        release = None if keep or _DEBUG_DUMP else self._release[(g, key) + ((extra,) if extra else ())]
        prefill = key[0] in ("prefill", "mtp_prefill")
        every = self.prefill_sync_every if prefill else self.sync_every
        lag = self.prefill_wait_lag if prefill else 0

        rtr = getattr(self, "region_trace", None)  # engines built by __new__ (test stubs, probes) have none
        fl = getattr(self, "flight", None)
        wait = rt.wait
        if rtr is not None:
            def wait(x, _wait=rt.wait, _ph=key[0]):
                t = time.perf_counter()
                _wait(x)
                rtr.append(("W", _ph, t, time.perf_counter()))
        if fl is not None:
            wait = fl.wrap_wait(wait, key[0])
        wm = getattr(self, "wait_meter", None)  # plan 172 (spill carry only): the lagged waits, counted (LagWaits)
        if wm is not None:
            wait = wm.wrap(wait)

        def hook(k, r, ms):
            self.launches += 1
            if fl is not None:
                fl.launch(key[0], k, r.name)
            if self.progress is not None:
                self.progress(r.name)
            if tl is not None:
                tl.append((r.name, ms))
            if rtr is not None:
                t = time.perf_counter()
                rtr.append(("R", key[0], k, r.name, t - ms / 1e3, t))
            if between is not None and between.more and k >= between_after:
                t = time.perf_counter()
                between.step()
                if rtr is not None:
                    rtr.append(("B", key[0], t, time.perf_counter()))

        settles = fast and release is not None and (lag > 0 or len(regs) >= every)  # run_region_list reads protect
        if not fast:
            protect = self.static_env.keys() | inputs.keys() | set(hold)
        elif settles:
            sk = getattr(self, "_static_keys", None)
            protect = set(sk if sk is not None else self.static_env.keys()) | set(inputs.keys()) | set(hold)
        else:
            protect = ()
        materialize = None
        if deferred:
            rem = list(deferred)

            def materialize(r):
                if not rem:
                    return
                need = r.inputs
                i = 0
                while i < len(rem):
                    keys_set, fn = rem[i]
                    if any(n in keys_set for n in need):
                        rem.pop(i)
                        built = fn()
                        if _SYNC_INPUTS:
                            for t in built.values():
                                rt.wait(t)
                        env.update(built)
                        keep_in.update(built)
                        if settles:
                            protect.update(built.keys())
                    else:
                        i += 1

        suspend_or = bool((keep or hold or _DEBUG_DUMP) and rt.out_reuse_active())
        saved_or = rt._suspend_out_reuse() if suspend_or else None
        try:
            n_coll = prog.run_region_list(regs, env, every, wait, release, protect=protect, hook=hook, lag=lag,
                                          materialize=materialize)
        finally:
            if suspend_or:
                rt._restore_out_reuse(saved_or)
            prev_keep = None  # noqa: F841 - the previous step's inputs go once this step's regions are enqueued
        self._fwd = dict(phase=key[0], L=key[1], granularity=g, n_regions=len(regs), n_coll_regions=n_coll,
                         launch_ms=(time.perf_counter() - t_all) * 1e3, t0=t_all)
        return env

    def _moe_live(self, live, n: int, phase: str) -> torch.Tensor:
        """Step input `moe_live` (`prog.moe_live_rows`) of a `phase` forward with n rows per DP group; live[g]: group g's
        real rows (int), True (all n) or False (idle). Decode-like phases take the layout of their deduplicated world
        block when `prog.dedup_rows` applies."""
        unique = phase not in ("prefill", "mtp_prefill") and prog.dedup_rows(self.lay, n)
        return self._h2d(prog.moe_live_rows(self.lay, live, n, unique=unique))

    def _finish(self, env, out_name, **shape):
        """Read the step's ids (completes the forward) and record it."""
        t = time.perf_counter()
        fl = getattr(self, "flight", None)
        if fl is not None:
            fl.wait_begin(self._fwd["phase"], "readback")
        ids = env[out_name].cpu()
        if fl is not None:
            fl.wait_end()
        if _DEBUG_DUMP and len(self.forwards) < 400:
            # per-rank dump for cross-rank consistency checks: every TP rank of a group must hold identical streams
            d = {"phase": self._fwd["phase"], "ids": ids}
            for k in ("sample", "max_v", "max_i", "all_v", "all_i"):
                if k in env:
                    d[k] = env[k].cpu()
            d["norms"] = {k: float(v.float().norm().cpu()) if v.dtype != torch.bfloat16 else float(v.cpu().float().norm())
                          for k, v in env.items() if k.endswith(".out") and isinstance(v, torch.Tensor)}
            self._dump.append(d)
        rec = dict(self._fwd, **shape)
        rec["wait_ms"] = (time.perf_counter() - t) * 1e3
        rec["wall_ms"] = rec["launch_ms"] + rec["wait_ms"]
        self.forwards.append(rec)
        return ids

    def _group_ids(self, ids: torch.Tensor) -> list[list[int]]:
        """next ids -> per group list. split: [world, N] (group g = row g*tp); otherwise [N]."""
        if self.lay.split:
            ids = ids.reshape(self.world, -1)
            return [ids[g * self.ecfg.tp].tolist() for g in range(self.n_groups)]
        return [ids.reshape(-1).tolist()]

    # ------------------------------------------------------------------ requests
    def alloc(self, g: int):
        return self.state.allocs[g]

    def new_request(self, group: int = 0, rid: int | None = None, prefix=None) -> Request:
        """prefix: None, or a prefix-cache hit (.blocks global ids of depth // 32 blocks, .depth, .slot snapshot
        state handle: a slot or a bank entry, .ngram_ctx): the request shares those blocks read-only (incref) and
        its live slot is a bit-exact COPY of the snapshot (slot copy or bank -> slot copy) instead of the zero
        reset."""
        r = self.state.new_request(group, rid, prefix)
        if group == self.own:
            if prefix is None:
                # Wait for the reset: without it, 48-layer runs intermittently produced wrong tokens for some
                # requests (~25% of requests, any DP group; never with this wait or with a sync before the next
                # step). Most likely the slot-index input of this async launch was freed and reused before the NEFF
                # read it, so the zeroing wrote at a garbage index (logs/engine/full_test_same*.log).
                self._reset_in = self._h2d(torch.tensor(r.slots, dtype=I64))
                out = self._reset(self._slot_pools, self._reset_in)
            elif self.state.allocs[group].is_bank(prefix.slot):
                out = self._from_bank_launch(prefix.slot - self.ecfg.num_slots, r.slot)
            else:
                out = self._copy_launch(prefix.slot, r.slot)
            if _SYNC_RESET:
                rt.wait(out)
            self.launches += 1
            if getattr(self, "comp_slot_on", False) and prefix is not None and prefix.depth > 0:
                pd_export.sync_comp_slot_from_paged(
                    self, r, 0, prefix.depth // BLOCK, compile_fn=rt.compile, wait_fn=rt.wait)
        return r

    def _copy_launch(self, src: int, dst: int):
        self._copy_in = (self._h2d(torch.tensor([src], dtype=I64)), self._h2d(torch.tensor([dst], dtype=I64)))
        return self._copy(self._slot_pools, *self._copy_in)

    def _to_bank_launch(self, slot: int, entry: int):
        self._bank_in = (self._h2d(torch.tensor([slot], dtype=I64)), self._h2d(torch.tensor([entry], dtype=I64)))
        return self._to_bank(self._slot_pools, self._bank_pools, *self._bank_in)

    def _from_bank_launch(self, entry: int, slot: int):
        self._bank_in = (self._h2d(torch.tensor([entry], dtype=I64)), self._h2d(torch.tensor([slot], dtype=I64)))
        return self._from_bank(self._bank_pools, self._slot_pools, *self._bank_in)

    def snapshot(self, r, bank: bool = False) -> int:
        """Prefix snapshot: a free bank entry (bank=True) or a free slot of r's group receives a copy of r's live
        GDN/PLE state; returns its state handle (a bank handle is >= num_slots). Only at a block boundary: a
        restore shares the request's blocks read-only and starts a fresh indexer group (ops/qsa.py raw-key ring)."""
        assert r.seq_len % qsa_ops.BLOCK_SIZE == 0, f"snapshot at depth {r.seq_len}, not 32-aligned"
        assert not getattr(r, "g1_acc", 0), "gdn_decode g1: a decoded request's GDN state is deferred"
        a = self.state.allocs[r.group]
        h = a.alloc_bank() if bank else a.alloc_slot()
        if r.group == self.own:
            out = self._to_bank_launch(r.slot, h - self.ecfg.num_slots) if bank else self._copy_launch(r.slot, h)
            if _SYNC_RESET:
                rt.wait(out)
            self.launches += 1
        return h

    def move_to_bank(self, group: int, slot: int) -> int:
        """A snapshot held in a state slot moves to a free bank entry (bit-exact copy); the slot is freed. Returns
        the bank handle."""
        a = self.state.allocs[group]
        h = a.alloc_bank()
        if group == self.own:
            out = self._to_bank_launch(slot, h - self.ecfg.num_slots)
            if _SYNC_RESET:
                rt.wait(out)
            self.launches += 1
        a.free_slot(slot)
        return h

    def free_slot(self, group: int, slot: int):
        """Free a state handle (slot or bank entry)."""
        self.state.allocs[group].free_slot(slot)

    def warm_copy(self):
        """Load the slot reset and copy regions, and the slot <-> bank copy regions (scratch slot 0 and bank entry
        0, free at startup; no request state touched)."""
        rt.wait(self._reset(self._slot_pools, self._h2d(torch.tensor([0], dtype=I64))))
        rt.wait(self._copy_launch(0, 0))
        self.launches += 2
        if self._bank_pools:
            rt.wait(self._to_bank_launch(0, 0))
            rt.wait(self._from_bank_launch(0, 0))
            self.launches += 2

    # ------------------------------------------------------------------ host-DRAM KV tier (host_kv.py)
    def host_layout(self) -> dict | None:
        """The host tier's per-rank units (service HostTier budget), None when off."""
        return None if self.host is None else dict(self.host.layout(), shards=self.kv_shards,
                                                   raw=self.ecfg.host_kv_raw)

    def host_stager(self):
        """FLASHNEXT_PD_ASYNC_RESTORE=1 on a window prefill engine with a host tier: from now on new_request_host
        queues its fill on the returned RestoreStager (host_kv.py) instead of filling, and the caller (the P/D
        prefill scheduler) issues it between the step's region launches. None otherwise (synchronous fills)."""
        if self.host is None or not self.window or not async_restore_enabled():
            return None
        if self._stager is None:
            self._stager = RestoreStager(self.host, self.prefill_wait_lag)
        return self._stager

    def host_set_cap(self, units: int) -> None:
        """The serving cap per rank (record op host_cap, after the scheduler dropped host entries down to it)."""
        self.host.set_cap(units)

    # plan 71 (host_codec.py, EngineConfig.host_codec): the coded tier's physical budget and usage
    def host_set_phys(self, units: int) -> None:
        self.host.set_phys(units)

    def host_codec_usage(self) -> dict | None:
        return None if self.host is None else self.host.codec_usage()

    def host_codec_stats(self) -> dict | None:
        return None if self.host is None or self.host.codec is None else dict(self.host.codec.stats)

    def host_spill(self, group: int, pairs, state=None, defer: bool = False):
        """Device -> host before the scheduler releases them: pairs [(global block, hb)]; state (handle, hs), the
        handle a state slot or a snapshot-bank entry. Only the group's ranks copy (each its own shard / slice).
        defer (plans 126 / 172, HostKV.spill): the KV chunks' gathers queue (the spill carry)."""
        if group != self.own:
            return
        if state is not None:
            h, hs = state
            bank = self.state.allocs[group].is_bank(h)
            state = (h - self.ecfg.num_slots if bank else h, hs)
        else:
            bank = False
        t = time.perf_counter()
        if defer:
            self.host.spill(pairs, state, bank=bank, defer=True)
        else:
            self.host.spill(pairs, state, bank=bank)
        self.launches += 1
        if self.rank == 0 and _host_log.isEnabledFor(logging.DEBUG):
            st = self.host.stats
            _host_log.debug(f"host tier spill: {len(pairs)} blocks{' + state' if state is not None else ''} in "
                            f"{1e3 * (time.perf_counter() - t):.1f} ms (rank 0: {self.host.units_used} of "
                            f"{self.host.cap_units} units, {st['spill_bytes'] / 1e9:.2f} GB spilled in "
                            f"{st['spill_s']:.1f} s)")

    def host_free(self, group: int, hbs, hss):
        if group == self.own:
            self.host.free_ids(hbs, hss)

    # ---- plans 126 / 172 (the spill carry, host_kv's note): the queued spill gathers' fences (this rank's own group)
    def host_spill_deferrable(self) -> bool:
        """Spill gathers can be deferred: a host tier whose spills go through a host-plane worker (plan 87 stage 2)."""
        return self.host is not None and self.host.plane is not None

    def host_spill_defer(self, on: bool) -> None:
        if not on and self.host._deferred:  # switched off (a bench's next arm): nothing stays queued
            self.host.drain_deferred()
        self.host.defer_on = bool(on)

    def host_spill_queued(self) -> int:
        return 0 if self.host is None else self.host.deferred_chunks()

    def host_spill_fence_write(self, group: int, blocks) -> None:
        """Before a launch that writes global blocks `blocks` of `group`: the queued gathers of this rank's local
        blocks among them launch first."""
        h = self.host
        if group == self.own and h is not None and h.deferred_chunks():
            h.fence_write([lb for gb in blocks if (lb := h._own(gb)) is not None])

    def host_spill_drain(self) -> None:
        """The step's end: every queued spill chunk launches (waiting for room)."""
        if self.host is not None:
            self.host.drain_deferred()

    def host_spill_defer_stats(self) -> dict | None:
        return None if self.host is None else dict(self.host.defer_stats, queued=self.host.deferred_chunks())

    # ---- plan 172 (the spill carry): the carry's pump, step clock, valve and stats
    def host_spill_carry(self, max_n: int) -> int:
        """A carry piece: launch up to max_n queued spill chunks while the in-flight cap has room (never waits);
        the local blocks launched."""
        return 0 if self.host is None else self.host.pump_carry(max_n)

    def host_spill_queued_blocks(self) -> int:
        return 0 if self.host is None else self.host.queued_blocks()

    def host_spill_carry_step(self) -> None:
        if self.host is not None:
            self.host.carry_step()

    def host_spill_valve(self, keep: int) -> int:
        """The carry's valve: the oldest queued chunks launch (waiting for room) until at most `keep` local blocks
        stay queued; the chunks launched."""
        return 0 if self.host is None else self.host.valve(keep)

    def host_spill_carry_stats(self) -> dict | None:
        return None if self.host is None else self.host.carry_stats()

    def host_spill_yield(self, on: bool) -> None:
        """Plan 172's yield: the pump's and the valve's puts at normal priority, behind restore slices."""
        if self.host is not None:
            self.host.carry_yield = bool(on)

    def host_spill_launch_s(self) -> float:
        """The launch thread's wall in launches of queued chunks since start (defer_stats launch_s)."""
        return 0.0 if self.host is None else float(self.host.defer_stats.get("launch_s", 0.0))

    def host_census_compare(self, group: int, sid: int, pairs) -> None:
        """Plan 99's census: byte-compare sampled duplicate host blocks with their twins (HostKV.census_compare, on
        the spills' host-plane worker or the restore stager's); only the group's ranks compare, each its own shard."""
        if group == self.own and self.host is not None:
            self.host.census_compare(group, sid, pairs, plane=getattr(self._stager, "plane", None))

    def host_census_drain(self) -> list:
        """This rank's finished census comparisons [(group, sid, blocks, bit-identical, differing bytes)]."""
        return [] if self.host is None else self.host.census_drain()

    def new_request_host(self, group: int, rid: int, prefix) -> Request:
        """A host-tier hit (prefix: .depth, .hbs host block ids of its depth // 32 blocks, .hs state id,
        .ngram_ctx): fresh blocks for [0, depth) and a fresh slot, filled bit-exactly from the host (no slot reset:
        the fill writes every state pool row of the slot)."""
        d = prefix.depth
        assert d % BLOCK == 0 and d > 0 and len(prefix.hbs) == d // BLOCK, (d, len(prefix.hbs))
        a = self.state.allocs[group]
        r = a.new_request(rid)
        a.ensure_blocks(r, d)
        r.seq_len = d
        k = self.cfg.ngram_size - 1
        r.ngram_ctx = ([self.cfg.eos_token_id] * k + list(prefix.ngram_ctx))[-k:]
        if group == self.own and getattr(self, "_stager", None) is not None:  # async: the scheduler's between pieces
            # (group=: the stager's per-group tally, from which plan 111's drain rule reads whose restores it holds)
            self._stager.add(list(zip(prefix.hbs, r.blocks)), (prefix.hs, r.slot), group=group)
        elif group == self.own:
            t = time.perf_counter()
            self.host.fill(list(zip(prefix.hbs, r.blocks)), (prefix.hs, r.slot))
            self.launches += 1
            if self.rank == 0 and _host_log.isEnabledFor(logging.DEBUG):
                st = self.host.stats
                _host_log.debug(f"host tier restore: {d} tokens in {1e3 * (time.perf_counter() - t):.1f} ms (rank 0: "
                                f"{st['fill_bytes'] / 1e9:.2f} GB filled in {st['fill_s']:.1f} s)")
        return r

    def warm_host(self):
        """Load the host tier's gather / scatter regions and self-test them at their shapes (random bytes through
        both directions on blocks and state rows no request holds; raises on a mismatch). Start-up only."""
        if self.host is None:
            return None
        a = self.state.allocs[self.own]
        assert not a.requests and a.free_counts() == [self.ecfg.num_blocks - 1] * self.kv_shards, \
            "the host tier self-test runs before any request"
        C = self.host.chunk
        free_local = list(range(1, 2 * C + 1))
        bank = 0 if self._bank_pools else None
        # async restores on: the second fills of the round trip go through a RestoreStager (its slices, buffers
        # and waits on this device), checked like the synchronous path
        fill_b = None
        if self.window and async_restore_enabled():
            fill_b = RestoreStager(self.host, self.prefill_wait_lag).fill_now
        out = self.host.self_test(free_local, (1, 2), bank,
                                  to_bank=(lambda s, e: self._to_bank_launch(s, e)) if bank is not None else None,
                                  fill_b=fill_b)
        out["async_restore"] = fill_b is not None
        if self.host.codec is not None:  # plan 71: the coded store's restore paths, bitwise, on this device
            out["codec"] = self.host.codec_self_test(free_local, (1, 2), fill_b=fill_b)
        self.log(f"[rank {self.rank}] host tier self-test passed: {self.host_layout()} {out}")
        return out

    def host_carry_self_test(self) -> dict | None:
        """Plan 172's start-up self-test (a P/D prefill pool's spill carry: pd_prefill_sched.run_spill_carry_self_test,
        before the serving barrier): spill chunks carried across steps come back exactly through every launch path
        (the fences, the pump, the valve; HostKV.carry_self_test), with the spills on a restore stager's worker and the
        yield, as served. Raises on a mismatch (the rank refuses). None without async restores on a window engine
        with a host tier (no spill worker: the carry is refused)."""
        if self.host is None or not self.window or not async_restore_enabled():
            return None
        a = self.state.allocs[self.own]
        assert not a.requests and a.free_counts() == [self.ecfg.num_blocks - 1] * self.kv_shards, \
            "the host tier carry self-test runs before any request"
        C = self.host.chunk
        st, plane, y0 = RestoreStager(self.host, self.prefill_wait_lag), self.host.plane, self.host.carry_yield
        try:
            if not st.attach_spills():
                raise RuntimeError("host tier carry self-test: the restore stager has no worker for the spills")
            self.host.carry_yield = True
            out = self.host.carry_self_test(list(range(1, 4 * C + 1)), st.fill_now)
            out["yield"] = self.host.carry_yield
        finally:
            st.close()  # (its worker goes; a worker attached before keeps the spills)
            self.host.plane, self.host.carry_yield = plane, y0
        return out

    # ------------------------------------------------------------------ P/D hand-off (pd_export.py, Phase 3)
    def export_request(self, r, c0: int = 0, meta: dict | None = None):
        """This core's P/D hand-off record of request r's delta [c0, r.seq_len) in plan 56's schema
        (engine/pd_record.py: (meta, {name: array}); (meta, None) outside r's group). Call it after the step that
        completed the segment; synchronous. No cost on any step: its copy regions are compiled and launched on the
        first export only. meta: session, sampling (temperature / top_k / top_p), seed."""
        return pd_export.export_record(self, r, c0, meta, compile_fn=rt.compile)

    def import_stager(self, per_step: int):
        """The async hand-off's importer (pd_export.ImportStager; its staging buffers are allocated here, once)."""
        return pd_export.ImportStager(self, per_step, compile_fn=rt.compile, wait_fn=rt.wait)

    def export_request_begin(self, r, c0: int = 0, meta: dict | None = None, chunks: int | None = None,
                             host: dict | None = None) -> dict:
        """export_request's gathers, launched without readback (pd_export.export_record_begin); chunks: the first
        round's KV chunks only (export_request_more launches the rest, export_request_read reads a round back).
        host: plan 96's host-sourced span {"c_h", "hbs"} (the own blocks below c_h come from this rank's host tier,
        export_request_packer's host job; gathers cover the rest)."""
        return pd_export.export_record_begin(self, r, c0, meta, compile_fn=rt.compile, chunks=chunks, host=host)

    def export_request_more(self, begun: dict, k: int) -> None:
        pd_export.export_more(self, begun["job"], k)

    def export_request_read(self, begun: dict) -> None:
        pd_export.export_read(begun["job"])

    def export_request_packer(self, begun: dict, buf, offset: int, cap: int, geom: dict, tick: int = 0,
                              copy_into: bool = False, host_plane=None, host_stage: list | None = None):
        """export_request_begin's record read back in pieces straight into its wire extent buf[offset:offset + cap]
        (pd_export.ExportPacker: queue / ready / piece / pending / finish); export_request_more still launches the
        later rounds. tick: the begin's launch tick (piece reads up to a tick); copy_into: device -> extent copies.
        host_plane / host_stage: where a host-sourced begin's host rows are copied (plan 96; None: inline)."""
        return pd_export.ExportPacker(self, begun, buf, offset, cap, geom, tick=tick, copy_into=copy_into,
                                      host_plane=host_plane, host_stage=host_stage)

    def export_request_finish(self, begun: dict):
        """The readback of export_request_begin: export_request's (meta, arrays), bitwise."""
        return pd_export.export_record_finish(self, begun)

    def import_request(self, meta: dict, arrays, group: int, r=None, rid=None, prefix=None) -> Request:
        """Import a pd_record (pd_export.import_record): every rank calls it for the request, the importing group's
        cores with their own core's arrays. Returns the request, ready to continue."""
        return pd_export.import_record(self, meta, arrays, group=group, r=r, rid=rid, prefix=prefix,
                                       compile_fn=rt.compile, wait_fn=rt.wait)

    def kv_layout(self) -> dict:
        S = self.kv_shards
        nb = self.ecfg.num_blocks
        nf = nb - self.state.allocs[self.own].first_block  # allocatable local blocks (NULL, and SINK with kv_sink)
        return dict(kv_shards=S, block_size=qsa_ops.BLOCK_SIZE, num_blocks=nb, kv_blocks_per_group=nf * S,
                    kv_tokens_per_group=nf * S * qsa_ops.BLOCK_SIZE, kv_pool_bytes=self.kv_pool_bytes,
                    num_slots=self.ecfg.num_slots, sample_k=self.ecfg.sample_k,
                    snapshot_bank=self.state.allocs[self.own].bank, snapshot_bank_bytes=self.bank_bytes,
                    state_slot_bytes=self.state.slot_bytes())

    def release(self, r):
        r.__dict__.pop("_bt_cache", None)
        self.state.release(r)

    # ------------------------------------------------------------------ inputs
    def _bt_entry(self, r, C: int):
        """(list, int32 tensor) device block table of r at context bucket C (None: all NULL; global ids, or this
        rank's local ids when sharded), cached on the request per C. A request's block list only grows by appends
        (Alloc.ensure_blocks; AgentX reserves prompt + max_new at admission), so the entry stays valid while the list
        object and its length are the ones it was built from; release() drops it. The tensor is never written: it is
        both the h2d source and the cache."""
        if r is None:
            cache, key = self.__dict__.setdefault("_bt_null", {}), None
        else:
            cache, key = r.__dict__.setdefault("_bt_cache", {}), (r.blocks, len(r.blocks))
        e = cache.get(C)
        if e is None or (key is not None and (e[0][0] is not key[0] or e[0][1] != key[1])):
            if r is None:  # padded rows / idle groups: every write of theirs goes to the SINK (NULL without one)
                pad = qsa_sh.SINK_BLOCK if getattr(self.ecfg, "kv_sink", False) else qsa_ops.NULL_BLOCK
                bt = [pad] * (C // (qsa_ops.BLOCK_SIZE * self.kv_shards))
            else:
                bt = self.state.allocs[r.group].block_table(r, C, self.kv_shard)
            e = cache[C] = (key, bt, torch.tensor(bt, dtype=I32))
        return e[1], e[2]

    def _block_table(self, r, C: int) -> list[int]:
        """Device block table of r (None: all NULL): global ids, or this rank's local ids when sharded. The cached
        list (`_bt_entry`): read-only."""
        return self._bt_entry(r, C)[0]

    def _block_table_t(self, r, C: int) -> torch.Tensor:
        """The same table as an int32 tensor (cached; read-only)."""
        return self._bt_entry(r, C)[1]

    def _prefill_inputs(self, item, T: int, C: int, mtp_ids=None, samp=None) -> dict:
        d, cfg = self.dev, self.cfg
        if item is None:  # idle DP group: a padded chunk that writes nothing
            r, chunk, start = None, [], 0
            slot, ctx = 0, [cfg.eos_token_id] * 2
        else:
            r, chunk = item[0], item[1]
            start = r.seq_len
            slot, ctx = r.slot, r.ngram_ctx
        n = len(chunk)
        toks = list(mtp_ids if mtp_ids is not None else chunk)
        inp = {
            "positions": self._h2d(torch.arange(start, start + T, dtype=I64)),
            "seq_end": self._h2d(torch.tensor([start + n], dtype=I64)),
            "block_table": self._h2d(self._block_table_t(r, C)),
            "last_row": self._h2d(torch.tensor([max(n - 1, 0)], dtype=I64)),
        }
        padded = toks + [self.ecfg.pad_token] * (T - len(toks))
        ids = self._h2d(torch.tensor(padded, dtype=I32))
        if mtp_ids is not None:
            inp["mtp.ids"] = ids
        else:
            inp.update(ids=ids, n_valid=self._h2d(torch.tensor([n], dtype=I64)),
                       slot=self._h2d(torch.tensor([slot], dtype=I64)))
            inp.update(self._ple_inputs([padded], [ctx]))
            if self.ecfg.sample_k:
                inp["samp"] = self._h2d(torch.tensor([list(samp or (0.0, 0.0, 0.0, 0.0))], dtype=torch.float32))
        return inp

    def _window_inputs(self, wins, T: int, C: int, sampling=None, ple_args: list | None = None) -> dict:
        """Varlen window step inputs of this rank's group: wins = W = T / prefill_window entries, each None (a pad
        window: positions 0.., n_valid 0, scratch slot 0, NULL block table, nothing written) or (req, tokens, start,
        ngram ctx before the window). Per-window inputs: slot / n_valid / seq_end / last_row [W] (last_row: the
        window's last real row in the step's T rows), block_table [W, C / (32 kv_shards)]."""
        Tw = self.window
        W = T // Tw
        assert len(wins) == W, (len(wins), W)
        cfg = self.cfg
        k = cfg.ngram_size - 1
        pos, toks, ctxs, se, lr, nv, sl, bts = [], [], [], [], [], [], [], []
        for w, it in enumerate(wins):
            if it is None:
                r, chunk, start, ctx, slot = None, [], 0, [cfg.eos_token_id] * k, 0
            else:
                r, chunk, start, ctx = it
                slot = r.slot
            n = len(chunk)
            assert n <= Tw, (n, Tw)
            pos.append(torch.arange(start, start + Tw, dtype=I64))
            toks.append(list(chunk) + [self.ecfg.pad_token] * (Tw - n))
            ctxs.append(list(ctx)[-k:])
            se.append(start + n)
            lr.append(w * Tw + max(n - 1, 0))
            nv.append(n)
            sl.append(slot)
            bts.append(self._block_table_t(r, C))
        inp = {
            "positions": self._h2d(torch.cat(pos)),
            "seq_end": self._h2d(torch.tensor(se, dtype=I64)),
            "block_table": self._h2d(torch.stack(bts)),
            "last_row": self._h2d(torch.tensor(lr, dtype=I64)),
            "ids": self._h2d(torch.tensor([t for row in toks for t in row], dtype=I32)),
            "n_valid": self._h2d(torch.tensor(nv, dtype=I64)),
            "slot": self._h2d(torch.tensor(sl, dtype=I64)),
        }
        if ple_args is not None:
            ple_args.append((toks, ctxs))
        else:
            inp.update(self._ple_inputs(toks, ctxs, shared=True))
        if self.ecfg.sample_k:  # the window step's head reads W rows: each window its request's sampling (or greedy)
            sm = [list((sampling or {}).get(it[0].rid) or (0.0,) * 4) if it is not None else [0.0] * 4 for it in wins]
            inp["samp"] = self._h2d(torch.tensor(sm, dtype=torch.float32))
        return inp

    def _mtp_window_inputs(self, gp, tin: dict, follow) -> dict:
        """The MTP window step's inputs (EngineConfig.pd_mtp) of this rank's group: gp = the target step's windows
        (None | (req, chunk, start, ctx)), tin = its inputs (positions, seq_end, last_row, block_table reused). Row t of
        a chunk gets token t + 1: the chunk's next token, then the request's first token in the next window, else
        follow[rid] (its delta continues after this step), else the target step's sampled id of the window (`mtp.fill`:
        its index in next_ids [world, W], read on device)."""
        Tw, W, pad = self.window, len(gp), self.ecfg.pad_token
        ids, fill = [], [-1] * (W * Tw)
        for w, it in enumerate(gp):
            if it is None:
                ids += [pad] * Tw
                continue
            r, chunk = it[0], it[1]
            nxt = gp[w + 1] if w + 1 < W else None
            if nxt is not None and nxt[0] is r:
                tail = [nxt[1][0]]
            elif (follow or {}).get(r.rid) is not None:
                tail = [follow[r.rid]]
            else:
                tail = [pad]
                fill[w * Tw + len(chunk) - 1] = self.own * self.ecfg.tp * W + w
            row = list(chunk[1:]) + tail
            ids += row + [pad] * (Tw - len(row))
        return {k: tin[k] for k in ("positions", "seq_end", "last_row", "block_table")} | {
            "mtp.ids0": self._h2d(torch.tensor(ids, dtype=I32)), "mtp.fill": self._h2d(torch.tensor(fill, dtype=I64))}

    def window_live(self, windows) -> torch.Tensor:
        """Step input `moe_live` of a window step (`prog.moe_live_windows`): pad windows' rows and every window's pad
        tail past its chunk get no routed work (out of the expert schedule, plan 49)."""
        return prog.moe_live_windows([[0 if it is None else len(it[1]) for it in wins] for wins in windows],
                                     self.window)

    def prefill_windows(self, windows, C: int | None = None, keep: bool = False, hold=(), advance: bool = True,
                        read: bool = True, follow=None, sampling=None, between=None):
        """One varlen window step (EngineConfig.prefill_varlen "window"). windows: per DP group a list of W = T /
        prefill_window entries, each None (pad) or (req, tokens): one chunk of <= prefill_window tokens of a request
        of that group; a request's chunks sit in consecutive windows in order (its state chains through its slot and
        its KV). Every rank passes the same windows. Returns (per group, per window the next id after the window's
        last row, None for a pad window; the step env). Requests advance by their chunks; the id after a request's
        last chunk of the step is its r.next_tok. advance False: the same step can run again (the bench's repeats:
        it rewrites the same blocks; the slot state is not restored). read False (queued steps, needs advance
        False): no readback, returns (None, env); the caller reads env["next_ids"] later, and the step's input
        copies stay held until a reading step starts. sampling: {rid: (temperature, top_k, top_p, u)} of the id after
        a request's last row (EngineConfig.sample_k > 0; absent: greedy). With EngineConfig.pd_mtp the MTP window step
        follows (queued behind the target step, no host round trip: env["mtp.next_ids"]); follow: {rid: the token after
        the request's last chunk of this step} for every request whose delta continues after this step (its MTP row
        takes that token; any other request's delta ends here: its last row takes the sampled id y1, and r.drafts =
        [d1] when it advances)."""
        assert self.window and len(windows) == self.n_groups
        assert read or not advance
        h = self._pw_launch(windows, C, keep, hold, follow, sampling, between, read=read)
        if not read:
            return None, h["env"]
        return self._pw_complete(h, advance), h["env"]

    def _pw_launch(self, windows, C, keep, hold, follow, sampling, between, read: bool = True) -> dict:
        """prefill_windows up to its read-back: the plan, the inputs, the target's and MTP's launches (drained), the
        caller's leftover pieces. Returns the step's handle."""
        t_b = time.perf_counter()
        if read:
            self._hold = []
        T = max(self.ecfg.prefill_buckets)
        W = T // self.window
        k = self.cfg.ngram_size - 1
        plan, ends = [], []
        # chains a continued request inside the kernel
        wy = self.ecfg.impls.get("gdn_prefill") in ("nki_wy", "nki_wy_fused")
        for g, wins in enumerate(windows):
            assert len(wins) == W, (g, len(wins), W)
            done, gp = {}, []
            for it in wins:
                if it is None:
                    gp.append(None)
                    continue
                r, chunk = it
                assert r.group == g, (r.rid, r.group, g)
                prev = done.get(r.rid, [])
                assert not (wy and prev) or (gp[-1] is not None and gp[-1][0] is r
                                             and len(gp[-1][1]) == self.window), \
                    f"gdn_prefill nki_wy: request {r.rid}'s chunk continues a window that is not its full previous one"
                start = r.seq_len + len(prev)
                ctx = (list(r.ngram_ctx) + list(prev))[-k:]
                a = self.state.allocs[g]
                a.ensure_blocks(r, start + len(chunk))
                a.assert_writable(r, start, start + len(chunk))
                done[r.rid] = prev + list(chunk)
                gp.append((r, list(chunk), start, ctx))
                ends.append(start + len(chunk))
            plan.append(gp)
        C = C or self._ctx_bucket(max(ends) if ends else 1)
        if getattr(self, "flight", None) is not None:
            self.flight.shape(T, C)
        bt = self._build = dict(t0=t_b, ple=0.0, ple_wait=0.0, h2d=0.0)
        defer_ple = (prefill_defer_ple_enabled(default=getattr(self.ecfg, "prefill_defer_ple", False))
                     and bool(getattr(self.cfg, "ple_layer_ids", ()))
                     and "_window_inputs" not in self.__dict__ and self._uses_engine_run_regions())
        ple_args: list | None = [] if defer_ple else None
        try:
            live = self._h2d(self.window_live(windows))
            tin = self._window_inputs(plan[self.own], T, C, sampling, ple_args=ple_args)
        finally:
            self._build = None
        nxt, self.ple_next = self.ple_next, None
        ple_built = [False]
        if defer_ple and ple_args:
            toks_p, ctxs_p = ple_args[0]

            def _build_prefill_ple():
                ple_built[0] = True
                prev_b = getattr(self, "_build", None)
                self._build = bt
                try:
                    out_p = self._ple_inputs(toks_p, ctxs_p, shared=True)
                finally:
                    self._build = prev_b
                if nxt and self.ple_prefetch_on:
                    self._ple_prefetch(nxt, W)
                return out_p

            self._deferred_inputs = [(_DEFER_PLE, _build_prefill_ple)]
        elif nxt and self.ple_prefetch_on:  # the next step's predicted windows, embedded while this step runs
            self._ple_prefetch(nxt, W)
        # the input build's split (the scheduler's step trace and rank spread): the PLE rows (embed, the shared
        # ring's wait for TP peers and the prefetch job's inside it) and the host -> device copy calls; the rest is
        # block tables and lists
        build_pre_ms = 1e3 * (time.perf_counter() - t_b)
        self.build_split = dict(build_ms=build_pre_ms, ple_ms=1e3 * bt["ple"],
                                ple_wait_ms=1e3 * bt["ple_wait"], h2d_ms=1e3 * bt["h2d"],
                                ple_ids_ms=1e3 * bt.get("ids", 0.0), ple_gather_ms=1e3 * bt.get("gather", 0.0),
                                ple_decode_ms=1e3 * bt.get("decode", 0.0),
                                ple_pf_wait_ms=1e3 * bt.get("pf_wait", 0.0), ple_pf_hits=bt.get("pf_hits", 0),
                                ple_pf_misses=bt.get("pf_misses", 0))
        # between: the caller's host work while the step runs (plan 57's async export: read back and pack the
        # gathers launched at the boundary), in pieces (between() -> True while pieces remain) after the target's
        # region launches from region prefill_wait_lag on (lag + 1 regions queued: the device runs them meanwhile),
        # then the MTP step's; run_regions drains its queue before it returns, so only a remainder is exposed
        bw = HostPieces(between) if between is not None else None
        bkw = dict(between=bw, between_after=getattr(self, "prefill_wait_lag", 0)) if bw is not None else {}
        try:
            env = self.run_regions(self.prefill_key(C), tin | {"moe_live": live}, keep=keep, hold=hold, **bkw)
        finally:
            if defer_ple:
                self._deferred_inputs = None
        if ple_built[0]:
            self.build_split.update(ple_ms=1e3 * bt["ple"], ple_wait_ms=1e3 * bt["ple_wait"],
                                    h2d_ms=1e3 * bt["h2d"], ple_ids_ms=1e3 * bt.get("ids", 0.0),
                                    ple_gather_ms=1e3 * bt.get("gather", 0.0),
                                    ple_decode_ms=1e3 * bt.get("decode", 0.0),
                                    ple_pf_wait_ms=1e3 * bt.get("pf_wait", 0.0), ple_pf_hits=bt.get("pf_hits", 0),
                                    ple_pf_misses=bt.get("pf_misses", 0))
        fwd = self._fwd
        front = False
        menv = mfwd = None
        if self.ecfg.pd_mtp:
            front = self.mtp_front_step(plan, follow)  # plan 81: no delta ends here, only the MTP cache writes
            self.mtp_front_steps, self.mtp_front_last = getattr(self, "mtp_front_steps", 0) + front, front
            mkw = dict(between=bw) if bw is not None else {}
            menv = self.run_regions(prog.MTP_FRONT_KEY if front else self.mtp_prefill_key(C),
                                    self._mtp_window_inputs(plan[self.own], tin, follow) | {
                                        "next_ids": env["next_ids"], "mtp.hsrc": env[self.hidden], "moe_live": live},
                                    **mkw)
            env["mtp.next_ids"], mfwd, self._fwd = menv["mtp.next_ids"], self._fwd, fwd
        if bw is not None:  # what the regions' hooks left: after both drains, exposed
            while bw.more:
                bw.step()
        return dict(env=env, menv=menv, fwd=fwd, mfwd=mfwd, plan=plan, windows=windows, T=T, C=C, front=front,
                    follow=follow, build_split=self.build_split, mtp_front=front if self.ecfg.pd_mtp else None)

    def _pw_complete(self, h: dict, advance: bool) -> list:
        """prefill_windows' read-back: ids (completes the step), MTP drafts, then each request's advance, next_tok and
        drafts."""
        env, menv, plan, windows, T, C = h["env"], h["menv"], h["plan"], h["windows"], h["T"], h["C"]
        follow = h["follow"]
        self._fwd = h["fwd"]
        ids = self._group_ids(self._finish(env, "next_ids", T=T, C=C, B=sum(it is not None for w in windows
                                                                             for it in w), rows=T))
        d1 = None
        if self.ecfg.pd_mtp:
            self._fwd = h["mfwd"]
            d1 = self._group_ids(self._finish(menv, "mtp.next_ids", T=T, C=C, rows=T))
        out = []
        for g, gp in enumerate(plan):
            og = [ids[g][w] if it is not None else None for w, it in enumerate(gp)]
            if not advance:
                out.append(og)
                continue
            last = {}
            for w, it in enumerate(gp):
                if it is not None:
                    self.state.allocs[g].advance(it[0], it[1])
                    last[it[0].rid] = (it[0], og[w], d1[g][w] if d1 is not None else None)
            for r, t, d in last.values():
                r.next_tok = t
                if d1 is not None:
                    r.drafts = [] if (follow or {}).get(r.rid) is not None else [d]
            out.append(og)
        return out

    def _decode_inputs(self, rows, B: int, L: int, C: int, samp=None) -> dict:
        """rows: list of (req, tokens[L]) for this rank's group; padded to B requests. samp: per row (temperature,
        top_k, top_p, u) or None (greedy). The token-independent part (`_decode_static`) and the part the tokens just
        read back decide (`_decode_dynamic`); the lookahead loop (plan 68) builds the first while the previous step
        runs."""
        st = self._decode_static([r for r, _ in rows], B, L, C)
        inp = self._decode_dynamic(rows, B, L, C, samp=samp, have=st) | st
        head = ("ids", "positions", "slots", "out_slots", "block_tables")  # the inputs' historical order
        return {k: inp[k] for k in head} | {k: v for k, v in inp.items() if k not in head}

    def _decode_slots(self, reqs, B: int, L: int) -> dict:
        """slots / out_slots of a decode step's requests (candidate slots: one slot per request with every state
        windowed: unused, the home slot repeated); padded requests: scratch slot 0."""
        slots = [r.slot for r in reqs] + [0] * (B - len(reqs))
        outs = [list(r.slots[:L]) if L > 1 and len(r.slots) >= L else [r.slot] * L for r in reqs]
        outs += [[0] * L for _ in range(B - len(reqs))]
        return {"slots": self._h2d(torch.tensor(slots, dtype=I64)),
                "out_slots": self._h2d(torch.tensor(outs, dtype=I64).reshape(B, L))}

    def _decode_static_kv(self, reqs, B: int, L: int, C: int, bt: torch.Tensor | None = None) -> dict:
        """The KV-addressing static inputs of a decode step: `block_tables` (L rows per request) and F3 `comp_slots`.
        bt: the block tables' CPU source already built (plan 118's prepare patcher: its patched table, equal to the
        stack below), else stacked here."""
        if bt is None:
            null = self._block_table_t(None, C)
            bt = torch.stack([row for r in reqs for row in [self._block_table_t(r, C)] * L]
                             + [null] * (L * (B - len(reqs))))
        inp = {"block_tables": self._h2d(bt)}
        if getattr(self, "comp_slot_on", False):
            cs = [r.comp_slot for r in reqs] + [0] * (B - len(reqs))
            inp["comp_slots"] = self._h2d(torch.tensor(cs, dtype=I32))
        return inp

    def _decode_static(self, reqs, B: int, L: int, C: int, bt: torch.Tensor | None = None) -> dict:
        """A decode step's inputs that no token decides: the block tables at bucket C (L rows per request, padded
        requests NULL / SINK), F3 `comp_slots [B]` int32 (pad requests: slot 0), and — when every request has one
        home state slot (G1 with the PLE window: r.slot never moves) — `slots`, `out_slots`, and token-independent G1
        inputs `g1_slots` & `g1_cwr` (-2 H2Ds on the inter-step critical path). bt: `_decode_static_kv`'s."""
        inp = self._decode_static_kv(reqs, B, L, C, bt=bt)
        if all(len(r.slots) <= 1 for r in reqs):
            inp.update(self._decode_slots(reqs, B, L))
            if decode_pd.uses_g1(self.ecfg):
                assert L == self.ecfg.mtp_k + 1, (L, self.ecfg.mtp_k)
                g1s = decode_pd.g1_static([(r.slots or [r.slot])[0] for r in reqs], B, L, self.ecfg.num_slots)
                inp.update({k: self._h2d(v) for k, v in g1s.items()})
        return inp

    def _build_samp(self, samp, B: int, L: int) -> torch.Tensor:
        """Build the `[B * L, 4]` fp32 sampling input tensor for decode / decode_chain."""
        # per request: None (greedy), one (temperature, top_k, top_p, u) tuple (its L rows share it: L == 1, or a
        # greedy row) or L tuples, one uniform per verify row (MTP sampled verify: the one-hot acceptance rule
        # d_j == y_j is exact only when each row's y_j is sampled with its own uniform)
        sm = []
        for x in (samp or []):
            if x is None:
                sm += [[0.0] * 4] * L
            elif isinstance(x[0], (list, tuple)):
                assert len(x) == L, (len(x), L)
                sm += [list(t) for t in x]
            else:
                if L > 1 and x[0] > 0:
                    raise ValueError("sampled MTP verify needs one uniform per row: pass L sampling tuples")
                sm += [list(x)] * L
        sm = sm[: B * L] + [[0.0] * 4] * (B * L - len(sm))
        return self._h2d(torch.tensor(sm, dtype=torch.float32))

    def _decode_dynamic(self, rows, B: int, L: int, C: int, samp=None, have=()) -> dict:
        """The rest of `_decode_inputs` (rows' tokens and positions, G1 / PLE window rows, PLE, sampling rows); keys
        in `have` (a `_decode_static` dict) are not rebuilt."""
        k = self.cfg.ngram_size - 1
        eos = self.cfg.eos_token_id
        ids, pos, ctxs = [], [], []
        for r, toks in rows:
            for j, t in enumerate(toks):
                ids.append(t)
                pos.append(r.seq_len + j)
                ctxs.append((r.ngram_ctx + list(toks[:j]))[-k:])
        for _ in range(B - len(rows)):
            for _ in range(L):
                ids.append(self.ecfg.pad_token)
                pos.append(0)
                ctxs.append([eos] * k)
        inp = {
            "ids": self._h2d(torch.tensor(ids, dtype=I32)),
            "positions": self._h2d(torch.tensor(pos, dtype=I64)),
        }
        if "slots" not in have:
            inp.update(self._decode_slots([r for r, _ in rows], B, L))
        if decode_pd.uses_g1(self.ecfg):  # G1: home slot slots[0] and the previous verify's committed count per request
            assert L == self.ecfg.mtp_k + 1, (L, self.ecfg.mtp_k)
            g1_sl = [(r.slots or [r.slot])[0] for r, _ in rows]
            g1_ac = [r.g1_acc for r, _ in rows]
            if "g1_slots" in have and "g1_cwr" in have:
                g1 = decode_pd.g1_dynamic(g1_sl, g1_ac, B, L, self.ecfg.num_slots)
            else:
                g1 = decode_pd.g1_inputs(g1_sl, g1_ac, B, L, self.ecfg.num_slots)
            inp.update({k: self._h2d(v) for k, v in g1.items()})
        if getattr(self.ecfg, "ple_window", False) and getattr(self.cfg, "ple_layer_ids", ()):
            Ls = self.cfg.ple_conv_state_len  # the PLE window: rows [acc, acc + Ls) of each home slot
            pr = decode_pd.ple_window_rows([r.slot for r, _ in rows], [r.g1_acc for r, _ in rows], B, Ls, Ls + L)
            inp["ple_rows"] = self._h2d(pr)
        inp.update(self._ple_inputs(np.asarray(ids, np.int64).reshape(-1, 1), ctxs))
        if self.ecfg.sample_k:
            inp["samp"] = self._build_samp(samp, B, L)
        return inp

    def _mtp_decode_inputs(self, rows, R: int, C: int, hsrc, seq_L: int = 1) -> dict:
        """rows: list of (req, position, token, hidden row) for this rank's group; padded to R rows.
        seq_L: consecutive rows per sequence (L for MTP pass 1, 1 for passes 2..k)."""
        d = self.dev
        ids, pos, bts, hr = [], [], [], []
        for r, p, t, h in rows:
            ids.append(t)
            pos.append(p)
            bts.append(self._block_table_t(r, C))
            hr.append(h)
        null = self._block_table_t(None, C)
        for _ in range(R - len(rows)):
            ids.append(self.ecfg.pad_token)
            pos.append(0)
            bts.append(null)
            hr.append(0)
        inp = {"mtp.ids": self._h2d(torch.tensor(ids, dtype=I32)), "positions": self._h2d(torch.tensor(pos, dtype=I64)),
               "block_tables": self._h2d(torch.stack(bts)), "mtp.hrows": self._h2d(torch.tensor(hr, dtype=I64)),
               "mtp.hsrc": hsrc}
        if getattr(self, "comp_slot_on", False):
            assert R % seq_L == 0, (R, seq_L)
            B_seq = R // seq_L
            cs = [rows[b * seq_L][0].comp_slot if b * seq_L < len(rows) else 0 for b in range(B_seq)]
            inp["comp_slots"] = self._h2d(torch.tensor(cs, dtype=I32))
        return inp

    def _ple_setup(self, ecfg: EngineConfig, log) -> None:
        """Plan 57 Job E, prefill pools (host_kv_bytes > 0, window steps):
        - FLASHNEXT_PLE_SHARED (default 1): the window steps' PLE rows embedded once per TP group (SharedEmbed: each TP
          rank embeds its share of the windows into its group's memfd ring; bitwise checked at the first step), not
          once per TP rank. Needs the ring descriptors the supervisor passes (RING_FDS_ENV); without them, off.
        - FLASHNEXT_PLE_RESIDENT "off" (default) | "populate" | "lock": opt-in only, since prof-258 found the table
          fully resident in j258 with flat gather times (no eviction to prevent). "populate": every prefill process
          prefaults its page tables of the table (MADV_POPULATE_READ); "lock": also the first one per service (an
          flock under /dev/shm keyed by the supervisor's pid) mlocks it. On a background thread; ple_resident
          reports it."""
        if ecfg.host_kv_bytes and self.window:
            self.ple_prefetch_on = os.environ.get("FLASHNEXT_PLE_PREFETCH", "1") != "0"
            if os.environ.get("FLASHNEXT_PLE_SHARED", "1") != "0" and ecfg.tp > 1 and self.lay.split:
                fds = [int(x) for x in os.environ.get(RING_FDS_ENV, "").split(",") if x.strip()]
                if self.own < len(fds):  # the supervisor's memfd of this DP group (service pd_arena.create_rings)
                    self.ple_shared = SharedEmbed(self.ple_host, fds[self.own], ecfg.tp, self.tp_rank,
                                                  max(ecfg.prefill_buckets), log=log, label=f"g{self.own}")
                else:
                    log(f"PLE shared rows: off (no ring descriptor for DP group {self.own} in {RING_FDS_ENV}: "
                        f"{len(fds)} given); every TP rank embeds the whole step")
        mode = os.environ.get("FLASHNEXT_PLE_RESIDENT", "off")
        if mode not in ("lock", "populate"):
            return
        lock = False
        if mode == "lock":
            fd = os.open(f"/dev/shm/flashnext-ple-mlock-{os.getppid()}", os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._ple_lock_fd, lock = fd, True  # held for the process's life: one locker per service
            except OSError:
                os.close(fd)
        tbl = self.ple_host

        def run():
            self.ple_resident = tbl.make_resident(lock, log)

        threading.Thread(target=run, name="ple-resident", daemon=True).start()

    def _ple_inputs(self, tokens, ctxs, shared: bool = False) -> dict:
        """PLE step input: the host-gathered n-gram rows `ple_emb` [rows, 2560] BF16 (ple_table "host"), else the
        n-gram contexts `ngram_ctx` [rows', 2] int32 for the in-graph hash. tokens: per row of ctxs, its tokens.
        shared (window steps): through the TP group's SharedEmbed when there is one."""
        if self.ple_host is not None:
            b = getattr(self, "_build", None)  # engines built by __new__ (test stubs) have neither
            t0 = time.perf_counter()
            tok, ctx = np.asarray(tokens, np.int64), np.asarray(ctxs, np.int64)
            sh = getattr(self, "ple_shared", None) if shared else None
            if b is not None:  # embed's ids / gather / decode split into the build timers
                self.ple_host.timers = b
            try:
                emb = (sh.embed(tok, ctx) if sh is not None else
                       self.ple_host.embed_windows(tok, ctx) if shared else self.ple_host.embed(tok, ctx))
            finally:
                self.ple_host.timers = None
            if b is not None:
                b["ple"] += time.perf_counter() - t0
                b["ple_wait"] += sh.last_wait_s if sh is not None else 0.0
            return {"ple_emb": self._h2d(emb)}
        return {"ngram_ctx": self._h2d(torch.tensor(ctxs, dtype=I32))}

    def _ple_prefetch(self, wins, W: int) -> None:
        """Queue this rank's share of a predicted window step on the PLE table's prefetch thread: wins = [(window
        index, tokens <= prefill_window, ctx)] of this rank's group; the share is SharedEmbed's (np.array_split of the W
        windows over the TP ranks), all of them without one. Tokens padded as _window_inputs pads them."""
        Tw, k = self.window, self.cfg.ngram_size - 1
        sh = getattr(self, "ple_shared", None)
        mine = set(np.array_split(np.arange(W), sh.tp)[sh.tp_rank].tolist()) if sh is not None else None
        toks, ctxs = [], []
        for w, chunk, ctx in wins:
            if (mine is None or w in mine) and 0 < len(chunk) <= Tw:
                toks.append(list(chunk) + [self.ecfg.pad_token] * (Tw - len(chunk)))
                ctxs.append(list(ctx)[-k:])
        if toks:
            self.ple_host.prefetch_windows(np.asarray(toks, np.int64), np.asarray(ctxs, np.int64))

    def _h2d(self, t: torch.Tensor) -> torch.Tensor:
        """Host -> device input copy whose CPU source stays referenced until the next step starts. The copy is
        asynchronous: a freed (and reused) source buffer gave intermittently wrong inputs (wrong tokens for ~1 in 8
        requests, never with a host sync after building the inputs)."""
        self._hold.append(t)
        b = getattr(self, "_build", None)  # engines built by __new__ (test stubs) have none
        t0 = time.perf_counter() if b is not None else 0.0
        pool_ctx = self.__dict__.get("_h2d_reuse_ctx")
        max_b = self.__dict__.get("_h2d_reuse_max", H2D_REUSE_MAX_BYTES) if pool_ctx is not None else 0
        if pool_ctx is not None and max_b > 0 and t.numel() * t.element_size() <= max_b:
            bank, cursors = pool_ctx
            key = (tuple(t.shape), t.dtype)
            idx = cursors.get(key, 0)
            cursors[key] = idx + 1
            bufs = bank.get(key)
            if bufs is None:
                bufs = bank[key] = []
            if idx < len(bufs):
                out = bufs[idx]
                out.copy_(t if t.is_contiguous() else t.contiguous())
            else:
                out = t.clone() if self.dev.type == "cpu" else t.to(self.dev)
                bufs.append(out)
        else:
            out = t.to(self.dev)
        if b is not None:
            b["h2d"] += time.perf_counter() - t0
        return out

    def prefill_region_count(self, C: int) -> int:
        """The target forward's region count at context bucket C (Engine.prefill_windows' key and granularity; plan
        172's pacing of the carry's pieces)."""
        key = self.prefill_key(C)
        if isinstance(key, str):
            key = (key, 1)
        return len(self.regions(key, self.granularity_of(key, max(self.ecfg.prefill_buckets))))

    def _ctx_bucket(self, n: int) -> int:
        return pick_bucket(self.ecfg.context_buckets, n)

    # ------------------------------------------------------------------ steps
    def prefill_step(self, items, follow=None, T: int | None = None, C: int | None = None, trace: bool = False,
                     sampling=None, hold=()):
        """items: per DP group None | (req, chunk tokens). follow: per group the token after the chunk when the
        prompt continues (non-final chunk), else None (the target's output is used). sampling: per group None |
        (temperature, top_k, top_p, u) of the chunk's last row (None = greedy). Returns (next ids per group,
        MTP drafts per group | None). Final chunks (follow None) set req.next_tok / req.drafts."""
        assert len(items) == self.n_groups
        self._hold = []  # the previous step's outputs were read: its input copies are complete
        follow = follow or [None] * self.n_groups
        lens = [len(it[1]) for it in items if it is not None]
        T = T or pick_bucket(self.ecfg.prefill_buckets, max(lens))
        C = C or self._ctx_bucket(max(it[0].seq_len + len(it[1]) for it in items if it is not None))
        for g, it in enumerate(items):
            if it is not None:
                a = self.state.allocs[it[0].group]
                # a final chunk's MTP drafts 2..k (`_more_drafts`) write the MTP layer's KV at seq_len .. seq_len + k
                # - 2 past the chunk: their blocks must be the request's own (an unallocated table entry is NULL, and
                # an owner write through it lands in the NULL block, which must stay zero)
                extra = self.ecfg.mtp_k - 1 if self.ecfg.mtp and self.ecfg.mtp_k > 1 and follow[g] is None else 0
                a.ensure_blocks(it[0], it[0].seq_len + len(it[1]) + extra)
                a.assert_writable(it[0], it[0].seq_len, it[0].seq_len + len(it[1]) + extra)
                if decode_pd.uses_g1(self.ecfg) and (it[0].g1_acc or it[0].slot != (it[0].slots or [it[0].slot])[0]):
                    # G1 keeps a decoded request's GDN state deferred in its window / pending record: the classic
                    # pools the prefill continues from are stale
                    raise NotImplementedError("gdn_decode g1: prefill after a decode step (rid "
                                              f"{it[0].rid}: g1_acc {it[0].g1_acc}, slot {it[0].slot})")
        own = items[self.own]
        own_start = own[0].seq_len if own is not None else 0
        # MoE row mask (host-built from items, identical on every rank): only the chunks' tokens get routed experts,
        # never the pad tail (past seq_end) or an idle group's rows (plan 49: their values come from stale memory)
        live = self._moe_live([len(it[1]) if it is not None else 0 for it in items], T, "prefill")
        samp = sampling[self.own] if sampling is not None and own is not None else None
        env = self.run_regions(self.prefill_key(C),
                               self._prefill_inputs(own, T, C, samp=samp) | {"moe_live": live}, keep=trace, hold=hold)
        if hold:  # the named outputs stay readable after the step (benches: logits at chosen rows)
            self.last_env = env
        nxt = [v[0] if it is not None else None
               for v, it in zip(self._group_ids(self._finish(env, "next_ids", T=T, C=C, B=1, rows=T)), items)]
        drafts = None
        if self.ecfg.mtp:
            mtp_toks = [None if it is None else list(it[1][1:]) + [follow[g] if follow[g] is not None else nxt[g]]
                        for g, it in enumerate(items)]
            menv = self.run_regions(self.mtp_prefill_key(C),
                                    self._prefill_inputs(own, T, C, mtp_ids=mtp_toks[self.own] or []) |
                                    {"mtp.hsrc": env[self.hidden], "moe_live": live})
            d1 = [v[0] if it is not None else None
                  for v, it in zip(self._group_ids(self._finish(menv, "mtp.next_ids", T=T, C=C, B=1, rows=T)),
                                   items)]
            drafts = [[x] if x is not None else None for x in d1]
        if getattr(self, "comp_slot_on", False) and own is not None and own[1]:
            # Sync newly written prefill + mtp_prefill blocks into F3 `comp_slot` before `_more_drafts` / decode reads
            pd_export.sync_comp_slot_from_paged(
                self, own[0], own_start // BLOCK, -(-(own_start + len(own[1])) // BLOCK),
                compile_fn=rt.compile, wait_fn=rt.wait)
        trace_out = None
        if trace and own is not None:
            trace_out = self._trace(env, torch.arange(len(own[1]), dtype=I64).to(self.dev), len(own[1]), "prefill")
        for g, it in enumerate(items):
            if it is None:
                continue
            r, chunk = it
            self.state.allocs[r.group].advance(r, list(chunk))
            if follow[g] is None:
                r.next_tok = nxt[g]
                if drafts is not None:
                    r.drafts = drafts[g]
        if drafts is not None and self.ecfg.mtp_k > 1:
            fin = [it[0] if (it is not None and follow[g] is None) else None for g, it in enumerate(items)]
            if any(f is not None for f in fin):
                own_r = fin[self.own]
                self._more_drafts([[f] if f is not None else [] for f in fin], menv[self.mtp_hidden],
                                  [[len(own[1]) - 1]] if own_r is not None else [[]], C)
        if trace:
            return nxt, drafts, trace_out
        return nxt, drafts

    def _more_drafts(self, groups_reqs, hsrc, hrows_own, C):
        """Drafts d2..dk for requests whose r.drafts == [d1]: k-1 single-row MTP steps (position = seq_len + i - 2
        for draft i; hidden = previous MTP streams of the request's row)."""
        R = pick_bucket(self.ecfg.decode_buckets, max(1, max(len(x) for x in groups_reqs)))
        hr = hrows_own[0] if hrows_own else []
        for i in range(2, self.ecfg.mtp_k + 1):
            rows = [(r, r.seq_len + i - 2, r.drafts[-1], h) for r, h in zip(groups_reqs[self.own], hr)]
            menv = self.run_regions(("mtp_decode", 1), self._mtp_decode_inputs(rows, R, C, hsrc) |
                                    {"moe_live": self._moe_live([len(x) for x in groups_reqs], R, "mtp_decode")})
            ids = self._group_ids(self._finish(menv, "mtp.next_ids", B=R, rows=R, C=C))
            for g, reqs in enumerate(groups_reqs):
                for b, r in enumerate(reqs):
                    r.drafts.append(ids[g][b])
            hsrc = menv[self.mtp_hidden]
            hr = list(range(len(groups_reqs[self.own])))

    def _decode_begin(self, batches, B: int | None, C: int | None) -> tuple:
        """A decode step's bucket B, context bucket C and this group's rows [(req, L verify tokens)], after allocating
        and checking every request's writable span (decode_step; the lookahead loop's decode_launch)."""
        assert len(batches) == self.n_groups
        k = self.ecfg.mtp_k
        L = k + 1
        # positions written this step: verify rows seq_len .. seq_len + k, MTP pass 1 the same, pass i >= 2 at the new
        # seq_len + i - 2 <= seq_len + 2k - 1 (acceptance a <= k): all in the request's own blocks (an unallocated
        # table entry is NULL; an owner write through it would land in the NULL block, which must stay zero)
        span = max(L, 2 * k)
        allocs = self.state.allocs
        nmax = 0
        max_seq = -1
        need_c = C is None
        for g, b in enumerate(batches):
            nb = len(b)
            if nb > nmax:
                nmax = nb
            if not nb:
                continue
            a = allocs[g]
            ta = type(a)
            ad = a.__dict__
            fast = (ta.ensure_blocks is Alloc.ensure_blocks
                    and ta.assert_writable is Alloc.assert_writable
                    and "ensure_blocks" not in ad and "assert_writable" not in ad)
            refs = a.refs if fast else None
            for r in b:
                sl = r.seq_len
                if need_c and sl > max_seq:
                    max_seq = sl
                if r.group != g:
                    ag = allocs[r.group]
                    ag.ensure_blocks(r, sl + span)
                    ag.assert_writable(r, sl, sl + span)
                elif fast:
                    end = sl + span
                    blks = r.blocks
                    need = (end + BLOCK - 1) // BLOCK
                    if len(blks) < need:
                        a.ensure_blocks(r, end)
                    j1 = need if need < len(blks) else len(blks)
                    for j in range(sl // BLOCK, j1):
                        blk = blks[j]
                        if refs.get(blk, 0) != 1:
                            raise AssertionError(
                                f"write to shared block {blk} (logical {j}, refcount {refs.get(blk, 0)}) "
                                f"by request {r.rid}")
                else:
                    a.ensure_blocks(r, sl + span)
                    a.assert_writable(r, sl, sl + span)
                if len(r.drafts) > k:
                    raise AssertionError((r.rid, r.drafts, k))
        B = B or pick_bucket(self.ecfg.decode_buckets, nmax)
        if need_c:
            if max_seq < 0:
                raise ValueError("max() arg is an empty sequence")
            C = self._ctx_bucket(max_seq + L)
        if self.decode_grid is not None:
            B, C = warmed_shape(self.decode_grid, B, C)
        if getattr(self, "flight", None) is not None:
            self.flight.shape(B, C)
        # a request with fewer than k drafts (an imported request's first verify: the prefill engine sends y1 and d1
        # only, pd_record) fills its remaining verify rows with its last token repeated: they run as forced rejections
        # (their KV / state writes are rewritten by the next step, as a rejected draft's are) and acceptance stops at
        # its real drafts; MTP pass 1 then gives it k drafts again
        rows = []
        for r in batches[self.own]:
            dr = r.drafts
            nd = len(dr)
            if nd == k:
                rows.append((r, [r.next_tok, *dr]))
            else:
                pad_t = dr[-1] if nd else r.next_tok
                rows.append((r, ([r.next_tok] + list(dr) + [pad_t] * (k - nd))[:L]))
        return B, C, rows

    def decode_step(self, batches, B: int | None = None, C: int | None = None, trace: bool = False,
                    sampling=None, accept=None, between=None):
        """batches: per DP group a list of requests (each with next_tok, and drafts when mtp_k > 0). sampling: per
        group a list aligned with batches[g] of (temperature, top_k, top_p, u) | None (greedy). accept: None (exact
        acceptance: d_j accepted iff it equals the verify row's y_{j-1}), or per group a list aligned with batches[g]
        of forced accepted-draft counts a (FLASHNEXT_MTP_ACCEPT=synthetic: the measure's frozen acceptance), clamped
        to [0, len(r.drafts)]: the request commits [d1 .. da, y_a] whatever the drafts' values, with its KV, state slot
        (slots[a]) and MTP pass-1 row (a) those of that commit; an entry None keeps that request's exact acceptance
        (the P/D smoke's debug knob, plan 57). between: called after the step's launches, before its readback.
        trace: also return the step's trace: True (per-layer streams and local logits at this group's requests' rows)
        or "logits" (only the local logits, at all B x (k + 1) rows: one debug-logits shape per bucket, idle groups
        included). Returns per group, per request the emitted tokens (1 .. k+1)."""
        self._hold = []
        k = self.ecfg.mtp_k
        L = k + 1
        B, C, rows = self._decode_begin(batches, B, C)
        samp = sampling[self.own] if sampling is not None else None
        live = [len(b) * L for b in batches]  # real rows per group (the padding requests' rows get no experts)
        if getattr(self.ecfg, "decode_chain", None) is not None and k > 0 and not trace:
            return self._chain_step(batches, rows, B, C, samp, live, accept, between)
        env = self.run_regions(("decode", L), self._decode_inputs(rows, B, L, C, samp=samp) |
                               {"moe_live": self._moe_live(live, B * L, "decode")}, keep=bool(trace))
        if between is not None:  # the caller's launches while the step runs (plan 57's async import rounds)
            between()
        ids = self._group_ids(self._finish(env, "next_ids", B=B, rows=B * L, C=C))
        out, acc = [], []
        for g, reqs in enumerate(batches):
            og, ag = [], []
            for b, r in enumerate(reqs):
                y = ids[g][b * L : (b + 1) * L]
                a = None if accept is None else accept[g][b]
                if a is not None:
                    j = max(0, min(int(a), len(r.drafts)))
                else:
                    j = 0
                    while j < len(r.drafts) and r.drafts[j] == y[j]:
                        j += 1
                ag.append(j)
                og.append(list(r.drafts[:j]) + [y[j]])  # == y[: j + 1] under exact acceptance
                r.n_drafted = getattr(r, "n_drafted", 0) + len(r.drafts)
                r.n_accepted = getattr(r, "n_accepted", 0) + j
                self.stats["drafted"] += len(r.drafts)
                self.stats["accepted"] += j
                self.stats["verify_rows"] += 1
            out.append(og)
            acc.append(ag)
        trace_out = None
        if trace:
            n_tr = B * L if trace == "logits" else len(rows) * L  # "logits": every row (one shape per bucket, idle
            rws = torch.arange(n_tr, dtype=I64).to(self.dev)      # groups too); True: this group's requests' rows
            trace_out = self._trace(env, rws, n_tr, "decode", layers=trace != "logits")
        # state update: processed = [next_tok, d1..dj]; pending = y_j; current slot = slots[j]
        old = {}  # by request object: default rids repeat across DP groups (one counter per group's Alloc)
        for g, reqs in enumerate(batches):
            for b, r in enumerate(reqs):
                j = acc[g][b]
                old[id(r)] = r.seq_len
                self.state.allocs[r.group].advance(r, [r.next_tok] + list(r.drafts[:j]))
                if L > 1 and len(r.slots) > 1:  # candidate slots; one windowed slot stays put
                    r.slot = r.slots[j]
                r.g1_acc = j + 1  # G1's deferred commit: the next verify folds the j + 1 committed tokens' record
                r.next_tok = out[g][b][-1]
                r.drafts = []
        if k > 0:
            mine = batches[self.own]
            mrows = []
            for b, r in enumerate(mine):
                y = ids[self.own][b * L : (b + 1) * L]
                c = out[self.own][b]  # the commit [d1 .. da, y_a]: the MTP row at old + jj pairs the verify row's
                # hidden with the token committed at old + jj + 1, which is d_{jj+1} for jj < a (== y_jj under exact
                # acceptance, not under forced acceptance); rows past a are rejected (rewritten by the next step)
                for jj in range(L):
                    mrows.append((r, old[id(r)] + jj, c[jj] if jj < len(c) else y[jj], b * L + jj))
            mtp_in = (self._mtp_decode_inputs(mrows, B * L, C, env[self.hidden], seq_L=L)
                      if getattr(self, "comp_slot_on", False)
                      else self._mtp_decode_inputs(mrows, B * L, C, env[self.hidden]))
            menv = self.run_regions(("mtp_decode", 1),
                                    mtp_in | {"moe_live": self._moe_live(live, B * L, "mtp_decode")})
            mids = self._group_ids(self._finish(menv, "mtp.next_ids", B=B, rows=B * L, C=C))
            for g, reqs in enumerate(batches):
                for b, r in enumerate(reqs):
                    r.drafts = [mids[g][b * L + acc[g][b]]]
            if k > 1:
                self._more_drafts(batches, menv[self.mtp_hidden],
                                  [[b * L + acc[self.own][b] for b in range(len(mine))]], C)
        if trace:
            return out, trace_out
        return out

    def _chain_inputs(self, mine, B: int, accept_own=None) -> dict:
        """The decode chain's own step inputs (program.build_chain_stages) for this group's requests `mine`, padded to
        B: drafts [B, k] (a short draft list padded with its last token, as its verify rows are), their real counts,
        the forced counts (accept=; -1 = exact acceptance)."""
        k = self.ecfg.mtp_k
        pad = self.ecfg.pad_token
        dr = np.full((B, k), pad, dtype=np.int32)
        nd = np.zeros(B, dtype=np.int64)
        fo = np.full(B, -1, dtype=np.int64)
        for b, r in enumerate(mine):
            rds = r.drafts
            nr = len(rds)
            nd[b] = nr
            if nr >= k:
                dr[b] = rds[:k]
            elif nr > 0:
                dr[b, :nr] = rds
                dr[b, nr:] = rds[-1]
            else:
                dr[b, :] = r.next_tok
            if accept_own is not None:
                a = accept_own[b]
                if a is not None:
                    ai = int(a)
                    fo[b] = ai if ai > 0 else 0
        return {"drafts": self._h2d(torch.from_numpy(dr)),
                "ndrafts": self._h2d(torch.from_numpy(nd)),
                "acc_force": self._h2d(torch.from_numpy(fo))}

    def _chain_step(self, batches, rows, B: int, C: int, samp, live, accept, between=None):
        """decode_step as one device chain (EngineConfig.decode_chain; program.build_chain_stages): verify, device
        acceptance, MTP passes 1..k in one forward and ONE host read of `chain.out` (every group's verify ids,
        acceptance and next drafts). Same commits as the host path: [d1 .. da, y_a], state slot slots[a]; the
        device's exact acceptance is checked against the host's rule on the same ids (a mismatch raises). between:
        decode_step's (after the chain's launches, before its one read). Its two halves are the lookahead loop's
        (plan 68: decode_launch / decode_complete)."""
        h = self._chain_launch(batches, rows, B, C, samp, accept)  # live == [len(b) * L]: `_chain_masks`
        if between is not None:  # the caller's launches while the chain runs (plan 57's async import rounds)
            between()
        return self._chain_complete(h)

    def _ple_native_emb(self):
        """Plan 141: the decode chain's native PLE embed (ple_native.NativeEmbed: built, loaded and self-tested on
        first use, a failure raises) when FLASHNEXT_DECODE_PLE_NATIVE=1 (inline, before Region 1), or as
        ple_native.set_native sets; else None (the Python worker, as before)."""
        d = self.__dict__
        on = d.get("_ple_native_on")
        if on is None:
            from . import ple_native

            on = d["_ple_native_on"] = ple_native.mode() != "off"
        if not on:
            return None
        emb = d.get("_ple_native")
        if emb is None:
            from . import ple_native

            emb = d["_ple_native"] = ple_native.NativeEmbed(self.ple_host, log=getattr(self, "log", None))
        return emb

    def _ensure_ple_plane(self) -> HostPlane:
        plane = self.__dict__.get("_ple_plane")
        if plane is None:
            plane = self._ple_plane = HostPlane(name=f"ple-dec-r{getattr(self, 'rank', 0)}")
            self._ple_plane_fin = weakref.finalize(self, _close_ple_plane, plane)
        return plane

    def _uses_engine_run_regions(self) -> bool:
        rr = self.run_regions
        return (getattr(rr, "__func__", None) is Engine.run_regions
                or bool(getattr(rr, "_is_engine_run_regions", False)))

    @property
    def deferred_launch(self) -> bool:
        """The engine launches steps with deferred inputs: a decode chain (EngineConfig.decode_chain: the 200M decode
        pool's) or the window prefill's deferred PLE (EngineConfig.prefill_defer_ple: the 200M T4096 prefill
        pools'). Engine.run_regions then pins each step's inputs to the next step (main's profiles: neither)."""
        e = getattr(self, "ecfg", None)
        return getattr(e, "decode_chain", None) is not None or bool(getattr(e, "prefill_defer_ple", False))

    def _can_defer_inputs(self) -> bool:
        """True when `self.run_regions` executes `Engine.run_regions` (so `self._deferred_inputs` is consumed cleanly)
        and `_decode_inputs` / `_decode_dynamic` are not overridden on this instance."""
        if "_decode_inputs" in self.__dict__ or "_decode_dynamic" in self.__dict__:
            return False
        return self._uses_engine_run_regions()

    def _chain_r0_reads_ple(self, key, n_rows: int) -> bool:
        """True when Region 0 of `key` reads `ple_emb` (so submitting HostPlane PLE has zero overlap)."""
        g = self.granularity_of(key, n_rows)
        if "regions" in self.__dict__:
            regs = self.regions(key, g)
        else:
            rc = self.__dict__.get("_region_cache")
            regs = rc.get((g, key)) if rc is not None else None
            if regs is None:
                regs = self.regions(key, g)
        if not regs:
            return False
        r0 = regs[0]
        cached = self.__dict__.get("_r0_ple_cache")
        if cached is not None and cached[0] is r0:
            return cached[1]
        has = "ple_emb" in r0.inputs
        self._r0_ple_cache = (r0, has)
        return has

    def _out_reuse_enter(self, key, B: int, C: int, L: int, slot: int):
        """Return an `rt.out_reuse_scope` for `(g, B, C, L)`, clearing banks on granularity change and capping at
        `OUT_REUSE_MAX_TAGS` LRU entries."""
        g = self.granularity_of(key, B * L)
        banks = self.__dict__.get("_out_reuse_banks")
        if banks is None:
            banks = self._out_reuse_banks = OrderedDict()
        if self.__dict__.get("_out_reuse_last_g") != g:
            banks.clear()
            self._out_reuse_last_g = g
        tag = (g, B, C, L)
        if tag in banks:
            banks.move_to_end(tag)
        else:
            while len(banks) >= OUT_REUSE_MAX_TAGS:
                banks.popitem(last=False)
            banks[tag] = {}
        return rt.out_reuse_scope(banks, tag, slot)

    def _chain_launch(self, batches, rows, B: int, C: int, samp, accept, static=None, deferred_static=None) -> dict:
        """Build the chain's inputs and launch its regions (no wait). static: the step's token-independent inputs
        prepared ahead (decode_prepare: block tables, slots, g1_slots/g1_cwr, MoE row masks), else built here.
        deferred_static (with static): [(input names, builder)] of static inputs built right before their first
        reader region (plan 118's launch-time patch: the own group's block tables and slots after a dead own row);
        built at once where inputs are not deferred.
        With Engine.run_regions (`_can_defer_inputs`; else every input is built up front):
        - Reuses 2-slot ping-pong device buffers for small transient step inputs (H2D_REUSE_MAX_BYTES).
        - Unless FLASHNEXT_DEBUG_DUMP, wraps the chain `run_regions` in a 2-slot ping-pong output buffer bank
          (`rt.out_reuse_scope`) synced with the H2D reuse parity. The banks act on Engine.run_regions' compiled
          regions; on the eager path, too, they apply only where Engine.run_regions runs the chain (a replaced
          run_regions, such as the tests' host oracles, launches none).
        - Issues `ids` + `g1_crd`/`g1_sel` H2Ds immediately, then submits lightweight `ple_spec` to the background
          HostPlane worker right before Region 0, so `ctx_arr` build + `ple_host._embed` run off the pre-R0 main
          thread (synchronously before Region 1 when Region 0 reads `ple_emb`).
        - Materializes `(ple_rows, ple_emb)` right before Region 1 (`[L1]`), `positions` (+ uncached `block_tables`)
          right before Region 2 (`[L2..L3 front]`), and `(samp, drafts, ndrafts, acc_force)` before `lm_head`."""
        k = self.ecfg.mtp_k
        L = k + 1
        mine = batches[self.own]
        chain_key = (prog.CHAIN_PHASE, L)
        use_out_reuse = not _DEBUG_DUMP and self._uses_engine_run_regions()
        if self._can_defer_inputs():
            banks = self.__dict__.get("_h2d_reuse_banks")
            if banks is None:
                banks = self._h2d_reuse_banks = ({}, {})
            out_slot = self.__dict__.get("_h2d_reuse_parity", 0)
            self._h2d_reuse_parity = out_slot ^ 1
            self._h2d_reuse_ctx = (banks[out_slot], {})
            self._h2d_reuse_max = H2D_REUSE_MAX_BYTES
            ple_job = None
            ple_t0 = 0.0
            try:
                ids_arr = np.full(B * L, self.ecfg.pad_token, dtype=np.int32)
                off = 0
                for _, toks in rows:
                    nt = len(toks)
                    ids_arr[off:off + nt] = toks
                    off += nt
                inp = {"ids": self._h2d(torch.from_numpy(ids_arr))}
                if decode_pd.uses_g1(self.ecfg):
                    g1_sl = [(r.slots or [r.slot])[0] for r, _ in rows]
                    g1_ac = [r.g1_acc for r, _ in rows]
                    if static is not None and "g1_slots" in static and "g1_cwr" in static:
                        g1 = decode_pd.g1_dynamic(g1_sl, g1_ac, B, L, self.ecfg.num_slots)
                    else:
                        g1 = decode_pd.g1_inputs(g1_sl, g1_ac, B, L, self.ecfg.num_slots)
                    for gk, gv in g1.items():
                        inp[gk] = self._h2d(gv)
                ple_spec = None
                ple_on = (self.ple_host is not None and hasattr(self.ple_host, "_embed")
                          and "_ple_inputs" not in self.__dict__ and not self._chain_r0_reads_ple(chain_key, B * L))
                native = self._ple_native_emb() if ple_on else None  # plan 141's native embed
                dtm = self.__dict__.get("dec_tm")  # plan 141's bench timers (perf_counter s), None when serving
                if ple_on:
                    nk = self.cfg.ngram_size - 1
                    eos = self.cfg.eos_token_id
                    ple_spec = [(r.ngram_ctx, toks) for r, toks in rows]
                    if native is not None:
                        pass  # _build_ple embeds the rows itself, right before Region 1 (FLASHNEXT_DECODE_PLE_NATIVE=1)
                    else:
                        ple_t0 = time.perf_counter()
                        ple_job = self._ensure_ple_plane().submit(
                            _ple_embed_rows if dtm is None else _ple_embed_rows_timed, self.ple_host, ids_arr,
                            ple_spec, B, L, nk, eos, name="ple_dec",
                        )
                deferred = []
                if static is not None:
                    inp.update(static)
                    extra = list(deferred_static or ())
                    if "slots" not in static and not any("slots" in ks for ks, _ in extra):
                        deferred.append((_DEFER_SLOTS,
                                         lambda: self._decode_slots([r for r, _ in rows], B, L)))
                    deferred.extend(extra)
                else:
                    inp["moe_live"] = self._moe_live([len(b) * L for b in batches], B * L, "decode")
                    slots_built = [False]

                    def _build_slots():
                        slots_built[0] = True
                        return self._decode_slots([r for r, _ in rows], B, L)

                    deferred.append((_DEFER_SLOTS, _build_slots))

                    def _build_static_kv():
                        if "_decode_static" in self.__dict__:
                            st = self._decode_static([r for r, _ in rows], B, L, C)
                            skip = set(inp) | ({"slots", "out_slots"} if slots_built[0] else set())
                            return {sk: sv for sk, sv in st.items() if sk not in skip}
                        return self._decode_static_kv([r for r, _ in rows], B, L, C)

                    deferred.append((_DEFER_STATIC_KV, _build_static_kv))
                    deferred.append((_DEFER_CHAIN_MOE_LIVE,
                                     lambda: {"chain.moe_live": self._moe_live([len(b) for b in batches], B,
                                                                               "mtp_decode")}))

                def _build_ple():
                    nonlocal ple_job
                    out = {}
                    if getattr(self.ecfg, "ple_window", False) and getattr(self.cfg, "ple_layer_ids", ()):
                        Ls = self.cfg.ple_conv_state_len
                        pr = decode_pd.ple_window_rows([r.slot for r, _ in rows], [r.g1_acc for r, _ in rows],
                                                       B, Ls, Ls + L)
                        out["ple_rows"] = self._h2d(pr)
                    if ple_job is not None:
                        tw = time.perf_counter()
                        emb = self._ple_plane.result(ple_job)
                        ple_job = None
                        b = getattr(self, "_build", None)
                        if b is not None:
                            b["ple"] += time.perf_counter() - ple_t0
                        if dtm is not None:  # the worker's job (start / end) and the main thread's blocked time
                            emb, tj0, tj1 = emb
                            th = time.perf_counter()
                            dtm.update(ple_submit=ple_t0, ple_job0=tj0, ple_job1=tj1, ple_wait0=tw, ple_wait1=th)
                        out["ple_emb"] = self._h2d(emb)
                        if dtm is not None:
                            dtm["ple_h2d1"] = time.perf_counter()
                    elif native is not None:  # plan 141: inline native embed, bitwise _ple_embed_rows
                        tn = time.perf_counter()
                        emb = native.embed(ids_arr, _ple_build_ctx_arr(ple_spec, B, L, nk, eos))
                        th = time.perf_counter()
                        out["ple_emb"] = self._h2d(emb)
                        if dtm is not None:
                            dtm.update(ple_native0=tn, ple_native1=th, ple_h2d1=time.perf_counter())
                    else:
                        nk_l = self.cfg.ngram_size - 1
                        eos_l = self.cfg.eos_token_id
                        spec_l = ple_spec if ple_spec is not None else [(r.ngram_ctx, toks) for r, toks in rows]
                        out.update(self._ple_inputs(ids_arr.astype(np.int64).reshape(-1, 1),
                                                    _ple_build_ctx_arr(spec_l, B, L, nk_l, eos_l)))
                    return out

                def _build_positions():
                    pos_arr = np.zeros(B * L, dtype=np.int64)
                    poff = 0
                    for r, toks in rows:
                        sl = r.seq_len
                        nt = len(toks)
                        for j in range(nt):
                            pos_arr[poff + j] = sl + j
                        poff += nt
                    return {"positions": self._h2d(torch.from_numpy(pos_arr))}

                def _build_head_chain():
                    out = self._chain_inputs(mine, B, None if accept is None else accept[self.own])
                    if self.ecfg.sample_k:
                        out["samp"] = self._build_samp(samp, B, L)
                    return out

                deferred.append((_DEFER_PLE, _build_ple))
                deferred.append((_DEFER_POS, _build_positions))
                deferred.append((_DEFER_HEAD, _build_head_chain))
                self._deferred_inputs = deferred
                if use_out_reuse:
                    with self._out_reuse_enter(chain_key, B, C, L, out_slot):
                        env = self.run_regions(chain_key, inp)
                else:
                    env = self.run_regions(chain_key, inp)
            finally:
                self._deferred_inputs = None
                self._h2d_reuse_ctx = None
                if ple_job is not None:
                    try:
                        self._ple_plane.result(ple_job)
                    except Exception:  # noqa: BLE001 - do not mask primary run_regions exception
                        pass
            return dict(env=env, batches=batches, B=B, C=C, L=L, accept=accept, fwd=getattr(self, "_fwd", None))
        if static is None:
            inp = self._decode_inputs(rows, B, L, C, samp=samp) | self._chain_masks(batches, B, L)
        else:
            for _, fn in deferred_static or ():
                static = static | fn()
            inp = self._decode_dynamic(rows, B, L, C, samp=samp, have=static) | static
        inp |= self._chain_inputs(mine, B, None if accept is None else accept[self.own])
        if use_out_reuse:
            out_slot = self.__dict__.get("_out_reuse_parity", 0)
            self._out_reuse_parity = out_slot ^ 1
            with self._out_reuse_enter(chain_key, B, C, L, out_slot):
                env = self.run_regions(chain_key, inp)
        else:
            env = self.run_regions(chain_key, inp)
        return dict(env=env, batches=batches, B=B, C=C, L=L, accept=accept, fwd=getattr(self, "_fwd", None))

    def _chain_masks(self, batches, B: int, L: int) -> dict:
        """The chain's MoE row masks: the verify's (and MTP pass 1's) B x L rows, passes 2..k's B rows."""
        return {"moe_live": self._moe_live([len(b) * L for b in batches], B * L, "decode"),
                "chain.moe_live": self._moe_live([len(b) for b in batches], B, "mtp_decode")}

    def _chain_complete(self, h: dict, own_first: bool = False):
        """Read the chain's one output and commit: per group, per request the emitted tokens (`_chain_commit`).
        own_first: the lookahead read-back (decode_lookahead.complete), which may defer the other groups' commits
        under plan 141's own-first; the synchronous step (`_chain_step`) commits every group here."""
        B, C, L = h["B"], h["C"], h["L"]
        if h["fwd"] is not None:  # this forward's record (another forward may have launched since: lookahead)
            self._fwd = h["fwd"]
        self.commit_rest()
        dtm = self.__dict__.get("dec_tm")
        t_rb = time.perf_counter() if dtm is not None else 0.0
        res = self._finish(h["env"], "chain.out", B=B, rows=B * L, C=C).reshape(self.world, -1)
        if dtm is not None:
            dtm.update(rb0=t_rb, rb1=time.perf_counter())
        return self._chain_commit(h, res, own_first)

    def _chain_commit(self, h: dict, res, own_first: bool = False):
        """`_chain_complete`'s commits of its read `res` ([world, chain.out row]; group g's row on rank g * tp).

        Plan 141 own-first (Engine._own_first: ple_native.set_own_first, served under FLASHNEXT_DECODE_OWN_FIRST=1;
        own_first: the lookahead read-back only): the own group commits here; every other group whose requests all
        take the fast commit (no allocator call) only advances its requests' seq_len now (all the next launch reads
        of another group: _decode_begin's spans and context bucket) and gets its emitted ids handed out (computed
        from the read: the next launch drops the rows they finish); the rest of its commits (tokens, n-gram
        contexts, slots, next token, drafts, the acceptance check, counters) runs in `commit_rest` once the next
        step's regions are queued (decode_lookahead.launch), or before the next prepare / read-back / the step's
        finishes (pd_decode_lookahead.finish_step). A step with any request off the fast path commits every group
        here, in group order."""
        k = self.ecfg.mtp_k
        batches, B, L, accept = h["batches"], h["B"], h["L"], h["accept"]
        dtm = self.__dict__.get("dec_tm")
        tp = self.ecfg.tp
        is_float = res.is_floating_point()
        rows_v = res[:len(batches) * tp:tp].tolist()
        tot = [0, 0, 0]  # drafted, accepted, verify rows
        out = [None] * len(batches)
        own = self.own
        on = own_first and bool(self.__dict__.get("_own_first"))
        defer = on and self._own_first_ok(batches)
        pend = []
        for g in ((own,) + tuple(x for x in range(len(batches)) if x != own) if defer else range(len(batches))):
            reqs = batches[g]
            if not reqs:
                out[g] = []
                continue
            acc_g = None if accept is None else accept[g]
            if defer and g != own:
                v = rows_v[g]
                BL = B * L
                og = []
                for b, r in enumerate(reqs):  # `_commit_group`'s ids and seq_len, nothing else
                    a = int(v[BL + b]) if is_float else v[BL + b]
                    r.seq_len += 1 + a
                    ya = v[b * L + a]
                    og.append([ya] if a == 0 else [r.drafts[0], ya] if a == 1 else list(r.drafts[:a]) + [ya])
                out[g] = og
                pend.append((g, reqs, v, acc_g, og))
                continue
            out[g] = self._commit_group(g, reqs, rows_v[g], acc_g, B, L, k, is_float, tot, False)
        self.stats["drafted"] += tot[0]
        self.stats["accepted"] += tot[1]
        self.stats["verify_rows"] += tot[2]
        if pend:
            self._own_first_rest = (pend, B, L, k, is_float)
        if on:
            ofs = self.__dict__.get("own_first_stats")
            if ofs is not None:
                ofs["deferred" if pend else "in_order"] += 1
        if dtm is not None:
            dtm["commit1"] = time.perf_counter()
        return out

    def _own_first_ok(self, batches) -> bool:
        """Plan 141 own-first: every request of every group takes _chain_complete's fast commit (its own group's
        allocator, Alloc.advance unpatched: no allocator call), so the commits' order across groups cannot matter."""
        allocs = self.state.allocs
        for g, reqs in enumerate(batches):
            a = allocs[g]
            if reqs and not (type(a).advance is Alloc.advance and "advance" not in a.__dict__):
                return False
            for r in reqs:
                if r.group != g:
                    return False
        return True

    def commit_rest(self) -> None:
        """Plan 141 own-first: the other groups' deferred commits (`_chain_commit`), in group order, each checked
        against the ids its read-back handed out (and the device's acceptance against the host rule: a mismatch
        raises); a no-op without one pending."""
        rest = self.__dict__.pop("_own_first_rest", None)
        if rest is None:
            return
        pend, B, L, k, is_float = rest
        dtm = self.__dict__.get("dec_tm")
        t0 = time.perf_counter() if dtm is not None else 0.0
        tot = [0, 0, 0]
        for g, reqs, v, acc_g, ids in pend:
            og = self._commit_group(g, reqs, v, acc_g, B, L, k, is_float, tot, True)
            if og != ids:  # the read-back handed out `ids`: the commit must agree (it cannot, short of a bug)
                raise RuntimeError(f"plan 141 own-first: group {g}'s committed ids {og} differ from the ids its "
                                   f"read-back handed out {ids}")
        self.stats["drafted"] += tot[0]
        self.stats["accepted"] += tot[1]
        self.stats["verify_rows"] += tot[2]
        if dtm is not None:
            dtm.update(rest0=t0, rest1=time.perf_counter())

    def _commit_group(self, g: int, reqs, v, acc_g, B: int, L: int, k: int, is_float: bool, tot: list,
                      advanced: bool) -> list:
        """One group's commits of a chain step (v: its chain.out row as a list): per request the emitted ids, its
        tokens, n-gram context, slot, next token and drafts; the device's acceptance checked against the host rule
        (a mismatch raises). advanced: seq_len was already advanced (plan 141 own-first)."""
        BL = B * L
        BLB = BL + B
        B2 = B * 2
        allocs = self.state.allocs
        k_ng = self.cfg.ngram_size - 1
        tot_drafted = 0
        tot_accepted = 0
        tot_verify = 0
        ag_def = allocs[g]
        fast_adv = type(ag_def).advance is Alloc.advance and "advance" not in ag_def.__dict__
        og = []
        for b, r in enumerate(reqs):
            off = b * L
            a = int(v[BL + b]) if is_float else v[BL + b]
            dr = r.drafts
            ndr = len(dr)
            f = None if acc_g is None else acc_g[b]
            if f is not None:
                fi = int(f)
                want = 0 if fi <= 0 else (ndr if fi >= ndr else fi)
            else:
                want = 0
                while want < ndr and dr[want] == v[off + want]:
                    want += 1
            if a != want:
                raise RuntimeError(
                    f"decode chain: device acceptance {a} != host rule {want} (group {g} request "
                    f"{r.rid}: drafts {dr}, verify ids {v[off:off + L]}, forced {f})")
            ya = v[off + a]
            if a == 0:
                og.append([ya])
            elif a == 1:
                og.append([dr[0], ya])
            else:
                og.append(list(dr[:a]) + [ya])
            tot_drafted += ndr
            tot_accepted += a
            tot_verify += 1
            if type(r) is Request:
                r.n_drafted += ndr
                r.n_accepted += a
            else:
                r.n_drafted = getattr(r, "n_drafted", 0) + ndr
                r.n_accepted = getattr(r, "n_accepted", 0) + a
            nt = r.next_tok
            if fast_adv and r.group == g:
                if not advanced:
                    r.seq_len += 1 + a
                rtoks = r.tokens
                if a == 0:
                    rtoks.append(nt)
                    if k_ng == 2:
                        ng = r.ngram_ctx
                        if len(ng) >= 2:
                            r.ngram_ctx = [ng[-1], nt]
                        else:
                            r.ngram_ctx = (ng + [nt])[-2:]
                    elif k_ng > 0:
                        r.ngram_ctx = (r.ngram_ctx + [nt])[-k_ng:]
                    else:
                        r.ngram_ctx = r.ngram_ctx + [nt]
                elif a == 1:
                    d0 = dr[0]
                    rtoks.append(nt)
                    rtoks.append(d0)
                    if k_ng == 2:
                        r.ngram_ctx = [nt, d0]
                    elif k_ng > 0:
                        r.ngram_ctx = (r.ngram_ctx + [nt, d0])[-k_ng:]
                    else:
                        r.ngram_ctx = r.ngram_ctx + [nt, d0]
                else:
                    da = list(dr[:a])
                    rtoks.append(nt)
                    rtoks.extend(da)
                    if k_ng == 2:
                        r.ngram_ctx = [da[-2], da[-1]]
                    elif k_ng > 0:
                        if 1 + a >= k_ng:
                            r.ngram_ctx = ([nt] + da)[-k_ng:]
                        else:
                            r.ngram_ctx = (r.ngram_ctx + [nt] + da)[-k_ng:]
                    else:
                        r.ngram_ctx = r.ngram_ctx + [nt] + da
            else:
                allocs[r.group].advance(r, [nt] + list(dr[:a]))
            if len(r.slots) > 1:
                r.slot = r.slots[a]
            r.g1_acc = a + 1
            r.next_tok = ya
            if is_float:
                r.drafts = [int(v[BLB + i * B + b]) for i in range(k)]
            elif k == 3:
                r.drafts = [v[BLB + b], v[BLB + B + b], v[BLB + B2 + b]]
            elif k == 2:
                r.drafts = [v[BLB + b], v[BLB + B + b]]
            elif k == 1:
                r.drafts = [v[BLB + b]]
            else:
                r.drafts = [v[BLB + i * B + b] for i in range(k)]
        tot[0] += tot_drafted
        tot[1] += tot_accepted
        tot[2] += tot_verify
        return og

    # ------------------------------------------------------------------ lookahead halves (plan 68: decode chain)
    def decode_prepare(self, batches, B: int | None = None, C: int | None = None, pending=None) -> dict:
        """A composed chain step's token-independent inputs, built while the previous step runs
        (decode_lookahead.prepare)."""
        return decode_lookahead.prepare(self, batches, B=B, C=C, pending=pending)

    def decode_launch(self, batches, sampling=None, accept=None, prep=None, B: int | None = None,
                      C: int | None = None) -> dict:
        """Launch a chain step of the live rows after the previous step's read-back (decode_lookahead.launch)."""
        return decode_lookahead.launch(self, batches, sampling=sampling, accept=accept, prep=prep, B=B, C=C)

    def decode_complete(self, h: dict):
        """The launched chain step's one read-back and commits (decode_step's result)."""
        return decode_lookahead.complete(self, h)

    def lookahead_self_test(self, log=None, **kw) -> dict:
        """Start-up check of the lookahead order (decode_lookahead.self_test); raises on a mismatch."""
        return decode_lookahead.self_test(self, log=log or self.log, **kw)

    def lm_head_world_rows(self) -> tuple:
        """Plan 151: the per-group row counts N of the heads the world form serves (EngineConfig.lm_head_world "mtp":
        the MTP draft heads): per decode bucket B the MTP heads' B (the chain's passes, the host step's passes 2..k)
        and B x (k + 1) (the host step's pass 1)."""
        e = self.ecfg
        return tuple(sorted({n for b in e.decode_buckets for n in (b, b * (e.mtp_k + 1))}))

    def lm_head_world_self_test(self, impl: str | None = None, log=None) -> dict:
        """Plan 151's start-up check (`lm_head.world_self_test`): the world head with the kernel variant of head impl
        `impl` (default: the engine's lm_head_argmax impl, `head.world_variant`) bit for bit today's TP head of that
        impl at every `lm_head_world_rows`, on the real slices and on planted exact ties; every rank at once (it holds
        the collectives); raises on any mismatch."""
        from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head as lm_head_ops

        return lm_head_ops.world_self_test(
            self.weights["head"], world=self.world, tp=self.ecfg.tp, rank=self.rank,
            group_rows=self.lm_head_world_rows(), ag_world=lambda x: prog._all_gather(x, "world"),
            compile_fn=rt.compile, device=self.dev,
            impl=self.ecfg.impls["lm_head_argmax"] if impl is None else impl, log=log if log is not None else self.log)

    def decode_test_rows(self) -> int:
        """Rows of the sharded decode kernels' start-up checks: the MTP verify's front rows, max bucket x (k + 1)
        (PD_DECODE_8C: 8 x 3 = 24), at least 16 (the self-test's special rows), at most one launch."""
        e = self.ecfg
        return min(qsa_sh.DECODE_KERNEL_ROWS, max(16, max(e.decode_buckets) * (e.mtp_k + 1)))

    def row_select_rows(self) -> tuple:
        """Plan 165: the per-group row counts N at which the decode MoE world row gather takes the rank's quarter
        (EngineConfig.row_select): per decode bucket B the verify / MTP pass-1 step's B x (k + 1) and the MTP passes'
        B (the compacted pass 1, passes 2..k), padded as the gather pads them (moe_pad_rows), the sliced ones."""
        e, lay = self.ecfg, self.lay
        rows = {lay.slice_rows(b * n) for b in e.decode_buckets for n in (e.mtp_k + 1, 1)}
        return tuple(sorted(n for n in rows if lay.sliced(n)))

    def decode_pool_check(self, log=print, attn_fn=None) -> dict | None:
        """EngineConfig.decode_pool_check: every block of every QSA layer's k / v pools (MTP's included) read once by
        the served decode attention kernel against a host reference (`qsa_sharded.decode_pool_check`: raises
        RuntimeError naming the bad blocks per layer); the pools are left zero. Run at ready, after warm-up and before
        serving: it overwrites the pools, so no request may be live. None when off or without the sharded kernels."""
        e = self.ecfg
        if not (getattr(e, "decode_pool_check", False) and e.sharded_decode_kernels):
            return None
        held = [(g, c) for g, a in enumerate(self.state.allocs) for c in a.free_counts()
                if c != e.num_blocks - a.first_block]
        if held:  # a live request's (or a cached prefix's) KV would be overwritten
            raise RuntimeError(f"decode pool check with KV blocks held (group, free blocks): {held[:4]}")
        pools = {k: p for k, p in self.state.pools.items() if k.startswith("qsa_cache.")}
        self.pool_check = qsa_sh.decode_pool_check(self.dev, pools, e.max_pos // (e.kv_shards * qsa_ops.RATIO),
                                                   rows=self.decode_test_rows(), compile_fn=rt.compile, log=log,
                                                   attn_fn=attn_fn, attn_impl=e.impls.get("qsa_decode_attn", "torch"))
        return self.pool_check

    # ------------------------------------------------------------------ warm-up (compile every region once)
    def warmup(self, shapes, log=None, compile_only: bool = False):
        """shapes: list of (phase, n, C[, L]) with phase "prefill" (n = T) or "decode" (n = B). Runs idle-group
        steps (all rows padded, nothing written), which compiles every region of the step (and its MTP regions).
        compile_only: trace + compile in parallel without executing (native_precompile; flaky in big processes,
        failures are logged and the shape compiles on its first real call instead)."""
        import contextlib

        from .launch import precompile_scope

        log = log or self.log
        wait = (lambda t: None) if compile_only else rt.wait
        for sh in shapes:
            phase, n, C = sh[:3]
            L = sh[3] if len(sh) > 3 else (self.ecfg.mtp_k + 1)
            t0 = time.time()
            try:
                with contextlib.ExitStack() as stack:
                    if compile_only:
                        stack.enter_context(precompile_scope())
                        if getattr(self.ecfg, "direct_aot", False):
                            stack.enter_context(prog.direct_aot_bypass())
                    if phase == "prefill" and self.window:  # varlen window step: every window a pad window
                        pads = [None] * (n // self.window)
                        tin = self._window_inputs(pads, n, C)
                        env = self.run_regions(self.prefill_key(C), tin)
                        wait(env["next_ids"])
                        if self.ecfg.pd_mtp:  # and its MTP window step (plan 81: and its front-only key)
                            mkeys = [self.mtp_prefill_key(C)] + [prog.MTP_FRONT_KEY] * self.mtp_front_only
                            for mk in mkeys:
                                menv = self.run_regions(mk, self._mtp_window_inputs(pads, tin, None)
                                                        | {"next_ids": env["next_ids"], "mtp.hsrc": env[self.hidden]})
                                wait(menv["mtp.next_ids"])
                    elif phase == "prefill":
                        env = self.run_regions(self.prefill_key(C), self._prefill_inputs(None, n, C))
                        wait(env["next_ids"])
                        if self.ecfg.mtp:
                            menv = self.run_regions(self.mtp_prefill_key(C),
                                                    self._prefill_inputs(None, n, C, mtp_ids=[])
                                                    | {"mtp.hsrc": env[self.hidden]})
                            wait(menv["mtp.next_ids"])
                            src = menv[self.mtp_hidden]
                            for _ in range(self.ecfg.mtp_k - 1):  # first drafts d2..dk after a final chunk
                                R = self.ecfg.decode_buckets[0]
                                e2 = self.run_regions(("mtp_decode", 1), self._mtp_decode_inputs([], R, C, src))
                                wait(e2["mtp.next_ids"])
                                src = e2[self.mtp_hidden]
                    else:
                        # with a chain, its steps run only the chain: the host step's graphs are not warmed
                        chain_on = getattr(self.ecfg, "decode_chain", None) is not None and L > 1
                        if not chain_on:
                            env = self.run_regions(("decode", L), self._decode_inputs([], n, L, C))
                            wait(env["next_ids"])
                            if self.ecfg.mtp and L > 1:
                                mtp_in = (self._mtp_decode_inputs([], n * L, C, env[self.hidden], seq_L=L)
                                          if getattr(self, "comp_slot_on", False)
                                          else self._mtp_decode_inputs([], n * L, C, env[self.hidden]))
                                menv = self.run_regions(("mtp_decode", 1), mtp_in)
                                wait(menv["mtp.next_ids"])
                                if self.ecfg.mtp_k > 1:
                                    e2 = self.run_regions(("mtp_decode", 1),
                                                          self._mtp_decode_inputs([], n, C, menv[self.mtp_hidden]))
                                    wait(e2["mtp.next_ids"])
                                    e3 = self.run_regions(("mtp_decode", 1),
                                                          self._mtp_decode_inputs([], n, C, e2[self.mtp_hidden]))
                                    wait(e3["mtp.next_ids"])
                        if chain_on:  # the chain, idle rows
                            ce = self.run_regions((prog.CHAIN_PHASE, L), self._decode_inputs([], n, L, C) |
                                                  self._chain_inputs([], n) |
                                                  {"chain.moe_live": self._moe_live([True] * self.n_groups, n,
                                                                                    "mtp_decode")})
                            wait(ce["chain.out"])
                msg = "ok"
            except RuntimeError as e:
                msg = f"FAILED ({str(e)[:120]})"
            log(f"[rank {self.rank}] warm{'(compile-only)' if compile_only else ''} {phase} n={n} C={C} L={L} "
                f"{msg} ({time.time() - t0:.0f}s)")
        self.forwards.clear()

    # ------------------------------------------------------------------ slice API (single group, no MTP)
    def prefill(self, r, tokens: list[int], chunk: int | None = None, trace: bool = False):
        chunk = chunk or max(self.ecfg.prefill_buckets)
        out, traces = None, []
        for s in range(0, len(tokens), chunk):
            part = tokens[s : s + chunk]
            fol = tokens[s + chunk] if s + chunk < len(tokens) else None
            res = self.prefill_step([(r, part)], follow=[fol], trace=trace)
            if trace:
                traces.append(res[2])
            out = res[0]
        return (out, traces) if trace else out

    def decode(self, reqs, tokens, trace: bool = False):
        for r, t in zip(reqs, tokens):
            r.next_tok = t
        res = self.decode_step([list(reqs)], trace=trace)
        out = [o[0] for o in (res[0] if trace else res)[0]]
        return (out, res[1]) if trace else out

    def synthetic_inputs(self, phase: str, n: int, C: int, n_real: int | None = None, start: int | None = None):
        """Calibration inputs for a step of bucket n (T or B) at context bucket C, without touching request state
        (single group). prefill: one chunk at `start` (default C - n) over borrowed free blocks; decode: n_real
        requests at position C-1 sharing one block table."""
        n_real = n if n_real is None else n_real
        free = self.state.free_blocks
        maxb = C // 32
        if len(free) < maxb:
            raise ValueError(f"need {maxb} free blocks, have {len(free)}")
        fake = Request(-1, 0, ngram_ctx=[self.cfg.eos_token_id] * (self.cfg.ngram_size - 1), slots=[0])
        fake.group = self.own
        fake.blocks = list(free[:maxb])  # borrowed, not removed from the free list
        if phase == "prefill":
            fake.seq_len = C - n if start is None else start
            return self._prefill_inputs((fake, [1] * n_real), n, C)
        fake.seq_len = C - 1
        return self._decode_inputs([(fake, [1])] * n_real, n, 1, C)

    def precompile(self, shapes, log=None):
        """Compile-only (native_precompile) of slice step shapes; flaky (posix_spawn), prefer warmup()."""
        import contextlib

        from .launch import precompile_scope

        for phase, n, C in shapes:
            try:
                with precompile_scope(), (prog.direct_aot_bypass() if getattr(self.ecfg, "direct_aot", False)
                                          else contextlib.nullcontext()):
                    self.run_regions(phase, self.synthetic_inputs(phase, n, C))
            except RuntimeError as e:
                (log or self.log)(f"[rank {self.rank}] precompile FAILED ({str(e)[:80]})")

    def _trace(self, env, rows, n_rows: int, phase: str, layers: bool = True) -> dict:
        """Per-layer HC streams (first n_rows rows; layers False: none) and this rank's local logits at `rows`. Under
        sequence parallelism (`prog.seq_parallel` in this phase) the token-sharded streams are gathered over the TP
        group (gloo, CPU) first."""
        import torch.distributed as dist

        sp = prog.seq_parallel(self.ecfg, phase)

        def full(t):
            t = t.cpu()
            if sp and t.shape[0] * self.ecfg.tp == env["positions"].shape[0]:
                parts = [torch.empty_like(t) for _ in range(self.ecfg.tp)]
                dist.all_gather(parts, t.contiguous(), group=self._tpg)
                t = torch.cat(parts)
            return t

        tr = {}
        for i in self.ecfg.layers if layers else ():
            if f"L{i}.out" in env:
                tr[f"layers.{i}.out"] = full(env[f"L{i}.out"])[:n_rows].float()
        tr["embed"] = full(env["s.embed"])[:n_rows].float() if layers and "s.embed" in env else None
        last = full(env[self.last_layer]).to(torch.bfloat16).to(self.dev)
        lg = self._dbg(last, self.static_env["w.final_hc"], self.static_env["w.head"], rows,
                       self.cfg.rms_norm_eps, self.cfg.hc_count)
        tr["logits_local"] = lg.cpu()
        return tr


def _weight_bytes(W) -> int:
    n = 0

    def walk(x):
        nonlocal n
        if isinstance(x, torch.Tensor):
            n += x.numel() * x.element_size()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    walk({k: v for k, v in W.items() if k != "cfg"})
    return n
