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

import logging
import time

import numpy as np
import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hc_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

from . import decode_pd
from . import pd_export
from . import program as prog
from .config import EngineConfig, pick_bucket
from .host_kv import HOST_KV_KINDS, HostKV
from .ple_host import HostNgramTable
from .state import BLOCK, Request, StateManager, bank_to_slot, copy_slot, slot_to_bank
from .weights import load_rank_weights

I64, I32 = torch.int64, torch.int32
# per-copy host tier lines (spill / restore): debug level, off unless logging is configured for it
_host_log = logging.getLogger(__name__)
_SYNC_INPUTS = __import__("os").environ.get("FLASHNEXT_SYNC_INPUTS", "0") == "1"
_SYNC_RESET = __import__("os").environ.get("FLASHNEXT_SYNC_RESET", "1") == "1"
_DEBUG_DUMP = __import__("os").environ.get("FLASHNEXT_DEBUG_DUMP", "")


def _reset_slot(pools: dict, slot):
    for p in pools.values():
        p[slot] = torch.zeros_like(p[slot])
    return slot + 0


def _debug_logits(streams, w_final, w_head, rows, eps: float = 1e-6, hc: int = 4):
    fn = hc_ops.hc_mix_nki if "nki_wd" in w_final else hc_ops.hc_mix_torch
    x, _ = hc_ops.call_mix(fn, streams, w_final, eps, hc)
    return head_ops.lm_head_torch(x.index_select(0, rows), w_head["lm_head"]).contiguous()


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


class Engine:
    def __init__(self, ecfg: EngineConfig, rank: int, world: int, device=None, group=None, log=print):
        assert world == ecfg.world, (world, ecfg.world)
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.dev = device or rt.device(0)
        tpg, wg = make_groups(world, ecfg.tp, rank)
        self.kv_shards = ecfg.kv_shards
        if ecfg.kv_shards > 1:  # process-global shard count of the sharded QSA ops (4 at tp 8, 2 at tp 4)
            qsa_sh.configure(ecfg.kv_shards, sink=ecfg.kv_sink)
        self.window = ecfg.prefill_window if ecfg.prefill_varlen == "window" else 0
        self.kv_shard = (rank % ecfg.tp) % self.kv_shards
        kvg = make_kv_groups(world, self.kv_shards, rank) if self.kv_shards > 1 else None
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
        self.fused_moe_self_test = None
        if decode_pd.uses_fused(ecfg):  # PD_DECODE_8C: plan 50's fused decode MoE kernel, device self-test
            # at every world-gathered row count it runs: the verify / MTP pass-1 step (max bucket x (k + 1) rows per
            # group), MTP pass 2 (max bucket rows per group) and a full 256-row slice (the bench's prefill chunks)
            G = self.n_groups
            fr = sorted({max(ecfg.decode_buckets) * (ecfg.mtp_k + 1) * G, max(ecfg.decode_buckets) * G,
                         decode_pd.FUSED_T})
            self.fused_moe_self_test = decode_pd.fused_self_test(
                W["layers"][next(iter(W["layers"]))]["moe"], self.dev, rows=tuple(fr), groups=G,
                log=lambda m: log(f"[rank {rank}] {m}"))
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
        if ecfg.impls.get("hc_mix") == "nki_fused":  # new kernels: device self-test before serving
            # at this engine's smallest and largest decode steps and its largest prefill chunk (HC is replicated:
            # every rank mixes every row)
            hc_ops.nki_self_test(self.dev, self.cfg.hidden_size, log=log, rows=tuple(sorted({
                min(ecfg.decode_buckets), max(ecfg.decode_buckets) * (ecfg.mtp_k + 1), max(ecfg.prefill_buckets)})))
        self.state = StateManager(ecfg, self.cfg, W, self.dev, self.n_groups, self.own)
        if ecfg.impls.get("gdn_decode") == "nki_fused2":  # new kernel: device self-test before serving
            # at the largest decode step this engine runs (its largest bucket x 1 + MTP draft tokens) and its own
            # conv-pool dtype
            gl = next(lw["gdn"] for lw in W["layers"].values() if "gdn" in lw)
            conv = next(p for k, p in self.state.pools.items() if k.startswith("gdn_conv."))
            gdn_ops.fused2_self_test(gl, gdn_ops.gdn_dims(self.cfg, ecfg.tp), self.dev, B=max(ecfg.decode_buckets),
                                     L=ecfg.mtp_k + 1, conv_dtype=conv.dtype, log=log)
        if ecfg.impls.get("gdn_prefill") == "nki_wy":  # plan 40's fused prefill kernel: self-test at the step shape
            gl = next(lw["gdn"] for lw in W["layers"].values() if "gdn" in lw)
            conv = next(p for k, p in self.state.pools.items() if k.startswith("gdn_conv."))
            Tp = max(ecfg.prefill_buckets)
            gdn_ops.prefill_wy_window_self_test(gl, gdn_ops.gdn_dims(self.cfg, ecfg.tp), self.dev, T=Tp,
                                                Tw=self.window or Tp, conv_dtype=conv.dtype, log=log)
        self.qsa_decode_self_test = None
        if ecfg.sharded_decode_kernels:  # new kernels: device self-test at the largest decode shape before serving
            # on one QSA layer's own (still empty) pools: the engine's pool shape and no test pools left allocated
            # (compiled regions keep their inputs alive); rows >= 9 for the self-test's special rows
            pools = next(p for k, p in self.state.pools.items() if k.startswith("qsa_cache."))
            # MTP verify: the front's rows are max bucket x (k + 1) (PD_DECODE_8C: 8 x 3 = 24)
            rows = min(qsa_sh.DECODE_KERNEL_ROWS, max(16, max(ecfg.decode_buckets) * (ecfg.mtp_k + 1)))
            self.qsa_decode_self_test = qsa_sh.decode_self_test(
                self.dev, ecfg.max_pos // (ecfg.kv_shards * qsa_ops.RATIO), rows=rows, compile_fn=rt.compile, log=log,
                cache=pools)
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
        if ecfg.kv_shards > 1:  # the rank's fp32 local gid table over the largest context (decode fronts slice it)
            n_local = ecfg.max_pos // (ecfg.kv_shards * qsa_ops.RATIO)
            env["qsa_gid"] = qsa_sh.gid_table(n_local, self.kv_shard).to(self.dev)
        self.static_env = env
        sparse = sorted(C // (ecfg.kv_shards * qsa_ops.RATIO) for C in ecfg.context_buckets if not qsa_sh.dense(C))
        if ecfg.kv_shards > 1 and ecfg.impls.get("qsa_select") in qsa_sh.SELECT_LOCAL and sparse:
            # sparse prefill fronts emit the group bias by an NKI kernel: startup self-test at every sparse bucket the
            # engine serves (raises on a mismatch with the torch formula)
            widths = sorted(set(sparse))
            front_rows = (self.window,) if self.window else None  # varlen windows: the front runs per window
            for nl_ in widths:
                qsa_sh.bias_self_test(self.dev, nl_, compile_fn=rt.compile, front_rows=front_rows,
                                      local=qsa_sh.pf_route(qsa_sh.SELECT_LOCAL[ecfg.impls["qsa_select"]], nl_))
            log(f"[rank {rank}] qsa prefill group-bias kernel self-test passed (groups {widths}, select "
                f"{ecfg.impls['qsa_select']})")
        if ecfg.kv_shards == 2 and sparse:  # new kernel (qsa_masked_attn_s2): self-test at the widest bucket
            qsa_sh.masked_self_test(self.dev, max(ecfg.context_buckets), T=self.window or max(ecfg.prefill_buckets),
                                    shard=self.kv_shard, compile_fn=rt.compile,
                                    log=lambda m: log(f"[rank {rank}] {m}"))
        union_c = [C for C in ecfg.context_buckets if qsa_sh.union_pd_ok(C)]
        if ecfg.kv_shards > 1 and ecfg.impls.get("qsa_prefill_attn") == "union_pd" and union_c:
            # plan 45's union back (sparse prefill back at C >= UNION_PD_MIN_C): startup self-test at the engine's
            # chunk rows and every union bucket it serves (raises on a mismatch)
            qsa_sh.union_pd_self_test(self.dev, self.window or max(ecfg.prefill_buckets), set(union_c),
                                      compile_fn=rt.compile, log=lambda m: log(f"[rank {rank}] {m}"))
        if ecfg.impls.get("qsa_select") == "nki_radix":
            # startup self-test of the radix select kernel at the widest decode shape (raises on a mismatch)
            qsa_ops.radix_self_test(self.dev, max(ecfg.context_buckets) // qsa_ops.RATIO, compile_fn=rt.compile)
            log(f"[rank {rank}] qsa nki_radix select self-test passed")
        self.last_layer = f"L{list(W['layers'])[-1]}.out"
        rsag = self.lay.split and ecfg.tp_collective == "reduce_scatter_all_gather"
        # MTP input: target final streams, every row; window mode (pd_mtp): each rank's own rows (its window)
        self.hidden = "hidden.full" if rsag and not self.window else self.last_layer
        self.mtp_hidden = None if self.window else "Lmtp.full" if rsag else "Lmtp.out"  # None: no draft step follows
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
            kv = [caches[k][kind] for k in sorted(caches) for kind in HOST_KV_KINDS]
            self.host = HostKV(kv, slot_pools, self._bank_pools, shard=self.kv_shard, shards=self.kv_shards,
                               budget_bytes=ecfg.host_kv_bytes, device=self.dev, compile_fn=rt.compile,
                               wait_fn=rt.wait, log=log)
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
        if key not in self._stages:
            phase, L = key
            if phase.startswith("mtp"):
                self._stages[key] = prog.build_mtp_stages(self.ecfg, self.cfg, self.weights, phase)
            else:
                self._stages[key] = prog.build_stages(self.ecfg, self.cfg, self.weights, phase, L)
        return self._stages[key]

    def final_outputs(self, key):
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
            self._region_cache[ck] = [prog.compile_region(r, templates=tmpl) for r in regs]
            self._release[ck] = prog.release_schedule(regs, fo)
        return self._region_cache[ck]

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

    def run_regions(self, key, inputs: dict, keep: bool = False, hold=()) -> dict:
        """One forward of `key` on `inputs`: the env of weights, pools, inputs, the final outputs and the outputs
        still live at the end. Intermediate outputs are dropped once their last reader has run
        (prog.run_region_list); keep: hold every region output (per-layer traces, debug dumps, calibration); hold:
        names kept to the end of the step (the dry run's checksum of the last layer's streams, the bench's logits
        rows): a held name internal to a region at this granularity runs the step on a variant region list that
        outputs it (`regions(extra=...)`; one more compiled region, the one that makes it)."""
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
        self._keep = inputs  # host->device input copies stay referenced until the next step
        tl = self.timing
        t_all = time.perf_counter()
        g = self.ecfg.granularity_for(key[0])  # decode at block granularity: 13 regions, no mid-step wait
        extra = self._held_internal(key, g, hold)  # e.g. the last layer's streams under block regions
        regs = self.regions(key, g, extra)
        release = None if keep or _DEBUG_DUMP else self._release[(g, key) + ((extra,) if extra else ())]
        prefill = key[0] in ("prefill", "mtp_prefill")
        every = self.prefill_sync_every if prefill else self.sync_every
        lag = self.prefill_wait_lag if prefill else 0

        rtr = self.region_trace
        wait = rt.wait
        if rtr is not None:
            def wait(x, _wait=rt.wait, _ph=key[0]):
                t = time.perf_counter()
                _wait(x)
                rtr.append(("W", _ph, t, time.perf_counter()))

        def hook(k, r, ms):
            self.launches += 1
            if self.progress is not None:
                self.progress(r.name)
            if tl is not None:
                tl.append((r.name, ms))
            if rtr is not None:
                t = time.perf_counter()
                rtr.append(("R", key[0], k, r.name, t - ms / 1e3, t))

        n_coll = prog.run_region_list(regs, env, every, wait, release,
                                      protect=self.static_env.keys() | inputs.keys() | set(hold), hook=hook, lag=lag)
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
        ids = env[out_name].cpu()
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
        return None if self.host is None else dict(self.host.layout(), shards=self.kv_shards)

    def host_spill(self, group: int, pairs, state=None):
        """Device -> host before the scheduler releases them: pairs [(global block, hb)]; state (handle, hs), the
        handle a state slot or a snapshot-bank entry. Only the group's ranks copy (each its own shard / slice)."""
        if group != self.own:
            return
        if state is not None:
            h, hs = state
            bank = self.state.allocs[group].is_bank(h)
            state = (h - self.ecfg.num_slots if bank else h, hs)
        else:
            bank = False
        t = time.perf_counter()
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
        if group == self.own:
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
        out = self.host.self_test(free_local, (1, 2), bank,
                                  to_bank=(lambda s, e: self._to_bank_launch(s, e)) if bank is not None else None)
        self.log(f"[rank {self.rank}] host tier self-test passed: {self.host.layout()} {out}")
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

    def export_request_begin(self, r, c0: int = 0, meta: dict | None = None) -> dict:
        """export_request's gathers, launched without readback (pd_export.export_record_begin)."""
        return pd_export.export_record_begin(self, r, c0, meta, compile_fn=rt.compile)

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

    def _window_inputs(self, wins, T: int, C: int, sampling=None) -> dict:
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
        inp.update(self._ple_inputs(toks, ctxs))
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
        if read:
            self._hold = []
        T = max(self.ecfg.prefill_buckets)
        W = T // self.window
        k = self.cfg.ngram_size - 1
        plan, ends = [], []
        wy = self.ecfg.impls.get("gdn_prefill") == "nki_wy"  # chains a continued request inside the kernel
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
        live = self._h2d(self.window_live(windows))
        tin = self._window_inputs(plan[self.own], T, C, sampling)
        env = self.run_regions(("prefill", 1), tin | {"moe_live": live}, keep=keep, hold=hold)
        fwd = self._fwd
        if self.ecfg.pd_mtp:
            menv = self.run_regions(("mtp_prefill", 1), self._mtp_window_inputs(plan[self.own], tin, follow) | {
                "next_ids": env["next_ids"], "mtp.hsrc": env[self.hidden], "moe_live": live})
            env["mtp.next_ids"], mfwd, self._fwd = menv["mtp.next_ids"], self._fwd, fwd
        if between is not None:  # the caller's host work while the step runs (plan 57's async export)
            between()
        if not read:
            return None, env
        ids = self._group_ids(self._finish(env, "next_ids", T=T, C=C, B=sum(it is not None for w in windows
                                                                             for it in w), rows=T))
        d1 = None
        if self.ecfg.pd_mtp:
            self._fwd = mfwd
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
        return out, env

    def _decode_inputs(self, rows, B: int, L: int, C: int, samp=None) -> dict:
        """rows: list of (req, tokens[L]) for this rank's group; padded to B requests. samp: per row (temperature,
        top_k, top_p, u) or None (greedy)."""
        d, cfg = self.dev, self.cfg
        k = cfg.ngram_size - 1
        eos = cfg.eos_token_id
        ids, pos, bts, ctxs, slots, outs = [], [], [], [], [], []
        for r, toks in rows:
            bt = self._block_table_t(r, C)
            slots.append(r.slot)
            outs.append(list(r.slots[:L]) if L > 1 else [r.slot])
            for j, t in enumerate(toks):
                ids.append(t)
                pos.append(r.seq_len + j)
                bts.append(bt)
                ctxs.append((r.ngram_ctx + list(toks[:j]))[-k:])
        null = self._block_table_t(None, C)
        for _ in range(B - len(rows)):
            slots.append(0)
            outs.append([0] * L)
            for _ in range(L):
                ids.append(self.ecfg.pad_token)
                pos.append(0)
                bts.append(null)
                ctxs.append([eos] * k)
        inp = {
            "ids": self._h2d(torch.tensor(ids, dtype=I32)),
            "positions": self._h2d(torch.tensor(pos, dtype=I64)),
            "slots": self._h2d(torch.tensor(slots, dtype=I64)),
            "out_slots": self._h2d(torch.tensor(outs, dtype=I64).reshape(B, L)),
            "block_tables": self._h2d(torch.stack(bts)),
        }
        inp.update(self._ple_inputs([[t] for t in ids], ctxs))
        if self.ecfg.sample_k:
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
            inp["samp"] = self._h2d(torch.tensor(sm, dtype=torch.float32))
        return inp

    def _mtp_decode_inputs(self, rows, R: int, C: int, hsrc) -> dict:
        """rows: list of (req, position, token, hidden row) for this rank's group; padded to R rows."""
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
        return {"mtp.ids": self._h2d(torch.tensor(ids, dtype=I32)), "positions": self._h2d(torch.tensor(pos, dtype=I64)),
                "block_tables": self._h2d(torch.stack(bts)), "mtp.hrows": self._h2d(torch.tensor(hr, dtype=I64)),
                "mtp.hsrc": hsrc}

    def _ple_inputs(self, tokens, ctxs) -> dict:
        """PLE step input: the host-gathered n-gram rows `ple_emb` [rows, 2560] BF16 (ple_table "host"), else the
        n-gram contexts `ngram_ctx` [rows', 2] int32 for the in-graph hash. tokens: per row of ctxs, its tokens."""
        if self.ple_host is not None:
            return {"ple_emb": self._h2d(self.ple_host.embed(np.asarray(tokens, np.int64), np.asarray(ctxs, np.int64)))}
        return {"ngram_ctx": self._h2d(torch.tensor(ctxs, dtype=I32))}

    def _h2d(self, t: torch.Tensor) -> torch.Tensor:
        """Host -> device input copy whose CPU source stays referenced until the next step starts. The copy is
        asynchronous: a freed (and reused) source buffer gave intermittently wrong inputs (wrong tokens for ~1 in 8
        requests, never with a host sync after building the inputs)."""
        self._hold.append(t)
        return t.to(self.dev)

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
                # a final chunk's MTP drafts 2..k (`_more_drafts`) write the MTP layer's KV at seq_len .. seq_len + k - 2
                # past the chunk: their blocks must be the request's own (an unallocated table entry is NULL, and an
                # owner write through it lands in the NULL block, which must stay zero)
                extra = self.ecfg.mtp_k - 1 if self.ecfg.mtp and self.ecfg.mtp_k > 1 and follow[g] is None else 0
                a.ensure_blocks(it[0], it[0].seq_len + len(it[1]) + extra)
                a.assert_writable(it[0], it[0].seq_len, it[0].seq_len + len(it[1]) + extra)
        own = items[self.own]
        # MoE row mask (host-built from items, identical on every rank): only the chunks' tokens get routed experts,
        # never the pad tail (past seq_end) or an idle group's rows (plan 49: their values come from stale memory)
        live = self._moe_live([len(it[1]) if it is not None else 0 for it in items], T, "prefill")
        samp = sampling[self.own] if sampling is not None and own is not None else None
        env = self.run_regions(("prefill", 1), self._prefill_inputs(own, T, C, samp=samp) | {"moe_live": live},
                               keep=trace, hold=hold)
        if hold:  # the named outputs stay readable after the step (benches: logits at chosen rows)
            self.last_env = env
        nxt = [v[0] if it is not None else None
               for v, it in zip(self._group_ids(self._finish(env, "next_ids", T=T, C=C, B=1, rows=T)), items)]
        drafts = None
        if self.ecfg.mtp:
            mtp_toks = [None if it is None else list(it[1][1:]) + [follow[g] if follow[g] is not None else nxt[g]]
                        for g, it in enumerate(items)]
            menv = self.run_regions(("mtp_prefill", 1),
                                    self._prefill_inputs(own, T, C, mtp_ids=mtp_toks[self.own] or []) |
                                    {"mtp.hsrc": env[self.hidden], "moe_live": live})
            d1 = [v[0] if it is not None else None
                  for v, it in zip(self._group_ids(self._finish(menv, "mtp.next_ids", T=T, C=C, B=1, rows=T)),
                                   items)]
            drafts = [[x] if x is not None else None for x in d1]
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

    def decode_step(self, batches, B: int | None = None, C: int | None = None, trace: bool = False,
                    sampling=None, accept=None, between=None):
        """batches: per DP group a list of requests (each with next_tok, and drafts when mtp_k > 0). sampling: per
        group a list aligned with batches[g] of (temperature, top_k, top_p, u) | None (greedy). accept: None (exact
        acceptance: d_j accepted iff it equals the verify row's y_{j-1}), or per group a list aligned with batches[g]
        of forced accepted-draft counts a (FLASHNEXT_MTP_ACCEPT=synthetic: the measure's frozen acceptance), clamped
        to [0, len(r.drafts)]: the request commits [d1 .. da, y_a] whatever the drafts' values, with its KV, state slot
        (slots[a]) and MTP pass-1 row (a) those of that commit; an entry None keeps that request's exact acceptance
        (the P/D smoke's debug knob, plan 57). between: called after the step's launches, before its readback.
        Returns per group, per request the emitted tokens (1 .. k+1)."""
        assert len(batches) == self.n_groups
        self._hold = []
        k = self.ecfg.mtp_k
        L = k + 1
        nmax = max(len(b) for b in batches)
        B = B or pick_bucket(self.ecfg.decode_buckets, nmax)
        C = C or self._ctx_bucket(max(r.seq_len + L for b in batches for r in b))
        # positions written this step: verify rows seq_len .. seq_len + k, MTP pass 1 the same, pass i >= 2 at the new
        # seq_len + i - 2 <= seq_len + 2k - 1 (acceptance a <= k): all in the request's own blocks (an unallocated
        # table entry is NULL; an owner write through it would land in the NULL block, which must stay zero)
        span = max(L, 2 * k)
        for b in batches:
            for r in b:
                a = self.state.allocs[r.group]
                a.ensure_blocks(r, r.seq_len + span)
                a.assert_writable(r, r.seq_len, r.seq_len + span)
                assert len(r.drafts) <= k, (r.rid, r.drafts, k)
        # a request with fewer than k drafts (an imported request's first verify: the prefill engine sends y1 and d1
        # only, pd_record) fills its remaining verify rows with its last token repeated: they run as forced rejections
        # (their KV / state writes are rewritten by the next step, as a rejected draft's are) and acceptance stops at
        # its real drafts; MTP pass 1 then gives it k drafts again
        rows = [(r, ([r.next_tok] + list(r.drafts) + [(r.drafts or [r.next_tok])[-1]] * (k - len(r.drafts)))[:L])
                for r in batches[self.own]]
        samp = sampling[self.own] if sampling is not None else None
        live = [len(b) * L for b in batches]  # real rows per group (the padding requests' rows get no experts)
        env = self.run_regions(("decode", L), self._decode_inputs(rows, B, L, C, samp=samp) |
                               {"moe_live": self._moe_live(live, B * L, "decode")}, keep=trace)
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
            rws = torch.arange(len(rows) * L, dtype=I64).to(self.dev)
            trace_out = self._trace(env, rws, len(rows) * L, "decode")
        # state update: processed = [next_tok, d1..dj]; pending = y_j; current slot = slots[j]
        old = {}  # by request object: default rids repeat across DP groups (one counter per group's Alloc)
        for g, reqs in enumerate(batches):
            for b, r in enumerate(reqs):
                j = acc[g][b]
                old[id(r)] = r.seq_len
                self.state.allocs[r.group].advance(r, [r.next_tok] + list(r.drafts[:j]))
                if L > 1:
                    r.slot = r.slots[j]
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
            menv = self.run_regions(("mtp_decode", 1), self._mtp_decode_inputs(mrows, B * L, C, env[self.hidden]) |
                                    {"moe_live": self._moe_live(live, B * L, "mtp_decode")})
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
            scope = precompile_scope() if compile_only else contextlib.nullcontext()
            try:
                with scope:
                    if phase == "prefill" and self.window:  # varlen window step: every window a pad window
                        pads = [None] * (n // self.window)
                        tin = self._window_inputs(pads, n, C)
                        env = self.run_regions(("prefill", 1), tin)
                        wait(env["next_ids"])
                        if self.ecfg.pd_mtp:  # and its MTP window step
                            menv = self.run_regions(("mtp_prefill", 1), self._mtp_window_inputs(pads, tin, None) | {
                                "next_ids": env["next_ids"], "mtp.hsrc": env[self.hidden]})
                            wait(menv["mtp.next_ids"])
                    elif phase == "prefill":
                        env = self.run_regions(("prefill", 1), self._prefill_inputs(None, n, C))
                        wait(env["next_ids"])
                        if self.ecfg.mtp:
                            menv = self.run_regions(("mtp_prefill", 1), self._prefill_inputs(None, n, C, mtp_ids=[])
                                                    | {"mtp.hsrc": env[self.hidden]})
                            wait(menv["mtp.next_ids"])
                            src = menv[self.mtp_hidden]
                            for _ in range(self.ecfg.mtp_k - 1):  # first drafts d2..dk after a final chunk
                                R = self.ecfg.decode_buckets[0]
                                e2 = self.run_regions(("mtp_decode", 1), self._mtp_decode_inputs([], R, C, src))
                                wait(e2["mtp.next_ids"])
                                src = e2[self.mtp_hidden]
                    else:
                        env = self.run_regions(("decode", L), self._decode_inputs([], n, L, C))
                        wait(env["next_ids"])
                        if self.ecfg.mtp and L > 1:
                            menv = self.run_regions(("mtp_decode", 1),
                                                    self._mtp_decode_inputs([], n * L, C, env[self.hidden]))
                            wait(menv["mtp.next_ids"])
                            if self.ecfg.mtp_k > 1:
                                e2 = self.run_regions(("mtp_decode", 1),
                                                      self._mtp_decode_inputs([], n, C, menv[self.mtp_hidden]))
                                wait(e2["mtp.next_ids"])
                                e3 = self.run_regions(("mtp_decode", 1),
                                                      self._mtp_decode_inputs([], n, C, e2[self.mtp_hidden]))
                                wait(e3["mtp.next_ids"])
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
        from .launch import precompile_scope

        for phase, n, C in shapes:
            try:
                with precompile_scope():
                    self.run_regions(phase, self.synthetic_inputs(phase, n, C))
            except RuntimeError as e:
                (log or self.log)(f"[rank {self.rank}] precompile FAILED ({str(e)[:80]})")

    def _trace(self, env, rows, n_rows: int, phase: str) -> dict:
        """Per-layer HC streams (first n_rows rows) and this rank's local logits at `rows`. Under sequence
        parallelism (`prog.seq_parallel` in this phase) the token-sharded streams are gathered over the TP group
        (gloo, CPU) first."""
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
        for i in self.ecfg.layers:
            if f"L{i}.out" in env:
                tr[f"layers.{i}.out"] = full(env[f"L{i}.out"])[:n_rows].float()
        tr["embed"] = full(env["s.embed"])[:n_rows].float() if "s.embed" in env else None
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
