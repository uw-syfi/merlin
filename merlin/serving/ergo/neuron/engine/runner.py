"""Model runners the service drives (`ergo.neuron.engine.batch.ModelRunner`).

- `RefRunner`: the engine layer loop (`model.ErgoEngine`) with `RefOps` on CPU over a checkpoint directory (a synthetic
  tiny checkpoint from `ergo.reference.synthetic` in tests; the real one is far too slow on CPU beyond a few tokens).
  One process, every DP group of the layout served by the one "rank".
- `NeuronRunner`: the device engine: the worker process is rank 0 of the replica and spawns the peer ranks (one per
  NeuronCore), broadcasts each StepBatch, every rank runs `ErgoEngine.forward` with its own ops (see the class).
"""

from __future__ import annotations

import os

from .batch import ModelRunner, StepBatch
from .layout import LayoutConfig


class RefRunner(ModelRunner):
    def __init__(self, model_dir: str, layout: LayoutConfig, global_pages: int, local_pages: int, max_seqs: int,
                 kv_dtype=None):
        import torch

        from merlin.serving.ergo.reference.model import ErgoReference

        from .model import ErgoEngine, KVPools, RefOps

        self.ref = ErgoReference(model_dir)
        cfg = self.ref.cfg
        dtype = kv_dtype or torch.float32
        self.groups = layout.attn_dp
        pools = {g: KVPools(cfg, global_pages, local_pages, cfg.num_key_value_heads, dtype=dtype)
                 for g in range(self.groups)}
        self.engine = ErgoEngine(cfg, layout, RefOps(self.ref), pools)
        self.cap = dict(groups=self.groups, global_pages=global_pages, local_pages=local_pages, max_seqs=max_seqs,
                        page_bytes={"g": 0, "l": 0})

    def kv_capacity(self) -> dict:
        return dict(self.cap)

    def step(self, batch: StepBatch) -> dict[int, int]:
        return self.engine.forward(batch)


class NeuronRunner(ModelRunner):
    """The replica's worker process is rank 0: it spawns the `layout.world - 1` peer ranks (one process per logical
    NeuronCore, NEURON_RT_VISIBLE_CORES=<core>, one NEURON_RT_ROOT_COMM_ID per replica), joins a gloo group with
    them, and every `step` broadcasts the StepBatch (pickled, small) before running `ErgoEngine.forward` itself; the
    peers loop on the broadcast. Each rank builds its own ops object for its coordinates (`build_rank_engine`) with the
    collective groups of `layout.groups()` (`neuron_ops.make_coll`). Weights: $ERGO_WEIGHTS = "synth:<layers>:<seed>"
    (synthetic full-dims) or "shards:<shard_dir>[:<layers>]" (the pre-sharded real checkpoint, `weights.py`)."""

    def __init__(self, prof, layout: LayoutConfig, replica: int):
        import multiprocessing as mp
        import socket

        self.prof, self.layout, self.replica = prof, layout, replica
        vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
        allc = sorted(int(c) for c in vis.split(",") if c.strip()) if vis else list(range(64))
        W = layout.world
        # rank r runs on the core layout.rank_to_core(r) of the replica (collective cells must obey the node's rules)
        self.cores = [allc[replica * W + layout.rank_to_core(r)] for r in range(W)]
        assert len(self.cores) == W, (vis, replica, W)
        if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        ctx = mp.get_context("spawn")
        from . import host_tier, late_graphs
        self.late = ctx.RawArray("d", late_graphs.SLOTS * W)  # graphs traced after the warm-up, counted by every rank
        self.tier = ctx.RawArray("d", host_tier.SLOTS * W)  # the host tier's counters, written by every rank
        self.peers = [ctx.Process(target=_peer_main, daemon=True,
                                  args=(r, self.cores, self.port, prof, layout, self.late, self.tier))
                      for r in range(1, W)]
        for p in self.peers:
            p.start()
        self._closing = False
        _start_peer_watchdog(self)
        self.engine, self.cap = _rank_setup(0, self.cores, self.port, prof, layout)

    def kv_capacity(self) -> dict:
        return dict(self.cap)

    def _bcast(self, batch: StepBatch, pipelined: bool) -> None:
        """Send the step to the peers (pickled StepBatch, or a delta with ERGO_STEP_DELTA=1); `pipelined`: the peers
        launch it async too and keep its handle for the next step's feed."""
        import time

        import torch.distributed as dist

        t0 = time.time()
        msg = ("step", batch, pipelined)
        t1 = time.time()
        dist.broadcast_object_list([msg], src=0)
        t2 = time.time()
        trace = os.environ.get("ERGO_STEP_TRACE")  # a file: one line per step before / after (find the step that hangs)
        if trace:
            import json
            import pickle
            seqs = [(s.rid, s.group, s.start, s.n, int(s.sample)) for s in batch.seqs]
            gap = round(1e3 * (t0 - self._t_done), 1) if getattr(self, "_t_done", None) else None
            # host sections (rank 0): encode = the delta / message build, bcast = broadcast_object_list (pickle + send);
            # the worker's StepLoop adds sched / complete / loop (frontend link) times of this step's lead-up
            extra = {k: round(v, 1) for k, v in (getattr(self, "trace_extra", None) or {}).items()}
            with open(trace, "a") as f:
                f.write(json.dumps(dict(t=round(t2, 3), step=batch.step, kind=batch.kind, seqs=seqs,
                                        ops=[len(o) for o in batch.ops], bytes=len(pickle.dumps(msg)), gap_ms=gap,
                                        feed=batch.feed, spec=sorted(getattr(batch, "spec", None) or ()),
                                        encode_ms=round(1e3 * (t1 - t0), 1), bcast_ms=round(1e3 * (t2 - t1), 1),
                                        **extra)) + "\n")

    def _traced(self, batch: StepBatch, fn):
        trace = os.environ.get("ERGO_STEP_TRACE")
        if not trace:
            return fn()
        import json
        import time
        t = time.time()
        out = fn()
        self._t_done = time.time()
        with open(trace, "a") as f:
            f.write(json.dumps(dict(done=batch.step, s=round(self._t_done - t, 3))) + "\n")
        return out

    def step(self, batch: StepBatch) -> dict[int, int]:
        self._bcast(batch, False)
        return self._traced(batch, lambda: self.engine.forward(batch))

    def launch(self, batch: StepBatch, feed=None):
        """Pipelined step (ERGO_PIPELINE=1): every rank enqueues it with `ErgoEngine.forward(sync=False)`; [FEED]
        rows take the previous launch's token on the device (engine2) or on the host when the engine cannot feed.
        Rank 0 reads the tokens later (`.result()`); the peers never do (they drop the handle after their next
        launch: the device queue is in order)."""
        self._bcast(batch, True)
        return self._traced(batch, lambda: self.engine.forward(batch, feed=feed if batch.feed else None, sync=False))

    def warmup(self, progress=None) -> None:
        """Precompile + load every graph of the profile's shape plan on all ranks (warmup.py; engine2)."""
        import torch.distributed as dist

        from .warmup import plan

        import logging
        import time

        log = logging.getLogger("ergo.service")
        cases, summ = plan(self.prof, self.engine.ops, max_context=_warmup_max_ctx(self.prof),
                           groups=self.layout.attn_dp)
        log.info("warm-up plan: %d cases (cap %d; beyond the cap, compiled on first use: %s)", len(cases),
                 summ["cap"], summ["capped"][:20])
        self._check_host_tier()  # (now, not after minutes of compiling)
        dist.broadcast_object_list([("warmup", cases)], src=0)
        t = time.time()
        _run_warmup(self.engine, cases, 0, self.layout, self.prof, progress, self.late)
        self._reserve_host_tier(log)  # (after the warm-up: its compiler processes need host memory too)
        # begin() logs any step outside the warmed region graphs (on-demand compile)
        self.engine.ops.warm_keys = {x for c in cases for x in c.get("parts", [c["key"]])}
        try:  # NEFF bytes on rank 0's core: model_code (+ scratch) after the warm-up
            from .bringup import hbm
            core = int(os.environ.get("NEURON_RT_VISIBLE_CORES", "0").split(",")[0])
            h = hbm(core)
            log.info("warm-up done: %d cases in %.0f s; HBM GiB: %s", len(cases), time.time() - t,
                     {k: round(h.get(k, 0) / 2**30, 3) for k in ("total", "tensors", "model_code",
                                                                  "model_shared_scratchpad", "dma_rings")})
        except Exception as e:  # noqa: BLE001
            log.info("warm-up done: %d cases in %.0f s (HBM readout: %r)", len(cases), time.time() - t, e)

    def late_graphs(self) -> dict:
        """Graphs traced after the warm-up, over all ranks (late_graphs.summary; in /state)."""
        from .late_graphs import summary

        return summary(self.late)

    def _check_host_tier(self) -> int:
        """-> MemAvailable, 0 without a slab tier. RuntimeError when the tier of all ranks does not fit."""
        from . import host_tier

        ops = self.engine.ops
        need = ops.host_tier_bytes(self.prof) * self.layout.world if hasattr(ops, "host_tier_bytes") else 0
        have = host_tier.mem_available() if need else 0
        if need:
            host_tier.check_fits(need, have)
        return have

    def _reserve_host_tier(self, log) -> None:
        """Every rank allocates and touches its host tier at once, if they all fit (host_tier.py)."""
        import torch.distributed as dist

        from . import host_tier

        before = self._check_host_tier()
        if not before:
            return
        msg = ("host_tier", host_tier.core_nodes(log.warning))
        dist.broadcast_object_list([msg], src=0)
        _reserve_rank_tier(self.engine, self.prof, 0, self.cores, msg[1], self.tier)
        s = host_tier.summary(self.tier)
        log.info("host tier: %.1f GiB on %d ranks (slots per rank %s) allocated and touched in %.1f s; MemAvailable %.0f -> "
                 "%.0f GiB", s["reserved_gib"], self.layout.world, self.engine.ops.host_tier_slots(self.prof), s["touch_s"],
                 before / host_tier.GIB, host_tier.mem_available() / host_tier.GIB)

    def host_tier(self) -> dict:
        """The host tier's counters over all ranks (host_tier.summary; in /state)."""
        from .host_tier import summary

        return summary(self.tier)

    def reset(self) -> None:
        import torch.distributed as dist

        dist.broadcast_object_list([("reset",)], src=0)
        self.engine.ops.reset()
        if hasattr(self, "_codec"):
            self._codec.clear()

    def set_option(self, key: str, value) -> dict:
        """Applied on every rank of the loaded replica (weights stay resident)."""
        import torch.distributed as dist

        self.engine.ops.set_option(key, value)  # validate on rank 0 first
        dist.broadcast_object_list([("set", key, value)], src=0)
        return self.engine.ops.set_option(key, value)

    def close(self) -> None:
        import torch.distributed as dist

        self._closing = True  # (peers exit on the None below: not a death)
        dist.broadcast_object_list([None], src=0)
        for p in self.peers:
            p.join(timeout=30)


def _start_peer_watchdog(runner, poll_s: float | None = None) -> None:
    """Peer-death fail-fast (engine2, lead after j481: a peer died on an allocation failure and rank 0 then sat in the
    next collective until the job's cap). A daemon thread polls the peer processes; when one has exited while the
    runner is not closing, it logs the dead ranks, kills the remaining peers and ends this process with exit code 70
    (rank 0 may be blocked inside a collective, which no exception reaches). ERGO_PEER_WATCH_S: poll period (0 = off)."""
    import threading
    import time

    poll = float(os.environ.get("ERGO_PEER_WATCH_S", "5")) if poll_s is None else poll_s
    if poll <= 0:
        return

    def watch():
        while True:
            time.sleep(poll)
            if getattr(runner, "_closing", False):
                return
            dead = [(r + 1, p.exitcode) for r, p in enumerate(runner.peers) if p.exitcode is not None]
            if dead and not getattr(runner, "_closing", False):
                import logging
                import sys
                msg = f"PEER DIED: ranks {dead} (rank, exit code) exited; failing fast instead of waiting in a collective"
                logging.getLogger("ergo.service").critical(msg)
                print(msg, file=sys.stderr, flush=True)
                for p in runner.peers:  # (os._exit skips multiprocessing's atexit: kill the blocked peers ourselves,
                    if p.exitcode is None:  # they hold NeuronCores)
                        try:
                            p.kill()
                        except Exception:  # noqa: BLE001
                            pass
                os._exit(70)

    threading.Thread(target=watch, name="peer-watchdog", daemon=True).start()


def _rank_setup(rank: int, cores: list, port: int, prof, layout: LayoutConfig):
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401
    torch.zeros(1, device="neuron:0").cpu()  # runtime (pinned host DMA rings) before the weights fill host memory
    return build_rank_engine(rank, layout, prof, torch.device("neuron:0"))


SHARDS_FOR = {
    "v1-c32": "v1-c32-exact",
    "v1cp-c32": "v1-c32-exact",
    "v1cpsg-c32": "v1-c32-exact",
    "v1cpsg-c32-t": "v1-c32-exact",
    "v1cpsg8-c32": "v1-c32-exact",
    "v1cpsg8-c32-e4m1": "v1-c32-e4m1-exact",
    "v1cpsg8-c32-e4m1-s2000": "v1-c32-e4m1-exact",
    "v1cpsg8-c32-g64k": "v1-c32-exact",
    "v1cpsg8-c32-t": "v1-c32-exact",
}


def build_rank_engine(rank: int, layout: LayoutConfig, prof, device):
    """-> (ErgoEngine of this rank, kv capacity dict). The region ops (neuron_ops.NeuronOps) serve layouts without CP /
    KV split (attn_dp >= 1, e.g. v1lite-c32); weights: $ERGO_WEIGHTS, default the pre-sharded real checkpoint of
    the layout's shard directory (/scratch/models/ergo/shards-<name>)."""
    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights

    # synth:<layers>:<seed> | shards:<dir>[:<layers>] (real checkpoint, weights.py)
    default = f"shards:/scratch/models/ergo/shards-{SHARDS_FOR.get(layout.name, layout.name)}"
    cfg, wsrc, _ = rank_weights(os.environ.get("ERGO_WEIGHTS", default), layout, rank)
    coll = make_coll(layout, rank)
    ops = NeuronOps(cfg, layout, rank, wsrc, prof.global_pages, prof.local_pages, coll, device,
                    log=lambda *a: None)
    if hasattr(wsrc, "release"):
        wsrc.release()  # the CPU copies of the shards (the ops hold the device tensors)
    if int(getattr(prof, "dspark_n", 0) or 0) > 0 and int(getattr(prof, "dspark_batch", 0) or 0) > 0:
        from merlin.serving.ergo.dspark.batch_drafter import attach_batch  # batched DSPARK (C32; docs/perf/dspark.md section 12)
        pg = int(getattr(prof, "dspark_track_per_group", 0) or 0) or None
        attach_batch(ops, n=prof.dspark_n, max_track=int(getattr(prof, "dspark_max_track", 32) or 32), per_group=pg)
    elif int(getattr(prof, "dspark_n", 0) or 0) > 0:  # DSPARK drafter shard, weights-resident (docs/perf/dspark.md)
        from merlin.serving.ergo.dspark.drafter import attach
        attach(ops, n=prof.dspark_n)
    g = layout.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, layout, ops, {g: ops}, groups=[g])
    cap = dict(groups=layout.attn_dp, global_pages=prof.global_pages - 1, local_pages=prof.local_pages - 1,
               max_seqs=prof.max_seqs, page_bytes={"g": 0, "l": 0},
               cp=(layout.attn_dp * (2 if layout.kv_split else 1)) if layout.global_cp_over_dp else 1,
               split_from=(layout.kv_split_from // 128) if layout.kv_split else None,
               split_rep=(layout.kv_split_rep_pages or None) if layout.kv_split else None)
    if cap["cp"] > 1:  # the longest request one DP group can hold (the frontend's KV-capacity 400 check)
        from merlin.serving.ergo.service.scheduler import max_span_pages

        from .stripes import StripeMap
        cap["max_span_pages"] = max_span_pages(StripeMap(layout.attn_dp, cap["global_pages"], cap["cp"] // layout.attn_dp,
                                                         cap["split_from"], cap["split_rep"]))  # global pages per stripe (rank) x cp stripes
    return eng, cap


def _reserve_rank_tier(eng, prof, rank: int, cores: list, nodes: dict, tier) -> None:
    import torch
    import torch.distributed as dist

    from .host_tier import SLOTS

    eng.ops.reserve_host_tier(prof, nodes.get(cores[rank], ()), memoryview(tier).cast("B").cast("d")[rank * SLOTS:(rank + 1) * SLOTS])
    dist.all_reduce(torch.zeros(1))  # (rank 0 reports when all are done)


def _peer_main(rank: int, cores: list, port: int, prof, layout: LayoutConfig, late, tier) -> None:
    import torch.distributed as dist

    eng, _ = _rank_setup(rank, cores, port, prof, layout)
    last = None  # pipelining: the handle of this rank's previous async launch (feeds the next step's [FEED] rows)
    import time as _time
    ptrace = os.environ.get("ERGO_STEP_TRACE") if rank == 1 else None  # one peer's host sections: <trace>.r1
    while True:
        obj = [None]
        tw = _time.time()
        dist.broadcast_object_list(obj, src=0)
        tr = _time.time()
        if obj[0] is None:
            return
        if obj[0][0] == "set":
            eng.ops.set_option(obj[0][1], obj[0][2])
        elif obj[0][0] == "reset":
            eng.ops.reset()
            last = None
        elif obj[0][0] == "host_tier":
            _reserve_rank_tier(eng, prof, rank, cores, obj[0][1], tier)
        elif obj[0][0] == "warmup":
            _run_warmup(eng, obj[0][1], rank, layout, prof, None, late)
        else:  # ("step", StepBatch, pipelined)
            b = obj[0][1]
            td = _time.time()
            if len(obj[0]) > 2 and obj[0][2]:
                if b.feed and (last is None or last[0] != b.feed):
                    raise RuntimeError(f"step {b.step} is fed by step {b.feed}, this rank last launched "
                                       f"{last[0] if last else None}")
                last = (b.step, eng.forward(b, feed=last[1] if b.feed else None, sync=False))
            else:
                last = None
                eng.forward(b)
            if ptrace:  # recv_wait = blocked in the broadcast (rank 0's host time + the transfer), decode, forward
                import json as _json
                with open(ptrace + ".r1", "a") as f:
                    f.write(_json.dumps(dict(step=b.step, recv_wait_ms=round(1e3 * (tr - tw), 1),
                                             decode_ms=round(1e3 * (td - tr), 1),
                                             forward_ms=round(1e3 * (_time.time() - td), 1))) + "\n")


def _warmup_max_ctx(prof) -> int:
    """v0 regions materialize [B, heads, Tq, S] scores: cap the warm-up contexts (ERGO_WARMUP_MAX_CTX)."""
    return min(prof.max_context, int(os.environ.get("ERGO_WARMUP_MAX_CTX", "16384")))


def _run_warmup(eng, cases, rank: int, layout, prof, progress, late):
    import json

    import torch
    import torch.distributed as dist

    from . import late_graphs
    from .warmup import run_warmup

    rep = run_warmup(eng, cases, rank, layout.world, layout.attn_dp, prof.global_pages, prof.local_pages,
                     precompile=os.environ.get("ERGO_WARMUP_PRECOMPILE", "1") != "0", log=lambda *a: None,
                     barrier=lambda: dist.all_reduce(torch.zeros(1)), progress=progress,
                     max_context=prof.max_context, chunk=prof.prefill_chunk)
    late_graphs.watch(late, rank)
    d = os.environ.get("ERGO_WARMUP_REPORT_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"warmup_rank{rank}.json"), "w") as f:
            json.dump(rep, f, indent=1)


def ref_model_dir() -> str:
    d = os.environ.get("ERGO_REF_MODEL_DIR")
    if not d:
        raise RuntimeError("runner 'ref' needs ERGO_REF_MODEL_DIR (e.g. a tiny synthetic checkpoint)")
    return d
