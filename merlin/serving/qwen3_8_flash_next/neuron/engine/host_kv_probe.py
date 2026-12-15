"""On-device probe of the host-DRAM KV tier (host_kv.py) at one 2-chip replica's per-rank pool shapes, no weights.

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.host_kv_probe --out DIR

8 ranks (TP8, kv_shards 4: rank r holds KV shard r % 4), each on its own logical core of NEURON_RT_VISIBLE_CORES,
each with the AGENTX_2CHIP pools of the checkpoint's config (12 QSA layers x k / v [NB, 32, 1, 256], compressed
indexer keys [NB, 8, 128], raw indexer keys [NB, --ring, 128]; 36 GDN layers' conv (--conv-dtype) and fp32 ssm
state and the PLE conv state per slot, --slots slots and --bank bank entries) and a HostKV store of --budget-gib.
Per rank, in order:
  1. the startup self-test (`HostKV.self_test`, as `Engine.warm_host` runs it): random bytes host -> device ->
     host through both copy regions and the state rows (slot and bank); exits non-zero on any mismatch;
  2. a --ctx-token path (ceil(ctx / 32) logical blocks, the rank's own shard of them): host -> device (fill) into
     fresh blocks, device -> host (spill), fill into other blocks, spill again; every spilled byte must equal the
     seeded host bytes (bitwise); --reps timed rounds with all 8 ranks at once, then rank 0 alone;
  3. the state of one request: fill slot, spill slot, spill bank entry;
  4. plain host <-> device copies of one chunk (pageable and, when the runtime allows it, pinned) for reference.
Every timed phase starts after a gloo barrier. A stalled phase (no progress for --stall-s) dumps the stacks and
exits non-zero; so does a failed launch. neuronx-cc runs in a fresh temporary working directory; the process group's
NEURON_RT_ROOT_COMM_ID comes from its first core (NRT refuses to load the NEFFs of a multi-rank process without it). Output: DIR/rank<r>.json and (rank 0)
DIR/summary.json with per-rank GB/s and the replica's restore time per 1k tokens (the slowest rank).
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


def _cores(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out.extend(range(lo, hi + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_pools(cfg, a, dev, tp: int):
    """The rank's QSA pools (HOST_KV_KINDS per QSA layer, engine order) and its state slot / bank pools."""
    import torch

    from ..ops import gdn as gdn_ops
    from ..ops import qsa as qsa_ops
    from .host_kv import HOST_KV_KINDS

    conv_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.conv_dtype]
    kv_heads = max(1, cfg.num_kv_heads * a.kv_shards // tp)  # sharded QSA: 1 KV head per rank at TP8
    qsa, slot = {}, {}
    for i in range(cfg.num_hidden_layers):
        if cfg.is_attention(i):
            c = qsa_ops.new_cache(a.num_blocks, kv_heads, dev)
            if a.ring != c["raw"].shape[1]:
                c["raw"] = torch.zeros(a.num_blocks, a.ring, c["raw"].shape[2], dtype=torch.bfloat16, device=dev)
            qsa[f"qsa_cache.L{i}"] = c
        else:
            dims = gdn_ops.gdn_dims(cfg, tp)
            conv, ssm = gdn_ops.new_state_pools(a.slots, dims, dev, conv_dtype=conv_dtype)
            slot[f"gdn_conv.L{i}"], slot[f"gdn_ssm.L{i}"] = conv, ssm
        if i in cfg.ple_layer_ids:
            slot[f"ple_conv.L{i}"] = torch.zeros(a.slots, cfg.ple_conv_state_len, cfg.hc_count * cfg.hidden_size,
                                                 dtype=torch.bfloat16, device=dev)
    kv = [qsa[k][kind] for k in sorted(qsa) for kind in HOST_KV_KINDS]
    bank = {k: torch.zeros((a.bank,) + tuple(p.shape[1:]), dtype=p.dtype, device=dev) for k, p in slot.items()}
    return kv, slot, bank


def main_rank(rank, world, a):
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

    from .host_kv import HostKV
    from .state import slot_to_bank

    log = logger(rank)

    def phase(name):
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(a.stall_s, exit=True)
        log(f"phase {name}")

    phase("pools")
    dev = rt.device(0)
    cfg = TextConfig.from_model_dir(a.model_dir)
    tp, S = world, a.kv_shards
    shard = (rank % tp) % S
    kv, slot, bank = build_pools(cfg, a, dev, tp)
    gib = 2 ** 30
    row = dict(rank=rank, shard=shard, world=world, kv_shards=S, num_blocks=a.num_blocks, ring=a.ring,
               conv_dtype=a.conv_dtype, slots=a.slots, bank=a.bank, budget_gib=a.budget_gib, ctx=a.ctx,
               kv_pool_gb=sum(p.numel() * p.element_size() for p in kv) / 1e9,
               state_pool_gb=sum(p.numel() * p.element_size() for p in list(slot.values()) + list(bank.values())) / 1e9,
               chunks={})
    to_bank_fn = rt.compile(slot_to_bank)
    ok = True
    for C in a.chunks:
        h = HostKV(kv, slot, bank, shard=shard, shards=S, budget_bytes=int(a.budget_gib * gib), device=dev,
                   compile_fn=rt.compile, wait_fn=rt.wait, chunk=C, log=log)
        r = dict(layout=h.layout())
        # ---- 1. the startup self-test (compiles the regions on first call)
        phase(f"self-test C={C}")
        hold = []

        def to_bank(s, e):
            ins = (torch.tensor([s], dtype=torch.int64), torch.tensor([e], dtype=torch.int64))
            hold[:] = list(ins) + [x.to(dev) for x in ins]
            return to_bank_fn(slot, bank, *hold[2:])

        t = time.perf_counter()
        try:
            r["self_test"] = h.self_test(list(range(1, 2 * C + 1)), (1, 2), 0, to_bank=to_bank)
            r["self_test"]["passed"] = True
        except RuntimeError as e:  # a byte mismatch is a result; anything else (a failed launch) ends the probe
            if not str(e).startswith("host tier self-test failed"):
                raise
            r["self_test"] = dict(passed=False, error=str(e))
            ok = False
        r["self_test_s"] = time.perf_counter() - t
        # ---- 2. a ctx-token path: seed host bytes, fill, spill, fill elsewhere, spill, compare
        phase(f"path C={C}")
        nlog = math.ceil(a.ctx / 32)
        base_a, base_b = 2 * C + 1, 2 * C + 1 + math.ceil(nlog / S) + 1
        assert base_b + math.ceil(nlog / S) < a.num_blocks
        path_a = [(base_a + j // S) * S + j % S for j in range(nlog)]  # logical block j on shard j % S
        path_b = [(base_b + j // S) * S + j % S for j in range(nlog)]
        own = [j for j in range(nlog) if j % S == shard]
        gen = torch.Generator().manual_seed(1000 + rank)
        seed = torch.randint(0, 256, (len(own), h.unit_bytes), dtype=torch.uint8, generator=gen)
        sb = seed.view(torch.bfloat16)
        sb[~torch.isfinite(sb)] = 0
        units = h._take(len(own))
        h.arena[torch.tensor(units, dtype=torch.int64)] = seed
        for j, u in zip(own, units):
            h.blocks[1_000_000 + j] = u
        times = {"fill_all": [], "spill_all": [], "fill_solo": [], "spill_solo": []}
        bitwise = True
        src, hb = 1_000_000, 2_000_000  # host ids: the seeded path, then each round's spill
        # all ranks at once (round 0 warms: first touch of the arena pages, first launches), then rank 0 alone
        # (the others wait in the barriers): the contention-free per-rank rate
        rounds = [("all", k) for k in range(a.reps + 1)] + [("solo", k + 1) for k in range(a.reps)]
        for mode, k in rounds:
            dst = path_b if k % 2 == 0 else path_a
            active = mode == "all" or rank == 0
            barrier()
            t0 = time.perf_counter()
            if active:
                h.fill([(src + j, gb) for j, gb in enumerate(dst)])
            t1 = time.perf_counter()
            barrier()
            t2 = time.perf_counter()
            if active:
                h.spill([(gb, hb + j) for j, gb in enumerate(dst)])
            t3 = time.perf_counter()
            if not active:
                continue
            got = h.arena[torch.tensor([h.blocks[hb + j] for j in own], dtype=torch.int64)]
            bitwise &= torch.equal(got, seed)
            h.free_ids([src + j for j in own], [])
            src, hb = hb, hb + 1_000_000
            if k:
                times[f"fill_{mode}"].append(t1 - t0)
                times[f"spill_{mode}"].append(t3 - t2)
        nbytes = len(own) * h.unit_bytes
        med = {k: statistics.median(v) for k, v in times.items() if v}
        r["path"] = dict(logical_blocks=nlog, own_blocks=len(own), bytes=nbytes, bitwise=bitwise,
                         times_s=times, median_s=med,
                         gbps={k: nbytes / v / 1e9 for k, v in med.items()})
        ok &= bitwise
        h.free_ids([src + j for j in own], [])
        # ---- 3. one request's state: host -> slot, slot -> host, bank -> host
        phase(f"state C={C}")
        st = {"fill": [], "spill_slot": [], "spill_bank": []}
        gen2 = torch.Generator().manual_seed(77 + rank)
        parts = []
        for g, nb in zip(h.slot_groups, h.state_parts):
            x = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=gen2).view(g[0].dtype)
            x[~torch.isfinite(x)] = 0
            parts.append(x.view(torch.uint8))
        ref = torch.cat(parts)
        u = h._take(h.state_units)
        h._put_bytes(u, ref)
        h.states[-10] = u
        state_ok = True
        for k in range(a.reps + 1):
            barrier()
            t0 = time.perf_counter()
            h.fill([], (-10, 3))
            t1 = time.perf_counter()
            h.spill([], (3, -11))
            t2 = time.perf_counter()
            rt.wait(to_bank(3, 1))
            t3 = time.perf_counter()
            h.spill([], (1, -12), bank=True)
            t4 = time.perf_counter()
            for hs in (-11, -12):
                state_ok &= torch.equal(h._get_bytes(h.states[hs], h.state_bytes), ref)
            h.free_ids([], [-11, -12])
            if k:
                st["fill"].append(t1 - t0)
                st["spill_slot"].append(t2 - t1)
                st["spill_bank"].append(t4 - t3)
        h.free_ids([], [-10])
        r["state"] = dict(bytes=h.state_bytes, bitwise=state_ok, median_ms={k: 1e3 * statistics.median(v)
                                                                           for k, v in st.items()})
        ok &= state_ok
        r["stats"] = dict(h.stats)
        r["units_used_end"] = h.units_used
        row["chunks"][str(C)] = r
        h = None  # the next chunk size gets its own store
    # ---- 4. plain copies of one chunk's bytes (reference rates of the runtime's host <-> device path)
    phase("plain copies")
    C = a.chunks[0]
    n = C * row["chunks"][str(C)]["layout"]["unit_bytes"]
    plain = {}
    for name, pin in (("pageable", False), ("pinned", True)):
        try:
            x = torch.zeros(n, dtype=torch.uint8)
            if pin:
                x = x.pin_memory()
        except Exception as e:  # noqa: BLE001 - the runtime may not support pinned host memory
            plain[name] = dict(error=f"{type(e).__name__}: {e}"[:300])
            continue
        h2d, d2h = [], []
        for k in range(a.reps + 1):
            barrier()
            t0 = time.perf_counter()
            y = x.to(dev)
            rt.wait(y)
            t1 = time.perf_counter()
            z = y.cpu()
            t2 = time.perf_counter()
            if k:
                h2d.append(t1 - t0)
                d2h.append(t2 - t1)
            del y, z
        plain[name] = dict(bytes=n, h2d_gbps=n / statistics.median(h2d) / 1e9,
                           d2h_gbps=n / statistics.median(d2h) / 1e9)
    row["plain_copy"] = plain
    faulthandler.cancel_dump_traceback_later()
    row["ok"] = bool(ok)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(row, indent=1) + "\n")
    rows = [None] * world
    dist.all_gather_object(rows, row)
    if rank == 0:
        summ = summarize(rows)
        (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
        log(json.dumps(summ))
    barrier()
    if not ok:
        log("host tier probe FAILED (self-test or bitwise mismatch)")
        sys.exit(3)


def summarize(rows: list[dict]) -> dict:
    out = dict(ok=all(r["ok"] for r in rows), world=len(rows), ctx=rows[0]["ctx"], ring=rows[0]["ring"],
               conv_dtype=rows[0]["conv_dtype"], kv_pool_gb_per_rank=rows[0]["kv_pool_gb"],
               state_pool_gb_per_rank=rows[0]["state_pool_gb"], chunks={}, plain_copy=rows[0].get("plain_copy"))
    for C in rows[0]["chunks"]:
        rs = [r["chunks"][C] for r in rows]
        lay = rs[0]["layout"]
        fill = max(r["path"]["median_s"]["fill_all"] for r in rs)  # the replica waits for its slowest rank
        spill = max(r["path"]["median_s"]["spill_all"] for r in rs)
        st_fill = max(r["state"]["median_ms"]["fill"] for r in rs) / 1e3
        st_spill = max(r["state"]["median_ms"]["spill_bank"] for r in rs) / 1e3
        k_tok = rows[0]["ctx"] / 1000
        out["chunks"][C] = dict(
            unit_bytes=lay["unit_bytes"], state_bytes=lay["state_bytes"], cap_units=lay["cap_units"],
            self_test_all_passed=all(r["self_test"]["passed"] for r in rs),
            bitwise_all=all(r["path"]["bitwise"] and r["state"]["bitwise"] for r in rs),
            per_rank_gbps={k: [round(r["path"]["gbps"].get(k, 0.0), 3) for r in rs]
                           for k in ("fill_all", "spill_all", "fill_solo", "spill_solo")},
            state_ms={k: [round(r["state"]["median_ms"][k], 2) for r in rs] for k in rs[0]["state"]["median_ms"]},
            replica_fill_s=fill, replica_spill_s=spill, state_fill_s=st_fill, state_spill_s=st_spill,
            restore_s=fill + st_fill, restore_ms_per_1k_tokens=1e3 * (fill + st_fill) / k_tok,
            spill_ms_per_1k_tokens=1e3 * (spill + st_spill) / k_tok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default=os.environ.get("NEURON_RT_VISIBLE_CORES", "0-7"))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--kv-shards", type=int, default=4)
    ap.add_argument("--num-blocks", type=int, default=8193)
    ap.add_argument("--ring", type=int, default=4, help="raw indexer keys per block (4: plan 1's ring; 32: none)")
    ap.add_argument("--conv-dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--slots", type=int, default=24)
    ap.add_argument("--bank", type=int, default=24)
    ap.add_argument("--budget-gib", type=float, default=12.0)
    ap.add_argument("--ctx", type=int, default=90000)
    ap.add_argument("--chunks", default="64,256")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--stall-s", type=float, default=1800.0)
    ap.add_argument("--out", default=os.path.join(os.environ.get("VIBESYS_ARTIFACTS_DIR", "."), "host_kv_probe"))
    a = ap.parse_args()
    a.chunks = [int(x) for x in a.chunks.split(",")]
    a.out = os.path.abspath(a.out)
    cores = _cores(a.cores)
    # NRT loads every NEFF of a multi-rank process with its collectives context: a root comm id per process group,
    # derived from the first core (service/profiles.comm_port on plan 1: 1,000 ports apart for 8-core groups)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{20000 + 125 * cores[0]}"
    port = a.port or _free_port()
    # neuronx-cc writes its work files into the working directory: a fresh one per run, the repo on the path
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(
        os.pathsep) if p])
    sys.path.insert(0, str(REPO))
    os.chdir(tempfile.mkdtemp(prefix="host_kv_probe_"))
    from .launch import spawn

    raise SystemExit(spawn(main_rank, cores, port, a))


if __name__ == "__main__":
    main()
