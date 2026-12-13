"""Plan 49 round 3: does masking the padded rows out of the routed experts make the AgentX 2-chip engine's greedy
ids independent of stale memory (j181 / j190 (A)) and of the process (B)?

    cd "$(mktemp -d)" && python -P $R/merlin/serving/qwen3_8_flash_next/neuron/bench/probe_decode_stale.py \
        --out $VIBESYS_ARTIFACTS_DIR

j190 found that the stale dependence enters in PREFILL steps whose chunk is shorter than its bucket (step 134: 288
tokens in T = 512), at a GDN layer's state, deterministically, and that the run-to-run drift starts in the same kind
of step when the pad tail runs past the request's blocks (the NULL block) or in decode batches with padding
requests. Padded rows compute on memory nobody owns, and the routed FP8 kernels sum a real row's experts in an order
set by the expert schedule of all rows, padded rows included (engine/README.md "MoE row mask"). The fix: step input
`moe_live` = 0.0 for every padded row, in every phase.

Two fresh child processes (p1, p2) run the identical sequence: construct, warm up, then these passes of plan 37's
teacher-forced AgentX script (every step's inputs digest equal in every pass of an arm kind, every rank):

  O1 / O2   parent numerics (padded rows routed, as before the fix): zeroed pools / O1's leftovers (control: (A))
  F1 / F2   the fix: zeroed / F1's leftovers                         F3  the fix: random KV (NULL block included),
                                                                         random state slots (slot 0) and bank entries
  L1 / L2   the fix, lean (no read-back, region or state digests): zeroed / L1's leftovers
  S1 / S2   the fix, lean, SAMPLED (the script's temperature 1.0 / top-k 20 / top-p 0.95, host-seeded): zeroed /
            S1's leftovers (plan 51's question: sampled ids, j181 37% mismatched)
  QO / QF   the S4 oracle (checks_agentx.oracle_agreement): every teacher-forced position of the five reference
            records as a greedy max_new 1 request, in the check's order with 8 in flight, parent numerics / the fix;
            graded with the check's margins

Per step (full passes): every step input's device copy read back against its CPU source; rank 0: the real rows of
every decode region output, the NULL block, and in steps WINDOW_STATE the per-pool state of every touched slot.
Comparisons: greedy (sampled) ids per token, inputs, region / state / NULL digests; in each process O1~O2, F1~F2,
F1~F3, L1~L2, F1~L1, S1~S2, O1~F1; across the processes every arm. Output probe_decode_stale.json (summary rows
only), lines READBACK / INPUTS / IDS / REGIONS / STATE / NULL / ORACLE / MASK / VERDICT. No profiling. A watchdog
per rank exits 3 with every stack when one step makes no progress for --stall-s.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]  # the tree this file belongs to (merlin/serving/.../bench/x.py)
sys.path.insert(0, str(ROOT))

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_lookahead_2chip import (  # noqa: E402
    Script,
    Watchdog,
    forced_id,
    restore_obj,
    snap_obj,
    step_table,
)

ARMS = (  # name, preparation before the pass, MoE row mask, load, lean
    ("O1", "zero", "old", "greedy", False), ("O2", None, "old", "greedy", False),
    ("F1", "zero", "fix", "greedy", False), ("F2", None, "fix", "greedy", False),
    ("F3", "garbage", "fix", "greedy", False),
    ("L1", "zero", "fix", "greedy", True), ("L2", None, "fix", "greedy", True),
    ("S1", "zero", "fix", "sampled", True), ("S2", None, "fix", "sampled", True),
    ("QO", "zero", "old", "oracle", True), ("QF", "zero", "fix", "oracle", True),
)
WINDOW_STATE = (1, 241)  # steps whose touched slots' per-pool state rank 0 digests after the step (full passes)
ORACLE_DIR = ROOT / ".vibesys" / "evaluators" / "qwen-flash-next" / "reference" / "oracle"
ORACLE_WORKERS = 8  # checks_agentx.oracle_agreement's thread pool
STRONG_MARGIN, CLEAR_MARGIN, MAX_STRONG_MISSES, MIN_CLEAR_AGREEMENT = 4.0, 1.0, 1, 0.95  # checks_agentx's grading


def blake(b: bytes, n: int = 8) -> str:
    return hashlib.blake2b(b, digest_size=n).hexdigest()


def tensor_digest(t, n: int = 8) -> str:
    import torch

    c = t.detach().contiguous()
    return blake((c.view(torch.uint8) if c.dtype != torch.uint8 else c).numpy().tobytes(), n)


class OracleScript:
    """S4's teacher-forced positions as scheduler records (`Script`'s interface): per reference record (sorted by
    name) and position i, prompt_ids + output_ids[:i] with max_new 1, greedy, sent in the check's order with at most
    ORACLE_WORKERS in flight (its thread pool)."""

    def __init__(self):
        self.jobs, self.recs = [], {}
        refs = sorted((json.loads(f.read_text()) | {"_stem": f.stem} for f in ORACLE_DIR.glob("*.json")),
                      key=lambda r: r.get("name", r["_stem"]))
        for r in refs:
            name = r.get("name", r["_stem"])
            for i, (want, margin) in enumerate(zip(r["output_ids"], r["margins"])):
                key = f"o-{name}-{i}"
                self.recs[key] = dict(request_id=f"oracle-tf-{name}-{i}", prompt=r["prompt_ids"] + r["output_ids"][:i],
                                      max_new=1, ignore_eos=True, eos=[], temperature=0.0, top_k=20, top_p=0.95,
                                      seed=0, affinity=f"oracle-{name}")
                self.jobs.append(dict(key=key, name=name, position=i, want=want, margin=margin))
        self.tails: dict = {}
        self.reset()

    def encode(self):
        self.tails = {k: json.dumps(r)[1:].encode() for k, r in self.recs.items()}

    def raw(self, rid: int, key: str) -> bytes:
        return b'{"op":"new","rid":%d,' % rid + self.tails[key]

    def reset(self):
        self.sent: dict[str, int] = {}
        self.rid: dict[str, int] = {}
        self.next = 0

    def finished(self, key, n, live) -> bool:
        return key in self.sent and self.sent[key] < n and self.rid[key] not in live

    def step(self, n: int, live) -> list[tuple[int, str]]:
        busy = sum(not self.finished(k, n, live) for k in self.sent)
        out = []
        while self.next < len(self.jobs) and busy < ORACLE_WORKERS:
            key = self.jobs[self.next]["key"]
            self.sent[key], self.rid[key] = n, self.next
            out.append((self.next, key))
            self.next += 1
            busy += 1
        return out

    def done(self, n, live) -> bool:
        return self.next == len(self.jobs) and all(self.finished(k, n + 1, live) for k in self.sent)


def grade(rows: list[dict]) -> dict:
    """checks_agentx.grade_agreement's margin grading, as numbers (no raise)."""
    strong = [r for r in rows if r["margin"] >= STRONG_MARGIN]
    clear = [r for r in rows if r["margin"] >= CLEAR_MARGIN]
    miss = [r for r in strong if r["got"] != r["want"]]
    rate = sum(r["got"] == r["want"] for r in clear) / max(len(clear), 1)
    return dict(positions=len(rows), missing=sum(r["got"] is None for r in rows), strong=len(strong),
                strong_misses=len(miss), strong_miss_at=[(r["name"], r["position"]) for r in miss][:10],
                clear=len(clear), clear_agreement=round(rate, 4),
                all_agreement=round(sum(r["got"] == r["want"] for r in rows) / max(len(rows), 1), 4),
                passed=len(miss) <= MAX_STRONG_MISSES and rate >= MIN_CLEAR_AGREEMENT)


# ---------------------------------------------------------------------------------------------------- one rank
def rank_main(rank: int, world: int, a) -> None:
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.host_kv import kv_gather
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger
    from merlin.serving.qwen3_8_flash_next.service import replica as R
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = logger(rank)
    wd = Watchdog(a.stall_s, f"rank {rank} {a.proc}")
    leader = rank == 0
    row = dict(proc=a.proc, rank=rank, passes={}, startup={})
    profile = PROFILES["AGENTX_2CHIP"]
    ecfg = EngineConfig(**dict(profile.engine_kwargs(), model_dir=a.model_dir))
    S = row["startup"]

    wd.step("construct (weights + self-tests)")
    t0 = time.time()
    eng = Engine(ecfg, rank, world, log=log)
    S["construct_s"] = round(time.time() - t0, 1)
    eng.progress = lambda name: wd.step(f"warm region {name}")
    t0 = time.time()
    failed = []
    eng.warmup(profile.warmup_shapes(32),
               log=lambda *m: (failed.append(m) if " FAILED (" in " ".join(map(str, m)) else None, log(*m)))
    if failed:
        raise RuntimeError(f"warm-up failed: {failed}")
    eng.warm_copy()
    eng.warm_host()
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    S["warm_s"] = round(time.time() - t0, 1)
    eng.progress = None
    host = eng.host
    assert host is not None, "the probe writes KV blocks through the host tier's scatter region"
    h2d0, host_h2d0 = eng._h2d, host._h2d

    def dev_i64(v):
        return torch.tensor(v, dtype=torch.int64).to(eng.dev)

    # ---------------------------------------------------------------- probe programs (warmed ones + one gather)
    regs = eng.regions(("decode", 1))
    outs = [(i, nm) for i, r in enumerate(regs) for nm in r.outputs]
    S["decode_outputs"] = outs
    C = host.chunk
    n_local = host.kv_pools[0].shape[0]
    kv_idx = []
    for i in range(0, n_local, C):
        idx = list(range(i, min(i + C, n_local)))
        idx += [idx[-1]] * (C - len(idx))  # repeated writes of the last block's own row: same bytes
        kv_idx.append((i, dev_i64(idx)))
    slot_idx = [dev_i64([s]) for s in range(ecfg.num_slots)]
    bank_idx = [dev_i64([e]) for e in range(ecfg.snapshot_bank)] if eng._bank_pools else []
    null_idx = dev_i64([0])
    zrows = torch.zeros((C, host.unit_elems), dtype=torch.bfloat16).to(eng.dev)
    gather1 = rt.compile(kv_gather)  # its own compiled object at block idx [1] (the host tier's runs [64])
    dts = sorted({p.dtype for p in eng._slot_pools.values()}, key=str)
    gkeys = [[k for k in host.keys if eng._slot_pools[k].dtype == dt] for dt in dts]  # host_kv._group_by_dtype order
    S["state_keys"] = [k for g in gkeys for k in g]
    if leader:
        log(f"decode outputs {len(outs)}; KV unit {host.unit_bytes} B x {len(host.kv_pools)} pools x {n_local} local "
            f"blocks; state {host.state_bytes} B per slot in {len(S['state_keys'])} pools")

    def wait_all(outs_):
        for o in outs_:
            rt.wait(o)

    def fill_kv(rows_fn):
        res = []
        for j, (i, idx) in enumerate(kv_idx):
            res.append(host._scatter(host.kv_pools, idx, rows_fn(j)))
            if len(res) >= 8:
                wait_all(res)
                res = []
        wait_all(res)

    def garbage_kv(seed):
        g = torch.Generator().manual_seed(seed)
        bufs = [torch.randn((C, host.unit_elems), generator=g).to(torch.bfloat16).to(eng.dev) for _ in range(3)]
        fill_kv(lambda j: bufs[j % 3])
        bufs.clear()

    def zero_state():
        wait_all([eng._reset(eng._slot_pools, i) for i in slot_idx])
        if bank_idx:
            wait_all([eng._to_bank(eng._slot_pools, eng._bank_pools, slot_idx[0], e) for e in bank_idx])

    def garbage_state(seed):
        g = torch.Generator().manual_seed(seed)
        for i in slot_idx:
            flats = [torch.randn(sum(p[0].numel() for p in grp), generator=g).to(grp[0].dtype).to(eng.dev)
                     for grp in host.slot_groups]
            rt.wait(host._sscatter(host.slot_groups, i, flats))
        if bank_idx:
            wait_all([eng._to_bank(eng._slot_pools, eng._bank_pools, slot_idx[1 + k % (len(slot_idx) - 1)], e)
                      for k, e in enumerate(bank_idx)])

    def prepare(kind, tag):
        wd.step(f"prepare {kind} before {tag}")
        t = time.time()
        if kind == "zero":
            fill_kv(lambda j: zrows)
            zero_state()
        elif kind == "garbage":
            garbage_kv(4901)
            garbage_state(4902)
        return round(time.time() - t, 2)

    def null_digest():
        return tensor_digest(gather1(host.kv_pools, null_idx).cpu())

    def state_digests(slot):
        flats = host._sgather(host.slot_groups, h2d0(torch.tensor([slot], dtype=torch.int64)))
        out = []
        for f, grp, keys in zip(flats, host.slot_groups, gkeys):
            c = f.cpu()
            off = 0
            for p in grp:
                w = p[0].numel()
                out.append(tensor_digest(c[off:off + w], 6))
                off += w
        return out

    wd.step("probe programs (one gather compile)")
    t0 = time.time()
    S["null_at_start"] = null_digest()
    S["prepare_start_s"] = prepare("zero", "start")
    S["probe_setup_s"] = round(time.time() - t0, 1)
    scripts = {"greedy": Script(), "oracle": OracleScript()}
    scripts["sampled"] = scripts["greedy"]
    temps = {k: r["temperature"] for k, r in scripts["greedy"].recs.items()}  # the script's own (1.0)
    S["oracle_jobs"] = len(scripts["oracle"].jobs)
    barrier()
    gc.collect()
    gc.freeze()
    saved_allocs = [snap_obj(al) for al in eng.state.allocs]
    saved_host = snap_obj(host, skip=("_hold",))
    saved_stats = dict(eng.stats)

    # ---------------------------------------------------------------- MoE row masks: the fix and the parent's
    cur = {}
    live0 = eng._moe_live

    def live_fix(live, n, phase):
        cur["masked_rows"] = cur.get("masked_rows", 0) + sum(n - (n if v is True else int(v)) for v in live)
        return live0(live, n, phase)

    def live_old(live, n, phase):
        """The parent: a busy group's pad tail and every decode row routed (only idle prefill groups masked)."""
        pre = phase in ("prefill", "mtp_prefill")
        return live_fix([n if v else 0 for v in live] if pre else [n] * len(live), n, phase)

    # ---------------------------------------------------------------- instrumentation (every rank)
    dev_src = {}  # id(device copy) -> digest of its CPU source (this step's copies)

    def sn():
        return cur["sched"].step_no if "sched" in cur else 0

    pre_inputs = eng._prefill_inputs

    def prefill_inputs(item, *x, **kw):
        if "rows" in cur and item is not None:
            r = cur["rows"][sn()]
            r["n_pre"] = len(item[1])
            r["pre_row"] = (item[0].rid, item[0].seq_len + len(item[1]))
            r["pre_slot"] = item[0].slot
        return pre_inputs(item, *x, **kw)

    eng._prefill_inputs = prefill_inputs
    dec_inputs = eng._decode_inputs

    def decode_inputs(rows, *x, **kw):
        if "rows" in cur:
            cur["rows"][sn()]["dec_rows"] = [(r.rid, r.seq_len, r.slot) for r, _ in rows]
        return dec_inputs(rows, *x, **kw)

    eng._decode_inputs = decode_inputs
    envstep = {}
    rr = eng.run_regions

    def run_regions(key, inputs, *x, **kw):
        if "rows" not in cur:
            return rr(key, inputs, *x, **kw)
        s = sn()
        r = cur["rows"][s]
        if key[0] == "decode":
            r["B"] = int(inputs["ids"].shape[0])
            r["Cd"] = int(inputs["block_tables"].shape[-1]) * 32 * eng.kv_shards
            if leader and cur["dump"]:
                kw["keep"] = True
        elif key[0] == "prefill":
            r["T"] = int(inputs["positions"].shape[0])
            r["Cp"] = int(inputs["block_table"].shape[-1]) * 32 * eng.kv_shards
        r.setdefault("t_first", time.perf_counter() - cur["t0"])
        env = rr(key, inputs, *x, **kw)
        envstep[id(env)] = (s, key[0], dict(inputs))
        return env

    eng.run_regions = run_regions
    fin = eng._finish

    def readback(s, ph, inputs):
        """Every step input that came through a host -> device copy: its device bytes now against its source."""
        n = 0
        for k, t in inputs.items():
            want = dev_src.get(id(t)) if isinstance(t, torch.Tensor) else None
            if want is None:
                continue
            n += 1
            got = tensor_digest(t.cpu())
            if got != want:
                cur["readback_bad"].append([s, ph, k])
        cur["readback_n"] += n

    def dump(env, s, r):
        n = len(r.get("dec_rows", []))
        B = r["B"]
        dig = []
        for _, nm in outs:
            t = env.get(nm)
            if not isinstance(t, torch.Tensor) or t.numel() * t.element_size() > (64 << 20):
                dig.append("-")
                continue
            c = t.cpu()
            dig.append(tensor_digest(c[:n] if (c.dim() and c.shape[0] == B) else c))
        cur["regions"][s] = dig
        cur["null"][s] = null_digest()

    def finish(env, out_name, *x, **kw):
        ids = fin(env, out_name, *x, **kw)
        if "rows" not in cur:
            return ids
        s, ph, inputs = envstep.pop(id(env), (sn(), "?", {}))
        r = cur["rows"][s]
        flat = ids.reshape(-1)
        if not cur["lean"]:
            readback(s, ph, inputs)
        if ph == "decode":
            rows_ = [(rid, pos) for rid, pos, _ in r.get("dec_rows", [])]
            cur["real"][f"{s}:decode"] = flat[:len(rows_)].tolist()
            if leader and cur["dump"]:
                dump(env, s, r)
        else:
            rows_ = [tuple(r["pre_row"])] if "pre_row" in r else []
            cur["real"][f"{s}:prefill"] = flat[:len(rows_)].tolist()
        forced = [forced_id(rid, pos) for rid, pos in rows_]
        if forced:
            ids = ids.clone()
            ids.view(-1)[:len(forced)] = torch.tensor(forced, dtype=ids.dtype)
        return ids

    eng._finish = finish

    def digest_h2d(t, copy=h2d0):
        c = t.detach().contiguous()
        d = tensor_digest(c)
        cur["hashes"][sn()].append(f"{c.dtype}{list(c.shape)}" + d)
        out = copy(t)
        dev_src[id(out)] = d
        return out

    def states_after(s):
        """Rank 0, full passes: per-pool digests of every slot step s touched (its prefill row's, its decode rows')."""
        if cur.get("lean", True) or not (leader and WINDOW_STATE[0] <= s < WINDOW_STATE[1]):
            return
        r = cur["rows"].get(s, {})
        slots = ([r["pre_slot"]] if "pre_slot" in r else []) + [x[2] for x in r.get("dec_rows", [])]
        if slots:
            cur["states"][s] = {str(sl): state_digests(sl) for sl in dict.fromkeys(slots)}

    def oracle_rows(script, rows, real):
        """Each S4 request's emitted id: its final chunk's real id (pre_row ends at the prompt's length)."""
        by_rid = {rid: k for k, rid in script.rid.items()}
        got = {}
        for s, r in rows.items():
            if "pre_row" not in r or f"{s}:prefill" not in real:
                continue
            rid, end = r["pre_row"]
            k = by_rid.get(rid)
            if k is not None and end == len(script.recs[k]["prompt"]):
                got[k] = real[f"{s}:prefill"][0]
        return [dict(j, got=got.get(j["key"])) for j in script.jobs]

    # ---------------------------------------------------------------- passes
    for name, prep, mode, load, lean in ARMS:
        if prep is not None:
            row["passes"].setdefault("_prepare_s", {})[name] = prepare(prep, name)
        script = scripts[load]
        if load != "oracle":
            for k, rec in script.recs.items():
                rec["temperature"] = 0.0 if load == "greedy" else temps[k]
        if leader:
            script.encode()
        barrier()
        wd.step(f"pass {name} reset")
        for al, sv in zip(eng.state.allocs, saved_allocs):
            restore_obj(al, sv)
        restore_obj(host, saved_host)
        host._hold = []
        eng.stats.clear()
        eng.stats.update(saved_stats)
        eng.forwards = []
        script.reset()
        envstep.clear()
        dev_src.clear()
        eng._moe_live = live_old if mode == "old" else live_fix
        sched = R.make_scheduler(profile, eng, ecfg, block=32, emit=None, trace=False)
        inbox = queue.Queue() if leader else None
        exch = R.RecordExchange(leader, inbox)
        rows = defaultdict(dict)
        cur.update(sched=sched, rows=rows, t0=time.perf_counter(), real={}, dump=not lean, lean=lean,
                   hashes=defaultdict(list), regions={}, null={}, states={}, name=name, readback_bad=[],
                   readback_n=0, masked_rows=0)
        eng._h2d = digest_h2d
        host._h2d = lambda t: digest_h2d(t, host_h2d0)  # host-tier fills / state restores are inputs too

        def exchange(idle):
            n = sched.step_no + 1
            states_after(n - 1)
            dev_src.clear()
            wd.step(f"pass {name} step {n}")
            for rid, key in script.step(n, sched.live):
                if leader:
                    inbox.put(script.raw(rid, key))
            return exch.exchange(idle)

        barrier()
        t_start = time.perf_counter()
        while not (script.done(sched.step_no, sched.live) and sched.idle()):
            sched.step(exchange(sched.idle()))
        states_after(sched.step_no)
        wall = time.perf_counter() - t_start
        eng._h2d = h2d0
        del host._h2d
        res = dict(wall_s=round(wall, 2), steps=sched.step_no, prep=prep, mode=mode, load=load, lean=lean,
                   masked_rows=cur["masked_rows"], real=dict(cur["real"]),
                   hashes={str(s): hashlib.sha256("|".join(sorted(v)).encode()).hexdigest()[:24] + f"/{len(v)}"
                           for s, v in sorted(cur["hashes"].items())},
                   readback=dict(n=cur["readback_n"], bad=len(cur["readback_bad"]), first=cur["readback_bad"][:12]))
        if load == "oracle":
            res["oracle"] = oracle_rows(script, rows, cur["real"])
        if leader:
            res.update(regions={str(k): v for k, v in cur["regions"].items()},
                       null={str(k): v for k, v in cur["null"].items()},
                       states={str(k): v for k, v in cur["states"].items()},
                       rows={str(s): {k: v for k, v in r.items() if k in ("B", "Cd", "T", "Cp", "n_pre", "dec_rows",
                                                                          "pre_row", "pre_slot", "t_first")}
                             for s, r in sorted(rows.items())})
            log(f"PASS {a.proc} {name}: {res['steps']} steps in {res['wall_s']} s (prep={prep}, mask={mode}, "
                f"{load}, lean={lean}); masked MoE rows {res['masked_rows']}; input read-back "
                f"{res['readback']['bad']} bad of {res['readback']['n']}")
        for k in ("sched", "rows", "hashes", "real", "regions", "null", "states"):
            cur.pop(k, None)
        row["passes"][name] = res
        barrier()
    eng._moe_live = live0
    wd.step("done")
    Path(f"{a.row_file}.r{rank}").write_text(json.dumps(row, default=str))
    barrier()


def run_proc(a) -> int:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import spawn
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    import merlin

    assert Path(merlin.__file__).resolve().is_relative_to(ROOT), (merlin.__file__, ROOT)
    profile = PROFILES["AGENTX_2CHIP"]
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0]) + 60 * a.index}"
    print(f"process {a.proc}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}", flush=True)
    return spawn(rank_main, cores, free_port(), a)


# ---------------------------------------------------------------------------------------------------- summary
def compare(x: dict, y: dict, kinds: dict, outs: list, keys: list) -> dict:
    """Two passes (rank 0 rows) -> inputs, ids, decode region outputs, per-pool state, NULL block."""
    out = {}
    hx, hy = x["hashes"], y["hashes"]
    out["inputs_equal"] = hx == hy
    out["inputs_first_diff"] = next((k for k in sorted(set(hx) | set(hy), key=int) if hx.get(k) != hy.get(k)), None)
    n = mis = 0
    by = defaultdict(lambda: [0, 0])
    first_id = None
    for k in sorted(x["real"], key=lambda k: int(k.split(":")[0])):
        u, w = x["real"][k], y["real"].get(k)
        if w is None:
            continue
        st, ph = k.split(":")
        m = sum(p != q for p, q in zip(u, w)) + abs(len(u) - len(w))
        n += len(u)
        mis += m
        if m and first_id is None:
            first_id = k
        kk = f"{kinds.get(int(st), '?')} [{ph}]"
        by[kk][0] += m
        by[kk][1] += len(u)
    missing = len(set(x["real"]) ^ set(y["real"]))
    out["ids"] = dict(tokens=n, mismatched=mis + missing, rate=round(mis / n, 4) if n else None, first=first_id,
                      missing=missing, by_kind={k: v for k, v in sorted(by.items()) if v[0]})
    rx, ry = x.get("regions", {}), y.get("regions", {})
    steps = sorted(set(rx) & set(ry), key=int)
    hist, first, nd = Counter(), None, 0
    for s in steps:
        j = next((j for j, (p, q) in enumerate(zip(rx[s], ry[s])) if p != q), None)
        if j is None:
            continue
        nd += 1
        hist[f"{outs[j][0]}:{outs[j][1]}"] += 1
        if first is None:
            first = dict(step=int(s), region=outs[j][0], name=outs[j][1],
                         also=[outs[i][1] for i, (p, q) in enumerate(zip(rx[s], ry[s])) if p != q][:8])
    out["regions"] = dict(decode_steps=len(steps), differing=nd, first=first, histogram=dict(hist.most_common(8)))
    sx, sy = x.get("states", {}), y.get("states", {})
    ss = sorted(set(sx) & set(sy), key=int)
    sfirst, sd = None, 0
    for s in ss:
        for sl in sorted(set(sx[s]) & set(sy[s]), key=int):
            dk = [keys[i] for i, (p, q) in enumerate(zip(sx[s][sl], sy[s][sl])) if p != q]
            if not dk:
                continue
            sd += 1
            if sfirst is None:
                r = x.get("rows", {}).get(s, {})
                role = "prefill" if r.get("pre_slot") == int(sl) else "decode"
                sfirst = dict(step=int(s), slot=int(sl), role=role, kind=kinds.get(int(s), "?"), n_pre=r.get("n_pre"),
                              n_pools=len(dk), pools=sorted(dk, key=lambda k: (int(k.split(".L")[1]), k))[:10])
    out["state"] = dict(steps=len(ss), differing_slot_steps=sd, first=sfirst)
    nx, ny = x.get("null", {}), y.get("null", {})
    ndf = [s for s in sorted(set(nx) & set(ny), key=int) if nx[s] != ny[s]]
    out["null"] = dict(steps=len(set(nx) & set(ny)), differing=len(ndf), first=ndf[0] if ndf else None)
    return out


def summarize(res: dict) -> int:
    P = res["procs"]
    r0 = {p: P[p]["ranks"]["0"] for p in P}
    st0 = r0["p1"]["startup"]
    outs, keys = [tuple(o) for o in st0["decode_outputs"]], st0["state_keys"]
    kinds = {x["step"]: x["kind"] for x in step_table(
        {"rows": {k: dict(v, t_first=v.get("t_first", 0.0)) for k, v in r0["p1"]["passes"]["F1"]["rows"].items()}},
        None)}
    for p in P:  # every rank: the device copies of the step inputs
        for rk, rw in sorted(P[p]["ranks"].items(), key=lambda kv: int(kv[0])):
            for nm, x in rw["passes"].items():
                if not nm.startswith("_") and x["readback"]["bad"]:
                    print(f"READBACK {p}.{nm} rank {rk}: {x['readback']['bad']} of {x['readback']['n']} step inputs "
                          f"differ on the device from their CPU source; first {x['readback']['first']}", flush=True)
    passes = [(p, nm, x) for p in P for rw in P[p]["ranks"].values() for nm, x in rw["passes"].items()
              if not nm.startswith("_")]
    rb = sum(x["readback"]["bad"] for _, _, x in passes)
    print(f"READBACK all: {rb} of {sum(x['readback']['n'] for _, _, x in passes)} device step inputs differ from "
          "their CPU source", flush=True)
    for p in P:
        for nm, x in r0[p]["passes"].items():
            if not nm.startswith("_"):
                print(f"MASK {p}.{nm}: mask {x['mode']}, {x['load']}, {x['steps']} steps in {x['wall_s']} s, "
                      f"{x['masked_rows']} padded MoE rows masked", flush=True)
    pairs = []
    for p in P:
        pairs += [(f"{p}.O1", f"{p}.O2", "control, parent numerics: zeroed vs dirty start"),
                  (f"{p}.F1", f"{p}.F2", "fix: zeroed vs dirty start"),
                  (f"{p}.F1", f"{p}.F3", "fix: zeroed vs random KV / state / bank"),
                  (f"{p}.L1", f"{p}.L2", "fix, lean: zeroed vs dirty start"),
                  (f"{p}.F1", f"{p}.L1", "fix: instrumented vs lean"),
                  (f"{p}.S1", f"{p}.S2", "fix, sampled: zeroed vs dirty start"),
                  (f"{p}.O1", f"{p}.F1", "parent vs fix numerics")]
    if "p2" in P:
        for nm, _, _, load, _ in ARMS:
            if load != "oracle":
                pairs.append((f"p1.{nm}", f"p2.{nm}", "two fresh processes, identical history"))
    out = {}
    for x, y, what in pairs:
        (px, nx), (py, ny) = x.split("."), y.split(".")
        if nx not in r0[px]["passes"] or ny not in r0[py]["passes"]:
            continue
        c = compare(r0[px]["passes"][nx], r0[py]["passes"][ny], kinds, outs, keys)
        out[f"{x}~{y}"] = dict(what=what, **c)
        eq = "equal" if c["inputs_equal"] else f"DIFFER from step {c['inputs_first_diff']}"
        print(f"INPUTS {x}~{y} ({what}): {eq}", flush=True)
        print(f"IDS {x}~{y}: {c['ids']['mismatched']} of {c['ids']['tokens']} ids differ (first {c['ids']['first']}, "
              f"missing {c['ids']['missing']}) {json.dumps(c['ids']['by_kind'])}", flush=True)
        if c["regions"]["decode_steps"]:
            print(f"REGIONS {x}~{y}: {c['regions']['differing']} of {c['regions']['decode_steps']} decode steps differ;"
                  f" first {json.dumps(c['regions']['first'])}; histogram {json.dumps(c['regions']['histogram'])}",
                  flush=True)
        if c["state"]["steps"]:
            print(f"STATE {x}~{y}: {json.dumps(c['state'])}", flush=True)
        if c["null"]["steps"]:
            print(f"NULL {x}~{y}: {json.dumps(c['null'])}", flush=True)
    oracle = {}
    for p in P:
        for nm in ("QO", "QF"):
            if nm in r0[p]["passes"]:
                oracle[f"{p}.{nm}"] = g = grade(r0[p]["passes"][nm]["oracle"])
                print(f"ORACLE {p}.{nm}: {json.dumps(g)}", flush=True)
        if "QO" in r0[p]["passes"] and "QF" in r0[p]["passes"]:
            a_, b_ = r0[p]["passes"]["QO"]["oracle"], r0[p]["passes"]["QF"]["oracle"]
            ch = [dict(name=u["name"], position=u["position"], margin=u["margin"], want=u["want"], old=u["got"],
                       fix=v["got"]) for u, v in zip(a_, b_) if u["got"] != v["got"]]
            oracle[f"{p}.QO~QF"] = ch
            print(f"ORACLE {p}.QO~QF: {len(ch)} of {len(a_)} positions changed by the fix: {json.dumps(ch[:12])}",
                  flush=True)
    if all(f"{p}.QF" in oracle for p in ("p1", "p2")):
        d = [u["key"] for u, v in zip(r0["p1"]["passes"]["QF"]["oracle"], r0["p2"]["passes"]["QF"]["oracle"])
             if u["got"] != v["got"]]
        oracle["p1.QF~p2.QF"] = d
        print(f"ORACLE p1.QF~p2.QF: {len(d)} positions differ between the processes {d[:12]}", flush=True)
    for p in P:
        for rk in P[p]["ranks"]:
            for nm in r0[p]["passes"]:
                if nm.startswith("_"):
                    continue
                if P[p]["ranks"][rk]["passes"][nm]["real"] != r0[p]["passes"][nm]["real"]:
                    print(f"RANKS {p}.{nm}: rank {rk} read back other ids than rank 0", flush=True)
        st = r0[p]["startup"]
        print(f"STARTUP {p}: construct {st.get('construct_s')} s, warm {st.get('warm_s')} s, prepare "
              f"{json.dumps(r0[p]['passes'].get('_prepare_s'))}", flush=True)
    res["compare"], res["oracle"] = out, oracle

    def eq(k):
        c = out.get(k)
        return None if c is None else (c["ids"]["mismatched"] == 0 and c["regions"]["differing"] == 0 and
                                       c["state"]["differing_slot_steps"] == 0)

    fixed_in = [f"{p}.{x}~{p}.{y}" for p in P for x, y in (("F1", "F2"), ("F1", "F3"), ("L1", "L2"), ("F1", "L1"),
                                                             ("S1", "S2"))]
    fixed_x = [f"p1.{nm}~p2.{nm}" for nm in ("F1", "F2", "F3", "L1", "L2", "S1", "S2")]
    v = dict(readback_bad=rb, control_stale=eq("p1.O1~p1.O2") is False, control_drift=eq("p1.O1~p2.O1") is False,
             fix_in_process={k: eq(k) for k in fixed_in}, fix_across_processes={k: eq(k) for k in fixed_x},
             oracle={k: (g["passed"], g["strong_misses"], g["clear_agreement"]) for k, g in oracle.items()
                     if isinstance(g, dict)},
             oracle_changed={k: len(c) for k, c in oracle.items() if k.endswith("QO~QF")},
             oracle_cross=len(oracle["p1.QF~p2.QF"]) if "p1.QF~p2.QF" in oracle else None)
    v["fixed"] = (all(v["fix_in_process"].values()) and all(x is not False for x in v["fix_across_processes"].values())
                  and v["oracle_cross"] in (0, None))
    print(f"VERDICT {json.dumps(v)}", flush=True)
    res["verdict"] = v
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--proc-of", default=None, help=argparse.SUPPRESS)  # child mode: name:index:row_file
    a = ap.parse_args()
    if a.proc_of:
        a.proc, idx, a.row_file = a.proc_of.split(":", 2)
        a.index = int(idx)
        return run_proc(a)
    assert len(list(ORACLE_DIR.glob("*.json"))) == 5, ORACLE_DIR
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows_dir = Path(tempfile.mkdtemp(prefix="pds-rows-"))  # per-rank rows: not artifacts
    res = dict(procs={}, args=vars(a))
    path = out / "probe_decode_stale.json"
    rc = 0
    for j in range(a.procs):
        name = f"p{j + 1}"
        row_file = rows_dir / f"probe_{name}.json"
        t = time.time()
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--model-dir", a.model_dir, "--stall-s",
               str(a.stall_s), "--proc-of", f"{name}:{j}:{row_file}"]
        rc = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                            cwd=tempfile.mkdtemp(prefix=f"pds-{name}-")).returncode
        print(f"process {name} {'ok' if rc == 0 else f'FAILED (exit {rc})'} after {time.time() - t:.0f}s", flush=True)
        ranks = {f.name.rsplit(".r", 1)[1]: json.loads(f.read_text())
                 for f in sorted(rows_dir.glob(f"probe_{name}.json.r*"))}
        res["procs"][name] = dict(rc=rc, wall_s=round(time.time() - t), ranks=ranks)
        if rc:
            break
    if not rc:
        summarize(res)
    # artifacts: the comparison and verdict, rank 0's per-pass ids (no digest tables)
    slim = dict(args=res["args"], verdict=res.get("verdict"), compare=res.get("compare"), oracle=res.get("oracle"),
                procs={p: dict(rc=v["rc"], wall_s=v["wall_s"],
                               startup=v["ranks"].get("0", {}).get("startup"),
                               passes={nm: {k: x for k, x in pv.items() if k in ("wall_s", "steps", "prep", "mode",
                                                                                "load", "lean", "masked_rows",
                                                                                "readback", "real", "oracle")}
                                       for nm, pv in v["ranks"].get("0", {}).get("passes", {}).items()
                                       if not nm.startswith("_")})
                       for p, v in res["procs"].items()})
    path.write_text(json.dumps(slim))
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
