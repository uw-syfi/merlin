"""The AGENTX_2CHIP engine with the sharded QSA decode kernels ("qsa": the profile's impls, `AGENTX_2CHIP_IMPLS`) vs the
ported decode path ("ported": the same with qsa_decode_select / qsa_decode_scores / qsa_decode_attn at their
DEFAULT_IMPLS values), on the real checkpoint, 8 ranks on the job's cores:

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_engine --impls ported,qsa

One process group per impl set, in turn (each loads the weights; NEURON_RT_ROOT_COMM_ID from the first core, as the
service sets it):
  startup    Engine construction: "qsa" runs `qsa_sharded.decode_self_test` on every rank (largest decode shape, on a
             QSA layer's own pools); its statistics from rank 0. A failure prints both sides and the rank exits
             non-zero. The driver's tensor bytes of each rank's core (sysfs, engine/dryrun.py) right before and after
             the self-test, and after construction and every stage.
  agreement  greedy decode, prompts prefilled at the profile's granularity in 512-token chunks, then --steps decode
             steps forced to C = 16384 (the sparse regime: short prompts alone would decode at C = 2048, the dense
             regime, where no decode kernel runs): long_b16 (16 rows of a ~4k-token record list and one question each: > 512 visible
             groups, so the top-512 drops groups), short_b16 (16 short chat prompts) and, after the timing, short_b1
             (one short chat prompt, B = 1). Per step and row the top-2 logits from the engine's debug head, for the
             margin at a divergence.
  timing     B = --B rows at position C - 1 (C = --ctx) sharing one block table (free blocks reused, shard-aligned),
             --warm + --iters steps (wall p50), then --prof steps under the NRT system profile on rank 0
             (system_profile only): device ms per region in launch order and per region class.
The parent compares the impl sets: per agreement set and row the equal prefix, the first divergence and the ported
run's top-1 / top-2 margin there; per region the device ms. Outputs under $VIBESYS_ARTIFACTS_DIR (else --out-dir):
run_<impl>.json, summary.json, kernels.json (SHA-256 of every NKI kernel module, the cache-key module and
qsa_sharded.py). A watchdog exits a rank with 124 and its stage when it makes no progress for --stall seconds.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

DECODE_KNOBS = ("qsa_decode_select", "qsa_decode_scores", "qsa_decode_attn")
AGREE_C = 16384
PREFILL_CHUNK = 512  # prompt chunk: a 2048-token prefill did not fit beside the profile's full QSA pool (j92)
SHORT = (
    "What is the capital of France? Answer in one word, then explain why in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain why the sky is blue to a ten-year-old, in a short paragraph.",
    "List the planets of the solar system in order from the sun, with one fact about each.",
    "Translate 'The weather is lovely today, let us walk to the harbour' into German and Spanish.",
    "What are three differences between TCP and UDP? Use a numbered list.",
    "Summarize the plot of Romeo and Juliet in four sentences.",
    "Give me a recipe for a simple tomato soup with a list of ingredients.",
    "Why do leaves change colour in autumn? Explain the chemistry briefly.",
    "Write a haiku about a lighthouse in a storm.",
    "How does binary search work? Describe the algorithm and its running time.",
    "Name five prime numbers greater than 100 and show how you checked one of them.",
    "What causes the tides on Earth? Mention the moon and the sun.",
    "Write a short SQL query that returns the ten most recent orders from a table named orders.",
    "Describe the water cycle in five steps.",
    "What is the difference between a virus and a bacterium? Answer in a short paragraph.",
)
COLORS = ("red", "blue", "green", "golden", "silver", "black", "white", "orange", "violet", "grey")
ANIMALS = ("fox", "heron", "otter", "badger", "falcon", "lynx", "tortoise", "salmon", "raven", "bison", "hare", "moth")
CITIES = ("Kelm", "Orvel", "Zarn", "Pellan", "Durrow", "Vask", "Ithe", "Morrin", "Tashkel", "Brena", "Quell", "Sorr")


def long_prompts(n: int = 16, records: int = 150) -> list[str]:
    """A fixed record list (~3k tokens) and one retrieval question per row (a different record each)."""
    rng = random.Random(7)
    recs = [(rng.choice(COLORS), rng.choice(ANIMALS), rng.choice(CITIES), rng.randint(20, 900), rng.randint(1950, 2020))
            for _ in range(records)]
    doc = "\n".join(f"Record {i}: the {c} {a} of {t} weighs {w} kilograms and was born in {y}."
                    for i, (c, a, t, w, y) in enumerate(recs))
    out = []
    for b in range(n):
        j = (37 * b + 11) % records
        c, a, t, _, _ = recs[j]
        out.append(f"{doc}\n\nIn record {j}, how much does the {c} {a} of {t} weigh, and in which year was it born? "
                   "Answer in one sentence.")
    return out


def prompt_ids(model_dir: str, texts) -> list[list[int]]:
    """Qwen chat format (non-thinking turn) through the checkpoint's tokenizer."""
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    tok = load_tokenizer(model_dir)
    fmt = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return [tok.encode(fmt.format(t)).ids for t in texts]


def kernel_sha() -> dict:
    ops = Path(__file__).resolve().parent.parent / "ops"
    files = sorted(ops.glob("*_nki.py")) + [ops / "qsa_sharded.py", ops.parent / "nki_cache_key.py"]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


class Watchdog:
    """Exits the process (124) when beat() was not called for `stall` seconds (a stage may set a longer limit until
    the next beat), printing the last stage."""

    def __init__(self, stall: float, log):
        import threading

        self.stall, self.log, self.stage, self.t, self.limit = stall, log, "start", time.time(), stall
        threading.Thread(target=self._run, daemon=True).start()

    def beat(self, stage: str | None = None, limit: float | None = None):
        self.t, self.limit = time.time(), limit or self.stall
        if stage is not None:
            self.stage = stage

    def _run(self):
        while True:
            time.sleep(5)
            if time.time() - self.t > self.limit:
                self.log(f"WATCHDOG: no progress for {time.time() - self.t:.0f}s at stage {self.stage!r}; exiting")
                os._exit(124)


def region_class(r) -> str:
    kinds = set(r.kinds)
    if any(k.endswith("_front") for k in kinds):
        return "qsa_front"
    if any(k.endswith("_back") for k in kinds):
        return "qsa_back"
    if any(k.startswith("gdn") for k in kinds):
        return "gdn_layer"
    if "embed" in kinds:
        return "embed"
    return "head"


def rank_main(rank, world, a):
    import numpy as np
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import detect_core, device_memory
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = logger(rank)
    wd = Watchdog(a.stall, log)
    out_dir = Path(a.out_dir)
    kw = PROFILES[a.profile].engine_kwargs()
    if a.impl == "ported":
        kw["impls"] = dict(kw["impls"], **{k: DEFAULT_IMPLS[k] for k in DECODE_KNOBS})
    ecfg = EngineConfig(**kw)
    rec = dict(impl=a.impl, decode_impls={k: ecfg.impls[k] for k in DECODE_KNOBS}, granularity=ecfg.granularity,
               num_blocks=ecfg.num_blocks)
    short, long_ = prompt_ids(ecfg.model_dir, SHORT), prompt_ids(ecfg.model_dir, long_prompts())

    def gather(x):
        objs = [None] * world
        dist.all_gather_object(objs, x)
        return objs

    # driver tensor bytes of this rank's core (sysfs; the core found by a probe, engine/dryrun.py)
    core = detect_core(rt.device(0), rank, world, barrier)
    mem = {}

    def tensors(tag):
        gc.collect()
        mem[tag] = None if core is None else sum(r.get("tensors", 0) for r in device_memory(core).values())

    tensors("before_construct")
    st_test = SH.decode_self_test

    def measured_self_test(*args, **kw):  # the engine's call, bracketed by tensor-byte reads
        tensors("before_self_test")
        out = st_test(*args, **kw)
        tensors("after_self_test")
        return out

    SH.decode_self_test = measured_self_test
    # weights + the startup self-tests (their first compiles) report no progress until the engine is up
    wd.beat("construct (weights, startup self-tests)", limit=a.construct_stall)
    t0 = time.time()
    try:
        eng = Engine(ecfg, rank, world, log=log)
    except Exception as e:
        (out_dir / f"construct_failed_{a.impl}_r{rank}.json").write_text(json.dumps(
            dict(error=str(e)[:8000], self_test_passed=getattr(e, "self_test_stats", None))))
        raise
    eng.progress = lambda name: wd.beat()
    rec["construct_s"] = round(time.time() - t0, 1)
    tensors("after_construct")
    st = gather(eng.qsa_decode_self_test)
    rec["self_test"] = dict(ranks_passed=sum(s is not None for s in st), rank0=st[0],
                            expected=ecfg.sharded_decode_kernels)
    key = ("decode", 1)

    def save(stage):
        """Per stage: every rank's tensor bytes; rank 0 rewrites run_<impl>.json (a later failure keeps the rest)."""
        tensors(f"after_{stage}")
        allm = gather(dict(mem, core=core))
        if rank == 0:
            d = [m.get("after_self_test", 0) - m.get("before_self_test", 0)
                 for m in allm if m.get("before_self_test") is not None and m["after_self_test"] is not None]
            rec["tensor_bytes"] = dict(per_rank=allm, self_test_delta=d)
            (out_dir / f"run_{a.impl}.json").write_text(json.dumps(rec))

    def top2(env, n_real: int):
        """Per real row: the global top-2 (logit, id) from the last layer's streams (engine debug head, this rank's
        vocab shard, shards gathered over the TP group on the host)."""
        rows = torch.arange(n_real, dtype=torch.int64).to(eng.dev)
        lg = eng._dbg(env[eng.last_layer], eng.static_env["w.final_hc"], eng.static_env["w.head"], rows,
                      eng.cfg.rms_norm_eps, eng.cfg.hc_count).float().cpu().contiguous()
        parts = [torch.empty_like(lg) for _ in range(ecfg.tp)]
        dist.all_gather(parts, lg, group=eng._tpg)
        v, i = torch.topk(torch.cat(parts, dim=1), 2, dim=1)
        return [[[round(float(x), 4), int(j)] for x, j in zip(v[b], i[b])] for b in range(n_real)]

    save("construct")

    def agreement(name, prompts, B):
        wd.beat(f"agreement {name} prefill")
        reqs = [eng.new_request(group=0) for _ in prompts]
        toks, tops = [[] for _ in prompts], [[] for _ in prompts]
        for r, p, tk in zip(reqs, prompts, toks):
            tk.append(int(eng.prefill(r, p, chunk=PREFILL_CHUNK)[0]))
        al = eng.state.allocs[0]
        for s in range(a.steps):
            wd.beat(f"agreement {name} step {s}")
            eng._hold = []
            for r in reqs:
                al.ensure_blocks(r, r.seq_len + 1)
                al.assert_writable(r, r.seq_len, r.seq_len + 1)
            env = eng.run_regions(key, eng._decode_inputs([(r, [r.next_tok]) for r in reqs], B, 1, AGREE_C),
                                  keep=True)
            ids = eng._group_ids(eng._finish(env, "next_ids", B=B, rows=B, C=AGREE_C))[0]
            top = top2(env, len(reqs))
            del env
            for b, r in enumerate(reqs):
                al.advance(r, [r.next_tok])
                r.next_tok = int(ids[b])
                toks[b].append(int(ids[b]))
                tops[b].append(top[b])
        for r in reqs:
            eng.release(r)
        rec.setdefault("agreement", {})[name] = dict(B=B, prompt_lens=[len(p) for p in prompts], tokens=toks,
                                                     top2=tops)
        log(f"[{a.impl}] {name}: {[t[:10] for t in toks[:2]]}")
        barrier()
        save(name)

    def timing(B, C):
        """B rows at position C - 1 over one shared block table: wall, then device ms per region."""
        free = eng.state.free_blocks
        n = len(free) // eng.kv_shards * eng.kv_shards
        blocks = [free[j % n] for j in range(C // 32)]

        def step(i):
            eng._hold = []
            ids = np.random.default_rng(1000 * B + i).integers(1000, 200000, size=B).tolist()  # same on every rank
            rows = []
            for b in range(B):
                r = Request(-1 - b, b + 1, seq_len=C - 1, blocks=blocks, ngram_ctx=ids[:2], slots=[b + 1])
                r.group = eng.own
                rows.append((r, [ids[b]]))
            t = time.perf_counter()
            env = eng.run_regions(key, eng._decode_inputs(rows, B, 1, C))
            eng._finish(env, "next_ids", B=B, rows=B, C=C)
            if len(eng.forwards) > 64:
                del eng.forwards[:-8]
            return (time.perf_counter() - t) * 1e3

        tag = f"[{a.impl} B={B} C={C}]"
        wd.beat(f"first step {tag}")
        t = time.time()
        step(0)
        res = dict(B=B, C=C, first_step_s=round(time.time() - t, 1))
        wd.beat(f"timed {tag}")
        for i in range(a.warm):
            step(i + 1)
        barrier()
        walls = sorted(step(10 + i) for i in range(a.iters))
        res.update(wall_ms_p50=round(statistics.median(walls), 3), wall_ms=[round(w, 2) for w in walls])
        barrier()
        regs = eng.regions(key)
        wd.beat(f"profile {tag}")
        prof_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"qde_{a.impl}_{B}_{C}_{int(time.time())}_{rank}"
        rt_ = None
        if rank == 0:
            prof_dir.mkdir(parents=True, exist_ok=True)
            rt_ = torch.classes.neuron.Runtime()
            rt_.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
        n0 = eng.launches
        for i in range(a.prof):
            step(100 + i)
        per_step = (eng.launches - n0) // a.prof
        if rank == 0:
            rt_.stop_profiling()
            wd.beat(f"export {tag}")
            try:
                ex = export_executions(prof_dir)
                ok = len(ex) == per_step * a.prof and per_step == len(regs)
                per_reg = [[] for _ in regs]
                busy = []
                for i in range(a.prof):
                    chunk = ex[i * per_step:(i + 1) * per_step]
                    busy.append(sum(e[2] for e in chunk))
                    for j, e in enumerate(chunk[:len(regs)]):
                        per_reg[j].append(e[2])
                reg_ms = [round(statistics.median(v), 4) if v else None for v in per_reg]
                by_cls = {}
                for r_, ms in zip(regs, reg_ms):
                    c = by_cls.setdefault(region_class(r_), [0, 0.0])
                    c[0] += 1
                    c[1] = round(c[1] + (ms or 0.0), 4)
                res["device"] = dict(
                    ok=ok, n_exec=len(ex), per_step=per_step, step_device_ms=round(statistics.median(busy), 3),
                    per_region=[[r_.name, region_class(r_), ms] for r_, ms in zip(regs, reg_ms)], by_class=by_cls)
            except Exception as e:  # noqa: BLE001
                res["device"] = dict(error=str(e)[:500])
        barrier()
        rec["timing"] = res
        if rank == 0:
            d = res.get("device", {})
            log(f"{tag} wall p50 {res['wall_ms_p50']} ms, device {d.get('step_device_ms')} ms, classes "
                f"{d.get('by_class')}")
        barrier()
        save("timing")

    # the long prompts first: j92 (short_b1, short_b16, then long_b16 in 2048-token chunks) ran out of HBM at the first
    # long chunk in both impl sets (40 MB tensor allocation, tensors 22.19 GB + 1.44 GB shared scratchpad)
    agreement("long_b16", long_, 16)
    agreement("short_b16", short, 16)
    timing(a.B, a.ctx)
    agreement("short_b1", short[:1], 1)
    log(f"[{a.impl}] done")


def compare(runs: dict) -> dict:
    """The first impl set is the reference: per agreement set and row, the equal prefix, the first divergence and the
    reference's top-1 / top-2 margin there; per region (launch order) and class the device ms of each set."""
    names = list(runs)
    ref = runs[names[0]]
    out = {}
    for g in names[1:]:
        cur = runs[g]
        agree = {}
        for s, ra in ref.get("agreement", {}).items():
            ca = cur.get("agreement", {}).get(s)
            if ca is None:
                continue
            per = []
            for p, (ta, tb) in enumerate(zip(ra["tokens"], ca["tokens"])):
                n = min(len(ta), len(tb))
                d = next((i for i in range(n) if ta[i] != tb[i]), None)
                t = ra["top2"][p][d - 1] if d else None  # token i >= 1 came from decode step i - 1
                per.append(dict(row=p, prompt_len=ra["prompt_lens"][p], equal_prefix=n if d is None else d,
                                compared=n, first_divergence=d,
                                ref_margin_there=round(t[0][0] - t[1][0], 4) if t else None))
            agree[s] = dict(tokens_equal=sum(x["equal_prefix"] for x in per),
                            tokens_compared=sum(x["compared"] for x in per),
                            rows_identical=sum(x["first_divergence"] is None for x in per), rows=len(per),
                            per_row=per)
        rt_, ct = ref.get("timing", {}), cur.get("timing", {})
        rd, cd = rt_.get("device", {}), ct.get("device", {})
        timing = dict(wall_ms_p50={names[0]: rt_.get("wall_ms_p50"), g: ct.get("wall_ms_p50")},
                      step_device_ms={names[0]: rd.get("step_device_ms"), g: cd.get("step_device_ms")})
        if rd.get("per_region") and cd.get("per_region") and len(rd["per_region"]) == len(cd["per_region"]):
            timing["by_class"] = {c: {names[0]: rd["by_class"][c], g: cd["by_class"].get(c)} for c in rd["by_class"]}
            timing["per_region"] = [[a[0], a[1], a[2], b[2]] for a, b in zip(rd["per_region"], cd["per_region"])]
        out[f"{g}_vs_{names[0]}"] = dict(agreement=agree, timing=timing)
    return out


def main() -> int:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import spawn
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="AGENTX_2CHIP")
    p.add_argument("--impls", default="ported,qsa", help="impl sets in run order; the first is the reference")
    p.add_argument("--steps", type=int, default=32, help="greedy decode steps per agreement set")
    p.add_argument("--B", type=int, default=16)
    p.add_argument("--ctx", type=int, default=131072)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--prof", type=int, default=5)
    p.add_argument("--stall", type=float, default=1500.0, help="seconds without progress (one region compile)")
    p.add_argument("--construct-stall", type=float, default=3600.0, help="the same for the engine construction")
    p.add_argument("--out-dir", default=None)
    a = p.parse_args()
    profile = PROFILES[a.profile]
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0])}"
    out_dir = Path(a.out_dir or os.environ.get("VIBESYS_ARTIFACTS_DIR") or "logs/engine/qsa_decode_engine")
    out_dir.mkdir(parents=True, exist_ok=True)
    a.out_dir = str(out_dir.resolve())
    ks = kernel_sha()
    (out_dir / "kernels.json").write_text(json.dumps(ks, indent=1))
    print("NKI kernel SHA-256: " + json.dumps(ks), flush=True)
    print(f"{a.profile}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}, root comm "
          f"{os.environ['NEURON_RT_ROOT_COMM_ID']}, impl sets {a.impls}", flush=True)
    rc, runs = 0, {}
    for impl in a.impls.split(","):
        a.impl = impl
        t = time.time()
        r = spawn(rank_main, cores, free_port(), a)
        print(f"[{impl}] {'ok' if r == 0 else f'FAILED (exit {r})'} after {time.time() - t:.0f}s", flush=True)
        rc |= r
        f = out_dir / f"run_{impl}.json"
        if f.exists():
            runs[impl] = json.loads(f.read_text())
            print(f"SELFTEST {impl} " + json.dumps(runs[impl]["self_test"]), flush=True)
            tb = runs[impl].get("tensor_bytes", {})
            print(f"TENSORBYTES {impl} self-test delta per rank {tb.get('self_test_delta')}; rank 0 "
                  f"{(tb.get('per_rank') or [{}])[0]}", flush=True)
        for g in sorted(out_dir.glob(f"construct_failed_{impl}_r*.json")):
            print(f"CONSTRUCT FAILED {g.name}: {g.read_text()[:3000]}", flush=True)
        time.sleep(5)  # the group's NRT root comm socket is closed before the next group binds it
    if len(runs) > 1:
        cmp_ = compare(runs)
        (out_dir / "summary.json").write_text(json.dumps(cmp_, indent=1))
        for k, v in cmp_.items():
            for s, ag in v["agreement"].items():
                div = [(x["row"], x["first_divergence"], x["ref_margin_there"]) for x in ag["per_row"]
                       if x["first_divergence"] is not None]
                print(f"AGREEMENT {k} {s}: tokens {ag['tokens_equal']}/{ag['tokens_compared']}, rows identical "
                      f"{ag['rows_identical']}/{ag['rows']}, divergences (row, step, ref margin) {div}", flush=True)
            print(f"TIMING {k} " + json.dumps({x: y for x, y in v["timing"].items() if x != "per_region"}), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
