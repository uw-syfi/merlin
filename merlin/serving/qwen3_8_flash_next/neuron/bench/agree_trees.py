"""Greedy token agreement of the AGENTX_2CHIP engine between two source trees (e.g. an integration's top against its
main commit), each with its own profile, kernels and region granularity, on the real FP8 checkpoint.

    R=$PWD; CTL=$(mktemp -d); git -C $R archive <control sha> | tar -x -C $CTL
    python $R/merlin/serving/qwen3_8_flash_next/neuron/bench/agree_trees.py --control $CTL --out $VIBESYS_ARTIFACTS_DIR

Run as a file (not -m) so the same driver loads either tree: per variant (the control first, then this file's own
tree) a child process with that tree alone on PYTHONPATH and a fresh temp working directory spawns the profile's 8
ranks on the job's cores (that tree's service_cores / launch.spawn; NEURON_RT_ROOT_COMM_ID per variant). Each rank
constructs that tree's Engine (its startup self-tests run), prefills a one-turn chat prompt (one request) and decodes
--new tokens greedily (B1: the smallest decode bucket, padded), then prefills 16 requests of the same prompt and decodes
--new tokens of all 16 together (B16). Decode steps keep their region outputs, so rank 0 reads each real row's global
top-5 logits from the engine's debug head (final HC + lm_head on the last layer's streams, vocab shards gathered over
the TP group, as decode_bench._top) wherever the decode granularity exposes those streams (layer: yes; block: the last
block holds the head, so none).

Output agree_trees.json: per variant the ids (B1 and every B16 row), median step times, construct / prefill seconds,
host RssAnon of rank 0, the top-5 logits per step; per comparison against the control the first divergence with the
control's top-1 / top-2 margin there and its smallest margin before it. A divergence at a margin of a few bf16 ulps
or an exact tie is a near-tie, not by itself a fault: read the margin. Exit 1 when a variant fails, 2 when ids differ.
Safeguards: a watchdog per rank exits 3 with every stack when one step (construction, a compile + first run, one
decode step) makes no progress for --stall-s.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

PROMPT = "Explain in three sentences why the sky is blue and why sunsets are red."
B16 = 16
C_AGREE = 16384  # every request of this run fits the smallest context bucket of the 2-chip grid


def chat_ids(model_dir: str, tok, user: str = PROMPT) -> list[int]:
    """One-turn chat prompt (generation prompt, thinking off) from the checkpoint's template; its `{% generation %}`
    markers (HF's assistant-mask extension, unknown to plain jinja2) render nothing and are dropped."""
    import re

    import jinja2

    src = (Path(model_dir) / "chat_template.jinja").read_text()
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(msg):
        raise RuntimeError(msg)

    env.globals["raise_exception"] = raise_exception
    text = env.from_string(src).render(messages=[{"role": "user", "content": user}], add_generation_prompt=True,
                                       enable_thinking=False)
    return tok.encode(text, add_special_tokens=False).ids


class Watchdog:
    def __init__(self, stall_s: float, tag: str):
        self.stall_s, self.tag = stall_s, tag
        self.label, self.t = "start", time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def step(self, label: str):
        self.label, self.t = label, time.time()

    def _run(self):
        while True:
            time.sleep(10)
            if time.time() - self.t > self.stall_s:
                print(f"[{self.tag}] STALLED at '{self.label}' for {time.time() - self.t:.0f}s; stacks:", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


def host_rss() -> dict:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("VmHWM", "RssAnon"):
            out[k] = int(v.split()[0]) * 1024
    return out


def debug_top(eng, env, n_real: int, k: int = 5) -> list | None:
    """Per real row the global top-k [logit, id] from the debug head, or None when the decode granularity keeps the
    last layer's streams inside a region (decode_bench._top)."""
    import torch
    import torch.distributed as dist

    last = env.get(eng.last_layer)
    if last is None:
        return None
    rows = torch.arange(n_real, dtype=torch.int64).to(eng.dev)
    lg = eng._dbg(last, eng.static_env["w.final_hc"], eng.static_env["w.head"], rows, eng.cfg.rms_norm_eps,
                  eng.cfg.hc_count).float().cpu().contiguous()
    parts = [torch.empty_like(lg) for _ in range(eng.ecfg.tp)]
    dist.all_gather(parts, lg, group=eng._tpg)
    v, i = torch.topk(torch.cat(parts, dim=1), k, dim=1)
    return [[[round(float(x), 4), int(j)] for x, j in zip(v[b], i[b])] for b in range(n_real)]


def rank_main(rank: int, world: int, a) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = logger(rank)
    wd = Watchdog(a.stall_s, f"rank {rank} {a.variant}")
    profile = PROFILES["AGENTX_2CHIP"]
    kw = dict(profile.engine_kwargs(), model_dir=a.model_dir)
    ecfg = EngineConfig(**kw)
    row = dict(variant=a.variant, src=a.src, impls=ecfg.impls, num_blocks=ecfg.num_blocks,
               granularity=ecfg.granularity, decode_granularity=getattr(ecfg, "decode_granularity", None),
               tp_collective=ecfg.tp_collective, decode_buckets=list(ecfg.decode_buckets),
               host_kv_bytes=getattr(ecfg, "host_kv_bytes", 0))
    wd.step("construct (weights + self-tests)")
    t0 = time.time()
    eng = Engine(ecfg, rank, world, log=log)
    row.update(construct_s=round(time.time() - t0, 1), host_constructed=host_rss())

    held = {}
    run_regions = eng.run_regions

    def keep_decode(key, inputs, keep=False):  # decode envs keep their region outputs for the debug head
        env = run_regions(key, inputs, keep=keep or key[0] == "decode")
        if key[0] == "decode":
            held["env"] = env
        return env

    eng.run_regions = keep_decode

    def step(reqs, toks, label):
        wd.step(label)
        t = time.time()
        out = eng.decode(reqs, toks)
        ms = (time.time() - t) * 1e3
        top = debug_top(eng, held.pop("env"), len(reqs))
        return out, ms, top

    ids = chat_ids(a.model_dir, load_tokenizer(a.model_dir))
    row["prompt_len"] = len(ids)
    barrier()

    wd.step("B1 prefill (compile + first run)")
    r = eng.new_request(group=0)
    t1 = time.time()
    out = [eng.prefill(r, ids)[0]]
    row["prefill_s"] = round(time.time() - t1, 1)
    ms, tops = [], []
    for i in range(a.new - 1):
        nxt, m, top = step([r], [out[-1]], f"decode B1 step {i}")
        out.append(nxt[0])
        ms.append(m)
        tops.append(top[0] if top else None)
    eng.release(r)
    row.update(b1_ids=out, b1_first_s=round(ms[0] / 1e3, 1) if ms else None,
               b1_ms=round(statistics.median(ms[1:]), 2) if len(ms) > 1 else None, b1_top=tops)
    barrier()

    wd.step("B16 prefill")
    reqs = [eng.new_request(group=0) for _ in range(B16)]
    toks = [eng.prefill(q, ids)[0] for q in reqs]
    rows_ids, ms, tops = [[t] for t in toks], [], []
    for i in range(a.new - 1):
        toks, m, top = step(reqs, toks, f"decode B16 step {i}")
        for b, t in enumerate(toks):
            rows_ids[b].append(t)
        ms.append(m)
        tops.append(top)
    for q in reqs:
        eng.release(q)
    row.update(b16_ids=rows_ids, b16_first_s=round(ms[0] / 1e3, 1) if ms else None,
               b16_ms=round(statistics.median(ms[1:]), 2) if len(ms) > 1 else None, b16_top=tops,
               b16_rows_identical=all(x == rows_ids[0] for x in rows_ids), host_end=host_rss())
    barrier()
    wd.step("done")
    if rank == 0:
        Path(a.row_file).write_text(json.dumps(row))
        log("AGREE " + json.dumps({k: v for k, v in row.items() if not k.endswith("_top")}))
    barrier()


def run_variant(a) -> int:
    """Child process: this variant's tree is the only merlin on sys.path."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import spawn
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    import merlin

    assert Path(merlin.__file__).resolve().is_relative_to(Path(a.src).resolve()), (merlin.__file__, a.src)
    profile = PROFILES["AGENTX_2CHIP"]
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0]) + 60 * a.index}"
    print(f"variant {a.variant} from {a.src}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}", flush=True)
    return spawn(rank_main, cores, free_port(), a)


def compare(ref: dict, cur: dict) -> dict:
    """cur's ids against ref's: per sequence (B1, then each B16 row) the equal prefix, the first divergence, ref's
    top-1 / top-2 margin there and its smallest margin before it (token i >= 1 came from decode step i - 1)."""
    def seqs(v):
        return [("b1", v["b1_ids"], v["b1_top"])] + [
            (f"b16[{b}]", ids, [t[b] if t else None for t in v["b16_top"]]) for b, ids in enumerate(v["b16_ids"])]

    per = []
    for (name, ta, topa), (_, tb, _) in zip(seqs(ref), seqs(cur)):
        n = min(len(ta), len(tb))
        d = next((i for i in range(n) if ta[i] != tb[i]), None)
        upto = n if d is None else d
        margins = [topa[i - 1][0][0] - topa[i - 1][1][0] for i in range(1, upto) if topa[i - 1]]
        t = topa[d - 1] if d is not None and d >= 1 else None
        per.append(dict(seq=name, compared=n, equal_prefix=upto, first_divergence=d,
                        ref_margin_there=round(t[0][0] - t[1][0], 4) if t else None,
                        ref_top2_there=t[:2] if t else None,
                        ref_min_margin_before=round(min(margins), 4) if margins else None))
    return dict(per_seq=per, all_equal=all(x["first_divergence"] is None for x in per),
                tokens_equal=sum(x["equal_prefix"] for x in per), tokens_compared=sum(x["compared"] for x in per))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--control", required=True, help="source tree of the control (e.g. a git archive of main)")
    ap.add_argument("--control-name", default="control")
    ap.add_argument("--name", default="candidate", help="this file's own tree")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--new", type=int, default=48, help="greedy tokens per sequence")
    ap.add_argument("--stall-s", type=float, default=1800.0)
    ap.add_argument("--variant-of", default=None, help=argparse.SUPPRESS)  # child mode: name:index:src:row_file
    a = ap.parse_args()
    if a.variant_of:
        a.variant, idx, a.src, a.row_file = a.variant_of.split(":", 3)
        a.index = int(idx)
        return run_variant(a)

    here = Path(__file__).resolve().parents[5]  # the tree this file belongs to (merlin/serving/.../bench/x.py)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    variants = [(a.control_name, str(Path(a.control).resolve())), (a.name, str(here))]
    res = dict(prompt=PROMPT, new=a.new, variants={})
    path = out / "agree_trees.json"
    rc_all = 0
    for j, (name, src) in enumerate(variants):
        row_file = out / f"agree_{name}.json"
        env = dict(os.environ, PYTHONPATH=src)
        t = time.time()
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--control", a.control, "--model-dir",
               a.model_dir, "--new", str(a.new), "--stall-s", str(a.stall_s), "--variant-of",
               f"{name}:{j}:{src}:{row_file}"]
        rc = subprocess.run(cmd, env=env, cwd=tempfile.mkdtemp(prefix=f"agree-{name}-")).returncode
        print(f"variant {name} {'ok' if rc == 0 else f'FAILED (exit {rc})'} after {time.time() - t:.0f}s", flush=True)
        row = json.loads(row_file.read_text()) if rc == 0 and row_file.exists() else {"rc": rc}
        row["wall_s"] = round(time.time() - t)
        res["variants"][name] = row
        path.write_text(json.dumps(res, indent=1))
        rc_all |= rc
    if rc_all:
        return 1
    ref, cur = (res["variants"][n] for n, _ in variants)
    res["agreement"] = compare(ref, cur)
    path.write_text(json.dumps(res, indent=1))
    summary = {k: v for k, v in res["agreement"].items() if k != "per_seq"}
    summary["diverged"] = [x for x in res["agreement"]["per_seq"] if x["first_divergence"] is not None]
    print("AGREEMENT " + json.dumps(summary), flush=True)
    for n, _ in variants:
        v = res["variants"][n]
        print(f"TIMES {n}: construct {v['construct_s']}s prefill {v['prefill_s']}s B1 {v['b1_ms']} ms (first "
              f"{v['b1_first_s']}s) B16 {v['b16_ms']} ms (first {v['b16_first_s']}s) rows identical "
              f"{v['b16_rows_identical']} RssAnon rank 0 {v['host_end'].get('RssAnon', 0) / 1e9:.2f} GB", flush=True)
    return 0 if res["agreement"]["all_equal"] else 2


if __name__ == "__main__":
    sys.exit(main())
