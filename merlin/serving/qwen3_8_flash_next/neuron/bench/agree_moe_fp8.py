"""Greedy token agreement of the AGENTX_2CHIP engine on the real FP8 checkpoint: the MoE routed path of the profile
(`moe_routed` "fp8", engine/config.py AGENTX_2CHIP_IMPLS) against the current one ("auto": the whole layer
dequantized in-graph every step), same prompt, same everything else.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.agree_moe_fp8 --out $VIBESYS_ARTIFACTS_DIR

Per variant (in order: --variants, default current then new), the profile's 8 ranks (QSA pool --num-blocks for both)
start on the first 8 visible cores
(each Engine runs its startup self-tests: the FP8 dequant test and, for "fp8", `moe.fp8_routed_self_test` at rows 1,
16 and 2048), prefill a short chat prompt, decode --new tokens greedily (batch 1), then time --b16-steps decode steps
of 16 copies of the prompt. Rank 0 records the ids, step times and its core's device memory (after construction,
peak and after the first prefill and the decode steps; engine/dryrun.HbmPeak and the per-category counters,
e.g. the shared scratchpad, which the largest loaded NEFF sizes). Output agree_moe_fp8.json: ids per
variant, the first divergence and the matching prefix. Exit 1 when a variant fails, 2 when the ids differ.
Safeguards: every rank in a fresh temp dir (launch.py), NEURON_RT_ROOT_COMM_ID per variant, a watchdog per rank
exits 3 with all stacks when one step (construction, a compile + first run, a decode step) makes no progress for
--stall-s.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

PROMPT = "Explain in three sentences why the sky is blue and why sunsets are red."


def chat_ids(model_dir: str, tok, user: str = PROMPT) -> list[int]:
    """Token ids of a one-turn chat prompt (generation prompt, thinking off) from the checkpoint's own template.
    The FP8 checkpoint's template marks the assistant span with `{% generation %}` ... `{% endgeneration %}`
    (HF's assistant-mask extension, unknown to plain jinja2; it renders nothing), so the markers are dropped."""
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
            idle = time.time() - self.t
            if idle > self.stall_s:
                print(f"STALL {self.tag}: no progress for {idle:.0f} s (limit {self.stall_s:.0f} s) at step: "
                      f"{self.label}", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


def rank_main(rank: int, world: int, a) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    from ..engine.config import EngineConfig
    from ..engine.engine import Engine
    from ..engine.launch import barrier, logger

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    from .bench_moe_fp8 import detect_sysfs_core

    log = logger(rank)
    wd = Watchdog(a.stall_s, f"rank {rank} {a.variant}")
    vis_core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    core = det = None
    for r in range(world):  # one rank at a time, so the probe's growth is this rank's alone
        barrier()
        if r == rank:
            core, det = detect_sysfs_core(rt.device(0))
    barrier()
    core = vis_core if core is None else core
    hbm = HbmPeak(core)
    profile = PROFILES["AGENTX_2CHIP"]
    kw = dict(profile.engine_kwargs(), model_dir=a.model_dir)
    kw["impls"] = dict(kw["impls"], moe_routed=a.routed)
    if a.num_blocks:
        kw["num_blocks"] = a.num_blocks
    row = dict(variant=a.variant, moe_routed=a.routed, impls=kw["impls"], visible_core=vis_core, sysfs_core=core,
               sysfs_detect=det, hbm_start=counters(core))
    wd.step("construct (weights + self-tests)")
    t0 = time.time()
    eng = Engine(EngineConfig(**kw), rank, world, log=log)
    row.update(construct_s=round(time.time() - t0, 1), hbm_constructed=counters(core), weight_bytes=eng.weight_bytes)
    hbm.take()
    ids = chat_ids(a.model_dir, load_tokenizer(a.model_dir))
    row["prompt_len"] = len(ids)
    barrier()

    wd.step("prefill (compile + first run)")
    r = eng.new_request(group=0)
    t1 = time.time()
    first = eng.prefill(r, ids)[0]
    row["prefill_s"] = round(time.time() - t1, 1)
    pk = hbm.take()
    row.update(hbm_prefill_peak=pk[0], hbm_prefill_after=pk[1], hbm_after_prefill=counters(core))
    out, ms = [first], []
    stop = {248044, 248046}  # EOS / end of turn
    for i in range(a.new - 1):
        wd.step(f"decode B1 step {i}")
        t = time.time()
        nxt = eng.decode([r], [out[-1]])[0]
        ms.append((time.time() - t) * 1e3)
        out.append(nxt)
        if nxt in stop:
            break
    pk = hbm.take()
    row.update(ids=out, decode_b1_first_s=round(ms[0] / 1e3, 1) if ms else None,
               decode_b1_ms=round(statistics.median(ms[1:]), 2) if len(ms) > 1 else None,
               hbm_decode_peak=pk[0], hbm_decode_after=pk[1], hbm_after_decode=counters(core))
    eng.release(r)
    barrier()

    if a.b16_steps:
        wd.step("B16 prefill")
        reqs = [eng.new_request(group=0) for _ in range(16)]
        toks = [eng.prefill(q, ids)[0] for q in reqs]
        b16 = []
        same = True
        for i in range(a.b16_steps):
            wd.step(f"decode B16 step {i}")
            t = time.time()
            toks = eng.decode(reqs, toks)
            b16.append((time.time() - t) * 1e3)
            same = same and len(set(toks)) == 1
        pk = hbm.take()
        row.update(decode_b16_first_s=round(b16[0] / 1e3, 1), decode_b16_ms=round(statistics.median(b16[1:]), 2)
                   if len(b16) > 1 else None, b16_rows_identical=same, hbm_b16_peak=pk[0], hbm_b16_after=pk[1],
                   hbm_after_b16=counters(core))
        for q in reqs:
            eng.release(q)
    barrier()
    wd.step("done")
    if rank == 0:
        Path(a.row_file).write_text(json.dumps(row))
        log("AGREE " + json.dumps({k: v for k, v in row.items() if not k.startswith("hbm_") or "peak" in k}))
    barrier()


def main(argv=None) -> int:
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    from ..engine.launch import spawn

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--variants", default="current=auto,new=fp8", help="name=moe_routed pairs, run in order")
    ap.add_argument("--new", type=int, default=48, help="greedy tokens per variant (batch 1)")
    ap.add_argument("--b16-steps", type=int, default=8)
    ap.add_argument("--stall-s", type=float, default=3000.0)
    ap.add_argument("--num-blocks", type=int, default=4097,
                    help="QSA blocks per rank for both variants (the profile's 8193 leaves less HBM headroom; the "
                         "short prompt needs a few)")
    a = ap.parse_args(argv)
    profile = PROFILES["AGENTX_2CHIP"]
    a.model_dir = a.model_dir or profile.model_dir
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cores = service_cores(profile.world)
    res = {"cores": cores, "prompt": PROMPT, "variants": {}}
    path = out / "agree_moe_fp8.json"
    rc_all = 0
    for j, pair in enumerate(a.variants.split(",")):
        name, routed = pair.split("=")
        a.variant, a.routed = name, routed
        a.row_file = str(out / f"agree_{name}.json")
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0]) + 60 * j}"
        print(f"variant {name} (moe_routed={routed}): {profile.world} ranks on cores {cores[0]}-{cores[-1]}",
              flush=True)
        t = time.time()
        rc = spawn(rank_main, cores, free_port(), a)
        print(f"variant {name} {'ok' if rc == 0 else f'FAILED (exit {rc})'} after {time.time() - t:.0f}s", flush=True)
        row = json.loads(Path(a.row_file).read_text()) if rc == 0 and Path(a.row_file).exists() else {"rc": rc}
        row["wall_s"] = round(time.time() - t)
        res["variants"][name] = row
        path.write_text(json.dumps(res, indent=1))
        rc_all |= rc
    if rc_all:
        return 1
    names = list(res["variants"])
    if len(names) >= 2:
        x, y = (res["variants"][n]["ids"] for n in names[:2])
        m = min(len(x), len(y))
        div = next((i for i in range(m) if x[i] != y[i]), None)
        res["agreement"] = dict(compared=m, first_divergence=div, match_prefix=m if div is None else div,
                                all_equal=div is None and len(x) == len(y))
        path.write_text(json.dumps(res, indent=1))
        print("AGREEMENT " + json.dumps(res["agreement"]), flush=True)
        if div is not None:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
