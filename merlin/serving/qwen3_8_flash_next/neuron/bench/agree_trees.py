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

--long N,M,... adds one long prompt per length (B1, after B16): a deterministic needle-in-a-haystack chat prompt of
about N tokens (`long_ids`: seeded filler sentences, a secret code at 40% depth, the question last), prefilled in the
chunks the AgentX scheduler issues (`grid_chunks`: the largest warmed (T, C) per step, so 1024-token chunks while the
context bucket is <= 131,072 and 512 above on AGENTX_2CHIP), then --long-new greedy tokens. The 16k prompt above runs
only the 16,384 bucket; these reach the 65k / 131k / 262k buckets (the sparse QSA prefill back at C >= 65,536). Per
prompt: the ids, the prefill's last-row global top-5 (the debug head on the last layer's streams of the final chunk,
gathered over the TP group: the first generated token's top-1 / top-2 margin) and the chunk plan; the comparison adds
per prompt both trees' last-row margins and the top-1 logit difference.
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


FILLER_S = ("the", "a", "every", "one", "that", "this")
FILLER_A = ("quiet", "red", "old", "bright", "narrow", "distant", "heavy", "small", "green", "silver", "warm", "late")
FILLER_N = ("river", "market", "teacher", "garden", "engine", "letter", "harbor", "village", "window", "mountain",
            "station", "library", "orchard", "bridge", "lantern", "kitchen")
FILLER_V = ("crossed", "opened", "painted", "measured", "followed", "repaired", "carried", "watched", "described",
            "visited", "counted", "remembered")
NEEDLE_CODE = "48213"


def long_ids(model_dir: str, tok, n_tokens: int, seed: int = 1234) -> list[int]:
    """A chat prompt of about n_tokens tokens: seeded filler sentences with one needle (a secret code) at 40% depth,
    then the question. Deterministic for (n_tokens, seed), so both trees see the same ids."""
    import random

    rng = random.Random(seed + n_tokens)

    def sentence():
        return (f"{rng.choice(FILLER_S).capitalize()} {rng.choice(FILLER_A)} {rng.choice(FILLER_N)} "
                f"{rng.choice(FILLER_V)} {rng.randint(2, 999)} {rng.choice(FILLER_A)} {rng.choice(FILLER_N)}s.")

    per = max(1, len(tok.encode(" ".join(sentence() for _ in range(200)), add_special_tokens=False).ids) / 200)
    n_sent = max(10, int((n_tokens - 120) / per))
    body = [sentence() for _ in range(n_sent)]
    body.insert(int(0.4 * n_sent), f"Remember this: the secret code is {NEEDLE_CODE}.")
    q = "\n\nWhat is the secret code mentioned in the text above? Answer with the number only."
    return chat_ids(model_dir, tok, " ".join(body) + q)


def grid_chunks(profile, n: int) -> list[int]:
    """The chunk lengths the AgentX scheduler issues for one n-token prompt alone (agentx_scheduler.compose's grid
    rule): per step the largest chunk whose (T bucket, C bucket of the context after it) is a warmed shape."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import pick_bucket

    pre, ctx = sorted(profile.prefill_buckets), sorted(profile.context_buckets)
    out, d = [], 0
    while d < n:
        c = min(max(pre), n - d)
        while not profile.prefill_ok(pick_bucket(pre, c), pick_bucket(ctx, d + c)):
            cap = profile.max_chunk_at(pick_bucket(ctx, d + c))
            assert cap < c, (d, c, cap)
            c = cap
        out.append(c)
        d += c
    return out


def last_row_top(eng, env, row: int, k: int = 5) -> list:
    """Global top-k [logit, id] of chunk row `row` from a kept prefill env: the last layer's streams (gathered over
    the TP group when the prefill is sequence parallel, as Engine._trace), the debug head, the vocab shards gathered."""
    import torch
    import torch.distributed as dist

    t = env[eng.last_layer]
    if t.shape[0] * eng.ecfg.tp == env["positions"].shape[0]:  # token-sharded streams
        t = t.cpu().contiguous()
        parts = [torch.empty_like(t) for _ in range(eng.ecfg.tp)]
        dist.all_gather(parts, t, group=eng._tpg)
        t = torch.cat(parts)
    last = t[row:row + 1].to(torch.bfloat16).to(eng.dev)
    rows = torch.zeros(1, dtype=torch.int64).to(eng.dev)
    lg = eng._dbg(last, eng.static_env["w.final_hc"], eng.static_env["w.head"], rows, eng.cfg.rms_norm_eps,
                  eng.cfg.hc_count).float().cpu().contiguous()
    parts = [torch.empty_like(lg) for _ in range(eng.ecfg.tp)]
    dist.all_gather(parts, lg, group=eng._tpg)
    v, i = torch.topk(torch.cat(parts, dim=1)[0], k)
    return [[round(float(x), 4), int(j)] for x, j in zip(v, i)]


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
        keep_pre = key[0] == "prefill" and held.get("keep_prefill")
        env = run_regions(key, inputs, keep=keep or key[0] == "decode" or keep_pre)
        if key[0] == "decode":
            held["env"] = env
        if keep_pre:
            held["penv"] = env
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

    tok = load_tokenizer(a.model_dir) if a.long else None
    longs = []
    for n_tok in [int(x) for x in a.long.split(",") if x.strip()]:
        lids = long_ids(a.model_dir, tok, n_tok)
        plan = grid_chunks(profile, len(lids))
        r = eng.new_request(group=0)
        t1, s0, out = time.time(), 0, None
        for j, c in enumerate(plan):
            wd.step(f"long {len(lids)} chunk {j}/{len(plan)} ({c} at {s0})")
            final = j == len(plan) - 1
            held["keep_prefill"] = final
            fol = lids[s0 + c] if s0 + c < len(lids) else None
            out = eng.prefill_step([(r, lids[s0:s0 + c])], follow=[fol])[0][0]
            s0 += c
        held["keep_prefill"] = False
        pre_s = time.time() - t1
        wd.step(f"long {len(lids)} last-row top-5")
        top = last_row_top(eng, held.pop("penv"), plan[-1] - 1)
        gen, ms = [out], []
        for i in range(a.long_new - 1):
            nxt, m, _ = step([r], [gen[-1]], f"long {len(lids)} decode step {i}")
            gen.append(nxt[0])
            ms.append(m)
        eng.release(r)
        longs.append(dict(target=n_tok, prompt_len=len(lids), chunks={str(c): plan.count(c) for c in sorted(set(plan))},
                          prefill_s=round(pre_s, 1), ids=gen, text=tok.decode(gen), last_top=top,
                          decode_ms=round(statistics.median(ms[1:]), 2) if len(ms) > 1 else None))
        barrier()
    row["long"] = longs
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
    for x, y in zip(ref.get("long", []), cur.get("long", [])):  # long prompts: ids, and the last row's margins
        ta, tb = x["ids"], y["ids"]
        n = min(len(ta), len(tb))
        d = next((i for i in range(n) if ta[i] != tb[i]), None)
        ma, mb = x["last_top"], y["last_top"]
        per.append(dict(seq=f"long{x['prompt_len']}", compared=n, equal_prefix=n if d is None else d,
                        first_divergence=d, prompt_ids_equal=x["prompt_len"] == y["prompt_len"],
                        ref_last_margin=round(ma[0][0] - ma[1][0], 4), cur_last_margin=round(mb[0][0] - mb[1][0], 4),
                        last_top1_equal=ma[0][1] == mb[0][1], last_top1_logit_diff=round(mb[0][0] - ma[0][0], 4),
                        ref_text=x["text"], cur_text=y["text"]))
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
    ap.add_argument("--long", default="", help="comma list of long-prompt lengths in tokens (e.g. 90000,200000)")
    ap.add_argument("--long-new", type=int, default=16, help="greedy tokens per long prompt")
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
    res = dict(prompt=PROMPT, new=a.new, long=a.long, long_new=a.long_new, variants={})
    path = out / "agree_trees.json"
    rc_all = 0
    for j, (name, src) in enumerate(variants):
        row_file = out / f"agree_{name}.json"
        env = dict(os.environ, PYTHONPATH=src)
        t = time.time()
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--control", a.control, "--model-dir",
               a.model_dir, "--new", str(a.new), "--stall-s", str(a.stall_s), "--long", a.long, "--long-new",
               str(a.long_new), "--variant-of",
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
        for x in v.get("long", []):
            print(f"LONG {n}: prompt {x['prompt_len']} chunks {x['chunks']} prefill {x['prefill_s']}s decode "
                  f"{x['decode_ms']} ms last top-2 {x['last_top'][:2]} text {x['text']!r}", flush=True)
    return 0 if res["agreement"]["all_equal"] else 2


if __name__ == "__main__":
    sys.exit(main())
