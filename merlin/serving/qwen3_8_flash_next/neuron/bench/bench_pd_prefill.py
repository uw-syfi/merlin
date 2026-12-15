"""Standalone benchmark and on-device correctness suites of the 4-chip disaggregated prefill engine (plan 48):
profile PD_PREFILL_4C (16 ranks: attention TP4 x DP4, one DP group per chip, MoE EP16 all-gather / reduce-scatter,
kv_shards 2, 4 x 512-row varlen windows per chip, block regions) on the real FP8 checkpoint. No scheduler, no
service, no task benchmark: a --gpus 16 command job.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_prefill --ctx 65536

Two process groups, one after the other, each under a progress watchdog (probe_2chip.common.spawn_watched: a group
that makes no progress for --stall-s is killed with every rank's last beat; a rank whose warm-up passes
--cold-max-s exits non-zero), every rank in a fresh temp working directory, NEURON_RT_ROOT_COMM_ID per group:
1. control: AGENTX_2CHIP (the served 2-chip engine, TP8, 512 / 1024 chunks) on the first 8 cores, prefill shapes
   only: the oracle sequences teacher-forced and the 64k passkey (S4's control), 512- vs 1024-chunk noise on 8
   prompts (S3's bar), and the S5 prompts' last-row logits, GDN states and KV (gathered to the logical layout) ->
   control.json, control_s5.pt.
2. pd: PD_PREFILL_4C on all 16 cores (topology checked: chip = core // 4, DP group g = chip g):
   S1  the engine's startup self-tests at the PD shapes (FP8 routed MoE at the 8192 world-gathered rows, the ks2
       front at 512-row windows, the ks2 masked back at the context bucket) plus the masked back at --masked-ctx;
   S2/S3 packed against alone: 8 prompts per chip packed into windows, against each prompt's chunks one per step in
       window 0: next ids, last-row logits, layer streams (layers 0, first QSA, last), GDN states and KV, bar = the
       control's 512 / 1024 noise;
   S4  the task's oracle sequences (teacher-forced, the last output rows graded by the oracle's margins) and a
       64k passkey (greedy, one token per step), identical on all 4 DP groups, against the control;
   S5  cross-engine: the S5 prompts' last-row logits, GDN states, KV against the control's;
   then the router / MoE cost per layer at 8192 rows (rank 0, standalone regions), one real-text session per chip
   to --ctx with state snapshots, homogeneous steps (one 2048-token segment per chip ending at 16k and at --ctx; the
   16k one runs in the --ctx bucket), readback-synced and queued, under every rank's NRT system profile
   (system_profile only), and --mixed steps of plan 42's step list (bench/data/pd_steps_j147.json, stratum <= --ctx)
   timed by wall clock.
Profile analysis (parent, every rank): nc_exec_running events carry no model name, so each rank's executions are
mapped to its launches in launch order, after checking that their count equals the launches the rank made in the
profiled window (n_regions per step) and that the device-start minus host-launch offset of every step's first
region is constant (a shifted map moves it by a step); a rank failing either check is not reported. Per step and
rank: device busy (sum of execution unions), span, host wall; per region the device time and the idle gap before it
(on the rank's own clock); wall - span = first-region entry + readback (offset-free). Kill lines (plan 48 job 1) in
summary.json: S1 error, S4 failing where the control passes, HBM peak > 24.6 GB, warm-up stall / > 120 min, the
--ctx homogeneous step > 1.25x plan 42's price (flag < 0.75x).

Job 2 (--arms A,B: the attribution run, no control and no S2 / S3 / S5): one process group per arm (`ARMS`; A today's
engine, B A plus plan 52's MoE call-site fixes), each on an engine built at "op" granularity, whose prefill stage list
cuts the MoE block (router / mapping / experts / combine / shared / epilogue) and the window QSA front (per window:
projection + cache write / K_S scores / selection; then the concatenation) into stages: S1 (fail fast), S4 on group 0 alone, one session per chip to --ctx, the --ctx
homogeneous step profiled per region (--attrib-reps steps synced and queued), then the same engine at block
granularity (the same stage list: the served program's step) profiled the same way. summary.json: per arm the term
table (median / min / max over ranks of each rank's sum over a term's regions), the terms grouped as plan 42's
per-part prices with the gap, the block step, and B - A per term.

Plan 69 (the placement feasibility job): --runs of arms P0 / P1 (the served impls) with --text agentx (the sessions
are AgentX trace prompts, bench/agentx_text.py: trace set B; set A's sessions at --fit-ctx for the fit), --routes-dump
(every session step's K1 route records held at "op" granularity, read back and counted per layer and physical id on
each rank; the parent sums the ranks into routes_{tag}.json under the run's table) and --placement "P0=moe_placement
.json,P1=fit:P0" (each arm's EngineConfig.moe_placement; P0's first run prefills set A first, and before P1's first
run the parent fits P1's table on those counts with bench/moe_placement_fit.py, out/moe_placement_P1.json). summary
"plan69": per run S (sum over layers of the max - mean over ranks of the L*.moe.experts op region) and the step at
PLAN69["step_gran"]; per context Delta step = step(P0) - step(P1); S4; the fit's predicted es_dr unit max / mean of
both tables on set A (in-sample) and set B (held out); P1's balance on its own device routes and their logical ids
against P0's on the same sessions; the verdict against PLAN69's frozen lines.

Plan 72 (FP8 dispatch + K2 v2, job 1): --runs E / F at one context (F: moe_routed fp8_esplit_pd8), --routes-dump-arms
E (the dump on E only). Each esplit arm also times K2 and K2 v2 alone after its startup self-tests (k2_timing, system
profile), keeps each region's collective offsets from the same system profile as its timing (cc_offsets: the ntrace's
cc_running events, no device profile), and every rank's last-layer stream hash of the output step. summary "x8_vs_e"
(plan72_pair): the MoE region per GDN layer, the step, K2 / K2 v2, the MoE regions' collective offsets, the outputs
(every rank bitwise, the groups' logits), the self-tests, the verdict against PLAN72's frozen lines.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from pathlib import Path

from .probe_2chip.common import (CORES_PER_CHIP, Beat, chip_layout, env_meta, fresh_tmp, job_cores, main_guard,
                                 out_dir, spawn_watched)

ROOT = Path(__file__).resolve().parents[5]
ORACLE_DIR = ROOT / ".vibesys/evaluators/qwen-flash-next/reference/oracle"
STEPS_FILE = Path(__file__).resolve().parent / "data/pd_steps_j147.json"
ORACLE_NAMES = ("code", "france", "long", "sky", "story")
STRONG, CLEAR = 4.0, 1.0
HBM_KILL = 24.6e9
S3_LENS = (300, 700, 1000, 1500, 450, 900, 1200, 600)
PASSKEY = "68417"
PASSKEY_STEPS = 24  # greedy tokens (j184's control: an empty think block took the first 5)
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
ROWS = 256  # rows per `_debug_logits` call (one compiled shape per T)


# ------------------------------------------------------------------------------------------- inputs (parent)
def _corpus(tok, need: int) -> list[int]:
    """Real text: the repository's Python / Markdown sources in path order, tokenized, repeated to `need` ids."""
    files = sorted(p for p in (ROOT / "merlin").rglob("*") if p.suffix in (".py", ".md") and p.is_file())
    ids: list[int] = []
    for p in files:
        try:
            ids += tok.encode(p.read_text(errors="replace")).ids
        except OSError:
            continue
        if len(ids) >= need:
            break
    while len(ids) < need:
        ids = ids + ids
    return ids[:need]


def prepare(a, out: Path) -> dict:
    """pack.json: the sessions (one per chip, --ctx tokens: the repository's sources, or with --text agentx AgentX
    trace set B, and set A's fit sessions at --fit-ctx when a placement is fitted), S3 / S5 prompts, the oracle
    sequences and the passkey."""
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    tok = load_tokenizer(a.model_dir)
    ctx = a.ctx
    agentx = getattr(a, "text", "repo") == "agentx"
    corpus = _corpus(tok, (0 if agentx else 4 * (ctx + 4096)) + 64 * 1500 + max(a.s5_lens) + 4096)
    off = 0
    sessions, extra = [], {}
    if agentx:  # plan 69: AgentX prompts, trace sets A (fit) and B (evaluation) disjoint (bench/agentx_text.py)
        from .agentx_text import agentx_sessions

        shape = {"B": (4, ctx)} | ({"A": (4, a.fit_ctx)} if getattr(a, "fit_ctx", 0) else {})
        x = agentx_sessions(a.model_dir, shape, tok=tok)
        sessions = x["B"]
        extra = dict(fit_sessions=x.get("A"), text=x["meta"])
        (out / "agentx_text.json").write_text(json.dumps(x["meta"], indent=1))
        print("AGENTX " + json.dumps({k: v for k, v in x["meta"].items() if k != "sets"}
                                     | {s: dict(sessions=v["sessions"], tokens=v["tokens"],
                                                traces=sum(len(t) for t in v["traces"]))
                                        for s, v in x["meta"]["sets"].items()}), flush=True)
    else:
        for _ in range(4):
            sessions.append(corpus[off:off + ctx])
            off += ctx + 4096
    s3 = []
    for g in range(4):
        row = []
        for n in S3_LENS:
            row.append(corpus[off:off + n])
            off += n + 97
        s3.append(row)
    s5 = {str(n): corpus[off:off + n] for n in a.s5_lens}
    oracle = {}
    for name in ORACLE_NAMES:
        d = json.loads((ORACLE_DIR / f"{name}.json").read_text())
        oracle[name] = dict(ids=d["prompt_ids"] + d["output_ids"][:-1], n_prompt=len(d["prompt_ids"]),
                            want=d["output_ids"], margins=d["margins"])
    fill = tok.encode(FILLER).ids
    key = tok.encode(f" The pass key is {PASSKEY}. Remember it. {PASSKEY} is the pass key.").ids
    q = tok.encode(" What is the pass key? The pass key is").ids
    n_fill = (getattr(a, "passkey_ctx", None) or ctx) - 1024 - len(key) - len(q)
    body = (fill * (n_fill // len(fill) + 1))[:n_fill]
    passkey = body[:n_fill // 2] + key + body[n_fill // 2:] + q
    pack = dict(ctx=ctx, sessions=sessions, s3=s3, s5=s5, oracle=oracle, passkey=passkey, **extra)
    (Path(a.work) / "pack.json").write_text(json.dumps(pack))
    return pack


# ------------------------------------------------------------------------------------------- rank helpers
class Progress:
    """Rank progress for the parent's watchdog: phase beats, a rate-limited beat per region launch, and a thread
    that beats while a neuronx-cc child of this rank keeps using CPU (a long compile is progress, a hang is not)."""

    def __init__(self, hb: Path, rank: int):
        self.beat, self.rank, self.last, self.phase = Beat(hb, rank), rank, 0.0, "start"
        self.rec = None  # profiled sections: [(monotonic_ns, time_ns, region name)]
        threading.Thread(target=self._compiler_watch, daemon=True).start()

    def __call__(self, msg: str):
        self.phase = msg
        self.beat(msg)

    def region(self, name: str):
        if self.rec is not None:
            self.rec.append((time.monotonic_ns(), time.time_ns(), name))
            return
        now = time.time()
        if now - self.last > 20:
            self.last = now
            self.beat.path.write_text(f"{now:.0f} {self.phase} / {name}\n")

    @staticmethod
    def _read_bytes() -> int:
        try:
            for ln in Path("/proc/self/io").read_text().splitlines():
                if ln.startswith("rchar:"):
                    return int(ln.split()[1])
        except (OSError, ValueError):
            pass
        return 0

    def _compiler_watch(self):
        me, seen, io0 = os.getpid(), {}, self._read_bytes()
        while True:
            time.sleep(60)
            io1 = self._read_bytes()
            if io1 - io0 > 100e6:  # loading weights (checkpoint reads) is progress too
                self.beat.path.write_text(f"{time.time():.0f} {self.phase} / reading ({(io1 - io0) / 1e9:.1f} GB/min)\n")
            io0 = io1
            try:
                par, cpu, cmd = {}, {}, {}
                for d in Path("/proc").iterdir():
                    if not d.name.isdigit():
                        continue
                    try:
                        st = (d / "stat").read_text()
                        f = st[st.rindex(")") + 2:].split()
                        par[int(d.name)] = int(f[1])
                        cpu[int(d.name)] = int(f[11]) + int(f[12])
                        cmd[int(d.name)] = (d / "cmdline").read_bytes()[:200]
                    except (OSError, ValueError, IndexError):
                        continue
                busy = []
                for pid, c in cpu.items():
                    if b"neuronx-cc" not in cmd.get(pid, b"") and b"neuron-cc" not in cmd.get(pid, b""):
                        continue
                    p, hops = pid, 0
                    while p not in (0, 1, me) and hops < 20:
                        p, hops = par.get(p, 0), hops + 1
                    if p == me and c > seen.get(pid, -1):
                        busy.append(pid)
                    seen[pid] = c
                if busy:
                    self.beat.path.write_text(f"{time.time():.0f} {self.phase} / neuronx-cc running {busy[:4]}\n")
            except Exception:  # noqa: BLE001 - diagnostics only
                pass


def _gather_cat(t, group, dim=0):
    import torch
    import torch.distributed as dist

    parts = [torch.empty_like(t) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, t.contiguous(), group=group)
    return torch.cat(parts, dim)


def rows_logits(eng, env, rows: list[int], T: int):
    """Full-vocab fp32 logits [len(rows), V] at rows of the step's T rows (this rank's group) from the held
    last-layer streams: gathered over the TP group when sequence-parallel, the final mix + vocab-parallel lm_head
    (`_debug_logits`, one compiled shape per T), then gathered over the TP group (gloo). Every rank of the group
    calls it, with the same number of row batches."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    t = env[eng.last_layer].cpu()
    if prog.seq_parallel(eng.ecfg, "prefill") and t.shape[0] * eng.ecfg.tp == T:
        t = _gather_cat(t, eng._tpg)
    full = t.to(torch.bfloat16).to(eng.dev)
    outs = []
    for i in range(0, max(len(rows), 1), ROWS):
        part = rows[i:i + ROWS]
        idx = torch.tensor(part + [0] * (ROWS - len(part)), dtype=torch.int64).to(eng.dev)
        lg = eng._dbg(full, eng.static_env["w.final_hc"], eng.static_env["w.head"], idx, eng.cfg.rms_norm_eps,
                      eng.cfg.hc_count).cpu().float()
        outs.append(_gather_cat(lg, eng._tpg, dim=1)[:len(part)])
    return torch.cat(outs, 0)[:len(rows)]


def top2(lg):
    v, i = lg.topk(2, dim=-1)
    return i[..., 0], (v[..., 0] - v[..., 1])


def gdn_layers(eng) -> list[int]:
    ls = [int(k.split(".L")[1]) for k in eng.state.pools if k.startswith("gdn_ssm.")]
    return sorted(ls)


def qsa_layers(eng) -> list[int]:
    return sorted(int(k.split(".L")[1]) for k in eng.state.pools if k.startswith("qsa_cache."))


def ssm_state(eng, r, layers) -> dict:
    return {L: eng.state.pools[f"gdn_ssm.L{L}"][r.slot].cpu().float() for L in layers}


def own_kv(eng, r, L: int):
    """(positions, k, v) of the request's own tokens of QSA layer L on this rank (its KV head, its shard)."""
    import torch

    S, s = eng.kv_shards, eng.kv_shard
    cache = eng.state.pools[f"qsa_cache.L{L}"]
    js = [j for j in range(len(r.blocks)) if j % S == s and j * 32 < r.seq_len]
    if not js:
        z = torch.zeros(0, 256)
        return torch.zeros(0, dtype=torch.int64), z, z
    loc = torch.tensor([r.blocks[j] // S for j in js], dtype=torch.int64)
    k = cache["k"].index_select(0, loc.to(eng.dev)).cpu().float().reshape(-1, 256)
    v = cache["v"].index_select(0, loc.to(eng.dev)).cpu().float().reshape(-1, 256)
    pos = (torch.tensor(js)[:, None] * 32 + torch.arange(32)[None, :]).reshape(-1)
    keep = pos < r.seq_len
    return pos[keep], k[keep], v[keep]


def logical_kv(eng, r, L: int):
    """[n, 2 KV heads, 256] k and v of layer L for the request's n tokens, assembled from the TP group (gloo object
    gather): rank t holds KV head t // kv_shards, the blocks j with j % kv_shards == t % kv_shards."""
    import torch
    import torch.distributed as dist

    pos, k, v = own_kv(eng, r, L)
    objs = [None] * dist.get_world_size(eng._tpg)
    dist.all_gather_object(objs, (eng.rank % eng.ecfg.tp, pos, k.to(torch.bfloat16), v.to(torch.bfloat16)),
                           group=eng._tpg)
    n = r.seq_len
    K, Vv = torch.zeros(n, 2, 256), torch.zeros(n, 2, 256)
    for t, p, kk, vv in objs:
        h = t // eng.kv_shards
        K[p, h], Vv[p, h] = kk.float(), vv.float()
    return K, Vv


def full_ssm(eng, r, layers) -> dict:
    """GDN recurrent state per layer with every head: the TP ranks' head slices gathered (head order)."""
    return {L: _gather_cat(eng.state.pools[f"gdn_ssm.L{L}"][r.slot].cpu().float(), eng._tpg) for L in layers}


def rel(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / a.norm().clamp_min(1e-30))


def grade(rows: list[dict]) -> dict:
    strong = [x for x in rows if x["margin"] >= STRONG]
    clear = [x for x in rows if x["margin"] >= CLEAR]
    miss = [x for x in strong if x["got"] != x["want"]]
    return dict(positions=len(rows), strong=len(strong), strong_misses=len(miss),
                strong_miss_at=[(x["name"], x["i"]) for x in miss][:10],
                clear_agreement=sum(x["got"] == x["want"] for x in clear) / max(len(clear), 1),
                all_agreement=sum(x["got"] == x["want"] for x in rows) / max(len(rows), 1))


def _barrier():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier

    barrier()  # dist.barrier() trips on the PrivateUse1 hooks (j184); a CPU all_reduce over gloo


def _engine_log(rank):
    def log(*args):
        print(f"[rank {rank}]", *args, flush=True)
    return log


# ------------------------------------------------------------------------------------------- control group
def control_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"pdctl_r{rank}_"))
    prog_ = Progress(Path(a.hb_dir) / "control", rank)
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = _engine_log(rank)
    pack = json.loads((Path(a.work) / "pack.json").read_text())
    P = PROFILES["AGENTX_2CHIP"]
    kw = dict(P.engine_kwargs(), model_dir=a.model_dir, context_buckets=(16384, a.ctx), host_kv_bytes=0,
              snapshot_bank=0)
    prog_("control: construct")
    t0 = time.time()
    eng = Engine(EngineConfig(**kw), rank, world, log=log)
    eng.progress = prog_.region
    row = dict(construct_s=round(time.time() - t0, 1))
    prog_("control: warm-up")
    t0 = time.time()
    eng.warmup([("prefill", T, C) for C in (16384, a.ctx) for T in (512, 1024)])
    row["warmup_s"] = round(time.time() - t0, 1)
    gl, ql = gdn_layers(eng), qsa_layers(eng)
    sel = [gl[0], gl[len(gl) // 2], gl[-1]]
    hold = (eng.last_layer,)

    def run(toks, chunk, graded=()):
        """Prefill toks in chunks on a new request; logits at the graded absolute positions and the last row."""
        r = eng.new_request(group=0)
        want = sorted(set(graded) | {len(toks) - 1})
        got = {}
        for s in range(0, len(toks), chunk):
            part = toks[s:s + chunk]
            here = [p - s for p in want if s <= p < s + len(part)]
            eng.prefill_step([(r, part)], hold=hold if here else ())
            if here:
                T = 512 if len(part) <= 512 else 1024
                lg = rows_logits(eng, eng.last_env, here, T)
                for p, x in zip(here, lg):
                    got[p + s] = x
        return r, got

    res = {}
    # S4 control: oracle teacher-forced + passkey greedy (one token per prefill)
    prog_("control: S4")
    orows = []
    for name, o in pack["oracle"].items():
        n0 = o["n_prompt"] - 1
        graded = list(range(n0, n0 + len(o["want"])))
        r, got = run(o["ids"], 1024, graded)
        for i, p in enumerate(graded):
            t1, m = top2(got[p])
            orows.append(dict(name=name, i=i, want=o["want"][i], got=int(t1), margin=o["margins"][i],
                              own_margin=float(m), want_logit=float(got[p][o["want"][i]])))
        eng.release(r)
    res["oracle"] = dict(grade=grade(orows), rows=orows)
    r, got = run(pack["passkey"], 1024)
    out = [int(got[len(pack["passkey"]) - 1].argmax())]
    margins = [float(top2(got[len(pack["passkey"]) - 1])[1])]
    for _ in range(PASSKEY_STEPS - 1):
        eng.prefill_step([(r, [out[-1]])], hold=hold)
        lg = rows_logits(eng, eng.last_env, [0], 512)[0]
        out.append(int(lg.argmax()))
        margins.append(float(top2(lg)[1]))
    eng.release(r)
    res["passkey"] = dict(ids=out, margins=margins)
    # S3 bar: 512- vs 1024-chunk noise on group 0's 8 prompts
    prog_("control: S3 noise")
    noise = []
    for i, toks in enumerate(pack["s3"][0]):
        caps = []
        for chunk in (512, 1024):
            r, got = run(toks, chunk)
            caps.append((got[len(toks) - 1], ssm_state(eng, r, sel), own_kv(eng, r, ql[-1])))
            eng.release(r)
        (la, sa, ka), (lb, sb, kb) = caps
        noise.append(dict(prompt=i, n=len(toks), top1_equal=bool(la.argmax() == lb.argmax()),
                          logit_max_abs=float((la - lb).abs().max()),
                          ssm_rel=max(rel(sa[L], sb[L]) for L in sel),
                          kv_rel=max(rel(ka[1], kb[1]), rel(ka[2], kb[2])) if len(ka[0]) else 0.0))
    allr = [None] * world
    dist.all_gather_object(allr, noise)
    res["s3_noise"] = [dict(n, ssm_rel=max(x[k]["ssm_rel"] for x in allr), kv_rel=max(x[k]["kv_rel"] for x in allr))
                       for k, n in enumerate(noise)]
    # S5 control: last-row logits, full GDN states (3 layers), logical KV (first / last QSA layer)
    prog_("control: S5")
    s5 = {}
    for n, toks in pack["s5"].items():
        r, got = run(toks, 1024)
        lg = got[len(toks) - 1]
        st = full_ssm(eng, r, sel)
        kv = {L: logical_kv(eng, r, L) for L in (ql[0], ql[-1])}
        s5[n] = dict(logits=lg, ssm=st, kv={L: (k.to(torch.bfloat16), v.to(torch.bfloat16)) for L, (k, v) in kv.items()})
        eng.release(r)
    if rank == 0:
        torch.save(dict(sel=sel, qsa=[ql[0], ql[-1]], s5=s5), Path(a.work) / "control_s5.pt")
        row.update(res)
        (Path(a.out) / "control.json").write_text(json.dumps(row))
        log("CONTROL " + json.dumps(dict(oracle=res["oracle"]["grade"], passkey=res["passkey"],
                                         s3_noise_max=max(x["logit_max_abs"] for x in res["s3_noise"]))))
    _barrier()
    prog_("control: done")


# ------------------------------------------------------------------------------------------- PD group
class Packer:
    """Window packing of whole segments: per group a queue of (key, request, tokens), cut into <= Tw-token chunks
    that fill each step's W windows in order (a segment's consecutive chunks in consecutive windows, continuing in
    the next step). Steps are produced until every group's queue is empty."""

    def __init__(self, n_groups: int, W: int, Tw: int):
        self.q = [[] for _ in range(n_groups)]
        self.W, self.Tw = W, Tw

    def add(self, g, key, r, toks):
        self.q[g] += [(key, r, toks[s:s + self.Tw], s, len(toks)) for s in range(0, len(toks), self.Tw)]

    def steps(self):
        while any(self.q):
            st = []
            for g, q in enumerate(self.q):
                take, self.q[g] = q[:self.W], q[self.W:]
                st.append(take + [None] * (self.W - len(take)))
            yield st


def run_packed(eng, packer, want_rows, hold_extra=(), on_step=None):
    """Run a Packer's steps. want_rows(key, chunk start, chunk len, total len) -> offsets in the chunk whose logits
    to keep. Returns {(g, key): {abs position: logits}} for this rank's group and the per-window next ids."""
    T = max(eng.ecfg.prefill_buckets)
    got, ids = {}, {}
    for st in packer.steps():
        wins = [[None if c is None else (c[1], c[2]) for c in grp] for grp in st]
        rows, where = [], []
        for w, c in enumerate(st[eng.own]):
            if c is None:
                continue
            key, r, chunk, s, n = c
            for off in want_rows(key, s, len(chunk), n):
                rows.append(w * eng.window + off)
                where.append((key, s + off))
        out, env = eng.prefill_windows(wins, hold=(eng.last_layer,) + tuple(hold_extra))
        for g, grp in enumerate(st):
            for w, c in enumerate(grp):
                if c is not None and c[3] + len(c[2]) == c[4]:
                    ids[(g, c[0])] = out[g][w]
        lg = rows_logits(eng, env, rows, T)  # the group's ranks agree on the rows (gloo within the TP group)
        for (key, p), x in zip(where, lg):
            got.setdefault(key, {})[p] = x
        if on_step is not None:
            on_step(st, env)
        del env
    return got, ids


def pd_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"pd_r{rank}_"))
    prog_ = Progress(Path(a.hb_dir) / "pd", rank)
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters, detect_core
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = _engine_log(rank)
    out = Path(a.out)
    row = dict(rank=rank, core=a.cores[rank], chip=a.cores[rank] // CORES_PER_CHIP)
    fails = []
    # topology: DP group g (ranks 4g .. 4g + 3) = chip g
    if a.cores[rank] // CORES_PER_CHIP != a.cores[4 * (rank // 4)] // CORES_PER_CHIP:
        raise SystemExit(f"rank {rank}: core {a.cores[rank]} is not on its TP group's chip")
    dev = rt.device(0)
    core = detect_core(dev, rank, world, _barrier)
    hbm = HbmPeak(core) if core is not None else None
    row["sysfs_core"] = core
    pack = json.loads((Path(a.work) / "pack.json").read_text())
    P = PROFILES["PD_PREFILL_4C"]
    kw = dict(P.engine_kwargs(), model_dir=a.model_dir, context_buckets=(a.ctx,))
    prog_("pd: construct + S1 self-tests")
    t0 = time.time()
    try:
        eng = Engine(EngineConfig(**kw), rank, world, log=log)
        qsa_sh.masked_self_test(dev, a.masked_ctx, T=eng.window, shard=eng.kv_shard, compile_fn=rt.compile,
                                log=lambda m: log(m))
    except Exception as e:  # noqa: BLE001 - kill line 1: report and stop
        row["s1_error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        (out / f"pd_rank{rank}.json").write_text(json.dumps(row, default=str))
        raise
    eng.progress = prog_.region
    row.update(construct_s=round(time.time() - t0, 1), weight_bytes=eng.weight_bytes,
               kv_pool_bytes=eng.kv_pool_bytes, s1="pass")
    if hbm is not None:
        row["hbm_constructed"] = hbm.take()
    T, C = max(eng.ecfg.prefill_buckets), a.ctx
    prog_("pd: warm-up")
    t0 = time.time()
    eng.warmup([("prefill", T, C)])
    row["warmup_s"] = round(time.time() - t0, 1)
    if row["warmup_s"] > a.cold_max_s:
        fails.append(f"warm-up {row['warmup_s']} s > {a.cold_max_s} s")
    if hbm is not None:
        row["hbm_warm"] = hbm.take()
    row["phase"] = "warm"  # partial row: S1 and warm-up survive a later crash (summarize: not an S1 kill)
    (out / f"pd_rank{rank}.json").write_text(json.dumps(row, default=str))
    _barrier()

    gl, ql = gdn_layers(eng), qsa_layers(eng)
    sel = [gl[0], gl[len(gl) // 2], gl[-1]]
    # S2's layer streams: the first and a middle layer output that are region outputs of the served block regions
    # (the streams between blocks), and the last layer's, which is internal to the last block: holding it runs the
    # correctness steps on a variant list with one more compiled region (Engine.regions extra; j187: KeyError)
    outs = eng.region_outputs(("prefill", 1))
    present = [n for n in (f"L{i}.out" for i in eng.ecfg.layers) if n in outs and n != eng.last_layer]
    layers_s2 = tuple(dict.fromkeys(present[:1] + present[len(present) // 2:len(present) // 2 + 1]
                                    + [eng.last_layer]))
    row["s2_layers"] = layers_s2
    ctl = json.loads((out / "control.json").read_text()) if (out / "control.json").is_file() else None
    f5 = Path(a.work) / "control_s5.pt"
    ctl5 = torch.load(f5, weights_only=False) if f5.is_file() else None
    res = {}
    G = eng.n_groups
    live_reqs = {}  # every request the bench holds: a suite that raises releases its leftovers
    _new_req, _rel_req = eng.new_request, eng.release

    def _track_new(*args, **kw):
        r = _new_req(*args, **kw)
        live_reqs[id(r)] = r
        return r

    def _track_rel(r):
        live_reqs.pop(id(r), None)
        _rel_req(r)

    eng.new_request, eng.release = _track_new, _track_rel

    # ---- router / MoE cost per layer at the 8192 world-gathered rows (rank 0, standalone regions, no collectives)
    prog_("pd: router microbench")
    if rank == 0:
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

        w = eng.static_env[f"w.L{gl[0]}.moe"]
        imp = eng.ecfg.impls
        x = (torch.randn(T * G, eng.cfg.hidden_size) * 0.5).to(torch.bfloat16).to(dev)

        def router(x):
            return moe_ops.IMPLS["moe_router"][imp["moe_router"]](x, w["gate"])[:2]

        def router_map(x):
            tw, tid, _ = moe_ops.IMPLS["moe_router"][imp["moe_router"]](x, w["gate"])
            return moe_ops.gathered_fp8_inputs(x, tw, tid, w, w["expert_start"])[5:]

        def block(x):
            return moe_ops.moe_block(x, w, imp["moe_router"], imp["moe_routed"], imp["moe_shared"])

        mb = {}
        for name, fn in (("router", router), ("router_mapping", router_map), ("moe_block_local", block)):
            try:
                t = rt.bench(rt.compile(fn), x, iters=10, warm=2)
                mb[name] = dict(latency_ms=round(t.latency_ms, 3), pipelined_ms=round(t.pipelined_ms, 3))
            except Exception as e:  # noqa: BLE001 - diagnostic
                mb[name] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        res["moe_microbench_8192"] = dict(rows=T * G, impls={k: imp[k] for k in ("moe_router", "moe_routed")},
                                          note="per layer, one rank, no collectives; the prefill path builds its "
                                               "mapping without scatters (gathered_mapping) and combines inside the "
                                               "gathered FP8 kernel", **mb)
        log("MOE_MICRO " + json.dumps(res["moe_microbench_8192"]))
    _barrier()

    def _suites():
        # ---- S2 / S3: packed against alone
        prog_("pd: S2/S3")
        keep_rows = (eng.rank % eng.ecfg.tp) == 0

        def last_chunk_rows(store):
            def on_step(st, env):
                grp = st[eng.own]
                for w, c in enumerate(grp):
                    if c is None or c[3] + len(c[2]) != c[4]:
                        continue
                    for nm in layers_s2:  # gloo within the TP group: its ranks see the same windows
                        t = _gather_cat(env[nm].cpu(), eng._tpg)
                        if keep_rows:
                            store[(c[0], nm)] = t[w * eng.window:w * eng.window + len(c[2])].float()
            return on_step

        def last_row(key, s, n, total):
            return [n - 1] if s + n == total else []

        packer = Packer(G, T // eng.window, eng.window)
        reqs = {}
        for g in range(G):
            for i, toks in enumerate(pack["s3"][g]):
                reqs[(g, i)] = eng.new_request(group=g)
                packer.add(g, i, reqs[(g, i)], toks)
        s2_p = {}
        got_p, ids_p = run_packed(eng, packer, last_row, hold_extra=layers_s2[:-1], on_step=last_chunk_rows(s2_p))
        cap_p = {i: (ssm_state(eng, reqs[(eng.own, i)], sel), own_kv(eng, reqs[(eng.own, i)], ql[-1]))
                 for i in range(len(S3_LENS))}
        for r in reqs.values():
            eng.release(r)
        s3rows = []
        for i in range(len(S3_LENS)):
            rq = {g: eng.new_request(group=g) for g in range(G)}
            # alone: one chunk per step in window 0 (W - 1 pad windows)
            chunks = {g: [pack["s3"][g][i][s:s + eng.window] for s in range(0, len(pack["s3"][g][i]), eng.window)]
                      for g in range(G)}
            n_steps = max(len(v) for v in chunks.values())
            s2_a, got_a, ids_a = {}, {}, {}
            for k in range(n_steps):
                wins = [[(rq[g], chunks[g][k])] + [None] * (T // eng.window - 1) if k < len(chunks[g])
                        else [None] * (T // eng.window) for g in range(G)]
                o, env = eng.prefill_windows(wins, hold=(eng.last_layer,) + layers_s2[:-1])
                mine = chunks[eng.own]
                is_last = k == len(mine) - 1
                lg = rows_logits(eng, env, [len(mine[k]) - 1 if is_last else 0], T)
                if is_last:
                    got_a = lg[0]
                    ids_a = o[eng.own][0]
                if is_last:
                    for nm in layers_s2:
                        t = _gather_cat(env[nm].cpu(), eng._tpg)
                        if keep_rows:
                            s2_a[nm] = t[:len(mine[k])].float()
                del env
            ssm_a, kv_a = ssm_state(eng, rq[eng.own], sel), own_kv(eng, rq[eng.own], ql[-1])
            lp = got_p[i][len(pack["s3"][eng.own][i]) - 1]
            e = dict(prompt=i, n=len(pack["s3"][eng.own][i]), top1_equal=bool(int(lp.argmax()) == int(got_a.argmax())),
                     ids_equal=ids_p[(eng.own, i)] == ids_a, logit_max_abs=float((lp - got_a).abs().max()),
                     ssm_rel=max(rel(cap_p[i][0][L], ssm_a[L]) for L in sel),
                     kv_rel=max(rel(cap_p[i][1][1], kv_a[1]), rel(cap_p[i][1][2], kv_a[2])) if len(kv_a[0]) else 0.0)
            if keep_rows:
                for nm in layers_s2:
                    pa, aa = s2_p[(i, nm)], s2_a[nm]
                    e[f"s2.{nm}"] = dict(bitwise_rows=float((pa == aa).all(dim=-1).float().mean()),
                                         max_abs=float((pa - aa).abs().max()), rel=rel(aa, pa))
            s3rows.append(e)
            for r in rq.values():
                eng.release(r)
        allr = [None] * world
        dist.all_gather_object(allr, s3rows)
        if rank == 0:
            merged = []
            for g in range(G):
                for x in allr[4 * g]:
                    merged.append(dict(x, group=g, ssm_rel=max(allr[4 * g + t][x["prompt"]]["ssm_rel"] for t in range(4)),
                                       kv_rel=max(allr[4 * g + t][x["prompt"]]["kv_rel"] for t in range(4))))
            bar = None
            if ctl:
                nz = ctl["s3_noise"]
                bar = dict(logit_max_abs=max(x["logit_max_abs"] for x in nz), ssm_rel=max(x["ssm_rel"] for x in nz),
                           kv_rel=max(x["kv_rel"] for x in nz))
            worst = dict(logit_max_abs=max(x["logit_max_abs"] for x in merged), ssm_rel=max(x["ssm_rel"] for x in merged),
                         kv_rel=max(x["kv_rel"] for x in merged))
            ok = all(x["top1_equal"] and x["ids_equal"] for x in merged) and (
                bar is None or all(worst[k] <= bar[k] for k in worst))
            res["s3"] = dict(rows=merged, worst=worst, control_bar=bar, passed=ok)
            log("S3 " + json.dumps(dict(worst=worst, bar=bar, passed=ok)))
        _barrier()

        # ---- S4: oracle teacher-forced + 64k passkey, identical on every group
        prog_("pd: S4")
        packer = Packer(G, T // eng.window, eng.window)
        reqs = {}
        graded = {}
        for g in range(G):
            for name, o in pack["oracle"].items():
                reqs[(g, name)] = eng.new_request(group=g)
                packer.add(g, name, reqs[(g, name)], o["ids"])
            reqs[(g, "passkey")] = eng.new_request(group=g)
            packer.add(g, "passkey", reqs[(g, "passkey")], pack["passkey"])
        for name, o in pack["oracle"].items():
            n0 = o["n_prompt"] - 1
            graded[name] = (n0, n0 + len(o["want"]))
        graded["passkey"] = (len(pack["passkey"]) - 1, len(pack["passkey"]))

        def s4_rows(key, s, n, total):
            lo, hi = graded[key]
            return [p - s for p in range(max(lo, s), min(hi, s + n))]

        got4, _ = run_packed(eng, packer, s4_rows)
        orows = []
        for name, o in pack["oracle"].items():
            lo, _ = graded[name]
            for i in range(len(o["want"])):
                lg = got4[name][lo + i]
                t1, m = top2(lg)
                orows.append(dict(name=name, i=i, want=o["want"][i], got=int(t1), margin=o["margins"][i],
                                  own_margin=float(m)))
        pk = [int(got4["passkey"][len(pack["passkey"]) - 1].argmax())]
        for _ in range(PASSKEY_STEPS - 1):
            # every group feeds its own previous token: gather the groups' last tokens (identical prompts, may differ)
            allp = [None] * world
            dist.all_gather_object(allp, pk[-1])
            wins = [[(reqs[(g, "passkey")], [allp[4 * g]])] + [None] * (T // eng.window - 1) for g in range(G)]
            o, env = eng.prefill_windows(wins)
            pk.append(o[eng.own][0])
            del env
        for r in reqs.values():
            eng.release(r)
        allr = [None] * world
        dist.all_gather_object(allr, dict(grade=grade(orows), rows=orows, passkey=pk))
        if rank == 0:
            from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

            tok = load_tokenizer(a.model_dir)
            per_group = []
            for g in range(G):
                x = allr[4 * g]
                text = tok.decode(x["passkey"])
                per_group.append(dict(group=g, grade=x["grade"], passkey_ids=x["passkey"], passkey_text=text,
                                      passkey_found=PASSKEY in text.replace(" ", "")))
            ctl_ok = None
            if ctl:
                cg = ctl["oracle"]["grade"]
                ctext = tok.decode(ctl["passkey"]["ids"])
                ctl_ok = dict(oracle_strict=cg["strong_misses"] == 0 and cg["clear_agreement"] >= 0.95,
                              oracle_task=cg["strong_misses"] <= 1 and cg["clear_agreement"] >= 0.95,
                              passkey_found=PASSKEY in ctext.replace(" ", ""), passkey_text=ctext, grade=cg)
                crow = {(x["name"], x["i"]): x for x in ctl["oracle"]["rows"]}
                for pg in per_group:  # margin protocol: every miss with the oracle's and the control's view
                    pg["misses"] = [dict(name=x["name"], i=x["i"], want=x["want"], got=x["got"], oracle_margin=x["margin"],
                                         control_got=crow[(x["name"], x["i"])]["got"],
                                         control_own_margin=crow[(x["name"], x["i"])]["own_margin"])
                                    for x in allr[4 * pg["group"]]["rows"] if x["got"] != x["want"] and x["margin"] >= CLEAR]
            ok = all(pg["grade"]["strong_misses"] == 0 and pg["grade"]["clear_agreement"] >= 0.95 and pg["passkey_found"]
                     for pg in per_group)
            groups_agree = len({tuple(x["got"] for x in allr[4 * g]["rows"]) for g in range(G)}) == 1
            res["s4"] = dict(groups=per_group, control=ctl_ok, passed=ok, groups_identical=groups_agree)
            if not ok and (ctl_ok is None or (ctl_ok["oracle_strict"] and ctl_ok["passkey_found"])):
                fails.append("S4 bar fails where the AGENTX_2CHIP control passes")
            log("S4 " + json.dumps(dict(passed=ok, groups_identical=groups_agree,
                                        grades=[pg["grade"] for pg in per_group], control=ctl_ok and ctl_ok["grade"])))
        _barrier()

        # ---- S5: cross-engine against the control
        prog_("pd: S5")
        s5rows = []
        for n, toks in pack["s5"].items():
            packer = Packer(G, T // eng.window, eng.window)
            rq = {g: eng.new_request(group=g) for g in range(G)}
            for g in range(G):
                packer.add(g, "s5", rq[g], toks)
            got5, _ = run_packed(eng, packer, last_row)
            lg = got5["s5"][len(toks) - 1]
            st = full_ssm(eng, rq[eng.own], sel)
            kv = {L: logical_kv(eng, rq[eng.own], L) for L in (ql[0], ql[-1])}
            if ctl5 is not None and keep_rows:
                c = ctl5["s5"][n]
                ct1, cm = top2(c["logits"])
                e = dict(n=int(n), group=eng.own, top1_equal=int(lg.argmax()) == int(ct1), control_margin=float(cm),
                         logit_max_abs=float((lg - c["logits"]).abs().max()),
                         ssm_rel={str(L): rel(c["ssm"][L], st[L]) for L in sel},
                         kv_rel={str(L): (rel(c["kv"][L][0].float(), kv[L][0]), rel(c["kv"][L][1].float(), kv[L][1]))
                                 for L in kv})
                s5rows.append(e)
            for r in rq.values():
                eng.release(r)
        allr = [None] * world
        dist.all_gather_object(allr, s5rows)
        if rank == 0:
            rows5 = [x for y in allr for x in y]
            res["s5"] = dict(rows=rows5, strong_top1_mismatch=[x for x in rows5 if not x["top1_equal"]
                                                             and x["control_margin"] >= STRONG])
            log("S5 " + json.dumps(rows5))
        _barrier()

    try:
        _suites()
    except Exception as e:  # noqa: BLE001 - a suite that raises is a failed suite; timing and HBM still run
        import traceback

        res["suite_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                  where=traceback.format_exc()[-1500:])
        fails.append(f"S2-S5 raised: {type(e).__name__}: {str(e)[:200]}")
        log(f"[rank {rank}] SUITE_ERROR {type(e).__name__}: {str(e)[:300]}")
        for r in list(live_reqs.values()):
            _track_rel(r)
        _barrier()

    # ---- sessions (one per chip, real text to --ctx) with state snapshots every 8192 tokens
    prog_("pd: sessions")
    sess = {g: eng.new_request(group=g) for g in range(G)}
    snaps = {g: {} for g in range(G)}
    t0 = time.time()
    for s in range(0, C, T):
        wins = [[(sess[g], pack["sessions"][g][s + w * eng.window:s + (w + 1) * eng.window])
                 for w in range(T // eng.window)] for g in range(G)]
        eng.prefill_windows(wins)
        if (s + T) % 8192 == 0 and s + T < C:
            for g in range(G):
                snaps[g][s + T] = eng.snapshot(sess[g])
    row["session_build_s"] = round(time.time() - t0, 1)
    _barrier()

    from types import SimpleNamespace

    def fork(g, depth):
        if depth <= 0:
            return eng.new_request(group=g)
        d = depth // 32 * 32
        base = max([k for k in snaps[g] if k <= d], default=None)
        pre = SimpleNamespace(depth=d, blocks=list(sess[g].blocks[:d // 32]),
                              slot=snaps[g][base] if base is not None else 0,
                              ngram_ctx=pack["sessions"][g][max(0, d - 2):d])
        return eng.new_request(group=g, prefix=pre)

    def plan_step(segs_per_group):
        """segs_per_group: per group [(ctx_start, n)] -> (windows, requests)."""
        wins, rs = [], []
        for g, segs in enumerate(segs_per_group):
            row_w = []
            for a0, n in segs:
                r = fork(g, a0)
                rs.append(r)
                d = r.seq_len
                toks = pack["sessions"][g][d:d + n]
                row_w += [(r, toks[s:s + eng.window]) for s in range(0, len(toks), eng.window)]
            wins.append(row_w[:T // eng.window] + [None] * (T // eng.window - len(row_w)))
        return wins, rs

    # ---- homogeneous steps, synced and queued, under every rank's system profile
    timing = {}
    prof_root = Path(fresh_tmp(f"pdprof_r{rank}_"))
    profs = {}
    for cend in sorted({16384, C}):
        prog_(f"pd: homogeneous {cend}")
        wins, rs = plan_step([[(cend - T, T)] for _ in range(G)])
        eng.prefill_windows(wins, C=C, advance=False)  # warm (also clears the gloo barrier's release skew)
        eng.prefill_windows(wins, C=C, advance=False)
        root = prof_root / f"h{cend}"
        root.mkdir()
        prof = torch.classes.neuron.Runtime()
        prof.start_profiling(str(root), ["system_profile"], [0], None, None)
        n0 = eng.launches
        prog_.rec = []
        marks, walls = [], []
        for _ in range(a.homog_reps):
            t = time.monotonic_ns()
            eng.prefill_windows(wins, C=C, advance=False)
            walls.append((time.monotonic_ns() - t) / 1e6)
            marks.append(("sync", t, time.monotonic_ns()))
        t = time.monotonic_ns()
        envs = [eng.prefill_windows(wins, C=C, advance=False, read=False)[1] for _ in range(a.homog_reps)]
        t_l = time.monotonic_ns()
        for e in envs:
            e["next_ids"].cpu()
        t_q = time.monotonic_ns()
        del envs
        marks.append(("queued", t, t_q))
        prof.stop_profiling()
        launches = eng.launches - n0
        rec, prog_.rec = prog_.rec, None
        timing[str(cend)] = dict(sync_wall_ms=walls, queued_wall_ms_per_step=(t_q - t) / 1e6 / a.homog_reps,
                                 queued_launch_ms=(t_l - t) / 1e6, launches=launches)
        profs[str(cend)] = dict(root=str(root), launches=launches, rec=rec, marks=marks,
                                n_regions=eng._fwd["n_regions"], reps=a.homog_reps)
        for r in rs:
            eng.release(r)
        _barrier()
    regs = eng.regions(eng.prefill_key(C), eng.ecfg.granularity_for("prefill"))
    row["region_names"] = [r.name for r in regs]

    # ---- mixed steps of plan 42's step list (stratum <= --ctx), wall clock
    prog_("pd: mixed steps")
    data = json.loads(STEPS_FILE.read_text())
    strat = [s for b, v in data["strata"].items() if int(b) <= C for s in v]
    strat = [s for s in strat if max(x[0] + x[1] for ch in s["chips"] for x in ch) <= C]
    pick = [strat[int(i * len(strat) / a.mixed)] for i in range(min(a.mixed, len(strat)))]
    mixed = []
    for s in pick:
        wins, rs = plan_step([[(x[0], x[1]) for x in ch] for ch in s["chips"]])
        ws = []
        for _ in range(a.mixed_reps):
            t = time.monotonic_ns()
            eng.prefill_windows(wins, C=C, advance=False)
            ws.append((time.monotonic_ns() - t) / 1e6)
        mixed.append(dict(index=s["index"], plan42_ms=s["ms"], chips=s["chips"], wall_ms=ws,
                          tokens=sum(x[1] for ch in s["chips"] for x in ch)))
        for r in rs:
            eng.release(r)
    timing["mixed"] = mixed
    for r in sess.values():
        eng.release(r)
    _barrier()

    # ---- export this rank's profiles (parent analyzes every rank)
    prog_("pd: profile export")
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    for k, p in profs.items():
        try:
            p["executions"] = export_executions(p["root"])
        except Exception as e:  # noqa: BLE001
            p["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    if hbm is not None:
        pk_ = hbm.take()
        row.update(hbm_end=pk_, hbm_counters=counters(core))
        peak = max(row.get("hbm_constructed", (0,))[0], row.get("hbm_warm", (0,))[0], pk_[0])
        row["hbm_peak_bytes"] = peak
        if peak > HBM_KILL:
            fails.append(f"HBM peak {peak / 1e9:.2f} GB > 24.6 GB")
    row.update(timing=timing, profiles=profs, fails=fails, phase="done")
    (out / f"pd_rank{rank}.json").write_text(json.dumps(row, default=str))
    if rank == 0:
        (out / "pd_suites.json").write_text(json.dumps(res, default=str))
    _barrier()
    prog_("pd: done")


# ------------------------------------------------------------------------------------------- attribution (job 2)
# --arms: one process group per arm, each its own engine at "op" granularity (every stage one region; program.py cuts
# the prefill MoE block into router / mapping / experts / combine / shared / epilogue and the window QSA front into
# per-window projection / scores / selection stages and a concatenation). A: today's engine. B: A + plan 52's MoE call-site fixes (moe_shared "torch_own":
# the routed BF16 output straight to the reduce-scatter, the whole shared expert on the rank's own rows after it).
ARMS = {"A": {}, "B": {"moe_shared": "torch_own"}}
# Job 3 (integration): B + the accepted kernels: ws_dq routed experts (plan 47 / 52), the fused varlen GDN prefill
# mixer (plan 40, 25bf6097), K_A' local top-512 with 8k-column gathers (plan 34, 09314c4a) and plan 45's in-bounds
# union back (round 4, c917b76, KT 1024), and the window fronts' k / v written once per chunk (qsa_front "kv_once",
# plan 53's j208 finding; with 3cd6ef4's quota column in every front). qsa_back "window": the window back it measured
# (the profile serves plan 70's chunk back since; A takes it, I and its children keep theirs).
ARMS["I"] = dict(ARMS["B"], moe_routed="fp8_ws_dq", gdn_prefill="nki_wy", qsa_select="nki_pf",
                 qsa_prefill_attn="union_pd", qsa_front="kv_once", qsa_back="window")
# j211: I's 4-layer block regions run ~100 ms against ~50 ms of their own op regions (+50 ms per block; the last
# region, union back + ws_dq MoE + head, has none; every region with it holds 3 nki_wy GDN layers and one K_A' +
# kv_once front). Block A/B arms that each take one of those back: Ig (gdn_prefill "nki"), Ik (qsa_select "nki":
# K_A), Iw (qsa_front "window").
ARMS["Ig"] = dict(ARMS["I"], gdn_prefill="nki")
ARMS["Ik"] = dict(ARMS["I"], qsa_select="nki")
ARMS["Iw"] = dict(ARMS["I"], qsa_front="window")
# M: I on profile PD_PREFILL_4C_MTP (y1 sampled on device, the MTP window step after every step: its per-step cost)
ARMS["M"] = dict(ARMS["I"])
# E: plan 55's routed arm (ops/moe_esplit_pd.py: K1 own-row router -> records all-gather -> K2 tables -> es_dr ->
# chunk-tail RS, the MoE block a region of its own), served since its switch (A = PD_PREFILL_IMPLS as profiled); W:
# the weights-stationary experts it replaced (j250's OFF arm). Its startup self-test lands in the rank rows, E{ctx}
# vs W{ctx} (else A{ctx}) in summary "esplit_vs_served"
ARMS["E"] = {"moe_routed": "fp8_esplit_pd"}
ARMS["W"] = {"moe_routed": "fp8_ws_dq"}
# F: plan 72's stage 1 (ops/moe_esplit_pd.py IMPL8: K1 v2 quantizes the own rows to the FP8 payload, the records'
# gather first, the payload's gather (half the bytes) under K2 v2, es_dr8); bitwise E's outputs. Summary "x8_vs_e":
# F{ctx} vs E{ctx} (PLAN72's frozen lines), with each MoE region's collective offsets (ntrace cc_running) and K2 / K2
# v2 timed alone (k2_timing)
ARMS["F"] = {"moe_routed": "fp8_esplit_pd8"}
PLAN72 = dict(ctx=131072, go_region_ms=2.75, kill_region_ms=2.95, go_step_delta_ms=-18.0)
# P0 / P1: plan 69's placement A/B, both the served impls; each arm's routed-expert table from --placement (P0 the
# table Job D serves, moe_placement.json; P1 "fit:P0", fitted by the parent on P0's set-A route counts)
ARMS["P0"] = {}
ARMS["P1"] = {}
ARM_PROFILE = {"M": "PD_PREFILL_4C_MTP"}  # every other arm: PD_PREFILL_4C
GRAN_REPS = {"op": "attrib_reps"}  # profiled steps per mode: op a.attrib_reps, every other granularity a.homog_reps


# ------------------------------------------------------------------------------------------- placement (plan 69)
# The feasibility job's lines, frozen with the plan (summary "plan69"): S = sum over layers of (max - mean over ranks)
# of the expert-stage op regions (L*.moe.experts, es_dr) per step; Delta step = step(P0) - step(P1), the sync step's
# wall (median over ranks) at STEP_GRAN, the served program's granularity ("block" in the plan's words: fp8_esplit_pd
# refuses block regions, one layer's esplit kernels per region); gain = the fit's predicted unit max / mean, P0's table
# minus P1's, on a set.
PLAN69 = dict(ctx_kill_s=131072, kill_s_p0_ms=8.0, kill_delta_ms=5.0, ctx_go=131072, go_delta_ms=10.0,
              go_s_ratio=0.5, eplb_ratio=2.0, step_gran="layer", fit_set="A", eval_set="B")


def parse_placement(spec: str) -> dict:
    """--placement "ARM=TABLE,ARM=fit:SRC": per arm a table file (an engine/ file name or a path) or a table fitted
    on arm SRC's set-A route counts (SRC: an arm with a table) -> {arm: {"table": name} | {"fit": SRC}}."""
    out = {}
    for item in [x for x in spec.split(",") if x]:
        arm, _, v = item.partition("=")
        assert arm in ARMS and v and arm not in out, item
        out[arm] = {"fit": v[4:]} if v.startswith("fit:") else {"table": v}
    for arm, v in out.items():
        assert "fit" not in v or "table" in out.get(v["fit"], {}), f"{arm}: fit:{v.get('fit')} needs a table arm"
    return out


def fit_source_runs(runs: list, placements: dict, fit_ctx: int) -> dict:
    """{fit arm: the tag of its source arm's first run} (that run prefills set A before its own sessions; its bucket
    must hold --fit-ctx, and every run of the fit arm must come after it)."""
    out = {}
    for arm, v in placements.items():
        if "fit" not in v:
            continue
        src = [k for k, r in enumerate(runs) if r["arm"] == v["fit"]]
        assert src, f"--placement {arm}=fit:{v['fit']}: no run of arm {v['fit']}"
        k = src[0]
        assert runs[k]["bucket"] >= fit_ctx, f"{runs[k]['tag']}: bucket {runs[k]['bucket']} < --fit-ctx {fit_ctx}"
        assert all(j > k for j, r in enumerate(runs) if r["arm"] == arm), f"{arm}'s runs must follow {runs[k]['tag']}"
        out[arm] = runs[k]["tag"]
    return out


def route_names(eng, key) -> list:
    """The prefill forward's route-record outputs (moe_routed fp8_esplit_pd: K1's [own rows, 20] fp32 records of
    the rank's own rows, physical ids as floats in [:, :10]; moe_prep.pack_records), per layer in order."""
    names = [w for st in eng.stage_list(key) for w in st.writes if w.endswith(".moe.rec_own")]
    if not names:
        raise ValueError("--routes-dump needs moe_routed fp8_esplit_pd (K1's route records)")
    return names


def add_route_counts(acc: dict, env, names, experts: int = 512) -> int:
    """acc[layer] += the bincount of the layer's physical ids over this rank's own rows (read back now; the session
    prefill is not timed). Returns the rows counted."""
    import torch

    n = 0
    for nm in names:
        rec = env[nm].cpu()
        ids = rec[:, :10].long().reshape(-1)
        assert int(ids.min()) >= 0 and int(ids.max()) < experts, (nm, int(ids.min()), int(ids.max()))
        L = int(nm.split(".")[0][1:])
        c = torch.bincount(ids, minlength=experts)
        acc[L] = c if L not in acc else acc[L] + c
        n = rec.shape[0]
    return n


def merge_routes(rank_rows: list, table: str) -> dict:
    """The ranks' row["routes"] ({set: {"rows", "steps", "phys": {layer: [E]}}}) summed -> the dump
    (moe_placement_fit.COUNTS_FORMAT) under `table`."""
    from .moe_placement_fit import COUNTS_FORMAT

    sets = {}
    for d in rank_rows:
        for s, v in (d.get("routes") or {}).items():
            t = sets.setdefault(s, dict(rows=0, steps=v["steps"], ranks=0, phys={}))
            t["rows"] += v["rows"]
            t["ranks"] += 1
            for L, c in v["phys"].items():
                t["phys"][str(L)] = [x + y for x, y in zip(t["phys"][str(L)], c)] if str(L) in t["phys"] else list(c)
    return dict(format=COUNTS_FORMAT, table=table, sets=sets)


def fit_placement(out: Path, src_tag: str, arm: str, eval_doc: dict | None = None) -> str:
    """Fit arm's table on the source run's set-A counts (moe_placement_fit; the source's own table as served) ->
    the table file's absolute path (out/moe_placement_{arm}.json)."""
    from . import moe_placement_fit as F

    doc = json.loads((out / f"routes_{src_tag}.json").read_text())
    counts = F.counts_from_dump(doc)
    fit_c = counts["A"]
    ev = F.counts_from_dump(eval_doc)["B"] if eval_doc else counts.get("B")
    served = F.load_table(doc["table"])
    fit = F.fit_table(fit_c)
    ins = F.evaluate(fit, fit_c)
    meta = dict(source=f"bench_pd_prefill --routes-dump {src_tag} set A", served=doc["table"],
                ranks=F.RANKS, prior=F.PRIOR, rows=F.STEP_ROWS, unit_rows=F.UNIT_ROWS,
                assignments=dict(fit=F.n_assign(fit_c)), status=f"bench fit (plan 69, {arm})",
                pred_units_max_mean=ins["per_layer_units_max_mean"])
    if ev:
        meta["held_out_at_fit"] = {t: {m: F.evaluate(tab, ev)[m] for m in ("units_max_mean", "rows_max_mean")}
                                   for t, tab in (("served", served), ("fit", fit))}
    path = (out / f"moe_placement_{arm}.json").resolve()
    desc = f"plan 69 bench fit on {src_tag}'s AgentX set A"
    path.write_text(json.dumps(F.table_doc(fit, F.RANKS, desc, meta)) + "\n")
    return str(path)


def expert_skew(names: list, per_rank: dict) -> dict:
    """S: per layer the expert-stage op region (L*.moe.experts) max - mean over ranks, summed (ms per step)."""
    rows = []
    for k, nm in enumerate(names):
        if nm.endswith(".moe.experts"):
            v = [x[k] for x in per_rank.values()]
            rows.append(dict(layer=nm.split(".")[0], max=max(v), mean=sum(v) / len(v), skew=max(v) - sum(v) / len(v)))
    return dict(total_ms=sum(r["skew"] for r in rows), mean_ms=sum(r["mean"] for r in rows),
                max_ms=sum(r["max"] for r in rows), layers=len(rows), per_layer=rows)


def parse_runs(spec: str) -> list[dict]:
    """--runs "ARM:CTX[@BUCKET]:GRAN+GRAN:S4,...": one process group per run, e.g. "I:100352@131072:block:all"
    (construct at the first granularity with the one context bucket BUCKET (default CTX), S4 "all" groups / "g0" /
    "none", then each granularity's homogeneous step at context CTX profiled, served at BUCKET). BUCKET must be a
    power of two: the sharded fused front's kernels (K_A / K_A', the group bias) take NL / 16 a power of two local
    groups (j209: 100352 at kv_shards 2, NL 12544, refused), so PD_PREFILL_4C serves a 100k context at 131072."""
    runs = []
    for item in [x for x in spec.split(",") if x]:
        arm, ctx_s, grans, s4 = item.split(":")
        ctx, _, b = ctx_s.partition("@")
        ctx, bucket = int(ctx), int(b or ctx)
        assert arm in ARMS and s4 in ("all", "g0", "none"), item
        assert ctx <= bucket and bucket & (bucket - 1) == 0, f"{item}: the bucket must be a power of two >= CTX"
        g = grans.split("+")
        assert g and all(x in ("op", "mixer", "layer", "block") for x in g), item
        runs.append(dict(arm=arm, ctx=ctx, bucket=bucket, grans=g, s4=s4, tag=f"{arm}{ctx // 1024}k"))
    assert len({r["tag"] for r in runs}) == len(runs), "one run per (arm, ctx)"
    return runs


def _profiled_steps(eng, wins, C, reps, root: Path, prog_) -> tuple[dict, dict]:
    """reps readback-synced then reps queued steps of `wins` under this rank's NRT system profile (pd_rank's
    homogeneous section) -> (timing, profile record for analyze_rank)."""
    import torch

    eng.prefill_windows(wins, C=C, advance=False)  # warm (also clears the gloo barrier's release skew)
    eng.prefill_windows(wins, C=C, advance=False)
    root.mkdir(parents=True)
    prof = torch.classes.neuron.Runtime()
    prof.start_profiling(str(root), ["system_profile"], [0], None, None)
    n0 = eng.launches
    prog_.rec = []
    marks, walls = [], []
    for _ in range(reps):
        t = time.monotonic_ns()
        eng.prefill_windows(wins, C=C, advance=False)
        walls.append((time.monotonic_ns() - t) / 1e6)
        marks.append(("sync", t, time.monotonic_ns()))
    t = time.monotonic_ns()
    envs = [eng.prefill_windows(wins, C=C, advance=False, read=False)[1] for _ in range(reps)]
    t_l = time.monotonic_ns()
    for e in envs:
        e["next_ids"].cpu()
        if "mtp.next_ids" in e:
            e["mtp.next_ids"].cpu()
    t_q = time.monotonic_ns()
    del envs
    marks.append(("queued", t, t_q))
    prof.stop_profiling()
    launches = eng.launches - n0
    rec, prog_.rec = prog_.rec, None
    timing = dict(sync_wall_ms=walls, queued_wall_ms_per_step=(t_q - t) / 1e6 / reps, queued_launch_ms=(t_l - t) / 1e6,
                  launches=launches)
    regs = eng.regions(eng.prefill_key(C))  # the bucket's stage list (plan 60: 262k cuts its backs per key half)
    if eng.ecfg.pd_mtp:  # the MTP window step's regions follow the target step's in every step
        regs = regs + eng.regions(eng.mtp_prefill_key(C))  # split at 262k as the target's
    p = dict(root=str(root), launches=launches, rec=rec, marks=marks, n_regions=len(regs),
             reps=reps, region_names=[r.name for r in regs], region_kinds=[list(r.kinds) for r in regs])
    try:  # plan 72: each region's collectives (start offset, duration) from the same system profile
        p["cc"] = cc_offsets(root, [x[2] for x in rec], len(regs), reps, set(qsa_layers(eng)))
    except Exception as e:  # noqa: BLE001 - the timing stands on its own
        p["cc"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    return timing, p


# ------------------------------------------------------------------------------- collective offsets (plan 72)
def ntrace_events(path: Path):
    """The NRT system profile's ntrace.pb[.gz]: length-prefixed protobuf events -> (type, phase, pair id, attrs)
    (field 7 the event type: 7 nc_exec_running, 8 cc_running; 14 the phase, 1 start / 2 end; 15 the pair id; 12 the
    string attributes)."""
    import gzip
    import struct

    def varint(b, i):
        r = sh = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 0x7F) << sh
            sh += 7
            if c < 0x80:
                return r, i

    def fields(b):
        i, out = 0, []
        while i < len(b):
            k, i = varint(b, i)
            f, t = k >> 3, k & 7
            if t == 0:
                v, i = varint(b, i)
            elif t == 2:
                n, i = varint(b, i)
                v, i = b[i:i + n], i + n
            elif t == 1:
                v, i = struct.unpack_from("<Q", b, i)[0], i + 8
            elif t == 5:
                v, i = struct.unpack_from("<I", b, i)[0], i + 4
            else:
                raise ValueError(f"wire type {t}")
            out.append((f, t, v))
        return out

    b = gzip.open(path).read() if str(path).endswith(".gz") else Path(path).read_bytes()
    i = 0
    while i + 4 <= len(b):
        n = struct.unpack_from("<I", b, i)[0]
        m, i = b[i + 4:i + 4 + n], i + 4 + n
        ev, attrs = {}, {}
        for f, t, v in fields(m):
            if f == 12 and t == 2:
                kv = {ff: vv for ff, _, vv in fields(v)}
                attrs[kv.get(1, b"").decode()] = kv.get(2, b"").decode(errors="replace")
            else:
                ev.setdefault(f, v)
        yield ev.get(7), ev.get(14), ev.get(15), attrs


def cc_offsets(root, names: list, n: int, reps: int, qsa: set) -> dict:
    """Per region kind of the profiled sync steps 1 .. reps - 1 (as analyze_rank; the layer number masked: "Lg" a
    GDN layer, "Lq" a QSA one): the median device span (us) and, per collective in start order, the median start
    offset from the region's start and duration (us), over the instances with the kind's usual collective count.
    Executions map to `names` (the host launch records) in exec-id order."""
    import re

    fs = sorted(Path(root).rglob("ntrace.pb*"))
    if len(fs) != 1:
        raise RuntimeError(f"{len(fs)} ntrace files under {root}")
    starts, ex, cc = {}, {}, {}
    for typ, ph, pid, at in ntrace_events(fs[0]):
        if typ not in (7, 8):
            continue
        if ph == 1:
            starts[(typ, pid)] = (int(at["nc_timestamp_ns"]), at)
        elif ph == 2 and (typ, pid) in starts:
            t0, a0 = starts.pop((typ, pid))
            t1, e = int(at["nc_timestamp_ns"]), int(a0["exec_id"])
            if typ == 7:  # one per physical core of the LNC2 core
                lo, hi = ex.get(e, (t0, t1))
                ex[e] = (min(lo, t0), max(hi, t1))
            else:
                cc.setdefault(e, []).append((t0, t1))
    eids = sorted(ex)
    if len(eids) != len(names):
        raise RuntimeError(f"{len(eids)} executions in the ntrace, {len(names)} launch records")

    def kind(nm):
        return re.sub(r"L(\d+)", lambda m: "Lq" if int(m.group(1)) in qsa else "Lg", nm)

    per = {}
    for i in range(1, reps):
        for k in range(n):
            e = eids[i * n + k]
            t0, t1 = ex[e]
            c = sorted(cc.get(e, []))
            if c:
                per.setdefault(kind(names[i * n + k]), []).append(
                    ((t1 - t0) / 1e3, [((a - t0) / 1e3, (b_ - a) / 1e3) for a, b_ in c]))
    out = {}
    for kd, xs in per.items():
        nc = statistics.mode(len(c) for _, c in xs)
        xs = [x for x in xs if len(x[1]) == nc]
        out[kd] = dict(n=len(xs), span_us=round(statistics.median(d for d, _ in xs), 1),
                       cc=[[round(statistics.median(c[j][0] for _, c in xs), 1),
                            round(statistics.median(c[j][1] for _, c in xs), 1)] for j in range(nc)])
    return out


def k2_timing(eng, root: Path, iters: int = 10) -> dict:
    """K2 ("k2") and K2 v2 (moe_esplit_pd.X8_PREP) alone on the device, each on the same T = 8192 world records
    (uniform host routes, every row live) with the first MoE layer's operands, under the NRT system profile: device
    us per call (median over iters) and the tables' bitwise agreement."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import profile_calls
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

    w = eng.static_env[next(k for k in eng.static_env if k.startswith("w.L") and k.endswith(".moe"))]
    T, EL, world = max(eng.ecfg.prefill_buckets) // eng.ecfg.tp * eng.world, w["f_w_gu"].shape[0], eng.world
    es = int(w["expert_start"].cpu().reshape(-1)[0])
    tw, tid = E.self_test_routing(T, EL, es, "uniform", seed=72)
    rec = P.pack_records(tw.float(), tid).to(eng.dev)
    k2 = rt.compile(lambda r_, w_: A.tables(r_, w_, world))
    k2v2 = rt.compile(lambda r_, w_: A.tables8(r_, w_, world))
    a, b = k2(rec, w), k2v2(rec, w)
    same = all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(a[:6], b[:6]))
    root.mkdir(parents=True, exist_ok=True)
    r = profile_calls(lambda: (k2(rec, w), k2v2(rec, w))[1][0], iters, ["k2", "k2v2"], prof_dir=str(root), warm=3)
    if not r.get("ok"):
        return dict(error=f"profile: {r.get('n_exec')} executions, expected {r.get('expected')}", tables_equal=same)
    return dict(T=T, iters=iters, tables_equal=same,
                **{f"{k}_us": round(statistics.median(v) * 1e3, 1) for k, v in r["per_label"].items()})


def attrib_rank(rank: int, world: int, a) -> None:
    """One arm (a.arm) on all 16 ranks: construct at "op" granularity + S1 (as pd_rank, fail fast), a quick S4 on
    group 0 (the oracle sequences teacher-forced and the --ctx passkey, the other groups idle), one real-text session
    per chip to --ctx, the --ctx homogeneous step profiled per region at "op" granularity, then the same engine's block
    regions (Engine.set_granularity over the same stage list: the served program's step total) profiled the same way."""
    arm = a.arm
    tag, run_ctx = getattr(a, "tag", arm), getattr(a, "run_ctx", a.ctx)
    bucket = getattr(a, "run_bucket", None) or run_ctx  # the step's context bucket (>= run_ctx, see parse_runs)
    grans, s4_mode = getattr(a, "grans", ["op", "block"]), getattr(a, "s4", "g0")
    os.chdir(fresh_tmp(f"pd{tag}_r{rank}_"))
    prog_ = Progress(Path(a.hb_dir) / f"pd_{tag}", rank)
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters, detect_core
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = _engine_log(rank)
    out = Path(a.out)
    fname = out / f"pd_{tag}_rank{rank}.json"
    row = dict(rank=rank, arm=arm, tag=tag, ctx=run_ctx, bucket=bucket, grans=grans, s4_mode=s4_mode, core=a.cores[rank],
               chip=a.cores[rank] // CORES_PER_CHIP)
    fails = []
    if a.cores[rank] // CORES_PER_CHIP != a.cores[4 * (rank // 4)] // CORES_PER_CHIP:
        raise SystemExit(f"rank {rank}: core {a.cores[rank]} is not on its TP group's chip")
    dev = rt.device(0)
    core = detect_core(dev, rank, world, _barrier)
    hbm = HbmPeak(core) if core is not None else None
    pack = json.loads((Path(a.work) / "pack.json").read_text())
    kw = dict(PROFILES[ARM_PROFILE.get(arm, "PD_PREFILL_4C")].engine_kwargs(), model_dir=a.model_dir,
              context_buckets=(bucket,), granularity=grans[0])
    kw["impls"] = dict(kw["impls"], **ARMS[arm])
    pl_file = (getattr(a, "placement_files", None) or {}).get(arm)
    if pl_file:  # --placement (plan 69): the arm's routed-expert table
        kw["moe_placement"] = pl_file
    row["moe_placement"] = kw.get("moe_placement")
    prog_(f"pd {arm}: construct + S1 self-tests")
    t0 = time.time()
    try:
        eng = Engine(EngineConfig(**kw), rank, world, log=log)
        qsa_sh.masked_self_test(dev, a.masked_ctx, T=eng.window, shard=eng.kv_shard, compile_fn=rt.compile,
                                log=lambda m: log(m))
    except Exception as e:  # noqa: BLE001 - S1: report and stop
        row["s1_error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        fname.write_text(json.dumps(row, default=str))
        raise
    eng.progress = prog_.region
    row.update(construct_s=round(time.time() - t0, 1), weight_bytes=eng.weight_bytes, s1="pass",
               impls=dict(eng.ecfg.impls), esplit_pd_self_test=getattr(eng, "esplit_pd_self_test", None))
    if getattr(eng, "esplit_pd_self_test", None) and not getattr(a, "no_k2_timing", False):  # plan 72: K2 / K2 v2
        prog_(f"pd {tag}: K2 timing")
        try:
            row["k2_timing"] = k2_timing(eng, Path(fresh_tmp(f"pd{tag}k2_r{rank}_")))
        except Exception as e:  # noqa: BLE001 - the run stands on its own
            row["k2_timing"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    if hbm is not None:
        row["hbm_constructed"] = hbm.take()
    T, C, G = max(eng.ecfg.prefill_buckets), run_ctx, eng.n_groups
    W = T // eng.window
    prog_(f"pd {tag}: warm-up ({grans[0]})")
    t0 = time.time()
    eng.warmup([("prefill", T, bucket)])
    row[f"warmup_{grans[0]}_s"] = round(time.time() - t0, 1)
    st = eng.stage_list(("prefill", 1))
    row["stage_kinds"] = sorted({s.kind for s in st})
    if hbm is not None:
        row["hbm_warm"] = hbm.take()
    row["phase"] = "warm"
    fname.write_text(json.dumps(row, default=str))
    _barrier()

    if s4_mode == "all":
        prog_(f"pd {tag}: S4 (all groups)")
        res4, f4 = _s4_all_groups(eng, pack, a, rank, world, log)
        fails += f4
        if res4 is not None:
            row["s4"] = res4
        _barrier()
    # ---- quick S4: group 0 only (the oracle sequences teacher-forced, the passkey greedy), other groups idle
    if s4_mode == "g0":
        _s4_group0(eng, pack, a, rank, row, fails, log, prog_, tag, G, W)
    _barrier()
    _attrib_steps(eng, pack, a, rank, row, fails, prog_, tag, grans, hbm, core, fname, T, C, G, W, bucket)


def _s4_group0(eng, pack, a, rank, row, fails, log, prog_, tag, G, W) -> None:
    prog_(f"pd {tag}: S4 (group 0)")
    packer = Packer(G, W, eng.window)
    reqs, graded = {}, {}
    for name, o in pack["oracle"].items():
        reqs[name] = eng.new_request(group=0)
        packer.add(0, name, reqs[name], o["ids"])
        n0 = o["n_prompt"] - 1
        graded[name] = (n0, n0 + len(o["want"]))
    reqs["passkey"] = eng.new_request(group=0)
    packer.add(0, "passkey", reqs["passkey"], pack["passkey"])
    graded["passkey"] = (len(pack["passkey"]) - 1, len(pack["passkey"]))

    def s4_rows(key, s, n, total):
        lo, hi = graded[key]
        return [p - s for p in range(max(lo, s), min(hi, s + n))]

    got4, ids4 = run_packed(eng, packer, s4_rows)
    pk = [int(ids4[(0, "passkey")])]  # the step's next id (all-gathered: every rank has it)
    for _ in range(PASSKEY_STEPS - 1):
        wins = [[(reqs["passkey"], [pk[-1]])] + [None] * (W - 1)] + [[None] * W for _ in range(G - 1)]
        o, env = eng.prefill_windows(wins)
        pk.append(int(o[0][0]))
        del env
    for r in reqs.values():
        eng.release(r)
    if rank == 0:
        from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

        orows = []
        for name, o in pack["oracle"].items():
            lo, _ = graded[name]
            for i in range(len(o["want"])):
                t1, m = top2(got4[name][lo + i])
                orows.append(dict(name=name, i=i, want=o["want"][i], got=int(t1), margin=o["margins"][i],
                                  own_margin=float(m)))
        text = load_tokenizer(a.model_dir).decode(pk)
        gr = grade(orows)
        found = PASSKEY in text.replace(" ", "")
        ok = gr["strong_misses"] == 0 and gr["clear_agreement"] >= 0.95 and found
        row["s4"] = dict(group=0, grade=gr, passkey_text=text, passkey_found=found, passed=ok,
                         first_logit_vs_id=int(got4["passkey"][len(pack["passkey"]) - 1].argmax()) == pk[0])
        if not ok:
            fails.append("S4 (group 0) failed")
        log("S4 " + json.dumps(row["s4"]))


def _s4_all_groups(eng, pack, a, rank, world, log):
    """S4 on every group at once (pd_rank's suite without the control): the oracle sequences teacher-forced and the
    passkey greedy on each group -> (result on rank 0 else None, fails)."""
    import torch.distributed as dist

    T, G = max(eng.ecfg.prefill_buckets), eng.n_groups
    W = T // eng.window
    packer = Packer(G, W, eng.window)
    reqs, graded = {}, {}
    for g in range(G):
        for name, o in pack["oracle"].items():
            reqs[(g, name)] = eng.new_request(group=g)
            packer.add(g, name, reqs[(g, name)], o["ids"])
        reqs[(g, "passkey")] = eng.new_request(group=g)
        packer.add(g, "passkey", reqs[(g, "passkey")], pack["passkey"])
    for name, o in pack["oracle"].items():
        n0 = o["n_prompt"] - 1
        graded[name] = (n0, n0 + len(o["want"]))
    graded["passkey"] = (len(pack["passkey"]) - 1, len(pack["passkey"]))

    def s4_rows(key, s, n, total):
        lo, hi = graded[key]
        return [p - s for p in range(max(lo, s), min(hi, s + n))]

    got4, _ = run_packed(eng, packer, s4_rows)
    orows = []
    for name, o in pack["oracle"].items():
        lo, _ = graded[name]
        for i in range(len(o["want"])):
            t1, m = top2(got4[name][lo + i])
            orows.append(dict(name=name, i=i, want=o["want"][i], got=int(t1), margin=o["margins"][i],
                              own_margin=float(m)))
    pk = [int(got4["passkey"][len(pack["passkey"]) - 1].argmax())]
    for _ in range(PASSKEY_STEPS - 1):
        allp = [None] * world
        dist.all_gather_object(allp, pk[-1])
        wins = [[(reqs[(g, "passkey")], [allp[4 * g]])] + [None] * (W - 1) for g in range(G)]
        o, env = eng.prefill_windows(wins)
        pk.append(o[eng.own][0])
        del env
    for r in reqs.values():
        eng.release(r)
    allr = [None] * world
    dist.all_gather_object(allr, dict(grade=grade(orows), rows=orows, passkey=pk))
    if rank != 0:
        return None, []
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    tok = load_tokenizer(a.model_dir)
    per_group = []
    for g in range(G):
        x = allr[4 * g]
        text = tok.decode(x["passkey"])
        per_group.append(dict(group=g, grade=x["grade"], passkey_text=text,
                              passkey_found=PASSKEY in text.replace(" ", ""),
                              misses=[dict(name=r["name"], i=r["i"], want=r["want"], got=r["got"], margin=r["margin"])
                                      for r in x["rows"] if r["got"] != r["want"] and r["margin"] >= CLEAR]))
    ok = all(pg["grade"]["strong_misses"] == 0 and pg["grade"]["clear_agreement"] >= 0.95 and pg["passkey_found"]
             for pg in per_group)
    agree = len({tuple(r["got"] for r in allr[4 * g]["rows"]) for g in range(G)}) == 1
    res = dict(groups=per_group, passed=ok, groups_identical=agree, passkey_len=len(pack["passkey"]))
    log("S4 " + json.dumps(dict(passed=ok, groups_identical=agree, grades=[pg["grade"] for pg in per_group],
                                passkey_found=[pg["passkey_found"] for pg in per_group])))
    return res, ([] if ok else ["S4 (all groups) failed"])


def _attrib_steps(eng, pack, a, rank, row, fails, prog_, tag, grans, hbm, core, fname, T, C, G, W,
                  bucket=None) -> None:
    """Sessions to C (one per chip), then the C homogeneous step profiled at each granularity in `grans` (the engine
    was built at grans[0]; Engine.set_granularity regroups the same stage list for the others), at context bucket
    `bucket` (default C)."""
    bucket = bucket or C
    arm = tag
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import counters
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    # ---- sessions (one per chip, real text to --ctx) with a state snapshot at the last step boundary <= the
    # fork's depth (one state slot: PD_PREFILL_4C has 16 per group, so one every 8192 tokens ran out past ~114k).
    # --routes-dump (plan 69): every session step's route records counted per layer (set B: these sessions; the fit
    # source run first prefills set A's sessions, counted and released)
    prog_(f"pd {arm}: sessions")
    key = eng.prefill_key(bucket)
    names = route_names(eng, key) if getattr(a, "routes_dump_run", getattr(a, "routes_dump", False)) else []
    if names:  # held route records are region outputs at "op" (a variant region list at coarser granularities)
        row["routes_hold_internal"] = len(eng._held_internal(key, eng.granularity_of(key, T), names))
        row["routes"] = {}
        if getattr(a, "fit_run", False):
            prog_(f"pd {arm}: set A sessions (the fit's counts)")
            sa, _, row["routes"]["A"] = _prefill_sessions(eng, pack["fit_sessions"][:G], G, W, T, names)
            for r in sa.values():
                eng.release(r)
            _barrier()
    d = (C - T) // 32 * 32
    sess, snaps, rb = _prefill_sessions(eng, [pack["sessions"][g][:C] for g in range(G)], G, W, T, names, d)
    if names:
        row["routes"]["B"] = rb
        row["phase"] = "sessions"
        fname.write_text(json.dumps(row, default=str))
    _barrier()

    rs, wins = [], []
    for g in range(G):  # one 2048-token segment per chip ending at --ctx (pd_rank's plan_step / fork)
        base = max([k for k in snaps[g] if k <= d], default=None)
        r = eng.new_request(group=g, prefix=SimpleNamespace(
            depth=d, blocks=list(sess[g].blocks[:d // 32]), slot=snaps[g][base] if base is not None else 0,
            ngram_ctx=pack["sessions"][g][max(0, d - 2):d]))
        rs.append(r)
        toks = pack["sessions"][g][r.seq_len:r.seq_len + T]
        wins.append([(r, toks[k:k + eng.window]) for k in range(0, T, eng.window)])

    timing, profs = {}, {}
    prof_root = Path(fresh_tmp(f"pd{arm}prof_r{rank}_"))
    for gi, g in enumerate(grans):
        reps = getattr(a, GRAN_REPS.get(g, "homog_reps"))
        try:
            if gi:
                prog_(f"pd {arm}: warm-up ({g})")
                eng.set_granularity(g, g)
                t0 = time.time()
                eng.warmup([("prefill", T, bucket)])
                row[f"warmup_{g}_s"] = round(time.time() - t0, 1)
                _barrier()
            prog_(f"pd {arm}: homogeneous {C} at bucket {bucket} ({g})")
            timing[g], profs[g] = _profiled_steps(eng, wins, bucket, reps, prof_root / g, prog_)
        except Exception as e:  # noqa: BLE001 - the other granularities stand on their own
            if gi == 0:
                raise
            row[f"{g}_error"] = f"{type(e).__name__}: {str(e)[:500]}"
            fails.append(f"{g} step raised: {row[f'{g}_error'][:200]}")
        _barrier()
    # ---- the step's outputs (arm E against W / A on the same inputs, summary "esplit_vs_served"): each window's
    # last-row logits and next id, per group, kept by the group's TP rank 0
    prog_(f"pd {arm}: step outputs")
    try:
        import torch

        o, env = eng.prefill_windows(wins, C=bucket, advance=False, hold=(eng.last_layer,))
        # every rank: its last-layer stream's bytes (plan 72: F bitwise E on every rank), and the same step again
        row["out_sha"] = _sha(env[eng.last_layer])
        _, env2 = eng.prefill_windows(wins, C=bucket, advance=False, hold=(eng.last_layer,))
        row["out_sha_repeat_equal"] = _sha(env2[eng.last_layer]) == row["out_sha"]
        del env2
        lg = rows_logits(eng, env, [w * eng.window + eng.window - 1 for w in range(W)], T)
        del env
        if eng.tp_rank == 0:
            torch.save(dict(group=eng.own, ids=list(o[eng.own]), logits=lg.to(torch.bfloat16)),
                       Path(a.out) / f"pd_{arm}_out_g{eng.own}.pt")
        row["out_ids"] = [list(x) for x in o]
    except Exception as e:  # noqa: BLE001 - the timing stands on its own
        row["out_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        fails.append(f"step outputs raised: {row['out_error'][:200]}")
    _barrier()
    for r in rs + list(sess.values()):
        eng.release(r)
    _barrier()
    prog_(f"pd {arm}: profile export")
    for k, p in profs.items():
        try:
            p["executions"] = export_executions(p["root"])
        except Exception as e:  # noqa: BLE001
            p["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    if hbm is not None:
        pk_ = hbm.take()
        row.update(hbm_end=pk_, hbm_counters=counters(core))
        peak = max(row.get("hbm_constructed", (0,))[0], row.get("hbm_warm", (0,))[0], pk_[0])
        row["hbm_peak_bytes"] = peak
        if peak > HBM_KILL:
            fails.append(f"HBM peak {peak / 1e9:.2f} GB > 24.6 GB")
    row.update(timing=timing, profiles=profs, fails=fails, phase="done")
    fname.write_text(json.dumps(row, default=str))
    _barrier()
    prog_(f"pd {arm}: done")


def _sha(t) -> str:
    import hashlib

    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.view(-1).view(__import__("torch").uint8).numpy().tobytes()).hexdigest()[:32]


def _prefill_sessions(eng, seqs, G, W, T, names=(), snap_depth=None):
    """One session per group, seqs[g] prefilled in T-token steps of W windows; names: route records counted on
    every step whose windows are all full (add_route_counts). snap_depth: a state snapshot at the last step boundary
    <= it -> (requests {g: req}, snapshots {g: {depth: slot}}, route counts or None)."""
    sess = {g: eng.new_request(group=g) for g in range(G)}
    snaps = {g: {} for g in range(G)}
    acc, rows, steps, skipped = {}, 0, 0, 0
    C = len(seqs[0])
    for s in range(0, C, T):
        wins = [[(sess[g], seqs[g][s + w * eng.window:s + (w + 1) * eng.window]) for w in range(W)] for g in range(G)]
        _, env = eng.prefill_windows(wins, hold=tuple(names))
        if names and all(len(c) == eng.window for gw in wins for _, c in gw):
            rows += add_route_counts(acc, env, names)
            steps += 1
        elif names:
            skipped += 1
        del env
        if snap_depth is not None and s + T == snap_depth // T * T:
            for g in range(G):
                snaps[g][s + T] = eng.snapshot(sess[g])
    routes = dict(rows=rows, steps=steps, skipped_steps=skipped, tokens=C,
                  phys={L: c.tolist() for L, c in sorted(acc.items())}) if names else None
    return sess, snaps, routes


# ------------------------------------------------------------------------------------------- analysis (parent)
def _med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def analyze_rank(d: dict, key: str) -> dict:
    """One rank's profiled homogeneous section: map executions to launches in launch order, after the count and
    offset checks; per step device busy / span / gaps and host wall."""
    p = d["profiles"][key]
    if p.get("export_error"):
        return dict(error=p["export_error"])
    ex = p["executions"]
    n, reps = p["n_regions"], p["reps"]
    want = 2 * reps * n
    if len(ex) != p["launches"] or p["launches"] != want or len(p["rec"]) != want:
        return dict(error=f"count check: {len(ex)} executions, {p['launches']} launches, {len(p['rec'])} host "
                          f"records, expected {want} (= 2 x {reps} steps x {n} regions)")
    names = [x[2] for x in p["rec"]]
    if names[:n] * (2 * reps) != names:
        return dict(error="launch-order check: region names do not repeat per step")
    steps = [ex[i * n:(i + 1) * n] for i in range(2 * reps)]
    hosts = [p["rec"][i * n:(i + 1) * n] for i in range(2 * reps)]
    # offset check (sync steps): device start of region 0 minus host launch record of region 0, either clock
    best = None
    for ci in (0, 1):
        off = [s[0][0] - h[0][ci] / 1e6 for s, h in zip(steps[:reps], hosts[:reps])]
        m = statistics.median(off)
        dev = max(abs(o - m) for o in off[1:])
        if best is None or dev < best[0]:
            best = (dev, ci)
    if best[0] > 1.0:
        return dict(error=f"offset check: device-start - host-launch varies by {best[0]:.3f} ms over sync steps")
    marks = {m[0]: m for m in p["marks"] if m[0] == "queued"}
    sync = []
    for i in range(1, reps):  # step 0 after the profiler start dropped
        s = steps[i]
        busy = sum(x[2] for x in s)
        span = s[-1][1] - s[0][0]
        gaps = [s[k][0] - s[k - 1][1] for k in range(1, n)]
        wall = d["timing"][key]["sync_wall_ms"][i]
        sync.append(dict(busy=busy, span=span, gaps=gaps, wall=wall, region=[x[2] for x in s]))
    q = steps[reps:]
    qper = [q[i][-1][1] - q[i - 1][-1][1] for i in range(1, reps)]
    qbusy = [sum(x[2] for x in s) for s in q]
    return dict(
        offset_check_ms=round(best[0], 3), clock=("monotonic", "realtime")[best[1]],
        sync=dict(wall_ms=_med([x["wall"] for x in sync]), busy_ms=_med([x["busy"] for x in sync]),
                  span_ms=_med([x["span"] for x in sync]),
                  wall_minus_busy_ms=_med([x["wall"] - x["busy"] for x in sync]),
                  wall_minus_span_ms=_med([x["wall"] - x["span"] for x in sync]),
                  gaps_sum_ms=_med([sum(x["gaps"]) for x in sync]),
                  region_ms=[_med([x["region"][k] for x in sync]) for k in range(n)],
                  gap_before_ms=[None] + [_med([x["gaps"][k - 1] for x in sync]) for k in range(1, n)]),
        queued=dict(device_period_ms=_med(qper), busy_ms=_med(qbusy),
                    host_wall_per_step_ms=d["timing"][key]["queued_wall_ms_per_step"],
                    host_launch_ms=d["timing"][key]["queued_launch_ms"], marks=bool(marks)))


def summarize(out: Path, world: int, rc_ctl: int, rc_pd: int, a) -> dict:
    data = json.loads(STEPS_FILE.read_text())
    price = {int(k): v["ms"] for k, v in data["homogeneous"].items() if isinstance(v, dict)}
    ranks = []
    for r in range(world):
        f = out / f"pd_rank{r}.json"
        ranks.append(json.loads(f.read_text()) if f.is_file() else None)
    S = dict(rc_control=rc_ctl, rc_pd=rc_pd, env=env_meta(), args=vars(a), kills=[], flags=[])
    suites = json.loads((out / "pd_suites.json").read_text()) if (out / "pd_suites.json").is_file() else {}
    ctl = json.loads((out / "control.json").read_text()) if (out / "control.json").is_file() else None
    S["control"] = ctl and dict(construct_s=ctl["construct_s"], warmup_s=ctl["warmup_s"],
                                oracle=ctl["oracle"]["grade"], passkey=ctl["passkey"],
                                s3_noise=ctl["s3_noise"])
    S["suites"] = {k: (v if k != "s3" else dict(v, rows=v["rows"][:8])) for k, v in suites.items()}
    have = [d for d in ranks if d]
    s1_err = [(d["rank"], d["s1_error"]) for d in have if d.get("s1_error")]
    if s1_err or len(have) < world:
        S["kills"].append(dict(line=1, why="S1 error" if s1_err else f"{world - len(have)} ranks wrote nothing",
                               detail=s1_err[:4]))
    late = [d["rank"] for d in have if d.get("s1") == "pass" and d.get("phase") != "done"]
    if late:  # S1 passed and the rank wrote its warm row, then stopped (the log has the traceback)
        S["kills"].append(dict(line=2, why=f"ranks {late} stopped after S1 and warm-up (suites / timing not "
                                           f"completed)"))
    S["per_rank"] = [dict(rank=d["rank"], core=d["core"], chip=d["chip"], construct_s=d.get("construct_s"),
                          warmup_s=d.get("warmup_s"), hbm_peak_gb=round(d.get("hbm_peak_bytes", 0) / 1e9, 3),
                          weight_gb=round(d.get("weight_bytes", 0) / 1e9, 3), fails=d.get("fails"))
                     for d in have]
    for d in have:
        for f in d.get("fails") or []:
            line = 3 if f.startswith("HBM") else 4 if f.startswith("warm-up") else 2
            S["kills"].append(dict(line=line, rank=d["rank"], why=f))
    if rc_pd == 124:
        S["kills"].append(dict(line=4, why="watchdog stall (no progress for --stall-s)"))
    S["timing"] = {}
    for key in sorted({k for d in have for k in d.get("profiles", {})}, key=int):
        per = {d["rank"]: analyze_rank(d, key) for d in have if key in d.get("profiles", {})}
        ok = {r: v for r, v in per.items() if "error" not in v}
        e = dict(ranks_ok=len(ok), problems={r: v["error"] for r, v in per.items() if "error" in v})
        if ok:
            r0 = ok[min(ok)]
            n = len(r0["sync"]["region_ms"])
            e.update(
                bucket=a.ctx, plan42_price_ms=price.get(int(key)),
                sync_wall_ms_rank0=r0["sync"]["wall_ms"],
                sync_busy_ms_max=max(v["sync"]["busy_ms"] for v in ok.values()),
                sync_busy_ms_min=min(v["sync"]["busy_ms"] for v in ok.values()),
                sync_span_ms_max=max(v["sync"]["span_ms"] for v in ok.values()),
                wall_minus_busy_ms_med=_med([v["sync"]["wall_minus_busy_ms"] for v in ok.values()]),
                wall_minus_span_ms_med=_med([v["sync"]["wall_minus_span_ms"] for v in ok.values()]),
                gaps_sum_ms_med=_med([v["sync"]["gaps_sum_ms"] for v in ok.values()]),
                queued_wall_ms_per_step=r0["queued"]["host_wall_per_step_ms"],
                queued_device_period_ms_med=_med([v["queued"]["device_period_ms"] for v in ok.values()]),
                regions=[dict(name=ranks[min(ok)]["region_names"][k] if ranks[min(ok)].get("region_names") else k,
                              device_ms_med=_med([v["sync"]["region_ms"][k] for v in ok.values()]),
                              device_ms_max=max(v["sync"]["region_ms"][k] for v in ok.values()),
                              gap_before_ms_med=_med([v["sync"]["gap_before_ms"][k] for v in ok.values()]))
                         for k in range(n)],
                per_rank={r: dict(busy=v["sync"]["busy_ms"], wall_minus_span=v["sync"]["wall_minus_span_ms"],
                                  gaps=v["sync"]["gaps_sum_ms"], offset_check_ms=v["offset_check_ms"],
                                  clock=v["clock"]) for r, v in ok.items()})
        S["timing"][key] = e
    if have and have[0].get("timing", {}).get("mixed"):
        mx = have[0]["timing"]["mixed"]
        S["mixed"] = [dict(index=m["index"], plan42_ms=m["plan42_ms"], wall_ms=_med(m["wall_ms"][1:] or m["wall_ms"]),
                           tokens=m["tokens"]) for m in mx]
        tot_w = sum(x["wall_ms"] for x in S["mixed"])
        tot_p = sum(x["plan42_ms"] for x in S["mixed"])
        S["mixed_total"] = dict(wall_ms=tot_w, plan42_ms=tot_p, ratio=tot_w / tot_p if tot_p else None,
                                ms_per_8192_tokens=tot_w / max(sum(x["tokens"] for x in S["mixed"]), 1) * 8192)
    h = S["timing"].get(str(a.ctx))
    if h and h.get("sync_wall_ms_rank0") and h.get("plan42_price_ms"):
        ratio = h["sync_wall_ms_rank0"] / h["plan42_price_ms"]
        h["ratio_vs_plan42"] = ratio
        if ratio > 1.25:
            S["kills"].append(dict(line=5, why=f"{a.ctx} homogeneous step {h['sync_wall_ms_rank0']:.1f} ms = "
                                               f"{ratio:.2f}x plan 42's {h['plan42_price_ms']} ms (attribution: "
                                               f"per-region table)"))
        elif ratio < 0.75:
            S["flags"].append(f"{a.ctx} homogeneous step below 0.75x plan 42's price ({ratio:.2f}x)")
        if (h.get("wall_minus_busy_ms_med") or 0) > 107 * 2:
            S["flags"].append("wall minus device > 2x the sim's fixed + host (107 ms)")
    return S


# plan 42's per-part prices (pd_steps_j147.json homogeneous[C]["br"], "pre." dropped) <- the op-granularity terms
PLAN42_TERMS = {"gdn": ("gdn",), "hc": ("hc",), "ple": ("ple",), "qsa_front": ("qsa_front.proj", "qsa_front.scores"),
                "qsa_sel": ("qsa_sel", "qsa_sel.cat"),
                "qsa_back": ("qsa_back",), "moe": ("moe.router", "moe.map", "moe.experts", "moe.combine", "moe.shared",
                                                   "moe.epilogue", "moe.block"),
                "a2a": ("a2a.ag", "a2a.rs"), "coll": ("coll.ag", "coll.rs"), "fixed": ("embed", "head")}


def region_term(name: str, kinds) -> str:
    """The attribution term of one op-granularity region (its single stage's kind and name)."""
    k = kinds[0] if len(kinds) == 1 else "+".join(kinds)
    if k.startswith("moe_"):  # moe_router / _map / _experts / _combine / _shared / _epilogue / _block
        return "moe." + k[4:]
    if name.endswith(".moe.ag"):
        return "a2a.ag"
    if name.endswith(".moe.rs"):
        return "a2a.rs"
    if name.endswith(".attn.ag"):
        return "coll.ag"
    if name.endswith(".attn.ar"):
        return "coll.rs"
    if k.startswith("gdn_"):
        return "gdn"
    if k == "qsa_proj":
        return "qsa_front.proj"
    if k in ("qsa_scores", "qsa_prefill_front"):
        return "qsa_front.scores"
    if k == "qsa_select":
        return "qsa_sel"
    if k == "qsa_cat":
        return "qsa_sel.cat"
    if k == "qsa_prefill_back":
        return "qsa_back"
    if k.startswith("hc_") and k != "hc_mix_final":
        return "hc"
    if k.startswith("ple"):
        return "ple"
    if name.startswith("s.embed"):
        return "embed"
    return "head"


def moe_imbalance(names: list, per_rank: dict) -> dict:
    """Per layer, the prefill MoE block's compute regions (every ".moe." region but the all-gather / reduce-scatter)
    summed per rank -> the slowest / median / fastest rank, plus the pure collectives (per-region minimum over ranks):
    the critical path is pure AG + slowest compute + pure RS."""
    idx = {}
    for k, nm in enumerate(names):
        if ".moe." in nm:
            idx.setdefault(nm.split(".")[0], {})[nm.split(".moe.", 1)[1]] = k
    rows, tot = [], dict(ag_min=0.0, rs_min=0.0, comp_min=0.0, comp_med=0.0, comp_max=0.0)
    for L, m in idx.items():
        comp = [sum(v[k] for x, k in m.items() if x not in ("ag", "rs")) for v in per_rank.values()]
        ag = min(v[m["ag"]] for v in per_rank.values()) if "ag" in m else 0.0
        rs = min(v[m["rs"]] for v in per_rank.values()) if "rs" in m else 0.0
        r = dict(layer=L, comp_min=min(comp), comp_med=_med(comp), comp_max=max(comp), ag_min=ag, rs_min=rs)
        rows.append(r)
        for k in tot:
            tot[k] += r[k]
    tot["critical_path"] = tot["ag_min"] + tot["comp_max"] + tot["rs_min"]
    tot["layers"] = len(rows)
    return dict(total=tot, layers=rows)


def region_excess(op_names: list, op_ms: dict, names: list, ms: dict) -> list:
    """Each region of a coarser granularity ("first..last" stage names) against the sum of the op regions it holds,
    per rank, then the median over ranks."""
    pos = {n: k for k, n in enumerate(op_names)}
    out = []
    for j, name in enumerate(names):
        a_, b_ = (name.split("..") + [name])[:2]
        if a_ not in pos or b_ not in pos:
            out.append(dict(name=name, error="stage names not in the op profile"))
            continue
        i0, i1 = pos[a_], pos[b_]
        ranks = [r for r in ms if r in op_ms]
        opsum = [sum(op_ms[r][i0:i1 + 1]) for r in ranks]
        reg = [ms[r][j] for r in ranks]
        out.append(dict(name=name, n_ops=i1 - i0 + 1, op_sum_ms_med=_med(opsum), region_ms_med=_med(reg),
                        excess_ms_med=_med([x - y for x, y in zip(reg, opsum)])))
    return out


def summarize_attrib(out: Path, world: int, a, rcs: dict) -> dict:
    """rcs: {run tag: rc}; each run's rank files pd_{tag}_rank{r}.json (tag = arm for --arms runs)."""
    data = json.loads(STEPS_FILE.read_text())
    S = dict(env=env_meta(), args=vars(a), rc=rcs, plan42={}, arms={}, fails=[])
    for arm in rcs:
        ranks = [json.loads(f.read_text()) if (f := out / f"pd_{arm}_rank{r}.json").is_file() else None
                 for r in range(world)]
        have = [d for d in ranks if d]
        ctx = next((d.get("ctx") for d in have if d.get("ctx")), a.ctx)
        h42 = data["homogeneous"].get(str(ctx))
        br = {k[4:]: v for k, v in h42["br"].items()} if h42 else {}
        if h42:
            S["plan42"][str(ctx)] = dict(ms=h42["ms"], br=br)
        A = dict(ranks=len(have), ctx=ctx, bucket=next((d.get("bucket") for d in have if d.get("bucket")), ctx),
                 s1_errors=[(d["rank"], d["s1_error"]) for d in have if d.get("s1_error")],
                 not_done=[d["rank"] for d in have if d.get("phase") != "done"],
                 fails={d["rank"]: d["fails"] for d in have if d.get("fails")},
                 construct_s=_med([d.get("construct_s") for d in have]),
                 warmup_s={g: _med([d.get(f"warmup_{g}_s") for d in have])
                           for g in ("op", "mixer", "layer", "block") if any(f"warmup_{g}_s" in d for d in have)},
                 hbm_peak_gb=max([round(d.get("hbm_peak_bytes", 0) / 1e9, 3) for d in have], default=None),
                 impls=have[0].get("impls") if have else None, s4=next((d["s4"] for d in have if "s4" in d), None),
                 plan42_ms=h42["ms"] if h42 else None, moe_placement=have[0].get("moe_placement") if have else None,
                 routes_hold_internal=max([d.get("routes_hold_internal", 0) for d in have], default=None))
        st = [d["esplit_pd_self_test"] for d in have if d.get("esplit_pd_self_test")]
        if st:  # the arm's startup self-test (every rank passed it, or construction raised)
            try:
                A["esplit_self_test"] = dict(
                    ranks=len(st), layer_rel_max=max(x["layer"]["rel"] for x in st),
                    layer_rel_min=min(x["layer"]["rel"] for x in st),
                    es_dr_rel_max=max(r["rel"] for x in st for r in x["es_dr"]),
                    es_dr_rel_fp32_max=max(r["rel_fp32"] for x in st for r in x["es_dr"]),
                    k1_rows_differ_max=max(x["k1"]["rows_differ"] for x in st),
                    k1_w_maxabs=max(x["k1"]["w_maxabs"] for x in st),
                    k2_stage_rows_max=max(x["k2"]["stage_rows"] for x in st), nmb=st[0].get("nmb"),
                    secs_med=_med([x.get("secs") for x in st]))
            except (KeyError, TypeError, ValueError) as e:
                A["esplit_self_test"] = dict(error=f"{type(e).__name__}: {e}", raw_rank0=st[0])
        for f in A["fails"].values():
            S["fails"] += [f"{arm}: {x}" for x in f]
        keys = list(dict.fromkeys(k for d in have for k in d.get("profiles", {})))
        op_ok = None
        for key in sorted(keys, key=lambda k: k != "op"):
            per = {d["rank"]: analyze_rank(d, key) for d in have if key in d.get("profiles", {})}
            ok = {r: v for r, v in per.items() if "error" not in v}
            e = dict(ranks_ok=len(ok), problems={r: v["error"] for r, v in per.items() if "error" in v})
            if ok:
                r0 = ranks[min(ok)]["profiles"][key]
                names, kinds = r0["region_names"], r0["region_kinds"]
                e.update(wall_ms_med=_med([v["sync"]["wall_ms"] for v in ok.values()]),
                         busy_ms_med=_med([v["sync"]["busy_ms"] for v in ok.values()]),
                         busy_ms_max=max(v["sync"]["busy_ms"] for v in ok.values()),
                         span_ms_med=_med([v["sync"]["span_ms"] for v in ok.values()]),
                         wall_minus_busy_ms_med=_med([v["sync"]["wall_minus_busy_ms"] for v in ok.values()]),
                         gaps_sum_ms_med=_med([v["sync"]["gaps_sum_ms"] for v in ok.values()]),
                         queued_device_period_ms_med=_med([v["queued"]["device_period_ms"] for v in ok.values()]),
                         queued_wall_ms_per_step=_med([v["queued"]["host_wall_per_step_ms"] for v in ok.values()]),
                         n_regions=len(names))
                rms = {r: v["sync"]["region_ms"] for r, v in ok.items()}
                if key == "op":  # per term: each rank's sum over its regions, then median / min / max over ranks
                    op_ok = (names, rms)
                    terms = [region_term(n, k) for n, k in zip(names, kinds)]
                    tsum = {r: {} for r in ok}
                    for r, v in ok.items():
                        for t, ms in zip(terms, v["sync"]["region_ms"]):
                            tsum[r][t] = tsum[r].get(t, 0.0) + ms
                    tab = {}
                    for t in dict.fromkeys(terms):
                        xs = [tsum[r][t] for r in ok]
                        # pure: per region the minimum over ranks (no wait on the slowest rank), summed
                        pure = sum(min(rms[r][k] for r in ok) for k, tt in enumerate(terms) if tt == t)
                        tab[t] = dict(med=_med(xs), min=min(xs), max=max(xs), pure=pure, n_regions=terms.count(t))
                    e["terms"] = tab
                    gaps = {}
                    for g, members in PLAN42_TERMS.items():
                        xs = [sum(tsum[r].get(t, 0.0) for t in members) for r in ok]
                        mins = sum(tab[t]["min"] for t in members if t in tab)
                        gaps[g] = dict(measured_med=_med(xs), measured_sum_of_term_min=mins, plan42=br.get(g),
                                       gap_med=_med(xs) - br.get(g, 0.0))
                    gaps["host+entry"] = dict(measured_med=e["wall_minus_busy_ms_med"],
                                              plan42=br.get("host", 0) + br.get("entry", 0))
                    e["vs_plan42"] = gaps
                    e["moe_imbalance"] = moe_imbalance(names, rms)
                    e["expert_skew"] = expert_skew(names, rms)
                else:
                    e["regions"] = [dict(name=names[k], device_ms_med=_med([v["sync"]["region_ms"][k]
                                                                             for v in ok.values()]))
                                    for k in range(len(names))]
                    if op_ok is not None:
                        e["vs_op"] = region_excess(op_ok[0], op_ok[1], names, rms)
            A[key] = e
        S["arms"][arm] = A
    pairs = {}  # arm E (fp8_esplit_pd) against W (fp8_ws_dq; else A, j250's served arm) at one context: ON - OFF
    for tag, v in S["arms"].items():
        off = (S["arms"].get("W" + tag[1:]) or S["arms"].get("A" + tag[1:])) if tag.startswith("E") else None
        if not off:
            continue
        pairs[tag[1:]] = {g: dict(on_wall=v[g]["wall_ms_med"], off_wall=off[g]["wall_ms_med"],
                                  delta_wall=v[g]["wall_ms_med"] - off[g]["wall_ms_med"],
                                  on_busy=v[g]["busy_ms_med"], off_busy=off[g]["busy_ms_med"],
                                  delta_busy=v[g]["busy_ms_med"] - off[g]["busy_ms_med"],
                                  on_busy_max=v[g].get("busy_ms_max"), off_busy_max=off[g].get("busy_ms_max"))
                          for g in ("op", "mixer", "layer", "block")
                          if v.get(g, {}).get("wall_ms_med") is not None
                          and off.get(g, {}).get("wall_ms_med") is not None}
    for k, pr in pairs.items():
        off = "W" + k if "W" + k in S["arms"] else "A" + k
        pr["moe_routed"] = dict(on=(S["arms"]["E" + k].get("impls") or {}).get("moe_routed"),
                                off=(S["arms"][off].get("impls") or {}).get("moe_routed"))
        pr["outputs"] = compare_outputs(out, "E" + k, off, world // 4)
    if pairs:
        S["esplit_vs_served"] = pairs
    x8 = {k[1:]: plan72_pair(out, S, "E" + k[1:], k, world) for k in S["arms"]
          if k.startswith("F") and "E" + k[1:] in S["arms"]}
    if x8:
        S["x8_vs_e"] = x8
    if "A" in S["arms"] and "B" in S["arms"]:
        ta, tb = S["arms"]["A"].get("op", {}).get("terms"), S["arms"]["B"].get("op", {}).get("terms")
        if ta and tb:
            S["b_minus_a_ms"] = {t: (tb.get(t, {}).get("med") or 0.0) - (ta.get(t, {}).get("med") or 0.0)
                                 for t in dict.fromkeys(list(ta) + list(tb))}
        ba, bb = S["arms"]["A"].get("block", {}), S["arms"]["B"].get("block", {})
        if ba.get("wall_ms_med") and bb.get("wall_ms_med"):
            S["block_b_minus_a_ms"] = dict(wall=bb["wall_ms_med"] - ba["wall_ms_med"],
                                           busy=bb["busy_ms_med"] - ba["busy_ms_med"])
    return S


def moe_layer_regions(out: Path, tag: str, world: int, gran: str = "layer") -> dict:
    """The arm's MoE regions at `gran` (the region holding a moe_experts stage), per layer: each rank's device ms
    (analyze_rank's median over the sync steps) -> {"gdn" / "qsa": {layer: (rank mean, rank max)}}."""
    import re

    ranks = [json.loads(f.read_text()) for r in range(world) if (f := out / f"pd_{tag}_rank{r}.json").is_file()]
    per, names, kinds = {}, None, None
    for d in ranks:
        if gran not in d.get("profiles", {}):
            continue
        v = analyze_rank(d, gran)
        if "error" in v:
            continue
        names, kinds = d["profiles"][gran]["region_names"], d["profiles"][gran]["region_kinds"]
        per[d["rank"]] = v["sync"]["region_ms"]
    if not per:
        return {}
    qsa = {int(m.group(1)) for n, k in zip(names, kinds) if any(x.startswith("qsa_") for x in k)
           for m in [re.match(r"L(\d+)\.", n)] if m}
    out_ = {"gdn": {}, "qsa": {}}
    for i, (n, k) in enumerate(zip(names, kinds)):
        m = re.match(r"L(\d+)\.", n)
        if "moe_experts" in k and m:
            xs = [v[i] for v in per.values()]
            out_["qsa" if int(m.group(1)) in qsa else "gdn"][int(m.group(1))] = (sum(xs) / len(xs), max(xs))
    return out_


def plan72_pair(out: Path, S: dict, e: str, f: str, world: int) -> dict:
    """Plan 72's job-1 read-out, F (fp8_esplit_pd8) against E (fp8_esplit_pd) at one context, PLAN72's frozen lines:
    the MoE region per GDN layer (rank mean, median over layers) at "layer", the step's wall and busy (median over
    ranks), K2 / K2 v2 alone (k2_timing), each MoE region kind's collective offsets (rank mean of cc_offsets), the
    outputs (every rank's last-layer stream bytes, the groups' window-last logits and ids) and the self-tests."""
    L = PLAN72
    rows = {t: [json.loads(x.read_text()) for r in range(world) if (x := out / f"pd_{t}_rank{r}.json").is_file()]
            for t in (e, f)}
    R = dict(lines=L, arms=dict(E=e, F=f))
    reg = {t: moe_layer_regions(out, t, world) for t in (e, f)}
    for t, rg in reg.items():
        for c in ("gdn", "qsa"):
            xs = sorted(v[0] for v in rg.get(c, {}).values())
            R[f"moe_region_{c}_ms_{t}"] = dict(median=_med(xs), mean=sum(xs) / len(xs) if xs else None, layers=len(xs),
                                               rank_max_median=_med([v[1] for v in rg.get(c, {}).values()]))
    st = {t: S["arms"].get(t, {}).get("layer", {}) for t in (e, f)}
    R["step"] = {t: dict(wall_ms=st[t].get("wall_ms_med"), busy_ms=st[t].get("busy_ms_med")) for t in (e, f)}
    if st[e].get("wall_ms_med") is not None and st[f].get("wall_ms_med") is not None:
        R["step_delta_wall_ms"] = st[f]["wall_ms_med"] - st[e]["wall_ms_med"]
        R["step_delta_busy_ms"] = st[f]["busy_ms_med"] - st[e]["busy_ms_med"]
    k2 = [d.get("k2_timing") or {} for d in rows[f] + rows[e]]
    R["k2"] = dict(k2_us_med=_med([x["k2_us"] for x in k2 if "k2_us" in x]),
                   k2v2_us_med=_med([x["k2v2_us"] for x in k2 if "k2v2_us" in x]),
                   k2v2_us_max=max([x["k2v2_us"] for x in k2 if "k2v2_us" in x], default=None),
                   tables_equal=all(x.get("tables_equal", False) for x in k2) if k2 else None,
                   errors=[x["error"] for x in k2 if "error" in x][:3])
    cc = {}
    for t in (e, f):
        acc = {}
        for d in rows[t]:
            for kd, v in ((d.get("profiles", {}).get("layer", {}).get("cc")) or {}).items():
                if ".moe." in kd and isinstance(v, dict):
                    acc.setdefault(kd, []).append(v)
        cc[t] = {kd: dict(ranks=len(vs), span_us=round(sum(v["span_us"] for v in vs) / len(vs), 1),
                          cc=[[round(sum(v["cc"][j][0] for v in vs) / len(vs), 1),
                               round(sum(v["cc"][j][1] for v in vs) / len(vs), 1)]
                              for j in range(min(len(v["cc"]) for v in vs))])
                 for kd, vs in acc.items()}
    R["cc_offsets_us"] = cc  # per kind: [start offset, duration] per collective in start order (rank mean)
    sha = {t: {d["rank"]: d.get("out_sha") for d in rows[t]} for t in (e, f)}
    R["outputs"] = dict(ranks_bitwise=sum(1 for r, v in sha[f].items() if v and v == sha[e].get(r)),
                        ranks=len(sha[f]), differ=[r for r, v in sha[f].items() if not v or v != sha[e].get(r)],
                        repeat_equal={t: all(d.get("out_sha_repeat_equal", False) for d in rows[t]) for t in (e, f)},
                        logits=compare_outputs(out, f, e, world // 4))
    lg = R["outputs"]["logits"]
    R["outputs"]["bitwise"] = (R["outputs"]["ranks_bitwise"] == world and not lg.get("error")
                               and lg.get("logits_rel_max") == 0.0 and not lg.get("flips"))
    x8st = [(d.get("esplit_pd_self_test") or {}).get("x8") for d in rows[f]]
    R["self_test"] = dict(ranks=sum(1 for x in x8st if x), fails=sorted({c for x in x8st if x for c in x["fails"]}),
                          s1_errors=[d["rank"] for d in rows[f] + rows[e] if d.get("s1_error")])
    R["self_test"]["pass"] = (R["self_test"]["ranks"] == world and not R["self_test"]["fails"]
                              and not R["self_test"]["s1_errors"])
    reg_f = R[f"moe_region_gdn_ms_{f}"]["median"]
    dl = R.get("step_delta_wall_ms")
    if not R["self_test"]["pass"] or not R["outputs"]["bitwise"] or (reg_f is not None and reg_f > L["kill_region_ms"]):
        R["verdict"] = "KILL"
    elif reg_f is not None and dl is not None and reg_f <= L["go_region_ms"] and dl <= L["go_step_delta_ms"]:
        R["verdict"] = "GO"
    else:
        R["verdict"] = "BETWEEN" if reg_f is not None and dl is not None else "INCOMPLETE"
    return R


def plan69_report(S: dict, out: Path, runs: list, fit_src: dict) -> dict:
    """Plan 69's feasibility read-out (PLAN69's frozen lines) from the summary's arms and the route dumps: per run
    S (expert_skew) and the step; per context Delta step and S_P1 / S_P0; P0 / P1 S4; the fit's predicted unit max /
    mean of both tables in-sample (set A) and held out (set B, P0's sessions); P1's realized balance on its own
    device routes and their logical agreement with P0's on the same sessions; the verdict."""
    from . import moe_placement_fit as F

    L = PLAN69
    R = dict(lines=L, runs={}, pairs={})
    for r in runs:
        v = S["arms"].get(r["tag"]) or {}
        st, sk = v.get(L["step_gran"]) or {}, (v.get("op") or {}).get("expert_skew") or {}
        R["runs"][r["tag"]] = dict(arm=r["arm"], ctx=r["ctx"], table=v.get("moe_placement"), S_ms=sk.get("total_ms"),
                                   experts_mean_ms=sk.get("mean_ms"), step_wall_ms=st.get("wall_ms_med"),
                                   step_busy_ms=st.get("busy_ms_med"),
                                   step_queued_period_ms=st.get("queued_device_period_ms_med"),
                                   s4=(v.get("s4") or {}).get("passed"))

    def dump(tag):
        f = out / f"routes_{tag}.json"
        return json.loads(f.read_text()) if f.is_file() else None

    for arm, src_tag in fit_src.items():
        src = next(r["arm"] for r in runs if r["tag"] == src_tag)
        P = dict(control=src, fitted=arm, ctx={}, missing=[])
        rr = {(r["arm"], r["ctx"]): R["runs"][r["tag"]] for r in runs}
        for ctx in sorted({r["ctx"] for r in runs}):
            c0, c1 = rr.get((src, ctx)), rr.get((arm, ctx))
            if not (c0 and c1) or None in (c0["step_wall_ms"], c1["step_wall_ms"], c0["S_ms"], c1["S_ms"]):
                P["missing"].append(f"{ctx}: the step or S of {src} / {arm}")
                continue
            P["ctx"][ctx] = dict(delta_step_ms=c0["step_wall_ms"] - c1["step_wall_ms"],
                                 delta_busy_ms=c0["step_busy_ms"] - c1["step_busy_ms"],
                                 delta_queued_ms=(c0["step_queued_period_ms"] - c1["step_queued_period_ms"]
                                                  if None not in (c0["step_queued_period_ms"],
                                                                  c1["step_queued_period_ms"]) else None),
                                 S_control_ms=c0["S_ms"], S_fitted_ms=c1["S_ms"],
                                 S_ratio=c1["S_ms"] / c0["S_ms"] if c0["S_ms"] else None,
                                 s4_control=c0["s4"], s4_fitted=c1["s4"])
        # the fit's prediction: both tables on set A (in-sample) and on set B (P0's sessions, the longest run)
        try:
            da = dump(src_tag)
            tab0 = F.load_table(da["table"])
            tab1 = F.load_table(str((out / f"moe_placement_{arm}.json").resolve()))
            sets = {"A": F.counts_from_dump(da)["A"]}
            b0 = [r for r in runs if r["arm"] == src and dump(r["tag"])]
            if b0:
                sets["B"] = F.counts_from_dump(dump(max(b0, key=lambda r: r["ctx"])["tag"]))["B"]
            pred = {}
            for t, tab in ((src, tab0), (arm, tab1)):
                pred[t] = {s_: {m: F.evaluate(tab, c)[m] for m in ("units_max_mean", "units_excess",
                                                                    "rows_max_mean", "rows_noise_floor")}
                           for s_, c in sets.items()}
            P["pred"] = pred
            P["gain"] = {s_: float(pred[src][s_]["units_max_mean"] - pred[arm][s_]["units_max_mean"]) for s_ in sets}
            P["assignments"] = {s_: F.n_assign(c) for s_, c in sets.items()}
            real = {}
            for r in runs:  # the fitted arm's own device routes, and their logical ids against the control's
                d1, d0 = (dump(r["tag"]) if r["arm"] == arm else None), dump(f"{src}{r['ctx'] // 1024}k")
                if not d1:
                    continue
                c1 = F.counts_from_dump(d1)["B"]
                x = dict(units_max_mean=F.evaluate(tab1, c1)["units_max_mean"],
                         control_units_max_mean=F.evaluate(tab0, c1)["units_max_mean"])
                if d0:
                    c0 = F.counts_from_dump(d0)["B"]
                    fr = [float(abs(c1[k] - c0[k]).sum() / (2 * max(c0[k].sum(), 1))) for k in sorted(c0)]
                    x.update(logical_diff_frac_mean=sum(fr) / len(fr), logical_diff_frac_max=max(fr),
                             first_layer_equal=bool((c1[min(c0)] == c0[min(c0)]).all()))
                real[r["tag"]] = x
            P["realized"] = real
        except (OSError, KeyError, TypeError, ValueError, AssertionError) as e:
            P["pred_error"] = f"{type(e).__name__}: {e}"
        # the lines
        kills, missing = [], list(P["missing"])
        c_s, c_go = P["ctx"].get(L["ctx_kill_s"]), P["ctx"].get(L["ctx_go"])
        if c_s and c_s["S_control_ms"] < L["kill_s_p0_ms"]:
            kills.append(f"S_{src} {c_s['S_control_ms']:.1f} ms < {L['kill_s_p0_ms']} ms at {L['ctx_kill_s']}")
        ctxs = sorted({r["ctx"] for r in runs})
        if len(P["ctx"]) == len(ctxs) and all(v["delta_step_ms"] < L["kill_delta_ms"] for v in P["ctx"].values()):
            kills.append(f"Delta step < {L['kill_delta_ms']} ms at every bucket")
        s4f = [ctx for ctx, v in P["ctx"].items() if v["s4_fitted"] is False and v["s4_control"] is True]
        if s4f:
            kills.append(f"{arm} fails S4 where {src} passes at {s4f} (KILL after the safeguard-4 protocol)")
        go = bool(c_go and c_go["delta_step_ms"] >= L["go_delta_ms"] and c_go["S_ratio"] is not None
                  and c_go["S_ratio"] <= L["go_s_ratio"])
        g = P.get("gain") or {}
        eplb = bool(L["fit_set"] in g and L["eval_set"] in g
                    and g[L["fit_set"]] >= L["eplb_ratio"] * max(g[L["eval_set"]], 0.0) and g[L["fit_set"]] > 0)
        P["verdict"] = ("KILL" if kills else "INCOMPLETE" if (missing or not c_go) else "GO" if go else "PARK")
        P["kill_reasons"], P["eplb_case"] = kills, eplb
        if P["verdict"] == "PARK":
            P["park"] = ("set A's in-sample gain >= 2x the held-out gain: request-specific skew, the case for a "
                         "periodic re-fit (EPLB), not this plan") if eplb else "between the lines"
        R["pairs"][arm] = P
    return R


def compare_outputs(out: Path, on: str, off: str, groups: int, tol: float = 0.065) -> dict:
    """Arm `on` against `off` on the same step inputs: per window's last row (`_attrib_steps`' pd_{tag}_out_g{g}.pt),
    the full-vocab logits' relative difference (Frobenius per row), the next ids, and `off`'s top-1 margin where the
    ids differ. tol: the arm's layer self-test tolerance (moe_esplit_pd.LAYER_TOL)."""
    import torch

    rels, agree, n, flips = [], 0, 0, []
    for g in range(groups):
        fa, fb = out / f"pd_{on}_out_g{g}.pt", out / f"pd_{off}_out_g{g}.pt"
        if not (fa.is_file() and fb.is_file()):
            return dict(error=f"missing {fa.name if not fa.is_file() else fb.name}")
        a_, b_ = torch.load(fa), torch.load(fb)
        la, lb = a_["logits"].float(), b_["logits"].float()
        for w in range(la.shape[0]):
            rels.append(float((la[w] - lb[w]).norm() / lb[w].norm().clamp_min(1e-30)))
            n += 1
            if a_["ids"][w] == b_["ids"][w]:
                agree += 1
            else:
                v = lb[w].topk(2).values
                flips.append(dict(group=g, window=w, on=a_["ids"][w], off=b_["ids"][w],
                                  off_margin=float(v[0] - v[1])))
    return dict(rows=n, logits_rel_max=max(rels), logits_rel_med=_med(rels), ids_agree=agree, flips=flips,
                tol=tol, within_tol=max(rels) <= tol)


def main_attrib(a, out: Path) -> int:
    t0 = time.time()
    runs = a.runs or [dict(arm=x, ctx=a.ctx, grans=["op", "block"], s4="g0", tag=x) for x in a.arms]
    a.ctx = max(r["ctx"] for r in runs)  # prepare: sessions and the passkey for the longest context
    for r in runs:
        r.setdefault("bucket", r["ctx"])
    pls = parse_placement(getattr(a, "placement", "") or "")
    fit_src = fit_source_runs(runs, pls, a.fit_ctx)
    assert not fit_src or (a.routes_dump and a.text == "agentx"), "--placement fit: needs --routes-dump, --text agentx"
    a.fit_ctx = a.fit_ctx if fit_src else 0
    a.placement_files = {arm: v["table"] for arm, v in pls.items() if "table" in v}
    # the passkey fits the shortest S4 run (its bucket holds the run's context)
    a.passkey_ctx = min([r["ctx"] for r in runs if r["s4"] != "none"], default=a.ctx)
    prepare(a, out)
    rcs, fit_errors = {}, {}
    for run in runs:
        a.arm, a.tag, a.run_ctx, a.grans, a.s4 = run["arm"], run["tag"], run["ctx"], run["grans"], run["s4"]
        a.run_bucket = run.get("bucket")
        a.fit_run = run["tag"] in fit_src.values()
        dump_arms = getattr(a, "routes_dump_arms", None)
        a.routes_dump_run = a.routes_dump and (not dump_arms or run["arm"] in dump_arms)
        tag = run["tag"]
        if run["arm"] in fit_src and run["arm"] not in a.placement_files:  # plan 69: fit on the source's set A
            try:
                a.placement_files[run["arm"]] = fit_placement(out, fit_src[run["arm"]], run["arm"])
                print(f"FIT {run['arm']} on {fit_src[run['arm']]} set A: {a.placement_files[run['arm']]}", flush=True)
            except Exception as e:  # noqa: BLE001 - the fitted arm cannot run
                fit_errors[run["arm"]] = f"{type(e).__name__}: {str(e)[:500]}"
                print(f"FIT {run['arm']} failed: {fit_errors[run['arm']]}", flush=True)
                break
        rcs[tag] = spawn_watched(attrib_rank, a.cores, a, Path(a.hb_dir) / f"pd_{tag}", a.stall_s, f"pd_{tag}")
        print(f"ARM {tag} rc={rcs[tag]} after {time.time() - t0:.0f} s", flush=True)
        if a.routes_dump_run:  # the ranks' route counts summed: the dump under the run's table
            rows_ = [json.loads(f.read_text()) for r in range(16) if (f := out / f"pd_{tag}_rank{r}.json").is_file()]
            if any(d.get("routes") for d in rows_):
                (out / f"routes_{tag}.json").write_text(json.dumps(merge_routes(rows_, rows_[0]["moe_placement"])))
        s1 = [r for r in range(16) if (f := out / f"pd_{tag}_rank{r}.json").is_file()
              and "s1_error" in json.loads(f.read_text())]
        if rcs[tag] and (s1 or not any((out / f"pd_{tag}_rank{r}.json").is_file() for r in range(16))):
            print(f"ARM {tag}: S1 failed or no rank reported: fail fast", flush=True)
            break
    S = summarize_attrib(out, 16, a, rcs)
    if fit_src:
        S["plan69"] = plan69_report(S, out, runs, fit_src)
        S["plan69"]["fit_errors"] = fit_errors
        S["fails"] += [f"fit {k}: {v}" for k, v in fit_errors.items()]
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    brief = {}
    for tag, v in S["arms"].items():
        b = dict(s4=(v.get("s4") or {}).get("passed"), hbm_peak_gb=v.get("hbm_peak_gb"), ctx=v.get("ctx"),
                 plan42_ms=v.get("plan42_ms"))
        for g in ("op", "layer", "mixer", "block"):
            if v.get(g, {}).get("wall_ms_med") is not None:
                b[g] = dict(wall=round(v[g]["wall_ms_med"], 1), busy=round(v[g]["busy_ms_med"], 1))
        if "moe_imbalance" in v.get("op", {}):
            b["moe"] = {k: round(x, 1) for k, x in v["op"]["moe_imbalance"]["total"].items()}
        brief[tag] = b
    for tag, v in S["arms"].items():
        if v.get("esplit_self_test"):
            brief[tag]["esplit_self_test"] = v["esplit_self_test"]
        if "expert_skew" in v.get("op", {}):
            brief[tag]["S_ms"] = round(v["op"]["expert_skew"]["total_ms"], 2)
    print("SUMMARY " + json.dumps(dict(fails=S["fails"], arms=brief, b_minus_a=S.get("b_minus_a_ms"),
                                       block_b_minus_a=S.get("block_b_minus_a_ms"),
                                       esplit_vs_served=S.get("esplit_vs_served")), default=str), flush=True)
    for ctx_, P in (S.get("x8_vs_e") or {}).items():  # plan 72
        print("PLAN72 " + json.dumps(dict(ctx=ctx_, **{k: v for k, v in P.items() if k != "lines"}), default=str),
              flush=True)
    for arm, P in (S.get("plan69") or {}).get("pairs", {}).items():
        print("PLAN69 " + json.dumps({k: P.get(k) for k in ("control", "fitted", "verdict", "kill_reasons", "park",
                                                            "eplb_case", "ctx", "gain", "pred", "realized",
                                                            "missing", "pred_error")}, default=str), flush=True)
    return 1 if (S["fails"] or any(rcs.values())) else 0


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--ctx", type=int, default=65536, help="the one context bucket compiled (job 1: 65536)")
    ap.add_argument("--masked-ctx", type=int, default=131072, help="S1: the ks2 masked back self-test context")
    ap.add_argument("--s5-lens", default="16384,61440")
    ap.add_argument("--homog-reps", type=int, default=8)
    ap.add_argument("--mixed", type=int, default=20)
    ap.add_argument("--mixed-reps", type=int, default=3)
    ap.add_argument("--stall-s", type=float, default=1200.0, help="watchdog: no progress for this long kills a group")
    ap.add_argument("--cold-max-s", type=float, default=7200.0, help="warm-up longer than this is a kill line")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--arms", default="", help="job 2: attribution arms (e.g. A,B; see ARMS) in place of job 1's run")
    ap.add_argument("--attrib-reps", type=int, default=4, help="--arms: profiled steps per mode at op granularity")
    ap.add_argument("--runs", default="", help='job 3: "ARM:CTX:GRAN+GRAN:S4,..." (parse_runs) in place of --arms')
    ap.add_argument("--text", default="repo", choices=("repo", "agentx"),
                    help="session text: the repository's sources, or AgentX trace prompts (set B, agentx_text.py)")
    ap.add_argument("--routes-dump", action="store_true",
                    help="--runs: count each session step's routed expert ids per layer (routes_{tag}.json)")
    ap.add_argument("--routes-dump-arms", default="",
                    help="--routes-dump: only these arms' runs (comma list; default every run)")
    ap.add_argument("--no-k2-timing", action="store_true", help="esplit arms: skip K2 / K2 v2 timed alone (plan 72)")
    ap.add_argument("--placement", default="",
                    help='--runs: "ARM=TABLE,ARM=fit:SRC" per arm (parse_placement; plan 69)')
    ap.add_argument("--fit-ctx", type=int, default=131072,
                    help="--placement fit: set A's session length (one session per chip, in SRC's first run)")
    a = ap.parse_args()
    a.s5_lens = [int(x) for x in a.s5_lens.split(",") if x]
    a.arms = [x for x in a.arms.split(",") if x]
    a.routes_dump_arms = [x for x in a.routes_dump_arms.split(",") if x]
    assert all(x in ARMS for x in a.arms), a.arms
    a.runs = parse_runs(a.runs)
    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    a.work = fresh_tmp("pdbench_work_")  # pack.json, control_s5.pt: too big for the artifacts dir
    cores = job_cores(16)
    lay = chip_layout(cores)
    if len(lay) != 4 or any(v != CORES_PER_CHIP for v in lay.values()):
        print(f"TOPOLOGY: cores {cores} are not 4 whole chips ({lay})", flush=True)
        return 3
    a.cores = cores
    print("META " + json.dumps(dict(cores=cores, chips=lay, env=env_meta())), flush=True)
    if a.arms or a.runs:
        return main_attrib(a, out)
    t0 = time.time()
    prepare(a, out)
    rc_ctl = 0
    if not a.no_control:
        rc_ctl = spawn_watched(control_rank, cores[:8], a, Path(a.hb_dir) / "control", a.stall_s, "control")
        print(f"CONTROL rc={rc_ctl} after {time.time() - t0:.0f} s", flush=True)
    rc_pd = spawn_watched(pd_rank, cores, a, Path(a.hb_dir) / "pd", a.stall_s, "pd")
    print(f"PD rc={rc_pd} after {time.time() - t0:.0f} s", flush=True)
    S = summarize(out, 16, rc_ctl, rc_pd, a)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY " + json.dumps(dict(kills=S["kills"], flags=S["flags"],
                                       timing={k: {kk: v.get(kk) for kk in ("sync_wall_ms_rank0", "plan42_price_ms",
                                                                            "ratio_vs_plan42", "sync_busy_ms_max",
                                                                            "wall_minus_busy_ms_med",
                                                                            "queued_wall_ms_per_step", "ranks_ok")}
                                               for k, v in S["timing"].items()},
                                       mixed=S.get("mixed_total")), default=str), flush=True)
    return 1 if (S["kills"] or rc_pd) else 0


if __name__ == "__main__":
    main_guard(main)
