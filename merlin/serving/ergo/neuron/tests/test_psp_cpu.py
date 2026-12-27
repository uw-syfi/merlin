"""Partial SP prefill (profile field `psp`) on the multi-rank CPU engine: 8 ranks (tp 2 x dp 4, global layers CP over
the DP groups), C32's prefill options, the batched drafter with DP-local slots. Requests of mixed lengths arrive while
others prefill, one is cancelled mid-prompt and one continues a cached prompt, so helper groups join (also at position
> 0) and leave, and short last chunks land on rows and pages that other requests used before.

  - tokens equal those of per-group prefill;
  - after every prefill step each helper's local ring holds the owner's window, bit for bit;
  - at the end of a prompt the owner's local ring and drafter ring equal per-group prefill's (up to float noise);
  - garbage in every KV page and drafter ring before the run changes no bit of any sampled row;
  - an engine that knows only one-request SP steps gives other tokens (the test bites)."""

from __future__ import annotations

import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, window_first_page  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import GP, _cfg, _layout, _prof, _stripes  # noqa: E402

TP, DP = 2, 4
#      rid: (arrival in scheduler steps, prompt tokens, output tokens)
REQS = {0: (0, 5000, 5), 1: (1, 2100, 4), 2: (2, 1536 + 3, 6), 3: (3, 90, 8), 4: (4, 4000, 4), 5: (5, 1024 + 1, 4),
        6: (30, 1500, 4), 7: (31, 516, 3)}
WIN = 2048  # drafter window: spans the pieces of several groups and steps
CANCEL = {4: 7}  # rid 4 leaves mid-prompt; rid 6 continues rid 0's prompt


def _prompts(cfg):
    rng = random.Random(21)
    out = {r: [rng.randrange(5, cfg.vocab_size) for _ in range(n)] for r, (_, n, _) in REQS.items()}
    out[6] = out[0] + out[6]
    return out


def _window(ops, ring: dict, end: int) -> list:
    """The local K / V rows of positions [end - 511, end) held in `ring` on this rank."""
    pos = torch.arange(max(0, end - 511), end)
    rows = torch.tensor([ring[int(p) // PAGE] * PAGE + int(p) % PAGE for p in pos])
    return [t[rows].clone() for i in sorted(ops.pools) if ops.L[i]["kind"] == "local" for t in ops.pools[i][:2]]


def _draft_ring(d, rid: int) -> tuple | None:
    """(positions, K / V rows) of rid's drafter ring, in position order, on a rank of its owner group."""
    ls = d._lslot(d.slot_of[rid])
    if ls is None:
        return None
    pos = d.RP[ls * d.RS:(ls + 1) * d.RS - 1]  # (the last entry of slot 0 is the scratch row)
    at = torch.argsort(pos)
    at = at[(pos[at] >= 0) & (pos[at] < 1 << 29)]
    keys = [t.movedim(-1, 0) if d.kt else t for t in d.RK]
    return pos[at].tolist(), [t[ls * d.RS + at].clone() for t in keys + d.RV]


def _rank(rank, port, out_path, mode, cp):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=TP * DP)
    from merlin.serving.ergo.dspark.batch_drafter import BatchDrafter
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.neuron.engine import cp_attn as CA, neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import make_scheduler

    CA.FLAT_PAGES, CA.SPCB_MIN_PAGES = 4, 8  # reach cp_prefill_flat=2's all-groups chunks at these lengths
    if mode == "one-rid":
        NO.sp_mode = lambda pcs: len(pcs) > 1 and len({s.rid for s in pcs}) == 1
    cfg, lay = _cfg(TP), _layout(TP, DP, cp)
    ops = NO.NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 64, NO.make_coll(lay, rank, cpu=True),
                       torch.device("cpu"), log=lambda *a: None, mm_dtype=torch.float32)
    for k, v in dict(block=1, block_prefill=1, pre_rowcoll=1, cp_prefill_flat=2).items():
        ops.set_option(k, v)
    ops.dspark = d = BatchDrafter(ops, synth_draft(cfg, window=WIN), n=3, max_track=16, per_group=4)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    eng.keep_hidden = True
    if mode == "dirty":
        gen = torch.Generator().manual_seed(rank)
        for t in [t for ts in ops.pools.values() for t in ts] + d.RK + d.RV:
            if t.dtype == torch.float32:
                t.copy_(50 * torch.randn(t.shape, generator=gen))
            else:  # FP8 bytes: finite values only
                t.view(torch.uint8).copy_(torch.randint(0, 0x70, t.shape, generator=gen, dtype=torch.uint8))
    prof = replace(_prof(True), local_pages=63, max_seqs=4, sp_prefill=mode != "off", psp=mode != "off",
                   prefill_seqs_per_group=1, dspark_n=3, dspark_batch=1, dspark_batch_rows=8, dspark_track_per_group=4)
    if mode == "bench":
        return _bench(eng, prof, out_path if rank == 0 else None)
    sched = make_scheduler(prof, DP, cp=_stripes(DP, cp), clock=lambda: 0.0)
    prompts, outs, ended, hidden, t = _prompts(cfg), {}, {}, [], 0
    slots: dict = {}
    seen = dict(spans=0, mixed=0, spcb=0, rings=0, short=0)
    while t < 40 or not sched.idle():
        for r, (a, _, m) in REQS.items():
            if a == t:
                sched.add(r, prompts[r], m, ignore_eos=True)
            if CANCEL.get(r) == t:
                sched.cancel(r)
        t += 1
        assert t < 400, "stuck"
        b = sched.schedule()
        if b is None:
            continue
        eng.last_hidden = None
        res = eng.forward(b)
        if eng.last_hidden is not None:
            hidden.append(eng.last_hidden.numpy().tobytes())
        rids = [s.rid for s in b.seqs]
        for rid, info in b.spec.items():  # one slot per request on every rank, helpers' included, from start to end
            assert d.slot_of[rid] == info["slot"] == slots.setdefault(rid, info["slot"]), (b.step, rid)
            assert info["slot"] // 4 == info["g"] == sched.reqs[rid].group
        if b.kind == "prefill":
            seen["spans"] += len(set(rids)) < len(rids)
            seen["mixed"] += 1 < len(set(rids)) < len(rids)
            seen["spcb"] += bool(ops.launches[0]["idx"]["cp"].get("spcb"))
            seen["short"] += any(s.n < 10 and s.start for s in b.seqs)
            wins = {}  # (every rank takes part: the groups' windows are compared on rank 0)
            for rid in sorted(set(rids)):
                r, end = sched.reqs[rid], max(s.end for s in b.seqs if s.rid == rid)
                ring = r.ring if r.group == g else r.sp_rings.get(g)
                wins[rid] = _window(ops, ring, end) if ring is not None else None
                if end == r.L:
                    ended[rid] = (wins[rid] if r.group == g else None, _draft_ring(d, rid))
            allw = [None] * (TP * DP)
            dist.all_gather_object(allw, wins)
            for rid in wins:
                own = sched.reqs[rid].group
                for q in range(TP * DP):
                    gq, tq = lay.attn_coords(q)[0], lay.attn_coords(q)[2]
                    if gq == own or allw[q][rid] is None:
                        continue
                    ref = next(allw[p][rid] for p in range(TP * DP) if lay.attn_coords(p)[0::2] == (own, tq))
                    same = all(torch.equal(x, y) for x, y in zip(ref, allw[q][rid]))
                    assert same or mode == "one-rid", (b.step, rid, own, gq)
                    seen["rings"] += 1
        for rid, tok, _ in sched.complete(b, res):
            outs.setdefault(rid, []).append(tok)
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * DP and not sched.lsync_ops
    every = [None] * (TP * DP)
    dist.all_gather_object(every, (ended, hidden))
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump(dict(outs=outs, seen=seen, stats=dict(sched.stats), ended=[e for e, _ in every],
                             hidden=[h for _, h in every], mismatch=d.stats.get("accept_mismatch", 0)), f)
    dist.barrier()


def _bench(eng, prof, out_path):
    """psp_check's two parts on this engine: chunks of 128 rows, short documents."""
    import torch.distributed as dist

    from merlin.serving.ergo.neuron.engine import psp_check as P

    def gather(x):
        out = [None] * (TP * DP)
        dist.all_gather_object(out, x)
        return out
    cap = dict(groups=DP, global_pages=GP, local_pages=63, max_seqs=4, cp=_stripes(DP, True))
    ls = P.Lockstep(eng, replace(prof, prefill_chunk=128, psp=False), cap)
    ms = P.costs(ls, eng.cfg.vocab_size, 1)
    rng = random.Random(3)
    reqs = {r: (at, [rng.randrange(5, eng.cfg.vocab_size) for _ in range(n)])
            for r, (at, n) in enumerate([(0, 3000), (1, 700), (2, 1800), (4, 128 + 2)])}
    reqs[4] = (24, reqs[0][1] + reqs[1][1])
    runs, hidden = {}, {}
    for name, psp, rq, reset in (("off", False, reqs, True), ("repeat", False, reqs, False),
                                 ("control", False, P.reorder(reqs), True),
                                 ("on", True, reqs, True), ("stale", True, reqs, False)):
        runs[name] = P.outputs(ls, rq, psp, 3, reset)
        hidden[name] = P.merge_hidden(runs[name], gather)
    codes = {r: str(t) for r, t in runs["off"]["tokens"].items()}  # (the reply is what `off` says)
    res = dict(ms=ms, cost=P.cost_summary(ms), out=P.compare(runs, hidden, codes, str))
    if out_path:
        with open(out_path, "wb") as f:
            pickle.dump(res, f)
    dist.barrier()


def _run(tmp_path, mode, cp):
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{mode}-{cp}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, port, out, mode, cp)) for r in range(TP * DP)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1500)
        assert p.exitcode == 0
    with open(out, "rb") as f:
        return pickle.load(f)


@pytest.mark.parametrize("cp", [True, "fp8"])
def test_partial_sp_matches_per_group_prefill(tmp_path, cp):
    off, on = _run(tmp_path, "off", cp), _run(tmp_path, "on", cp)
    print({k: on["stats"].get(k) for k in ("prefill_steps", "psp_spans", "psp_joins", "psp_lsyncs")}, on["seen"],
          "per-group prefill steps", off["stats"]["prefill_steps"])
    full = [r for r in REQS if r not in CANCEL]
    assert all(len(on["outs"][r]) == REQS[r][2] for r in full)
    assert {r: on["outs"][r] for r in full} == {r: off["outs"][r] for r in full}
    assert on["stats"]["psp_joins"] >= 2 and on["stats"]["cached_tokens"] > 0 and not on["mismatch"], on["stats"]
    assert all(on["seen"].values()), on["seen"]
    assert off["seen"]["spans"] == 0 and not off["stats"].get("psp_spans")

    def by_rid(res):  # rid -> per TP rank of its owner group: its local window and drafter ring at the prompt's end
        out = {}
        for ended in res["ended"]:
            for rid, (win, ring) in ended.items():
                if win is not None:
                    out.setdefault(rid, []).append((win, ring))
        return out
    a, b = by_rid(on), by_rid(off)
    assert set(full) <= set(a) & set(b)
    for rid in full:
        assert len(a[rid]) == len(b[rid]) == TP
        for (w0, r0), (w1, r1) in zip(a[rid], b[rid]):
            assert r0[0] and r0[0][-1] == r1[0][-1] == len(_prompts(_cfg(TP))[rid]) - 1, rid
            n = min(len(r0[0]), len(r1[0]), WIN)  # (a wider step may write more context than the window needs)
            assert rid == 6 or n == min(REQS[rid][1], WIN), (rid, n)  # (rid 6's cached prompt is not in its ring)
            assert r0[0][-n:] == r1[0][-n:], rid
            for x, y in list(zip(w0, w1)) + [(x[-n:], y[-n:]) for x, y in zip(r0[1], r1[1])]:
                assert torch.allclose(x, y, rtol=2e-3, atol=2e-3), (rid, float((x - y).abs().max()))
    dirty = _run(tmp_path, "dirty", cp)
    assert dirty["outs"] == on["outs"] and dirty["hidden"] == on["hidden"] and any(on["hidden"])
    if cp is True:
        assert _run(tmp_path, "one-rid", cp)["outs"] != on["outs"]


def test_device_check_runs_on_the_cpu_engine(tmp_path):
    """neuron/engine/psp_check.py end to end but for the launch: the step kinds it times, and GO on right outputs."""
    res = _run(tmp_path, "bench", True)
    assert {k: len(v) for k, v in res["ms"].items()} == {"own4": 26, "own2": 3, "join": 1, "helped": 3}
    out = res["out"]
    print(res["cost"], out)
    assert out["verdict"] == "GO" and out["stale_bitwise"] and out["repeat_bitwise"], out
    st = out["stats"]
    assert st["on"]["psp_spans"] > 3 and st["on"]["psp_joins"] > 0 and not st["off"]["psp_spans"]
    assert st["on"]["cached_tokens"] > 0


def test_device_check_lines():
    from merlin.serving.ergo.neuron.engine import psp_check as P

    ok = {k: {0: True, 1: k != "off"} for k in ("off", "repeat", "control", "on", "stale")}
    assert P.verdict_outputs(ok, {0: 0.05}, {0: 0.01}, True) == "GO"
    assert P.verdict_outputs(ok, {0: 0.05}, {0: 0.01}, False) == "HOLD"
    assert P.verdict_outputs(ok, {0: 0.15}, {0: 0.01}, True) == "HOLD"
    assert P.verdict_outputs(ok, {0: 0.15}, {0: 0.08}, True) == "GO"
    assert P.verdict_outputs(ok, {0: 0.35}, {0: 0.01}, True) == "KILL"
    assert P.verdict_outputs(ok, {0: float("nan")}, {0: 0.01}, True) == "KILL"
    assert P.verdict_outputs({**ok, "on": {0: False, 1: True}}, {0: 0.0}, {0: 0.01}, True) == "KILL"
    assert [P.verdict_cost(*x) for x in ((1.05, 20.0), (1.05, 90.0), (1.1, 20.0), (1.13, 20.0))] == \
        ["GO", "HOLD", "HOLD", "KILL"]
    assert P.overall(["GO", "GO"], True) == "GO" and P.overall(["GO", "GO"], False) == "HOLD"
    assert P.overall(["KILL", "GO"], True) == "KILL" and P.overall(["GO", "HOLD"], True) == "HOLD"
