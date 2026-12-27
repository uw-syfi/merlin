"""neuron/engine/decode_bench.py without a device: the arms on the served layout's shape (one rank alone, collectives
that record themselves), the whole bench on 8 real gloo ranks, the reading of the numbers, and the stall / error exits."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

WIN, GP, LP = 1024, 63, 255
SMALL = {"a": [[(1024, 7)] * 4] * 4,
         "b": [[(700, 7), (1500, 4), (900, 7), (2900, 7)], [(640, 4), (1100, 7), (1300, 4), (800, 7)],
               [(900, 7), (1000, 4), (650, 7), (1200, 7)], [(1800, 7), (700, 7), (1000, 4), (600, 7)]],
         "d": [[(700, 7), (2900, 7)], [(900, 4), (1100, 7)], [(640, 7), (1200, 7)], [(1000, 7), (800, 4)]]}


def _cfg(tp):
    from merlin.serving.ergo.reference.config import tiny_config
    # sizes the MoE kernel takes: H a multiple of 2048, expert I / 2 a multiple of 128
    return tiny_config(num_hidden_layers=8, hidden_size=2048, num_attention_heads=16, head_dim=128,
                       num_key_value_heads=8 if tp == 16 else 2, moe_intermediate_size=256, num_experts=64,
                       num_experts_per_tok=8, vocab_size=512, local_attention_window=512)


def _local_coll(lay, rank, trace):
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll

    class Local(Coll):
        """Results have the right shape: this rank's data stands for every peer's."""

        def _size(self, op, t, name):
            if trace is not None:
                trace.append((op, name, tuple(t.shape), str(t.dtype)))
            return len(lay.groups(name)[0])

        def ar(self, t, name):
            self._fp32(t)
            self._size("ar", t, name)
            return t.clone()

        def ag(self, t, name):
            return torch.cat([t] * self._size("ag", t, name))

        def rs(self, t, name):
            self._fp32(t)
            return t[:t.shape[0] // self._size("rs", t, name)].clone()

        def a2a(self, t, name):
            self._size("a2a", t, name)
            return t.clone()
    return Local({}, dp=lay.attn_dp, cpu=True, g=lay.attn_coords(rank)[0], world=lay.world)


def _engine(tp, cp, rank, coll, block):
    from merlin.serving.ergo.dspark.batch_drafter import BatchDrafter
    from merlin.serving.ergo.dspark.drafter import synth_draft
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import _layout, _prof
    cfg, lay = _cfg(tp), _layout(tp, 4, cp)
    ops = NO.NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, LP + 1, coll(lay), torch.device("cpu"),
                       log=lambda *a: None, mm_dtype=torch.bfloat16)
    for k, v in dict(block=block, moe_decode="nki", cp_fixed_pages=0).items():
        ops.set_option(k, v)
    ops.dspark = BatchDrafter(ops, synth_draft(cfg, window=WIN), n=6, max_track=16, per_group=4)
    g = lay.attn_coords(rank)[0]
    prof = replace(_prof(True), global_pages=GP + 1, local_pages=LP + 1, dspark_n=6, dspark_batch=1,
                   dspark_track_per_group=4)
    return ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g]), prof


def _env():
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1",
                      ERGO_DECODE_ROWS="8,16,32,64", ERGO_MOE_DECODE_1PASS="1", ERGO_MOE_DECODE_MAX_ROWS="32")


def _child(fn, args, q):
    try:
        q.put((True, fn(*args)))
    except BaseException:  # noqa: BLE001
        q.put((False, traceback.format_exc()))


def _run(fn, *args):
    """fn(*args) in a process of its own."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(fn, args, q))
    p.start()
    ok, res = q.get(timeout=1500)
    p.join()
    assert ok, res
    return res


def _arms(rank, block):
    """Every arm on one rank of the served layout's shape (tp 16 x dp 4, KV split)."""
    _env()
    torch.set_num_threads(1)
    from merlin.serving.ergo.neuron.engine import decode_bench as DB, neuron_ops as NO
    trace: list = []
    eng, prof = _engine(16, "kvsg8", rank, lambda lay: _local_coll(lay, rank, trace), block)
    ops = eng.ops
    eng.keep_hidden = True
    arms = DB.Arms(ops)
    gen = torch.Generator().manual_seed(rank)
    kv = [torch.rand(t.shape, generator=gen).to(t.dtype) if t.dtype in (torch.float32, torch.bfloat16) else
          torch.randint(0, 0x70, t.shape, generator=gen, dtype=torch.uint8).view(t.dtype)
          for ts in ops.pools.values() for t in ts]

    def run(state, arm):
        for t, z in zip([t for ts in ops.pools.values() for t in ts], kv):
            (t if t.dtype == torch.float32 or t.dtype == torch.bfloat16 else t.view(torch.uint8)).copy_(
                z if z.dtype.is_floating_point and t.dtype in (torch.float32, torch.bfloat16) else z.view(torch.uint8))
        ops.dspark.reset()
        arms.set(arm)
        trace.clear()
        b = DB.make_batch(SMALL[state], 1, 5, ops.smap, 4, eng.cfg.vocab_size, GP + 1, LP + 1, ops.ns)
        for s in b.seqs:  # (the lookup of a rank alone knows only its own part of the vocabulary)
            s.tokens[:] = [int(ops.vlo) + t % ops.emb.shape[0] for t in s.tokens]
        eng.last_hidden = None
        toks = eng.forward(b)
        assert len(toks) == sum(map(len, SMALL[state])), (state, arm)
        assert torch.isfinite(eng.last_hidden).all(), (state, arm)
        return eng.last_hidden.clone(), list(trace)
    res = {}
    for state in SMALL:
        for arm in DB.ARMS:
            h, tr = run(state, arm)
            res[state, arm] = (h.numpy(), tr)
    # with nothing removed, the arms' copies of the region bodies are the served step
    copies = dict(r_block=DB.clone(NO.block_body, "same", _cp_attn=DB.arm_cp_attn, attn_body=DB.arm_attn),
                  r_cp=DB.clone(NO.cp_attn_body, "same", _cp_attn=DB.arm_cp_attn))
    arms.set("full")
    for k, f in copies.items():
        assert k in arms.served
        arms.served[k] = f
    h, tr = run("b", "full")
    res["copies"] = (h.numpy(), tr)
    return res


@pytest.mark.parametrize("rank,block", [(0, 2), (37, 2), (37, 1)])
def test_arms_keep_shapes_and_collectives(rank, block):
    res = _run(_arms, rank, block)
    for state in SMALL:
        full, tr = res[state, "full"]
        assert (res[state, "full_b"][0] == full).all() and res[state, "full_b"][1] == tr
        for arm in ("moe_kernel", "global_kernel"):
            assert res[state, arm][1] == tr, (state, arm)
            assert (res[state, arm][0] != full).any(), (state, arm)
        sums = [(op, n, s) for op, n, s, _ in res[state, "bf16_sums"][1]]
        assert sums == [(op, n, s) for op, n, s, _ in tr]
        kept = [op for op, _, _, d in res[state, "bf16_sums"][1] if op in ("ar", "rs") and d == "torch.float32"]
        assert len(kept) == sum(op in ("ar", "rs") for op, *_ in tr) - sum(
            op in ("ar", "rs") for op, *_ in res[state, "drafter"][1])  # (the drafter's own)
        for arm in ("moe_all", "global_all", "local_all", "drafter"):
            assert len(res[state, arm][1]) < len(tr), (state, arm)
        assert (res[state, "drafter"][0] == full).all()
        assert not [x for x in res[state, "global_all"][1] if x[1] in ("global_cp", "kv_split")]
    assert (res["copies"][0] == res["b", "full"][0]).all() and res["copies"][1] == res["b", "full"][1]


def _torch_moe(*a, **k):
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    return DB.moe_arm_body(*a, **k)


def _dynamo(block):
    """The arms' region bodies under torch.compile with the options of the device path, on a backend that runs them."""
    _env()
    torch.set_num_threads(1)
    from merlin.serving.ergo.neuron.engine import decode_bench as DB, moe_kl as MK
    MK.moe_decode_kl_body = _torch_moe  # (torch.compile traces no NKI kernel on the CPU)
    eng, _ = _engine(16, "kvsg8", 37, lambda lay: _local_coll(lay, 37, None), block)
    ops, built = eng.ops, []
    eng.keep_hidden = True

    def backend(gm, inputs):
        built.append(len(list(gm.graph.nodes)))
        return gm.forward
    from torch._dynamo import config
    for k in ("cache_size_limit", "recompile_limit", "accumulated_recompile_limit"):  # (as NeuronOps._compile)
        setattr(config, k, 4096)
    plain, comp = DB.Arms(ops), DB.Arms(ops, backend=backend)
    counts, bad = [], []
    for k in range(2):  # (the second pass: every switch between arms and states finds its graphs)
        for state in SMALL:
            for arm in DB.ARMS:
                hs = []
                for arms in (plain, comp):
                    arms.set(arm)
                    if not k:
                        ops.reset()
                    b = DB.make_batch(SMALL[state], 1, 5, ops.smap, 4, eng.cfg.vocab_size, GP + 1, LP + 1, ops.ns)
                    eng.forward(b)
                    hs.append(eng.last_hidden.clone())
                    arms.set("full")
                if not k and not torch.allclose(*hs, atol=1e-3, rtol=1e-3):
                    bad.append((state, arm))
        counts.append((len(built), DB.graphs()))
    return counts, bad


@pytest.mark.parametrize("block", [2, 1])
def test_arms_compile_once(block):
    counts, bad = _run(_dynamo, block)
    assert not bad
    assert counts[0][0] > 0 and counts[0] == counts[1], counts


# ------------------------------------------------------------------------------------------------- the whole bench
def _check_files(out, DB, per_state):
    with open(os.path.join(out, "decode_bench.json")) as f:
        res = json.load(f)
    with open(os.path.join(out, "decode_bench.jsonl")) as f:
        lines = [json.loads(x) for x in f]
    assert len(lines) == per_state * len(res["states"]) * len(DB.ARMS) and not res["partial"]
    for st in res["states"]:
        assert set(res["table"][st]["arms"]) == set(DB.REMOVED) | {"(moe collectives)"}
        assert {"begin", "launch", "throttle", "head_wait", "drafter_plan", "after_step"} <= set(res["hosts"][st])
        assert res["skew"][st] and res["synced_regions"][st]
    assert not res["ondemand"] and "claim" in res["verdict"]


def _lone_bench(out, block):
    """Bench.run of one rank of the served shape, with the device path's trace pass (nothing compiles here)."""
    from contextlib import contextmanager

    import torch.distributed as dist
    _env()
    torch.set_num_threads(1)
    from merlin.serving.ergo.neuron.engine import decode_bench as DB, warmup as W
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{DB.free_port()}", rank=0, world_size=1)

    @contextmanager
    def scope(enabled):
        yield True
    W._precompile_scope = scope
    eng, prof = _engine(16, "kvsg8", 0, lambda lay: _local_coll(lay, 0, None), block)
    args = DB.parser().parse_args(["--rounds", "2", "--steps", "1", "--quiet-cpus", "1e9", "--quiet-s", "0.05",
                                   "--out", out])
    said = []
    b = DB.Bench(eng, prof, {k: SMALL[k] for k in ("b", "a")}, args, beat=lambda what="": said.append(what))
    b.trace_first = True
    return b.run(), said


@pytest.mark.parametrize("block", [2, 1])
def test_bench_of_one_rank(tmp_path, block):
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    rc, said = _run(_lone_bench, str(tmp_path), block)
    assert rc == 3  # (two rounds are too few)
    _check_files(str(tmp_path), DB, 2)
    assert any(x.startswith("arms A b/moe_kernel: start") for x in said)
    assert any("arms A done" in x and " 0 traces ended early" in x for x in said), [x for x in said if "arms A" in x]
    assert said.index("RUN b round 0 full") > next(i for i, x in enumerate(said) if x.startswith("ROUND b 0"))


def cpu_engine(rank):
    """decode_bench's --cpu-engine: one of 8 real gloo ranks (tp 2 x dp 4)."""
    from merlin.serving.ergo.neuron.engine.neuron_ops import make_coll
    torch.set_num_threads(1)
    eng, prof = _engine(2, "fp8", rank, lambda lay: make_coll(lay, rank, cpu=True), int(os.environ["DB_BLOCK"]))
    prof = replace(prof, max_context=4096, prefill_chunk=512, max_decode_rows=4, dspark_batch_rows=32,
                   dspark_adaptive=True)
    return eng, prof, eng.ops.layout, {k: SMALL[k] for k in ("b", "a")}


@pytest.mark.parametrize("block", [2, 1])
def test_bench_end_to_end(tmp_path, block):
    """The program itself on eight real ranks: served warm-up with its trace phase and precompile scope, the arms'
    warm-up, timed rounds, files, table and exit code."""
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    out = str(tmp_path)
    _env()
    env = dict(os.environ, DB_BLOCK=str(block), ERGO_WARMUP_MAX_CTX="4096")
    p = subprocess.run([sys.executable, "-m", DB.__name__, "--cpu-engine", __name__ + ":cpu_engine", "--rounds", "4",
                        "--steps", "1", "--quiet-cpus", "1e9", "--quiet-s", "0.05", "--out", out], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1700)
    text = p.stdout
    print(text[-6000:])
    assert p.returncode in (0, 3)
    assert "served warm-up:" in text and "warm-up case" in text and "claim (>= 45% of b)" in text
    assert "arms A done" in text and "warmup A" in text
    _check_files(out, DB, 4)


# ------------------------------------------------------------------------------------------------- the numbers
def _visits(st, full, removed, n=6, outside=0.0, aa=0.5, serial=10.0):
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    out = []
    for r in range(n):
        for arm in DB.ARMS:
            ms = full + (aa if arm == "full_b" else 0.0) - removed.get(arm, 0.0) + r
            out.append(dict(state=st, round=r, arm=arm, outside=outside, step_ms=[ms] * 3, bcast_ms=[2.0] * 3,
                            serial_ms=[serial] * 3))
    return out


def test_tables_and_verdict():
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    rem = dict(moe_kernel=45.0, moe_all=60.0, global_kernel=30.0, global_all=40.0, local_all=20.0, bf16_sums=0.5,
               drafter=8.0)
    v = _visits("b", 170.0, rem) + _visits("a", 150.0, rem) + _visits("c", 163.0, rem)
    tab = DB.summarize(v, 4.0)
    b = tab["b"]
    assert abs(b["arms"]["moe_kernel"]["removed_ms"] - 45.25) < 1e-6 and b["aa_spread_ms"] == 0.5
    assert abs(b["arms"]["(moe collectives)"]["removed_ms"] - 15.0) < 1e-6
    assert b["arms"]["drafter"]["resolved"] and not b["arms"]["bf16_sums"]["resolved"]
    res = DB.verdict(tab)
    assert res["usable"] and res["claim"]["holds"] == "yes", res
    assert res["uneven_contexts"]["reading"] == "explain the served gap"
    assert abs(res["uneven_contexts"]["past_262144_ms"] - 7.0) < 1e-6
    text = DB.table(tab, res, {"b": {"begin": [5.0, 6.0]}})
    assert "bf16_sums" in text and "*" in text and len(text.splitlines()) < 40
    # a noisy host: its rounds do not count, and without enough quiet ones the result is not usable
    loud = [dict(x, round=x["round"] + 6, step_ms=[500.0] * 3) for x in _visits("b", 170.0, rem, outside=30.0)]
    assert DB.summarize(v + loud, 4.0)["b"]["full_ms"] == b["full_ms"]
    assert not DB.verdict(DB.summarize(loud, 4.0))["usable"]
    assert not DB.verdict(tab, ["x"])["usable"]
    low = {k: x / 3 for k, x in rem.items()}
    res = DB.verdict(DB.summarize(_visits("b", 170.0, low) + _visits("a", 169.0, low), 4.0))
    assert res["claim"]["holds"] == "no" and res["uneven_contexts"]["reading"].startswith("do not explain")


def test_states_and_cores():
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    assert DB.visible_cores("0-63") == list(range(64)) and DB.visible_cores("4,1-2") == [1, 2, 4]
    for pg, states in ((4, DB.STATES4), (8, DB.STATES8)):
        assert list(states) == ["a", "b", "c", "d"]
        for name, st in states.items():
            assert len(st) == 4 and all(len(g) <= pg for g in st)
            rows = max(sum(r for _, r in g) for g in st)
            assert (16 < rows <= 32) if name != "d" else (8 < rows <= 16)
            assert {r for g in st for _, r in g} <= {4, 7}
        assert max(c for g in states["b"] for c, _ in g) > 262144 >= max(c for g in states["c"] for c, _ in g)
    p = DB.profile(DB.parser().parse_args([]))
    assert p.name == "C32S4" and p.global_pages == p.dspark_batch_global_pages == 8812 - 1024
    b = DB.make_batch(DB.STATES4["b"], 1, 3, None, 4, 1000, 8000, 256, 8)
    assert all(s.start + 1 <= len(s.gpages) * 128 for s in b.seqs) and len(b.spec) == 16
    assert all(i["slot"] // 4 == i["g"] and len(i["drafts"]) == i["n"] for i in b.spec.values())
    assert sum(s.start + 1 > (len(s.gpages) - 1) * 128 for s in b.seqs) > 0


# ------------------------------------------------------------------------------------------------- the exits
def _rank_like(rank, watch, mode):  # (Watch looks for the thread that runs _rank)
    def _rank():
        watch.arm(rank)
        watch.beat(rank, "warm-up case 3")
        from merlin.serving.ergo.neuron.engine import decode_bench as DB
        with DB.errors_to(watch, rank):
            if mode == "error":
                time.sleep(0.5 * (rank != 1))
                raise RuntimeError("the cause" if rank == 1 else "a consequence")
            if mode == "stall":
                time.sleep(600)
        raise SystemExit(3)
    _rank()


@pytest.mark.parametrize("mode", ["error", "stall", "not usable"])
def test_exits(tmp_path, capfd, mode):
    from merlin.serving.ergo.neuron.engine import decode_bench as DB
    ctx = mp.get_context("spawn")
    watch = DB.Watch(ctx, 3, str(tmp_path), 12.0, 12.0)
    ps = [ctx.Process(target=_rank_like, args=(r, watch, mode)) for r in range(3)]
    for p in ps:
        p.start()
    t = time.monotonic()
    rc = DB.supervise(ps, watch, grace=2.0, kill=2.0)
    text = capfd.readouterr().out
    assert time.monotonic() - t < 60 and rc == (3 if mode == "not usable" else 1)
    if mode == "error":
        assert "FIRST ERROR, rank1" in text and "the cause" in text.splitlines()[-1]
    if mode == "stall":
        assert "ranks 0-2 (3), last: warm-up case 3" in text and "in _rank" in text
        assert "STALL" in text.strip().splitlines()[-1]
