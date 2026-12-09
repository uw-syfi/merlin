"""Multi-rank CPU emulation (gloo, one process per rank) of the region ops with several attention-DP groups: rows of
each group gathered over the DP groups for the MoE / dense / embedding / head, reduced back with reduce-scatter over
the world + all-gather over the group's TP ranks; KV heads replicated when attn_tp > KV heads. Compared with RefOps on
the same synthetic weights, the service scheduler spreading requests over the DP groups."""

from __future__ import annotations

import os
import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

CFG = dict(local_attention_window=512, num_hidden_layers=4, vocab_size=1024, num_attention_heads=8,
           num_key_value_heads=2, head_dim=16, hidden_size=128)


def _cfg(tp=2, layers=4):
    from merlin.serving.ergo.reference.config import tiny_config
    if tp == 16:  # the v1 TP16 shape: 8 KV heads, each shared by a pair of ranks (KV split case)
        return tiny_config(**dict(CFG, num_attention_heads=16, num_key_value_heads=8, num_experts=64, head_dim=8,
                                  num_hidden_layers=layers))
    return tiny_config(**dict(CFG, num_hidden_layers=layers))


def _layout(tp, dp, cp=False):
    """cp: False | True (CP over the DP groups) | "kvs" (+ KV split across the TP pair: 2 x dp stripes) | "kvsg" (the
    gated split: each sequence's first 2048 tokens replicated in the pair, 15 replicated pages per rank)."""
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    w = tp * dp
    gate = dict(kv_split_from=2048, kv_split_rep_pages=15) if cp in ("kvsg", "kvsg8") else {}
    if cp in ("fp8", "kvsg8"):  # FP8 global KV (kvquant.py) under CP / the gated split
        gate["global_kv_dtype"] = "fp8"
    return LayoutConfig(name=f"cpu-tp{tp}dp{dp}" + ("cp" if cp else "") + (str(cp) if isinstance(cp, str) else ""),
                        replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w, dense_tp=w, lm_tp=w, cores=w,
                        global_cp_over_dp=bool(cp), kv_split=cp in ("kvs", "kvsg", "kvsg8"), **gate)


def _stripes(dp, cp):
    return 1 if not cp else dp * (2 if cp in ("kvs", "kvsg", "kvsg8") else 1)


def _split_kw(lay):
    return dict(split_from=lay.kv_split_from // 128, split_rep=lay.kv_split_rep_pages or None) if lay.kv_split else {}


GP = 31  # global pages per group (non-CP) / per stripe (CP) given to the scheduler (+1 scratch page on the ranks)


def _prof(cp=False):
    from merlin.serving.ergo.service import settings as S
    if cp:  # requests longer than one stripe (31 pages = 3968 tokens), prefix reuse + host tier (spill / fill)
        return replace(S.PROFILES["STUB"], global_pages=GP, local_pages=31, max_seqs=3, prefill_chunk=512,
                       max_decode_rows=4, max_context=16384, host_pages=64)
    return replace(S.PROFILES["STUB"], global_pages=GP, local_pages=31, max_seqs=3, prefill_chunk=512,
                   max_decode_rows=4, max_context=4096)


def _requests(sched, cfg, cp=False, scale=1.0):
    rng = random.Random(0)
    lens = (700, 90, 1100, 300, 40) if not cp else tuple(max(8, int(n * scale)) for n in (6000, 90, 1100, 9000, 40, 300))
    prompts = [[rng.randrange(3, cfg.vocab_size) for _ in range(n)] for n in lens]
    if cp:  # a later request reusing request 0's prompt (prefix-cache hit, possibly filled back from the host tier)
        prompts.append(prompts[0] + [rng.randrange(3, cfg.vocab_size) for _ in range(200)])
        prompts += [prompts[2] + [rng.randrange(3, cfg.vocab_size) for _ in range(100)],
                    [rng.randrange(3, cfg.vocab_size) for _ in range(500)],
                    [rng.randrange(3, cfg.vocab_size) for _ in range(700)]]

    sched_prompts[:] = prompts
    for rid, pr in enumerate(prompts):
        sched.add(rid, pr, 4, ignore_eos=True)


def _second_wave(sched):
    for rid, base in ((100, 0), (101, 2)):
        sched.add(rid, list(sched_prompts[base]) + [7 + rid] * 50, 4, ignore_eos=True)


sched_prompts: list = []


def _rank(rank, tp, dp, port, out_path, block=1, cp=False, layers=4, fixed=0, opts=None):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp, layers), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", block)
    ops.set_option("block_prefill", block)  # prefill steps in multi-layer regions too
    if fixed:
        ops.set_option("cp_fixed_pages", fixed)
    for k_, v_ in (opts or {}).items():
        ops.set_option(k_, v_)
    assert ops.ns == _stripes(dp, cp) or not cp, (ops.ns, cp)  # the KV split really runs 2 x dp stripes
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    sched = Scheduler(_prof(bool(cp)), dp, cp=_stripes(dp, cp), **_split_kw(lay))
    _requests(sched, cfg, bool(cp), scale=min(1.0, _stripes(dp, cp) / 4))  # fewer stripes: shorter requests
    rec = []
    while (b := sched.schedule()) is not None:  # every rank schedules identically (deterministic scheduler)
        if cp and len(rec) == 39:  # a second wave reusing evicted (host-tier) prefixes: global fills on stripes
            _second_wave(sched)
        t = eng.forward(b)
        sched.complete(b, t)
        rec.append((b, t))
    for kv in sched.kv:
        kv.check()
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((rec, sched.stats, [kv.stats for kv in sched.kv]), f)
    dist.barrier()


@pytest.mark.parametrize("tp,dp,block,cp", [(2, 4, 1, False), (4, 2, 1, False), (2, 4, 4, False), (2, 4, 1, True),
                                           (2, 4, 4, True), (16, 2, 1, True), (16, 2, 1, "kvs"), (16, 2, 4, "kvs"),
                                           (16, 2, 1, "kvsg"), (16, 2, 4, "kvsg"), (2, 4, 1, "fp8"),
                                           (16, 2, 1, "kvsg8"), (16, 2, 4, "kvsg8")])
def test_dp_groups_match_refops(tmp_path, tp, dp, block, cp):
    import torch.multiprocessing as mp
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine, KVPools, RefOps
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "rec.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, cp)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=600)
        assert p.exitcode == 0
    rec, stats, kvstats = pickle.load(open(out, "rb"))
    cfg = _cfg(tp)
    pools = {g: KVPools(cfg, (GP + 1) * max(dp, _stripes(dp, cp)), 32, cfg.num_key_value_heads, torch.float32,
                        fp8_global=cp in ("fp8", "kvsg8")) for g in range(dp)}  # the FP8-KV reference semantics
    if cp:  # global page ids are unique over the groups (striped pool): one global tensor + host store for all
        for g in range(1, dp):
            pools[g].g = pools[0].g  # (host stores stay per group: ops are routed to the owner group's list)
    ref = ErgoEngine(cfg, _layout(1, 1), RefOps(reference_from_synth(Synth(cfg, 3))), pools, groups=list(range(dp)))
    groups_used = set()
    for b, t in rec:
        groups_used |= {s.group for s in b.seqs}
        assert ref.forward(b) == t, (b.step, b.kind)
    assert groups_used == set(range(dp))  # requests really spread over every DP group
    assert len(rec) > 5
    if cp:  # longer than one stripe, prefix hit; the host tier actually moved pages
        assert max(s.end for b, _ in rec for s in b.seqs) > GP * 128 * min(1.0, _stripes(dp, cp) / 4)
        assert stats["cached_tokens"] > 0, stats
        assert any(op[0] == "fill" and op[1] == "g" for b, _ in rec for lst in b.ops for op in lst)
        print("kv stats", kvstats)


# ------------------------------------------------------------------------------------------ SP prefill
def _sp_requests(sched, cfg, cp, tail=False):
    rng = random.Random(1)
    if tail == "reuse":  # the fr gate's pattern: a cold prompt (SP), then the prompt + its first outputs (prefix hit)
        sched.sp_prompt0 = [rng.randrange(3, cfg.vocab_size) for _ in range(3000)]
        sched.add(0, sched.sp_prompt0, 4, ignore_eos=True)
        return rng
    if tail == "partial":  # 2 SP steps of 4 x 512, then 900 tokens: 2-of-4-group SP step (empty groups pad)
        sched.add(0, [rng.randrange(3, cfg.vocab_size) for _ in range(2 * 2048 + 900)], 4, ignore_eos=True)
        return rng
    if tail:  # 2 SP steps of 4 x 512, then 5 tokens left (pieces would be 2, 1, 1, 1): the owner finishes alone
        sched.add(0, [rng.randrange(3, cfg.vocab_size) for _ in range(2 * 2048 + 5)], 4, ignore_eos=True)
        return rng
    # a lone cold prompt split over the groups (cp: 3 SP steps of 2048 tokens, a request arriving after the 2nd ends
    # SP; no cp: the prompt ends in its 2nd SP step)
    sched.add(0, [rng.randrange(3, cfg.vocab_size) for _ in range(5000 if cp else 3000)], 4, ignore_eos=True)
    return rng


def _sp_rank(rank, tp, dp, port, out_path, block, cp, sp, tail=False, opts=None):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", block)
    ops.set_option("block_prefill", block)
    for k_, v_ in (opts or {}).items():
        ops.set_option(k_, v_)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    sched = Scheduler(replace(_prof(bool(cp)), sp_prefill=sp), dp, cp=_stripes(dp, cp), **_split_kw(lay))
    rng = _sp_requests(sched, cfg, bool(cp), tail)
    out, n = {}, 0
    while (b := sched.schedule()) is not None:
        n += 1
        if n == (2 if cp else 3) and not isinstance(cp, str) and not tail:  # a request arriving (cp: during the SP prefill, which stops)
            sched.add(1, [rng.randrange(3, cfg.vocab_size) for _ in range(700)], 4, ignore_eos=True)
        if n == 1 and sp:
            assert len({s.group for s in b.seqs if s.rid == 0}) == dp, b.seqs  # really split
        for rid, tok, _ in sched.complete(b, eng.forward(b)):
            out.setdefault(rid, []).append(tok)
        if tail == "reuse" and len(out.get(0, ())) == 4 and 1 not in sched.reqs and 1 not in out:
            sched.add(1, sched.sp_prompt0 + out[0][:2], 4, ignore_eos=True)
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((out, sched.stats, ops.__dict__.get("rc_steps", 0)), f)
    dist.barrier()


@pytest.mark.parametrize("tp,dp,block,cp,tail", [(2, 4, 1, True, False), (2, 4, 4, True, False), (4, 2, 1, True, False),
                                                (16, 2, 1, "kvsg", False), (2, 4, 1, True, True),
                                                (2, 4, 1, True, "reuse")])
def test_sp_prefill_matches_per_group(tmp_path, tp, dp, block, cp, tail):
    """A lone prompt prefilled sequence-parallel over the DP groups gives the tokens of the per-group prefill."""
    import torch.multiprocessing as mp
    res = {}
    for sp in (False, True):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"sp{sp}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_sp_rank, args=(r, tp, dp, port, out, block, cp, sp, tail)) for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=600)
            assert p.exitcode == 0
        res[sp] = pickle.load(open(out, "rb"))
    assert res[True][1].get("sp_prefills") == 1, res[True][1]
    assert res[True][0] == res[False][0]
    assert sorted(res[True][0]) == ([0] if isinstance(cp, str) or tail is True else [0, 1])


def _rowcoll_runs(tmp_path, tp, dp, cp, tail=False):
    """Option `pre_rowcoll`: SP prefill steps run attention o_proj as RS16 over attn_tp, then the AG16 adapter
    (or kl_prefill_rows under nki2); tokens match the all-reduce baseline and adopting steps are counted."""
    import torch.multiprocessing as mp
    res = {}
    for rc in (0, 1):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"rc{rc}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_sp_rank, args=(r, tp, dp, port, out, 1, cp, True, tail, {"pre_rowcoll": rc}))
              for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=900)
            assert p.exitcode == 0
        res[rc] = pickle.load(open(out, "rb"))
    assert res[0][2] == 0 and res[1][2] > 0, (res[0][2], res[1][2])
    assert res[1][1].get("sp_prefills") == res[0][1].get("sp_prefills") == 1
    assert res[1][0] == res[0][0]
    return res


@pytest.mark.parametrize("tp,dp,cp", [(2, 4, True), (16, 2, "kvsg8")])
def test_sp_prefill_rowcoll_matches(tmp_path, tp, dp, cp):
    """pre_rowcoll vs all-reduce on SP prefill steps: equal tokens."""
    _rowcoll_runs(tmp_path, tp, dp, cp)


def test_sp_prefill_rowcoll_partial_groups(tmp_path):
    """pre_rowcoll on a partial-group SP step (2 of 4 groups hold pieces, R=1024; empty groups pad):
    tokens equal the all-reduce run and padding rows do not leak."""
    res = _rowcoll_runs(tmp_path, 2, 4, True, tail="partial")
    assert res[1][2] >= 3, res[1][2]


def _pre_dec_cases(dp):
    """Mixed prefill steps as the warm-up plan's 'pre_dec' cases build them (warmup.make_batch), at CPU scale."""
    out = []
    for sub in ("prefill", "sp_prefill"):
        for dg, db in ((1, 1), (2, 1), (1, 2)):
            mult = 1 if sub == "prefill" else dp - dg
            for dctx in (300, 2500):
                out.append(dict(kind="pre_dec", sub=sub, B=1, n=512, ctx=mult * 512 + 700, dctx=dctx, R=1024, dg=dg,
                                db=db, label=f"pre_dec-{sub}-ctx{mult * 512 + 700}-d{dctx}-g{dg}x{db}"))
    return out


def _pre_dec_rank(rank, tp, dp, port, out_path, cp):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine import warmup as WU
    from merlin.serving.ergo.neuron.engine.batch import StepBatch
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    cfg, lay = _cfg(tp), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    rec, step, mixed_rc = [], 0, 0
    for sub in ("prefill", "sp_prefill"):
        for rc in (0, 1):
            ops.set_option("pre_rowcoll", rc)
            for c in (c for c in _pre_dec_cases(dp) if c["sub"] == sub):
                step += 1
                b = WU.make_batch(c, step, dp, GP + 1, 32, _stripes(dp, cp), smap=getattr(ops, "smap", None))
                t0 = None
                if sub == "sp_prefill":
                    b0 = StepBatch(step=step, kind="prefill", seqs=[s_ for s_ in b.seqs if s_.n > 1],
                                   ops=[[] for _ in range(dp)])
                    t0 = eng.forward(b0)
                n0 = ops.__dict__.get("rc_steps", 0)
                rec.append((b, eng.forward(b), t0))
                mixed_rc += ops.__dict__.get("rc_steps", 0) - n0
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((rec, mixed_rc), f)
    dist.barrier()


@pytest.mark.parametrize("cp", [True, "fp8"])
def test_pre_dec_warm_batches_match_refops(tmp_path, cp):
    """537c924: the warm-up plan's mixed prefill steps ('pre_dec') run through multi-rank ops with pre_rowcoll
    off and on (never adopted). Plain pieces match RefOps; SP pieces match their SP-only step and rc 0 == rc 1."""
    import torch.multiprocessing as mp
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine, KVPools, RefOps
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth
    tp, dp = 2, 4
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "pd.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_pre_dec_rank, args=(r, tp, dp, port, out, cp)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=600)
        assert p.exitcode == 0
    rec, rc_steps = pickle.load(open(out, "rb"))
    assert rc_steps == 0
    assert len(rec) == 2 * len(_pre_dec_cases(dp))
    cfg = _cfg(tp)
    pools = {g: KVPools(cfg, (GP + 1) * max(dp, _stripes(dp, cp)), 32, cfg.num_key_value_heads, torch.float32,
                        fp8_global=cp == "fp8") for g in range(dp)}
    for g in range(1, dp):
        pools[g].g = pools[0].g
    ref = ErgoEngine(cfg, _layout(1, 1), RefOps(reference_from_synth(Synth(cfg, 3))), pools, groups=list(range(dp)))
    nsp = len([c for c in _pre_dec_cases(dp) if c["sub"] == "sp_prefill"])
    for b, t, t0 in rec:
        assert sum(s_.n == 1 for s_ in b.seqs) >= 1 and any(s_.n == 512 for s_ in b.seqs)
        if t0 is None:
            assert ref.forward(b) == t, (b.step, [(s_.rid, s_.group, s_.start, s_.n) for s_ in b.seqs])
        else:
            assert t[0] == t0[0], (b.step, t, t0)
    sp = [x for x in rec if x[2] is not None]
    assert len(sp) == 2 * nsp and [x[1] for x in sp[:nsp]] == [x[1] for x in sp[nsp:]]


@pytest.mark.parametrize("tp,dp,cp", [(2, 4, True), (16, 2, "kvsg8")])
def test_whole_step_decode_equals_blocks(tmp_path, tp, dp, cp, request):
    """C1's whole-step decode region (engine2): a 32-layer model decoded in ONE region (block = layers, embed + head
    folded in, fixed-shape CP indices) gives exactly the tokens of 16-layer blocks (both runs as the CP tests)."""
    if tp * dp >= 32 and not os.environ.get("ERGO_TEST_ISOLATED"):
        # (lead, 2026-12-05) the 32-rank case runs in its own pytest process: in a long suite its gloo-emulation ranks
        # died now and then with "malloc(): unaligned tcache chunk detected" (Coll._w docstring), never alone
        import subprocess
        import sys
        r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", request.node.nodeid],
                           env=dict(os.environ, ERGO_TEST_ISOLATED="1"), capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
        return
    import torch.multiprocessing as mp
    toks = {}
    for name, block, fixed in (("blocks16", 16, 0), ("whole", 32, 64)):
        with socket.socket() as s_:
            s_.bind(("127.0.0.1", 0))
            port = s_.getsockname()[1]
        out = str(tmp_path / f"{name}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, cp, 32, fixed)) for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=900)
            assert p.exitcode == 0
        rec = pickle.load(open(out, "rb"))[0]
        toks[name] = [(b.step, t) for b, t in rec]
    assert toks["whole"] == toks["blocks16"]


# ------------------------------------------------------------------------------------------ batched decode == solo
_BS_LENS = (2100, 505, 530, 90, 1300)  # rid 0: a lone cold prompt (SP prefill); 505 / 530: decode crosses the local
_BS_JOIN = {1: 2, 2: 5, 3: 12, 4: 20}  # window / ring page boundaries; arrival step of each later request
_BS_NEW = 24


def _bs_rank(rank, tp, dp, port, out_path, cp, pack, mode, switches):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    for k, v in dict(block=4, block_prefill=1, cp_fixed_pages=64, **switches).items():
        ops.set_option(k, v)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    rng = random.Random(7)
    prompts = [[rng.randrange(3, cfg.vocab_size) for _ in range(n)] for n in _BS_LENS]
    prof = replace(_prof(True), sp_prefill=True, prefix_cache=False, max_seqs=8, max_decode_rows=4)
    out, rows_seen = {}, []

    def run(rids, join):
        sched = Scheduler(prof, dp, cp=_stripes(dp, cp), **_split_kw(lay))
        pending = dict(join)
        for rid in rids:
            if rid not in pending:
                sched.add(rid, prompts[rid], _BS_NEW, ignore_eos=True)
        n = 0
        while True:
            for rid, at in list(pending.items()):
                if n >= at:
                    sched.add(rid, prompts[rid], _BS_NEW, ignore_eos=True)
                    del pending[rid]
            b = sched.schedule()
            if b is None:
                if not pending:
                    break
                n += 1
                continue
            n += 1
            if b.kind == "decode":
                rows_seen.append(len(b.seqs))
            for rid, tok, _ in sched.complete(b, eng.forward(b)):
                out.setdefault(rid, []).append(tok)
        for kv in sched.kv:
            kv.check()

    if mode == "batch":
        run(list(range(len(prompts))), _BS_JOIN)
    else:  # each request alone, from empty pools
        for rid in range(len(prompts)):
            run([rid], {})
            ops.reset()
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((out, rows_seen), f)
    dist.barrier()


def test_batched_decode_equals_solo(tmp_path):
    """Batched decode (C32 layout CP4, SP prefill first, requests joining / finishing mid-way, block regions):
    every request's tokens equal its solo decode at every step."""
    import torch.multiprocessing as mp
    res = {}
    for mode in ("batch", "solo"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"{mode}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_bs_rank, args=(r, 2, 4, port, out, True, 0, mode, {})) for r in range(8)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=900)
            assert p.exitcode == 0
        res[mode] = pickle.load(open(out, "rb"))
    (bt, rows), (st, _) = res["batch"], res["solo"]
    assert max(rows) >= 3 and sorted(bt) == sorted(st) == list(range(len(_BS_LENS)))
    for rid in st:
        assert len(bt[rid]) == len(st[rid]) == _BS_NEW
        bad = [i for i, (a, b) in enumerate(zip(bt[rid], st[rid])) if a != b]
        assert not bad, f"request {rid}: batched != solo at steps {bad[:8]} (batch {bt[rid][:12]} solo {st[rid][:12]})"


def _pipe_rank(rank, tp, dp, port, out_path, cp, block):
    """Step pipelining: the scheduler's serial batches replayed with decode steps fed on device ([FEED] tokens, the
    next step launched before the previous one's tokens are read) give the serial run's tokens."""
    import copy
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import FEED, NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, cp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    for k, v in dict(block=block, block_prefill=1, cp_fixed_pages=64).items():
        ops.set_option(k, v)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    rng = random.Random(7)
    prompts = [[rng.randrange(3, cfg.vocab_size) for _ in range(n)] for n in _BS_LENS]
    prof = replace(_prof(True), sp_prefill=True, prefix_cache=False, max_seqs=8, max_decode_rows=4)
    sched = Scheduler(prof, dp, cp=_stripes(dp, cp), **_split_kw(lay))
    for rid in range(len(prompts)):
        sched.add(rid, prompts[rid], _BS_NEW, ignore_eos=True)
    rec, serial = [], []
    while True:
        b = sched.schedule()
        if b is None:
            break
        rec.append(copy.deepcopy(b))
        toks = eng.forward(b)
        serial.append(dict(toks))
        sched.complete(b, toks)
    ops.reset()
    piped, pend, fed_steps = [None] * len(rec), None, 0
    for k, b in enumerate(rec):
        b = copy.deepcopy(b)
        prev = rec[k - 1] if k else None
        can = (pend is not None and b.kind == "decode" and prev.kind == "decode" and not any(b.ops)
               and all(any(p.rid == s.rid and p.sample for p in prev.seqs) for s in b.seqs))
        if can:
            for s in b.seqs:
                s.tokens = [FEED]
            nxt = eng.forward(b, feed=pend, sync=False)  # launched before the previous step's tokens are read
            fed_steps += 1
        else:
            if pend is not None:
                piped[k - 1] = pend.result()
                pend = None
            nxt = eng.forward(b, sync=False)
        if pend is not None:
            piped[k - 1] = pend.result()
        pend = nxt
    piped[-1] = pend.result()
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((serial, piped, fed_steps, dict(eng.__dict__.get("feed_stats", {}))), f)


@pytest.mark.parametrize("cp,block", [(True, 4), (False, 4), (True, 1)])
def test_pipelined_decode_equals_serial(tmp_path, cp, block):
    """Step pipelining (device-side token feed): same tokens as the serial engine; block 1 resolves on the host."""
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "pipe.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_pipe_rank, args=(r, 2, 4, port, out, cp, block)) for r in range(8)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=900)
        assert p.exitcode == 0
    serial, piped, fed, stats = pickle.load(open(out, "rb"))
    assert fed >= 5, fed
    assert stats.get("device" if block > 1 else "host") == fed, stats  # (block 1: resolved on the host)
    assert serial == piped


def _steploop_rank(rank, tp, dp, port, out_path):
    """The worker's StepLoop over this rank's engine, serial vs pipelined (Scheduler.schedule_ahead -> [FEED] rows,
    ErgoEngine.forward(feed=, sync=False)): every rank drives its own (deterministic) scheduler."""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    from merlin.serving.ergo.service.steploop import StepLoop
    cfg, lay = _cfg(tp), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    for k, v in dict(block=4, block_prefill=1, cp_fixed_pages=64).items():
        ops.set_option(k, v)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])

    class Runner:
        def step(self, b):
            return eng.forward(b)

        def launch(self, b, feed=None):
            return eng.forward(b, feed=feed if b.feed else None, sync=False)

    rng = random.Random(7)
    prompts = [[rng.randrange(3, cfg.vocab_size) for _ in range(n)] for n in _BS_LENS]
    prof = replace(_prof(True), sp_prefill=True, prefix_cache=False, max_seqs=8, max_decode_rows=4)
    res = {}
    for pipe in (False, True):
        ops.reset()
        sched = Scheduler(prof, dp, cp=_stripes(dp, cp=True), **_split_kw(lay))
        for rid in range(len(prompts)):
            sched.add(rid, prompts[rid], _BS_NEW, ignore_eos=True)
        loop, outs = StepLoop(Runner(), pipe), {}
        while not (sched.idle() and not loop.busy()):
            for rid, tok, fin, _ in loop.tick(sched):
                outs.setdefault(rid, []).append(tok)
        res[pipe] = (outs, sched.stats.get("ahead_steps", 0))
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((res, dict(eng.__dict__.get("feed_stats", {}))), f)


def test_steploop_pipelined_equals_serial(tmp_path):
    """scaffold's side of step pipelining end to end on the CPU engine (CP, block 4: device feed)."""
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "loop.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_steploop_rank, args=(r, 2, 4, port, out)) for r in range(8)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=900)
        assert p.exitcode == 0
    res, stats = pickle.load(open(out, "rb"))
    assert res[False][0] == res[True][0] and len(res[True][0]) == len(_BS_LENS)
    assert res[True][1] >= 5 and stats.get("device", 0) >= res[True][1], (res[True][1], stats)


def _sp_oldest_rank(rank, tp, dp, port, out_path, sp):
    """Three cold prompts admitted at once, one per group (C32 under KV pressure): sp_oldest prefills them one after
    another sequence-parallel over every group (the others wait), else each in its own group."""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 64, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    prof = replace(_prof(True), local_pages=63, sp_prefill=sp, sp_oldest=sp)
    sched = Scheduler(prof, dp, cp=_stripes(dp, True), **_split_kw(lay))
    rng = random.Random(5)
    for rid, n in enumerate((2100, 1500, 1200)):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 4, ignore_eos=True)
    out, multi = {}, 0
    while (b := sched.schedule()) is not None:
        rids = {s.rid for s in b.seqs}
        if len(rids) == 1 and len({s.group for s in b.seqs}) == dp and sum(1 for r in sched.reqs.values() if r.prefilling) > 1:
            multi += 1  # an SP step while other requests were prefilling too
        for rid, tok, _ in sched.complete(b, eng.forward(b)):
            out.setdefault(rid, []).append(tok)
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((out, sched.stats, multi), f)
    dist.barrier()


def test_sp_oldest_matches_per_group(tmp_path):
    """sp_oldest (C32 under KV pressure) gives the per-group prefill's tokens, with SP steps while others wait."""
    import torch.multiprocessing as mp
    res = {}
    for sp in (False, True):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"spo{sp}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_sp_oldest_rank, args=(r, 2, 4, port, out, sp)) for r in range(8)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=600)
            assert p.exitcode == 0
        res[sp] = pickle.load(open(out, "rb"))
    assert res[True][0] == res[False][0] and sorted(res[True][0]) == [0, 1, 2]
    assert res[True][1].get("sp_prefills", 0) == 3 and res[True][2] >= 2, (res[True][1], res[True][2])


def _sp_resume_rank(rank, tp, dp, port, out_path, resume):
    """A cached prompt, then a follow-up with 2.6k uncached tokens: sp_resume_min prefills the follow-up sequence-
    parallel from its prefix hit (helper groups get the owner's window by an lsync op), else in its own group."""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 64, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    prof = replace(_prof(True), local_pages=63, sp_prefill=True, prefix_cache=True,
                   sp_resume_min=1024 if resume else 0)
    sched = Scheduler(prof, dp, cp=_stripes(dp, True), **_split_kw(lay))
    rng = random.Random(9)
    p0 = [rng.randrange(3, cfg.vocab_size) for _ in range(1500)]
    out = {}
    for rid, prompt in ((0, p0), (1, p0 + [rng.randrange(3, cfg.vocab_size) for _ in range(2600)])):
        sched.add(rid, prompt, 4, ignore_eos=True)
        while (b := sched.schedule()) is not None:
            for r_, tok, _ in sched.complete(b, eng.forward(b)):
                out.setdefault(r_, []).append(tok)
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((out, sched.stats), f)
    dist.barrier()


def test_sp_resume_matches_per_group(tmp_path):
    """sp_resume_min: a prefix-hit follow-up prefilled sequence-parallel (lsync'd helper windows) gives the per-group
    prefill's tokens."""
    import torch.multiprocessing as mp
    res = {}
    for resume in (False, True):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"spr{resume}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_sp_resume_rank, args=(r, 2, 4, port, out, resume)) for r in range(8)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=600)
            assert p.exitcode == 0
        res[resume] = pickle.load(open(out, "rb"))
    assert res[True][0] == res[False][0] and sorted(res[True][0]) == [0, 1]
    assert res[True][1].get("sp_resumes", 0) == 1 and res[True][1]["cached_tokens"] > 0, res[True][1]


def _fr_rank(rank, tp, dp, port, out_path, cache, short=False, opts=None):
    """The fr gate's restart pattern (j397's device fr failed on it): records decode, then restart from their prompt +
    the first j generated tokens (a prefix hit ending mid-page), concurrently, under C32's admission knobs (sp_oldest,
    admit_dedup, admit_hit_first, admit_age_s) with SP prefill; cache=False prefills every restart cold."""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(tp), _layout(tp, dp, True)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), GP + 1, 64, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    for k_, v_ in (opts or {}).items():  # C32's engine options (those that run on CPU)
        ops.set_option(k_, v_)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    prof = replace(_prof(True), local_pages=63, sp_prefill=True, sp_oldest=True, prefix_cache=cache,
                   admit_dedup=cache, admit_hit_first=cache, admit_age_s=0.0001 if cache else 0.0)
    sched = Scheduler(prof, dp, cp=_stripes(dp, True), **_split_kw(lay))
    rng = random.Random(13)
    lens = (71, 90, 60, 94) if short else (1500, 700, 2300)  # short: the fr records' prompts (j412: the first
    #   restarts with a one-page prefix hit, start 128 and the window not yet full, return garbage on the device)
    recs = {i: [rng.randrange(3, cfg.vocab_size) for _ in range(n)] for i, n in enumerate(lens)}
    cuts = [34, 27, 4, 22, 3] if short else [3, 1, 2, 3]  # restart after j generated tokens: prompt_k + out_k[:j]
    mt = 40 if short else 4
    live, rid, out = {}, 0, {}
    for i, p in recs.items():
        sched.add(rid, p, mt, ignore_eos=True)
        live[rid] = (i, 0, p)
        rid += 1
    while (b := sched.schedule()) is not None:
        for r_, tok, fin in sched.complete(b, eng.forward(b)):
            out.setdefault(r_, []).append(tok)
            if fin:
                i, k, p = live.pop(r_)
                if k + 1 < len(cuts):
                    q = p + out[r_][:cuts[k]]
                    sched.add(rid, q, mt, ignore_eos=True)
                    live[rid] = (i, k + 1, q)
                    rid += 1
    for kv in sched.kv:
        kv.check()
    assert sched.out_l == [0] * dp, sched.out_l
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((out, sched.stats), f)
    dist.barrier()


@pytest.mark.parametrize("short,opts", [(False, None), (True, None), (True, dict(
    cp_fixed_pages=64, block=1, block_prefill=1))])
def test_fr_restarts_match_cold(tmp_path, short, opts):
    """fr restarts through prefix hits (SP prefill, dedup / hit-first / age admission) give the cold prefill's tokens
    on the 8-rank CPU engine (real KV pools, CP stripes, head rows); short: the fr records' prompt lengths (one-page
    hits, start 128, the window not yet full)."""
    import torch.multiprocessing as mp
    res = {}
    for cache in (False, True):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"fr{cache}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_fr_rank, args=(r, 2, 4, port, out, cache, short, opts)) for r in range(8)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=900)
            assert p.exitcode == 0
        res[cache] = pickle.load(open(out, "rb"))
    assert res[True][0] == res[False][0] and len(res[True][0]) == (20 if short else 12), (res[True][0], res[False][0])
    assert res[True][1]["cached_tokens"] > 0 and res[True][1].get("sp_prefills", 0) > 0, res[True][1]


def _block_rows_rank(rank, tp, dp, port, out_path, cp, opts):
    """_rank with NeuronOps.block / decode_block counted."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    seen = {"block": 0, "nb": {}}
    real_b, real_d = NO.NeuronOps.block, NO.NeuronOps.decode_block

    def blk(self, *a, **k):
        seen["block"] += 1
        return real_b(self, *a, **k)

    def dec(self, R):
        nb = real_d(self, R)
        seen["nb"][int(R)] = nb
        return nb
    NO.NeuronOps.block, NO.NeuronOps.decode_block = blk, dec
    _rank(rank, tp, dp, port, out_path, 1, cp, 4, 0, opts)
    with open(f"{out_path}.seen.{rank}", "wb") as f:
        pickle.dump(seen, f)


@pytest.mark.parametrize("tp,dp,cp", [(2, 4, True), (2, 4, False)])
def test_block_rows_per_bucket_matches_refops(tmp_path, tp, dp, cp):
    """Option block_rows {8: 4} on torch decode MoE: the hard guard (j964) keeps every decode step at block=1
    (no block region runs), matching RefOps tokens. (NKI decode MoE path tested in test_block_rows_cpu.py.)"""
    import torch.multiprocessing as mp
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine, KVPools, RefOps
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "rec.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_block_rows_rank, args=(r, tp, dp, port, out, cp, {"block_rows": {"8": 4}}))
          for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=600)
        assert p.exitcode == 0
    seen = pickle.load(open(f"{out}.seen.0", "rb"))
    assert seen["nb"].get(8) == 1 and seen["nb"].get(1) == 1 and seen["block"] == 0, seen
    rec = pickle.load(open(out, "rb"))[0]
    cfg = _cfg(tp)
    pools = {g: KVPools(cfg, (GP + 1) * max(dp, _stripes(dp, cp)), 32, cfg.num_key_value_heads, torch.float32)
             for g in range(dp)}
    if cp:
        for g in range(1, dp):
            pools[g].g = pools[0].g
    ref = ErgoEngine(cfg, _layout(1, 1), RefOps(reference_from_synth(Synth(cfg, 3))), pools, groups=list(range(dp)))
    for b, t in rec:
        assert ref.forward(b) == t, (b.step, b.kind)


def test_block_rows_option_and_shape_key():
    """block_rows: per-bucket layers per decode region (dict or string), hard guard for non-NKI decode MoE,
    and shape_key tracks the guarded block size."""
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine import moe_kl as MK
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    keep = MK.DECODE_MAX_ROWS
    MK.DECODE_MAX_ROWS = 32
    try:
        ops = SimpleNamespace(options={"block": 1, "block_rows": {32: 4}, "moe_decode": "nki"})
        assert NO.NeuronOps.decode_block(ops, 32) == 4 and NO.NeuronOps.decode_block(ops, 8) == 1
        ops.options["block"] = 2
        assert NO.NeuronOps.decode_block(ops, 16) == 2
        # Hard guard (j964): non-NKI decode MoE buckets fall back to block=1
        for opts in ({"moe_decode": "torch"}, {}):
            g = SimpleNamespace(options=dict({"block": 1, "block_rows": {32: 4, 24: 2}}, **opts))
            assert NO.NeuronOps.decode_block(g, 32) == 1, opts
        # Stand-in string form ("32:2") also parses cleanly
        g_str = SimpleNamespace(options={"block": 1, "block_rows": "32:2", "moe_decode": "nki"})
        assert NO.NeuronOps.decode_block(g_str, 32) == 2
        MK.DECODE_MAX_ROWS = 16
        g = SimpleNamespace(options={"block": 1, "block_rows": {24: 2, 16: 2}, "moe_decode": "nki"})
        assert NO.NeuronOps.decode_block(g, 24) == 1 and NO.NeuronOps.decode_block(g, 16) == 2
    finally:
        MK.DECODE_MAX_ROWS = keep
    with pytest.raises(ValueError):
        NO.NeuronOps.set_option(SimpleNamespace(options={}, OPTIONS=NO.NeuronOps.OPTIONS, profile=False), "block_rows", {0: 2})
    s = SimpleNamespace(options={}, OPTIONS=NO.NeuronOps.OPTIONS, profile=False)
    NO.NeuronOps.set_option(s, "block_rows", "32:2,16:4")
    assert s.options["block_rows"] == {32: 2, 16: 4}
