"""Save-once host-KV tier (ERGO_HOST_SAVE_ONCE, host_slab.py; issue #80) on CPU, one process per emulated rank.

The pair members of a KV head (TP ranks 2k, 2k+1) share one /dev/shm slab: the owner spills replicated pages (local
pool, global pages below the gated split) once, the partner skips its copy and fills from the owner's bytes. Each rank
runs `NeuronOps.run_ops` twice on identical pools: the save-once path and the default private dict path; after every
batch of interleaved spill / fill / hfree ops (hid reuse inside a batch, slab overflow, a reset, ranks running at
different speeds) both sets of pools must be bitwise equal (bf16 and FP8 global pools, replicated + split pages), and
no /dev/shm segment may outlive the ranks."""

from __future__ import annotations

import os
import random
import signal
import time

import pytest

torch = pytest.importorskip("torch")

PAGE = 128
CP, P, J0, R = 2, 12, 4, 6  # stripes.StripeMap: 2 DP groups, 12 pages per rank, gated split (rep ids < 12)
NLOC = 10  # local pages per rank
RESET_AT = 40
KVH, D = 1, 8


def _shm_names(pids) -> list[str]:
    from merlin.serving.ergo.neuron.engine.host_slab import PREFIX, SHM_DIR
    return [n for n in os.listdir(SHM_DIR) if n.startswith(PREFIX) and n[len(PREFIX):].split("-")[0] in
            {str(p) for p in pids}]


def _content(seed: int, shape, dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g) * 3
    if dtype == torch.float8_e4m3fn:
        return x.to(torch.float8_e4m3fn)
    return x.to(dtype)


def _fake_ops(rank: int, fp8: bool, mode: str, store):
    """A NeuronOps with only what run_ops reads: 2 global + 2 local layers of one KV head, DP group 0, CP 2 + gated
    split (pair position u = rank % 2: the pair (0, 1) holds KV head 0, the pair (2, 3) KV head 1)."""
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap

    o = object.__new__(NeuronOps)
    o.rank, o.dev, o.cp, o.g, o.pair_u, o.kv_dup = rank, torch.device("cpu"), CP, 0, rank % 2, 2
    o.layout = type("L", (), {"attn_coords": staticmethod(lambda r: (0, 0, r))})()
    o.smap = StripeMap(CP, P, 2, J0, R)
    o.L = [dict(kind="global"), dict(kind="local"), dict(kind="global"), dict(kind="local")]
    o.pools, ng = {}, P + 1
    for i, L in enumerate(o.L):
        n = (ng if L["kind"] == "global" else NLOC) * PAGE
        if L["kind"] == "global" and fp8:
            o.pools[i] = (torch.zeros(n, KVH, D, dtype=torch.float8_e4m3fn), torch.zeros(n, KVH, D, dtype=torch.float8_e4m3fn),
                          torch.ones(n, dtype=torch.float32), torch.ones(n, dtype=torch.float32))
        else:
            o.pools[i] = (torch.zeros(n, KVH, D, dtype=torch.bfloat16), torch.zeros(n, KVH, D, dtype=torch.bfloat16))
    o.host, o.times, o.hkv, o._hkv_mode, o._hkv_store = {}, {}, None, mode, store
    return o


def _write_pages(ops, rank: int, step: int, rng: random.Random) -> None:
    """New KV written by a step: replicated / local pages get the same bytes on both pair members (the premise),
    split pages are the rank's own."""
    head = rank // 2
    for i, L in enumerate(ops.L):
        n = (P + 1) if L["kind"] == "global" else NLOC
        for page in rng.sample(range(n), 3):
            if L["kind"] == "global" and page >= R:  # split region of this rank (local ids R..P-1)
                who = rank
            else:
                who = 100 + head
            for k, t in enumerate(ops.pools[i]):
                seed = hash((step, i, page, k, who)) & 0x7FFFFFFF
                t[page * PAGE:(page + 1) * PAGE] = _content(seed, (PAGE, *t.shape[1:]), t.dtype)


def _gen_batches(n_batches: int, seed: int):
    """Deterministic op lists (the same on every rank of the group), kvcache-like: spills of replicated / split /
    local pages into recycled host ids, fills back into pages of the same regime and stripe, hfree after fills,
    an id reused for a new spill in the same batch."""
    rng = random.Random(seed)
    live, free_ids, nxt = {}, [], 0  # hid -> (pool, regime)
    split_ids = [CP * R + i * 2 * CP + s for i in range(P - R) for s in (0, CP)]  # group 0's stripes (u = 0, 1)
    out = []
    for b in range(n_batches):
        if b == RESET_AT:  # NeuronOps.reset: the scheduler starts over with an empty host tier
            out.append(None)
            live, free_ids, nxt = {}, [], 0
            continue
        ops = []
        for _ in range(rng.randrange(1, 12)):
            r = rng.random()
            if r < 0.45 or not live:
                hid = free_ids.pop() if free_ids else nxt
                nxt += hid == nxt
                pool = rng.choice("gl")
                if pool == "l":
                    page, reg = rng.randrange(NLOC - 1), "l"
                elif rng.random() < 0.6:
                    page = rng.randrange(CP * R)
                    page -= page % CP  # group 0's replicated stripe
                    reg = "rep"
                else:
                    page = rng.choice(split_ids)
                    reg = ("spl", (page - CP * R) % (2 * CP))
                ops.append(("spill", pool, page, hid))
                live[hid] = (pool, reg)
            elif r < 0.8:
                hid = rng.choice(sorted(live))
                pool, reg = live[hid]
                if reg == "l":
                    page = rng.randrange(NLOC - 1)
                elif reg == "rep":
                    page = rng.randrange(CP * R)
                    page -= page % CP
                else:
                    page = rng.choice([x for x in split_ids if (x - CP * R) % (2 * CP) == reg[1]])
                ops.append(("fill", pool, hid, page))
                if rng.random() < 0.7:  # kvcache: a fill releases the host entry
                    ops.append(("hfree", hid))
                    del live[hid]
                    free_ids.append(hid)
            else:
                hid = rng.choice(sorted(live))
                ops.append(("hfree", hid))
                del live[hid]
                free_ids.append(hid)
        out.append(ops)
    return out


def _pair_rank(rank: int, fp8: bool, mode: str, slots: int, store_path: str, res_path: str, seed: int) -> None:
    os.environ["ERGO_HOST_SAVE_ONCE_SLOTS"] = str(slots)
    os.environ["ERGO_HOST_SAVE_ONCE_TIMEOUT_S"] = "60"
    import torch.distributed as dist

    store = dist.FileStore(store_path, -1)
    a, b = _fake_ops(rank, fp8, mode, store), _fake_ops(rank, fp8, "0", None)
    batches = _gen_batches(60, seed)
    wr = random.Random(seed + 1)
    lag = random.Random(1000 + rank)
    for step, ops in enumerate(batches):
        st = wr.getstate()
        _write_pages(a, rank, step, wr)
        wr.setstate(st)
        _write_pages(b, rank, step, wr)
        if lag.random() < 0.3:  # members at different speeds (no collectives between them here)
            time.sleep(lag.random() * 0.01)
        if ops is None:  # NeuronOps.reset on every member (pools zeroed, host tier forgotten)
            a.reset()
            b.reset()
            continue
        a.run_ops(ops)
        b.run_ops(ops)
        for i in a.pools:
            for x, y in zip(a.pools[i], b.pools[i]):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (rank, step, i)
    stats = dict(a.hkv.stats)
    assert stats["mismatches"] == 0, stats
    torch.save(stats, f"{res_path}.r{rank}")
    a.hkv.close()


def _run_ranks(target, args_of, n: int):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=target, args=args_of(r)) for r in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=300)
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    return [p.pid for p in ps]


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("mode,slots", [("1", 64), ("verify", 64), ("1", 5)], ids=["big", "verify", "full"])
def test_pairs_share_one_slab(tmp_path, fp8, mode, slots):
    """2 pairs (4 ranks): pools after every batch bitwise equal the private per-rank host tier; the partners copied
    nothing D2H for shared pages; no /dev/shm segment left."""
    store, res = str(tmp_path / "store"), str(tmp_path / "res")
    pids = _run_ranks(_pair_rank, lambda r: (r, fp8, mode, slots, store, res, 7), 4)
    st = [torch.load(f"{res}.r{r}") for r in range(4)]
    for u0, u1 in ((st[0], st[1]), (st[2], st[3])):
        assert u0["shared_spills"] == u1["shared_spills"] > 0
        assert u0["d2h_spills"] == u0["shared_spills"] and u0["skipped_d2h"] == 0
        assert u1["d2h_spills"] == 0 and u1["skipped_d2h"] == u1["shared_spills"]
        assert u1["shared_fills"] == u0["shared_fills"] > 0
        if mode == "verify":
            assert u1["verified"] == u1["skipped_d2h"] and u1["mismatches"] == 0
        if slots == 5:
            assert u0["full"] == u1["full"] > 0  # overflow went private on both members alike
    assert _shm_names(pids) == []


def _hold(role: str, store_path: str, ready: str) -> None:
    import torch.distributed as dist

    from merlin.serving.ergo.neuron.engine.host_slab import SaveOnceHost
    store = dist.FileStore(store_path, -1)
    specs = {"g": [[((PAGE, KVH, D), torch.bfloat16)]]}
    h = SaveOnceHost(specs, {"g": 4}, 0 if role == "owner" else 1, 2, "k", store, rank=0)
    h.begin()
    h.end()
    open(f"{ready}.{role}", "w").close()
    while True:
        h._attach_check()
        time.sleep(0.01)


def _wait_for(path: str, t: float = 60.0) -> None:
    t0 = time.time()
    while not os.path.exists(path):
        assert time.time() - t0 < t, path
        time.sleep(0.02)


def test_killed_pair_leaks_no_segment(tmp_path):
    """SIGKILL after the partner attached: the name was already unlinked, nothing outlives the processes."""
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    store, ready = str(tmp_path / "store"), str(tmp_path / "ready")
    ps = [ctx.Process(target=_hold, args=(role, store, ready)) for role in ("owner", "partner")]
    for p in ps:
        p.start()
    for role in ("owner", "partner"):
        _wait_for(f"{ready}.{role}")
    t0 = time.time()
    while _shm_names([ps[0].pid]) and time.time() - t0 < 30:  # the owner unlinks once the partner attached
        time.sleep(0.02)
    for p in ps:
        os.kill(p.pid, signal.SIGKILL)
        p.join()
    assert _shm_names([p.pid for p in ps]) == []


def test_owner_dead_before_attach_is_swept(tmp_path):
    """The only leak window (owner killed before any partner attached) is closed by the next owner's stale sweep."""
    import torch.multiprocessing as mp

    from merlin.serving.ergo.neuron.engine.host_slab import sweep_stale
    ctx = mp.get_context("spawn")
    store, ready = str(tmp_path / "store"), str(tmp_path / "ready")
    p = ctx.Process(target=_hold, args=("owner", store, ready))
    p.start()
    _wait_for(f"{ready}.owner")
    assert len(_shm_names([p.pid])) == 1
    os.kill(p.pid, signal.SIGKILL)
    p.join()
    assert len(_shm_names([p.pid])) == 1  # leaked by the crash ...
    sweep_stale(min_age_s=0)
    assert _shm_names([p.pid]) == []  # ... until a sweep


def test_default_path_untouched(monkeypatch):
    """Without ERGO_HOST_SAVE_ONCE (or with kv_dup == 1) run_ops keeps the private dict and creates no slab."""
    o = _fake_ops(0, True, "0", None)
    o.run_ops([("spill", "l", 1, 0), ("spill", "g", 0, 1), ("fill", "l", 0, 2), ("hfree", 0)])
    assert o.hkv is None and set(o.host) == {1}
    o2 = _fake_ops(0, True, "1", None)
    o2.kv_dup = 1
    o2.run_ops([("spill", "l", 1, 0)])
    assert o2.hkv is None and set(o2.host) == {0}


# ------------------------------------------------------------------------------------------ the engine, end to end
def _so_rank(rank, tp, dp, port, out_path, block=1, cp=False, *a):
    """test_neuron_ops_dp_cpu._rank under ERGO_HOST_SAVE_ONCE (inherited env) + this rank's slab stats."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as N
    from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as T
    made, init = [], N.NeuronOps.__init__

    def keep(self, *a_, **k_):
        init(self, *a_, **k_)
        made.append(self)

    N.NeuronOps.__init__ = keep
    T._rank(rank, tp, dp, port, out_path, block, cp, *a)
    h = made[0].hkv
    torch.save(dict(h.stats) if h is not None else None, f"{out_path}.hkv.r{rank}")


@pytest.mark.parametrize("cp", ["kvsg8", "kvsg"])
def test_engine_save_once_matches_refops(tmp_path, monkeypatch, cp):
    """TP16 x DP2 with the gated KV split (FP8 / BF16 global KV), host tier spilling and filling: the save-once
    engine (verify mode: every partner also compares its own copy of each shared page with the owner's slab bytes)
    gives RefOps' tokens; the pair copies were bitwise identical; the partners copied no shared page D2H."""
    from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as T
    monkeypatch.setenv("ERGO_HOST_SAVE_ONCE", "verify")
    monkeypatch.setenv("ERGO_CPU_SYNC_COLL", "1")
    monkeypatch.setattr(T, "_rank", _so_rank)
    from merlin.serving.ergo.neuron.engine.host_slab import PREFIX, SHM_DIR
    before = {n for n in os.listdir(SHM_DIR) if n.startswith(PREFIX)}
    T.test_dp_groups_match_refops(tmp_path, 16, 2, 1, cp)
    assert {n for n in os.listdir(SHM_DIR) if n.startswith(PREFIX)} <= before  # no segment left by the ranks
    st = [torch.load(str(tmp_path / f"rec.pkl.hkv.r{r}")) for r in range(32)]
    assert all(s is not None for s in st)
    owners, partners = st[0::2], st[1::2]
    assert sum(s["d2h_spills"] for s in owners) > 0 and sum(s["shared_fills"] for s in partners) > 0
    assert all(s["d2h_spills"] == 0 and s["verified"] == s["skipped_d2h"] for s in partners)
    assert sum(s["mismatches"] for s in partners) == 0
    assert all(o["shared_spills"] == p["shared_spills"] for o, p in zip(owners, partners))
