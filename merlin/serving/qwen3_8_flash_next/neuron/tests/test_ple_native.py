"""Plan 141 on CPU: the native decode PLE embed and the own-group-first read-back.

- ple_native.NativeEmbed (native/ple_embed.cpp through ctypes.CDLL) is bitwise HostNgramTable._embed(tokens[:, None],
  ctx) on >= 10^4 seeded decode batches (random sizes 1-96 rows, EOS in the contexts and as tokens, trailing pad rows,
  all-pad batches, duplicated live rows) over in-memory and np.memmap shards, and on hashes whose int64 products wrap
  and whose XOR is negative (numpy's wrap-around and np.mod's floor semantics); an out-of-range row id raises
  IndexError like _gather; the start-up self-test passes and catches a corrupted decode table.
- Engine._chain_launch with FLASHNEXT_DECODE_PLE_NATIVE=1 hands Region 1 the same `ple_emb` bytes (and the same input
  digests) as the HostPlane worker, without a worker job, with and without the bench timers (Engine.dec_tm).
- Engine._chain_complete with own-first (ple_native.set_own_first; the lookahead read-back only) hands out every
  group's emitted ids at once and leaves every request and the counters exactly as the in-order commit once
  commit_rest ran; before that only the other groups' seq_len moved. The synchronous step never defers.
- Stage 2 (served): the own-first start-up self-test passes on every bucket and catches a wrong deferred commit;
  commit_rest checks the handed-out ids; pd_decode_lookahead.finish_step runs a pending rest first; the native
  embed's const rows and the served chain's rows (chain_self_test, serve_native) match the Python path byte for
  byte and a wrong row raises; FLASHNEXT_DECODE_OWN_FIRST parses.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as DLA  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc, Request  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops  # noqa: E402

if _STUB:  # dropped again: other test modules probe for the real one (importlib.util.find_spec)
    del sys.modules["libtorch_neuronx_lite"]

EOS = 248044
N_BATCHES = 10_000


@pytest.fixture(scope="module", autouse=True)
def native_dir(tmp_path_factory):
    """The library builds into a test directory (FLASHNEXT_NATIVE_DIR), once per process."""
    d = tmp_path_factory.mktemp("ple_native")
    old = os.environ.get(PN.NATIVE_DIR_ENV)
    os.environ[PN.NATIVE_DIR_ENV] = str(d)
    yield d
    if old is None:
        os.environ.pop(PN.NATIVE_DIR_ENV, None)
    else:
        os.environ[PN.NATIVE_DIR_ENV] = old


def fake_table(seed=0, shards=6, rows=3000, dim=160, scale=0.0123, mult_hi=1 << 44, memmap_dir=None, last=None):
    """A HostNgramTable over random E4M3 shards (test_ple_shared.fake_table; optionally np.memmap files and a shorter
    last shard, as the checkpoint's)."""
    g = np.random.default_rng(seed)
    t = HostNgramTable.__new__(HostNgramTable)
    t.cfg = SimpleNamespace(eos_token_id=EOS, ngram_size=3, heads_per_ngram=8, split_ngram_parts=shards)
    n_rows = [rows] * shards
    if last is not None:
        n_rows[-1] = last
    arrs = [g.integers(0, 256, (n, dim), dtype=np.uint8) for n in n_rows]
    if memmap_dir is not None:
        mm = []
        for i, a in enumerate(arrs):
            p = memmap_dir / f"shard_{seed}_{i}.bin"
            p.write_bytes(a.tobytes())
            mm.append(np.memmap(p, dtype=np.uint8, mode="r", shape=a.shape))
        arrs = mm
    t.shards = arrs
    t.shard_rows, t.dim, t.num_rows = rows, dim, sum(n_rows)
    t.scale = scale
    t.lut = fp8_ops.decode_lut(scale)
    t.multipliers = g.integers(1, mult_hi, 3, dtype=np.int64)
    sizes = g.integers(t.num_rows // 32, t.num_rows // 16, 16, dtype=np.int64)
    t.sizes = sizes
    t.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    assert int(t.offsets[-1] + t.sizes[-1]) <= t.num_rows
    return t


def rand_batch(g, hi=1 << 18):
    """One decode batch (tokens [n], ctx [n, 2]) like _chain_launch's: B x L rows, live then padded."""
    n = int(g.choice([1, 2, 3, 7, 16, 24, 32, 48, 64, 64, 96, 96]))
    t = g.integers(0, hi, n)
    c = g.integers(0, hi, (n, 2))
    m = g.random((n, 2)) < 0.08
    c[m] = EOS
    t[g.random(n) < 0.03] = EOS
    u = g.random()
    if u < 0.25 and n > 2:  # trailing pad rows (pad token, EOS context: _ple_build_ctx_arr's fill)
        p = int(g.integers(1, n))
        t[p:], c[p:] = int(g.choice([0, 7])), EOS
    elif u < 0.30:  # an idle group: every row the pad row
        t[:], c[:] = 0, EOS
    elif u < 0.40 and n > 3:  # identical trailing live rows (_embed's pad-row shortcut on live rows)
        t[-2:], c[-2:] = t[-3], c[-3]
    return t, c


def check(ne, tbl, t, c, i=None):
    got = ne.embed(t, c)
    want = tbl._embed(np.asarray(t, np.int64).reshape(-1, 1), np.asarray(c, np.int64))
    gi, wi = got.view(torch.int16), want.view(torch.int16)
    assert gi.shape == wi.shape and torch.equal(gi, wi), (i, (gi != wi).any(-1).nonzero().reshape(-1)[:4].tolist())


def test_native_bitwise_10k_seeded_batches():
    tbl = fake_table(seed=1)
    ne = PN.NativeEmbed(tbl)
    assert ne.self_test_report["batches"] >= 9
    g = np.random.default_rng(141)
    rows = 0
    for i in range(N_BATCHES):
        t, c = rand_batch(g)
        check(ne, tbl, t, c, i)
        rows += len(t)
    assert rows > 300_000


def test_native_bitwise_reference_embed_and_memmap_shards(tmp_path):
    tbl = fake_table(seed=2, shards=5, rows=2048, memmap_dir=tmp_path, last=1500)
    ne = PN.NativeEmbed(tbl)
    g = np.random.default_rng(7)
    for i in range(300):
        t, c = rand_batch(g)
        check(ne, tbl, t, c, i)
        ref = tbl.reference_embed(np.asarray(t, np.int64).reshape(-1, 1), np.asarray(c, np.int64))
        assert torch.equal(ne.embed(t, c).view(torch.int16), ref.view(torch.int16)), i


def test_native_int64_wraparound_and_negative_hashes():
    """Products past 2^63 wrap, XORs come out negative, np.mod floors them into [0, size): numpy's semantics."""
    tbl = fake_table(seed=3, mult_hi=1 << 62)
    ne = PN.NativeEmbed(tbl)
    g = np.random.default_rng(11)
    for i in range(500):
        t, c = rand_batch(g)
        if i % 2:
            t = -t - 1  # negative tokens: negative products before the XOR
        check(ne, tbl, t, c, i)


def test_native_out_of_range_raises_like_gather():
    tbl = fake_table(seed=4)
    ne = PN.NativeEmbed(tbl)
    tbl.offsets = tbl.offsets + tbl.num_rows  # every id past the table
    ne._offsets = tbl.offsets.astype(np.int64)
    t, c = np.arange(8), np.full((8, 2), 5)
    with pytest.raises(IndexError, match="out of range"):
        tbl._embed(t.reshape(-1, 1), c)
    with pytest.raises(IndexError, match="out of range"):
        ne.embed(t, c)


def test_native_self_test_catches_a_wrong_decode_table():
    tbl = fake_table(seed=5)
    ne = PN.NativeEmbed(tbl)
    bad = ne._lut.copy()
    bad[17] ^= 1
    ne._lut = bad
    with pytest.raises(PN.PleNativeError, match="differ"):
        ne.self_test()


def test_native_build_is_cached_and_abi_checked():
    r1 = PN.build()
    r2 = PN.build()
    assert r1["path"] == r2["path"] and not r2["built"]
    lib = PN._bind(r1["path"])
    assert lib.ple_abi_version() == PN.ABI_VERSION


def test_native_empty_and_bad_shapes():
    tbl = fake_table(seed=6)
    ne = PN.NativeEmbed(tbl, self_test=False)
    assert ne.embed(np.zeros(0, np.int64), np.zeros((0, 2), np.int64)).shape == (0, 2560)
    with pytest.raises(ValueError):
        ne.embed(np.zeros(4, np.int64), np.zeros((3, 2), np.int64))


def test_native_mode_env_and_setter():
    assert PN.mode({}) == "off" and PN.mode({PN.NATIVE_ENV: "0"}) == "off" and not PN.enabled({})
    assert PN.mode({PN.NATIVE_ENV: "1"}) == "inline" and PN.mode({PN.NATIVE_ENV: "inline"}) == "inline"
    for bad in ("2", "bg"):  # "bg" (the native call as the HostPlane worker's job) was not served and is not kept
        with pytest.raises(ValueError):
            PN.mode({PN.NATIVE_ENV: bad})
    eng = SimpleNamespace(ple_host=fake_table(seed=9))
    PN.set_native(eng, True)
    assert eng._ple_native_on and isinstance(eng._ple_native, PN.NativeEmbed)
    first = eng._ple_native
    PN.set_native(eng, "inline")
    assert eng._ple_native_on and eng._ple_native is first
    PN.set_native(eng, False)
    assert not eng._ple_native_on
    with pytest.raises(ValueError):
        PN.set_native(eng, "bg")


# --------------------------------------------------------------------------------------------- the engine paths
def _chain_engine(tbl, regs):
    eng = Engine.__new__(Engine)
    eng.rank = 0
    eng.own = 0
    eng.n_groups = 1
    eng.dev = torch.device("cpu")
    eng.static_env = {}
    eng._static_keys = frozenset()
    eng._hold = []
    eng.timing = None
    eng.progress = None
    eng.launches = 0
    eng.sync_every = 1000
    eng.prefill_sync_every = 1
    eng.prefill_wait_lag = 0
    eng.log = lambda *a: None
    eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
    eng.ecfg = SimpleNamespace(mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=True,
                               decode_chain="block12_fast0", impls={"gdn_decode": "g1"},
                               granularity_for=lambda ph: "block12_fast0")
    eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=EOS, ple_layer_ids=(1,), ple_conv_state_len=9)
    eng.ple_host = tbl
    eng._region_cache = {("block12_fast0", (prog.CHAIN_PHASE, 4)): regs}
    eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 4)): [(), (), ()]}
    eng.regions = lambda key, g, extra=(): regs
    eng._held_internal = lambda key, g, hold: ()
    eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
    eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))
    return eng


@pytest.mark.parametrize("timed,mode", [(False, "1"), (True, "1"), (True, "inline")])
def test_chain_launch_native_ple_matches_worker(monkeypatch, timed, mode):
    tbl = fake_table(seed=8)
    main_tid = threading.get_ident()

    def run_once(native: bool):
        monkeypatch.setenv(PN.NATIVE_ENV, mode if native else "0")
        seen = {}
        orig = tbl._embed

        def spy(tokens, ctx, tm=None, out=None):
            seen.setdefault("tids", []).append(threading.get_ident())
            return orig(tokens, ctx, tm, out=out)

        tbl._embed = spy

        def r0_fn(ids, g1_slots, g1_cwr, g1_crd, g1_sel, moe_live):
            return (ids.float() + g1_slots.float().sum() + g1_cwr.float().sum() + g1_crd.float().sum()
                    + g1_sel.sum() + moe_live.sum(),)

        def r1_fn(h0, slots, out_slots, ple_rows, ple_emb):
            seen["ple_emb"] = ple_emb.clone()
            return (h0 + slots.float().sum() + out_slots.float().sum() + ple_rows.float().sum()
                    + ple_emb.view(torch.int16).float().sum(-1),)  # random E4M3 bytes decode to NaNs: their bits

        def r2_fn(h1, positions, block_tables, drafts, ndrafts, acc_force, chain_ml):
            return (h1 + positions.float() + block_tables.float().sum() + drafts.float().sum()
                    + ndrafts.float().sum() + acc_force.float().sum() + chain_ml.sum(),)

        regs = [
            prog.Region(name="R0", stages=[], inputs=("ids", "g1_slots", "g1_cwr", "g1_crd", "g1_sel", "moe_live"),
                        outputs=("h0",), fn=r0_fn, kinds=("embed",), sig=("s0",)),
            prog.Region(name="R1", stages=[], inputs=("h0", "slots", "out_slots", "ple_rows", "ple_emb"),
                        outputs=("h1",), fn=r1_fn, kinds=("ple",), sig=("s1",)),
            prog.Region(name="R2", stages=[],
                        inputs=("h1", "positions", "block_tables", "drafts", "ndrafts", "acc_force", "chain.moe_live"),
                        outputs=("chain.out",), fn=r2_fn, kinds=("head",), sig=("s2",)),
        ]
        eng = _chain_engine(tbl, regs)
        if timed:
            eng.dec_tm = {}
        reqs = [Request(rid=i + 1, slot=2 + i, seq_len=10 + i, blocks=[1, 2], slots=[2 + i], next_tok=17 + i,
                        drafts=[18, EOS, 20], ngram_ctx=[5 + i, EOS if i == 1 else 6], g1_acc=2) for i in range(3)]
        batches = [reqs]
        rows = [(r, [r.next_tok] + r.drafts) for r in reqs]
        try:
            with DLA.input_digests(eng) as dg:
                static = eng._decode_static(reqs, 4, 4, 16384) | eng._chain_masks(batches, 4, 4)
                h = eng._chain_launch(batches, rows, B=4, C=16384, samp=None, accept=None, static=static)
            return h["env"]["chain.out"], dg.steps[0], seen, getattr(eng, "dec_tm", None)
        finally:
            tbl._embed = orig
            if "_ple_plane" in eng.__dict__:
                eng._ple_plane.close()

    out_w, dig_w, seen_w, tm_w = run_once(False)
    out_n, dig_n, seen_n, tm_n = run_once(True)
    assert torch.equal(seen_w["ple_emb"].view(torch.int16), seen_n["ple_emb"].view(torch.int16))
    assert torch.equal(out_w, out_n) and dig_w == dig_n
    assert seen_w["tids"] and seen_w["tids"][0] != main_tid  # the worker embedded
    # the native arms: only the start-up self-test touches _embed, on this thread
    assert all(t == main_tid for t in seen_n.get("tids", []))
    if timed:
        assert tm_w["ple_wait1"] >= tm_w["ple_wait0"] and tm_w["ple_job1"] >= tm_w["ple_job0"] >= tm_w["ple_submit"]
        assert tm_n["ple_native1"] >= tm_n["ple_native0"] and tm_n["ple_h2d1"] >= tm_n["ple_native1"]
        assert "ple_job0" not in tm_n


class _FastAlloc:
    advance = Alloc.advance  # _chain_complete's fast commit (no allocator call); Alloc.advance when called
    cfg = SimpleNamespace(ngram_size=3)


def _commit_engine(G=4, tp=2, k=3):
    eng = Engine.__new__(Engine)
    eng.own = 1
    eng.world = G * tp
    eng.ecfg = SimpleNamespace(mtp_k=k, tp=tp)
    eng.cfg = SimpleNamespace(ngram_size=3)
    eng.state = SimpleNamespace(allocs=[_FastAlloc() for _ in range(G)])
    eng.stats = dict(drafted=0, accepted=0, verify_rows=0)
    return eng


def _commit_case(seed, G=4, B=8, k=3, tp=2, cross=False):
    """Requests per group and the chain.out rows a device step would return for them (acceptance by the host rule)."""
    g_ = np.random.default_rng(seed)
    L = k + 1
    batches = []
    res = np.zeros((G * tp, B * L + (k + 1) * B), np.int64)
    for g in range(G):
        n = int(g_.integers(0, B + 1)) if g != 1 else B
        reqs = []
        for b in range(n):
            r = Request(rid=100 * g + b, slot=3, seq_len=int(g_.integers(10, 500)), blocks=[1, 2],
                        slots=[3, 4, 5, 6] if b % 2 else [3], tokens=list(g_.integers(0, 9000, 5)),
                        drafts=list(g_.integers(0, 9000, k)), ngram_ctx=list(g_.integers(0, 9000, 2)),
                        group=g, next_tok=int(g_.integers(0, 9000)), g1_acc=1)
            a = int(g_.integers(0, k + 1))
            row = res[g * tp]
            y = list(g_.integers(0, 9000, L))
            for j in range(a):
                y[j] = r.drafts[j]
            if a < k:
                y[a] = r.drafts[a] + 1
            row[b * L:(b + 1) * L] = y
            row[B * L + b] = a
            for i in range(k):
                row[B * L + B + i * B + b] = int(g_.integers(0, 9000))
            reqs.append(r)
        batches.append(reqs)
    if cross and batches[2]:
        batches[2][0].group = 3  # a request committed through another group's allocator: no deferral
    return batches, torch.from_numpy(res), B, L


def _snap(batches):
    return [[(r.seq_len, list(r.tokens), list(r.ngram_ctx), r.slot, r.g1_acc, r.next_tok, list(r.drafts),
              r.n_drafted, r.n_accepted) for r in rs] for rs in batches]


@pytest.mark.parametrize("seed", range(40))
def test_own_first_commit_equals_in_order_commit(seed):
    batches, res, B, L = _commit_case(seed)
    h = dict(batches=batches, B=B, C=16384, L=L, accept=None, fwd=None, env=None)
    ref_b = copy.deepcopy(batches)
    ref = _commit_engine()
    ref._finish = lambda env, name, **kw: res
    out_ref = ref._chain_complete(dict(h, batches=ref_b))

    eng = _commit_engine()
    eng._finish = lambda env, name, **kw: res
    PN.set_own_first(eng, True)
    before = _snap(batches)
    out = DLA.complete(eng, h)  # the lookahead read-back
    after = _snap(batches)
    assert out == out_ref  # every group's ids handed out at the read-back
    deferred = [g for g in range(len(batches)) if g != eng.own and batches[g]]
    assert ("_own_first_rest" in eng.__dict__) == bool(deferred)
    for g in deferred:  # not committed yet: only seq_len moved
        for r0, r1, rr in zip(before[g], after[g], ref_b[g]):
            assert r1[0] == rr.seq_len and r1[1:] == r0[1:]
    eng.commit_rest()
    assert out == out_ref and _snap(batches) == _snap(ref_b) and eng.stats == ref.stats
    assert eng.own_first_stats == dict(deferred=int(bool(deferred)), in_order=int(not deferred))
    eng.commit_rest()  # nothing pending: a no-op
    assert out == out_ref


def test_own_first_falls_back_to_in_order_with_a_cross_group_request():
    """A request committed through another group's allocator (or a patched advance) commits every group in order."""
    batches, res, B, L = _commit_case(3)
    eng = _commit_engine()
    assert eng._own_first_ok(batches)
    eng.state.allocs[2].advance = lambda r, toks: None  # a patched allocator: the slow path
    assert not eng._own_first_ok(batches)
    batches, res, B, L = _commit_case(3, cross=True)
    h = dict(batches=batches, B=B, C=16384, L=L, accept=None, fwd=None, env=None)
    ref_b = copy.deepcopy(batches)
    ref = _commit_engine()
    ref._finish = lambda env, name, **kw: res
    out_ref = ref._chain_complete(dict(h, batches=ref_b))
    eng = _commit_engine()
    eng._finish = lambda env, name, **kw: res
    assert not eng._own_first_ok(batches)
    PN.set_own_first(eng, True)
    out = eng._chain_complete(h, own_first=True)
    assert "_own_first_rest" not in eng.__dict__ and None not in out
    assert eng.own_first_stats == dict(deferred=0, in_order=1)
    assert out == out_ref and _snap(batches) == _snap(ref_b) and eng.stats == ref.stats


def test_own_first_acceptance_mismatch_still_raises_at_commit_rest():
    batches, res, B, L = _commit_case(5)
    g = next(x for x in range(4) if x != 1 and batches[x])
    res = res.clone()
    res[g * 2, B * L] = (int(res[g * 2, B * L]) + 1) % 4  # the device's acceptance off the host rule
    eng = _commit_engine()
    eng._finish = lambda env, name, **kw: res
    PN.set_own_first(eng, True)
    eng._chain_complete(dict(batches=batches, B=B, C=16384, L=L, accept=None, fwd=None, env=None), own_first=True)
    with pytest.raises(RuntimeError, match="acceptance"):
        eng.commit_rest()


# ---------------------------------------------------------------------------------------- stage 2: serving
def test_sync_chain_step_never_defers():
    """The synchronous step's read (`_chain_step` -> `_chain_complete(h)`) commits every group, own-first on."""
    batches, res, B, L = _commit_case(7)
    ref_b = copy.deepcopy(batches)
    ref = _commit_engine()
    ref._finish = lambda env, name, **kw: res
    h = dict(batches=batches, B=B, C=16384, L=L, accept=None, fwd=None, env=None)
    out_ref = ref._chain_complete(dict(h, batches=ref_b))
    eng = _commit_engine()
    eng._finish = lambda env, name, **kw: res
    PN.set_own_first(eng, True)
    out = eng._chain_complete(h)
    assert "_own_first_rest" not in eng.__dict__ and out == out_ref and _snap(batches) == _snap(ref_b)
    assert eng.own_first_stats == dict(deferred=0, in_order=0)


def test_commit_rest_checks_the_handed_out_ids():
    batches, res, B, L = _commit_case(11)
    eng = _commit_engine()
    eng._finish = lambda env, name, **kw: res
    PN.set_own_first(eng, True)
    out = DLA.complete(eng, dict(batches=batches, B=B, C=16384, L=L, accept=None, fwd=None, env=None))
    g = next(x for x in range(4) if x != eng.own and batches[x])
    out[g][0][-1] += 1  # a handed-out id changed before its commit
    with pytest.raises(RuntimeError, match="handed out"):
        eng.commit_rest()


def _self_test_engine(G=4, tp=2, k=3, buckets=(8, 16)):
    eng = _commit_engine(G=G, tp=tp, k=k)
    eng.ecfg.decode_buckets = buckets
    eng.cfg.eos_token_id = EOS
    eng.stats["other"] = 5
    return eng


@pytest.mark.parametrize("own", [0, 1, 3])
def test_own_first_self_test_passes_and_restores_the_engine(own):
    eng = _self_test_engine()
    eng.own = own
    rep = PN.own_first_self_test(eng, steps=5)
    assert rep["buckets"] == [8, 16] and rep["steps"] == 2 * 2 * 5 and rep["requests"] > 0
    assert eng.stats == dict(drafted=0, accepted=0, verify_rows=0, other=5)
    assert "_own_first" not in eng.__dict__ and "_own_first_rest" not in eng.__dict__
    assert "own_first_stats" not in eng.__dict__
    rep = PN.enable_own_first(eng)
    assert eng._own_first and eng.own_first_stats == dict(deferred=0, in_order=0)


@pytest.mark.parametrize("own", [0, 7])
def test_own_first_self_test_on_the_served_geometry(own):
    """The served decode pool: 8 DP groups x TP4 (32 ranks), MTP k = 3 (L = 4), n-gram size 3, buckets 12 / 16 / 24
    (the profile's and FLASHNEXT_DECODE_BUCKETS=16,24)."""
    eng = _self_test_engine(G=8, tp=4, k=3, buckets=(12, 16, 24))
    eng.own = own
    rep = PN.own_first_self_test(eng, steps=6)
    assert rep["buckets"] == [12, 16, 24] and rep["groups"] == 8 and rep["steps"] == 3 * 2 * 6


def test_own_first_self_test_catches_a_wrong_deferred_commit(monkeypatch):
    eng = _self_test_engine()
    real = Engine._commit_group

    def bad(self, g, reqs, v, acc_g, B, L, k, is_float, tot, advanced):
        og = real(self, g, reqs, v, acc_g, B, L, k, is_float, tot, advanced)
        if advanced and reqs:
            reqs[-1].g1_acc += 1  # a deferred commit that is not the in-order one
        return og

    monkeypatch.setattr(Engine, "_commit_group", bad)
    with pytest.raises(RuntimeError, match="own-first differs"):
        PN.own_first_self_test(eng, steps=2)
    assert "_own_first_rest" not in eng.__dict__ and eng.stats["other"] == 5


def test_own_first_self_test_catches_ids_of_another_type(monkeypatch):
    """Handed-out ids equal in value but not in type (a float id from a float chain.out) still differ."""
    eng = _self_test_engine()
    real = Engine._chain_commit

    def floats(self, h, res, own_first=False):
        out = real(self, h, res, own_first)
        if "_own_first_rest" in self.__dict__:
            out[:] = [og if g == self.own or og is None else [[float(t) for t in ids] for ids in og]
                      for g, og in enumerate(out)]
        return out

    monkeypatch.setattr(Engine, "_chain_commit", floats)
    with pytest.raises(RuntimeError, match="own-first differs"):
        PN.own_first_self_test(eng, steps=1)


def test_own_first_self_test_refuses_a_patched_allocator():
    eng = _self_test_engine()
    eng.state.allocs[2].advance = lambda r, toks: None
    with pytest.raises(RuntimeError, match="cannot engage"):
        PN.own_first_self_test(eng)


def test_own_first_env():
    assert not PN.own_first_enabled({}) and not PN.own_first_enabled({PN.OWN_FIRST_ENV: "0"})
    assert PN.own_first_enabled({PN.OWN_FIRST_ENV: "1"}) and PN.own_first_enabled({PN.OWN_FIRST_ENV: "on"})
    with pytest.raises(ValueError):
        PN.own_first_enabled({PN.OWN_FIRST_ENV: "2"})


def test_finish_step_runs_a_pending_rest_before_the_tokens_and_finishes():
    """No launch ran the read-back's deferred commits (no live row in the next step): finish_step runs them first."""
    from merlin.serving.qwen3_8_flash_next.service import pd_decode_lookahead as PDLA

    calls = []
    eng = SimpleNamespace(_own_first_rest=("pending",), launches=0)

    def commit_rest():
        calls.append("rest")
        eng.__dict__.pop("_own_first_rest", None)

    eng.commit_rest = commit_rest
    sc = SimpleNamespace(step_no=0, emit=lambda kind, out, t: calls.append(kind), clock=lambda: 0.0, trace=False,
                         _retire=lambda *a, **kw: calls.append("retire"), _finish=lambda s: calls.append("finish"))
    src = PDLA.PDDecodeLookahead.__new__(PDLA.PDDecodeLookahead)
    src.sc, src.eng, src.dead_rids = sc, eng, set()
    src.samples = {"serial_ms": []}
    p = PDLA.Plan(3)
    p.has_dec, p.finished = True, [SimpleNamespace(rid=1)]
    src.finish_step(p, None)
    assert calls == ["rest", "retire", "tokens", "finish"]
    calls.clear()
    src.finish_step(p, None)  # nothing pending: no commit
    assert calls == ["retire", "tokens", "finish"]


def test_native_self_test_checks_const_rows(monkeypatch):
    tbl = fake_table(seed=12)
    rep = PN.NativeEmbed(tbl).self_test_report
    assert rep["rows"] > 0
    real = HostNgramTable._const_row

    def bad(self, v):
        row = real(self, v).clone()
        if v == EOS:
            row.view(torch.int16)[3] ^= 1
        return row

    monkeypatch.setattr(HostNgramTable, "_const_row", bad)
    with pytest.raises(PN.PleNativeError, match="const row of token"):
        PN.NativeEmbed(fake_table(seed=12))


def test_chain_self_test_matches_the_worker_and_catches_a_wrong_row():
    tbl = fake_table(seed=13)
    ne = PN.NativeEmbed(tbl)
    rep = PN.chain_self_test(ne, tbl, (16, 24), 4, pad_token=0)
    assert rep["buckets"] == [16, 24] and rep["sets"] == 10 and rep["rows"] == 4 * (5 * 16 + 5 * 24)
    real = ne.embed

    def bad(ids, ctx):
        out = real(ids, ctx)
        if len(ids) == 24 * 4 and (np.asarray(ids)[-4:] == 0).all():  # B24 with padded rows: one pad row off
            out.view(torch.int16)[-1, 0] ^= 1
        return out

    ne.embed = bad
    with pytest.raises(PN.PleNativeError, match="B=24"):
        PN.chain_self_test(ne, tbl, (16, 24), 4, pad_token=0)


def test_serve_native(monkeypatch):
    tbl = fake_table(seed=14)
    eng = Engine.__new__(Engine)
    eng.ple_host = tbl
    eng.ecfg = SimpleNamespace(decode_buckets=(16, 24), mtp_k=3, pad_token=0)
    logs = []
    monkeypatch.delenv(PN.NATIVE_ENV, raising=False)
    assert PN.serve_native(eng, log=logs.append) is None and "_ple_native" not in eng.__dict__
    monkeypatch.setenv(PN.NATIVE_ENV, "1")
    rep = PN.serve_native(eng, log=logs.append)
    assert rep["mode"] == "inline" and rep["chain"]["sets"] == 10 and rep["self_test"]["rows"] > 0
    assert eng._ple_native_on and isinstance(eng._ple_native, PN.NativeEmbed)
    bare = Engine.__new__(Engine)
    bare.ple_host = None
    assert PN.serve_native(bare, log=logs.append) == dict(mode="inline", table=None)
