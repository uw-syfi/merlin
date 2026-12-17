"""Plan 25: the host work around each device step, made cheaper with bitwise-identical device inputs. CPU checks of
every replacement against the parent revision's code (b07d198, kept here verbatim as the reference):

(a) PLE rows (ple_host.HostNgramTable.embed): np.take decode and constant rows of a padded tail, against the plain
    gather + lut[raw] (`reference_embed`), on a random table and on the FP8 checkpoint's.
(b) Block tables cached per request and context bucket (Engine._bt_entry) through growth, release and reuse; the
    decode / prefill input dicts against the parent's builders.
(c) PrefixCache.reclaimable from the allocator's sole-reference counters against the node scan, and the scheduler's
    split device / host match memo against fresh matches, at every call of AgentX replays with host-tier pressure.
(d) HostKV fill / spill through int64 views and two reused staging buffers against the parent's byte paths.

engine.py imports the device runtime; without libtorch_neuronx_lite (CPU) it is imported under a stand-in module that
is removed again afterwards (with every module that import added), so no other test sees it.
"""

from __future__ import annotations

import importlib
import itertools
import os
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK, Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC
from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler

FP8_DIR = Path("/scratch/models/Qwen3.8-Flash-Next-FP8")
needs_ckpt = pytest.mark.skipif(not (FP8_DIR / "config.json").exists(), reason="FP8 checkpoint not on this host")
EOS = 248044
I64, I32 = torch.int64, torch.int32


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8) if t.dtype != torch.uint8 else t


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


# ---------------------------------------------------------------------------------------------- (a) PLE rows
def fake_table(seed=0, shards=6, rows=3000, dim=160, scale=0.0123):
    """A HostNgramTable over in-memory shards of random E4M3 bytes (NaN bytes included: the decode is a byte map)."""
    g = np.random.default_rng(seed)
    t = HostNgramTable.__new__(HostNgramTable)
    t.cfg = SimpleNamespace(eos_token_id=EOS, ngram_size=3, heads_per_ngram=8, split_ngram_parts=shards)
    t.shards = [g.integers(0, 256, (rows, dim), dtype=np.uint8) for _ in range(shards)]
    t.shard_rows, t.dim, t.num_rows = rows, dim, rows * shards
    t.scale = scale
    t.lut = fp8_ops.decode_lut(scale)
    t.multipliers = g.integers(1, 1 << 44, 3, dtype=np.int64)
    sizes = g.integers(rows * shards // 32, rows * shards // 16, 16, dtype=np.int64)
    t.sizes = sizes
    t.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    assert t.offsets[-1] + t.sizes[-1] <= t.num_rows
    return t


def chunk_cases(g, T, vocab=150_000):
    """(tokens [1, T], ctx [1, 2]) padded chunks of n real tokens: pad 0 and EOS tails, EOS inside, all-pad."""
    out = []
    for n in sorted(n for n in {0, 1, 2, 3, T // 2, T - 3, T - 2, T - 1, T, int(g.integers(1, T + 1))} if 0 <= n <= T):
        for tail in (0, EOS):
            real = g.integers(0, vocab, n)
            if n > 4:
                real[int(g.integers(0, n))] = EOS
            if n > 1:
                real[-1] = tail if g.random() < 0.3 else real[-1]  # a real token equal to the pad value
            toks = np.concatenate([real, np.full(T - n, tail)]).reshape(1, T)
            ctx = g.integers(0, vocab, (1, 2)) if g.random() < 0.7 else np.full((1, 2), EOS)
            out.append((toks, ctx))
    return out


def test_decode_lut_take_is_the_fancy_index_for_every_byte():
    raw = np.arange(256, dtype=np.uint8).repeat(3).reshape(-1, 12)
    for scale in (1.0, 0.0123, 3.5e-3, 448.0, 1e-6):
        t = SimpleNamespace(lut=fp8_ops.decode_lut(scale))
        out = np.empty(raw.shape, np.int16)
        HostNgramTable._decode_into(t, raw, out)
        assert np.array_equal(out, t.lut[raw].view(np.int16)), scale


@pytest.mark.parametrize("T", [1, 2, 3, 16, 512, 1024])
def test_embed_is_bitwise_the_reference_on_padded_chunks(T):
    t, g = fake_table(T), np.random.default_rng(T)
    for toks, ctx in chunk_cases(g, T):
        got, want = t.embed(toks, ctx), t.reference_embed(toks, ctx)
        assert same(got, want), (T, toks[0, -4:], ctx)


def test_embed_is_bitwise_the_reference_on_decode_batches():
    t, g = fake_table(7), np.random.default_rng(7)
    for B in (1, 4, 16, 64):
        toks = g.integers(0, 150_000, (B, 1))
        toks[g.random(B) < 0.3] = 0  # padded rows
        ctx = g.integers(0, 150_000, (B, 2))
        ctx[g.random(B) < 0.3] = EOS
        assert same(t.embed(toks, ctx), t.reference_embed(toks, ctx))
    toks, ctx = g.integers(0, 150_000, (3, 9)), g.integers(0, 150_000, (3, 2))
    toks[:, 5:] = 0  # multi-row batches compute every row (no constant tail)
    assert same(t.embed(toks, ctx), t.reference_embed(toks, ctx))


def test_constant_rows_are_cached_per_value_and_self_check_passes():
    t = fake_table(3)
    toks = np.concatenate([np.arange(1, 11), np.zeros(30, np.int64)]).reshape(1, -1)
    t.embed(toks, np.full((1, 2), EOS))
    assert set(t._const) == {0}
    t.self_check()
    assert set(t._const) == {0, EOS}
    row = t._const[0]
    assert same(row, t.reference_embed(np.zeros((1, 1), np.int64), np.zeros((1, 2), np.int64))[0])


def test_self_check_raises_on_a_wrong_decode():
    t = fake_table(4)
    t._decode_into = lambda raw, out: np.take(t.lut.view(np.int16) ^ 1, raw, out=out, mode="clip")
    with pytest.raises(RuntimeError, match="self-check failed"):
        t.self_check()


@needs_ckpt
def test_embed_on_the_checkpoint_table():
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

    cfg = TextConfig.from_model_dir(FP8_DIR)
    t = HostNgramTable(FP8_DIR, cfg, cfg.ple_layer_ids[0])  # runs self_check
    g = np.random.default_rng(11)
    for T in (512, 1024):
        for toks, ctx in chunk_cases(g, T):
            assert same(t.embed(toks, ctx), t.reference_embed(toks, ctx)), (T, toks[0, -3:])
    toks, ctx = g.integers(0, 150_000, (16, 1)), g.integers(0, 150_000, (16, 2))
    assert same(t.embed(toks, ctx), t.reference_embed(toks, ctx))


# ---------------------------------------------------------------------------------------------- engine helpers
@pytest.fixture(scope="module")
def E():
    """The engine module; under a stand-in libtorch_neuronx_lite on CPU (sys.modules restored afterwards)."""
    name = "merlin.serving.qwen3_8_flash_next.neuron.engine.engine"
    if name in sys.modules:
        return sys.modules[name]
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != "libtorch_neuronx_lite":
            raise
    before = set(sys.modules)
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")
    try:
        mod = importlib.import_module(name)
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)
    return mod


def fake_engine(E, shards=4, shard=1, num_blocks=2049, ple=None, sample_k=64):
    """An Engine with only the host state its input helpers read (no device, no weights)."""
    eng = E.Engine.__new__(E.Engine)
    ecfg = SimpleNamespace(kv_shards=shards, num_slots=40, snapshot_bank=0, num_blocks=num_blocks,
                           slots_per_request=1, pad_token=0, sample_k=sample_k, mtp_k=0)
    eng.ecfg, eng.cfg = ecfg, SimpleNamespace(eos_token_id=EOS, ngram_size=3)
    eng.kv_shards, eng.kv_shard, eng.own, eng.n_groups = shards, shard, 0, 1
    al = Alloc(ecfg, eng.cfg, 0)
    eng.state = SimpleNamespace(allocs=[al], release=al.release)
    eng.dev, eng._hold, eng.ple_host = torch.device("cpu"), [], ple
    return eng


# the parent revision's (b07d198) input builders, verbatim but for `self` -> `eng`
def ref_block_table(eng, r, C):
    if r is None:
        return [qsa_ops.NULL_BLOCK] * (C // (qsa_ops.BLOCK_SIZE * eng.kv_shards))
    return eng.state.allocs[r.group].block_table(r, C, eng.kv_shard)


def ref_ple_inputs(eng, tokens, ctxs):
    if eng.ple_host is not None:
        return {"ple_emb": eng.ple_host.reference_embed(np.asarray(tokens, np.int64), np.asarray(ctxs, np.int64))}
    return {"ngram_ctx": torch.tensor(ctxs, dtype=I32)}


def ref_prefill_inputs(eng, item, T, C, samp=None):
    cfg = eng.cfg
    if item is None:
        r, chunk, start = None, [], 0
        slot, bt, ctx = 0, ref_block_table(eng, None, C), [cfg.eos_token_id] * 2
    else:
        r, chunk = item[0], item[1]
        start = r.seq_len
        slot, bt, ctx = r.slot, ref_block_table(eng, r, C), r.ngram_ctx
    n = len(chunk)
    toks = list(chunk)
    inp = {
        "positions": torch.arange(start, start + T, dtype=I64),
        "seq_end": torch.tensor([start + n], dtype=I64),
        "block_table": torch.tensor(bt, dtype=I32),
        "last_row": torch.tensor([max(n - 1, 0)], dtype=I64),
    }
    padded = toks + [eng.ecfg.pad_token] * (T - len(toks))
    inp.update(ids=torch.tensor(padded, dtype=I32), n_valid=torch.tensor([n], dtype=I64),
               slot=torch.tensor([slot], dtype=I64))
    inp.update(ref_ple_inputs(eng, [padded], [ctx]))
    if eng.ecfg.sample_k:
        inp["samp"] = torch.tensor([list(samp or (0.0, 0.0, 0.0, 0.0))], dtype=torch.float32)
    return inp


def ref_decode_inputs(eng, rows, B, L, C, samp=None):
    cfg = eng.cfg
    k = cfg.ngram_size - 1
    eos = cfg.eos_token_id
    ids, pos, bts, ctxs, slots, outs = [], [], [], [], [], []
    for r, toks in rows:
        bt = ref_block_table(eng, r, C)
        slots.append(r.slot)
        outs.append(list(r.slots[:L]) if L > 1 else [r.slot])
        for j, t in enumerate(toks):
            ids.append(t)
            pos.append(r.seq_len + j)
            bts.append(bt)
            ctxs.append((r.ngram_ctx + list(toks[:j]))[-k:])
    for _ in range(B - len(rows)):
        slots.append(0)
        outs.append([0] * L)
        for _ in range(L):
            ids.append(eng.ecfg.pad_token)
            pos.append(0)
            bts.append(ref_block_table(eng, None, C))
            ctxs.append([eos] * k)
    inp = {
        "ids": torch.tensor(ids, dtype=I32),
        "positions": torch.tensor(pos, dtype=I64),
        "slots": torch.tensor(slots, dtype=I64),
        "out_slots": torch.tensor(outs, dtype=I64).reshape(B, L),
        "block_tables": torch.tensor(bts, dtype=I32),
    }
    inp.update(ref_ple_inputs(eng, [[t] for t in ids], ctxs))
    if eng.ecfg.sample_k:
        sm = [list(x) if x is not None else [0.0] * 4 for x in (samp or [])]
        sm = [x for x in sm for _ in range(L)][: B * L]
        sm += [[0.0] * 4] * (B * L - len(sm))
        inp["samp"] = torch.tensor(sm, dtype=torch.float32)
    return inp


def assert_same_inputs(eng, got: dict, want: dict):
    assert list(got) == list(want)
    for k in want:
        assert same(got[k], want[k]), k


def test_block_tables_are_cached_and_follow_growth_and_release(E):
    eng = fake_engine(E)
    al = eng.state.allocs[0]
    g = random.Random(0)
    live = []
    for step in range(300):
        op = g.random()
        if op < 0.3 or not live:
            r = al.new_request()
            al.ensure_blocks(r, g.randint(1, 3000))
            live.append(r)
        elif op < 0.7:
            r = g.choice(live)
            al.ensure_blocks(r, len(r.blocks) * BLOCK + g.randint(0, 400))
        else:
            r = live.pop(g.randrange(len(live)))
            eng.release(r)
            assert "_bt_cache" not in r.__dict__
        for r in live + [None]:
            for C in (4096, 16384, 65536):
                want = ref_block_table(eng, r, C)
                assert eng._block_table(r, C) == want
                assert same(eng._block_table_t(r, C), torch.tensor(want, dtype=I32))
    # a request whose block list object was replaced (same length, other blocks) is not served a stale table
    r = al.new_request()
    al.ensure_blocks(r, 64 * BLOCK)
    t0 = eng._block_table(r, 16384)
    r.blocks = r.blocks[4:8] + r.blocks[:4] + r.blocks[8:]  # same shards per position, other blocks
    assert eng._block_table(r, 16384) == ref_block_table(eng, r, 16384) != t0


def test_decode_inputs_are_bitwise_the_parents(E):
    eng = fake_engine(E, ple=fake_table(5), num_blocks=8193)
    al = eng.state.allocs[0]
    g = random.Random(1)
    reqs = []
    for i in range(16):
        r = al.new_request()
        al.ensure_blocks(r, g.randint(100, 60_000))
        r.seq_len = len(r.blocks) * BLOCK - g.randint(1, 31)
        r.ngram_ctx = [g.randint(0, 150_000), g.choice([EOS, g.randint(0, 150_000)])]
        reqs.append(r)
    for B, n, C in ((16, 16, 65536), (16, 11, 65536), (4, 3, 65536), (16, 16, 131072)):
        rows = [(r, [g.randint(0, 150_000)]) for r in reqs[:n]]
        samp = [(1.0, 20, 0.95, g.random()) for _ in rows]
        for _ in range(2):  # the second call is served from the caches
            assert_same_inputs(eng, eng._decode_inputs(rows, B, 1, C, samp=samp),
                               ref_decode_inputs(eng, rows, B, 1, C, samp=samp))


def test_prefill_inputs_are_bitwise_the_parents(E):
    eng = fake_engine(E, ple=fake_table(6))
    al = eng.state.allocs[0]
    r = al.new_request()
    al.ensure_blocks(r, 70_000)
    r.seq_len, r.ngram_ctx = 63_488, [17, EOS]
    g = np.random.default_rng(2)
    for T, n in ((1024, 1024), (1024, 864), (1024, 35), (512, 1)):
        chunk = g.integers(0, 150_000, n).tolist()
        got = eng._prefill_inputs((r, chunk), T, 65536, samp=(1.0, 20, 0.95, 0.5))
        assert_same_inputs(eng, got, ref_prefill_inputs(eng, (r, chunk), T, 65536, samp=(1.0, 20, 0.95, 0.5)))
    assert_same_inputs(eng, eng._prefill_inputs(None, 512, 16384), ref_prefill_inputs(eng, None, 512, 16384))


# ---------------------------------------------------------------------------------------------- (c) admission
def trie_truth(tr: PC.PrefixCache):
    """(blocks on trie nodes, trie-only blocks per shard) by a scan."""
    al, held, sole = tr.alloc, set(), [0] * tr.alloc.shards
    for n in tr._nodes():
        held.add(n.block)
        if al.refcount(n.block) == 1:
            sole[n.block % al.shards] += 1
    return held, sole


def checked_replay(monkeypatch, run):
    """Run a scheduler replay with every reclaimable() call checked against the node scan and every _lookup
    against fresh device / host matches; after every step the allocator counters equal a scan."""
    calls = dict(reclaimable=0, pinned=0, lookups=0)
    orig_recl, orig_lookup, orig_step = PC.PrefixCache.reclaimable, AgentXScheduler._lookup, AgentXScheduler.step

    def recl(self, pinned=()):
        got = orig_recl(self, pinned)
        assert got == self.reclaimable_scan(pinned), (got, pinned)
        calls["reclaimable"] += 1
        calls["pinned"] += bool(pinned)
        return got

    def lookup(self, s, g, device=True, host=True):
        e, h = orig_lookup(self, s, g, device, host)
        tr = self.tries[g]
        if device:
            assert e is tr.match(s.prompt)
        if host:
            assert h is tr.host_match(s.prompt)
        calls["lookups"] += 1
        return e, h

    def step(self, records):
        out = orig_step(self, records)
        for tr in self.tries:
            assert tr._counted
            held, sole = trie_truth(tr)
            assert tr.alloc.trie_held == held and tr.alloc.sole == sole
        return out

    monkeypatch.setattr(PC.PrefixCache, "reclaimable", recl)
    monkeypatch.setattr(AgentXScheduler, "_lookup", lookup)
    monkeypatch.setattr(AgentXScheduler, "step", step)
    run()
    return calls


@pytest.mark.parametrize("seed,units", [(3, 2500), (5, 0)])
def test_reclaimable_counters_and_match_memo_on_agentx_sessions(monkeypatch, seed, units):
    from merlin.serving.qwen3_8_flash_next.service.tests.test_host_tier import drive, replica, sessions_trace

    trace = sessions_trace(seed, lanes=16, turns=6)
    sched, eng, _ = replica(129, units)
    out = {}
    calls = checked_replay(monkeypatch, lambda: out.setdefault("hit", drive(sched, trace)))
    assert calls["reclaimable"] > 20 and calls["lookups"] > 100, calls
    if units:
        assert out["hit"][1]["host"]["host_drops"] > 0


def test_reclaimable_counters_on_the_determinism_workload(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.service.tests.test_agentx_determinism import workload
    from merlin.serving.qwen3_8_flash_next.service.tests.test_host_tier import replica

    plan = workload(4, steps=400, max_prompt=3500)
    sched, eng, _ = replica(65, 600, n_groups=4, clock=lambda: 0.0)

    def run():
        for recs in plan:
            sched.step([dict(r) for r in recs])
        for _ in range(200000):
            if sched.idle():
                break
            sched.step([])

    calls = checked_replay(monkeypatch, run)
    assert calls["reclaimable"] > 0 and calls["lookups"] > 0, calls


def test_reclaimable_counters_unit():
    cfg = SimpleNamespace(kv_shards=4, num_slots=12, snapshot_bank=0, num_blocks=81, slots_per_request=1)
    al = Alloc(cfg, SimpleNamespace(eos_token_id=EOS, ngram_size=3), 0)
    tr = PC.PrefixCache(0, al, al.free_slot)
    assert tr._counted and al.counted_trie is tr
    a = al.new_request()
    al.ensure_blocks(a, 8 * 32)
    toks = list(range(8 * 32))
    e1 = tr.insert(a.blocks, toks, 4 * 32, al.alloc_slot(), toks[126:128], 0)
    assert tr.reclaimable() == tr.reclaimable_scan() == [0, 0, 0, 0]  # a still holds them
    al.release(a)
    assert tr.reclaimable() == [1, 1, 1, 1] and tr.reclaimable((e1,)) == [0, 0, 0, 0]
    b = al.new_request(prefix=SimpleNamespace(blocks=e1.blocks, depth=e1.depth, ngram_ctx=e1.ngram_ctx, slot=1))
    assert tr.reclaimable() == tr.reclaimable_scan() == [0, 0, 0, 0]
    al.release(b)
    assert tr.reclaimable() == [1, 1, 1, 1]
    tr.evict(e1)
    assert tr.reclaimable() == [0, 0, 0, 0] and not al.trie_held and not al.refs
    # a second trie on the same allocator takes plain references and the scan
    tr2 = PC.PrefixCache(0, al, al.free_slot)
    assert not tr2._counted


# ---------------------------------------------------------------------------------------------- (d) host tier
def ref_spill(self, pairs, state=None, bank=False):
    """HostKV.spill of the parent revision (per-byte arena write)."""
    own = [(lb, hb) for gb, hb in pairs if (lb := self._own(gb)) is not None]
    C = self.chunk
    for i in range(0, len(own), C):
        part = own[i:i + C]
        idx = [lb for lb, _ in part] + [0] * (C - len(part))
        rows = self._gather(self.kv_pools, self._i64(idx)).cpu().view(torch.uint8)
        self._hold.clear()
        units = self._take(len(part))
        self.arena[torch.tensor(units, dtype=torch.int64)] = rows[:len(part)]
        for (_, hb), u in zip(part, units):
            self.blocks[hb] = u
    if state is not None:
        row, hs = state
        groups = self.bank_groups if bank else self.slot_groups
        flats = self._sgather(groups, self._i64([row]))
        raw = torch.cat([f.cpu().view(torch.uint8) for f in flats])
        self._hold.clear()
        units = self._take(self.state_units)
        self._put_bytes(units, raw)
        self.states[hs] = units


def ref_fill(self, pairs, state=None):
    """HostKV.fill of the parent revision (a fresh zeroed staging chunk, per-byte gather)."""
    own = [(hb, lb) for hb, gb in pairs if (lb := self._own(gb)) is not None]
    C = self.chunk
    for i in range(0, len(own), C):
        part = own[i:i + C]
        rows = torch.zeros((C, self.unit_bytes), dtype=torch.uint8)
        rows[:len(part)] = self.arena[torch.tensor([self.blocks[hb] for hb, _ in part], dtype=torch.int64)]
        idx = [lb for _, lb in part] + [0] * (C - len(part))
        src = self._h2d(rows.view(torch.bfloat16))
        self._sync(self._scatter(self.kv_pools, self._i64(idx), src))
    if state is not None:
        hs, slot = state
        raw = self.arena[torch.tensor(self.states[hs], dtype=torch.int64)].reshape(-1)[:self.state_bytes]
        flats, off = [], 0
        for g, nb in zip(self.slot_groups, self.state_parts):
            flats.append(self._h2d(raw[off:off + nb].clone().view(g[0].dtype)))
            off += nb
        self._sync(self._sscatter(self.slot_groups, self._i64([slot]), flats))


def host_pair(seed, chunk=8, units=600):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_host_kv import pools, store

    out = []
    for ref in (False, True):
        kv, sp, bp = pools(nb=400, seed=seed)
        h = store(kv, sp, bp, shard=1, shards=4, units=units, chunk=chunk)
        if ref:
            h.spill, h.fill = types.MethodType(ref_spill, h), types.MethodType(ref_fill, h)
        out.append((h, kv, sp))
    return out


@pytest.mark.parametrize("chunk", [8, 5])
def test_staged_fill_and_int64_spill_are_bitwise_the_parents(chunk):
    # bitwise on the bytes HostKV owns (blocks whole, states' first state_bytes) after fills to distinct targets
    (h, kv, sp), (r, kv_r, sp_r) = host_pair(9, chunk=chunk)
    assert h._a64 is not None
    g = random.Random(chunk)
    hb = itertools.count(1000)
    stored = []
    for step in range(40):
        if g.random() < 0.5 or not stored:  # spill a random path (n blocks, any shard mix) and maybe a state
            n = g.randint(1, 60)
            path = [4 * g.randint(1, 99) + j % 4 for j in range(n)]  # logical block j lives on shard j % 4
            ids = [next(hb) for _ in path]
            state = (g.randint(1, 5), next(hb)) if g.random() < 0.4 else None
            for x in (h, r):
                x.spill(list(zip(path, ids)), state)
            stored.append((ids, state))
        else:  # fill a stored path into other blocks (lengths vary: short chunks after long ones)
            ids, state = stored.pop(g.randrange(len(stored)))
            # distinct targets, as a real fill's: a block filled twice in one scatter (p[idx] = rows with a repeated
            # idx) keeps whichever row the threads write last, on either revision
            dst = []
            for j in range(len(ids)):
                d = 4 * g.randint(1, 99) + j % 4
                while d in dst:
                    d = 4 * g.randint(1, 99) + j % 4
                dst.append(d)
            st = (state[1], g.randint(1, 5)) if state else None
            for x in (h, r):
                x.fill(list(zip(ids, dst)), st)
                x.free_ids(ids, [state[1]] if state else [])
        assert h.blocks == r.blocks and h.states == r.states and h.free == r.free
        for a, b in zip(kv + list(sp.values()), kv_r + list(sp_r.values())):
            assert same(a, b)
        used = sorted(h.blocks.values())
        if used:
            idx = torch.tensor(used)
            assert same(h.arena[idx], r.arena[idx])
        # a state owns its units' first state_bytes bytes only: the tail of its last unit is the arena's torch.empty
        # memory (never read; nonzero once earlier tests have used the heap), so compare the owned bytes
        for hs, us in h.states.items():
            ut = torch.tensor(us)
            assert same(h.arena[ut].reshape(-1)[:h.state_bytes], r.arena[ut].reshape(-1)[:r.state_bytes]), hs
    assert h._stage[0] is not None


def test_staged_fill_zeroes_the_padded_rows_after_a_longer_chunk():
    (h, kv, sp), _ = host_pair(10, chunk=8)
    path = [4 * (10 + j) + 1 for j in range(8)] + [4 * 50 + 1, 4 * 51 + 1]  # 8 own blocks, then a 2-block chunk
    h.spill([(gb, 100 + j) for j, gb in enumerate(path)])
    for p in kv:
        p[0] = 0
    h.fill([(100 + j, 4 * (60 + j) + 1) for j in range(len(path))])
    assert all(not p[0].any() for p in kv)  # padded rows of the short second chunk wrote zeros to NULL block 0
    assert h._stage_hi == [8, 2]


def test_host_kv_unit_bytes_take_the_int64_path():
    """The AGENTX_2CHIP unit (12 QSA layers x k, v, comp, raw at TP8, kv_heads 1) is a multiple of 8 bytes."""
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES

    assert UNIT_BYTES == 430_080 and UNIT_BYTES % 8 == 0


def test_ple_inputs_time_the_build_and_use_the_shared_rows(E):
    """Plan 57 Job E: while prefill_windows builds (Engine._build set), _ple_inputs times the PLE rows (the shared
    ring's peer wait reported apart) and _h2d its copy calls; shared=True (window steps) takes the TP group's
    SharedEmbed when there is one, else the table's own embed (bitwise the same rows)."""
    t = fake_table()
    eng = fake_engine(E, ple=t)
    toks, ctxs = [[5, 6, 7, 0], [9, 0, 0, 0]], [[1, 2], [EOS, EOS]]
    want = t.reference_embed(np.asarray(toks), np.asarray(ctxs))

    class Shared:
        last_wait_s, calls = 0.25, 0

        def embed(self, tok, ctx):
            Shared.calls += 1
            return t.embed(tok, ctx)

    eng.ple_shared = Shared()
    eng._build = b = dict(ple=0.0, ple_wait=0.0, h2d=0.0)
    got = eng._ple_inputs(toks, ctxs, shared=True)["ple_emb"]
    assert Shared.calls == 1 and torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert b["ple"] > 0 and b["ple_wait"] == 0.25 and b["h2d"] > 0
    assert b["ids"] > 0 and b["gather"] > 0 and b["decode"] > 0  # embed's split (prof-258: the build spikes)
    assert b["ids"] + b["gather"] + b["decode"] <= b["ple"] and t.timers is None
    got = eng._ple_inputs(toks, ctxs)["ple_emb"]  # not a window step: the table's own rows
    assert Shared.calls == 1 and torch.equal(got.view(torch.int16), want.view(torch.int16)) and b["ple_wait"] == 0.25
    eng._build = None
    eng._ple_inputs(toks, ctxs, shared=True)  # outside a build: no timers
    assert b["ple_wait"] == 0.25


def test_ple_setup_maps_its_groups_ring_from_the_supervisors_descriptors(E, monkeypatch):
    """Engine._ple_setup (plan 57 Job F): SharedEmbed over the memfd of this rank's DP group from RING_FDS_ENV (the
    supervisor's rings, service pd_arena.export_rings), never a /dev/shm file; without a descriptor for its group, or
    with FLASHNEXT_PLE_SHARED=0, no SharedEmbed (every TP rank embeds the step)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_host
    from merlin.serving.qwen3_8_flash_next.service import pd_arena

    assert ple_host.RING_FDS_ENV == pd_arena.PLE_RING_ENV
    rings = pd_arena.create_rings(2, "flashnext-ple-unit-g")
    logs = []
    try:
        def setup(own):
            eng = fake_engine(E, ple=fake_table())
            eng.window, eng.own, eng.tp_rank, eng.lay = 64, own, 1, SimpleNamespace(split=True)
            eng.ple_shared, eng.ple_prefetch_on = None, False
            eng._ple_setup(SimpleNamespace(host_kv_bytes=1 << 30, tp=4, prefill_buckets=(128, 256)), logs.append)
            return eng

        monkeypatch.setenv(ple_host.RING_FDS_ENV, ",".join(str(r.fd) for r in rings))
        monkeypatch.delenv("FLASHNEXT_PLE_SHARED", raising=False)
        monkeypatch.delenv("FLASHNEXT_PLE_RESIDENT", raising=False)
        eng = setup(1)
        sh = eng.ple_shared
        assert sh is not None and sh.fd == rings[1].fd and (sh.tp, sh.tp_rank, sh.rows) == (4, 1, 256)
        assert "/memfd:flashnext-ple-unit-g1" in sh.path and eng.ple_prefetch_on
        assert os.fstat(rings[1].fd).st_size == 4096 + 3 * 256 * sh.width * 2  # sized by its first mapper
        assert setup(2).ple_shared is None and "no ring descriptor for DP group 2" in logs[-1]
        monkeypatch.delenv(ple_host.RING_FDS_ENV)
        assert setup(0).ple_shared is None and ": 0 given)" in logs[-1]
        monkeypatch.setenv(ple_host.RING_FDS_ENV, ",".join(str(r.fd) for r in rings))
        monkeypatch.setenv("FLASHNEXT_PLE_SHARED", "0")
        n = len(logs)
        assert setup(0).ple_shared is None and len(logs) == n  # off by the switch: silent
    finally:
        for r in rings:
            os.close(r.fd)


def test_ple_prefetch_embeds_this_ranks_share_of_the_predicted_windows(E):
    """Engine._ple_prefetch (plan 57 Job E): of the scheduler's predicted next window step, this TP rank queues the
    windows of its SharedEmbed share (np.array_split of W over tp), padded as _window_inputs pads them; without a
    SharedEmbed every window. The next build's embed_windows reuses them bitwise."""
    t = fake_table()
    eng = fake_engine(E, ple=t)
    eng.window = 4
    wins = [(0, [5, 6, 7, 8], [1, 2]), (1, [9, 10], [7, 8]), (2, [11, 12, 13, 14], [3, 4]), (3, [15], [13, 14])]
    eng.ple_shared = SimpleNamespace(tp=2, tp_rank=1)  # windows 2 and 3
    eng._ple_prefetch(wins, 4)
    toks, ctxs = np.asarray([[11, 12, 13, 14], [15, 0, 0, 0]]), np.asarray([[3, 4], [13, 14]])
    got = t.embed_windows(toks, ctxs)
    assert torch.equal(got.view(torch.int16), t.embed(toks, ctxs).view(torch.int16))
    assert (t.pf_stats["windows"], t.pf_stats["hits"], t.pf_stats["misses"]) == (2, 2, 0), t.pf_stats
    eng.ple_shared = None
    eng._ple_prefetch(wins, 4)
    assert t.pf_stats["windows"] == 2 + 4
