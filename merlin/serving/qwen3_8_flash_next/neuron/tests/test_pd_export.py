"""CPU: the P/D hand-off (engine/pd_export.py) round trip on PD_PREFILL_4C's group layout at small scale: TP4 x
kv_shards 2 (2 KV heads), one GDN layer with a bf16 and one with an fp32 conv state, one QSA layer (k / v, comp, raw-key
ring), a PLE conv pool. Each core runs its real per-window writes (qsa_sharded.prefill_front_proj: owner-only k / v,
compressed keys, raw-key ring; gdn_prefill torch on its pooled state) for a delta of request A interleaved with
request B, exports its record, and a fresh engine (other block ids and slot; a ring of 4 or 8 slots: the decode
engine's p % 4 -> p % 8 move) imports it. Checked bitwise: every exported block row, the open group's raw keys and the
state, the bookkeeping, and the NEXT chunk run on the imported request against the original (its outputs and the
cache / state it leaves), which compresses the open group from the imported raw keys."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as X
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

BF = torch.bfloat16
TP, S, TW, H, C = 4, 2, 128, 64, 2048
HK, HV, DK, DV = 8, 24, 16, 16
NB, NS = 48, 6
GDN_LAYERS, QSA_LAYER, PLE_LAYER = (0, 2), 1, 2
CFG = SimpleNamespace(eos_token_id=7, ngram_size=3, gdn_num_k_heads=HK, gdn_num_v_heads=HV, gdn_k_dim=DK,
                      gdn_v_dim=DV)
ECFG = SimpleNamespace(tp=TP, num_slots=NS, num_blocks=NB, kv_shards=S, snapshot_bank=0, slots_per_request=1)
DIMS = gdn_ops.GDNDims(hidden=H, hk=HK // TP, hv=HV // TP, dk=DK, dv=DV, kconv=4)
ID = dict(compile_fn=lambda f: f)


@pytest.fixture(autouse=True)
def _two_shards():
    old = qsa_sh.KV_SHARDS
    qsa_sh.configure(S)
    yield
    qsa_sh.configure(old)


def _rand(g, *s, std=None):
    return (torch.randn(*s, generator=g) * (std if std is not None else s[-1] ** -0.5)).to(BF)


def _weights(tp_rank: int) -> dict:
    g = torch.Generator().manual_seed(11)  # the full GDN layer, then this rank's slice
    conv_ch = 2 * HK * DK + HV * DV
    gdn = {}
    for i in GDN_LAYERS:
        full = dict(qkv=_rand(g, conv_ch, H), z=_rand(g, HV * DV, H), b=_rand(g, HV, H), a=_rand(g, HV, H),
                    conv=_rand(g, conv_ch, 4, std=0.3), A_log=torch.log(1 + 15 * torch.rand(HV, generator=g)),
                    dt_bias=torch.zeros(HV), norm=torch.ones(DV, dtype=BF), out=_rand(g, H, HV * DV))
        gdn[i] = gdn_ops.prepare_gdn_weights(gdn_ops.shard_gdn_weights(full, tp_rank, TP, HK, HV), "cpu")
    gk = torch.Generator().manual_seed(100 + tp_rank // S)  # the rank's KV head (shared by its 2 shards)
    gq = torch.Generator().manual_seed(200 + tp_rank)
    gi = torch.Generator().manual_seed(300)  # the indexer: replicated
    qsa = {"q_proj": _rand(gq, 2 * Q.HEAD_DIM, H), "k_proj": _rand(gk, Q.HEAD_DIM, H),
           "v_proj": _rand(gk, Q.HEAD_DIM, H),
           "q_norm": torch.zeros(Q.HEAD_DIM, dtype=BF), "k_norm": torch.zeros(Q.HEAD_DIM, dtype=BF),
           "idx_qk": _rand(gi, Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, H),
           "idx_q_ln": torch.zeros(Q.IDX_DIM, dtype=BF), "idx_k_ln": torch.zeros(Q.IDX_DIM, dtype=BF)}
    return {"gdn": gdn, "qsa": qsa}


def _rope_tab(n=4096, half=32):
    inv = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    ang = torch.arange(n, dtype=torch.float32)[:, None] * inv[None]
    return torch.cat([ang.cos(), ang.sin()], -1)


ROPE = _rope_tab()


def _shell(tp_rank: int, own: int = 0, groups: int = 2, ring: int = Q.RATIO, mtp: bool = False) -> SimpleNamespace:
    pools = {f"qsa_cache.L{QSA_LAYER}": Q.new_cache(NB, 1, "cpu", ring=ring)}
    if mtp:  # EngineConfig.pd_mtp: the MTP layer's sharded pool (a ring of 4 on the prefill engine)
        pools["qsa_cache.Lmtp"] = Q.new_cache(NB, 1, "cpu", ring=ring)
    for i in GDN_LAYERS:
        pools[f"gdn_conv.L{i}"], pools[f"gdn_ssm.L{i}"] = gdn_ops.new_state_pools(
            NS, DIMS, "cpu", torch.float32 if i == 2 else BF)
    pools[f"ple_conv.L{PLE_LAYER}"] = torch.zeros(NS, 9, 4 * H, dtype=BF)
    return SimpleNamespace(ecfg=ECFG, cfg=CFG, state=SimpleNamespace(pools=pools, allocs=[Alloc(ECFG, CFG, g)
                                                                                           for g in range(groups)]),
                           own=own, kv_shards=S, kv_shard=tp_rank % S, tp_rank=tp_rank, rank=own * TP + tp_rank,
                           world=TP * groups, n_groups=groups, _h2d=lambda t: t, launches=0, w=_weights(tp_rank))


def _x(seed: int) -> torch.Tensor:
    return torch.randn(TW, H, generator=torch.Generator().manual_seed(seed)).to(BF)


def _chunk(e, r, toks, seed):
    """One window of request r (its next len(toks) tokens) through the core's real writes; -> its outputs."""
    a = e.state.allocs[r.group]
    start, n = r.seq_len, len(toks)
    a.ensure_blocks(r, start + n)
    out = []
    if r.group == e.own:
        x = _x(seed)
        bt = torch.tensor(a.block_table(r, C, e.kv_shard), dtype=torch.int32)
        pos = torch.arange(start, start + TW)
        out += list(qsa_sh.prefill_front_proj(x, e.w["qsa"], e.state.pools[f"qsa_cache.L{QSA_LAYER}"], ROPE, pos,
                                              torch.tensor([start + n]), bt, torch.tensor([e.kv_shard])))
        if "qsa_cache.Lmtp" in e.state.pools:  # the MTP layer's writes (its own rows: another input)
            out += list(qsa_sh.prefill_front_proj(_x(seed + 500), e.w["qsa"], e.state.pools["qsa_cache.Lmtp"], ROPE,
                                                  pos, torch.tensor([start + n]), bt, torch.tensor([e.kv_shard])))
        for i in GDN_LAYERS:
            out.append(gdn_ops.gdn_prefill(x, e.w["gdn"][i], e.state.pools[f"gdn_conv.L{i}"],
                                           e.state.pools[f"gdn_ssm.L{i}"], torch.tensor([r.slot]),
                                           torch.tensor([n]), DIMS, impl="torch")[:n])
        ple = e.state.pools[f"ple_conv.L{PLE_LAYER}"]
        ple[r.slot] = torch.randn(ple.shape[1:], generator=torch.Generator().manual_seed(seed)).to(BF)
    a.advance(r, list(toks))
    return out


A_CHUNKS, B_TOKS = (128, 128, 46), 100  # A ends at 302: positions 300, 301 open a group (raw keys in the ring)
NEXT = list(range(9000, 9100))


def _source(tp_rank: int, own: int = 0, mtp: bool = False):
    e = _shell(tp_rank, own, mtp=mtp)
    a = e.state.allocs[0]
    ra, rb = a.new_request(), a.new_request()
    t0 = 1000
    for c, n in enumerate(A_CHUNKS):
        _chunk(e, ra, list(range(t0, t0 + n)), seed=c)
        t0 += n
        if c == 0:
            _chunk(e, rb, list(range(5000, 5000 + B_TOKS)), seed=50)  # B's blocks interleave with A's
    ra.next_tok = 4242
    return e, ra


def _dest(tp_rank: int, ring: int = Q.RATIO, mtp: bool = False):
    e = _shell(tp_rank, ring=ring, mtp=mtp)
    a = e.state.allocs[0]
    d = a.new_request()  # another request first: the import gets other block ids and another slot
    a.ensure_blocks(d, 7 * 32)
    return e


def _rows(e, r, n_tokens, L=QSA_LAYER):
    """The logical view of r on this core: per own logical block its k / v / comp rows, the open group's raw keys
    (ring slot p % R of the engine's ring), the slot's state rows."""
    cache = e.state.pools[f"qsa_cache.L{L}"]
    R = cache["raw"].shape[1]
    blk = {j: {k: cache[k][r.blocks[j] // S].clone() for k in X.KINDS}
           for j in range(-(-n_tokens // 32)) if j % S == e.kv_shard}
    opos = X.open_positions(n_tokens)
    ring = {p: cache["raw"][r.blocks[p // 32] // S, p % R].clone() for p in opos if (p // 32) % S == e.kv_shard}
    st = {k: p[r.slot].clone() for k, p in e.state.pools.items() if k.startswith(("gdn_", "ple_"))}
    return blk, ring, st


def _assert_same(a, b, what):
    (ba, ra, sa), (bb, rb, sb) = a, b
    assert ba.keys() == bb.keys() and ra.keys() == rb.keys(), what
    for j in ba:
        for k in X.KINDS:
            assert torch.equal(ba[j][k], bb[j][k]), (what, j, k)
    for p in ra:
        assert torch.equal(ra[p], rb[p]), (what, "ring", p)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), (what, k)


def _next_chunk_same(src, ra, dst, rd, what):
    o_src, o_dst = _chunk(src, ra, NEXT, seed=77), _chunk(dst, rd, NEXT, seed=77)
    for i, (u, v) in enumerate(zip(o_src, o_dst)):
        assert torch.equal(u, v), (what, i)
    end = ra.seq_len
    (bs, _, ss), (bd, _, sd) = _rows(src, ra, end), _rows(dst, rd, end)
    _assert_same((bs, {}, ss), (bd, {}, sd), what)


L1 = f"L{QSA_LAYER}"


def test_round_trip_and_next_chunk_bitwise():
    end = sum(A_CHUNKS)
    for t in range(TP):
        src, ra = _source(t)
        rec = X.export_request(src, ra, sampling={"temperature": 0.0}, **ID)
        m = rec["meta"]
        assert m["layout_version"] == X.LAYOUT_VERSION and m["blocks"] == [0, -(-end // 32)]
        assert (m["c0"], m["c1"], m["first_token"], m["drafts"]) == (0, end, 4242, [])
        assert m["sampling"] == {"temperature": 0.0}
        assert m["tokens"] == list(range(1000, 1000 + end)) and m["model"]["ring"] == Q.RATIO
        assert m["core"] == dict(rank=t, tp_rank=t, kv_shard=t % S, kv_head=t // S)
        assert rec["kv"][L1]["block_pos"].tolist() == [j for j in range(-(-end // 32)) if j % S == t % S]
        assert rec["kv"][L1]["k"].shape == (len(rec["kv"][L1]["block_pos"]), 32, 1, Q.HEAD_DIM)
        ok = rec["open_keys"][L1]
        owner = (300 // 32) % S == t % S  # block 9 holds positions 300, 301
        assert ok["pos"].tolist() == ([300, 301] if owner else []) and ok["raw"].shape == (2 if owner else 0, 128)
        assert ok["src_slot"].tolist() == ([0, 1] if owner else [])
        assert rec["gdn"]["L2"]["conv"].dtype == torch.float32 and rec["gdn"]["L0"]["conv"].dtype == BF
        assert rec["gdn"]["L0"]["ssm"].shape == (HV // TP, DK, DV)
        assert rec["ple"][f"L{PLE_LAYER}"]["conv"].shape == (9, 4 * H)
        assert src.launches == 2 + owner  # one block chunk (+ the open keys) + the state rows
        dst = _dest(t)
        rd = X.import_request(dst, rec, **ID)
        assert rd.slot != ra.slot and rd.blocks != ra.blocks
        assert (rd.seq_len, rd.next_tok, rd.ngram_ctx, rd.tokens) == (ra.seq_len, ra.next_tok, ra.ngram_ctx, ra.tokens)
        _assert_same(_rows(src, ra, end), _rows(dst, rd, end), ("import", t))
        _next_chunk_same(src, ra, dst, rd, ("next chunk", t))


def test_ring_moves_to_eight_slots():
    """The decode engine's ring (8 slots, MTP k 2): the open keys land in slot p % 8 and the next chunk on the
    imported request is bitwise the original's (4-slot ring), its compressed keys included."""
    for t in (1, 3):  # the owners of block 9
        src, ra = _source(t)
        rec = X.export_request(src, ra, **ID)
        dst = _dest(t, ring=8)
        rd = X.import_request(dst, rec, **ID)
        raw = dst.state.pools[f"qsa_cache.{L1}"]["raw"][rd.blocks[9] // S]
        assert torch.equal(raw[300 % 8], rec["open_keys"][L1]["raw"][0]) and torch.equal(
            raw[301 % 8], rec["open_keys"][L1]["raw"][1])
        _next_chunk_same(src, ra, dst, rd, ("ring 8", t))


def test_open_keys_are_needed():
    """Control: the same import without the open keys gives a different compressed key for the group the next chunk
    completes (positions 300..303: 300 and 301 are the imported keys), and only for that group."""
    t = 3  # kv shard 1 owns logical block 9 (positions 288..319)
    src, ra = _source(t)
    rec = X.export_request(src, ra, **ID)
    bad = dict(rec, open_keys={L: {k: v[:0] for k, v in d.items()} for L, d in rec["open_keys"].items()})
    dst = _dest(t)
    rd = X.import_request(dst, bad, **ID)
    _chunk(src, ra, NEXT, seed=77), _chunk(dst, rd, NEXT, seed=77)
    comp = lambda e, r: e.state.pools[f"qsa_cache.{L1}"]["comp"][r.blocks[9] // S]  # noqa: E731
    g = 300 // 4 % 8  # group 75 in block 9
    assert not torch.equal(comp(src, ra)[g], comp(dst, rd)[g])
    assert torch.equal(comp(src, ra)[g + 1:], comp(dst, rd)[g + 1:])  # groups of the chunk alone agree


def test_incremental_deltas_and_other_groups():
    """Two deltas (the second starts mid-block): the importer continues its request; a rank of another DP group
    exports the meta only and imports bookkeeping only."""
    t = 1
    src, ra = _source(t)
    first = X.export_request(src, ra, **ID)
    dst = _dest(t)
    rd = X.import_request(dst, first, **ID)
    _chunk(src, ra, NEXT, seed=77)
    ra.next_tok, ra.drafts = 31, [32, 33]
    second = X.export_request(src, ra, c0=302, **ID)
    m2 = second["meta"]
    assert m2["blocks"] == [302 // 32, -(-402 // 32)] and m2["tokens"] == NEXT and m2["drafts"] == [32, 33]
    assert second["open_keys"][L1]["pos"].tolist() == ([400, 401] if (400 // 32) % S == t % S else [])
    X.import_request(dst, second, r=rd, **ID)
    assert rd.seq_len == 402 and rd.next_tok == 31 and rd.drafts == [32, 33] and rd.tokens == ra.tokens
    _assert_same(_rows(src, ra, 402), _rows(dst, rd, 402), "two deltas")
    with pytest.raises(ValueError, match="position"):
        X.import_request(dst, second, r=rd, **ID)
    # a rank of DP group 1: the meta only, the same as the owners' (but "core")
    other = _shell(t, own=1)
    oa = other.state.allocs[0]
    ro, rb = oa.new_request(), oa.new_request()
    oa.ensure_blocks(ro, 128), oa.advance(ro, list(range(1000, 1128)))
    oa.ensure_blocks(rb, B_TOKS), oa.advance(rb, list(range(5000, 5000 + B_TOKS)))
    for n in A_CHUNKS[1:]:
        oa.ensure_blocks(ro, ro.seq_len + n), oa.advance(ro, list(range(1000 + ro.seq_len, 1000 + ro.seq_len + n)))
    ro.next_tok = 4242
    ex = X.export_request(other, ro, **ID)
    assert set(ex) == {"meta"} and ex["meta"]["core"] is None and other.launches == 0
    drop = ("core", "src")
    assert {k: v for k, v in ex["meta"].items() if k not in drop} == {
        k: v for k, v in first["meta"].items() if k not in drop}
    o2 = _shell(t, own=1)
    r2 = X.import_request(o2, ex, **ID)
    assert r2.seq_len == 302 and len(r2.blocks) == -(-302 // 32) and o2.launches == 0


def test_merge_split_reshards_bitwise():
    """All 4 cores' records -> the logical view -> the same 4 records; and through a TP8 x kv_shards 4 layout back to
    the same logical view (an importer with another sharding)."""
    recs = [X.export_request(*_source(t), **ID) for t in range(TP)]
    logical = X.merge_group(recs)
    end = recs[0]["meta"]["c1"]
    assert logical["kv"][L1]["k"].shape == (-(-end // 32), 32, 2, Q.HEAD_DIM)
    assert logical["gdn"]["L0"]["ssm"].shape == (HV, DK, DV) and logical["open_keys"][L1]["pos"].tolist() == [300, 301]

    def same(a, b, what):
        for L in a["kv"]:
            for k in ("block_pos",) + X.KINDS:
                assert torch.equal(a["kv"][L][k], b["kv"][L][k]), (what, L, k)
            for k in ("pos", "src_slot", "raw"):
                assert torch.equal(a["open_keys"][L][k], b["open_keys"][L][k]), (what, L, k)
        for sec in ("gdn", "ple"):
            for L in a[sec]:
                for k in a[sec][L]:
                    assert torch.equal(a[sec][L][k], b[sec][L][k]), (what, sec, L, k)

    back = X.split_group(logical, TP, S)
    for rec, b in zip(recs, back):
        assert {k: v for k, v in b["meta"]["core"].items() if k != "rank"} == {
            k: v for k, v in rec["meta"]["core"].items() if k != "rank"}
        same(rec, b, "split")
    eight = X.split_group(logical, 8, 4)
    assert eight[5]["meta"]["src"]["tp"] == 8 and eight[5]["meta"]["core"]["kv_head"] == 1
    for rec in eight:  # each core's records are exactly its own blocks and slices
        rec["meta"]["core"]["rank"] = rec["meta"]["core"]["tp_rank"]
    same(X.merge_group(eight), logical, "tp8")
    with pytest.raises(ValueError, match="KV heads"):
        X.split_group(logical, 8, 2)


def test_import_refuses_other_layouts():
    src, ra = _source(0)
    rec = X.export_request(src, ra, **ID)
    with pytest.raises(ValueError, match="TP rank"):
        X.import_request(_dest(1), rec, **ID)
    with pytest.raises(ValueError, match="layout"):
        X.import_request(_dest(0), dict(rec, meta=dict(rec["meta"], layout_version="old")), **ID)
    with pytest.raises(ValueError, match="reshard"):
        X.import_request(_dest(0), dict(rec, meta=dict(rec["meta"], src=dict(rec["meta"]["src"], tp=8))), **ID)
    with pytest.raises(ValueError, match="no core record"):
        X.import_request(_dest(0), {"meta": dict(rec["meta"], core=None)}, **ID)
    assert math.isfinite(float(rec["gdn"]["L0"]["ssm"].abs().sum()))


def test_engine_methods_delegate():
    """engine.py imports pd_export and exposes export_request / import_request (device-free check)."""
    import importlib.util
    import sys
    import types

    stub = importlib.util.find_spec("libtorch_neuronx_lite") is None
    if stub:
        sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")
    try:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    finally:
        if stub:
            del sys.modules["libtorch_neuronx_lite"]
    assert callable(Engine.export_request) and callable(Engine.import_request)
    assert callable(Engine.import_stager) and callable(Engine.export_request_begin)
    assert callable(Engine.export_request_finish)


@pytest.mark.parametrize("t", range(TP))
def test_kv_once_writes_the_same_cache(t):
    """qsa_front "kv_once" (plan 53's j208 finding): the windows' projections with their k / v deferred and written once
    for the chunk (`qsa_sharded.write_kv`) leave the cache bit for bit as the per-window writes (the NULL block 0
    aside: padding rows of every window land there in either order) and return the same q / gate / q_idx. Windows:
    request A's chunks 0..2 (chained, the last one short) then request B's first chunk."""
    def run(defer):
        e = _shell(t)
        a = e.state.allocs[0]
        ra, rb = a.new_request(), a.new_request()
        cache = e.state.pools[f"qsa_cache.L{QSA_LAYER}"]
        outs, kvs = [], []
        for w, (r, n) in enumerate([(ra, TW), (ra, TW), (ra, 77), (rb, TW)]):
            start = r.seq_len
            a.ensure_blocks(r, start + n)
            bt = torch.tensor(a.block_table(r, C, e.kv_shard), dtype=torch.int32)
            o = qsa_sh.prefill_front_proj(_x(50 + w), e.w["qsa"], cache, ROPE, torch.arange(start, start + TW),
                                          torch.tensor([start + n]), bt, torch.tensor([e.kv_shard]), defer_kv=defer)
            outs += list(o[:3])
            if defer:
                kvs.append(o[3])
            r.seq_len = start + n
        if defer:
            qsa_sh.write_kv(cache, kvs)
        return outs, cache

    (o0, c0), (o1, c1) = run(False), run(True)
    assert all(torch.equal(x, y) for x, y in zip(o0, o1))
    for k in c0:
        assert torch.equal(c0[k][1:], c1[k][1:]), k
    assert c0["k"][1:].abs().sum() > 0  # the writes happened


@pytest.mark.parametrize("t", range(TP))
def test_pd_record_round_trip(t):
    """Plan 56's schema (engine/pd_record.py, unchanged from 33a9680): every core's record of A's delta passes
    pd_record.check (no "mtp" layer: the prefill engine runs none yet), imports bitwise into another engine (other
    block ids and slot) and the next chunk then matches; a second delta starting mid-block (c0 = 302) merges with the
    rows the importer holds; a rank of another group exports the meta only and imports bookkeeping only."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    src, ra = _source(t)
    end = sum(A_CHUNKS)
    meta, arrays = X.export_record(src, ra, meta={"session": "s0", "seed": 3}, **ID)
    lay = X.record_layers(src)
    assert lay == dict(attn_layers=[str(QSA_LAYER)], mtp=False, gdn_layers=[str(i) for i in GDN_LAYERS],
                       ple_layers=[str(PLE_LAYER)])
    assert PR.check(meta, arrays, **lay) == []
    assert (meta["c0"], meta["c1"], meta["y1"], meta["session"], meta["tp_rank"]) == (0, end, 4242, "s0", t)
    assert arrays[f"kv.{QSA_LAYER}.blocks"].tolist() == PR.owned_blocks(0, end, t % S, S)
    assert arrays[f"raw.{QSA_LAYER}.pos"].tolist() == PR.open_positions(end, t % S, S)
    dst = _dest(t)
    rd = X.import_record(dst, meta, arrays, group=0, **ID)
    assert (rd.seq_len, rd.next_tok) == (end, 4242)
    _assert_same(_rows(src, ra, end), _rows(dst, rd, end), ("record", t))
    _next_chunk_same(src, ra, dst, rd, ("record next", t))  # A and its copy both advance to 402
    m2, a2 = X.export_record(src, ra, c0=end, **ID)  # [302, 402): block 9 is partial at both ends
    assert PR.check(m2, a2, **lay) == []
    src2, ra2 = _source(t)
    dst2 = _dest(t)
    rd2 = X.import_record(dst2, meta, arrays, group=0, **ID)
    _chunk(src2, ra2, NEXT, seed=77)
    X.import_record(dst2, m2, a2, group=0, r=rd2, **ID)
    _assert_same(_rows(src2, ra2, ra2.seq_len), _rows(dst2, rd2, rd2.seq_len), ("record delta 2", t))
    other = _shell(t, own=1)
    oa = other.state.allocs[0]
    ro = oa.new_request()
    oa.ensure_blocks(ro, end)
    ro.seq_len, ro.next_tok = end, 4242
    mo, ao = X.export_record(other, ro, **ID)
    assert ao is None and other.launches == 0
    r2 = X.import_record(_shell(t, own=1), mo, None, group=0, **ID)
    assert r2.seq_len == end and r2.next_tok == 4242


@pytest.mark.parametrize("t", range(TP))
def test_pd_record_mtp_layer(t):
    """EngineConfig.pd_mtp: the MTP layer's pool travels as pd_record's "mtp" layer (kv.mtp.* / raw.mtp.*, the same
    owned blocks and open positions) with drafts [d1]; pd_record.check(mtp=True) passes and the import is bitwise for
    both QSA layers (into a decode-side ring of 8: p % 4 -> p % 8)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    src, ra = _source(t, mtp=True)
    ra.drafts = [777]
    end = sum(A_CHUNKS)
    meta, arrays = X.export_record(src, ra, **ID)
    lay = X.record_layers(src)
    assert lay["mtp"] and lay["attn_layers"] == [str(QSA_LAYER)]
    assert PR.check(meta, arrays, **lay) == [] and meta["drafts"] == [777] and meta["y1"] == 4242
    assert arrays["kv.mtp.blocks"].tolist() == PR.owned_blocks(0, end, t % S, S)
    assert arrays["raw.mtp.pos"].tolist() == PR.open_positions(end, t % S, S)
    assert not torch.equal(arrays["kv.mtp.k"], arrays[f"kv.{QSA_LAYER}.k"])  # its own rows
    dst = _dest(t, ring=2 * Q.RATIO, mtp=True)
    rd = X.import_record(dst, meta, arrays, group=0, **ID)
    assert rd.drafts == [777] and rd.next_tok == 4242
    for L in (QSA_LAYER, "mtp"):
        _assert_same(_rows(src, ra, end, L), _rows(dst, rd, end, L), ("mtp record", t, L))


def _pools_equal(a, b, what, null=True):
    """Every pool tensor of two engines, bit for bit; null=False: the KV caches' NULL block 0 aside (the CPU window
    writer of a request running between the rounds lands its padding rows there, as in the kv_once test)."""
    pa, pb = a.state.pools, b.state.pools
    assert pa.keys() == pb.keys(), what
    lo = 0 if null else 1
    for k in pa:
        if isinstance(pa[k], dict):
            for kind in pa[k]:
                assert torch.equal(pa[k][kind][lo:], pb[k][kind][lo:]), (what, k, kind)
        else:
            assert torch.equal(pa[k], pb[k]), (what, k)


def _staged_import(dst, meta, arrays, *, per_step, chunk, prefix=None, rid=None, between=None):
    """ImportStager's protocol as the decode scheduler drives it: rounds of per_step chunks (parity = round mod 2),
    the final round after the last chunk."""
    st = X.ImportStager(dst, per_step, chunk=chunk, **ID)
    job = st.begin(meta, arrays, 0, rid=rid, prefix=prefix)
    nxt, rounds = 0, 0
    while True:
        work = [(job, c) for c in range(nxt, min(job.n_chunks, nxt + per_step))]
        nxt += len(work)
        fin = [job] if nxt == job.n_chunks else []
        st.issue(work, fin, rounds % 2)
        rounds += 1
        if between is not None:
            between(rounds)
        if fin:
            return job, st, rounds


@pytest.mark.parametrize("t", range(TP))
def test_async_export_halves_are_export_record(t):
    """export_record_begin / _finish (the prefill pool's async hand-off) return export_record's (meta, arrays) bit for
    bit, also with another request's chunk written between the two halves; another group's rank gets the meta only."""
    src, ra = _source(t)
    meta, arrays = X.export_record(src, ra, meta={"session": "s0", "seed": 3}, **ID)
    b = X.export_record_begin(src, ra, meta={"session": "s0", "seed": 3}, **ID)
    rb = src.state.allocs[0].new_request()
    _chunk(src, rb, list(range(7000, 7000 + TW)), seed=91)  # the next step's writes elsewhere
    m2, a2 = X.export_record_finish(src, b)
    assert m2 == meta and a2.keys() == arrays.keys()
    for k in arrays:
        assert torch.equal(arrays[k], a2[k]), k
    other = _shell(t, own=1)
    oa = other.state.allocs[0]
    ro = oa.new_request()
    oa.ensure_blocks(ro, 302)
    ro.seq_len, ro.next_tok = 302, 4242
    mo, ao = X.export_record_finish(other, X.export_record_begin(other, ro, **ID))
    assert ao is None and other.launches == 0 and mo["c1"] == 302


@pytest.mark.parametrize("t", range(TP))
def test_async_export_in_rounds_is_export_record(t):
    """Plan 57 Job D's spill: export_begin's first round (chunks=1, with the state and the open keys), each round read
    back (export_read: no device output left) before the next is launched (export_more), another request's chunk
    written between rounds as the next prefill step would, a round asking past the end taking the rest only:
    export_finish's record is export_request's bit for bit (2-block chunks: 3 per core)."""
    src, ra = _source(t)
    want = X.export_request(src, ra, chunk=2, **ID)
    job = X.export_begin(src, ra, chunk=2, chunks=1, **ID)
    assert (len(job["parts"]), X.export_chunks_left(job)) == (1, 2)
    X.export_read(job)
    assert job["parts"] == [] and len(job["got"][0]) == 1
    rb = src.state.allocs[0].new_request()
    _chunk(src, rb, list(range(7000, 7000 + TW)), seed=92)  # the next step's writes elsewhere
    X.export_more(src, job, 1)
    assert (len(job["parts"]), X.export_chunks_left(job)) == (1, 1)
    X.export_read(job)
    X.export_more(src, job, 5)
    assert (len(job["parts"]), X.export_chunks_left(job)) == (1, 0)
    got = X.export_finish(job)
    assert got["meta"] == want["meta"] and got["kv"].keys() == want["kv"].keys()
    for L, d in want["kv"].items():
        for k, v in d.items():
            assert torch.equal(v, got["kv"][L][k]), (L, k)
    for L, d in want["open_keys"].items():
        assert all(torch.equal(v, got["open_keys"][L][k]) for k, v in d.items()), L
    for sec in ("gdn", "ple"):
        for L, d in want[sec].items():
            assert all(torch.equal(v, got[sec][L][k]) for k, v in d.items()), (sec, L)


class _ShellEngine:
    """The Engine's hand-off methods (engine.py) over a CPU shell: eager regions, `chunk`-block export gathers; logs
    the export rounds as (first, *more)."""

    def __init__(self, sh, chunk: int):
        self.sh, self.chunk, self.rounds = sh, chunk, []
        self.tp_rank, self.n_groups, self.own = sh.tp_rank, sh.n_groups, sh.own
        self.ecfg = sh.ecfg  # pd_rank._selftest_equal reads the PLE shard factor and pd_mtp from it

    def import_request(self, meta, arrays, group, r=None, rid=None, prefix=None):
        return X.import_record(self.sh, meta, arrays, group=group, r=r, rid=rid, prefix=prefix, **ID)

    def export_request_begin(self, r, c0=0, meta=None, chunks=None):
        self.rounds.append(chunks)
        return X.export_record_begin(self.sh, r, c0, meta, chunks=chunks, chunk=self.chunk, **ID)

    def export_request_more(self, b, k):
        self.rounds.append(k)
        X.export_more(self.sh, b["job"], k)

    def export_request_read(self, b):
        X.export_read(b["job"])

    def export_request_finish(self, b):
        return X.export_record_finish(self.sh, b)

    def export_request_packer(self, b, buf, offset, cap, geom, tick=0, copy_into=False):
        return X.ExportPacker(self.sh, b, buf, offset, cap, geom, tick=tick, copy_into=copy_into)

    def release(self, r):
        self.sh.state.allocs[r.group].release(r)


@pytest.mark.parametrize("t", range(TP))
@pytest.mark.parametrize("cap", [2, 3])
@pytest.mark.parametrize("piece_s, copy_into", [(0.0, False), (1e-9, False), (0.004, False), (1e-9, True)])
def test_selftest_export_rounds_round_trips_a_spilled_record(t, cap, piece_s, copy_into):
    """pd_rank.selftest_export_rounds (the prefill's start-up check of Job D's export rounds) on a CPU shell at cap
    units (2-block chunks): a synthetic record of cap chunks per core imported into both groups, exported as two steps'
    rounds (cap - 1 chunks with the state, then 1) and compared bitwise; every block is free again after. A read that
    returns wrong rows for a round (here: zeros) fails it. export2 (piece_s > 0): the same rounds again through the
    piecewise packer (1e-9: one tensor per piece; one bulk item with EngineConfig.pd_bulk_io), its wire bytes unpacked
    bitwise the imported record; then export2's final form (a begin with no chunk, a chunk per piece, reads behind the
    launches, carried over a step; copy_into: device -> extent copies), bitwise too, and a wrong row in it fails the
    check."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire
    from merlin.serving.qwen3_8_flash_next.service import pd_rank

    def setup():
        eng = _ShellEngine(_shell(t), 2)
        io = SimpleNamespace(wire=pd_wire, geom=pd_wire.geometry_from_pools(eng.sh.state.pools, S), S=S, tp=TP)
        ax = SimpleNamespace(max_chunks=cap, chunk=2, chunks=lambda c0, c1: X.import_chunks(c0, c1, S, 2),
                             piece_s=piece_s, copy_into=copy_into)
        return eng, io, ax

    eng, io, ax = setup()
    free = [a.free_counts() for a in eng.sh.state.allocs]
    out = pd_rank.selftest_export_rounds(eng, io, ax)
    assert out["rounds_test"] == [cap - 1, 1] and out["rounds_chunks"] == cap
    assert eng.rounds == ([cap - 1, 1] * 2 + [0] + [1] * cap if piece_s else [cap - 1, 1])
    if piece_s:
        if X._bulk_io(eng.sh):
            items = cap + 2  # 1 bulk KV group a chunk; 2 state dtype groups (bf16 + fp32)
            assert out["final_form_items"] in (items, items + 1) and out["final_form_copy_into"] is copy_into
            assert out["pieces_items"] in (items, items + 1), out  # + 1 bulk open-keys item on owner shard
            assert out["pieces_test"] == out["pieces_items"], out
        else:
            assert out["final_form_items"] in (3 * cap + 5, 3 * cap + 6) and out["final_form_copy_into"] is copy_into
            items = 3 * cap + 5  # 3 KV tensors a chunk; 2 GDN layers x (conv, ssm) + the PLE conv state rows
            assert out["pieces_items"] in (items, items + 1), out  # + the open keys on the core owning their block
            # one tensor per piece but the last round's (finish reads its 3 in one piece); else a piece per round
            assert out["pieces_test"] >= (out["pieces_items"] - 2 if piece_s < 1e-6 else 2), out
    else:
        assert "pieces_test" not in out
    assert out["rounds_tokens"] == cap * 2 * S * 32 - 30
    assert [a.free_counts() for a in eng.sh.state.allocs] == free
    eng, io, ax = setup()
    real = X.export_read
    calls = []

    def lossy(job):
        calls.append(1)
        real(job)
        if len(calls) == 1:  # the first round's rows read back wrong
            for g in job["got"]:
                g[0].zero_()
    import unittest.mock as um

    with um.patch.object(X, "export_read", lossy), pytest.raises(RuntimeError, match=r"in rounds \[.*\] differs"):
        pd_rank.selftest_export_rounds(eng, io, ax)
    if piece_s:  # a piece that writes wrong rows (here: the first KV tensor zeroed) fails the piecewise check
        eng, io, ax = setup()
        real_write = X.ExportPacker._write
        hit = []

        def zeroing(self, name, row0, x, full=False):
            if name.startswith("kv.") and not name.endswith(".blocks") and not hit:
                hit.append(1)
                x = torch.zeros_like(x)
            return real_write(self, name, row0, x, full)
        with um.patch.object(X.ExportPacker, "_write", zeroing), \
                pytest.raises(RuntimeError, match=r"piecewise export in rounds \[.*\] differs in \['kv\."):
            pd_rank.selftest_export_rounds(eng, io, ax)
        # the final form's check alone: its first KV item's rows are negated (the earlier checks pass)
        eng, io, ax = setup()
        real_item = X.ExportPacker._item
        packers, hit = [], []

        def shifted(self):
            if not packers or packers[-1] is not self:
                packers.append(self)
            if len(packers) == 2 and not hit and self.items[0][0] == "kv":
                hit.append(1)
                kind, key, t, extra, tick, *stamp = self.items[0]  # stamp: the gather's launch stamp
                self.items[0] = (kind, key, -t - 1, extra, tick, *stamp)
            return real_item(self)
        with um.patch.object(X.ExportPacker, "_item", shifted), \
                pytest.raises(RuntimeError, match=r"export2's final form .* differs in \['kv\."):
            pd_rank.selftest_export_rounds(eng, io, ax)


def test_import_chunks_is_the_busiest_shard():
    assert X.import_chunks(0, 302, 2, 2) == 3  # 10 blocks: 5 per shard
    assert X.import_chunks(32, 302, 2, 2) == 3  # blocks 1..9: shard 1 owns 5, shard 0 owns 4 (+ 1 all-NULL chunk)
    assert X.import_chunks(0, 1, 2, 64) == 1 and X.import_chunks(0, 64 * 32 * 2, 2, 64) == 1
    assert X.import_chunks(0, 64 * 32 * 2 + 1, 2, 64) == 2 and X.import_chunks(0, 100, 1, 2) == 2


@pytest.mark.parametrize("t", range(TP))
@pytest.mark.parametrize("per_step, chunk", [(2, 64), (2, 2), (1, 2)])
def test_staged_import_is_import_record_bitwise(t, per_step, chunk):
    """ImportStager (the decode pool's async hand-off): rounds of chunk puts through staging buffers, then the open keys
    and the state, leave every pool of the importing engine bit for bit as import_record does (the NULL block too), with
    the same bookkeeping, and the next chunk on the imported request matches the original. Between rounds another
    request's chunk writes elsewhere (the decode steps the rounds overlap). Launches: the chunk count of the busiest
    shard, one ring_put when c1 opens a group (every core), one state put."""
    src, ra = _source(t)
    end = sum(A_CHUNKS)
    meta, arrays = X.export_record(src, ra, meta={"session": "s0", "seed": 3}, **ID)
    d1, d2 = _dest(t), _dest(t)
    o1, o2 = d1.state.allocs[0].new_request(), d2.state.allocs[0].new_request()  # a running request on each
    rd1 = X.import_record(d1, meta, arrays, group=0, **ID)
    _chunk(d1, o1, list(range(8000, 8000 + 40)), seed=60)

    def between(rnd):  # the same write into the running request on the staged engine (after the import's blocks)
        if rnd == 1:
            _chunk(d2, o2, list(range(8000, 8000 + 40)), seed=60)

    launches0 = d2.launches
    job, st, rounds = _staged_import(d2, meta, arrays, per_step=per_step, chunk=chunk, between=between)
    rd2 = job.r
    assert job.n_chunks == X.import_chunks(0, end, S, chunk) and job.open and rounds == -(-job.n_chunks // per_step)
    assert d2.launches - launches0 == job.n_chunks + 1 + 1
    assert (rd2.rid, rd2.slot, rd2.blocks) == (rd1.rid, rd1.slot, rd1.blocks)
    assert (rd2.seq_len, rd2.next_tok, rd2.ngram_ctx, rd2.drafts) == (rd1.seq_len, rd1.next_tok, rd1.ngram_ctx,
                                                                      rd1.drafts)
    _pools_equal(d1, d2, ("staged", t, per_step, chunk), null=False)
    _assert_same(_rows(src, ra, end), _rows(d2, rd2, end), ("staged vs source", t))
    assert st.staging_bytes == 2 * (per_step * st.chunk_bytes + st.final_bytes) > 0
    _next_chunk_same(src, ra, d2, rd2, ("staged next", t))


@pytest.mark.parametrize("t", range(TP))
def test_staged_delta_with_a_prefix_and_an_all_null_chunk(t):
    """A delta [32, 302) on a 32-token shared prefix (the decode pool's retention hit): 9 blocks, so at chunk 2 shard 0
    (4 blocks) runs an all-NULL third chunk to match shard 1 (5 blocks); the pools still match import_record's bit for
    bit."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK as SB

    src, ra = _source(t)
    end = sum(A_CHUNKS)
    m_full, a_full = X.export_record(src, ra, **ID)
    m_d, a_d = X.export_record(src, ra, c0=32, **ID)
    engines = []
    for staged in (False, True):
        d = _dest(t)
        base = X.import_record(d, m_full, a_full, group=0, rid=900, **ID)  # holds block 0 (positions 0..31)
        pre = SimpleNamespace(depth=SB, blocks=base.blocks[:1], ngram_ctx=[1030, 1031])
        if staged:
            job, _, _ = _staged_import(d, m_d, a_d, per_step=2, chunk=2, prefix=pre, rid=901)
            r = job.r
            assert job.n_chunks == 3 and len(job.local) == (5 if t % S == 1 else 4)
        else:
            r = X.import_record(d, m_d, a_d, group=0, rid=901, prefix=pre, **ID)
        engines.append((d, r))
    (d1, r1), (d2, r2) = engines
    assert r1.blocks == r2.blocks and r1.blocks[0] == engines[0][0].state.allocs[0].requests[900].blocks[0]
    _pools_equal(d1, d2, ("delta", t))
    _assert_same(_rows(d1, r1, end), _rows(d2, r2, end), ("delta rows", t))


def test_staged_import_of_another_group_is_bookkeeping_only():
    src, ra = _source(0)
    meta, arrays = X.export_record(src, ra, **ID)
    other = _shell(0, own=1)
    st = X.ImportStager(other, 2, **ID)
    job = st.begin(dict(meta, tp_rank=None), None, 0)
    assert not job.own and job.local is None and job.r.seq_len == sum(A_CHUNKS) and job.n_chunks == 1
    assert other.launches == 0


D128 = gdn_ops.GDNDims(hidden=H, hk=2, hv=6, dk=128, dv=128, kconv=4)  # G1's 128-wide heads (decode_pd.g1_perm_of)


def _g1_shell(t: int, decode: bool):
    """An engine shell with 128-wide GDN heads; decode: the P/D decode engine's state pools (plan 46's G1 window and
    pending record per GDN layer; the PLE window, mtp_k 2: 9 + 3 PLE rows), filled with stale values."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    e = _shell(t)
    g = torch.Generator().manual_seed(31 + t + 10 * decode)
    pools = e.state.pools
    for i in GDN_LAYERS:
        conv, ssm = gdn_ops.new_state_pools(NS, D128, "cpu", torch.float32 if i == 2 else BF)
        pools[f"gdn_conv.L{i}"], pools[f"gdn_ssm.L{i}"] = conv, ssm
        if decode:
            win, pend = DP.g1_new_pools(NS, D128, 3, "cpu", conv.dtype)
            pools[f"gdn_win.L{i}"] = torch.randn(win.shape, generator=g).to(win.dtype)
            pools[f"gdn_pend.L{i}"] = torch.randn(pend.shape, generator=g)
    if decode:
        e.ecfg = SimpleNamespace(**vars(ECFG), ple_window=True, mtp_k=2)
        pools[f"ple_conv.L{PLE_LAYER}"] = torch.randn(NS, 12, 4 * H, generator=g).to(BF)
    for k, p in pools.items():  # every state row and cache row stale / random
        for x in (p.values() if isinstance(p, dict) else [p]):
            if not k.startswith(("gdn_win", "gdn_pend", "ple_conv")) or not decode:
                x.copy_(torch.randn(x.shape, generator=g).to(x.dtype))
    return e


@pytest.mark.parametrize("t", range(TP))
def test_decode_g1_and_ple_window_import_the_prefill_record(t):
    """Plan 57's j238 (refused at ready: decode state 145 entries against the prefill's 73): a decode engine with G1
    (gdn_win / gdn_pend pools) and the PLE window (12 PLE rows against 9) reports the prefill's record geometry
    (pd_wire.geometry_from_pools with ple_window_rows: STATE_POOLS only, the PLE record rows) and imports the prefill's
    record: conv / ssm bitwise, PLE rows 0..8 the record's and 9..11 zero, each G1 window's rows 0..2 rebuilt from the
    imported conv (decode_pd.g1_window_from_conv) and its rows 3.. kept, the pending record untouched; the staged
    import (ImportStager) leaves the same pools; exported back, the state is the record's bit for bit
    (pd_rank.selftest_import's round trip)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire as W

    src = _g1_shell(t, decode=False)
    a = src.state.allocs[0]
    r = a.new_request()
    a.ensure_blocks(r, 98)
    a.advance(r, list(range(1000, 1098)))
    r.next_tok = 4242
    meta, arrays = X.export_record(src, r, **ID)
    dsts = [_g1_shell(t, decode=True) for _ in range(2)]
    pg, dg = W.geometry(src), W.geometry(dsts[0])
    assert (pg["kv_layers"], pg["kv_shards"], pg["state"]) == (dg["kv_layers"], dg["kv_shards"], dg["state"])
    assert W.geometry_from_pools(dsts[0].state.pools, S)["state"][-1][1] == [12, 4 * H]  # the pool's PLE rows
    lay = X.record_layers(dsts[0])
    assert PR.check(meta, arrays, **lay) == []
    before = {k: p.clone() for k, p in dsts[0].state.pools.items() if not isinstance(p, dict)}
    for d in dsts:
        d.state.allocs[0].new_request()  # another request first: another slot
    rd = X.import_record(dsts[0], meta, arrays, group=0, **ID)
    job, _, _ = _staged_import(dsts[1], meta, arrays, per_step=2, chunk=2)
    assert job.r.slot == rd.slot != r.slot
    _pools_equal(dsts[0], dsts[1], ("staged", t), null=False)  # padding chunks write zeros into block 0
    p = dsts[0].state.pools
    for i in GDN_LAYERS:
        for f in ("conv", "ssm"):
            assert torch.equal(p[f"gdn_{f}.L{i}"][rd.slot], src.state.pools[f"gdn_{f}.L{i}"][r.slot]), (t, i, f)
        win = before[f"gdn_win.L{i}"].clone()
        conv = p[f"gdn_conv.L{i}"]
        DP.g1_window_from_conv(win, conv, torch.tensor([rd.slot]), DP.g1_perm_of(conv, p[f"gdn_ssm.L{i}"]))
        assert torch.equal(p[f"gdn_win.L{i}"], win) and not torch.equal(win, before[f"gdn_win.L{i}"]), (t, i)
        assert torch.equal(p[f"gdn_pend.L{i}"], before[f"gdn_pend.L{i}"]), (t, i)
    ple = p[f"ple_conv.L{PLE_LAYER}"]
    assert torch.equal(ple[rd.slot, :9], src.state.pools[f"ple_conv.L{PLE_LAYER}"][r.slot])
    assert not ple[rd.slot, 9:].any()
    others = [s for s in range(NS) if s != rd.slot]
    assert torch.equal(ple[others], before[f"ple_conv.L{PLE_LAYER}"][others])
    m2, back = X.export_record(dsts[0], rd, **ID)
    st = [k for k in arrays if k.startswith(("gdn.", "ple."))]
    assert st and all(torch.equal(arrays[k], back[k]) for k in st), t
    assert PR.check(m2, back, **lay) == []


# ---- export2: the async export's readback in time-boxed pieces straight into the wire extent (pd_export.ExportPacker)
def _garbage(n: int, seed: int) -> bytearray:
    return bytearray(torch.randint(0, 256, (n,), generator=torch.Generator().manual_seed(seed),
                                   dtype=torch.uint8).numpy().tobytes())


def _packed_want(src, ra, geom, off, cap, seed):
    """pd_wire.pack of export_record's (meta, arrays) into a garbage-filled buffer (the old path's bytes)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    m, arrays = X.export_record(src, ra, meta={"session": "s0", "seed": 3}, **ID)
    buf = _garbage(off + cap, seed)
    n = pd_wire.pack(buf, off, cap, m, arrays, geom)
    return buf, n


@pytest.mark.parametrize("t", range(TP))
@pytest.mark.parametrize("budget", [0.0, 1e-4, 1.0])
def test_export_packer_is_pack_of_export_record(t, budget):
    """Plan 57 export2: an export in rounds (2-block chunks, 3 per core: 1 + 1 + the rest), each round's launched
    tensors read back by the packer in pieces of `budget` s (0: one tensor per piece; 1: a round per piece) while
    another request's chunk is written between rounds (the next step), then finish (the header last): the extent's
    bytes equal pd_wire.pack of export_record's record into the same garbage-filled buffer, padding included; no
    device output is left with the job; a piece reads at least one tensor and the pieces count the items."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    src, ra = _source(t)
    geom = pd_wire.geometry_from_pools(src.state.pools, S)
    cap = pd_wire.record_nbytes(geom, 0, ra.seq_len, t) + 4096
    off = 128
    want, n = _packed_want(src, ra, geom, off, cap, seed=t)
    buf = _garbage(off + cap, seed=t)
    b = X.export_record_begin(src, ra, meta={"session": "s0", "seed": 3}, chunks=1, chunk=2, **ID)
    pk = X.ExportPacker(src, b, buf, off, cap, geom)
    pieces = 0
    for k in (1, 5):
        while pk.piece(budget):
            pieces += 1
        pieces += 1
        assert pk.pending() == 0 and b["job"]["parts"] == []
        rb = src.state.allocs[0].new_request()
        _chunk(src, rb, list(range(7000 + k, 7000 + k + TW)), seed=93 + k)  # the next step's writes elsewhere
        X.export_more(src, b["job"], k)
    assert pk.finish() == n and b["job"] == {}
    # one tensor per piece at budget 0 but the last round's 3 (finish reads them in one piece); else one a round
    assert pk.stats["pieces"] >= (pk.stats["items"] - 2 if budget == 0.0 else 3)
    assert bytes(buf) == bytes(want)
    m2, a2 = pd_wire.unpack(buf, off)
    assert m2["c1"] == ra.seq_len and m2["session"] == "s0" and pd_wire.check(m2, a2, geom) == []


@pytest.mark.parametrize("t", [0, 1])
def test_export_packer_cancel_mid_round_leaves_no_record(t):
    """A request cancelled mid-round (its export dropped after a few pieces, as pd_prefill_sched.apply drops an export
    in flight): the extent holds no record (the prefix is written last: read_header refuses it), the packer took the
    round's device outputs off the job, and the next export into the same extent is pack's bytes exactly."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    src, ra = _source(t)
    geom = pd_wire.geometry_from_pools(src.state.pools, S)
    cap = pd_wire.record_nbytes(geom, 0, ra.seq_len, t)
    buf = _garbage(cap, seed=5)  # as _packed_want's: the header reserve past the JSON is left as it was
    b = X.export_record_begin(src, ra, chunks=1, chunk=2, **ID)
    pk = X.ExportPacker(src, b, buf, 0, cap, geom)
    assert pk.piece(0.0) and pk.piece(0.0)  # two tensors of the first round read, more launched
    assert b["job"]["parts"] == [] and pk.pending() > 0
    with pytest.raises(ValueError, match="no hand-off record"):
        pd_wire.read_header(buf, 0)
    del pk, b  # cancelled: the export is dropped with its packer
    want, n = _packed_want(src, ra, geom, 0, cap, seed=5)
    b = X.export_record_begin(src, ra, meta={"session": "s0", "seed": 3}, chunk=2, **ID)
    pk = X.ExportPacker(src, b, buf, 0, cap, geom)
    assert pk.finish() == n == cap
    assert bytes(buf) == bytes(want)


def test_export_packer_other_group_writes_nothing():
    """A rank outside the request's group: no extent work (piece False, finish None), the buffer untouched."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    other = _shell(0, own=1)
    oa = other.state.allocs[0]
    ro = oa.new_request()
    oa.ensure_blocks(ro, 302)
    ro.seq_len, ro.next_tok = 302, 4242
    geom = pd_wire.geometry_from_pools(other.state.pools, S)
    buf = _garbage(1 << 20, 3)
    keep = bytes(buf)
    pk = X.ExportPacker(other, X.export_record_begin(other, ro, **ID), buf, 0, len(buf), geom)
    assert pk.piece(1.0) is False and pk.pending() == 0 and pk.finish() is None
    assert bytes(buf) == keep and other.launches == 0


def test_export_packer_refuses_a_short_extent():
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    src, ra = _source(0)
    geom = pd_wire.geometry_from_pools(src.state.pools, S)
    n = pd_wire.record_nbytes(geom, 0, ra.seq_len, 0)
    with pytest.raises(ValueError, match="does not fit"):
        X.ExportPacker(src, X.export_record_begin(src, ra, **ID), bytearray(n), 0, n - 64, geom)
