"""Round 3 Track 3A CPU tests:
- Bulk-packed P/D H2D & D2H (EngineConfig.pd_bulk_io, set by the served deployment's pools, in the sync and the
  async hand-off: 73->2/1 state, 39->1 KV, 13->1 raw, F3 comp_slot fusion), bitwise equal to main's per-tensor regions
  (pd_bulk_io False) across FP8KV / BF16KV / mixed dtypes / retained prefixes / PLE window + TP shard / ExportPacker /
  ImportStager; main's per-tensor ExportPacker and ImportStager bitwise equal to the bulk ones.
- Prefill async export between() launch/read split + single-bulk-item-per-tick cap.
- Faster async handoff drain & arena knobs (the import chunks per step, FLASHNEXT_PD_EXPORT_MAX_CHUNKS,
  FLASHNEXT_PD_ARENA_GB=24).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as X
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire as PW
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as qsa_fpd
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service import pd_arena, pd_rank
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

ID = dict(compile_fn=lambda f: f)
F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
FP32 = torch.float32


class _CountingTensor(torch.Tensor):
    """Tensor subclass that counts `.copy_()` calls on staging buffers; all other ops unwrap cleanly to plain Tensor."""

    @staticmethod
    def __new__(cls, data, counter):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._counter = counter
        return t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, "__name__", None) == "copy_" and args and isinstance(args[0], cls):
            args[0]._counter["copies"] += 1

        def unwrap(x):
            if isinstance(x, cls):
                return x.as_subclass(torch.Tensor)
            if isinstance(x, (list, tuple)):
                return type(x)(unwrap(v) for v in x)
            return x

        return func(*unwrap(args), **{k: unwrap(v) for k, v in kwargs.items()})


def _realistic_shell(
    tp_rank: int = 0,
    *,
    n_qsa: int = 13,
    n_gdn: int = 36,
    kv_dtype=F8,
    comp_dtype=F8,
    ssm_dtype=BF16,
    conv_dtype=FP32,
    has_cs: bool = True,
    ple_window: bool = False,
    ple_tp_shard: bool = False,
    ring: int = 8,
    num_blocks: int = 32,
    num_slots: int = 8,
    max_nlb: int = 16,
    n_comp_slots: int = 6,
    pd_bulk_io: bool = False,
):
    """Compact CPU engine shell with full production layer counts (13 QSA, 36 GDN, 1 PLE = 39 KV + 13 raw + 73 state)
    using small tensor widths so tests run in milliseconds while exercising exact pool counts and dtypes. pd_bulk_io:
    EngineConfig.pd_bulk_io (False: main's per-tensor regions, in the sync and the async hand-off)."""
    tp, S = 4, 2
    ecfg = SimpleNamespace(
        tp=tp, kv_shards=S, num_blocks=num_blocks, num_slots=num_slots, snapshot_bank=0,
        slots_per_request=1, kv_sink=True, mtp_k=3 if ring == 8 else 0,
        ple_window=ple_window, ple_tp_shard=ple_tp_shard,
        decode_buckets=(4,), context_buckets=(max_nlb * S * 32,),
        impls={"qsa_decode_scores": "fused_pd_v4"} if has_cs else {},  # the 200M front: comp_slot pools
        pd_bulk_io=pd_bulk_io,
    )
    cfg = SimpleNamespace(
        eos_token_id=0, ngram_size=3, hc_count=4,
        gdn_num_k_heads=16, gdn_num_v_heads=48, gdn_k_dim=4, gdn_v_dim=4,
    )
    pools = {}
    for idx in range(n_qsa):
        name = f"qsa_cache.L{idx * 4 + 3}" if idx < n_qsa - 1 else "qsa_cache.Lmtp"
        c = {
            "k": torch.zeros(num_blocks, 32, 1, 8, dtype=kv_dtype),
            "v": torch.zeros(num_blocks, 32, 1, 8, dtype=kv_dtype),
            "comp": torch.zeros(num_blocks, 8, 8, dtype=comp_dtype),
            "raw": torch.zeros(num_blocks, ring, 8, dtype=BF16),
        }
        if has_cs:
            c["comp_slot"] = torch.zeros(n_comp_slots, max_nlb, 8, 8, dtype=comp_dtype)
        pools[name] = c
    for idx in range(n_gdn):
        L = f"L{idx + (idx // 3)}"  # 36 distinct GDN layer indices
        pools[f"gdn_conv.{L}"] = torch.zeros(num_slots, 4, 3, dtype=conv_dtype)
        pools[f"gdn_ssm.{L}"] = torch.zeros(num_slots, 2, 4, 4, dtype=ssm_dtype)
    ple_rows = 9 + (4 if ple_window else 0)
    ple_cols = 8 if ple_tp_shard else 32
    pools["ple_conv.L0"] = torch.zeros(num_slots, ple_rows, ple_cols, dtype=BF16)

    allocs = [Alloc(ecfg, cfg, g) for g in range(2)]
    if has_cs:
        for a in allocs:
            a.comp_slots = n_comp_slots
            a.free_comp_slots = list(range(1, n_comp_slots))
    eng = SimpleNamespace(
        ecfg=ecfg, cfg=cfg, rank=tp_rank, tp_rank=tp_rank, world=8, n_groups=2, own=0,
        kv_shards=S, kv_shard=tp_rank % S, state=SimpleNamespace(pools=pools, allocs=allocs),
        _h2d=lambda t: t, launches=0,
    )
    return eng


def _fill_request_data(eng, r, seed: int = 17):
    """Populate deterministic finite values into request `r`'s owned blocks and state slot."""
    gen = torch.Generator().manual_seed(seed)
    pools, S, s = eng.state.pools, eng.kv_shards, eng.kv_shard
    j1 = -(-r.seq_len // X.BLOCK)
    own = X._own_blocks(0, j1, S, s)
    for k, c in pools.items():
        if not k.startswith("qsa_cache."):
            continue
        for j in own:
            lb = r.blocks[j] // S
            for kind in ("k", "v", "comp", "raw"):
                t = c[kind]
                vals = ((torch.rand(t.shape[1:], generator=gen) - 0.5) * 4.0).to(t.dtype)
                t[lb] = vals
            if "comp_slot" in c and r.comp_slot:
                c["comp_slot"][r.comp_slot, j // S] = c["comp"][lb]
    for k in X._state_keys(pools):
        t = pools[k]
        vals = ((torch.rand(t.shape[1:], generator=gen) - 0.5) * 4.0).to(t.dtype)
        t[r.slot] = vals


def _equal_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, a.dtype, b.shape, b.dtype)
    if a.numel() == 0:
        return True
    return bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                            b.contiguous().reshape(-1).view(torch.uint8)))


def _assert_pools_equal(e1, e2, *, check_cs: bool = True):
    p1, p2 = e1.state.pools, e2.state.pools
    assert p1.keys() == p2.keys()
    for k in p1:
        if k.startswith("qsa_cache."):
            kinds = ("k", "v", "comp", "raw") + (("comp_slot",) if check_cs and "comp_slot" in p1[k] else ())
            for kind in kinds:
                assert _equal_bits(p1[k][kind], p2[k][kind]), (k, kind)
        else:
            assert _equal_bits(p1[k], p2[k]), k


# --------------------------------------------------------------------------- 1. The field, copy counts and parity
def _spy_compile(calls: list):
    """A compile_fn whose regions log each call by the function's name (main's per-tensor regions or the bulk ones)."""

    def compile_fn(f):
        def region(*args):
            calls.append(f.__name__)
            return f(*args)

        return region

    return compile_fn


def _counting_h2d(eng) -> list:
    """Count the engine's host -> device copies (Engine._h2d: the sync hand-off's index rows and payload)."""
    n = [0]

    def h2d(t):
        n[0] += 1
        return t

    eng._h2d = h2d
    return n


def _import_sync(dst, meta, arr, rid: int, *, prefix=None, chunk: int = 2, compile_fn=ID["compile_fn"]):
    """import_record's sync import in `chunk`-block launches (main's per-tensor regions, or the bulk ones with
    pd_bulk_io)."""
    rec = X.record_internal(dst, meta, arr, group=0, compile_fn=compile_fn)
    return X.import_request(dst, rec, group=0, rid=rid, prefix=prefix, compile_fn=compile_fn, chunk=chunk)


def test_bulk_io_off_runs_mains_per_tensor_regions_and_on_the_bulk_ones():
    """EngineConfig.pd_bulk_io False (every profile but the served deployment's pools; AGENTX_PD16's hand-off): the sync
    export and import launch main's per-tensor regions only (rows_take / ring_take, rows_put / ring_put); True (the
    served deployment's pools): the bulk regions only. The records and the imported pools are bitwise the same."""
    src = {b: _realistic_shell(1, n_qsa=4, n_gdn=6, has_cs=False, ring=4, pd_bulk_io=b) for b in (False, True)}
    recs, dsts = {}, {}
    for b, sh in src.items():
        r = sh.state.allocs[0].new_request(rid=5)
        sh.state.allocs[0].ensure_blocks(r, 302)  # shard 1: 5 own blocks (1 chunk), the open group's 2 raw keys
        r.seq_len, r.next_tok, r.drafts = 302, 7, [1]
        _fill_request_data(sh, r, seed=55)
        calls = []
        recs[b] = X.export_record(sh, r, 0, None, compile_fn=_spy_compile(calls)), calls
        dst = _realistic_shell(1, n_qsa=4, n_gdn=6, has_cs=False, ring=8, pd_bulk_io=b)
        icalls = []
        _import_sync(dst, *recs[b][0], rid=5, chunk=X.CHUNK, compile_fn=_spy_compile(icalls))
        dsts[b] = dst, icalls
    assert recs[False][1] == ["rows_take", "ring_take", "rows_take"]  # KV chunk, open keys, state: main's regions
    assert dsts[False][1] == ["rows_put", "ring_put", "rows_put"]
    assert recs[True][1] == ["rows_take_bulk", "ring_take_bulk", "state_take_bulk"]
    assert dsts[True][1] == ["rows_put_bulk", "ring_put_bulk", "state_put_bulk"]
    (m0, a0), (m1, a1) = recs[False][0], recs[True][0]
    assert m0 == m1 and a0.keys() == a1.keys()
    for k in a0:
        assert _equal_bits(a0[k], a1[k]), k
    _assert_pools_equal(dsts[False][0], dsts[True][0])


@pytest.mark.parametrize("conv_dtype, want_st_groups", [(FP32, 2), (BF16, 1)])
@pytest.mark.parametrize("has_cs", [True, False])
def test_bulk_import_copy_counts_and_bitwise_parity_full_layers(conv_dtype, want_st_groups, has_cs):
    """Full 13-QSA + 36-GDN + 1-PLE FP8KV shell, a record of 2 KV chunks (4 own blocks), the open keys and the state:
    - main's per-tensor import (pd_bulk_io False) takes 173 H2D copies with F3 comp_slot and an fp32 conv (169
      without comp_slot): per chunk 1 index + 39 rows (+ 2 comp_slot index rows), the open keys 2 + 13, the state
      1 + 73;
    - the bulk import (pd_bulk_io True) and the async hand-off's ImportStager take 9 (8 with a uniform state dtype):
      per chunk 1 flat + 1 index, the open keys 1 + 1, the state 1 + 2 (1 + 1);
    - the fused rows_put_cs_bulk halves the chunk launches with comp_slot (2 -> 1);
    - main's per-tensor ImportStager (pd_bulk_io False) launches what main's per-tensor import does;
    - every pool (the NULL block 0 and comp_slot included) bitwise the same after each, and the export bitwise the same
      from either path."""
    c1 = 222  # 7 blocks: shard 0 owns 0, 2, 4, 6 (2 chunks of 2); the open group (220, 221) is in block 6
    srcs = {}
    for b in (False, True):
        sh = _realistic_shell(0, conv_dtype=conv_dtype, has_cs=False, ring=4, pd_bulk_io=b)
        r = sh.state.allocs[0].new_request(rid=10)
        sh.state.allocs[0].ensure_blocks(r, c1)
        r.seq_len, r.next_tok, r.drafts = c1, 42, [7]
        _fill_request_data(sh, r, seed=101)
        srcs[b] = X.export_record(sh, r, 0, {"session": "s0"}, **ID)
    (meta, arr), (meta_b, arr_b) = srcs[False], srcs[True]
    assert meta == meta_b and arr.keys() == arr_b.keys()
    for k in arr:
        assert _equal_bits(arr[k], arr_b[k]), f"export_record differs in {k}"

    def dst_shell(b: bool):
        return _realistic_shell(0, conv_dtype=conv_dtype, has_cs=has_cs, ple_window=True, ple_tp_shard=True, ring=8,
                                pd_bulk_io=b)

    sync = {}
    for b in (False, True):  # main's per-tensor import, the bulk import
        dst = dst_shell(b)
        n = _counting_h2d(dst)
        _import_sync(dst, meta, arr, rid=10)
        sync[b] = dst, n[0], dst.launches

    dst = dst_shell(True)  # the async hand-off's bulk ImportStager
    st = X.ImportStager(dst, per_step=2, chunk=2, **ID)
    assert st.bulk
    counter = {"copies": 0}
    for s in st.sets:  # every device staging tensor counts its H2D .copy_() calls
        for ch in s["chunks"]:
            ch["idx"] = _CountingTensor(ch["idx"], counter)
            ch["flats"] = [_CountingTensor(t, counter) for t in ch["flats"]]
        fin = s["fin"]
        fin["dst"] = _CountingTensor(fin["dst"], counter)
        fin["st_flats"] = [_CountingTensor(t, counter) for t in fin["st_flats"]]
        fin["blk_slot"] = _CountingTensor(fin["blk_slot"], counter)
        fin["raw_flats"] = [_CountingTensor(t, counter) for t in fin["raw_flats"]]
    job = st.begin(meta, arr, group=0, rid=10)
    assert job.n_chunks == 2
    st.issue([(job, 0), (job, 1)], [], parity=0)  # round 0: the 2 KV chunks
    r0 = counter["copies"], dst.launches
    st.issue([], [job], parity=1)  # round 1: the final (the open keys and the state)
    r1 = counter["copies"] - r0[0], dst.launches - r0[1]

    for b in (False, True):
        _assert_pools_equal(sync[b][0], dst, check_cs=has_cs)
    cs = 2 if has_cs else 0
    assert sync[False][1] == 2 * (1 + 39 + cs) + (2 + 13) + (1 + 73) == (173 if has_cs else 169)
    assert sync[True][1] == 2 * (1 + 1) + (1 + 1) + (1 + want_st_groups) == 7 + want_st_groups
    assert (r0[0], r1[0]) == (4, 3 + want_st_groups)  # the staged rounds: the bulk import's copies
    if has_cs and want_st_groups == 2:
        assert (sync[False][1], r0[0] + r1[0]) == (173, 9)
    assert sync[False][2] == 2 * (1 + cs // 2) + 2  # per chunk rows_put (+ comp_slot_put); ring_put, the state put
    assert sync[True][2] == 2 + 2 and (r0[1], r1[1]) == (2, 2)

    dpt = dst_shell(False)  # main's per-tensor ImportStager: the same rounds
    spt = X.ImportStager(dpt, per_step=2, chunk=2, **ID)
    assert not spt.bulk and "rows" in spt.sets[0]["chunks"][0]
    jpt = spt.begin(meta, arr, group=0, rid=10)
    spt.issue([(jpt, 0), (jpt, 1)], [], parity=0)
    spt.issue([], [jpt], parity=1)
    _assert_pools_equal(sync[False][0], dpt, check_cs=has_cs)
    assert dpt.launches == sync[False][2]


@pytest.mark.parametrize("kv_dtype, comp_dtype, want_kv_groups", [(F8, F8, 1), (F8, BF16, 2), (BF16, BF16, 1)])
def test_bulk_import_retained_prefix_and_mixed_kv_dtypes(kv_dtype, comp_dtype, want_kv_groups):
    """Retained-prefix delta [64, 302) with the F3 comp_slot D2D prefix fill (ImportStager: `n_pre_chunks > 0`; main's
    import: sync_comp_slot_from_paged), all-NULL shard chunks, and both uniform (FP8 / BF16: 39 -> 1) and mixed (FP8 KV
    + BF16 comp: 39 -> 2) dtypes: the staged bulk import and main's per-tensor staged import (comp_slot filled for the
    prefix, a comp_slot put after each chunk's put) equal main's per-tensor import bitwise."""
    for tp_rank in (0, 1):  # both KV shards (shard 0 owns 1 prefix blk + 4 delta blks; shard 1 owns 1 + 4; open key on shard 1)
        src = _realistic_shell(tp_rank, n_qsa=4, n_gdn=6, kv_dtype=kv_dtype, comp_dtype=comp_dtype,
                               has_cs=False, ring=4)
        r_src = src.state.allocs[0].new_request(rid=20)
        c0, c1 = 64, 302
        src.state.allocs[0].ensure_blocks(r_src, c1)
        r_src.seq_len, r_src.next_tok, r_src.drafts = c1, 11, [3]
        _fill_request_data(src, r_src, seed=200 + tp_rank)
        meta, arr = X.export_record(src, r_src, c0, None, **ID)

        def dst_with_prefix(bulk: bool = False):
            dst = _realistic_shell(tp_rank, n_qsa=4, n_gdn=6, kv_dtype=kv_dtype, comp_dtype=comp_dtype,
                                   has_cs=True, ple_window=True, ring=8, pd_bulk_io=bulk)
            # Pre-populate prefix blocks [0, 64) in dst (2 logical blocks: j=0 on shard 0, j=1 on shard 1)
            r_pre = dst.state.allocs[0].new_request(rid=1)
            dst.state.allocs[0].ensure_blocks(r_pre, c0)
            r_pre.seq_len = c0
            _fill_request_data(dst, r_pre, seed=200 + tp_rank)
            prefix = SimpleNamespace(depth=c0, blocks=list(r_pre.blocks), ngram_ctx=[0, 0])
            dst.state.allocs[0].incref(prefix.blocks)
            dst.state.allocs[0].release(r_pre)
            return dst, prefix

        d_main, prefix = dst_with_prefix()
        _import_sync(d_main, meta, arr, rid=20, prefix=prefix)

        d_bulk, prefix = dst_with_prefix(True)
        st = X.ImportStager(d_bulk, per_step=4, chunk=2, **ID)
        assert len(st.kv_plan) == want_kv_groups
        job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
        assert job.n_pre_chunks == 1 and job.n_chunks == 1 + X.import_chunks(c0, c1, 2, 2)
        work0 = [(job, c) for c in range(min(2, job.n_chunks))]  # across 2 parity rounds
        work1 = [(job, c) for c in range(len(work0), job.n_chunks)]
        st.issue(work0, [], parity=0)
        st.issue(work1, [job], parity=1)
        r_bulk = job.r
        _assert_pools_equal(d_main, d_bulk, check_cs=True)
        # comp_slot holds BOTH the retained prefix block AND all delta blocks bitwise matching the paged comp
        S = d_bulk.kv_shards
        for k, c in d_bulk.state.pools.items():
            if not k.startswith("qsa_cache."):
                continue
            for j in X._own_blocks(0, -(-c1 // X.BLOCK), S, d_bulk.kv_shard):
                assert _equal_bits(c["comp_slot"][r_bulk.comp_slot, j // S], c["comp"][r_bulk.blocks[j] // S])

        d_pt, prefix = dst_with_prefix()  # main's per-tensor ImportStager
        st = X.ImportStager(d_pt, per_step=4, chunk=2, **ID)
        job = st.begin(meta, arr, group=0, rid=20, prefix=prefix)
        assert not st.bulk and job.n_pre_chunks == 1
        st.issue([(job, c) for c in range(min(2, job.n_chunks))], [], parity=0)
        st.issue([(job, c) for c in range(min(2, job.n_chunks), job.n_chunks)], [job], parity=1)
        _assert_pools_equal(d_main, d_pt, check_cs=True)


@pytest.mark.parametrize("budget", [1e-9, 0.004, float("inf")])
def test_export_packer_bitwise_item_count_and_one_item_per_finite_piece(budget):
    """Full 13-QSA + 36-GDN + 1-PLE FP8KV shell:
    - ExportPacker's wire bytes equal pd_wire.pack of main's per-tensor export_record (pd_bulk_io False) and of the
      bulk one, bitwise.
    - Items: 1 per KV chunk + 1 raw + 2 state (instead of 39 per chunk + 13 + 73 tensors).
    - A finite-budget piece() reads exactly 1 bulk item per call (never a multi-chunk burst).
    - The reused per-engine host landing buffers (_pd_hbufs) stay bounded (<= 2 per key).
    - Main's per-tensor packer (pd_bulk_io False): 39 items a chunk, 13 raw, 73 state, the same wire bytes."""
    src = _realistic_shell(1, has_cs=False, ring=4, num_blocks=64)  # shard 1 owns block 9 (open keys of c1=302)
    r = src.state.allocs[0].new_request(rid=30)
    c0, c1 = 0, 302  # 5 owned blocks on shard 1; chunk=2 -> 3 KV chunks
    src.state.allocs[0].ensure_blocks(r, c1)
    r.seq_len, r.next_tok, r.drafts = c1, 5, [9]
    _fill_request_data(src, r, seed=303)
    geom = PW.geometry_from_pools(src.state.pools, 2)
    nb = PW.record_nbytes(geom, c0, c1, src.tp_rank)

    want = []
    for b in (False, True):
        src.ecfg.pd_bulk_io = b
        m, a = X.export_record(src, r, c0, {"session": "p"}, **ID)
        buf = bytearray(nb)
        PW.pack(buf, 0, nb, m, a, geom)
        want.append(bytes(buf))
    assert want[0] == want[1]

    buf = bytearray(nb)
    src.ecfg.pd_bulk_io = True
    b = X.export_record_begin(src, r, c0, {"session": "p"}, chunk=2, chunks=3, **ID)
    pk = X.ExportPacker(src, b, buf, 0, nb, geom, tick=0)
    assert pk.bulk
    per_call = []
    while pk.ready():
        i0 = pk.stats["items"]
        pk.piece(budget, 0)
        per_call.append(pk.stats["items"] - i0)
    assert pk.finish() == nb
    m_got, a_got = PW.unpack(bytes(buf), 0)
    m_want, a_want = PW.unpack(want[0], 0)
    assert m_got == m_want and a_got.keys() == a_want.keys()
    for k in a_want:
        assert _equal_bits(a_got[k], a_want[k]), f"ExportPacker differs in {k}"
    assert pk.stats["items"] == 3 + 1 + 2 == 6  # 3 chunks x 1 KV group + 1 raw + 2 state (fp32 conv, bf16)
    assert per_call == ([1] * 6 if budget < float("inf") else [6])
    assert all(len(v) <= 2 for v in src._pd_hbufs.values())

    src.ecfg.pd_bulk_io = False  # main's per-tensor gathers and items
    buf = bytearray(nb)
    b = X.export_record_begin(src, r, c0, {"session": "p"}, chunk=2, chunks=3, **ID)
    pk = X.ExportPacker(src, b, buf, 0, nb, geom, tick=0)
    assert not pk.bulk
    while pk.ready():
        pk.piece(budget, 0)
    assert pk.finish() == nb
    m_got, a_got = PW.unpack(bytes(buf), 0)
    assert m_got == m_want and a_got.keys() == a_want.keys()
    for k in a_want:
        assert _equal_bits(a_got[k], a_want[k]), f"the per-tensor ExportPacker differs in {k}"
    assert pk.stats["items"] == 3 * 39 + 13 + 73


@pytest.mark.parametrize("bulk", [False, True])
def test_export_read_idempotent_across_rounds(bulk):
    """export_begin / export_more / export_read / export_finish (main's per-tensor gathers, or the bulk ones with
    pd_bulk_io) across several rounds equal main's per-tensor export_request bitwise, also when export_read is called
    again with nothing new launched."""
    src = _realistic_shell(1, n_qsa=4, n_gdn=6, has_cs=False, ring=4)
    r = src.state.allocs[0].new_request(rid=40)
    c1 = 302
    src.state.allocs[0].ensure_blocks(r, c1)
    r.seq_len, r.next_tok, r.drafts = c1, 3, [4]
    _fill_request_data(src, r, seed=404)

    want = X.export_request(src, r, 0, **ID)  # pd_bulk_io False: main's per-tensor regions
    src.ecfg.pd_bulk_io = bulk
    job = X.export_begin(src, r, 0, chunk=2, chunks=1, **ID)
    assert job["bulk"] is bulk
    X.export_read(job)
    X.export_read(job)  # second read with no new chunks must be a clean no-op
    X.export_more(src, job, 1)
    X.export_read(job)
    X.export_more(src, job, 5)
    got = X.export_finish(job)
    assert got["meta"] == want["meta"]
    for L in want["kv"]:
        for k in want["kv"][L]:
            assert _equal_bits(want["kv"][L][k], got["kv"][L][k])
    for L in want["open_keys"]:
        for k in want["open_keys"][L]:
            assert _equal_bits(want["open_keys"][L][k], got["open_keys"][L][k])
    for sec in ("gdn", "ple"):
        for L in want[sec]:
            for k in want[sec][L]:
                assert _equal_bits(want[sec][L][k], got[sec][L][k])


# --------------------------------------------------------------------------- 2. Prefill _xpiece starvation fix
def test_prefill_xpiece_separates_launch_and_sync_bulk_read_ticks():
    """Verify PDPrefillScheduler._xpiece: launch ticks (_xlaunch_one=True) perform ZERO synchronous D2H reads
    (preventing L3..L15 NeuronCore starvation), and subsequent read ticks read at most 1 bulk item per tick even with
    2 exports ready."""
    events = []

    class FakeBulkPacker:
        bulk = True

        def __init__(self, eid, n_items):
            self.eid = eid
            self.left = n_items

        def pending(self):
            return self.left

    class FakeAX:
        def ready(self, b, upto):
            return b["packer"].left > 0

        def piece(self, b, budget_s, upto):
            b["packer"].left -= 1
            events.append(("read", b["packer"].eid))
            return b["packer"].left > 0

    class DummySched:
        _xpiece = PDPrefillScheduler._xpiece
        _xread = PDPrefillScheduler._xread
        _xpending = PDPrefillScheduler._xpending
        _xbusy = PDPrefillScheduler._xbusy

        def __init__(self):
            self.exporter_async = FakeAX()
            self.eng = SimpleNamespace(prefill_wait_lag=4)
            self._xtick = 0
            self._xstart = 0
            self._xc = {"read_s": 0.0}
            self._launches_left = 2

        def _xlaunch_one(self, begun):
            if self._launches_left > 0:
                self._launches_left -= 1
                events.append(("launch", self._xtick))
                return True
            return False

        def _xfinish(self, begun):
            pass

    begun = [
        SimpleNamespace(local=True, fresh=False, todo=0, b={"packer": FakeBulkPacker("e0", 2)}),
        SimpleNamespace(local=True, fresh=False, todo=0, b={"packer": FakeBulkPacker("e1", 2)}),
    ]
    # 2 launch ticks do ZERO reads; next 4 ticks do 1 bulk read each
    s = DummySched()
    for _ in range(6):
        s._xpiece(begun, 0.004)
    assert events == [
        ("launch", 1),
        ("launch", 2),
        ("read", "e0"),
        ("read", "e0"),
        ("read", "e1"),
        ("read", "e1"),
    ]


def test_async_handoff_env_knobs(monkeypatch):
    """The import chunks per step, FLASHNEXT_PD_EXPORT_MAX_CHUNKS, FLASHNEXT_PD_ARENA_GB=24."""
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)  # the profiles' cores (another test may set it)
    # the import chunks per chip and decode step: IMPORT_CHUNKS_PER_STEP (2) by default, the decode pool profile's
    # import_chunks_per_step otherwise (pd_rank.serve_pd; the served 200M pool imports 4)
    sh = _realistic_shell(0, n_qsa=2, n_gdn=2)
    sh.import_stager = lambda per_step: X.ImportStager(sh, per_step, **ID)
    io = SimpleNamespace(eng=sh, S=2, counters={})
    assert pd_rank.AsyncImport(io).per_step == pd_rank.IMPORT_CHUNKS_PER_STEP == 2
    aimp = pd_rank.AsyncImport(io, per_step=6)
    assert aimp.per_step == 6 and len(aimp.st.sets[0]["chunks"]) == 6
    assert PROFILES["PD_DECODE_8C"].import_chunks_per_step == 2
    assert PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"].import_chunks_per_step == 4

    # FLASHNEXT_PD_EXPORT_MAX_CHUNKS
    monkeypatch.delenv(pd_rank.EXPORT_MAX_CHUNKS_ENV, raising=False)
    assert pd_rank.export_max_chunks() == 21
    assert pd_rank.export_max_chunks({pd_rank.EXPORT_MAX_CHUNKS_ENV: "28"}) == 28
    with pytest.raises(ValueError):
        pd_rank.export_max_chunks({pd_rank.EXPORT_MAX_CHUNKS_ENV: "0"})
    monkeypatch.setenv(pd_rank.EXPORT_MAX_CHUNKS_ENV, "28")
    aexp = pd_rank.AsyncExport(io)
    assert aexp.max_chunks == 28

    # FLASHNEXT_PD_ARENA_GB=24 cleanly flows through pd_arena, profiles.config_json, and host_budget.guard
    P = PROFILES["AGENTX_PD16_200M_B24_K3_V2"]
    monkeypatch.delenv(pd_arena.ARENA_ENV, raising=False)
    assert P.config_json()["arena_bytes"] == 16 * 10**9
    monkeypatch.setenv(pd_arena.ARENA_ENV, "24")
    ab24 = pd_arena.arena_bytes(P)
    assert ab24 == (24 * 10**9) // pd_arena.UNIT * pd_arena.UNIT
    assert P.config_json()["arena_bytes"] == ab24
    # Verify host_budget.guard stays safely under 1,340 GB with 4 x 24 GB arenas
    g = HB.guard(260 * 10**9, arenas=4 * ab24, tier_ranks=32, unit_bytes=226_304,
                 reservation=36 << 30, state_units=64, reserve=85 * 10**9)
    assert g["peak_private"] <= 1340 * 10**9 and g["cap_units"] > 2 * 64 + 2


# --------------------------------------------------------------------------- 3. Decode B=32 K=3 profiles, HBM & CLI
# --------------------------------------------------------------------------- 4. Async HostPlane pack, fused G1 final,
#                                                                                retire sync & PLE backoff
def _add_g1_win_pools(eng, n_gdn: int = 36):
    """Attach `gdn_win.*` pools to `_realistic_shell` (matching decode G1 layout: [num_slots, 3 + L, C] bf16)."""
    pools = eng.state.pools
    L = eng.ecfg.mtp_k + 1
    for k in list(pools):
        if k.startswith("gdn_conv."):
            layer = k[len("gdn_conv."):]
            c = pools[k]
            pools[f"gdn_win.{layer}"] = torch.zeros(c.shape[0], 3 + L, c.shape[1], dtype=BF16)


def test_import_stager_async_pack_bitwise_parity_hits_and_cancel_fallback(monkeypatch):
    """ImportStager's background HostPlane pre-pack (`prefetch`):
    - The worker pre-packs the next step's round into the idle host slot `step % 3` while the device staging stays 2
      sets (0 extra HBM).
    - 4 consecutive rounds (host slots 0 -> 1 -> 2 -> 0) leave the pools bitwise as main's per-tensor import of the
      same records, with or without the pre-pack.
    - With the pre-pack, `issue()` packs nothing on the main thread (`pack_stats["hits"] == 4`).
    - A cancel / key mismatch between prefetch and issue awaits the in-flight job and packs on the main thread.
    - Main's per-tensor ImportStager (pd_bulk_io False) packs nothing ahead (prefetch does nothing) and leaves the
      same pools."""
    import threading

    # Build a 9-owned-block request (chunk=2 -> 5 chunks -> 3 rounds at per_step=2, plus a 2nd request for 4th round)
    src = _realistic_shell(0, n_qsa=13, n_gdn=36, has_cs=False, ring=4, num_blocks=64)
    r1 = src.state.allocs[0].new_request(rid=50)
    r2 = src.state.allocs[0].new_request(rid=51)
    c1_a, c1_b = 558, 174  # 18 blocks (9 owned -> 5 chunks), 6 blocks (3 owned -> 2 chunks)
    src.state.allocs[0].ensure_blocks(r1, c1_a)
    src.state.allocs[0].ensure_blocks(r2, c1_b)
    r1.seq_len, r1.next_tok, r1.drafts = c1_a, 11, [2]
    r2.seq_len, r2.next_tok, r2.drafts = c1_b, 22, [3]
    _fill_request_data(src, r1, seed=501)
    _fill_request_data(src, r2, seed=502)
    m1, a1 = X.export_record(src, r1, 0, {"session": "a"}, **ID)
    m2, a2 = X.export_record(src, r2, 0, {"session": "b"}, **ID)

    def dst_shell(bulk: bool = True):
        return _realistic_shell(0, n_qsa=13, n_gdn=36, has_cs=True, ple_window=True, ple_tp_shard=True, ring=8,
                                num_blocks=64, max_nlb=32, pd_bulk_io=bulk)

    dst_main = dst_shell(False)  # main's per-tensor import of both records, in the staged imports' order
    _import_sync(dst_main, m1, a1, rid=50)
    _import_sync(dst_main, m2, a2, rid=51)

    orig_pack = X._pack_flat_into

    def run_all(prefetch: bool, *, mismatch_last: bool = False):
        dst = dst_shell()
        st = X.ImportStager(dst, per_step=2, chunk=2, **ID)
        try:
            j1 = st.begin(m1, a1, group=0, rid=50)
            j2 = st.begin(m2, a2, group=0, rid=51)
            assert j1.n_chunks == 5 and j2.n_chunks == 2
            rounds = [
                ([(j1, 0), (j1, 1)], []),
                ([(j1, 2), (j1, 3)], []),
                ([(j1, 4)], [j1]),
                ([(j2, 0), (j2, 1)], [j2]),
            ]
            main_tid = threading.get_ident()
            main_packs = [0]
            worker_packs = [0]

            def spy_pack(*args, **kwargs):
                if threading.get_ident() == main_tid:
                    main_packs[0] += 1
                else:
                    worker_packs[0] += 1
                return orig_pack(*args, **kwargs)

            monkeypatch.setattr(X, "_pack_flat_into", spy_pack)
            if prefetch:
                # Prefetch step 0 into hslot=0
                st.prefetch(rounds[0][0], rounds[0][1], hslot=0)
            for step, (w, f) in enumerate(rounds):
                st.issue(w, f, parity=step % 2, hslot=step % 3)
                if prefetch and step + 1 < len(rounds):
                    if mismatch_last and step + 1 == len(rounds) - 1:
                        # Simulate a cancel/change between prefetch & issue: prefetch wrong chunk into next hslot
                        st.prefetch([(j2, 0)], [], hslot=(step + 1) % 3)
                    else:
                        st.prefetch(rounds[step + 1][0], rounds[step + 1][1], hslot=(step + 1) % 3)
            return dst, dict(st.pack_stats), main_packs[0], worker_packs[0]
        finally:
            monkeypatch.setattr(X, "_pack_flat_into", orig_pack)
            st.close()

    dst_sync, st_sync, main_sync, wrk_sync = run_all(False)
    dst_async, st_async, main_async, wrk_async = run_all(True)
    dst_miss, st_miss, main_miss, wrk_miss = run_all(True, mismatch_last=True)

    _assert_pools_equal(dst_main, dst_sync, check_cs=True)
    _assert_pools_equal(dst_main, dst_async, check_cs=True)
    _assert_pools_equal(dst_main, dst_miss, check_cs=True)
    # Without prefetch every pack runs on the main thread; with it 4/4 hits and no main-thread pack
    assert main_sync > 0 and wrk_sync == 0
    assert st_async["prefetches"] == 4 and st_async["hits"] == 4 and st_async["misses"] == 0
    assert main_async == 0 and wrk_async == main_sync
    # Mismatch fallback: 3 hits + 1 miss, still bitwise identical
    assert st_miss["hits"] == 3 and st_miss["misses"] == 1 and main_miss > 0

    dpt = dst_shell(False)  # main's per-tensor ImportStager: no pre-pack
    st = X.ImportStager(dpt, per_step=2, chunk=2, **ID)
    try:
        j1, j2 = st.begin(m1, a1, group=0, rid=50), st.begin(m2, a2, group=0, rid=51)
        rounds = [([(j1, 0), (j1, 1)], []), ([(j1, 2), (j1, 3)], []), ([(j1, 4)], [j1]), ([(j2, 0), (j2, 1)], [j2])]
        for step, (w, f) in enumerate(rounds):
            st.prefetch(w, f, hslot=step % 3)
            st.issue(w, f, parity=step % 2, hslot=step % 3)
        assert st.pack_stats["prefetches"] == 0 and st._plane is None
    finally:
        st.close()
    _assert_pools_equal(dst_main, dpt, check_cs=True)


@pytest.mark.parametrize("c1, want_open", [(302, True), (320, False)])
def test_final_put_g1_bulk_fuses_three_neffs_to_one_bitwise(monkeypatch, c1, want_open):
    """On decode engines with G1 (`gdn_win.*` present), the staged final `final_put_g1_bulk` fuses ring put + state put
    + g1_windows into ONE launch (main's per-tensor import and ImportStager: 3 for an open final, 2 for a 4-aligned
    one), with every pool bitwise as main's import, `gdn_win`, `gdn_conv`, `gdn_ssm`, `ple_conv`, `raw` and the NULL
    block 0 included."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    # Patch g1_perm_of for compact test conv width (C=4 -> reverse perm [3, 2, 1, 0])
    monkeypatch.setattr(DP, "g1_perm_of", lambda c, ssm: torch.arange(c.shape[1] - 1, -1, -1, dtype=torch.int64))

    src = _realistic_shell(1, n_qsa=13, n_gdn=36, has_cs=False, ring=4, num_blocks=64)
    r_src = src.state.allocs[0].new_request(rid=60)
    src.state.allocs[0].ensure_blocks(r_src, c1)
    r_src.seq_len, r_src.next_tok, r_src.drafts = c1, 17, [5]
    _fill_request_data(src, r_src, seed=601 + c1)
    meta, arr = X.export_record(src, r_src, 0, None, **ID)

    def dst_shell(bulk: bool = False):
        dst = _realistic_shell(1, n_qsa=13, n_gdn=36, has_cs=True, ple_window=True, ple_tp_shard=True, ring=8,
                               num_blocks=64, pd_bulk_io=bulk)
        _add_g1_win_pools(dst)
        # Seed rows 3.. of gdn_win with non-zero values so we verify rows 3.. are preserved exactly!
        for k, v in dst.state.pools.items():
            if k.startswith("gdn_win."):
                v[:, 3:] = 0.25
        return dst

    dst_main = dst_shell()  # main's per-tensor import: per chunk rows_put + comp_slot_put, then the final's launches
    _import_sync(dst_main, meta, arr, rid=60)
    n_chunks = -(-len(X._own_blocks(0, -(-c1 // X.BLOCK), dst_main.kv_shards, dst_main.kv_shard)) // 2)
    fin_main = dst_main.launches - 2 * n_chunks

    dst = dst_shell(True)
    st = X.ImportStager(dst, per_step=4, chunk=2, **ID)
    try:
        assert st.has_g1 is True
        job = st.begin(meta, arr, group=0, rid=60)
        assert job.open is want_open
        # Issue all KV chunks first, then final round alone so we measure exact final NEFF launch count
        for i in range(0, job.n_chunks, 4):
            w = [(job, c) for c in range(i, min(job.n_chunks, i + 4))]
            st.issue(w, [], parity=(i // 4) % 2)
        st.prefetch([], [job], hslot=2)
        l0 = dst.launches
        st.issue([], [job], parity=1, hslot=2)
        fin_bulk = dst.launches - l0
    finally:
        st.close()

    _assert_pools_equal(dst_main, dst, check_cs=True)
    assert fin_main == (3 if want_open else 2)  # ring_put (open finals) + the state put + g1_windows
    assert fin_bulk == 1

    dpt = dst_shell()  # main's per-tensor ImportStager: the final's launches as main's import
    st = X.ImportStager(dpt, per_step=4, chunk=2, **ID)
    job = st.begin(meta, arr, group=0, rid=60)
    for i in range(0, job.n_chunks, 4):
        st.issue([(job, c) for c in range(i, min(job.n_chunks, i + 4))], [], parity=(i // 4) % 2)
    l0 = dpt.launches
    st.issue([], [job], parity=1)
    assert dpt.launches - l0 == fin_main
    _assert_pools_equal(dst_main, dpt, check_cs=True)


def test_pd_decode_sched_retire_sync_and_prefetch_peek(monkeypatch):
    """Verify:
    1. `_retire()` skips the redundant 32-rank gloo barrier on normal decoded joins (`decoded=True, dead=[]`), ALWAYS
       drains+syncs on `decoded=False`, and flushes prefetch + syncs on `dead!=[ ]`.
    2. `PDDecodeScheduler._peek_next_round()` is pure read-only and accurately drives `AsyncImport.prefetch` +
       `AsyncImport.issue(..., hslot=step % 3)` with 100% background pack hits."""
    from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as PDS

    # 1. _retire barrier behavior
    syncs = [0]
    drains = [0]
    flushes = [0]
    released = []

    class DummyStager:
        def drain(self):
            drains[0] += 1

        def flush_prefetch(self):
            flushes[0] += 1

    def make_sched():
        sc = PDS.PDDecodeScheduler.__new__(PDS.PDDecodeScheduler)
        sc.sync = lambda: syncs.__setitem__(0, syncs[0] + 1)
        sc.stager = DummyStager()
        sc.dead = []
        sc.emit = None
        sc.clock = lambda: 0.0
        sc.eng = SimpleNamespace(release=lambda r: released.append(r))
        sc.samples = {"barrier_ms": [], "issue_ms": []}
        sc.async_trace = []
        sc._round = {"step": 1, "pool_bytes": 0, "own_bytes": 0, "issue_ms": 0.0, "barrier_ms": 0.0}
        return sc

    j_seq = SimpleNamespace(rid=1, chip=0, req="r1")
    d_seq = SimpleNamespace(rid=2, chip=0, req="r2")

    sc0 = make_sched()
    # Normal decoded join -> ZERO gloo sync, ZERO drain!
    sc0._retire([j_seq], [], decoded=True, dead=[], rd=dict(sc0._round))
    assert (syncs[0], drains[0], flushes[0]) == (0, 0, 0)
    # Non-decoded join -> drain + sync!
    sc0._retire([j_seq], [], decoded=False, dead=[], rd=dict(sc0._round))
    assert (syncs[0], drains[0], flushes[0]) == (1, 1, 0)
    # Decoded cancel-while-importing (`dead`) -> flush_prefetch + sync + release!
    sc0._retire([], [], decoded=True, dead=[d_seq], rd=dict(sc0._round))
    assert (syncs[0], drains[0], flushes[0]) == (2, 1, 1) and released == ["r2"]

    # 2. _peek_next_round + _prefetch_round + _prefetch_next + _issue -> 100% AsyncImport pack hits
    src = _realistic_shell(0, n_qsa=4, n_gdn=4, has_cs=False, ring=4, num_blocks=64)
    rs = src.state.allocs[0].new_request(rid=70)
    src.state.allocs[0].ensure_blocks(rs, 302)
    rs.seq_len, rs.next_tok, rs.drafts = 302, 9, [1]
    _fill_request_data(src, rs, seed=701)
    meta, arr = X.export_record(src, rs, 0, None, **ID)

    dst = _realistic_shell(0, n_qsa=4, n_gdn=4, has_cs=True, ring=8, num_blocks=64, pd_bulk_io=True)
    dst.import_stager = lambda per_step: X.ImportStager(dst, per_step, chunk=2, **ID)
    io = SimpleNamespace(eng=dst, S=2, counters={})
    aimp = pd_rank.AsyncImport(io, per_step=2)
    try:
        job = aimp.st.begin(meta, arr, group=0, rid=70)  # 5 owned blocks -> 3 chunks (2 rounds)
        sc = PDS.PDDecodeScheduler.__new__(PDS.PDDecodeScheduler)
        sc.eng = dst
        sc.G = 2
        sc.stager = aimp
        sc.step_no = 1
        sc.counters = dict(async_rounds=0, async_chunks=0, async_finals=0, async_bytes=0)
        seq = SimpleNamespace(job=job, issued=0, join_at=None)
        sc.importing = [[seq], []]

        # Peek does not mutate seq
        peek0 = sc._peek_next_round()
        assert seq.issued == 0 and seq.join_at is None
        assert len(peek0) == 1 and len(peek0[0][1]) == 2 and peek0[0][2] == []

        # Step 1: plan -> prefetch_round -> issue -> prefetch_next(2)
        rnd1 = sc._plan_round()
        sc._prefetch_round(rnd1, step_no=1)
        sc._issue(rnd1, step_no=1)
        sc._prefetch_next(step_no=2)

        # Step 2: plan -> prefetch_round (instant dedup hit!) -> issue -> prefetch_next(3)
        sc.step_no = 2
        rnd2 = sc._plan_round()
        sc._prefetch_round(rnd2, step_no=2)
        sc._issue(rnd2, step_no=2)
        sc._prefetch_next(step_no=3)

        assert aimp.st.pack_stats["prefetches"] == 2
        assert aimp.st.pack_stats["hits"] == 2 and aimp.st.pack_stats["misses"] == 0
    finally:
        aimp.close()


def test_shared_embed_publish_and_wait_backoff_smoke(tmp_path):
    """SharedEmbed._publish_and_wait handles both fast (<200us) and delayed (~5ms spill skew) TP peers cleanly."""
    import os
    import threading
    import time

    from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import SharedEmbed

    p = tmp_path / "ple_ring.bin"
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        tbl = SimpleNamespace(cfg=SimpleNamespace(ngram_size=3, heads_per_ngram=1), dim=8)
        s0 = SharedEmbed(tbl, fd, tp=2, tp_rank=0, rows=4, slots=4, wait_s=5.0, first_wait_s=5.0)
        s1 = SharedEmbed(tbl, fd, tp=2, tp_rank=1, rows=4, slots=4, wait_s=5.0, first_wait_s=5.0)

        def peer_delayed():
            time.sleep(0.005)
            s1._publish_and_wait(slot=1, seq=1)

        th = threading.Thread(target=peer_delayed)
        th.start()
        s0._publish_and_wait(slot=1, seq=1)
        th.join(timeout=5.0)
        assert not th.is_alive() and s0.last_wait_s >= 0.004
    finally:
        os.close(fd)
