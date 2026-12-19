"""CPU: the host allocator of the sharded QSA cache (engine/state.py Alloc with kv_shards = 4: per-shard free lists,
refcounted shared prefix blocks, owner-only writes), the snapshot bank handles and the slot <-> bank copies; the
sharded engine config's checks and which impl knobs the sharded QSA stages pass (engine/program.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc, Request
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

CFG = SimpleNamespace(eos_token_id=248044, ngram_size=3)


def alloc(num_blocks=9, shards=4, num_slots=32, snapshot_bank=0):
    return Alloc(SimpleNamespace(num_slots=num_slots, num_blocks=num_blocks, kv_shards=shards, slots_per_request=1,
                                 snapshot_bank=snapshot_bank), CFG)


def test_capacity_and_interleaved_free_list():
    a = alloc()
    assert a.free_counts() == [8, 8, 8, 8]
    fb = a.free_blocks
    assert len(fb) == 32 and all(b % 4 == j % 4 for j, b in enumerate(fb))
    r = Request(-1, 0, blocks=fb[:16])  # Engine.synthetic_inputs borrows free_blocks[:C // 32]
    for s in range(4):
        t = a.block_table(r, 2048, s)
        assert len(t) == 2048 // 128 and t[:4] == [b // 4 for b in fb[s:16:4]]
    # the production pool: 8,193 local blocks per rank -> 1,048,576 tokens per DP group, <= 3.94 GiB per rank
    big = alloc(num_blocks=8193)
    assert sum(big.free_counts()) * 32 == 1048576 and SH.pool_bytes(8193) <= 3.94 * 2**30


def test_ensure_blocks_owner_shards_refcounts_and_release():
    a = alloc()
    r = a.new_request(rid=1)
    a.ensure_blocks(r, 32 * 10 + 1)  # 11 logical blocks
    assert len(r.blocks) == 11 and all(b % 4 == j % 4 for j, b in enumerate(r.blocks))
    assert a.free_counts() == [5, 5, 5, 6] and all(a.refcount(b) == 1 for b in r.blocks)
    assert a.blocks_needed(11, 32 * 13) == [1, 0, 0, 1]  # logical blocks 11 (shard 3) and 12 (shard 0)
    a.assert_writable(r, 0, 32 * 11)
    a.release(r)
    assert a.free_counts() == [8, 8, 8, 8] and not a.requests and len(a.free_slots) == 31


def test_shared_prefix_is_read_only_and_freed_last():
    a = alloc()
    r1 = a.new_request(rid=1)
    a.ensure_blocks(r1, 32 * 6)
    prefix = SimpleNamespace(blocks=r1.blocks[:4], depth=128, slot=5, ngram_ctx=[7, 8])
    a.incref(prefix.blocks)  # the prefix cache's own reference
    r2 = a.new_request(rid=2, prefix=prefix)
    assert r2.seq_len == 128 and r2.ngram_ctx == [7, 8] and r2.blocks == prefix.blocks
    assert all(a.refcount(b) == 3 for b in prefix.blocks)
    with pytest.raises(AssertionError):
        a.assert_writable(r2, 100, 140)  # below the restored depth: shared blocks
    with pytest.raises(AssertionError):
        a.assert_writable(r1, 0, 32)
    a.ensure_blocks(r2, 32 * 7)
    a.assert_writable(r2, 128, 32 * 7)  # its own blocks from the restored depth on
    a.release(r1)
    a.release(r2)
    assert all(a.refcount(b) == 1 for b in prefix.blocks)
    assert a.decref(prefix.blocks) == prefix.blocks
    assert a.free_counts() == [8, 8, 8, 8]


def test_unsharded_alloc_keeps_seed_semantics():
    a = alloc(num_blocks=10, shards=1)
    assert a.free_blocks == list(range(1, 10))
    r = a.new_request()
    a.ensure_blocks(r, 70)
    assert r.blocks == [1, 2, 3] and a.block_table(r, 2048)[:4] == [1, 2, 3, 0]
    a.release(r)
    assert sorted(a.free_blocks) == list(range(1, 10))


def test_snapshot_slots():
    a = alloc(num_slots=4)
    s = a.alloc_slot()
    assert s == 1 and a.free_slots == [2, 3]
    a.free_slot(s)
    with pytest.raises(AssertionError):
        a.free_slot(s)


def test_snapshot_bank_handles():
    """Bank entries are state handles num_slots .. num_slots + B - 1, disjoint from the slots; free_slot returns
    either kind to its own free list."""
    a = alloc(num_slots=4, snapshot_bank=3)
    assert a.free_slots == [1, 2, 3] and a.free_bank == [4, 5, 6] and a.bank == 3
    h = a.alloc_bank()
    assert h == 4 and a.is_bank(h) and not a.is_bank(3) and a.free_bank == [5, 6]
    s = a.alloc_slot()
    a.free_slot(h)
    a.free_slot(s)
    assert sorted(a.free_bank) == [4, 5, 6] and sorted(a.free_slots) == [1, 2, 3]
    for bad in (h, s, 7, 0):
        with pytest.raises(AssertionError):
            a.free_slot(bad)
    assert alloc().free_bank == [] and alloc().bank == 0  # no bank by default (EngineConfig.snapshot_bank = 0)


def test_bank_copy_regions_are_bit_exact_on_cpu():
    """The slot <-> bank copy functions (compiled as one region each on device) move every pool row bit for bit."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine import state as E

    g = torch.Generator().manual_seed(0)
    pools = {"gdn_conv.L0": torch.randn(4, 1280, 3, generator=g).to(torch.bfloat16),
             "gdn_ssm.L0": torch.randn(4, 6, 128, 128, generator=g),
             "ple_conv.L1": torch.randn(4, 9, 10240, generator=g).to(torch.bfloat16)}
    bank = {k: torch.zeros((3,) + tuple(p.shape[1:]), dtype=p.dtype) for k, p in pools.items()}
    want = {k: p[2].clone() for k, p in pools.items()}
    E.slot_to_bank(pools, bank, torch.tensor([2]), torch.tensor([1]))
    for k in pools:
        p_bits = want[k].view(torch.int16) if want[k].dtype == torch.bfloat16 else want[k].view(torch.int32)
        b = bank[k][1]
        assert torch.equal(b.view(p_bits.dtype), p_bits) and not bank[k][0].any() and not bank[k][2].any()
    for p in pools.values():
        p[3].zero_()
    E.bank_to_slot(bank, pools, torch.tensor([1]), torch.tensor([3]))
    for k, p in pools.items():
        assert torch.equal(p[3], want[k]) and torch.equal(p[2], want[k])


def test_engine_config_sharded_validation():
    """kv_shards > 1 needs tp 8 x 4 shards, no MTP, and the sharded impls; the unsharded opt-ins name the layout."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig

    kw = dict(tp=8, world=32, ep=32, dp_mode="split", context_buckets=(2048, 16384), kv_shards=4)
    EngineConfig(**kw)
    EngineConfig(**kw, impls=dict(DEFAULT_IMPLS, qsa_select="torch", qsa_prefill_attn="torch"))
    for bad, match in ((dict(tp=4), "tp=8"), (dict(mtp_k=1), "mtp_k"), (dict(prefill_buckets=(64,)), "128-row"),
                       (dict(impls=dict(DEFAULT_IMPLS, qsa_select="nki_radix")), "whole KV head"),
                       (dict(impls=dict(DEFAULT_IMPLS, qsa_prefill_attn="nki_masked")), "whole KV head")):
        with pytest.raises(ValueError, match=match):
            EngineConfig(**(kw | bad))
    # kv_shards 2 at tp 4 (PD_PREFILL_4C); any other pairing is refused
    EngineConfig(**(kw | dict(tp=4, world=16, ep=16, kv_shards=2)))
    for bad in (dict(tp=8, kv_shards=2), dict(tp=4, kv_shards=3), dict(tp=2, kv_shards=1 + 1)):
        with pytest.raises(ValueError, match="kv_shards=2 at tp=4"):
            EngineConfig(**(kw | dict(world=16, ep=16) | bad))
    with pytest.raises(AssertionError, match="sample_k"):
        EngineConfig(tp=4, world=32, ep=32, mtp_k=1, sample_k=64)
    assert EngineConfig().sample_k == 0 and EngineConfig().kv_shards == 1  # profiles A / B: unchanged defaults


def test_engine_config_sharded_decode_knobs():
    """The sharded decode kernels: on through AGENTX_2CHIP_IMPLS (each knob on its own too), scores "nki" only with the
    radix select, and the decode-only select / scores knobs refused without kv_shards (the unsharded decode reads
    qsa_select / qsa_scores)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS, DEFAULT_IMPLS, EngineConfig

    kw = dict(tp=8, world=8, ep=8, context_buckets=(2048, 16384), kv_shards=4)
    assert not EngineConfig(**kw).sharded_decode_kernels
    assert EngineConfig(**kw, impls=dict(AGENTX_2CHIP_IMPLS)).sharded_decode_kernels
    for one in (dict(qsa_decode_select="radix"), dict(qsa_decode_attn="nki"),
                dict(qsa_decode_select="radix", qsa_decode_scores="nki")):
        assert EngineConfig(**kw, impls=dict(DEFAULT_IMPLS, **one)).sharded_decode_kernels, one
    for bad, match in ((dict(qsa_decode_scores="nki"), "needs qsa_decode_select='radix'"),
                       (dict(qsa_decode_select="nki_radix"), "qsa_decode_select"),
                       (dict(qsa_decode_scores="nki_fused"), "qsa_decode_scores"),
                       (dict(qsa_decode_attn="nki_masked"), "qsa_decode_attn")):
        with pytest.raises(ValueError, match=match):
            EngineConfig(**kw, impls=dict(DEFAULT_IMPLS, **bad))
    for buckets in ((1, 12), (1, 128)):  # the radix select: 1 or 2^k <= 64 rows
        with pytest.raises(ValueError, match="decode buckets"):
            EngineConfig(**kw, decode_buckets=buckets, impls=dict(AGENTX_2CHIP_IMPLS))
    EngineConfig(**kw, decode_buckets=(1, 2, 4, 8, 16, 32, 64), impls=dict(AGENTX_2CHIP_IMPLS))
    unsharded = dict(tp=8, world=8, ep=8)
    assert not EngineConfig(**unsharded, impls=dict(DEFAULT_IMPLS, qsa_decode_attn="nki")).sharded_decode_kernels
    for k in ("qsa_decode_select", "qsa_decode_scores"):
        with pytest.raises(ValueError, match=f"{k}=.* needs kv_shards > 1"):
            EngineConfig(**unsharded, impls=dict(DEFAULT_IMPLS, **{k: AGENTX_2CHIP_IMPLS[k]}))


class _AnyEnv(dict):
    """A stage env whose missing names are a placeholder that also indexes (weight dicts)."""

    class _Any:
        """Every key exists: `[k]`, `.get(k)` and `k in` agree, as in the weight dicts it stands for."""

        def __getitem__(self, k):
            return self

        def get(self, k, d=None):
            return self

        def __contains__(self, k):
            return True

    def __missing__(self, k):
        return self._Any()


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_sharded_qsa_stages_pass_their_knobs(monkeypatch, phase):
    """program.py's sharded QSA layer: the decode front / back take qsa_decode_select / qsa_decode_scores /
    qsa_decode_attn; the prefill front / back keep qsa_select / qsa_scores / qsa_prefill_attn."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS, EngineConfig

    imp = dict(AGENTX_2CHIP_IMPLS, qsa_select="torch", qsa_scores="torch_bf16", qsa_prefill_attn="torch")
    ecfg = EngineConfig(tp=8, world=8, ep=8, kv_shards=4, context_buckets=(2048, 16384), impls=imp)
    b = P._Builder(ecfg, SimpleNamespace(hc_count=4, rms_norm_eps=1e-6, hidden_size=2560), phase, 1)
    b.layer(3, {"kind": "qsa", "moe": {}}, "s.embed")
    calls = {}

    def fake(name, n_out):
        def f(*args, **kw):
            calls[name] = kw
            return (None,) * n_out if n_out > 1 else None
        return f

    for name, n in (("prefill_front", 4), ("prefill_back", 1), ("decode_front", 4), ("decode_back", 1)):
        monkeypatch.setattr(P.qsa_sh, name, fake(name, n))
    st = {s.name: s for s in b.st}
    for name in ("L3.qsa_front", "L3.qsa_back"):
        st[name].fn(_AnyEnv())
    if phase == "decode":
        assert (calls["decode_front"]["select_impl"], calls["decode_front"]["scores_impl"]) == ("radix", "nki")
        assert calls["decode_back"]["attn_impl"] == "nki"
    else:
        assert (calls["prefill_front"]["select_impl"], calls["prefill_front"]["scores_impl"]) == ("torch", "torch_bf16")
        assert calls["prefill_back"]["attn_impl"] == "torch"
