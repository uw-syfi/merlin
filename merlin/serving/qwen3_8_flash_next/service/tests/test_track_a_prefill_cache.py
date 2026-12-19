"""Track A CPU tests: 1x8P unified prefill + expanded HBM KV/snapshot_bank + Host RAM budget + PDRouter uncached
load & ancestor preservation + NUMA 1x8P / disjoint role CPU split + RestoreStager state-buffer reuse & FP8 R0."""

from __future__ import annotations

import json
import queue
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as HK
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as MV2
from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service import numa_place as NP
from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
from merlin.serving.qwen3_8_flash_next.service import pd_geometry as PG
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS
from merlin.serving.qwen3_8_flash_next.service import pd_runtime as PR
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

from .fake_engine import UNIT_BYTES, prompt_key
from .pd_fake_engine import chain as pf_chain
from .pd_fake_engine import fake_pool_profiles, make_engine


# ---------------------------------------------------------------------------------------------- Profiles & Geometry
@pytest.mark.parametrize("name", [
    "AGENTX_PD16_200M_B16_K3_V2",
    "AGENTX_PD16_200M_B16_K3_1X8P",
    "AGENTX_PD16_200M_B24_K3_V2",
    "AGENTX_PD16_200M_B24_K3_1X8P",
])
def test_track_a_profiles_geometry_and_programs_pass(name, monkeypatch):
    """Every Track-A profile passes pd_geometry (wire geometry + warm-up program build) with zero diffs."""
    # pools() and PG.check place the pools from core 0 (another test module sets the visible cores at its import)
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    p = PROFILES[name]
    assert p.chips == 16 and p.world == 64
    assert p.arena_bytes == 16 * 10**9 and p.host_reserve_gb == 85.0 and p.numa_split_roles
    res = PG.check(name)
    assert res["status"] == "pass" and not res["diff"], res
    pre = p.pool_profile("prefill")
    assert pre.host_kv_thp and pre.host_prune and pre.near_end == ()
    assert pre.snapshot_bank == 64 and pre.num_slots == 24
    if name.endswith("_1X8P"):
        pools = p.pools()
        assert len(pools) == 2 and pools[0]["name"] == "prefill0" and len(pools[0]["chips"]) == 8
        assert pools[0]["tp"] == 4 and pools[0]["dp"] == 8 and pools[0]["ep"] == 32
        assert pre.num_blocks == 48000 and pre.max_batch_tokens == 16384
    else:
        pools = p.pools()
        assert len(pools) == 3 and [x["name"] for x in pools[:2]] == ["prefill0", "prefill1"]
        assert pre.num_blocks == 34000 and pre.max_batch_tokens == 8192


def test_legacy_profiles_remain_unchanged():
    """Track A is strictly opt-in: existing profiles keep their exact original knobs (AGENTX_PD16 Job E's, the
    200M profiles Job F's)."""
    base = PROFILES["AGENTX_PD16"]
    assert base.arena_bytes == 20 * 10**9 and base.host_reserve_gb == 95.0 and not base.numa_split_roles
    assert not base.pool_profile("prefill").host_kv_thp and base.pool_profile("prefill").near_end is None
    v1 = PROFILES["AGENTX_PD16_200M_B16_K3"]
    assert v1.arena_bytes == 28 * 10**9 and v1.host_reserve_gb == 63.0 and not v1.numa_split_roles
    pre = v1.pool_profile("prefill")
    assert pre.num_blocks == 16000 and pre.num_slots == 16 and pre.snapshot_bank == 0 and not pre.host_kv_thp


def test_track_a_hbm_and_host_ram_budgets(monkeypatch):
    """HBM peaks stay <= 23.0 GB (< 24.6 GB cap) and Host RAM stays <= 1,350 GB (< 1,400 GB cap)."""
    for k in ("FLASHNEXT_HOST_RAM_CAP_GB", "FLASHNEXT_HOST_RAM_MARGIN_GB", "FLASHNEXT_HOST_RESERVE_GB"):
        monkeypatch.delenv(k, raising=False)
    # Exact FP8 KV + BF16 GDN SSM byte sizes per TP4 prefill core (13 QSA + 36 GDN + 1 PLE)
    blk_bytes = 13 * (8192 + 8192 + 1024 + 1024)  # 239,616 B/block (k, v, comp, raw_ring4)
    state_bytes = 36 * (12 * 128 * 128 * 2 + 2560 * 3 * 4) + (9 * 4 * 2560 * 2)  # 15,446,016 B/slot
    j506_peak_gb = 17.07  # measured j506 prefill peak at num_blocks=16000, num_slots=16, snapshot_bank=0

    p_2x4 = PROFILES["PD_PREFILL_4C_MTP_FP8KV_V2"]
    delta_2x4 = ((p_2x4.num_blocks - 16000) * blk_bytes
                 + (p_2x4.num_slots - 16 + p_2x4.snapshot_bank) * state_bytes) / 1e9
    assert j506_peak_gb + delta_2x4 <= 23.0, j506_peak_gb + delta_2x4

    p_1x8 = PROFILES["PD_PREFILL_8C_MTP_FP8KV"]
    ep32_weight_delta_gb = -3.775 + 0.213  # 16 vs 32 local FP8 experts + larger MoE scratch buf
    delta_1x8 = ep32_weight_delta_gb + ((p_1x8.num_blocks - 16000) * blk_bytes
                                        + (p_1x8.num_slots - 16 + p_1x8.snapshot_bank) * state_bytes) / 1e9
    assert j506_peak_gb + delta_1x8 <= 23.0, j506_peak_gb + delta_1x8

    # Host RAM guard at j506 measured private_ready = 246 GB, RAW FP8KV (unit_bytes = 226,304, state_units = 69)
    unit_noraw = 13 * (8192 + 8192 + 1024)  # 226,304 B
    state_units = -(-state_bytes // unit_noraw)
    assert unit_noraw == 226_304 and state_units == 69
    for pname in ("AGENTX_PD16_200M_B16_K3_V2", "AGENTX_PD16_200M_B16_K3_1X8P"):
        prof = PROFILES[pname]
        pre = prof.pool_profile("prefill")
        gp = HB.guard_params(prof)
        g = HB.guard(246e9, arenas=4 * prof.arena_bytes, tier_ranks=32, unit_bytes=unit_noraw,
                     reservation=pre.host_kv_reserve_bytes, state_units=state_units, **gp)
        assert not g["floor"] and not g["ceiling"], g
        assert g["peak_private"] <= 1340e9, g
        assert g["tier_bytes"] / (1 << 30) >= 27.0, g


# ---------------------------------------------------------------------------------------------- 1x8P MoE V2 Prep
def test_moe_prefill_v2_layout_and_tables_at_1x8p_t16384():
    """1x8P prefill MoE (T=16384, EL=16, world=32) has valid V2 layout, tables, and single-buffered Phase B SBUF."""
    nmb = MV2.nmb(16384, 16)
    L = MV2.v2_layout(16384, 16, world=32, nmb_=nmb)
    assert L["NC"] == 64 and L["TH"] == 8192 and L["C"] == 512 and L["J"] == 8
    assert L["NL"] == 21 <= 128 and L["NGRP"] == 3 and L["MAX_M2"] == 325 and L["MAX_S1"] == 9
    assert L["NMB"] == 520 and L["ZR"] == 83200

    # Synthetic sparse EP32 routing (~0.31 local hits/token)
    gen = torch.Generator().manual_seed(7)
    aff = torch.zeros(16384, 16, dtype=torch.float32)
    mask = torch.rand(16384, 16, generator=gen) < (10.0 / 512.0)
    aff[mask] = torch.rand(int(mask.sum()), generator=gen) * 0.2 + 0.05
    tbl, info = MV2.v2_tables(aff, nmb_=nmb, world=32)
    assert tbl["m2_e"].shape == (2 * 325, 1) and tbl["s1_e"].shape == (2 * 9, 1)
    assert tbl["zt"].shape == (2 * 64, 128) and tbl["mt"].shape == (2 * 4 * 64, 128, 2)
    assert int(tbl["cnt"][0, 0]) == 1 and int(tbl["cnt"][0, 13]) < nmb * 128, info

    # Static SBUF check on moe_prep_v2_nki.py: srb/dsb must be allocated in Phase B (after Phase A), single-buffered >4096
    src = (Path(MV2.__file__).resolve().parent / "moe_prep_v2_nki.py").read_text()
    assert ("NB_COMP = 1 if TH > 4096 else 2" in src) or ("NB_SRB = 1 if TH > 4096 else 2" in src)
    assert src.index("srb = [nl.ndarray((PMAX, TH)") > src.index("# ---------------------------------------------------------------- Phase B:")


# ---------------------------------------------------------------------------------------------- PDRouter Fixes
def _make_router(n_prefill: int = 2):
    groups = [SimpleNamespace(index=i, name=f"prefill{i}", role="prefill", cores=tuple(range(4 * i, 4 * i + 4)),
                              chips=[i]) for i in range(n_prefill)]
    groups.append(SimpleNamespace(index=n_prefill, name="decode", role="decode",
                                  cores=tuple(range(4 * n_prefill, 4 * n_prefill + 4)), chips=[n_prefill]))
    inboxes = [queue.Queue() for _ in groups]
    prof = SimpleNamespace(first_token="decode", draft_tokens=3, router_placement="cost")  # the served placement
    arena = SimpleNamespace(nbytes=64 * PR.UNIT)
    return PR.PDRouter(prof, groups, [arena], inboxes, log=lambda *a: None)


def _new_rec(rid: int, prompt: list[int], affinity: str | None = None, pd: dict | None = None) -> bytes:
    rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=prompt, max_new=8, ignore_eos=True, eos=[],
               temperature=0.0, top_k=0, top_p=1.0, seed=None, affinity=affinity)
    if pd is not None:
        rec["pd"] = pd
    return json.dumps(rec).encode()


def test_pd_router_uncached_load_and_ancestor_preservation():
    """Uncached-token load balancing stops high-hit sticky turns from dumping cold sessions onto prefill1, and
    _remember preserves existing home pools for shared ancestor prefixes."""
    rtr = _make_router(2)
    p_a1 = list(range(1000, 11000))  # 10,000 tokens
    rtr.on_frontend(_new_rec(1, p_a1, affinity="sessA"))
    assert rtr.reqs[1].pool == 0
    # Mark request 1 done on prefill side so only its hints & sticky entry remain
    rtr.reqs[1].p_state = "done"

    # Turn 2 of sessA (10,200 tokens): sticky -> pool 0, est_uncached ~200 (not 10,200!)
    p_a2 = p_a1 + list(range(20000, 20200))
    rtr.on_frontend(_new_rec(2, p_a2, affinity="sessA"))
    assert rtr.reqs[2].pool == 0 and rtr.reqs[2].route == "sticky"
    assert rtr.reqs[2].est_uncached < 600, rtr.reqs[2].est_uncached

    # Cold 3,000-token request B -> pool 1 (0 < ~200 uncached on pool 0)
    p_b = list(range(50000, 53000))
    rtr.on_frontend(_new_rec(3, p_b, affinity="sessB"))
    assert rtr.reqs[3].pool == 1 and rtr.reqs[3].est_uncached == 3000

    # Cold 2,000-token request C -> pool 0 (~200 < 3,000 uncached; raw prompt length would have piled onto pool 1!)
    p_c = list(range(70000, 72000))
    rtr.on_frontend(_new_rec(4, p_c, affinity="sessC"))
    assert rtr.reqs[4].pool == 0 and rtr.reqs[4].route == "least"

    # Ancestor-hint bitmask preservation: a session pinned to pool 1 sharing p_a1's first 4,096 tokens sets
    # pool 1's bit without overwriting pool 0's bit, so both pools retain their shared-prefix match depth.
    p_d = p_a1[:4096] + list(range(90000, 91000))
    rtr.on_frontend(_new_rec(5, p_d, affinity="sessD", pd=dict(pool=1)))
    assert rtr.reqs[5].pool == 1
    h_shared = PR.block_hashes(p_a1[:4096])
    # Shared ancestor block records both pool 0 (bit 0) and pool 1 (bit 1) -> bitmask 0b11
    assert rtr.hints[h_shared[PR.ROUTER_HINT_EVERY - 1]] == 0b11
    # Both pools now match p_a1[:4096] equally, so sessE breaks the tie by queued uncached load -> pool 0 ("least")
    rtr.on_frontend(_new_rec(6, p_a1[:4096] + list(range(95000, 95500)), affinity="sessE"))
    assert rtr.reqs[6].pool == 0 and rtr.reqs[6].route == "least"
    # Deeper prefix p_a1[:8192] lives only on pool 0 -> sessF takes the "prefix" route to pool 0
    rtr.on_frontend(_new_rec(7, p_a1[:8192] + list(range(96000, 96500)), affinity="sessF"))
    assert rtr.reqs[7].pool == 0 and rtr.reqs[7].route == "prefix"


def test_pd_router_1x8p_arena_chip_top_routing():
    """On 1x8P (single multi-node prefill pool), _try_export routes arena extents by R.chip_p via arena_chip_top."""
    rtr = _make_router(1)
    rtr.geom = dict(kv_layers=[], kv_rows={}, kv_shards=2, state=[["gdn.0.ssm", [1, 1024], "bfloat16"]])
    rtr.tp = 4
    rtr.arena_top = {0: False}
    rtr.arena_chip_top = {0: False, 4: True}

    def export_req(rid: int, chip_p: int):
        rtr.on_frontend(_new_rec(rid, list(range(100, 200))))
        R = rtr.reqs[rid]
        R.chip_p, R.p_state, R.d_state, R.c_d, R.c1 = chip_p, "ready", "announced", 0, 100
        assert rtr._try_export(R)
        return R.extent

    ext_lo = export_req(10, chip_p=0)
    ext_hi = export_req(11, chip_p=4)
    assert ext_lo[0] == 0  # allocated from bottom half
    assert ext_hi[0] == rtr.alloc.capacity * PR.UNIT - ext_hi[1]  # allocated from top half


# ---------------------------------------------------------------------------------------------- NUMA Placement
def test_numa_place_1x8p_and_disjoint_role_cpu_split():
    """1x8P multi-node arena half routing + SMT-aware disjoint CPU split between prefill and decode."""
    cpus_n0 = tuple(list(range(0, 48)) + list(range(96, 144)))    # 96 vCPUs, 48 SMT pairs
    cpus_n1 = tuple(list(range(48, 96)) + list(range(144, 192)))  # 96 vCPUs, 48 SMT pairs
    # trn2-like: chips 0-3 (cores 0-15) & 12-15 (cores 48-63) on node 1; chips 4-11 (cores 16-47) on node 0
    table = {}
    for ch in range(16):
        node = 1 if (ch < 4 or ch >= 12) else 0
        cpus = cpus_n1 if node == 1 else cpus_n0
        for c in range(4 * ch, 4 * ch + 4):
            table[c] = dict(device=ch, node=node, cpus=cpus)
    groups = [
        SimpleNamespace(index=0, name="prefill0", role="prefill", cores=tuple(range(0, 32))),
        SimpleNamespace(index=1, name="decode", role="decode", cores=tuple(range(32, 64))),
    ]
    sp = NP.ServicePlacement(True, None, table, groups, split_roles=True)
    assert sp.arena_nodes == [1, 0]
    assert sp.arena_top == {0: False}
    assert sp.arena_chip_top == {0: False, 1: False, 2: False, 3: False, 4: True, 5: True, 6: True, 7: True}

    # Disjoint CPUs on both shared NUMA nodes, zero SMT sibling overlap, exact union == node CPUs
    for node, full, pre_core, dec_core in ((0, cpus_n0, 16, 32), (1, cpus_n1, 0, 48)):
        pn, pcpus = sp.rank(pre_core, role="prefill")
        dn, dcpus = sp.rank(dec_core, role="decode")
        assert pn == node and dn == node
        assert len(pcpus) == 64 and len(dcpus) == 32
        assert set(pcpus).isdisjoint(dcpus)
        assert set(pcpus) | set(dcpus) == set(full)
        # SMT siblings are (c, c + 96): no physical core shared between prefill and decode
        pre_phys = {c % 96 for c in pcpus}
        dec_phys = {c % 96 for c in dcpus}
        assert pre_phys.isdisjoint(dec_phys)
        # Backward-compatible rank(core) without role returns full node CPUs
        assert sp.rank(pre_core) == (node, full)

    rep = sp.report()
    assert rep["split_roles"] is True and len(rep["role_cpus"]) == 4 and len(rep["arena_chip_top"]) == 8

    # With split_roles=False, both roles share full node CPUs
    sp_nosplit = NP.ServicePlacement(True, None, table, groups, split_roles=False)
    assert sp_nosplit.rank(16, role="prefill") == (0, cpus_n0)
    assert sp_nosplit.rank(32, role="decode") == (0, cpus_n0)


# ---------------------------------------------------------------------------------------------- HostKV & Codec
def _make_fp8_host_kv(*, coded: bool = False, thp: bool | None = None):
    nblk, nslot = 32, 6
    # FP8 KV + BF16 GDN SSM + FP32 GDN conv (matches Track 1A / j506)
    kv_pools = [
        torch.zeros((nblk, 4, 16), dtype=torch.float8_e4m3fn),
        torch.zeros((nblk, 4, 16), dtype=torch.float8_e4m3fn),
        torch.zeros((nblk, 2, 16), dtype=torch.float8_e4m3fn),
    ]
    slot_pools = {
        "gdn_ssm.L0": torch.zeros((nslot, 4, 16), dtype=torch.bfloat16),
        "gdn_conv.L0": torch.zeros((nslot, 3, 16), dtype=torch.float32),
    }
    h = HK.HostKV(kv_pools, slot_pools, {}, shard=0, shards=1, budget_bytes=64 * 1024, device=torch.device("cpu"),
                  compile_fn=lambda fn: fn, wait_fn=lambda x: x, chunk=4, log=lambda *a: None, coded=coded, thp=thp)
    return h, kv_pools, slot_pools


def test_host_codec_fp8_r0_and_thp(monkeypatch):
    assert host_codec.r0_for([(1, 1024)]) == host_codec.R0_FP8 == 1.18
    assert host_codec.r0_for([(2, 1024)]) == host_codec.R0 == 1.30
    assert host_codec.r0_for(None) == host_codec.R0 == 1.30

    # the THP advice follows EngineConfig.host_kv_thp
    called = []
    monkeypatch.setattr(HK, "advise_hugepages", lambda t: (called.append(t.numel()), "on")[1])
    h_off, _, _ = _make_fp8_host_kv(coded=False, thp=False)
    assert h_off.thp == "off" and not called
    h_on, _, _ = _make_fp8_host_kv(coded=False, thp=True)
    assert h_on.thp == "on" and len(called) == 1


def test_restore_stager_reuses_state_buffers_bit_exact():
    """RestoreStager reuses pooled state buffers across restores (zero fresh mmap per state) with bit-exact state."""
    h, _, slot_pools = _make_fp8_host_kv(coded=False, thp=False)
    gen = torch.Generator().manual_seed(42)
    refs = {}
    for hs in range(1, 6):
        ssm = (torch.randn((4, 16), generator=gen) * 0.5).to(torch.bfloat16)
        conv = torch.randn((3, 16), generator=gen) * 0.5
        slot_pools["gdn_ssm.L0"][1].copy_(ssm)
        slot_pools["gdn_conv.L0"][1].copy_(conv)
        h.spill([], (1, hs))
        refs[hs] = (ssm.clone(), conv.clone())

    stager = HK.RestoreStager(h, lag=2)
    try:
        for hs in range(1, 6):
            slot_pools["gdn_ssm.L0"][2].zero_()
            slot_pools["gdn_conv.L0"][2].zero_()
            stager.new_step()
            stager.add([], (hs, 2))
            stager.drain()
            stager.settle()
            assert torch.equal(slot_pools["gdn_ssm.L0"][2], refs[hs][0])
            assert torch.equal(slot_pools["gdn_conv.L0"][2], refs[hs][1])
        assert stager.stats["state_buf_allocs"] == 1
        assert stager.stats["state_buf_reuses"] == 4
    finally:
        stager.close()


def test_coded_fp8_host_kv_uses_r0_fp8_and_reuses_state_buffers(monkeypatch):
    """The coded tier (EngineConfig.host_codec) on FP8 KV starts at r0=1.18 (not 1.30), and RestoreStager reuses its
    state buffer cleanly with bit-exact decode."""
    try:
        host_codec.zstd_lib()
    except RuntimeError:
        pytest.skip("libzstd unavailable")
    h, _, slot_pools = _make_fp8_host_kv(coded=True, thp=False)
    try:
        lay = h.layout()
        assert lay["codec"]["r0"] == host_codec.R0_FP8 == 1.18
        gen = torch.Generator().manual_seed(99)
        ssm = (torch.randn((4, 16), generator=gen) * 0.25).to(torch.bfloat16)
        conv = torch.randn((3, 16), generator=gen) * 0.25
        slot_pools["gdn_ssm.L0"][1].copy_(ssm)
        slot_pools["gdn_conv.L0"][1].copy_(conv)
        h.spill([], (1, 7))
        assert h.codec.drain(10.0)
        stager = HK.RestoreStager(h, lag=2)
        try:
            for _ in range(3):
                slot_pools["gdn_ssm.L0"][2].zero_()
                slot_pools["gdn_conv.L0"][2].zero_()
                stager.new_step()
                stager.add([], (7, 2))
                stager.drain()
                stager.settle()
                assert torch.equal(slot_pools["gdn_ssm.L0"][2], ssm)
                assert torch.equal(slot_pools["gdn_conv.L0"][2], conv)
            assert stager.stats["state_buf_allocs"] == 1 and stager.stats["state_buf_reuses"] == 2
        finally:
            stager.close()
    finally:
        h.codec.close()


# ---------------------------------------------------------------------------------------------- pd16_job 1x8P Helper
def test_pd16_job_prefill_pools_from_samples_supports_1x8p():
    assert J._prefill_pools_from_samples([{"prefill": {"prefill0": {}}}]) == ("prefill0",)
    assert J._prefill_pools_from_samples([{"prefill": {"prefill0": {}, "prefill1": {}}}]) == ("prefill0", "prefill1")
    assert J._prefill_pools_from_samples([{"prefill": {"prefill0": {}, "prefill1": {}, "prefill2": {}}}]) == (
        "prefill0", "prefill1", "prefill2")
    assert J._prefill_pools_from_samples([]) == ("prefill0", "prefill1")


# ---------------------------------------------------------------------------------------------- Proactive Pre-Spill
def _add_bank_lineage(eng, tr, g: int, rid: int, toks: list[int], depths: tuple[int, ...], step: int):
    r = eng.new_request(group=g, rid=rid)
    al = eng.alloc(g)
    prev, entries, turn = 0, [], []
    for d in depths:
        al.ensure_blocks(r, d)
        for p in range(prev, d):
            r.key = pf_chain(r.key, toks[p])
            eng._write(r, p, r.key, toks[p])
        eng._kv_write(r, prev, d, prompt_key(toks[prev:d]))
        r.seq_len = d
        r.ngram_ctx = list(toks[d - 2:d])
        h = eng.snapshot(r, bank=True)
        entries.append(tr.insert(r.blocks, toks, d, h, r.ngram_ctx, step=step, turn=turn))
        prev = d
    eng.release(r)
    return entries


def test_proactive_prespill_keep_on_device_budget_guards_and_spmd(monkeypatch):
    """Proactive keep-on-device pre-spill: off by default, spills shallowest unspilled ancestor first (no ping-pong
    under host_prune=True, skips < HOST_MIN), respects budget / _rq_backlog / admit_spilled, keeps hits on device,
    makes later tr.evict 0-I/O, and stays identical across independent rank schedulers."""
    monkeypatch.delenv("FLASHNEXT_PD_ASYNC_RESTORE", raising=False)
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_blocks=400, kv_shards=2, ctx=(4096, 16384))
    pre = replace(pre, host_kv_bytes=2000 * UNIT_BYTES, snapshot_bank=16, host_prune=True,
                  host_prune_keep_root=False, near_end=())
    toks0 = [100 + (i % 50000) for i in range(6144)]  # 192 global blocks
    toks1a = [70000 + i for i in range(2048)]          # 64 global blocks
    toks1b = [90000 + i for i in range(2048)]          # 64 global blocks
    toks_big = [120000 + i for i in range(4096)]       # 128 global blocks (> budget 64)

    # 1. Off by default, auto budget = SPILL_INFLIGHT * chunk * kv_shards, negative rejected
    e_off, ec_off = make_engine(pre, "prefill", 0, 4)
    s_off = PPS.PDPrefillScheduler(e_off, ec_off, profile=pre, max_num_seqs=8, max_batch_tokens=256)
    assert s_off.proactive_spill_free == 0
    assert s_off.proactive_spill_budget == HK.SPILL_INFLIGHT * 64 * 2
    _add_bank_lineage(e_off, s_off.tries[0], 0, 1, toks0, (1024, 2048, 4096, 6144), step=1)
    assert s_off.step([]) is None
    assert s_off.tries[0].host.counters["host_spills"] == 0
    e_neg, ec_neg = make_engine(pre, "prefill", 0, 4)
    with pytest.raises(ValueError, match="proactive_spill_free_blocks -1"):
        PPS.PDPrefillScheduler(e_neg, ec_neg, profile=replace(pre, proactive_spill_free_blocks=-1), max_num_seqs=8,
                               max_batch_tokens=256)

    # 2. Enabled: watermark=700 (798 - 192 = 606 < 700 on g0; 798 - 64 = 734 >= 700 on g1), budget=64 (the profile's
    # proactive_spill_free_blocks / _budget_blocks)
    pre = replace(pre, proactive_spill_free_blocks=700, proactive_spill_budget_blocks=64)
    e_a, ec_a = make_engine(pre, "prefill", 0, 4)
    e_b, ec_b = make_engine(pre, "prefill", 3, 4)
    s_a = PPS.PDPrefillScheduler(e_a, ec_a, profile=pre, max_num_seqs=8, max_batch_tokens=256)
    s_b = PPS.PDPrefillScheduler(e_b, ec_b, profile=pre, max_num_seqs=8, max_batch_tokens=256)
    ent_a0 = _add_bank_lineage(e_a, s_a.tries[0], 0, 1, toks0, (1024, 2048, 4096, 6144), step=1)
    _add_bank_lineage(e_b, s_b.tries[0], 0, 1, toks0, (1024, 2048, 4096, 6144), step=1)
    _add_bank_lineage(e_a, s_a.tries[1], 1, 2, toks1a, (2048,), step=1)
    _add_bank_lineage(e_b, s_b.tries[1], 1, 2, toks1a, (2048,), step=1)

    # Step 1: g0 skips 1024 (< HOST_MIN), spills 2048 (64 blks == budget); entries stay in PrefixCache; g1 skipped
    for s in (s_a, s_b):
        assert s.step([]) is None
        h0, h1 = s.tries[0].host, s.tries[1].host
        assert h0.counters["host_spills"] == 1 and h0.counters["host_spilled_blocks"] == 64
        assert h0.counters["host_spill_skips_small"] == 0
        assert [e.depth for e in h0.entries] == [2048]
        assert len(s.tries[0].entries) == 4 and sum(s.eng.alloc(0).free_counts()) == 606
        assert h1.counters["host_spills"] == 0

    # Drop g1 below watermark (670 < 700) but gate it with _rq_backlog[1] = 1
    _add_bank_lineage(e_a, s_a.tries[1], 1, 3, toks1b, (2048,), step=2)
    _add_bank_lineage(e_b, s_b.tries[1], 1, 3, toks1b, (2048,), step=2)
    s_a._rq_backlog[1] = s_b._rq_backlog[1] = 1

    # Step 2: g0 spills 4096 (delta 64, prunes 2048 state while keeping its twin live); g1 skipped by _rq_backlog
    for s in (s_a, s_b):
        s.step([])
        h0, h1 = s.tries[0].host, s.tries[1].host
        assert h0.counters["host_spills"] == 2 and h0.counters["host_spilled_blocks"] == 128
        assert h0.counters["host_dedup_blocks"] == 64 and h0.counters["host_state_pruned"] == 1
        assert [e.depth for e in h0.entries] == [4096]
        assert h1.counters["host_spills"] == 0
        # admit_spilled skips both groups
        s._rq_backlog[1] = 0
        s._proactive_spill([True, True])
        assert h0.counters["host_spills"] == 2 and h1.counters["host_spills"] == 0

    # Step 3: g0 spills 6144 (does NOT ping-pong re-spill pruned 2048); g1 spills LRU toks1a (64 blks), stops before 1b
    for s in (s_a, s_b):
        s.step([])
        h0, h1 = s.tries[0].host, s.tries[1].host
        assert h0.counters["host_spills"] == 3 and h0.counters["host_spilled_blocks"] == 192
        assert h0.counters["host_state_pruned"] == 2 and [e.depth for e in h0.entries] == [6144]
        assert h1.counters["host_spills"] == 1 and h1.counters["host_spilled_blocks"] == 64

    # Step 4: g0 is steady (0 spills, no ping-pong); g1 finishes toks1b
    for s in (s_a, s_b):
        s.step([])
        assert s.tries[0].host.counters["host_spills"] == 3
        assert s.tries[1].host.counters["host_spills"] == 2
        assert s.counters["proactive_spills"] == 5 and s.counters["proactive_spill_blocks"] == 320

    # SPMD determinism across rank 0 and rank 3
    spills_a = [(c["group"], c["pairs"], c["state"]) for c in e_a.calls if c["op"] == "host_spill"]
    spills_b = [(c["group"], c["pairs"], c["state"]) for c in e_b.calls if c["op"] == "host_spill"]
    assert spills_a == spills_b
    for g in (0, 1):
        assert s_a.tries[g].host.counters == s_b.tries[g].host.counters

    # Subsequent hit stays a device hit (not a host restore), and TRACE_FIELDS stays intact
    rec = dict(op="new", rid=500, request_id="r500", prompt=toks0 + [42, 43, 44, 45], max_new=0, ignore_eos=True,
               eos=[], temperature=0.0, top_k=0, top_p=1.0, seed=None, affinity=None)
    assert s_a.step([rec]) is not None
    assert s_a.counters["host_hits"] == 0 and s_a.counters["prefix_cache_hits"] == 6144
    assert s_a.tries[0].counters["restores"] == 1
    census = {"pc", "pc_free", "pc_mov", "pc_use"} if s_a.place_census is not None else set()  # plan 102's census
    assert set(s_a.step_trace[-1]) == set(PPS.TRACE_FIELDS) | census

    # Later tr.evict(C) performs 0 host_spill I/O (host_refreshes increments, host_spills unchanged)
    h0 = s_a.tries[0].host
    n_io = sum(1 for c in e_a.calls if c["op"] == "host_spill")
    s_a.tries[0].evict(ent_a0[-1])
    assert h0.counters["host_spills"] == 3 and h0.counters["host_refreshes"] == 1
    assert sum(1 for c in e_a.calls if c["op"] == "host_spill") == n_io

    # Single leaf with delta > budget (128 > 64) is never spilled past budget
    _add_bank_lineage(e_a, s_a.tries[1], 1, 4, toks_big, (4096,), step=5)
    s_a.step([])
    assert s_a.tries[1].host.counters["host_spills"] == 2
