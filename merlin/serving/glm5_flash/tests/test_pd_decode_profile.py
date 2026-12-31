"""glm-agentx-uc-c32 plan 11: the P/D decode-only replica's profile (AGENTX_UC_C32_D, decode_layout "pd_decode").

(a) its engine config: one 32-rank replica (TP8 x DP4 x EP32), MTP k 3 verify at 16 / 24 / 32 rows per DP group over
    the 8-bucket 131,072-step ladder to 1,048,576, 8 request slots (+ scratch), the KDA ring for 8 verify slots (33 KDA
    slots), no KDA snapshot pool / prefix reuse / host tier, the 90-page CP-8 arena; it decodes as "dp" (MoE decode copy
    slots, MTP) under its own layout name;
(b) its warm shapes are exactly the 24 verify shapes (no prefill, no plain decode), deepest bucket first per row bucket;
    every other profile's warm shapes and engine config are unchanged by the new layout;
(c) its startup self-test list keeps the verify path's cases only (`selftest.pd_decode_case`), and the new verify
    widths get their cases: routed MoE M 96 (between the served M 64 and M 128 kernels' windows), the fused mHC at the
    per-rank rows 3 / 4, the row-chunked CP select at B 32 x Pl 32768; no other profile gains a case."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig
from merlin.serving.glm5_flash.neuron.ops import dsa, moe
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import settings as S

D = "AGENTX_UC_C32_D"
LADDER = tuple(131072 * i for i in range(1, 9))


@pytest.fixture
def k3(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)  # (the frontend's apply_profile_mtp: GLM_MTP = the profile's k for the ranks)


def test_d_profile_engine_config(k3):
    p = S.PROFILES[D]
    e = S.engine_config(prof=p)
    assert (e.decode_layout, e.pd_decode, e.dp_decode, e.dp_spec) == ("pd_decode", True, True, True)
    assert (e.world, e.tp, e.dp, e.mtp_k, e.spec_n) == (32, 8, 4, 3, 4)
    assert e.spec_rows == (16, 24, 32) and e.spec_buckets == LADDER and LADDER[-1] == e.cmax == 1048576
    assert (e.slots, e.spec_slots, e.kda_ring, e.kda_slots) == (9, 8, 4, 33)
    assert max(e.kslot(s, j) for s in range(1, 9) for j in range(4)) == e.kda_slots - 1  # the ring fills the pool
    assert (e.arena_tokens, e.arena_cp, e.dsa_cp_fuse, e.kda_snaps) == (90 * 2048, 8, 0, 0)
    assert S.kda_snaps(p) == 0 and S.host_tier_bytes(p) == 0 and S.prefix_config(e, p) is None
    assert e.halves == 1 and e.pgroups == e.dp and not e.prefill_xhalf
    assert p.replicas == 1 and p.concurrency == 32 and p.rows_per_group == 8  # 8 requests per group: 32 rows at k 3
    # the routed MoE gathers dp x rows: M 64 / 96 / 128, all within the served kernels' range
    assert [e.dp * B for B in e.spec_rows] == [64, 96, 128] and moe.ACTIVE_MAX_M == 128
    # every verify bucket's CP site: Pl = C / 32 local pools, the select kernels per <= 16-row chunk
    for C in LADDER:
        Pl = dsa.cp_local_pages(C, 8) * dsa.PK_PAGE
        assert Pl == C // 32
        for B in e.spec_rows:
            assert dsa.cp_select_uses_kernel(B, Pl, 8), (B, C)


def test_d_profile_warm_shapes_are_the_verify_shapes(k3):
    e = S.engine_config(prof=S.PROFILES[D])
    shapes = S.warm_shapes(e)
    assert shapes == [("spec", B, C) for B in (16, 24, 32) for C in reversed(LADDER)]
    assert len(shapes) == 24 and all(sh[0] == "spec" for sh in shapes)


def test_other_profiles_unchanged(k3):
    """The new layout touches no other profile: their engine configs keep decode_layout "dp" / "l64" (pd_decode off)
    and their warm shapes are those of the parent's rule (AGENTX_UC_C32: prefill shapes, then its 16-row verify at its
    5 buckets and the plain decode shape)."""
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        if name in (D, "AGENTX_UC_C32_PD_D", "AGENTX_UC_C64_PD_D"):  # (plan 15's decode pool: this replica capped at 16 | 24 rows)
            continue
        e = S.engine_config(prof=p)
        assert not e.pd_decode and e.decode_layout in ("dp", "l64", "pd_prefill"), name  # (plan 10's prefill-only)
        assert e.dp_decode == (e.decode_layout == "dp"), name
    e = S.engine_config(prof=S.PROFILES["AGENTX_UC_C32"])
    shapes = S.warm_shapes(e)
    spec = [sh for sh in shapes if sh[0] == "spec"]
    assert spec == [("spec", 16, C) for C in sorted(S.AGENTX_UC_SPEC_BUCKETS, reverse=True)]
    assert sum(sh[0] == "prefill" for sh in shapes) > 0 and shapes[-1][0] == "decode"


def test_d_layout_is_dp_decode_without_l64():
    e = EngineConfig(world=32, tp=8, layers=None, slots=9, cmax=1048576, prefill_buckets=(512, 1024, 2048),
                     decode_buckets=(8,), context_buckets=(131072, 1048576), mtp_k=3, spec_rows=(16, 24, 32),
                     decode_layout="pd_decode")
    assert e.pd_decode and e.dp_decode and e.dp_spec and e.halves == 1 and e.spec_slots == 8
    assert not dataclasses.replace(e, decode_layout="dp").pd_decode
    assert not dataclasses.replace(e, decode_layout="l64").dp_decode


# --------------------------------------------------------------------------------------------------- (c) self-tests


def _case(name, test):
    return ST.Case(name, test, lambda: 0.0)


def test_pd_decode_case_filter():
    keep = [("moe_m64_router", "moe_m64"), ("moe_m96_hot", "moe_m64"), ("moe_m128_all9", "moe_m64"),
            ("moe_m32_router", "moe_m32"), ("mhc_b16_n2_attn", "mhc_b16"), ("mhc_norm_vs_torch_n3_ffn",
                                                                            "mhc_norm_vs_torch"),
            ("kda_decode_vs_torch_b16", "kda_decode_vs_torch"), ("kda_chain4_b32", "kda_pair"),
            ("dsa_arena_verify_c65536", "dsa_arena"), ("dsa_cp_lse_b4", "dsa_arena"),
            ("dsa_cp_select_edge", "dsa_arena"), ("dsa_cp_decode_select", "dsa_arena"),
            ("dsa_cp_decode_select_b32", "dsa_arena")]
    drop = [(n, "kda_prefill") for n in ST.KDA_CASES] + [(n, "kda_vs_torch") for n in ST.KDA_VS_TORCH_CASES] \
        + [(f"{t}_router", t) for t in ST.MOE_PREFILL_TESTS] + [("dsa_prefill_c8192", "dsa_prefill"),
                                                              ("dsa_t512_union_c262144", "dsa_t512_union"),
                                                              ("dsa_union_t_2048_c196608", "dsa_union_t")] \
        + [(n, "dsa_arena") for n, (kind, _) in ST.ARENA_CASES.items() if kind == "prefill"]
    assert all(ST.pd_decode_case(_case(*c)) for c in keep), [c for c in keep if not ST.pd_decode_case(_case(*c))]
    assert not any(ST.pd_decode_case(_case(*c)) for c in drop), [c for c in drop if ST.pd_decode_case(_case(*c))]
    assert "dsa_arena_prefill_c32768" in [n for n, _ in drop]


def test_new_width_cases_register_for_the_d_profile_only(k3):
    """The registration rules of `device_cases` (checked on the configs: the device-only case bodies need the
    checkpoint): M 96 (dp x 24 rows) between the M 64 and M 128 kernels, mHC per-rank rows 3 / 4 on the decode-only
    replica, the chunked CP select case where a verify bucket exceeds 16 rows on a striped arena."""
    src = Path(ST.__file__).read_text()
    assert "for M in (m for m in spec_ms if moe.BLOCK_MAX_M < m < moe.ACTIVE_MAX_M):" in src
    assert "B_ch > _dsa.CP_SELECT_MAX_ROWS and _dsa.cp_select_uses_kernel(B_ch, pl_ch, cpw)" in src
    assert "cases = [c for c in cases if pd_decode_case(c)]" in src
    for name, p in S.PROFILES.items():
        if name in S.K1_PROFILES + S.K2_PROFILES:  # (uc-c64 plans 1, 14: tests/test_k{1,2}_profiles.py)
            continue
        e = S.engine_config(prof=p)
        ms = sorted({e.dp * B for B in e.spec_rows}) if e.dp_spec else []
        mid = [m for m in ms if moe.BLOCK_MAX_M < m < moe.ACTIVE_MAX_M]
        chunked = e.dp_spec and e.arena_tokens and e.arena_cp > 1 and max(e.spec_rows) > dsa.CP_SELECT_MAX_ROWS
        mhc_n = sorted({B // e.tp for B in e.spec_rows} - set(ST.MHC_NORM_ROWS)) if e.pd_decode else []
        if name == D:
            assert (mid, bool(chunked), mhc_n) == ([96], True, [3, 4]), name
            pl = dsa.cp_local_pages(ST.CP_DECODE_CHUNKED_C, e.arena_cp) * dsa.PK_PAGE
            assert pl == dsa.CP_SELECT_MAX_POOLS == 32768 and dsa.cp_select_uses_kernel(32, pl, e.arena_cp)
        elif name in ("AGENTX_UC_C32_PD_D", "AGENTX_UC_C64_PD_D"):  # the P/D decode pools (16 | 24 rows): M 96, the chunked select, 3 rows
            assert (mid, bool(chunked), mhc_n) == ([96], True, [3]), name
        else:
            assert (mid, bool(chunked), mhc_n) == ([], False, []), name


def test_chunked_case_inputs_fit_the_arena():
    for C in (131072, 1048576):
        for B in (24, 32):
            q, q_idx, wts, lat, pk, base_r, start = ST.cp_decode_chunked_case_inputs(B, 8, 8, 3, 36000, C)
            npg = lat.shape[0] // dsa.ARENA_PAGE
            assert pk.shape[0] == npg * dsa.PK_PAGE and q.shape == (B, 8, dsa.QK_DIM)
            base, rank = dsa.cp_split_base(base_r, 8)
            assert set(rank.tolist()) == {3} and bool((base % dsa.stripe(8) == 0).all())
            assert int((base // dsa.stripe(8)).max()) + dsa.cp_local_pages(C, 8) <= npg  # every extent in the arena
            assert int(start.min()) >= 0 and int(start.max()) < C
            nvis = (start + 1) // 4
            assert int(nvis.max()) == C // 4 - 1 and int(nvis.min()) < 512  # every pool visible .. < 512 candidates
            assert {512, 513} <= set(nvis.tolist()) or B < 32
