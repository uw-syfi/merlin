"""cp_attn host-side indices and the page placement map (engine2)."""
import pytest

from merlin.serving.ergo.neuron.engine import cp_attn as CPA
from merlin.serving.ergo.neuron.engine.batch import SeqRows
from merlin.serving.ergo.neuron.engine.stripes import StripeMap, tokens_upto


def _seq(rid, g, end, smap):
    """A sequence whose logical page j got the first free page of its key (ids as the scheduler allocates)."""
    npg = -(-end // 128)
    count, pages = {}, []
    for j in range(npg):
        k = smap.key(j)
        pages.append(smap.page_id(k, count.get(k, 0)))
        count[k] = count.get(k, 0) + 1
    return SeqRows(rid, g, end - 1, [5], pages, 0, [0], True)


def test_decode_index_selects_real_rows_only():
    sm = StripeMap(4, 64)
    per_group = [[], [_seq(0, 1, 5000, sm)], [], []]
    ix = CPA.decode_index(per_group, 1, sm, 1, 0, 64, device=False)
    assert ix["rep"]["ridx"].tolist() == [1]  # only the real row (group 1) is attended (C1: 1 of 4)
    assert ix["rep"]["kslot"].shape[0] == 1 and float(ix["rep"]["lens"][0]) > 0 and "spl" not in ix
    ixd = CPA.decode_index(per_group, 1, sm, 1, 0, 64, device=True)
    assert ixd["rep"]["pagesT"].shape == (128, 1) and ixd["rep"]["lensT"].shape == (128, 1)


def test_decode_index_pads_with_distinct_rows():
    sm = StripeMap(4, 64)
    per_group = [[_seq(0, 0, 900, sm)], [_seq(1, 1, 300, sm), _seq(2, 1, 700, sm)], [], []]
    r = CPA.decode_index(per_group, 2, sm, 0, 0, 64, device=False)["rep"]["ridx"].tolist()
    assert r[:3] == [0, 2, 3] and len(r) == 8 and len(set(r)) == 8  # > 1 row: all Bt rows (Br in {1, Bt})


def test_stripe_map_gated_split_covers_every_token_once(monkeypatch):
    """Gated split (cp 4, pair 2, split from page 16): over the 8 ranks, every position <= p is held exactly once in
    the split part and exactly twice (both pair members) in the replicated part."""
    sm = StripeMap(4, 64, sp=2, j0=16, R=20)
    s = _seq(0, 0, 9000, sm)
    p = 8999
    rep_total = spl_total = 0
    for g in range(4):
        for u in range(2):
            rj, rl, sj, sl = sm.rank_pages(s.gpages, s.end, g, u)
            assert all(sm.local_on(s.gpages[j], g, u) == l for j, l in zip(rj + sj, rl + sl))
            rep_total += tokens_upto(rj, p)
            spl_total += tokens_upto(sj, p)
    assert rep_total == 2 * 16 * 128 and spl_total == 9000 - 16 * 128
    monkeypatch.setattr(CPA, "SPL_MERGE", False)  # the two-part split step (ERGO_CP_SPL_MERGE=0)
    ix = CPA.decode_index([[s], [], [], []], 1, sm, 1, 1, 64, device=False)
    assert "rep" in ix and "spl" in ix
    monkeypatch.setattr(CPA, "SPL_MERGE", True)  # the default: one part (parity half of the rep pages + split pages)
    ix = CPA.decode_index([[s], [], [], []], 1, sm, 1, 1, 64, device=False)
    assert "rep" not in ix and "spl" in ix
    short = _seq(1, 0, 1500, sm)  # below the split start: no split part, no pair collectives
    assert "spl" not in CPA.decode_index([[short], [], [], []], 1, sm, 1, 1, 64, device=False)


def test_decode_index_static_only_when_dyn_off(monkeypatch):
    """ERGO_DECODE_DYN=0: static decode_gather only (also with cp_fixed_pages)."""
    monkeypatch.setattr(CPA, "CP_DYN", False)
    sm = StripeMap(4, 4096)
    rows = [[_seq(0, 0, 1_000_000, sm)], [_seq(1, 1, 3000, sm)], [_seq(2, 2, 900, sm)], [_seq(3, 3, 500, sm)]]
    for g in range(4):
        for fixed in (0, 8192):
            ix = CPA.decode_index(rows, 1, sm, g, 0, 4096, device=True, fixed_pages=fixed)["rep"]
            assert "pagesT" in ix and "pagesR" not in ix


def test_decode_index_picks_dyn_for_mixed_lengths_on_device(monkeypatch):
    """attn_decode_long.prefer_dyn: one 1M-token row with short ones -> flat work list (pagesI) when DYN_FLAT=1,
    or decode_gather_dyn per-row folds (pagesR) when DYN_FLAT=0."""
    monkeypatch.setattr(CPA, "CP_DYN", True)
    sm = StripeMap(4, 4096)
    rows = [[_seq(0, 0, 1_000_000, sm)], [_seq(1, 1, 3000, sm)], [_seq(2, 2, 900, sm)], [_seq(3, 3, 500, sm)]]
    # Default DYN_FLAT=1: Br=4 > 1 uses flat work list (pagesI)
    ix_flat = CPA.decode_index(rows, 1, sm, 0, 0, 4096, device=True)["rep"]
    assert "pagesI" in ix_flat and "pagesT" not in ix_flat
    # DYN_FLAT=0: falls back to decode_gather_dyn (pagesR)
    monkeypatch.setattr(CPA, "DYN_FLAT", 0)
    ix = CPA.decode_index(rows, 1, sm, 0, 0, 4096, device=True)["rep"]
    assert "pagesR" in ix and "pagesT" not in ix
    nf2 = ix["pagesR"].shape[0] // 4
    assert nf2 % 2 == 0 and ix["pagesR"].shape[1] == 128
    short = CPA.decode_index([[_seq(0, 0, 900, sm)], [], [], []], 1, sm, 0, 0, 4096, device=True)["rep"]
    assert "pagesT" in short  # one short row: the static kernel


def test_config_kv_dtype_contract():
    """/config kv_dtype as the AgentX tasks' evaluate.kv_dtype_ok expects (local BF16; global BF16 or E4M3)."""
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.service.frontend import kv_dtype_of
    assert kv_dtype_of(PRESETS["v1cp-c32"]) == "bfloat16"
    assert kv_dtype_of(PRESETS["v1cpsg8-c32"]) == {"local": "bfloat16", "global": "fp8_e4m3"}
    assert kv_dtype_of(PRESETS["v1cpsg8-c32-g64k"]) == {"local": "bfloat16", "global": "fp8_e4m3"}


def test_g64k_preset_fits_3900_pages():
    """v1cpsg8-c32-g64k at 3900 pages per rank: the gate is a multiple of the 8 stripes, the replicated region fits the
    pool, a 1M-token request fits one DP group's span."""
    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    from merlin.serving.ergo.service.scheduler import max_span_pages
    lay = PRESETS["v1cpsg8-c32-g64k"]
    sm = StripeMap(lay.attn_dp, 3900 - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages)  # asserts j0 % ns == 0
    assert 0 < sm.R < sm.P and sm.total_ids() == 23000
    assert max_span_pages(sm) * 128 >= 1 << 20


def test_kvquant_roundtrip_bounds():
    import torch
    from merlin.serving.ergo.neuron.engine.kvquant import E4M3_MAX, quantize, roundtrip
    x = torch.randn(64, 2, 128) * 30
    x8, s = quantize(x)
    assert x8.float().abs().max() <= E4M3_MAX and s.shape == (64, 2)
    assert float((roundtrip(x) - x).norm() / x.norm()) < 0.04  # E4M3's 3-bit mantissa


def _shape_of(part):
    if "pagesI" in part:
        return "pagesI", tuple(tuple(part[k].shape) for k in ("pagesI", "lensI", "rowsI", "firstI", "storeI", "trips"))
    kind = "pagesR" if "pagesR" in part else "pagesT" if "pagesT" in part else "kslot"
    return kind, tuple(part[kind].shape), tuple(part["lensT"].shape) if "lensT" in part else None


@pytest.mark.parametrize("dyn,flat", [(False, 0), (True, 0), (False, 1), (True, 1)])
def test_decode_index_shapes_and_kernel_are_rank_uniform(monkeypatch, dyn, flat):
    """j202: the first decode reaching global page 1 (position 128) hung (nrta status=5) when the page-1 rank alone
    switched decode_gather_dyn -> static. Every rank of the region must get the same index shapes and kernel."""
    monkeypatch.setattr(CPA, "CP_DYN", dyn)
    monkeypatch.setattr(CPA, "DYN_FLAT", flat)
    cases = [(StripeMap(4, 4096), [[_seq(0, 0, e, StripeMap(4, 4096))], [], [], []]) for e in
             (1, 2, 127, 128, 129, 130, 256, 257, 513, 70_000)]
    sm = StripeMap(4, 4096)
    cases.append((sm, [[_seq(0, 0, 1_000_000, sm)], [_seq(1, 1, 3000, sm)], [_seq(2, 2, 900, sm)], []]))
    cases.append((sm, [[_seq(0, 0, 129, sm), _seq(1, 0, 40, sm)], [_seq(2, 1, 600, sm)], [], []]))
    sg = StripeMap(4, 4096, sp=2, j0=16, R=2048)
    for e in (128, 129, 2048, 2049, 2050, 2177, 300_000):
        cases.append((sg, [[_seq(0, 0, e, sg)], [], [], []]))
    for smap, per_group in cases:
        B = max(len(x) for x in per_group)
        for dev in (True, False):
            for fixed in ((0, 8192) if dev else (0,)):
                shapes = set()
                for g in range(4):
                    for u in range(smap.sp):
                        ix = CPA.decode_index(per_group, B, smap, g, u, 4096, device=dev, fixed_pages=fixed)
                        shapes.add(tuple((p, _shape_of(ix[p])) for p in ("rep", "spl") if p in ix))
                assert len(shapes) == 1, (smap.sp, [s.end for x in per_group for s in x], dev, fixed, shapes)


def test_part_count_matches_rank_pages():
    for smap in (StripeMap(4, 4096), StripeMap(4, 4096, sp=2, j0=16, R=2048)):
        for e in (1, 127, 128, 129, 2048, 2049, 2177, 9000, 70_001):
            s = _seq(0, 0, e, smap)
            for g in range(4):
                for u in range(smap.sp):
                    rj, rl, sj, sl = smap.rank_pages(s.gpages, s.end, g, u)
                    assert CPA._part_count(smap, e, g, u, "rep") == (len(rl), tokens_upto(rj, e - 1))
                    if smap.sp > 1:
                        assert CPA._part_count(smap, e, g, u, "spl") == (len(sl), tokens_upto(sj, e - 1))


def test_index_counts_constant_time_match_lists(monkeypatch):
    """decode_index / prefill_index count keys and pages per rank with _part_count (O(1) per rank, not the page
    lists): same results as the list-based counts (rank_pages + tokens_upto)."""
    for smap in (StripeMap(4, 4096), StripeMap(4, 4096, sp=2, j0=16, R=2048)):
        for e in (1, 128, 129, 2049, 9000, 300_001):
            s = _seq(0, 0, e, smap)
            for g in range(4):
                for u in range(smap.sp):
                    rj, rl, sj, sl = smap.rank_pages(s.gpages, s.end, g, u)
                    monkeypatch.setattr(CPA, "SPL_MERGE", False)
                    ix = CPA.decode_index([[s], [], [], []], 1, smap, g, u, 4096, device=False)
                    assert float(ix["rep"]["lens"][0]) == tokens_upto(rj, e - 1)
                    if "spl" in ix:
                        assert float(ix["spl"]["lens"][0]) == tokens_upto(sj, e - 1)
                        monkeypatch.setattr(CPA, "SPL_MERGE", True)  # merged: rank u's parity half + its split pages
                        ixm = CPA.decode_index([[s], [], [], []], 1, smap, g, u, 4096, device=False)
                        assert "rep" not in ixm
                        assert float(ixm["spl"]["lens"][0]) == tokens_upto(rj[u::2] + sj, e - 1)


def test_spl_merge_default_on():
    assert CPA.SPL_MERGE is True


def test_spec_decode_rows_take_the_warmed_br_on_the_flat_list(monkeypatch):
    """attn (j672: a batched-DSPARK decode step with lone rows in groups 0 and 2 compiled attn_cp_dec at Br 2 on
    demand): with cp_dyn_flat on and cp_fixed_pages, a spec step's plain part keeps Br = Bt (the warmed decode shape;
    padding rows add no flat items), a lone row Br 1; decode_gather_dyn (cp_dyn_flat 0) keeps the verify block's
    pow2 rows."""
    monkeypatch.setattr(CPA, "CP_DYN", True)
    monkeypatch.setattr(CPA, "SHARED_S", 0)
    sm = StripeMap(4, 4096)
    rows = [[_seq(0, 0, 328, sm)], [], [_seq(1, 2, 325, sm)], []]
    for flat, want in ((1, 32), (0, 2)):
        monkeypatch.setattr(CPA, "DYN_FLAT", flat)
        ix = CPA.decode_index(rows, 8, sm, 0, 0, 4096, device=True, fixed_pages=2048, spec=True)["rep"]
        assert ix["ridx"].shape[0] == want, (flat, ix["ridx"].shape)
        assert ("pagesI" in ix) == bool(flat)
    monkeypatch.setattr(CPA, "DYN_FLAT", 1)
    lone = CPA.decode_index([[_seq(0, 0, 328, sm)], [], [], []], 8, sm, 0, 0, 4096, device=True, fixed_pages=2048,
                            spec=True)["rep"]
    assert lone["ridx"].shape[0] == 1

