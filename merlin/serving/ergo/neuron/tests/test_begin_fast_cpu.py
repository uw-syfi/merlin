"""BEGIN_FAST / BEGIN_FAST2 / FLAT_VEC bit-identity tests (8ecfea7 + a85b7f4): NeuronOps.begin's CP decode index
and flat_index work-list builders produce bit-identical tensors to the per-row reference loops across C32 / C32F8
gated split layouts, below/across/past the gate, merged and separate split parts, device and host forms."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _keep_neuron_ops_globals(monkeypatch):
    """NeuronOps.__init__ sets module globals neuron_ops.MM / EPS (mm_dtype float32 here): restore them after each
    test so later tests in the same process keep the bf16 defaults."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    monkeypatch.setattr(NO, "MM", NO.MM)
    monkeypatch.setattr(NO, "EPS", NO.EPS)
    yield


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), (path, sorted(a), sorted(b) if isinstance(b, dict) else b)
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), (path, type(b))
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), path
    else:
        assert a == b, (path, a, b)


def _groups(case, ctx, smap):
    from merlin.serving.ergo.dspark.batch_drafter import warm_batch_b
    r, mix = case
    b = warm_batch_b(dict(kind="specb_verify", B=r, ctx=ctx, mix=mix), 7, 4, 3600, 128, cp=4, n=3, smap=smap)
    return [[s for s in b.seqs if s.group == g] for g in range(4)], r


@pytest.mark.parametrize("ctx", [8192, 131072, 393216])
@pytest.mark.parametrize("case", [(8, False), (16, False), (24, True), (32, False), (32, True), (1, False)])
@pytest.mark.parametrize("device", [True, False])
def test_begin_fast_decode_index_identical(monkeypatch, ctx, case, device):
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    monkeypatch.setattr(CPA, "SHARED_S", 4)
    sm = StripeMap(4, 3599, 2, 262144 // 128, 3131)
    per_group, r = _groups(case, ctx, sm)
    B = max(len(x) for x in per_group)
    for g, u in ((0, 0), (1, 1), (3, 0)):
        outs = []
        for fast in (False, True):
            monkeypatch.setattr(CPA, "BEGIN_FAST", fast)
            outs.append(CPA.decode_index(per_group, B, sm, g, u, 3600, device, fixed_pages=2048, spec=True))
        _same(outs[0], outs[1])


def _ops(monkeypatch, cp):
    from types import SimpleNamespace

    from merlin.serving.ergo.neuron.engine.layout import get as LG
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.tests.test_neuron_ops_dp_cpu import _cfg, _layout
    cfg = _cfg(16)
    lay = LG("v1cpsg8-c32") if cp else _layout(16, 4, False)
    ops = NeuronOps(cfg, lay, 0, Synth(cfg, 3), 3600, 128, SimpleNamespace(), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.cp_impl = "nki"  # device index forms (begin is host-only)
    ops.set_option("cp_fixed_pages", 2048)
    return ops


@pytest.mark.parametrize("cp", [True, False])
@pytest.mark.parametrize("ctx", [8192, 393216])
@pytest.mark.parametrize("case", [(32, False), (24, True), (1, False)])
def test_begin_fast_launches_identical(monkeypatch, cp, ctx, case):
    """NeuronOps.begin with BEGIN_FAST on/off produces identical launch index tensors."""
    from merlin.serving.ergo.dspark.batch_drafter import warm_batch_b
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.model import Step
    monkeypatch.setattr(CPA, "SHARED_S", 4)
    ops = _ops(monkeypatch, cp)
    if not cp and ctx > 100000:
        pytest.skip("non-CP global pools: a 393k context exceeds the page pool")
    r, mix = case
    b = warm_batch_b(dict(kind="specb_verify", B=r, ctx=ctx, mix=mix), 7, 4, 3600, 128, cp=4 if cp else 1, n=3,
                     smap=ops.smap)
    seqs = [s for s in b.seqs if s.group == ops.g]
    spans, r0 = [], 0
    for s in seqs:
        spans.append((r0, r0 + s.n))
        r0 += s.n
    step = Step(b, seqs, spans, {})
    R = ops.plan_rows(step)
    outs = []
    for fast in (False, True):
        monkeypatch.setattr(CPA, "BEGIN_FAST", fast)
        ops.begin(step, R)
        outs.append([dict(B=ln["B"], Tq=ln["Tq"], idx=ln["idx"]) for ln in ops.launches])
    assert len(outs[0]) == len(outs[1])
    for a, b_ in zip(*outs):
        _same(a, b_)


def test_begin_fast_defaults_on():
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    assert CPA.BEGIN_FAST is True
    assert CPA.BEGIN_FAST2 is True
    assert DL.FLAT_VEC is True


def _rows_batch(groups_spec, ctxs, smap, gp, lp, seed=0):
    """A verify step: groups_spec[g] = list of block sizes S (S consecutive one-token rows of one rid; 1 = plain)."""
    import random

    from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, SeqRows, window_first_page
    from merlin.serving.ergo.neuron.engine.warmup import _gated, gated_pages
    rng = random.Random(seed)
    per_group, rid = [], 0
    for g, blocks in enumerate(groups_spec):
        seqs = []
        for S in blocks:
            ctx = rng.choice(ctxs)
            npg = -(-ctx // PAGE)
            gpages = gated_pages(smap, npg, rid) if _gated(smap) else [((j // 4 + rid) % (gp - 1)) * 4 + j % 4
                                                                       for j in range(npg)]
            p = ctx - S
            lb = window_first_page(p)
            lpages = [(lb + i + 7 * rid) % (lp - 1) for i in range((ctx - 1) // PAGE - lb + 1)]
            for t in range(S):
                seqs.append(SeqRows(rid, g, p + t, [3], gpages, lb, lpages, True))
            rid += 1
        per_group.append(seqs)
    return per_group


_F2_LAYOUTS = {
    "n6": [[7, 7, 7, 7, 1, 1, 1, 1]] * 4,
    "n6-uneven": [[7, 7, 7, 7, 1, 1, 1, 1], [7, 7, 1, 1], [7, 1, 1, 1, 1, 1, 1], []],
    "n3": [[4] * 8] * 4,
    "mix47": [[7, 7, 7, 7, 4], [7, 7, 4, 4, 4, 4], [7] + [4] * 6, [4] * 8],
    "s16-n1": [[2] * 16] * 4,
    "s16-n3-plain": [[4] * 6 + [1] * 8] * 4,
    "s16-plain": [[1] * 16] * 4,
    "lone": [[1], [], [], []],
}


@pytest.mark.parametrize("layout", sorted(_F2_LAYOUTS))
@pytest.mark.parametrize("prof", ["C32", "C32F8"])
@pytest.mark.parametrize("ctxs", [(8192, 20000), (131072, 200000), (300000, 120000, 700000)])
@pytest.mark.parametrize("merge", [True, False])
def test_begin_fast2_decode_index_identical(monkeypatch, layout, prof, ctxs, merge):
    """BEGIN_FAST2 + FLAT_VEC produce bit-identical decode_index tensors on served C32/C32F8 layouts across
    verify/plain/mixed layouts, below/across/past the gate, merged and separate split parts, device and host forms."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.layout import get as LG
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    from merlin.serving.ergo.service import settings as S
    p = S.get(prof)
    lay = LG(p.layout)
    sm = StripeMap(lay.attn_dp, p.global_pages - 1, 2, lay.kv_split_from // 128, lay.kv_split_rep_pages or None)
    monkeypatch.setattr(CPA, "SHARED_S", 4)
    monkeypatch.setattr(CPA, "SPL_MERGE", merge)
    per_group = _rows_batch(_F2_LAYOUTS[layout], ctxs, sm, p.global_pages, p.local_pages)
    B = NO.bucket(max(1, max(len(x) for x in per_group)), (1, 8, 16, 32, 64))
    for g in range(sm.cp):
        for u in range(sm.sp):
            for device in (True, False):
                outs = []
                for f2 in (False, True):
                    monkeypatch.setattr(CPA, "BEGIN_FAST2", f2)
                    monkeypatch.setattr(DL, "FLAT_VEC", f2)
                    outs.append(CPA.decode_index(per_group, B, sm, g, u, p.global_pages, device, fixed_pages=2048,
                                                 spec=True))
                _same(outs[0], outs[1])


def test_part_keys_equal_part_count():
    """_part_keys over many ends == _part_count per end: rep / spl / mrg, gated, split from page 0, no split."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    ends = list(range(1, 3000, 7)) + list(range(262000, 266000, 13)) + [700001, 1048576, 128, 129, 2048 * 128 + 1]
    for sm in (StripeMap(4, 10399, 2, 2048, 1700), StripeMap(4, 3599, 2, 0, None), StripeMap(4, 3599, 1, 1 << 60, None)):
        for g in range(sm.cp):
            for u in range(max(1, sm.sp)):
                for part in (("rep", "spl", "mrg") if sm.sp > 1 else ("rep",)):
                    assert CPA._part_keys(sm, ends, g, u, part) == [CPA._part_count(sm, e, g, u, part)[1] for e in ends]


@pytest.mark.parametrize("ctx", [8192, 393216])
@pytest.mark.parametrize("case", [(32, False), (24, True), (1, False)])
def test_begin_fast2_launches_identical(monkeypatch, ctx, case):
    """NeuronOps.begin with BEGIN_FAST2 on/off produces identical launch index tensors."""
    from merlin.serving.ergo.dspark.batch_drafter import warm_batch_b
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.model import Step
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    monkeypatch.setattr(CPA, "SHARED_S", 4)
    monkeypatch.setattr(CPA, "BEGIN_FAST", True)
    ops = _ops(monkeypatch, True)
    r, mix = case
    b = warm_batch_b(dict(kind="specb_verify", B=r, ctx=ctx, mix=mix, dn=6), 7, 4, 3600, 128, cp=4, smap=ops.smap)
    seqs = [s for s in b.seqs if s.group == ops.g]
    spans, r0 = [], 0
    for s in seqs:
        spans.append((r0, r0 + s.n))
        r0 += s.n
    step = Step(b, seqs, spans, {})
    R = ops.plan_rows(step)
    outs = []
    for f2 in (False, True):
        monkeypatch.setattr(CPA, "BEGIN_FAST2", f2)
        monkeypatch.setattr(DL, "FLAT_VEC", f2)
        ops.begin(step, R)
        outs.append([dict(B=ln["B"], Tq=ln["Tq"], idx=ln["idx"]) for ln in ops.launches])
    assert len(outs[0]) == len(outs[1])
    for a, b_ in zip(*outs):
        _same(a, b_)


@pytest.mark.parametrize("S", [1, 4, 7])
@pytest.mark.parametrize("R", [1, 2])
def test_flat_index_vec_identical(monkeypatch, S, R):
    """flat_index with FLAT_VEC (whole-array fills) == per-group loop across random lengths, empty groups, S, R."""
    import random

    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
    rng = random.Random(S * 10 + R)
    for _ in range(30):
        G = rng.choice([1, 3, 8, 16, 32])
        Br, n = G * S, rng.choice([128, 512, 2048])
        locs, lens = [], []
        for j in range(G):
            k = rng.choice([0, 0, rng.randrange(1, n * 128 + 1)])
            npg = -(-k // 128)
            locs.append([rng.randrange(0, 9000) for _ in range(npg + rng.choice([0, 0, 3]))][:n])
            lens += [max(0, k - rng.randrange(0, 4)) if i else k for i in range(S)]
        outs = []
        for vec in (False, True):
            monkeypatch.setattr(DL, "FLAT_VEC", vec)
            outs.append(DL.flat_index(locs, lens, Br, n, R, S=S))
        _same(outs[0], outs[1])
