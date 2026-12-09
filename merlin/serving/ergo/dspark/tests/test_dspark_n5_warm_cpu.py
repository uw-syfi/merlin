"""dspark_n=5/6 at C32 (verify blocks of S=6/7 rows; attn's shared KV read in runs of ERGO_CP_SHARED_S=4): each block
is two runs (4 + 2 / 4 + 3), so warm-up verify cases take explicit layouts (batch_drafter.shared_layouts) that put
every decode row bucket's CP shared index in both of decode_index's group counts — G = Bt / SS (case a) and
Bt / SS + ng * (SS - 1) (case b, 'mix') — while leaving S == SS unchanged."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _G(per_group, B, SS):
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    sm = StripeMap(4, 3599, 2, 262144 // 128, 3131)
    old = CA.SHARED_S
    CA.SHARED_S = SS
    try:
        ix = CA.decode_index(per_group, B, sm, 0, 0, 3600, True, fixed_pages=2048, spec=True)
    finally:
        CA.SHARED_S = old
    part = ix.get("rep") or ix.get("spl")
    return int(part["ridx"].shape[0]) // SS if "rdst" in part else None


@pytest.mark.parametrize("S,SS", [(4, 4), (6, 4), (5, 4), (7, 4), (8, 4)])
def test_warm_layouts_cover_both_shared_buckets(monkeypatch, S, SS):
    from merlin.serving.ergo.dspark import batch_drafter as BD
    from merlin.serving.ergo.dspark import drafter as DR
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    monkeypatch.setattr(CA, "SHARED_S", SS)
    monkeypatch.setattr(NO, "DECODE_ROWS", (8, 16, 32, 64, 256, 1024))
    monkeypatch.setattr(NO, "DECODE_ATTN_ROWS", None)
    sm = StripeMap(4, 3599, 2, 262144 // 128, 3131)
    ops = SimpleNamespace(cp=4, dp=4, ns=8, smap=sm, options={"cp_fixed_pages": 2048}, dspark=SimpleNamespace(n=S - 1))
    ops.shape_key = lambda c: (c["kind"], c["B"], c["ctx"])
    ops.shape_parts = lambda c: [ops.shape_key(c)]
    prof = SimpleNamespace(dspark_batch_rows=32, max_decode_rows=8, max_context=1 << 20)
    monkeypatch.setattr("merlin.serving.ergo.neuron.engine.warmup.past_gate_ctx", lambda *a: 0)
    cases = [c for c in BD.warm_cases_b(prof, ops, 4, [8192]) if c["kind"] == "specb_verify" and "lay" not in c]
    by_r = {}
    for c in cases:
        b = DR.warm_batch(c, 1, 4, 3600, 128, cp=4, smap=sm)
        per_group = [[s for s in b.seqs if s.group == g] for g in range(4)]
        for rid, sp in b.spec.items():
            assert sp["n"] == S - 1
            rows = sorted(s.start for s in b.seqs if s.rid == rid)
            assert len(rows) == (S if sp["drafts"] else 1) and rows == list(range(rows[0], rows[0] + len(rows)))
        assert max(len(v) for v in per_group) <= c["B"] and NO.bucket(max(len(v) for v in per_group), NO.DECODE_ROWS) == c["B"]
        assert any(len([s for s in v if s.rid in b.spec and b.spec[s.rid]["drafts"]]) for v in per_group)
        by_r.setdefault(c["B"], set()).add(_G(per_group, c["B"], SS))
        if S == SS:
            assert "nv" not in c and "np" not in c
    for r, gs in by_r.items():
        if r < S:
            continue
        Bt = 4 * r
        want = {Bt // SS, Bt // SS + 4 * (SS - 1)}
        if S != SS and len(BD.shared_layouts(r, S, SS)) == 1:
            want = {Bt // SS}
        assert gs == want, (S, SS, r, gs)
