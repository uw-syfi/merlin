"""The pure parts of `bench/moe_rows_bench.py`: routing, row selection, the output check and the verdict."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.bench import moe_rows_bench as B  # noqa: E402

LOCAL = [8, 9, 10, 11]


def test_routing_is_the_busiest_rank():
    ids, w = B.routing(B.BUSY, LOCAL)
    hit = torch.stack([(ids == e).any(1) for e in LOCAL], 1)
    assert hit.sum(0).tolist() == [40, 8, 4, 3] and int(hit.any(1).sum()) == 50
    assert int((ids[:, 0] >= 0).sum()) == B.VALID and bool((w[ids[:, 0] < 0] == 0).all())
    assert all(len(set(r.tolist())) == 8 for r in ids if r[0] >= 0)


@pytest.mark.parametrize("J,spans", [(64, B.BUSY), (32, B.SMALL), (64, ())])
def test_selected_rows_lose_no_route(J, spans):
    from merlin.serving.ergo.neuron.ops import moe
    ids, w = B.routing(spans, LOCAL, seed=3)
    loc = torch.tensor(LOCAL, dtype=torch.int32)
    sel, i_, w_, back = B.select_rows(ids, w, loc, J)

    def routes(tb, row):  # {(original row, slot): weight} of a work table
        n = i_.shape[0] if row is not None else ids.shape[0]
        return {(int(row[t]) if row is not None else int(t), int(s)): float(v) for t, s, v in
                zip(tb["row_tok"][:, 0], tb["row_slot"][:, 0], tb["row_w"][:, 0]) if t < n}
    want = routes(moe.ep_tables_dev(ids, w, loc, RC=512), None)
    assert routes(moe.ep_tables_dev(i_, w_, loc, RC=4 * J), sel) == want
    assert len(want) == sum(b - a for a, b in spans)
    y = torch.cat([sel.float() + 1, torch.zeros(1)])[back]  # row t comes back to row t, the others read the zero row
    hit = (ids.unsqueeze(-1) == loc).any(-1).any(-1)
    assert torch.equal(y, torch.where(hit, torch.arange(B.T) + 1.0, torch.zeros(B.T)))


def test_worst_row_sees_leftovers():
    ref = torch.zeros(4, 8)
    ref[1] = 1.0
    assert B.worst_row(ref.clone(), ref) == 0.0
    bad = ref.clone()
    bad[2, 3] = 1e-9
    assert B.worst_row(bad, ref) == float("inf")


@pytest.mark.parametrize("save,noise,verdict", [(0.30, 0.005, "PASS"), (0.05, 0.005, "STOP"), (0.30, 0.05, "VOID"),
                                                (0.125, 0.01, "VOID")])
def test_verdict(save, noise, verdict):
    ms = dict(t128=1.0, t128b=1.0 + noise, t64=1.0 - save, t64_r128=0.7, t64_ct1=0.9, t128_0=0.13, t64_0=0.1,
              full128=1.3, full64=1.3 - save)
    d = B.decide({k: [v + r * 0.1 for r in range(5)] for k, v in ms.items()})  # (drift common to a round cancels)
    assert d["verdict"] == verdict and d["save_ms"] == pytest.approx(save)
    s = d["step_save_ms"]["0.13"]
    assert s["overflow_second_call"] < s["overflow_in_kernel"] < 63 * save
