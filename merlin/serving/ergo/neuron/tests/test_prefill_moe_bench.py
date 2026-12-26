"""`neuron.bench.prefill_moe_bench`: decision lines, forced routing, #223's kernel edit, and a full CPU run of it."""
from __future__ import annotations

import base64
import json
import zlib

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.bench import prefill_moe_bench as B  # noqa: E402


def _pipe(costs: dict, floor: float = 0.4, **extra) -> dict:
    """{arm: ms} of a layer whose pieces cost `costs` (0 when not named)."""
    ms, v = {}, floor + sum(costs.values())
    for i, (arm, _, _) in enumerate(B.CHAIN):
        ms[arm] = v
        if i < len(B.PIECES):
            v -= costs.get(B.PIECES[i], 0.0)
    return dict(ms, served=ms["copy"], sq223=ms["copy"], **extra)


def test_chain_costs_add_up_and_lines():
    assert len(B.CHAIN) == len(B.PIECES) + 1
    base = dict(kernel=4.0, route_ag=0.1, rows_ag=1.0, reduce_scatter=1.5, final_ag=0.3)
    d = B.decide(_pipe(base, floor=0.3))
    assert d["verdict"] == "STOP" and d["rest_ms"] == pytest.approx(0.3)
    assert sum(d["cost_ms"].values()) == pytest.approx(7.2)
    d = B.decide(_pipe(dict(base, plane_sum=0.4, cat=0.5, tables=0.6)))
    assert d["verdict"] == "GO" and d["removable_ms"] == pytest.approx(1.5)
    d = B.decide(_pipe(dict(base, plane_sum=0.2, cat=0.2, router=0.5)))
    assert d["verdict"] == "HOLD" and d["removable_ms"] == pytest.approx(0.4)


def test_unresolved_differences_do_not_count():
    p = _pipe(dict(kernel=4.0, plane_sum=0.6, cat=0.6))
    p["served"] = p["copy"] + 0.4  # A/A difference 0.4: nothing below 0.8 is resolved
    d = B.decide(p)
    assert d["noise_ms"] == pytest.approx(0.8) and d["removable_ms"] == 0 and d["verdict"] == "HOLD"
    assert B.decide(_pipe(dict(plane_sum=0.6, cat=0.6)), spread=0.7)["removable_ms"] == 0


def test_findings():
    p = _pipe(dict(kernel=4.0, cat=1.0), balanced=3.0, served_1024=5.0, compact_1024=2.0, k_1=3.0, k_64=3.6)
    p["sq223"] = p["copy"] - 0.12
    f = B.decide(p, {"served": p["served"] + 1.1})["findings"]
    assert f["contention"]["k_64"] == pytest.approx(1.2) and f["in_region_ms"] == pytest.approx(0.4)
    assert f["readback_ms"] == pytest.approx(1.1) and f["padding_at_1024_ms"] == pytest.approx(3.0)
    assert f["imbalance_ms"] == pytest.approx(2.4) and f["sq223_ms"] == pytest.approx(0.12)


def test_routing_inputs():
    T, E = 4096, 256
    c = B.skew_counts(E, T, 3)
    ids = B.route_ids(c, T, 22)
    assert ids.shape == (T, 8) and all(len(set(r)) == 8 for r in ids[:64].tolist())
    got = torch.bincount(ids.reshape(-1), minlength=E)
    assert 0.4 * T < int(got.max()) < 0.75 * T
    rec = got.numpy().astype("<u2")
    back = B.counts_from_b64(base64.b64encode(zlib.compress(rec.tobytes())).decode())
    assert torch.equal(back, got)
    again = torch.bincount(B.route_ids(back, T, 5).reshape(-1), minlength=E)
    assert int((again - got).abs().max()) < 5 * T ** 0.5
    bal = B.balanced_ids(T, E, 21)
    assert torch.equal(torch.bincount(bal.reshape(-1), minlength=E), torch.full((E,), T * 8 // E))


def test_rows_route_to_the_intended_experts():
    H, E = 2048, 32
    Q = B.orthonormal_gate(H, E)
    ids = B.route_ids(B.skew_counts(E, 200, 1), 200, 2)
    x = B.rows_for(ids, Q, 3)
    assert float((x.square().mean(1) - 1).abs().max()) < 1e-4
    s = x.to(torch.bfloat16).float() @ Q.to(torch.bfloat16).float()  # as the router sees them
    assert torch.equal(s.topk(8, 1).indices.sort(1).values, ids.sort(1).values)
    assert float(s.gather(1, ids).min() - s.scatter(1, ids, -9.0).max()) > 0.5


def test_padding_bucket_is_the_served_one():
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    assert NO.SP_TQ == B.parser().parse_args([]).R


def test_sq223_kernel_is_bitwise_on_packed_weights(tmp_path):
    """The kernel built from #223's edit differs from the served one and gives the same planes (NKI simulator)."""
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    import numpy as np
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops import moe, moe_e4m1, moe_layout
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    f = B.sq223_kernel(str(tmp_path))
    assert "op=nl.square,\n                        data=hr" in B.sq223_source()
    g = torch.Generator().manual_seed(7)
    T, Hd, I, E, E_L = 140, 2048, 4096, 16, 2
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    ids[:, 0], ids[:, 1:] = 3, torch.where(ids[:, 1:] == 3, 4, ids[:, 1:])
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    ka = moe_layout.kernel_args(rand_fp8(g, E_L, Hd, I), rand_pow2(g, E_L, I, lo=-13, hi=-9),
                                rand_fp8(g, E_L, I, Hd), rand_pow2(g, E_L, Hd, lo=-10, hi=-6), qblocked=True)
    W, _ = prefill_capacity_static(T, E_L, 1, 1)
    tb = moe.prefill_tables_det_balanced(ids, w, torch.tensor([3, 9]), W)
    bf = x.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    args = [bf, moe_e4m1.e4m1_weight(ka["up"])[0].numpy(), ka["up_s2t"].numpy(),
            moe_e4m1.e4m1_weight(ka["down"])[0].numpy(), ka["down_s"].numpy(), np.ones((E_L, Hd), np.float32),
            *(tb[k].numpy() for k in ("item_e", "item_src", "n_items"))]
    kw = dict(dn_qb=True, slot_w=tb["slot_w"].numpy(), planes_bf16=True, x_exact=True, fepi=True, pipe=True, e4m1=2)
    a, b = (np.asarray(nki.simulate(nki.jit(k))[2](*args, **kw)).view(np.uint16).reshape(2, T + 1, Hd)[:, :T]
            for k in (moe_ep_prefill, f))
    assert a.any() and np.array_equal(a, b)


@pytest.mark.slow
def test_cpu_run(tmp_path):
    """4 gloo ranks, NKI simulator: every arm runs and matches the served layer bit for bit."""
    pytest.importorskip("nki")
    pytest.importorskip("libtorch_neuronx_lite")
    rc = B.main(["--cpu", "--world", "4", "--R", "64", "--rounds", "1", "--n-sync", "1", "--n-pipe", "1",
                 "--out", str(tmp_path)])
    res = json.loads((tmp_path / "prefill_moe_bench.json").read_text())
    assert rc == 0 and not res["failed"]
    checks = [r for r in res["rows"] if r["kind"] == "check"]
    assert len(checks) == 4 * (len(B.layer_arms()) + 1) and all(c["bitwise"] for c in checks)
    assert res["decision"]["verdict"] in ("STOP", "HOLD", "GO")
