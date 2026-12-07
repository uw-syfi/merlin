"""CPU BIRSim smoke test for GLM-5.3-Flash's `hc_post_tkg` NKI kernel (no Trainium hardware required).

Compiles `merlin.serving.glm5_flash.neuron.ops.mhc_nki.hc_post_tkg` to a real Trainium2 NEFF
via `neuronx-cc` (`StandaloneKernel(..., target="trn2", _enable_simulation=True)`) on synthetic
weights and executes it in CPU BIRSim, checking bitwise parity against `mhc.hc_post_torch`.
Skips cleanly on plain laptops/CI hosts without the Neuron SDK (`nki` / `neuronx-cc`).
"""

from __future__ import annotations

import pytest

from merlin.serving.glm5_flash.sim.birsim import has_birsim


@pytest.mark.skipif(not has_birsim(), reason="nki / neuronx-cc BIRSim not installed on this host")
def test_mhc_post_birsim_smoke():
    import ml_dtypes
    import numpy as np
    import torch

    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.neuron.ops.mhc_nki import hc_post_tkg
    from merlin.serving.glm5_flash.sim.birsim import birsim_run

    n, h = 2, 4096
    g = torch.Generator().manual_seed(0)
    streams = (torch.randn(n, 4, h, generator=g) * 0.5).to(torch.bfloat16)
    y = 0.3 * torch.randn(n, h, generator=g)  # fp32 RS sum
    post = torch.rand(n, 4, generator=g) * 2.0
    comb = torch.rand(n, 4, 4, generator=g) / 4.0
    coef = torch.cat([post, comb.reshape(n, 16)], dim=1).contiguous()

    ref = mhc.hc_post_torch(y, streams, post, comb)

    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    out = birsim_run(
        hc_post_tkg,
        2,
        {"y": y.numpy(), "streams": bf(streams), "coef": coef.numpy()},
    )
    out0 = out[0] if isinstance(out, (tuple, list)) else out
    arr = np.ascontiguousarray(np.asarray(out0))
    got = torch.from_numpy(arr.view(np.int16).copy()).view(torch.bfloat16).reshape(n, 4, h)
    assert torch.equal(got, ref), f"BIRSim hc_post_tkg mismatch: max_abs={(got.float() - ref.float()).abs().max()}"
