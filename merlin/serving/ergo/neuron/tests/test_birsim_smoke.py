"""Optional CPU BIRSim smoke test (`StandaloneKernel(..., _enable_simulation=True)`).

Runs inside `ergo-dev:local` (where `nki` + `neuronx-cc` are installed, zero Neuron hardware
required) and skips cleanly on plain CPU CI hosts without the Neuron SDK.
"""

from __future__ import annotations

import pytest

from merlin.serving.ergo.sim.birsim import birsim_run, has_birsim

pytestmark = pytest.mark.skipif(not has_birsim(), reason="Neuron NKI SDK / BIRSim not installed")


def test_birsim_add_scalar_smoke():
    import numpy as np

    from merlin.serving.ergo.neuron.smoke.add_kernel import add_scalar

    x = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    out = birsim_run(add_scalar, 2, {"x": x, "c": 2.5}, lnc=2)
    np.testing.assert_allclose(np.asarray(out), x + 2.5, rtol=1e-5, atol=1e-5)
