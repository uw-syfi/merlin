"""dspark/ring_check.py on the CPU: it passes on the drafter's own methods, and on a queue that runs a region only when
its output is waited for (as the device may) it fails exactly when the wait before an eager write is missing."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.dspark import ring_check  # noqa: E402
from merlin.serving.ergo.dspark.switch import SwitchDrafter  # noqa: E402


class _Late(torch.Tensor):
    """A ring tensor on a late device: reading it back runs the queue first; copy_ does not."""

    def cpu(self):
        for f in _Late.queue:
            f()
        _Late.queue.clear()
        return self.as_subclass(torch.Tensor).clone()


def _late_ring(waits: bool):
    _Late.queue = []

    class Ring(SwitchDrafter):
        def _launch(self, name, fn, *a, **k):
            a = [t.as_subclass(torch.Tensor) for t in a]
            _Late.queue.append(lambda: fn(*a, **k))

        def _wait_rings(self):
            if waits:
                self.RP.cpu()
    o = ring_check.make_ring(torch.device("cpu"), 128, 2, Ring)
    o.RK, o.RV = [t.as_subclass(_Late) for t in o.RK], [t.as_subclass(_Late) for t in o.RV]
    o.RP = o.RP.as_subclass(_Late)
    return o


def test_passes_on_the_drafters_methods():
    res = ring_check.run(ring_check.make_ring(torch.device("cpu"), 256, 2), 2)
    assert res["ok"] and res["overtaken"] == [0, 0], res


@pytest.mark.parametrize("waits", [True, False])
def test_a_late_queue_needs_the_wait(waits):
    res = ring_check.run(_late_ring(waits), 1)
    assert res["overtaken"] == [256]  # the unordered write is overtaken either way
    bad = {e["case"] for e in res["errors"]}
    assert res["ok"] == waits and (waits or {"launch, reset", "launch, hand over (other)"} <= bad), res
