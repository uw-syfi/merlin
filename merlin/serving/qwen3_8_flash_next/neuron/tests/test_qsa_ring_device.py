"""Device: the QSA raw-key ring writes (ops/qsa.py `indexer_compress_write`, ops/qsa_sharded.py `compress_write`)
compiled on a NeuronCore over test_qsa_sharded's `ring_script` (chunks ending and resuming mid-group, decode and MTP
verify rows, rejected drafts, padded rows), random weights, no checkpoint.

Run: python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_ring_device.py -q
from a fresh temp working directory (neuronx-cc writes its log there). It runs on the first of the given cores
(NEURON_RT_VISIBLE_CORES) and sets NEURON_RT_ROOT_COMM_ID when unset: NRT loads collectives with every NEFF and
refuses a NEFF without it (NRT_INVALID). Checks:
  - every complete group's compressed key (global cache and its owner shard) is within bf16 rounding of the CPU
    reference compression of its tokens' latest raw keys (a wrong or stale raw key moves it by O(1));
  - the ring rows of every block a request owns equal the CPU run's bit for bit (pure data movement).
"""

from __future__ import annotations

import os

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.service.profiles import free_port, service_cores

os.environ["NEURON_RT_VISIBLE_CORES"] = str(service_cores(1)[0])
os.environ["NEURON_RT_NUM_CORES"] = "1"
os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{free_port()}")

try:
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    rt.backend()
    HAVE_DEV = True
except Exception:  # noqa: BLE001 - CPU host: no lite runtime
    HAVE_DEV = False

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_sharded as TS

pytestmark = pytest.mark.skipif(not HAVE_DEV, reason="needs a NeuronCore")
TOL = 2e-2  # bf16 rounding of the device's norm / RoPE vs the CPU reference


@pytest.mark.parametrize("mtp_k", [0, 1])
def test_ring_on_device(mtp_k):
    W = {"w": TS.random_qsa_weights(), "tab": Q.make_rope_table(4096)}
    dev_run, cpu_run = TS.RingRun(W, mtp_k, dev=rt.device(0)), TS.RingRun(W, mtp_k)
    TS.ring_script(dev_run)
    TS.ring_script(cpu_run)
    dev_run.check(TOL)
    for got, want in [(dev_run.gc, cpu_run.gc)] + list(zip(dev_run.lc, cpu_run.lc)):
        assert torch.equal(got["raw"].cpu()[1:], want["raw"][1:])  # block 0 (NULL) takes the discarded writes
