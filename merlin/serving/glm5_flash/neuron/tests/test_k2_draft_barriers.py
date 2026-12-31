"""glm-agentx-uc-c64 plan 14 (after j25), CPU, ~2.5 min per bucket: the k 2 pool's draft region (`spec_vp.r_spec_mtp_vp` at
n = 3) compiled by neuronx-cc as served, at every bucket: no core reads a shared tensor that no CoreBarrier puts after
the other core's write. Before `spec_vp.rows3` it fails at every bucket but 131,072: the chained pass's positions and
arena bases (select.42 / select.47) -> stale scatter indices on core 1 (j25's out-of-bounds dsa.py:2080)."""

import shutil

import pytest

from merlin.serving.glm5_flash.bench import block_gate as BG

pytestmark = pytest.mark.skipif(shutil.which("neuronx-cc") is None, reason="needs neuronx-cc")
CC = "--logfile-verbose=info --internal-backend-options=--enable-perf-sim"


@pytest.mark.parametrize("C", [131072 * i for i in range(1, 9)])
def test_no_unordered_cross_core_read(tmp_path, C):
    rec = BG.run_case(f"k2l4n:24:{C}:0", tmp_path, 3600, CC, 1, only="spec_mtp")
    b = rec["barriers"]
    print(C, b)
    assert rec["compiled"] and b["modules"] == len(rec["modules"]) == 1 and b["reads"] > 0, rec.get("error")
    assert not b["bad"], b["bad"]
    assert rec["ok"], rec["codes"]
