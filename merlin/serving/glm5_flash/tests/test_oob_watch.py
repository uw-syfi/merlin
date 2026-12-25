"""glm-agentx-uc-c64 plan 14 (after j25): a ladder stops at the runtime's first out-of-bounds report, warm-up included,
and names it (bench/oob_watch.py, pd_fuse_ladder.spawn / launch, k1_ladder.launch)."""

import json
import time
from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.bench import k1_ladder as KL
from merlin.serving.glm5_flash.bench import oob_watch as OW
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL
from merlin.serving.glm5_flash.service import settings as S

REPORT = """2026-Dec-24 21:41:50.722998   102:2121  ERROR  TDRV:exec_process_custom_notification        nd8:nc7:h_model.id1134: \
Received notification generated at runtime: scatter/gather (indirect memory copy via vector DGE) out-of-bound access. \
model name = module.neff. device IP = 0x00008045dde4bc80, neff instruction index = 1189
2026-Dec-24 21:41:50.723113   102:2121  ERROR  TDRV:oob_debug_log_source_info
scatter/gather (indirect memory copy via vector DGE) out-of-bound access
model=module.neff
nd8:nc7 neff_idx=1189 subgraph=1 engine=GPSIMD
Source location: /w/merlin/serving/glm5_flash/neuron/ops/dsa.py:2080
IR trace:
  [backend] I-10876-0
  [penguin] bfloat16<8 x 256> $10876[i1097_1]
  [hlo] %scatter.1078 = scatter(%scatter.450, %reshape.1074, %multiply.992)
"""  # j25, rank 1
SHORT = "2026-Dec-24 21:46:01.1 102:102 ERROR TDRV:exec_request_process_errors [ND 8][NC 7] Out of bounds access on model x\n"


def test_poll(tmp_path):
    logs = [tmp_path / f"r{r}.log" for r in range(3)]
    w = OW.OobWatch(logs)
    assert w.poll() is None
    logs[0].write_text("scatter ok\n" * 100)
    logs[2].write_text("x\n" + REPORT[:200])
    assert w.poll() is None  # (the first line is still being written)
    logs[2].write_text("x\n" + REPORT)
    h = w.poll()
    assert (h["rank"], h["core"], h["neff_idx"], h["engine"], h["ranks"]) == (2, "nd8:nc7", "1189", "GPSIMD", [2])
    assert h["source"].endswith("dsa.py:2080") and h["hlo"].startswith("%scatter.1078 = scatter(%scatter.450")
    logs[1].write_text(SHORT)
    assert w.poll()["ranks"] == [1, 2]
    s = OW.text(h, "warm-up k2 spec 24x786432")
    assert "rank 2 (nd8:nc7) during warm-up k2 spec 24x786432: neff_idx 1189" in s and "dsa.py:2080" in s


RANK = """import sys, time
r = int(sys.argv[sys.argv.index("--rank") + 1])
if r == 0:
    print("[1.0s r0] [job] WARM-BEGIN k2 spec 24x786432", flush=True)
time.sleep(3)
if r == 1 and {report}:
    print({text!r}, flush=True)
time.sleep({tail})
"""


@pytest.mark.parametrize("report,tail,ends_itself", [(True, 300, False), (True, 0, True), (False, 0, True)])
def test_spawn_stops_in_the_warm_up(tmp_path, monkeypatch, report, tail, ends_itself):
    (tmp_path / "fake_rank.py").write_text(RANK.format(report=report, text=REPORT, tail=tail))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-1")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(FL, "MOD", "fake_rank")
    a = SimpleNamespace(world=2, extra_argv=(), t0=time.time(), time_end_s=1e4, rounds=1, max_rounds=1, gate_line=1.0,
                        gate_max_wait_s=1.0, stall_s=600.0, warm_stall_s=600.0, timeout_s=600.0)
    t0 = time.time()
    run = FL.spawn(a, tmp_path, 1)
    assert time.time() - t0 < 60
    if not report:
        assert run["oob"] is None and run["stopped"] is None and run["rc"] == [0, 0]
        return
    assert "rank 1 (nd8:nc7) during warm-up k2 spec 24x786432: neff_idx 1189" in run["oob"]
    assert ends_itself or (run["stopped"].startswith("out-of-bounds access on rank 1") and any(run["rc"]))


@pytest.mark.parametrize("stage", ("main", "hbm"))
def test_k1_ladder_ends_invalid(tmp_path, monkeypatch, capsys, stage):
    """The verdict is INVALID whatever was timed, and no second stage runs."""
    monkeypatch.setenv("GLM_SERVICE_TEST_STUB", "1")
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-31")
    monkeypatch.setattr(FL.DP, "Sampler", lambda p: SimpleNamespace(start=lambda: None, stop_ev=SimpleNamespace(
        set=lambda: None)))
    monkeypatch.setattr(FL.DP, "pin_off_cap", lambda: [])
    monkeypatch.setattr(FL.DP, "read_health", lambda: {})
    monkeypatch.setenv("GLM_MTP", "3")
    monkeypatch.setattr(S, "MTP_K", S.MTP_K)  # (the launch sets it: `apply_profile_mtp`)
    ran = []

    def spawn(a, out, comm):
        ran.append(a.stage)
        (out / "result.json").write_text(json.dumps(dict(timed=True, summary=dict(verdict="GO"))))
        return dict(rc=[0], stopped=None, seconds=1.0, selftest_fail=[], oob="out-of-bounds access on rank 1")

    monkeypatch.setattr(FL, "spawn", spawn)
    a = SimpleNamespace(out=str(tmp_path / "o"), stage=stage, hbm_timeout_s=1.0, world=32, comm_port=1, timeout_s=1.0)
    assert KL.launch(a) == 4 and ran == [stage]
    said = capsys.readouterr().out
    assert "VERDICT INVALID: out-of-bounds access on rank 1" in said and "VERDICT GO" not in said
