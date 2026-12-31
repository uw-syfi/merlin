"""gpu-mtp plan 4: the service's MTP k = 1 decode is on by default (settings.MTP_K, GLM_MTP). The CPU tests written for
the plain decode path (its warm shapes, cap probe, self-test lists) run with GLM_MTP=0 unless a test opts in; the MTP
tests build their configs with mtp_k = 1 explicitly (tests/test_gpumtp_spec.py) or launch the service with GLM_MTP=1
(tests/test_gpumtp_service_stub.py)."""

import ast
import dataclasses
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("GLM_MTP", "0")

# AgentX stage 3a: the AGENTX_C22 / AGENTX_C1 profiles stripe the DSA arena over the TP group (settings.AGENTX_ARENA_CP
# 8, 104 physical pages per rank). The stage 0-2 tests keep the replicated arena they were written for (arena_cp 1, 130
# pages: one 262,144-token request + the scratch page); tests/test_agentx_cp.py (STRIPED_ARENA) runs the served one.
REPLICATED_ARENA = {"arena_cp": 1, "arena_tokens": 130 * 2048}


@pytest.fixture(autouse=True)
def _replicated_agentx_arena(request, monkeypatch):
    if getattr(request.module, "STRIPED_ARENA", False):
        return
    from merlin.serving.glm5_flash.service import settings as S

    for name in ("AGENTX_C22", "AGENTX_C1"):
        monkeypatch.setitem(S.PROFILES, name, dataclasses.replace(S.PROFILES[name], **REPLICATED_ARENA))


@pytest.fixture(autouse=True)
def _restore_decode_local(monkeypatch):
    """glm-agentx-uc-c32 plan 38: `Engine.__init__` sets the module-level item-local decode MoE form from its profile
    (moe.DECODE_LOCAL; AGENTX_UC_C32_PD_D: "a"); a test that builds an engine must not leave it to the next test."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    monkeypatch.setattr(moe, "DECODE_LOCAL", moe.DECODE_LOCAL)


@pytest.fixture
def r2_table(monkeypatch):
    """`dsa_cp_site_r2_nki.SCHED_R2_AT` for `selftest.cp_site_r2_cases` on a host without the NKI SDK, where the kernel
    module does not import: the literal in its source."""
    if importlib.util.find_spec("nki") is None:
        src = Path(__file__).resolve().parents[1] / "neuron" / "ops" / "dsa_cp_site_r2_nki.py"
        table, = (ast.literal_eval(n.value) for n in ast.parse(src.read_text()).body
                  if isinstance(n, ast.Assign) and n.targets[0].id == "SCHED_R2_AT")
        monkeypatch.setitem(sys.modules, "merlin.serving.glm5_flash.neuron.ops.dsa_cp_site_r2_nki",
                            SimpleNamespace(SCHED_R2_AT=table))
