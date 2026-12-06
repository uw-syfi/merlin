"""gpu-mtp plan 4: the service's MTP k = 1 decode is on by default (settings.MTP_K, GLM_MTP). The CPU tests written for
the plain decode path (its warm shapes, cap probe, self-test lists) run with GLM_MTP=0 unless a test opts in; the MTP
tests build their configs with mtp_k = 1 explicitly (tests/test_gpumtp_spec.py) or launch the service with GLM_MTP=1
(tests/test_gpumtp_service_stub.py)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("GLM_MTP", "0")
# AgentX stage 3a: the AGENTX profiles stripe the DSA arena over the TP group by default (settings.AGENTX_ARENA_CP);
# the stage 0-2 tests keep the replicated arena they were written for, tests/test_agentx_cp.py runs the striped one
os.environ.setdefault("GLM_ARENA_CP", "1")
