"""CPU: the native kv_shards 2 sharded QSA (PD_PREFILL_4C) against the unsharded reference, and K_B's 2-shard
padding (tests/ks2_cpu_check.py, in its own process: `qsa_sharded.configure` is process-global)."""

import json
import subprocess
import sys


def test_ks2_cpu_check():
    p = subprocess.run([sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.neuron.tests.ks2_cpu_check"],
                       capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert lines, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(lines[-1])
    assert p.returncode == 0 and out["ok"], json.dumps(out, indent=1)
