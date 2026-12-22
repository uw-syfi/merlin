"""glm-agentx-uc-c32 plan 15 stage 3: the evaluator's service audit of AGENTX_UC_C32 (8P:8D) on the CPU stub.

The real frontend serves the task's profile with the CPU stub engine at the served geometry (two 32-rank pools, TP 8:
GLM_STUB_WORLD 32, GLM_STUB_TP 8, so 64 rank processes on the 64 logical cores the device run uses). The evaluator's
constructor audit wraps only the device Engine (instrumentation/sitecustomize.py), which the stub never builds, so this
script records the same row for each constructed stub engine (its rank, world, NEURON_RT_VISIBLE_CORES and config; the
weights check cannot apply to the stub and is marked so) and then runs the task's own evaluator functions, loaded after
its lock check (bench/agentx_run.load_evaluator): check_config and mtp.declared on /config, and audit_engines on the
rows. Nothing under .vibesys/ is written.

    python -m merlin.serving.glm5_flash.bench.pd_stub_audit [--out DIR] [--timeout-s 1500]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = ROOT / ".vibesys" / "tasks" / "glm-agentx-uc-c32"
AUDIT_ENV = "GLM_PD_STUB_AUDIT"
HOOK = '''
import functools, importlib.abc, importlib.machinery, json, os, sys

class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original
    def create_module(self, spec):
        return self.original.create_module(spec)
    def exec_module(self, module):
        self.original.exec_module(module)
        ctor = module.StubEngine.__init__
        @functools.wraps(ctor)
        def init(self, ecfg, rank, world, *a, **kw):
            ctor(self, ecfg, rank, world, *a, **kw)
            row = dict(type="constructed", rank=rank, world=world, visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
                       config=ecfg.to_dict(), module=module.__file__, weight_bytes=int(os.environ["GLM_PD_STUB_W"]),
                       stub=True, profile=os.environ.get("GLM_PROFILE"), role=os.environ.get("GLM_PD_ROLE"), pid=os.getpid())
            fd = os.open(os.environ["%s"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, (json.dumps(row, default=str) + "\\n").encode())
            finally:
                os.close(fd)
        module.StubEngine.__init__ = init

class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "merlin.serving.glm5_flash.service.stub":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec

sys.meta_path.insert(0, _Finder())
''' % AUDIT_ENV


def _get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--timeout-s", type=float, default=1500.0)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from merlin.serving.glm5_flash.bench import agentx_run

    ev = agentx_run.load_evaluator(TASK)  # (the lock check: the evaluator is the task's, unchanged)
    import contract as contracts
    import mtp

    c = contracts.load(TASK)
    svc = c["service"]
    out = Path(a.out or tempfile.mkdtemp(prefix="pd_stub_audit_"))
    out.mkdir(parents=True, exist_ok=True)
    hook = Path(tempfile.mkdtemp(prefix="pd_stub_hook_"))
    (hook / "sitecustomize.py").write_text(HOOK)
    rows = out / "constructor_audit.jsonl"
    rows.unlink(missing_ok=True)  # (rows are appended: a stale file would add a previous run's engines)
    port = None  # outside the kernel's ephemeral range (32768-60999): the 64 ranks' gloo sockets never take it
    for cand in random.Random(os.getpid()).sample(range(64000, 65000), 64):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", cand))
            except OSError:
                continue
        port = cand
        break
    assert port is not None, "no free port in 64000-64999"
    env = dict(os.environ, PYTHONPATH=f"{hook}{os.pathsep}{ROOT}", GLM_SERVICE_TEST_STUB="1", GLM_STUB_WORLD="32",
               GLM_STUB_TP="8", GLM_STUB_PREFILL_MS="0", GLM_STUB_DECODE_MS="0", GLM_STUB_DECODE16_MS="0",
               **{AUDIT_ENV: str(rows), "GLM_PD_STUB_W": str(c["model"]["min_weight_bytes_per_rank"] + 1)})
    cmd = [sys.executable, "-m", "merlin.serving.glm5_flash.service", "--profile", svc["profile"], "--host",
           "127.0.0.1", "--port", str(port), "--log-dir", str(out)]
    base, res, t0 = f"http://127.0.0.1:{port}", dict(profile=svc["profile"], command=cmd), time.time()
    with (out / "service.log").open("w") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while True:
            if p.poll() is not None:
                raise SystemExit(f"the service exited {p.returncode}; see {out / 'service.log'}")
            if time.time() - t0 > a.timeout_s:
                raise SystemExit(f"not ready after {a.timeout_s:.0f} s; see {out / 'service.log'}")
            try:
                if _get(base + "/health").get("ready") is True:
                    break
            except OSError:
                pass
            time.sleep(2.0)
        res["ready_s"] = round(time.time() - t0, 1)
        cfg = _get(base + "/config")
        ev.check_config(cfg, svc)
        mtp.declared(cfg, c)
        constructed = [json.loads(x) for x in rows.read_text().splitlines()]
        audit = ev.audit_engines(constructed, cfg, c)
        pools = {}
        for r in constructed:
            pools.setdefault(f"{r['role']} {r['profile']}", []).append(int(r["visible_cores"]))
        res.update(verdict="PASS", config={k: cfg.get(k) for k in ("profile", "chips", "cores", "replicas", "layers",
                                                                    "max_context", "bench_concurrency")},
                   chip_audit=audit, pools={k: [min(v), max(v), len(v)] for k, v in sorted(pools.items())})
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=120)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(p.pid, signal.SIGKILL)
    (out / "pd_stub_audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
