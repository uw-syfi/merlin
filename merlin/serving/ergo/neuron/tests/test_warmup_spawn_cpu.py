"""Warm-up phase A when neuronx-cc cannot be started ("posix_spawn failed: Bad address"). The toolchain starts it with
the live `environ` while NEURON_CC_FLAGS is set and removed around every compile; a removal while the kernel copies the
environment gives EFAULT (warmup.pin_compiler_env). Here: the pin, and the retry on the ranks that were hit.

The toolchain tests compile real NEFFs without a device. A preloaded posix_spawnp repeats what
native_backend._neuron_cc_flags does to NEURON_CC_FLAGS while each spawn runs, so the failure is the real one."""

import functools
import importlib.util
import multiprocessing as mp
import os
import shutil
import socket
import subprocess

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.engine import warmup as WU  # noqa: E402

EFAULT = "posix_spawn failed: Bad address"
SHIM = r"""
#define _GNU_SOURCE
#include <spawn.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
static volatile int live;
static int bad;
static void *scope(void *x) {  /* native_backend._neuron_cc_flags, over and over */
  while (live) {
    char *p = getenv("NEURON_CC_FLAGS"), *old = p ? strdup(p) : 0;
    setenv("NEURON_CC_FLAGS", "--logical-nc-config=2", 1);
    if (old) { setenv("NEURON_CC_FLAGS", old, 1); free(old); } else unsetenv("NEURON_CC_FLAGS");
  }
  return 0;
}
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
typedef int (*spawn_t)(pid_t *, const char *, const posix_spawn_file_actions_t *, const posix_spawnattr_t *,
                       char *const[], char *const[]);
int posix_spawnp(pid_t *p, const char *f, const posix_spawn_file_actions_t *a, const posix_spawnattr_t *t,
                 char *const av[], char *const ev[]) {
  static spawn_t real;
  if (!real) real = (spawn_t)dlsym(RTLD_NEXT, "posix_spawnp");
  const char *lim = getenv("SHIM_FAILS");  /* stop disturbing after this many failures */
  pthread_mutex_lock(&mu);
  int on = lim && bad < atoi(lim), e;
  pthread_t h;
  if (on) { live = 1; pthread_create(&h, 0, scope, 0); }
  e = real(p, f, a, t, av, ev);
  if (on) { live = 0; pthread_join(h, 0); }
  bad += e != 0;
  FILE *o = fopen(getenv("SHIM_LOG"), "a");
  fprintf(o, "%d\n", e);
  fclose(o);
  pthread_mutex_unlock(&mu);
  return e;
}
"""


# ------------------------------------------------------------------------------------------- the retry, no toolchain
class _Engine:
    """Counts forwards; phase A's come before the barrier."""

    ops = None

    def __init__(self, log):
        self.log = log


def _fake_rank(rank, world, port, fails, error, q):
    """run_warmup with a fake compile scope: the first fails[rank] scopes end in `error`."""
    import contextlib

    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    log, left = [], [fails[rank]]

    @contextlib.contextmanager
    def scope(enabled):
        yield True
        if left[0]:
            left[0] -= 1
            raise RuntimeError(error)
    WU._precompile_scope, WU._forget_compiles = scope, lambda: log.append("forget")
    WU._forward_case = lambda e, c, step, *a: log.append(c["label"])
    WU.reset_kv = lambda ops: "none"
    WU.Probe = type("P", (), dict(__init__=lambda s, o: None, install=lambda s: s, uninstall=lambda s: None,
                                  report=lambda s: [], graphs=[], loads={}, regions=[]))
    try:
        rep = WU.run_warmup(_Engine(log), [dict(label=f"c{i}", ctx=8, kind="x") for i in range(5)], rank, world, 1, 4, 4,
                            log=lambda *a: None, barrier=lambda: (log.append("barrier"), dist.all_reduce(torch.zeros(1))))
        q.put((rank, log, rep["precompile_retries"], None))
    except RuntimeError as e:
        q.put((rank, log, None, str(e)))


def _spawn(target, world, *args, env=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = []
    for r in range(world):
        old = dict(os.environ)
        os.environ.update((env or {}).get(r, {}))
        try:
            ps.append(ctx.Process(target=target, args=(r, world, port, *args, q)))
            ps[-1].start()
        finally:
            os.environ.clear()
            os.environ.update(old)
    out = {}
    try:
        for _ in ps:
            r, *rest = q.get(timeout=600)
            out[r] = rest
    finally:
        for p in ps:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
    return out


@pytest.mark.parametrize("fails", [(0, 1, 0), (1, 0, 3)])
def test_a_failed_start_is_retried_on_its_rank_only(fails):
    out = _spawn(_fake_rank, 3, fails, EFAULT)
    for r, (log, retries, err) in out.items():
        mine = [f"c{i}" for i in range(5)][r::3]
        assert err is None and retries == fails[r]
        cut = log.index("barrier")
        assert log[:cut] == (mine + ["forget"]) * fails[r] + mine      # its own share again, then the barrier
        assert log[cut + 1:] == [f"c{i}" for i in range(5) for _ in "ab"]  # phase B: every rank runs every case


def test_other_errors_and_lasting_failures_are_raised():
    log, err = [], "neuronx-cc failed: Invalid allocation"
    out = _spawn(_fake_rank, 1, (1,), err)
    log, retries, got = out[0]
    assert got == err and "forget" not in log and "barrier" not in log
    log, retries, got = _spawn(_fake_rank, 1, (99,), EFAULT)[0]
    assert got == EFAULT and log.count("forget") == WU.PRECOMPILE_TRIES - 1 and "barrier" not in log


def test_a_failure_swallowed_by_a_case_is_seen():
    runs = [(True, [dict(case="a", error=f"RuntimeError('{EFAULT}')")]), (True, [dict(case="a", error="other")])]
    forget, WU._forget_compiles = WU._forget_compiles, lambda: None
    try:
        assert WU._precompile(functools.partial(runs.pop, 0), lambda *a: None) == (True, [dict(case="a", error="other")], 1)
    finally:
        WU._forget_compiles = forget


def test_pin_keeps_a_given_value(monkeypatch):
    monkeypatch.setenv("NEURON_CC_FLAGS", "-O2")
    monkeypatch.delenv("NEURON_LIBTORCH_NATIVE_PRECOMPILE", raising=False)
    WU.pin_compiler_env()
    assert (os.environ["NEURON_CC_FLAGS"], os.environ["NEURON_LIBTORCH_NATIVE_PRECOMPILE"]) == ("-O2", "0")


# ----------------------------------------------------------------------------------------- the toolchain, no device
def _tool_rank(rank, world, port, pin, q):
    """run_warmup over 12 small regions per rank; phase B asks the toolchain for every region's NEFF."""
    import torch._dynamo as D
    import torch.distributed as dist
    from libtorch_neuronx_lite._compiler import _C
    from libtorch_neuronx_lite.compile import native_backend as NB
    from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    D.config.cache_size_limit = D.config.recompile_limit = 4096
    if not pin:
        WU.pin_compiler_env = lambda: None
    be, keys, phase = NB.register(), {}, ["A"]
    check = NB._assert_cache_key_args
    NB._assert_cache_key_args = lambda k, a: (keys.setdefault(cur[0], k), check(k, a))[1]
    cur, neffs = [None], {}

    def region(i):
        return torch.compile(lambda x: (x * (i + 1) + 0.5).sum(-1), backend=be, fullgraph=True, dynamic=False)
    fns = {i: region(i) for i in range(12 * world)}

    def forward(engine, c, *a):
        i = cur[0] = c["i"]
        if phase[0] == "A":
            fns[i](torch.zeros(4, 16 + i, device="neuron:0"))
        elif i in keys:
            neffs[i] = _C.get_neff_info(keys[i])[0]
    WU._forward_case, WU.reset_kv = forward, lambda ops: "none"
    WU.Probe = type("P", (), dict(__init__=lambda s, o: None, install=lambda s: s, uninstall=lambda s: None,
                                  report=lambda s: [], graphs=[], loads={}, regions=[]))

    def barrier():
        dist.all_reduce(torch.zeros(1))
        phase[0] = "B"
    try:
        with lite_compile_only():
            rep = WU.run_warmup(_Engine([]), [dict(label=f"c{i}", i=i, ctx=8, kind="x") for i in range(12 * world)], rank,
                                world, 1, 4, 4, log=lambda *a: None, barrier=barrier)
        q.put((rank, rep["precompile_retries"], neffs, rep["phase_a_errors"], None))
    except RuntimeError as e:
        q.put((rank, None, neffs, [], str(e)))


def _tool(tmp_path, tag, pin, disturbed, fails, world=3):
    if importlib.util.find_spec("libtorch_neuronx_lite") is None or not shutil.which("gcc"):
        pytest.skip("needs the Neuron toolchain and gcc")
    (tmp_path / "shim.c").write_text(SHIM)
    lib = tmp_path / "shim.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(lib), str(tmp_path / "shim.c"), "-ldl", "-lpthread"], check=True)
    cache = str(tmp_path / f"cache-{tag}")
    base = dict(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_PARALLEL_COMPILE_WORKERS="4", LD_PRELOAD=str(lib),
                NEURON_LIBTORCH_CACHE_ROOT=cache, TORCH_NEURONX_NEFF_CACHE_DIR=cache + "/neff")
    env = {r: dict(base, SHIM_LOG=str(tmp_path / f"spawn-{tag}-{r}"), **({"SHIM_FAILS": str(fails)} if r in disturbed else {}))
           for r in range(world)}
    out = _spawn(_tool_rank, world, pin, env=env)
    logs = {r: (tmp_path / f"spawn-{tag}-{r}").read_text().split() if (tmp_path / f"spawn-{tag}-{r}").exists() else []
            for r in range(world)}
    return out, logs


@pytest.mark.parametrize("disturbed", [(1,), (0, 2)])
def test_toolchain_failure_is_contained(tmp_path, disturbed):
    out, logs = _tool(tmp_path, "retry", False, disturbed, 2)
    print({r: (o[0], sorted(set(logs[r]))) for r, o in out.items()})
    for r, (retries, neffs, errs, err) in out.items():
        assert err is None and not errs, (r, err, errs)
        assert sorted(neffs) == list(range(r, 36, 3)) and all(neffs.values()), (r, neffs)
        assert (retries > 0) == ("14" in logs[r]) and (r in disturbed or not retries), (r, retries, logs[r])
    assert any("14" in logs[r] for r in disturbed)  # EFAULT did happen
    again, _ = _tool(tmp_path, "retry", True, (), 0)  # the next start reads the same cache
    assert {r: o[1] for r, o in again.items()} == {r: o[1] for r, o in out.items()}


def test_pin_prevents_the_failure(tmp_path):
    out, logs = _tool(tmp_path, "pin", True, (0, 1, 2), 1 << 20)
    assert all(o[0] == 0 and o[3] is None for o in out.values()), out
    assert all(len(v) == 12 and set(v) == {"0"} for v in logs.values()), logs
