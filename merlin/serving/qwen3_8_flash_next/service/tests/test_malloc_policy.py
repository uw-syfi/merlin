"""Plan 67: the glibc malloc policy of AGENTX_PD16's rank processes (host_budget.malloc_policy). A rank the supervisor
spawns runs under it from its exec (read back inside the child: arena count, fixed mmap threshold), other profiles
keep glibc's defaults, and warm_rank trims after every warm-up shape and at ready."""

import ctypes
import json
import os
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import remove_work_root
from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, AgentXPD16Profile, PoolSpec

MiB = 1 << 20
POLICY = f"glibc.malloc.arena_max=4:glibc.malloc.mmap_threshold={4 * MiB}"


def test_only_agentx_pd16_has_a_policy(monkeypatch):
    """The trim key alone may differ: plan 164's late trim threshold (served in j785) is a per-profile field."""
    for k in (HB.POLICY_ENV, HB.ARENA_ENV, HB.MMAP_ENV, HB.TUNABLES, HB.TRIM_THRESHOLD_ENV):
        monkeypatch.delenv(k, raising=False)
    env = HB.malloc_policy_env(PROFILES["AGENTX_PD16"])
    assert env == {HB.WARM_TRIM_ENV: "1", HB.ARENA_ENV: "4", HB.MMAP_ENV: str(4 * MiB), HB.TUNABLES: POLICY}
    # Every disaggregated AgentXPD16Profile deployment (AGENTX_PD16 and its B16/v2g/FP8KV/LA/K3/B24/200M
    # derivatives) carries the Plan 67 malloc policy; colocated / standalone engine profiles keep glibc's defaults.
    pd16 = [n for n, p in PROFILES.items() if isinstance(p, AgentXPD16Profile)]
    assert "AGENTX_PD16" in pd16 and "AGENTX_PD16_B16" in pd16
    assert [n for n, p in PROFILES.items() if HB.malloc_policy_env(p)] == pd16
    # A profile without malloc_trim_threshold: AGENTX_PD16's policy exactly. With one: that policy plus exactly the
    # trim key, carrying the profile's own value.
    for n in pd16:
        own = PROFILES[n].malloc_trim_threshold
        assert HB.malloc_policy_env(PROFILES[n]) == ({**env, HB.TRIM_THRESHOLD_ENV: own} if own else env), n
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service import fake_pd16

    assert HB.malloc_policy_env(fake_pd16({})) == {}  # the test deployment: glibc's defaults


def test_policy_env_overrides_and_keeps_other_tunables():
    p = PROFILES["AGENTX_PD16"]
    assert HB.malloc_policy_env(p, {HB.POLICY_ENV: "0"}) == {}
    own = "glibc.malloc.tcache_count=0"
    env = HB.malloc_policy_env(p, {HB.ARENA_ENV: "2", HB.TUNABLES: f"{own}:glibc.malloc.arena_max=9"})
    assert env[HB.ARENA_ENV] == "2" and env[HB.MMAP_ENV] == str(4 * MiB)
    assert env[HB.TUNABLES] == f"{own}:glibc.malloc.arena_max=2:glibc.malloc.mmap_threshold={4 * MiB}"
    assert HB.malloc_policy_env(PROFILES["AGENTX_2CHIP"], {HB.ARENA_ENV: "2"}) == {}  # impl-62's knob alone: as before
    assert HB.malloc_policy_env(replace(p, malloc_arena_max=None), {})[HB.TUNABLES] == \
        f"glibc.malloc.mmap_threshold={4 * MiB}"


def test_apply_malloc_env_strips_only_the_policy(monkeypatch):
    monkeypatch.delenv(HB.ARENA_ENV, raising=False)
    monkeypatch.delenv(HB.MMAP_ENV, raising=False)
    monkeypatch.setenv(HB.TUNABLES, "glibc.malloc.tcache_count=7:" + POLICY)
    assert HB.apply_malloc_env() is None  # nothing to mallopt
    assert os.environ[HB.TUNABLES] == "glibc.malloc.tcache_count=7"
    monkeypatch.setenv(HB.TUNABLES, POLICY)
    HB.apply_malloc_env()
    assert HB.TUNABLES not in os.environ


def probe(threads: int = 16) -> dict:
    """The policy as this process sees it. small_mmapped: a 2 MiB malloc is mmapped (glibc's initial 128 KiB threshold;
    not under a 4 MiB one). after_free_mmapped: after an 8 MiB chunk is freed, a 6 MiB malloc is still mmapped (a fixed
    threshold; glibc's dynamic one rises to 8 MiB on that free). arenas: with `threads` threads holding memory at once
    (one arena each, up to the cap)."""
    libc = ctypes.CDLL(None)
    libc.malloc.restype = ctypes.c_void_p
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]

    def mapped():
        return HB.mallinfo()["mmapped"]

    m0 = mapped()
    a = libc.malloc(2 * MiB)
    small = mapped() - m0 >= 2 * MiB
    libc.free(libc.malloc(8 * MiB))
    m1 = mapped()
    c = libc.malloc(6 * MiB)
    after_free = mapped() - m1 >= 6 * MiB
    libc.free(a)
    libc.free(c)
    bar = threading.Barrier(threads + 1)

    def work():
        p = libc.malloc(MiB)
        bar.wait()
        bar.wait()
        libc.free(p)

    ths = [threading.Thread(target=work) for _ in range(threads)]
    for t in ths:
        t.start()
    bar.wait()
    arenas = HB.malloc_arenas()
    bar.wait()
    for t in ths:
        t.join()
    return dict(small_mmapped=small, after_free_mmapped=after_free, arenas=arenas)


def probe_target(spec) -> None:
    """A rank target for the real Supervisor.spawn: the rank's own process setup (rank.prepare_rank_process: mallopt
    fallback, GLIBC_TUNABLES stripped) between a probe at exec and one after it."""
    from merlin.serving.qwen3_8_flash_next.service.rank import prepare_rank_process

    out = dict(tunables_at_exec=os.environ.get(HB.TUNABLES), at_exec=probe())
    prepare_rank_process(spec)
    out.update(tunables_after=os.environ.get(HB.TUNABLES), after=probe(),
               report=HB.rank_memory(trim=False)["arenas"])
    Path(spec.log_dir, f"probe_{spec.pool}_r{spec.rank}.json").write_text(json.dumps(out))


def spawn_probes(tmp_path, profile, monkeypatch) -> list[dict]:
    from merlin.serving.qwen3_8_flash_next.service.supervisor import Supervisor

    for k in (HB.POLICY_ENV, HB.ARENA_ENV, HB.MMAP_ENV, HB.TUNABLES, HB.WARM_TRIM_ENV, "NEURON_RT_VISIBLE_CORES"):
        monkeypatch.delenv(k, raising=False)
    applied = []  # the supervisor's own mallopt: recorded, not applied to the test process
    monkeypatch.setattr(HB, "apply_malloc_env", lambda strip=True: applied.append(strip) or {})
    args = SimpleNamespace(log_dir=str(tmp_path), timeline=False, gloo_port_base=None, comm_port_base=None)
    sup = Supervisor(args, probe_target, None, None, profile=profile)
    sup.log_dir.mkdir(parents=True)
    sup.place()
    sup.spawn()
    try:
        for _, p in sup.procs:
            p.join(120)
            assert p.exitcode == 0, p
    finally:
        remove_work_root(sup.work_root)  # the ranks' folders' folder, as Supervisor.shutdown does (plan 145)
    assert HB.TUNABLES not in os.environ and HB.WARM_TRIM_ENV not in os.environ  # restored after the spawn
    assert applied == ([False] if HB.malloc_policy_env(profile, {}) else [])
    return [json.loads(f.read_text()) for f in sorted(sup.log_dir.glob("probe_*.json"))]


def one_pool(**kw) -> AgentXPD16Profile:
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles

    _, dec = fake_pool_profiles(tp=2, dp=2)
    return AgentXPD16Profile("FAKE_ONE_POOL", pool_specs=(PoolSpec("decode", "decode", dec, 1),), **kw)


def test_supervisor_spawns_ranks_under_the_policy(tmp_path, monkeypatch):
    got = spawn_probes(tmp_path, one_pool(malloc_arena_max=2, malloc_mmap_threshold=4 * MiB), monkeypatch)
    assert len(got) == 4
    for g in got:
        assert g["tunables_at_exec"] == f"glibc.malloc.arena_max=2:glibc.malloc.mmap_threshold={4 * MiB}"
        assert g["tunables_after"] is None  # the rank's own children (neuronx-cc) get glibc's defaults
        for side in ("at_exec", "after"):  # GLIBC_TUNABLES alone, then with the mallopt fallback
            assert g[side] == dict(small_mmapped=False, after_free_mmapped=True, arenas=g[side]["arenas"]), g
            assert 1 <= g[side]["arenas"] <= 2, g
        assert g["report"] <= 2


def test_other_profiles_spawn_with_glibc_defaults(tmp_path, monkeypatch):
    got = spawn_probes(tmp_path, one_pool(), monkeypatch)
    assert len(got) == 4
    for g in got:
        assert g["tunables_at_exec"] is None and g["tunables_after"] is None
        assert not g["at_exec"]["after_free_mmapped"]  # glibc's dynamic threshold rose on the 8 MiB free
        assert g["at_exec"]["arenas"] >= 8, g  # one arena per thread holding memory


class WarmEng:
    """The engine surface warm_rank touches."""
    n_groups = 1
    weight_bytes = pool_bytes = 0

    def __init__(self):
        self.calls, self.progress = [], None

    def warmup(self, shapes, log=None):
        self.calls.append(list(shapes))

    def new_request(self, group, rid):
        return rid

    def release(self, r):
        pass

    def kv_layout(self):
        return {}

    def host_layout(self):
        return None


@pytest.mark.parametrize("policy", [True, False])
def test_warm_rank_trims_after_every_shape(monkeypatch, policy):
    import gc

    from merlin.serving.qwen3_8_flash_next.service import replica

    monkeypatch.delenv(HB.TRIM_ENV, raising=False)
    if policy:
        monkeypatch.setenv(HB.WARM_TRIM_ENV, "1")
    else:
        monkeypatch.delenv(HB.WARM_TRIM_ENV, raising=False)
    trims = []
    monkeypatch.setattr(HB, "malloc_trim", lambda: trims.append(1) or True)
    shapes = [("prefill", 2048, 16384), ("prefill", 2048, 65536), ("decode", 8, 131072)]
    eng = WarmEng()
    spec = SimpleNamespace(phases=[0], index=0, beats=None, profile_obj=PROFILES["PD_PREFILL_4C_MTP"], profile=None)
    ecfg = SimpleNamespace(to_dict=dict)
    lines = []
    try:
        ready = replica.warm_rank(eng, ecfg, spec, block=32, barrier=lambda: None, log=lines.append, shapes=shapes,
                                  copy_regions=False)
    finally:
        gc.unfreeze()
    if policy:
        assert eng.calls == [[s] for s in shapes] and len(trims) == len(shapes) + 1  # + the trim at ready
        assert "trim" in ready["host_mem"] and any(str(x).startswith("warm-up trims: ") for x in lines)
        assert ready["warm_trim_s"] >= 0
    else:
        assert eng.calls == [shapes] and not trims and "trim" not in ready["host_mem"] and ready["warm_trim_s"] is None
    assert ready["host_mem"]["arenas"] is None or ready["host_mem"]["arenas"] >= 1
