"""Plan 57 Job F on CPU: the prefill pools' PLE step-row rings (neuron/engine/ple_host.SharedEmbed) are memfds the
supervisor owns, one per DP group, passed to every rank of the pool by the spawn (pd_arena.create_rings, handles,
export_rings), never /dev/shm files. j273's /dev/shm rings (8 x 30 MiB) overflowed the container's 64 MiB tmpfs and
the writing ranks died of SIGBUS in warm-up.

The real Supervisor.place / make_arenas / spawn with a probe rank target: each rank runs rank.prepare_rank_process,
finds its pool's ring descriptors in pd_arena.PLE_RING_ENV, checks they are memfds, and writes a marker into its own
group's ring; the supervisor's descriptors must show every group's markers in its ring and no other group's."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import remove_work_root
from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service import pd_arena
from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile, PoolSpec

TP = 2


def ring_probe(spec) -> None:
    """A rank target for the real Supervisor.spawn: the rank's own setup, then its ring descriptors and a marker
    (its rank + 1 at offset rank) in its DP group's ring."""
    from merlin.serving.qwen3_8_flash_next.service.rank import prepare_rank_process

    prepare_rank_process(spec)
    fds = [int(x) for x in os.environ.get(pd_arena.PLE_RING_ENV, "").split(",") if x]
    own = spec.rank // TP
    if fds:
        fd = fds[own]
        if os.fstat(fd).st_size < 4096:
            os.ftruncate(fd, 4096)
        os.pwrite(fd, bytes([spec.rank + 1]), spec.rank)
    out = dict(pool=spec.pool, rank=spec.rank, own=own, env=os.environ.get(pd_arena.PLE_RING_ENV),
               links=[os.readlink(f"/proc/self/fd/{fd}") for fd in fds])
    Path(spec.log_dir, f"ring_{spec.pool}_r{spec.rank}.json").write_text(json.dumps(out))


def shm_names() -> set:
    return {n for n in os.listdir("/dev/shm") if "flashnext" in n} if os.path.isdir("/dev/shm") else set()


def test_prefill_ranks_get_their_pools_ring_memfds_and_nothing_goes_to_dev_shm(tmp_path, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.service.supervisor import Supervisor
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles

    for k in (HB.POLICY_ENV, HB.ARENA_ENV, HB.MMAP_ENV, HB.TUNABLES, HB.WARM_TRIM_ENV, "NEURON_RT_VISIBLE_CORES",
              pd_arena.PLE_RING_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(HB, "apply_malloc_env", lambda strip=True: {})
    pre, dec = fake_pool_profiles(tp=TP, dp=2)
    profile = AgentXPD16Profile("FAKE_RINGS", pool_specs=(PoolSpec("prefill0", "prefill", pre, 1),
                                                          PoolSpec("decode", "decode", dec, 1)),
                                arena_bytes=64 * pd_arena.UNIT)
    before = shm_names()
    args = SimpleNamespace(log_dir=str(tmp_path), timeline=False, gloo_port_base=None, comm_port_base=None)
    sup = Supervisor(args, ring_probe, None, None, profile=profile)
    sup.log_dir.mkdir(parents=True)
    sup.place()
    sup.make_arenas()
    try:
        pg = next(g for g in sup.groups if g.role == "prefill")
        assert set(sup.ple_rings) == {pg.index} and len(sup.ple_rings[pg.index]) == pg.world // TP == 2
        sup.spawn()
        for _, p in sup.procs:
            p.join(120)
            assert p.exitcode == 0, p
        got = {(r["pool"], r["rank"]): r for r in
               (json.loads(f.read_text()) for f in sorted(sup.log_dir.glob("ring_*.json")))}
        assert len(got) == pg.world + next(g.world for g in sup.groups if g.role == "decode")
        for (pool, rank), r in got.items():
            if pool == "decode":  # no rings
                assert r["env"] is None and r["links"] == [], r
                continue
            assert [x.split(" ")[0] for x in r["links"]] == [f"/memfd:flashnext-ple-prefill0-g{i}" for i in (0, 1)], r
        for i, ring in enumerate(sup.ple_rings[pg.index]):  # the supervisor's memfds hold the ranks' markers
            marks = os.pread(ring.fd, pg.world, 0)
            assert [b for b in marks] == [r + 1 if r // TP == i else 0 for r in range(pg.world)], (i, marks)
        assert shm_names() == before
    finally:
        remove_work_root(sup.work_root)  # as Supervisor.shutdown does (plan 145)
        for a in sup.arenas:
            a.close()
            os.close(a.fd)
        for rings in sup.ple_rings.values():
            for r in rings:
                os.close(r.fd)
