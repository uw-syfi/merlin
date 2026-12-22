"""Plan 164 on CPU.

(A) The VMA split of the long-lived shared mappings (service/vma_split.py, FLASHNEXT_PD_ARENA_SPLIT_MB): the hand-off
arenas (pd_arena.Arena.map: supervisor and ranks), the prompt slab (both sides) and the host PLE table's shards
span chunk-sized VMAs when it is on and one VMA when it is off; the bytes round-trip bit for bit between split and
whole mappings of the same memfd, in one process and across two; the memory guard's sums (smaps_rollup Pss_Anon +
Pss_Shmem, and every per-VMA page count) are unchanged; ArenaPlacement's first-touch prefault (and the mbind path
where the kernel allows it) still places every page; THP eligibility and every other VMA flag are unchanged.

(C) The malloc policy's trim threshold (host_budget, FLASHNEXT_MALLOC_TRIM_THRESHOLD): it joins plan 67's
GLIBC_TUNABLES only when set (the caller's other tunables kept), the ranks the real Supervisor spawns run under it from
their exec and their own children drop it, and under the served tunables a decode step's transients stop moving the
program break: ~0 brk per step instead of several (a brk takes the mmap_lock for write; plan 95's long steps).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.serving.qwen3_8_flash_next.service import host_budget as HB
from merlin.serving.qwen3_8_flash_next.service import numa_place as NP
from merlin.serving.qwen3_8_flash_next.service import pd_arena, prompt_slab, vma_split
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

MiB = 1 << 20
E2E13_PROFILE = "AGENTX_PD16_200M_B24_K3_T4096"
# the page counts /proc/<pid>/smaps gives per VMA (its Pss splits into Pss_Anon / _File / _Shmem in smaps_rollup only)
GUARD_FIELDS = ("Rss", "Pss", "Pss_Dirty", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty",
                "Anonymous", "AnonHugePages", "ShmemPmdMapped", "FilePmdMapped", "Swap", "SwapPss", "Locked")


# ------------------------------------------------------------------------------------------------ helpers
def addr_of(mm) -> int:
    """Start address of an mmap.mmap (read-only ones too)."""
    a = np.frombuffer(mm, dtype=np.uint8)
    try:
        return a.ctypes.data
    finally:
        del a


def smaps(lo: int, hi: int, path: str = "/proc/self/smaps") -> list[dict]:
    """The smaps entries of [lo, hi): [{start, end, flags (VmFlags set), THPeligible, <field>: kB}]."""
    out, cur = [], None
    for line in open(path).read().splitlines():
        m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
        if m:
            s, e = int(m.group(1), 16), int(m.group(2), 16)
            cur = dict(start=s, end=e) if s < hi and e > lo else None
            if cur is not None:
                out.append(cur)
        elif cur is not None:
            k, _, v = line.partition(":")
            if k == "VmFlags":
                cur["flags"] = frozenset(v.split())
            elif k == "THPeligible":
                cur[k] = int(v)
            elif v.strip().endswith("kB"):
                cur[k] = int(v.split()[0])
    return out


def sums(entries: list[dict]) -> dict:
    return {k: sum(e.get(k, 0) for e in entries) for k in GUARD_FIELDS}


def rollup() -> dict:
    out = {}
    with open("/proc/self/smaps_rollup", "rb") as f:
        for line in f.read().split(b"\n")[1:]:
            k, _, v = line.partition(b":")
            if v.strip().endswith(b"kB"):
                out[k.decode()] = int(v.split()[0])
    return out


def write_all(a: pd_arena.Arena, seed: int = 7) -> np.ndarray:
    """Fill the whole arena with a seeded pattern (every page written); returns the pattern."""
    pat = np.random.default_rng(seed).integers(0, 256, a.nbytes, dtype=np.uint8)
    np.frombuffer(a.view, dtype=np.uint8)[:] = pat
    return pat


@pytest.fixture
def split_env(monkeypatch):
    """Turn the split on at `mb` MiB (0: off) for what this test maps."""
    def on(mb: int) -> int:
        if mb:
            monkeypatch.setenv(vma_split.SPLIT_ENV, str(mb))
        else:
            monkeypatch.delenv(vma_split.SPLIT_ENV, raising=False)
        return mb * MiB
    return on


def close(*arenas):
    for a in arenas:
        a.close()
        os.close(a.fd)


# ------------------------------------------------------------------------------------------------ (A) the split
def test_chunk_bytes_reads_the_switch():
    assert vma_split.chunk_bytes({}) == 0 and vma_split.chunk_bytes({vma_split.SPLIT_ENV: "0"}) == 0
    assert vma_split.chunk_bytes({vma_split.SPLIT_ENV: " 64 "}) == 64 * MiB
    for bad in ("-1", "1.5", "x"):
        with pytest.raises(ValueError):
            vma_split.chunk_bytes({vma_split.SPLIT_ENV: bad})


@pytest.mark.parametrize("mb", [0, 1, 3])
def test_maps_show_the_split_and_attach_splits_too(split_env, mb):
    """Supervisor side (create) and rank side (attach): chunk-sized VMAs, every other one VM_DONTDUMP ("dd"), the
    rest of each VMA's flags as the whole mapping's; off: one VMA, no "dd"."""
    chunk = split_env(mb)
    nbytes = 64 * pd_arena.UNIT  # 27.6 MiB
    (a,) = pd_arena.create(1, nbytes)
    b = pd_arena.attach(pd_arena.handles([a], spawning=False)[0])
    try:
        want = -(-nbytes // chunk) if chunk else 1
        for x in (a, b):
            base = addr_of(x.mm)
            got = smaps(base, base + nbytes)
            assert x.vmas == want and len(got) == want, (x.vmas, len(got))
            assert got[0]["start"] == base and got[-1]["end"] >= base + nbytes
            assert all(e["end"] - e["start"] <= (chunk or nbytes + 4096) for e in got)
            assert [("dd" in e["flags"]) for e in got] == [i % 2 == 1 for i in range(want)]
            assert {e["flags"] - {"dd"} for e in got} == {got[0]["flags"]}
    finally:
        b.close()
        os.close(b.fd)
        close(a)


def test_small_mappings_stay_whole(split_env):
    """Below vma_split.MIN_CHUNKS pieces (the 64 MiB shm ring, the PLE rings): one VMA."""
    chunk = split_env(4)
    (a,) = pd_arena.create(1, (vma_split.MIN_CHUNKS * chunk - 4096) // pd_arena.UNIT * pd_arena.UNIT)
    try:
        base = addr_of(a.mm)
        assert a.vmas == 1 and len(smaps(base, base + a.nbytes)) == 1
    finally:
        close(a)


def _child_reads(path: str, nbytes: int, q, mb: int) -> None:
    os.environ[vma_split.SPLIT_ENV] = str(mb)
    h = pd_arena.ArenaHandle(0, nbytes, path)
    a = pd_arena.attach(h)
    base = addr_of(a.mm)
    data = bytes(a.view)
    ents = smaps(base, base + nbytes)
    q.put((a.vmas, len(ents), data, sums(ents)["Pss"]))
    a.view[1:5] = b"kid!"  # back to the parent through the shared pages
    a.close()


def test_round_trip_bit_for_bit_between_split_and_whole_mappings(split_env):
    """Writes through a split mapping read back unchanged through a whole one of the same memfd and the other way
    round (straddling every piece edge), and through a split mapping of another process."""
    import multiprocessing as mp

    chunk = split_env(1)
    nbytes = 64 * pd_arena.UNIT
    (a,) = pd_arena.create(1, nbytes)  # split
    split_env(0)
    w = pd_arena.attach(pd_arena.handles([a], spawning=False)[0])  # whole
    try:
        assert a.vmas == -(-nbytes // chunk) and w.vmas == 1
        pat = write_all(a)
        assert np.array_equal(np.frombuffer(w.view, dtype=np.uint8), pat)
        rng = np.random.default_rng(3)
        for edge in range(chunk, nbytes, chunk):  # through the whole mapping across each edge, read via the split one
            blob = rng.integers(0, 256, 8192, dtype=np.uint8).tobytes()
            w.view[edge - 4096:edge + 4096] = blob
            assert bytes(a.view[edge - 4096:edge + 4096]) == blob
        want = bytes(a.view)
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_child_reads, args=(f"/proc/{os.getpid()}/fd/{a.fd}", nbytes, q, 1))
        p.start()
        vmas, n, data, pss = q.get(timeout=120)
        p.join(60)
        assert p.exitcode == 0 and vmas == n == -(-nbytes // chunk)
        assert data == want  # bit for bit in the other process
        assert bytes(w.view[1:5]) == b"kid!"
        # the child's share of every page (Pss): a third (three mappings: a, w and the child's), split or not
        assert abs(pss - nbytes // 1024 / 3) <= 0.01 * nbytes // 1024, pss
    finally:
        w.close()
        os.close(w.fd)
        close(a)


def test_memory_guard_sums_are_unchanged(split_env):
    """smaps_rollup (what pd16_job's Sampler sums: Pss_Anon + Pss_Shmem) and every page count of the mapping are the
    same before and after the split of a written arena, and a whole and a split arena of the same contents count
    the same pages."""
    split_env(0)
    nbytes = 128 * pd_arena.UNIT  # 55.2 MiB
    (whole,) = pd_arena.create(1, nbytes)
    write_all(whole, seed=1)
    split_env(1)
    (split,) = pd_arena.create(1, nbytes)
    write_all(split, seed=1)
    try:
        bw, bs = addr_of(whole.mm), addr_of(split.mm)
        ew, es = smaps(bw, bw + nbytes), smaps(bs, bs + nbytes)
        assert len(ew) == 1 and len(es) == split.vmas > 1
        assert sums(ew) == sums(es), (sums(ew), sums(es))
        assert sums(es)["Rss"] == sums(es)["Pss"] == nbytes // 1024  # every page, this process's only
        assert sums(es)["Anonymous"] == 0  # shmem: in smaps_rollup's Pss_Shmem
        # the split itself: the per-VMA page counts of the written whole arena before and after it is split here
        before = sums(ew)
        pieces = vma_split.split(whole.mm, nbytes, chunk=MiB)
        after = smaps(bw, bw + nbytes)
        assert pieces > 1 and len(after) == pieces and sums(after) == before
    finally:
        close(whole, split)
    # and the guard's own reading (smaps_rollup) of a quiet process before and after the split of its written arena:
    # its Pss_Anon + Pss_Shmem (and Rss) unchanged to the kB. (Pss and Pss_File move with other processes' mappings
    # of the same shared files, not with this process: left out.)
    code = textwrap.dedent(f"""
        import gc, json, numpy as np
        from merlin.serving.qwen3_8_flash_next.service import pd_arena, vma_split
        from merlin.serving.qwen3_8_flash_next.service.tests.test_vma_split import rollup, write_all
        gc.disable()
        (a,) = pd_arena.create(1, {nbytes})
        write_all(a)
        rollup(); r0 = rollup()
        pieces = vma_split.split(a.mm, {nbytes}, chunk={MiB})
        r1 = rollup()
        print(json.dumps([a.vmas, pieces, r0, r1]))
    """)
    env = {k: v for k, v in os.environ.items() if k != vma_split.SPLIT_ENV}
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    vmas, pieces, r0, r1 = json.loads(p.stdout.strip().splitlines()[-1])
    assert vmas == 1 and pieces == -(-nbytes // MiB)
    for k in ("Rss", "Pss_Anon", "Pss_Shmem", "Anonymous", "AnonHugePages", "Swap"):
        assert r1[k] == r0[k], (k, r0[k], r1[k])
    assert r1["Pss_Anon"] + r1["Pss_Shmem"] == r0["Pss_Anon"] + r0["Pss_Shmem"]
    assert r0["Pss_Shmem"] >= nbytes // 1024  # the arena's pages are in the guard's Pss_Shmem


def test_thp_and_other_vma_flags_are_unchanged(split_env):
    """Per piece: THPeligible as the whole mapping's, no huge-page counter moves, and the VmFlags differ by "dd"
    alone (no hugepage / nohugepage / dontcopy / ... flag set or cleared)."""
    split_env(0)
    nbytes = 128 * pd_arena.UNIT
    (whole,) = pd_arena.create(1, nbytes)
    split_env(2)
    (split,) = pd_arena.create(1, nbytes)
    try:
        write_all(whole)
        write_all(split)
        bw, bs = addr_of(whole.mm), addr_of(split.mm)
        (ew,), es = smaps(bw, bw + nbytes), smaps(bs, bs + nbytes)
        assert len(es) == split.vmas > 1
        assert {e.get("THPeligible") for e in es} == {ew.get("THPeligible")}
        for k in ("AnonHugePages", "ShmemPmdMapped", "FilePmdMapped"):
            assert sums(es)[k] == ew.get(k, 0), k
        assert {e["flags"] - {"dd"} for e in es} == {ew["flags"] - {"dd"}}
        assert "dd" not in ew["flags"]
    finally:
        close(whole, split)


def _numa_maps(lo: int, hi: int) -> dict:
    per = {}
    for line in open("/proc/self/numa_maps").read().splitlines():
        start = int(line.split()[0], 16)
        if lo <= start < hi:
            for n, c in re.findall(r" N(\d+)=(\d+)", line):
                per[int(n)] = per.get(int(n), 0) + int(c)
    return per


def online_nodes() -> list:
    try:
        return NP.parse_cpulist(open("/sys/devices/system/node/online").read().strip())
    except OSError:
        return [0]


def test_first_touch_placement_still_places_every_page(split_env, monkeypatch):
    """mbind refused (a container's seccomp): ArenaPlacement prefaults the split arenas from threads pinned to each
    half's node (its 256 MiB MADV_POPULATE_WRITE pieces span many VMAs): every page committed and, per pinned half,
    on its node, as with the whole mapping (test_numa_place's first-touch test)."""
    def eperm(*a, **kw):
        raise PermissionError(1, "Operation not permitted")

    split_env(1)
    monkeypatch.setattr(NP, "mbind", eperm)
    nodes = online_nodes()
    lo, hi = nodes[0], nodes[-1]
    arenas = pd_arena.create(2, 64 * pd_arena.UNIT)
    try:
        assert all(a.vmas > 1 for a in arenas)
        ap = NP.ArenaPlacement(arenas, [lo, hi], threads=2, log=lambda *x: None)
        ap.start()
        rep = ap.join()
        assert rep["placed"] == "first-touch" and rep["populated"] == 2 * 64 * pd_arena.UNIT, rep
        assert all(pd_arena.touched_bytes(a) >= a.nbytes for a in arenas)
        allowed = os.sched_getaffinity(0)
        for a in arenas:  # per node over the arena's VMAs (a piece may straddle the halves' edge)
            base = addr_of(a.mm)
            half = a.nbytes // 2 // 4096 * 4096
            per = _numa_maps(base, base + a.nbytes)
            assert sum(per.values()) == a.nbytes // 4096, per
            want = {}
            for node, pages in ((lo, half // 4096), (hi, (a.nbytes - half) // 4096)):
                if rep["pinned"][str(node)] and bool(set(NP.node_cpus(node)) & allowed):
                    want[node] = want.get(node, 0) + pages
            for node, pages in want.items():
                assert per.get(node, 0) >= pages, (per, want)
    finally:
        close(*arenas)


def test_bound_placement_of_split_arenas_where_mbind_is_allowed(split_env):
    """mbind over a range of many VMAs (the bind path, where the kernel lets this process set a policy): each piece of
    each half carries its node's policy and every page is committed."""
    split_env(1)
    nodes = online_nodes()
    lo, hi = nodes[0], nodes[-1]
    arenas = pd_arena.create(2, 64 * pd_arena.UNIT)
    try:
        ap = NP.ArenaPlacement(arenas, [lo, hi], threads=2, log=lambda *x: None)
        ap.start()
        rep = ap.join()
        if not rep["bound"]:
            pytest.skip(f"mbind refused here ({rep['errors']}): the first-touch test covers this case")
        assert not rep["errors"] and rep["populated"] == 2 * 64 * pd_arena.UNIT, rep
        maps = open("/proc/self/numa_maps").read().splitlines()
        for a in arenas:
            base = addr_of(a.mm)
            half = a.nbytes // 2 // 4096 * 4096
            for line in maps:
                start = int(line.split()[0], 16)
                if base <= start < base + a.nbytes:
                    node = lo if start < base + half else hi
                    assert f"bind:{node}" in line, line
    finally:
        close(*arenas)


def test_prompt_slab_both_sides_split_and_resolve(split_env):
    split_env(1)
    slab = prompt_slab.PromptSlab(16 * MiB)
    try:
        r = prompt_slab.SlabReader(slab.handle())
        assert slab.arena.vmas == 16 and r.vmas == 16
        base = addr_of(r.mm)
        assert len(smaps(base, base + r.nbytes)) == 16
        toks = list(range(5000, 5000 + 3 * MiB // 4))  # 3 MiB of uint32 tokens: across piece edges
        pt = slab.put(toks)
        assert pt is not None and r.resolve(pt, as_list=True) == toks
    finally:
        slab.arena.close()


def test_ple_table_shards_split_and_embed_unchanged(split_env, tmp_path):
    """The host PLE table (synthetic checkpoint: 128 real-size shards of 2,500,012 x 160 B): each shard's mapping in
    ceil(len / chunk) VMAs; the embed is bitwise the whole table's."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
    from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

    d = S.write(tmp_path / "ckpt")
    cfg = TextConfig.from_model_dir(d)
    split_env(0)
    t0 = HostNgramTable(d, cfg, 1)
    chunk = split_env(64)
    t1 = HostNgramTable(d, cfg, 1)
    assert t0.vmas == [1] * 128
    assert t1.vmas == [-(-len(s._mmap) // chunk) for s in t1.shards] and min(t1.vmas) == 6
    s = t1.shards[5]._mmap
    base = addr_of(s)
    assert len(smaps(base, base + len(s))) == t1.vmas[5]
    g = np.random.default_rng(5)
    toks, ctx = g.integers(0, 150_000, (96, 1)), g.integers(0, 150_000, (96, 2))
    assert torch.equal(t0.embed(toks, ctx).view(torch.int16), t1.embed(toks, ctx).view(torch.int16))


# ------------------------------------------------------------------------------------------------ (C) trim threshold
def test_trim_threshold_joins_the_policy_only_when_set():
    # the switch on its own: the served profile without its late default (test_profiles checks that default)
    p = replace(PROFILES[E2E13_PROFILE], malloc_trim_threshold=None)
    base = HB.malloc_policy_env(p, {})
    assert base[HB.TUNABLES] == f"glibc.malloc.arena_max=4:glibc.malloc.mmap_threshold={4 * MiB}"
    assert HB.TRIM_THRESHOLD_ENV not in base
    assert HB.malloc_policy_env(p, {HB.TRIM_THRESHOLD_ENV: "0"}) == base  # "0": off
    on = HB.malloc_policy_env(p, {HB.TRIM_THRESHOLD_ENV: str(8 * MiB)})
    assert on == dict(base, **{HB.TRIM_THRESHOLD_ENV: str(8 * MiB),
                               HB.TUNABLES: base[HB.TUNABLES] + f":glibc.malloc.trim_threshold={8 * MiB}"})
    # the caller's own tunables are kept; a stale trim threshold of the caller's is replaced only when the switch is set
    own = "glibc.malloc.tcache_count=0:glibc.malloc.trim_threshold=1"
    assert HB.malloc_policy_env(p, {HB.TUNABLES: own})[HB.TUNABLES] == own + ":" + base[HB.TUNABLES]
    assert HB.malloc_policy_env(p, {HB.TUNABLES: own, HB.TRIM_THRESHOLD_ENV: "0x800000"})[HB.TUNABLES] == \
        "glibc.malloc.tcache_count=0:" + base[HB.TUNABLES] + f":glibc.malloc.trim_threshold={8 * MiB}"
    assert HB.malloc_policy_env(PROFILES["AGENTX_2CHIP"], {HB.TRIM_THRESHOLD_ENV: str(8 * MiB)}) == {}  # no policy
    for bad in ("-1", str(1 << 31), "x"):
        with pytest.raises(ValueError):
            HB.malloc_policy_env(p, {HB.TRIM_THRESHOLD_ENV: bad})


def test_apply_malloc_env_strips_the_trim_threshold_only_with_the_switch(monkeypatch):
    for k in (HB.ARENA_ENV, HB.MMAP_ENV, HB.TRIM_THRESHOLD_ENV):
        monkeypatch.delenv(k, raising=False)
    calls = []  # mallopt as the rank calls it, kept out of this test process (the spawn test runs the real one)
    monkeypatch.setattr(HB.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(
        mallopt=lambda p, v: calls.append((p.value, v.value)) or 1))
    trim = f"glibc.malloc.trim_threshold={8 * MiB}"
    monkeypatch.setenv(HB.TUNABLES, f"glibc.malloc.tcache_count=7:{trim}")
    assert HB.apply_malloc_env() is None  # switch unset: nothing to mallopt, the caller's trim tunable kept
    assert os.environ[HB.TUNABLES] == f"glibc.malloc.tcache_count=7:{trim}"
    monkeypatch.setenv(HB.TRIM_THRESHOLD_ENV, "0")
    assert HB.apply_malloc_env() is None and os.environ[HB.TUNABLES] == f"glibc.malloc.tcache_count=7:{trim}"
    monkeypatch.setenv(HB.TRIM_THRESHOLD_ENV, str(8 * MiB))
    assert HB.apply_malloc_env(strip=False) == {"trim_threshold": 8 * MiB}  # the supervisor's own mallopt
    assert HB.apply_malloc_env() == {"trim_threshold": 8 * MiB}
    assert os.environ[HB.TUNABLES] == "glibc.malloc.tcache_count=7"  # the rank's children: glibc's defaults
    assert calls == [(HB.M_TRIM_THRESHOLD, 8 * MiB)] * 2


CHURN = textwrap.dedent("""
    import ctypes, json, resource, sys
    KiB = 1024
    libc = ctypes.CDLL(None)
    libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]
    libc.sbrk.restype, libc.sbrk.argtypes = ctypes.c_void_p, [ctypes.c_ssize_t]

    def churn(steps):
        # a decode step's PLE transients on the main thread's (main) arena: the 480 KiB BF16 output (kept one step,
        # the H2D source) and the 240 KiB raw gather; the program break sampled after every call
        brk, prev, moves = libc.sbrk(0), None, 0
        f0 = resource.getrusage(resource.RUSAGE_THREAD).ru_minflt
        for _ in range(steps):
            out = libc.malloc(480 * KiB); ctypes.memset(out, 1, 480 * KiB)
            raw = libc.malloc(240 * KiB); ctypes.memset(raw, 2, 240 * KiB)
            for p in (raw, prev):
                if p:
                    libc.free(p)
                b = libc.sbrk(0); moves += b != brk; brk = b
            prev = out
        libc.free(prev)
        return moves, resource.getrusage(resource.RUSAGE_THREAD).ru_minflt - f0

    churn(20)  # warm
    n = int(sys.argv[1])
    moves, faults = churn(n)
    print(json.dumps(dict(brk_moves_per_step=moves / n, faults_per_step=faults / n)))
""")


def churn_under(tunables: str | None, steps: int = 400) -> dict:
    env = {k: v for k, v in os.environ.items() if k != HB.TUNABLES}
    if tunables:
        env[HB.TUNABLES] = tunables
    p = subprocess.run([sys.executable, "-c", CHURN, str(steps)], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_served_tunables_with_the_threshold_stop_the_brk_churn():
    p = PROFILES[E2E13_PROFILE]
    off = churn_under(HB.malloc_policy_env(p, {})[HB.TUNABLES])
    on = churn_under(HB.malloc_policy_env(p, {HB.TRIM_THRESHOLD_ENV: str(8 * MiB)})[HB.TUNABLES])
    dflt = churn_under(None)
    assert off["brk_moves_per_step"] >= 1.0 and off["faults_per_step"] >= 50, off  # plan 67 alone: brk every step
    assert on["brk_moves_per_step"] <= 0.02 and on["faults_per_step"] <= 1, on  # with the threshold: ~0
    assert dflt["brk_moves_per_step"] <= 0.1, dflt  # glibc's defaults (dynamic thresholds) did not churn either


def churn_target(spec) -> None:
    """A rank target for the real Supervisor.spawn: the tunables and the brk churn of the rank's main thread at exec
    (GLIBC_TUNABLES alone) and after rank.prepare_rank_process (mallopt fallback; tunables stripped), and what a child
    the rank starts then gets (neuronx-cc's case)."""
    from merlin.serving.qwen3_8_flash_next.service.rank import prepare_rank_process

    out = dict(tunables_at_exec=os.environ.get(HB.TUNABLES))
    ns = {}
    exec(CHURN.replace("churn(20)  # warm", "").split("n = int(sys.argv[1])")[0], ns)
    ns["churn"](20)
    out["at_exec"] = ns["churn"](200)
    prepare_rank_process(spec)
    out["tunables_after"] = os.environ.get(HB.TUNABLES)
    out["after"] = ns["churn"](200)
    out["child_tunables"] = None  # glibc's loader lists the tunables a child of the rank starts with (glibc >= 2.33)
    if os.path.exists("/lib64/ld-linux-x86-64.so.2"):
        p = subprocess.run(["/lib64/ld-linux-x86-64.so.2", "--list-tunables"], capture_output=True, text=True)
        if p.returncode == 0:
            out["child_tunables"] = sorted(x.split(" (")[0] for x in p.stdout.splitlines() if re.match(
                r"glibc\.malloc\.(arena_max|mmap_threshold|trim_threshold):", x))
    Path(spec.log_dir, f"churn_{spec.pool}_r{spec.rank}.json").write_text(json.dumps(out))


def test_supervisor_spawns_ranks_with_the_threshold_and_their_children_drop_it(tmp_path, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import remove_work_root
    from merlin.serving.qwen3_8_flash_next.service.supervisor import Supervisor
    from merlin.serving.qwen3_8_flash_next.service.tests.test_malloc_policy import one_pool

    for k in (HB.POLICY_ENV, HB.ARENA_ENV, HB.MMAP_ENV, HB.TUNABLES, HB.WARM_TRIM_ENV, "NEURON_RT_VISIBLE_CORES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(HB.TRIM_THRESHOLD_ENV, str(8 * MiB))
    applied = []  # the supervisor's own mallopt: recorded, not applied to the test process
    monkeypatch.setattr(HB, "apply_malloc_env", lambda strip=True: applied.append(strip) or {})
    args = SimpleNamespace(log_dir=str(tmp_path), timeline=False, gloo_port_base=None, comm_port_base=None)
    profile = one_pool(malloc_arena_max=4, malloc_mmap_threshold=4 * MiB)
    sup = Supervisor(args, churn_target, None, None, profile=profile)
    sup.log_dir.mkdir(parents=True)
    sup.place()
    sup.spawn()
    try:
        for _, p in sup.procs:
            p.join(180)
            assert p.exitcode == 0, p
    finally:
        remove_work_root(sup.work_root)
    assert applied == [False] and HB.TUNABLES not in os.environ
    got = [json.loads(f.read_text()) for f in sorted(sup.log_dir.glob("churn_*.json"))]
    assert len(got) == 4
    for g in got:
        assert g["tunables_at_exec"] == \
            f"glibc.malloc.arena_max=4:glibc.malloc.mmap_threshold={4 * MiB}:glibc.malloc.trim_threshold={8 * MiB}", g
        assert g["tunables_after"] is None, g  # the rank's own children (neuronx-cc) get glibc's defaults
        for side in ("at_exec", "after"):
            moves, faults = g[side]
            assert moves <= 4 and faults <= 200, g  # 200 steps: ~0 brk (several per step without the threshold)
        if g["child_tunables"] is not None:
            assert g["child_tunables"] == ["glibc.malloc.arena_max: 0x0", "glibc.malloc.mmap_threshold: 0x0",
                                           "glibc.malloc.trim_threshold: 0x0"], g


def test_job_f_switches_record_both():
    """pd16_job records both switches; unset, they are the profile's (vma_split_mb, malloc_trim_threshold)."""
    from merlin.serving.qwen3_8_flash_next.service import pd16_job as J

    assert J.JOB_F_SWITCHES[vma_split.SPLIT_ENV] is None and J.JOB_F_SWITCHES[HB.TRIM_THRESHOLD_ENV] is None


def test_the_supervisor_splits_by_its_profile_and_the_variable_wins(monkeypatch):
    """The supervisor's own mappings take the profile's vma_split_mb (chunk_bytes(default=...)); a set
    FLASHNEXT_PD_ARENA_SPLIT_MB wins, even "" (off), as it does for the ranks (rank_env's setdefault)."""
    monkeypatch.delenv(vma_split.SPLIT_ENV, raising=False)
    assert vma_split.chunk_bytes(default=64) == 64 * MiB and vma_split.chunk_bytes(default=None) == 0
    assert vma_split.chunk_bytes({vma_split.SPLIT_ENV: "16"}, default=64) == 16 * MiB
    assert vma_split.chunk_bytes({vma_split.SPLIT_ENV: ""}, default=64) == 0
    assert vma_split.chunk_bytes({vma_split.SPLIT_ENV: "0"}, default=64) == 0
    with pytest.raises(ValueError):
        vma_split.chunk_bytes(default="x")
    chunk = vma_split.MIN_CHUNKS * MiB
    (a,) = pd_arena.create(1, vma_split.MIN_CHUNKS * chunk, chunk=chunk)
    try:
        assert a.vmas == vma_split.MIN_CHUNKS
    finally:
        close(a)
