"""The engine's host store (neuron/engine/host_kv.py) on CPU tensors: the gather / scatter regions are plain torch
index copies, so a CPU run checks the byte layout, the shard filter, the unit accounting and the self-test (the
device run is the startup self-test, `Engine.warm_host`)."""

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H


def pools(nb=300, slots=6, bank=3, layers=3, ring=4, seed=0, kinds=H.HOST_KV_KINDS, caches=None):
    """caches: a list that receives each layer's whole cache dict (raw rows included whatever `kinds` is)."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=g).to(dtype)

    kv = []
    for _ in range(layers):
        cache = {"k": rnd(nb, 32, 1, 256), "v": rnd(nb, 32, 1, 256), "raw": rnd(nb, ring, 128),
                 "comp": rnd(nb, 8, 128)}
        kv += [cache[k] for k in kinds]
        if caches is not None:
            caches.append(cache)
    sp = {"gdn_conv.L0": rnd(slots, 160, 3, dtype=torch.float32), "gdn_ssm.L0": rnd(slots, 2, 16, 16, dtype=torch.float32),
          "gdn_conv.L1": rnd(slots, 160, 3, dtype=torch.float32), "gdn_ssm.L1": rnd(slots, 2, 16, 16, dtype=torch.float32),
          "ple_conv.L1": rnd(slots, 9, 64)}
    bp = {k: torch.zeros((bank,) + tuple(p.shape[1:]), dtype=p.dtype) for k, p in sp.items()}
    return kv, sp, bp


def store(kv, sp, bp, shard=1, shards=4, units=400, chunk=8, reserve=0):
    unit = sum(p[0].numel() for p in kv) * 2
    return H.HostKV(kv, sp, bp, shard=shard, shards=shards, budget_bytes=units * unit, device="cpu",
                    compile_fn=lambda f: f, wait_fn=lambda x: None, chunk=chunk, log=lambda *a: None,
                    reserve_bytes=reserve * unit)


def block_rows(kv, lb):
    return [p[lb].clone() for p in kv]


def test_layout_and_units():
    kv, sp, bp = pools()
    h = store(kv, sp, bp)
    per_layer = (2 * 32 * 256 + 4 * 128 + 8 * 128) * 2
    assert h.unit_bytes == 3 * per_layer and h.cap_units == 400
    state = 2 * (160 * 3 + 2 * 16 * 16) * 4 + 9 * 64 * 2
    assert h.state_bytes == state and h.state_units == -(-state // h.unit_bytes)
    assert h.arena.shape == (400, h.unit_bytes) and h.units_used == 0


def test_block_round_trip_is_bit_exact_and_only_own_shard():
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    # a path of 40 logical blocks: global ids 4 * local + (j % 4); this rank owns j % 4 == 1 (10 blocks)
    path = [4 * (10 + j) + j % 4 for j in range(40)]
    own = [(gb // 4) for gb in path if gb % 4 == 1]
    before = {lb: block_rows(kv, lb) for lb in own}
    h.spill([(gb, 100 + j) for j, gb in enumerate(path)])
    assert set(h.blocks) == {100 + j for j in range(40) if j % 4 == 1} and h.units_used == 10
    # restore into other blocks (another lineage's request): bit-exact, nothing else touched
    dst = [4 * (200 + j) + j % 4 for j in range(40)]
    snapshot = [p.clone() for p in kv]
    h.fill([(100 + j, gb) for j, gb in enumerate(dst)])
    for j, gb in enumerate(dst):
        if gb % 4 != 1:
            continue
        for p, want in zip(kv, before[path[j] // 4]):
            assert torch.equal(p[gb // 4], want)
    changed = {lb for p, q in zip(kv, snapshot) for lb in range(p.shape[0]) if not torch.equal(p[lb], q[lb])}
    assert changed <= {gb // 4 for gb in dst if gb % 4 == 1} | {0}  # 0: the NULL block sink of padded rows
    h.free_ids([100 + j for j in range(40)], [])
    assert h.units_used == 0 and not h.blocks


def test_state_round_trip_from_slot_and_bank():
    kv, sp, bp = pools()
    h = store(kv, sp, bp)
    for k in sp:
        bp[k][2] = sp[k][3]
    want = {k: p[3].clone() for k, p in sp.items()}
    h.spill([], (3, 7))
    h.spill([], (2, 8), bank=True)
    assert h.units_used == 2 * h.state_units
    for hs, slot in ((7, 1), (8, 5)):
        h.fill([], (hs, slot))
        for k, p in sp.items():
            assert torch.equal(p[slot], want[k]), (k, hs)
    h.free_ids([], [7, 8])
    assert h.units_used == 0


def test_budget_is_a_hard_cap_and_units_are_reused_lowest_first():
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=0, shards=1, units=20, chunk=8)
    h.spill([(10 + j, j) for j in range(20)])
    assert h.units_used == 20 and [h.blocks[j] for j in range(20)] == list(range(20))
    with pytest.raises(AssertionError, match="over budget"):
        h.spill([(40, 99)])
    h.free_ids([4, 3], [])
    h.spill([(41, 50)])
    assert h.blocks[50] == 3 and h.arena.shape[0] == 20  # the lowest free unit; the arena never grows


def test_self_test_passes_and_catches_a_corrupt_copy(monkeypatch):
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    snapshot = [p.clone() for p in kv]
    h.self_test(list(range(1, 17)), (1, 2), 0, to_bank=lambda s, e: [bp[k].__setitem__(e, sp[k][s]) for k in sp])
    assert h.units_used == 0 and not h.blocks and not h.states
    for p, q in zip(kv, snapshot):  # the test blocks are left zeroed, the others untouched
        assert torch.equal(p[1:17], torch.zeros_like(p[1:17])) and torch.equal(p[17:], q[17:])

    def bad_scatter(pools_, idx, rows):
        rows = rows.clone()
        rows.view(torch.int16)[0, 5] ^= 1  # one flipped bit
        return H.kv_scatter(pools_, idx, rows)

    h2 = store(*pools(seed=1), shard=1, shards=4, chunk=8)
    h2._scatter = bad_scatter
    with pytest.raises(RuntimeError, match="self-test failed"):
        h2.self_test(list(range(1, 17)), (1, 2), None)


def test_reservation_and_set_cap():
    """The arena is the reservation; cap_units (the serving budget) moves within it: a hard cap either way."""
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=0, shards=1, units=20, chunk=8, reserve=40)
    assert h.cap_units == 20 and h.reserve_units == 40 and h.arena.shape[0] == 40
    assert h.layout()["reserve_units"] == 40
    h.spill([(10 + j, j) for j in range(20)])
    with pytest.raises(AssertionError, match="over budget"):
        h.spill([(40, 99)])
    h.set_cap(30)
    h.spill([(40 + j, 100 + j) for j in range(10)])
    assert h.units_used == 30 and h.blocks[109] == 29
    with pytest.raises(AssertionError, match="above the new cap"):
        h.set_cap(25)
    with pytest.raises(AssertionError):
        h.set_cap(41)  # beyond the reservation
    h.free_ids(list(range(100, 110)) + list(range(18)), [])
    h.set_cap(h.state_units + 1)  # 2 units (state_units 1 here), both held
    with pytest.raises(AssertionError, match="over budget"):
        h.spill([(40, 200)])
    assert store(kv, sp, bp, units=20).reserve_units == 20  # default: the reservation is the budget


def test_no_raw_units_round_trip_and_leave_raw_rows_alone():
    """EngineConfig.host_kv_raw False: units of k, v and compressed keys only (2.9% smaller at the served layout); a
    round trip is bit-exact for those and a fill never writes the destination blocks' raw-key ring rows."""
    caches = []
    kv, sp, bp = pools(kinds=H.HOST_KV_KINDS_NORAW, caches=caches)
    h = store(kv, sp, bp, shard=0, shards=1, chunk=8)
    assert h.unit_bytes == 3 * (2 * 32 * 256 + 8 * 128) * 2 and len(kv) == 9
    # PD_PREFILL_4C_MTP per rank: 13 QSA pools (one KV head each) of k, v (2 x 32 x 256), comp (8 x 128) and a raw ring
    # of 4 x 128 bf16 rows per block
    served_raw, served_noraw = 465_920, 452_608
    assert served_noraw == 13 * (2 * 32 * 256 + 8 * 128) * 2 and served_raw - served_noraw == 13 * 4 * 128 * 2
    src, dst = list(range(1, 21)), list(range(101, 121))
    want = {lb: [c[k][lb].clone() for c in caches for k in H.HOST_KV_KINDS_NORAW] for lb in src}
    raw_before = [c["raw"].clone() for c in caches]
    h.spill([(gb, 500 + j) for j, gb in enumerate(src)])
    h.fill([(500 + j, gb) for j, gb in enumerate(dst)])
    for j, gb in enumerate(dst):
        assert all(torch.equal(p[gb], w) for p, w in zip(kv, want[src[j]]))
    assert all(torch.equal(c["raw"], r) for c, r in zip(caches, raw_before))
    h.free_ids([500 + j for j in range(len(src))], [])
    h.self_test(list(range(150, 166)), (1, 2), 0, to_bank=lambda s_, e: [bp[k].__setitem__(e, sp[k][s_]) for k in sp])
    assert all(torch.equal(c["raw"], r) for c, r in zip(caches, raw_before))


def test_restore_at_a_32_aligned_depth_never_reads_the_raw_ring():
    """Why no-raw units are exact: a request restored to a 32-aligned depth from k, v and compressed keys only (its
    blocks' raw-key ring rows garbage) and continued with chunks that end mid-group, resume mid-group and complete
    groups writes the same compressed keys, bit for bit, as the same request computed whole (ops/qsa.py
    `indexer_compress_write`). Control: resuming at a depth that is not a group boundary does read the ring."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    g = torch.Generator().manual_seed(7)
    w = {"idx_k_ln": (1 + 0.1 * torch.randn(128, generator=g)).to(torch.bfloat16)}
    tab = Q.make_rope_table(1024)
    ring = Q.ring_width(2)
    cache = Q.new_cache(64, 1, ring=ring)
    raw = (torch.randn(256, 128, generator=g) * 2).to(torch.bfloat16)

    def run(bt, chunks, start=0):
        bt = torch.tensor([bt], dtype=torch.int32)
        for n, T in chunks:
            pos = torch.arange(start, start + T).view(1, T)
            Q.indexer_compress_write(cache, w, tab, bt, pos, raw[start:start + T], pos[:, 0] // 4,
                                     T // 4 + 1, torch.tensor([start + n]))
            start += n

    whole, src, dst = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14], [21, 22, 23, 24, 25, 26]
    tail = [(42, 48), (22, 32), (60, 64)]  # 64 -> 106 (ends mid-group) -> 128 (resumes mid-group) -> 188
    run(whole, [(64, 64)] + tail)
    run(src, [(64, 64)])
    for a, b in zip(src[:2], dst[:2]):  # the restore: k, v, comp copied (here: comp), the ring left as garbage
        cache["comp"][b] = cache["comp"][a]
        cache["raw"][b] = (torch.randn(ring, 128, generator=g) * 50).to(torch.bfloat16)
    run(dst, tail, start=64)
    for a, b in zip(whole, dst):
        assert torch.equal(cache["comp"][a], cache["comp"][b]), (a, b)
    # control: a resume at 62 (inside group 15) reads tokens 60, 61 from the ring of a garbage block
    ctl = [31, 32, 33, 34]
    run(ctl[:2], [(32, 32)])
    cache["comp"][ctl[1]] = cache["comp"][2]
    cache["raw"][ctl[1]] = (torch.randn(ring, 128, generator=g) * 50).to(torch.bfloat16)
    run(ctl, [(2, 4)], start=60)  # tokens 60, 61 again (fresh) would match; resume at 62 instead:
    cache["raw"][ctl[1]] = (torch.randn(ring, 128, generator=g) * 50).to(torch.bfloat16)
    run(ctl, [(10, 16)], start=62)
    assert not torch.equal(cache["comp"][ctl[1]][7], cache["comp"][2][7])  # group 15 = block 1's last group


def test_restore_stager_matches_fill_and_paces_its_buffers(monkeypatch):
    """RestoreStager (FLASHNEXT_PD_ASYNC_RESTORE): queued restores issued one slice per `between` piece write the same
    bytes as HostKV.fill; a staging buffer last used at piece p takes its next slice from piece p + lag + 1 on (3
    buffers, lag 4: 3 chunks per 5 pieces, no early wait), the state slice needs no buffer; drain issues the rest at
    once; a new step frees every buffer from piece 0."""
    kv, sp, bp = pools(nb=600, slots=6)
    ref = [p.clone() for p in kv]
    h = store(kv, sp, bp, shard=0, shards=1, units=500, chunk=8)
    src = list(range(1, 81))  # 10 chunks of 8
    h.spill([(gb, 1000 + j) for j, gb in enumerate(src)], (3, 7))
    want_state = {k: p[3].clone() for k, p in sp.items()}
    waits = []
    h.wait = lambda out: waits.append(out)
    st = H.RestoreStager(h, lag=4, nbuf=3, mode="loop")  # plan 62's in-loop slices (plan 87: test_host_restore_async)
    dst = list(range(201, 281))
    st.add([(1000 + j, gb) for j, gb in enumerate(dst)], (7, 5))
    st.new_step()
    issued = []
    for p in range(40):
        st.tick()
        n0 = st.stats["slices"]
        more = st.piece()
        if st.stats["slices"] > n0:
            issued.append(p + 1)  # tick() counted this piece
        if not more:
            break
    # pieces 1, 2, 3 (buffers 0, 1, 2), then buffer 0 is free at 1 + 5 = 6, ...; the state slice right after the last
    assert issued[:6] == [1, 2, 3, 6, 7, 8] and len(issued) == 11 and st.stats["waits_early"] == 0
    assert not st.pending and st.stats["slices"] == 11
    for j, gb in enumerate(dst):
        assert all(torch.equal(p[gb], r[src[j]]) for p, r in zip(kv, ref))
    assert all(torch.equal(sp[k][5], want_state[k]) for k in sp)
    # a second restore: drained at once (unpaced, the waits may be early), new step frees the buffers
    st.add([(1000 + j, gb) for j, gb in enumerate(range(301, 381))])
    st.drain()
    assert not st.pending and st.stats["slices_late"] == 10 and st.stats["waits_early"] > 0
    assert all(torch.equal(p[300 + j + 1], r[src[j]]) for j in range(80) for p, r in zip(kv, ref))
    st.new_step()
    st.add([(1000, 400)])
    st.tick()
    assert st.piece() is False and st.stats["slices"] == 22  # piece 1 of a new step: buffer free at once


def test_self_test_runs_the_stager_path():
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    st = H.RestoreStager(h, lag=4)
    h.self_test(list(range(1, 17)), (1, 2), 0, to_bank=lambda s, e: [bp[k].__setitem__(e, sp[k][s]) for k in sp],
                fill_b=st.fill_now)
    assert st.stats["restores"] == 2 and st.stats["slices"] == 2  # the 8 blocks (one chunk), then the state
    assert H.async_restore_enabled({"FLASHNEXT_PD_ASYNC_RESTORE": "1"}) and not H.async_restore_enabled({})
    assert st.mode == H.restore_mode() == "plane" and st.threaded  # plan 87: the host-plane worker by default
    st.close()


# ---- plan 57 Job F: the spill's reused landing buffer (FLASHNEXT_HOST_SPILL_STAGE) and the THP advice
def test_spill_lands_in_one_reused_buffer_bit_exact(monkeypatch):
    """Default on: every spill chunk's device -> host read lands in one buffer (allocated once, reused: no fresh
    27.6 MiB allocation per chunk on the device build), and the round trip stays bit-exact; "0" reads with .cpu()."""
    for env, staged in ((None, True), ("0", False)):
        if env is None:
            monkeypatch.delenv(H.SPILL_STAGE_ENV, raising=False)
        else:
            monkeypatch.setenv(H.SPILL_STAGE_ENV, env)
        kv, sp, bp = pools(seed=3)
        h = store(kv, sp, bp, shard=0, shards=1, chunk=8)
        assert h.spill_stage is staged and h.layout()["spill_stage"] is staged
        before = {lb: block_rows(kv, lb) for lb in range(1, 21)}
        h.spill([(lb, 100 + lb) for lb in range(1, 11)])  # 10 blocks: two chunks of 8
        ptr = None if h._spill_buf is None else h._spill_buf.data_ptr()
        h.spill([(lb, 100 + lb) for lb in range(11, 21)])
        assert (h._spill_buf is not None) is staged
        if staged:
            assert h._spill_buf.data_ptr() == ptr and tuple(h._spill_buf.shape) == (8, h.unit_elems)
        for p in kv:
            p[1:21] = 0
        h.fill([(100 + lb, lb) for lb in range(1, 21)])
        for lb, rows in before.items():
            assert all(torch.equal(p[lb], r) for p, r in zip(kv, rows)), (env, lb)


@pytest.mark.parametrize("fault", ["wrong", "stale"])
def test_self_test_catches_a_bad_spill_landing_buffer(monkeypatch, fault):
    """The startup self-test reads the same device rows through the landing buffer and .cpu() and compares them bit
    for bit, then reads zeroed blocks through the buffer that held random rows: a wrong copy or a buffer the read
    does not overwrite fails the start (RuntimeError, the engine's construct raises)."""
    monkeypatch.delenv(H.SPILL_STAGE_ENV, raising=False)
    kv, sp, bp = pools(seed=4)
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    real = H.HostKV._d2h_rows

    def broken(self, dev):
        if fault == "stale" and self._spill_buf is not None:
            return self._spill_buf.view(torch.uint8)  # the read never lands: the buffer keeps its old bytes
        out = real(self, dev)
        if fault == "wrong":
            out.view(torch.int16)[0, 3] ^= 1
        return out

    monkeypatch.setattr(H.HostKV, "_d2h_rows", broken)
    with pytest.raises(RuntimeError, match="self-test failed: (kv spill|spill landing buffer)"):
        h.self_test(list(range(1, 17)), (1, 2), None)
    monkeypatch.setattr(H.HostKV, "_d2h_rows", real)
    h2 = store(*pools(seed=5), shard=1, shards=4, chunk=8)
    assert h2.self_test(list(range(1, 17)), (1, 2), None)["spill_stage"] == "reused buffer"


@pytest.mark.parametrize("codec", ["0", "1"])
def test_states_go_through_reused_buffers_bit_exact(monkeypatch, codec):
    """Default on: a spilled state's D2H lands in one reused buffer and the synchronous fill reads a host state into
    another (no fresh 29.6 MB buffers per state on the device build); slot and bank states round-trip bit for bit,
    raw and coded; "0" takes the fresh buffers as before."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC

    monkeypatch.setenv(HC.CODEC_ENV, codec)
    for env, staged in ((None, True), ("0", False)):
        if env is None:
            monkeypatch.delenv(H.SPILL_STAGE_ENV, raising=False)
        else:
            monkeypatch.setenv(H.SPILL_STAGE_ENV, env)
        kv, sp, bp = pools(seed=8)
        h = store(kv, sp, bp, shard=0, shards=1, chunk=8)
        try:
            for k in sp:
                bp[k][2] = sp[k][1]
            want = {(hs, k): p[row].clone() for hs, row in ((7, 3), (8, 1)) for k, p in sp.items()}
            h.spill([], (3, 7))
            ptr = None if h._state_buf is None else h._state_buf.data_ptr()
            h.spill([], (2, 8), bank=True)
            assert (h._state_buf is not None) is staged and (not staged or h._state_buf.data_ptr() == ptr)
            fptr = None
            for hs, slot in ((7, 4), (8, 5), (7, 0)):
                h.fill([], (hs, slot))
                if staged:
                    assert fptr in (None, h._fill_state_buf.data_ptr())
                    fptr = h._fill_state_buf.data_ptr()
                for k, p in sp.items():
                    assert torch.equal(p[slot], want[(hs, k)]), (env, codec, hs, k)
            assert (h._fill_state_buf is not None) is staged
            h.free_ids([], [7, 8])
            assert h.units_used == 0
        finally:
            if h.codec is not None:
                h.codec.close()


@pytest.mark.parametrize("side", ["spill", "fill"])
def test_self_test_catches_a_stale_state_buffer(monkeypatch, side):
    """The self-test runs a zero state through both reused state buffers after they held the random state: a spill
    that does not land, or a fill that does not read, fails the start."""
    monkeypatch.delenv(H.SPILL_STAGE_ENV, raising=False)
    kv, sp, bp = pools(seed=9)
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    real_d2h, real_flats = H.HostKV._d2h_state, H.HostKV._state_flats

    def stale_d2h(self, flats):
        return self._state_buf if self._state_buf is not None else real_d2h(self, flats)

    def stale_flats(self, hs):
        if self._fill_state_buf is None:
            return real_flats(self, hs)
        out, off, buf = [], 0, self._fill_state_buf  # the read never lands: the views of the old bytes
        for g, nb in zip(self.slot_groups, self.state_parts):
            out.append(buf[off:off + nb].view(g[0].dtype))
            off += nb
        return out

    if side == "spill":
        monkeypatch.setattr(H.HostKV, "_d2h_state", stale_d2h)
    else:
        monkeypatch.setattr(H.HostKV, "_state_flats", stale_flats)
    with pytest.raises(RuntimeError, match="self-test failed: (state buffer reuse|state via)"):
        h.self_test(list(range(1, 17)), (1, 2), None)


def test_thp_advice_is_opt_in_and_reported(monkeypatch):
    """FLASHNEXT_HOST_KV_THP=1 advises MADV_HUGEPAGE on the reservation before it is written (layout()["thp"]: "on",
    or the refusal; never raised); default off."""
    monkeypatch.delenv(H.THP_ENV, raising=False)
    kv, sp, bp = pools(seed=6)
    assert store(kv, sp, bp, shard=0, shards=1, units=4000).layout()["thp"] == "off"
    monkeypatch.setenv(H.THP_ENV, "1")
    h = store(kv, sp, bp, shard=0, shards=1, units=4000)  # ~0.43 GB of reservation: whole 2 MiB pages in it
    assert h.thp == "on" or h.thp.startswith("refused"), h.thp
    tiny = torch.empty(1024, dtype=torch.uint8)
    assert H.advise_hugepages(tiny).startswith("off")
    h.spill([(lb, 100 + lb) for lb in range(1, 9)])  # the advised arena serves as before
    assert h.units_used == 8
