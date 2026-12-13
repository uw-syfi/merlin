"""The engine's host store (neuron/engine/host_kv.py) on CPU tensors: the gather / scatter regions are plain torch
index copies, so a CPU run checks the byte layout, the shard filter, the unit accounting and the self-test (the
device run is the startup self-test, `Engine.warm_host`)."""

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H


def pools(nb=300, slots=6, bank=3, layers=3, ring=4, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=g).to(dtype)

    kv = []
    for _ in range(layers):
        cache = {"k": rnd(nb, 32, 1, 256), "v": rnd(nb, 32, 1, 256), "raw": rnd(nb, ring, 128),
                 "comp": rnd(nb, 8, 128)}
        kv += [cache[k] for k in H.HOST_KV_KINDS]
    sp = {"gdn_conv.L0": rnd(slots, 160, 3, dtype=torch.float32), "gdn_ssm.L0": rnd(slots, 2, 16, 16, dtype=torch.float32),
          "gdn_conv.L1": rnd(slots, 160, 3, dtype=torch.float32), "gdn_ssm.L1": rnd(slots, 2, 16, 16, dtype=torch.float32),
          "ple_conv.L1": rnd(slots, 9, 64)}
    bp = {k: torch.zeros((bank,) + tuple(p.shape[1:]), dtype=p.dtype) for k, p in sp.items()}
    return kv, sp, bp


def store(kv, sp, bp, shard=1, shards=4, units=400, chunk=8):
    unit = sum(p[0].numel() for p in kv) * 2
    return H.HostKV(kv, sp, bp, shard=shard, shards=shards, budget_bytes=units * unit, device="cpu",
                    compile_fn=lambda f: f, wait_fn=lambda x: None, chunk=chunk, log=lambda *a: None)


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
