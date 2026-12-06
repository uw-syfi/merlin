"""EngineConfig.prefill_shape / decode_shape (used by Engine.*_launch and the service scheduler) equal the seed
engine's inline bucket formulas, and the engine's byte accounting walks Fp8W pairs. CPU only."""

from __future__ import annotations

import random

from merlin.serving.glm5_flash.service import settings as S


def seed_prefill(e, items):
    n_max = max((n for _, n in items), default=1)
    T = e.bucket(e.prefill_buckets, n_max)
    end = max((s + T for s, _ in items), default=T)
    return T, e.bucket(e.context_buckets, min(end, e.cmax))


def seed_decode(e, batches):
    B = e.bucket(e.decode_buckets, max(1, max(len(b) for b in batches)))
    C = e.bucket(e.context_buckets, min(max((p + 1 for b in batches for p in b), default=1), e.cmax))
    return B, C


def test_shapes_match_seed_formulas():
    e = S.engine_config(world=32, tp=8)
    rnd = random.Random(0)
    for _ in range(5000):
        items = [(rnd.randrange(0, 8193), rnd.randrange(1, 2049)) for _ in range(rnd.randrange(0, 5))]
        items = [(s, min(n, e.cmax - s)) for s, n in items if e.cmax - s > 0]
        assert e.prefill_shape(items) == seed_prefill(e, items)
        batches = [[rnd.randrange(0, e.cmax) for _ in range(rnd.randrange(0, 17))] for _ in range(4)]
        if not any(batches):
            batches[0] = []
        assert e.decode_shape(max(len(b) for b in batches), max((p for b in batches for p in b), default=0)) == \
            seed_decode(e, batches)


def test_ladder_and_warm_set():
    e = S.engine_config(world=32, tp=8)
    assert e.context_buckets == (2048, 4096, 6144, 6656, 7168, 7680, 8192, 8704, 9216)  # pinned (rounds 3, 4)
    # round 13: prefill chunk / bucket 4096 (was 2048), so 3 prefill shapes + 18 decode shapes (was 5 + 18)
    assert (e.tp, e.dp, e.slots, e.cmax, e.prefill_buckets, e.decode_buckets) == (8, 4, 17, 9216, (8192,), (8, 16))  # i15 plan 41
    assert S.CHUNK == 8192 and S.PREFILL_BUCKETS == (S.CHUNK,)  # i15 plan 41 (was 4096)
    shapes = S.warm_shapes(e)
    # i15 plan 41: chunk 8192, so 2 prefill shapes (start 0 and start 8192) + 18 decode shapes (was 3 + 18)
    assert len(shapes) == 20 and len(set(shapes)) == 20
    assert {s for s in shapes if s[0] == "prefill"} == {("prefill", 8192, C) for C in (8192, 9216)}
    assert {s for s in shapes if s[0] == "decode"} == {("decode", B, C) for B in (8, 16) for C in e.context_buckets}


def test_row_cap_rule_and_bench_concurrency():
    # round 4: the 16-row step must be <= 62 ms (GLM_C128_MAX_STEP_MS default; was 80 in round 3); round 11: <= 55 ms;
    # round 14: <= 49 ms (target 20 tok/s/user: median TPOT <= 50 ms); plan 37: <= 70 ms (operator-requested C 128)
    assert S.ROW_CAPS == (8, 16) and S.C128_MAX_STEP_MS == 70.0 and S.CAP_PROBE_STEPS >= 5
    assert S.row_cap([45.0, 70.0]) == 16 and S.row_cap([70.1, 45.0]) == 8
    assert S.row_cap([50.0, 55.0]) == 16 and S.row_cap([53.0, 53.5]) == 16  # 8 under round 14 (49 ms)
    assert S.row_cap([58.0, 61.5]) == 16 and S.row_cap([69.0, 69.9]) == 16
    assert S.CAP_PROBE_SHAPES == (("decode", 16, 8704), ("decode", 16, 9216))
    assert S.row_cap([49.0, 72.0]) == 8 and S.row_cap([72.1, 49.0]) == 8 and S.row_cap([49.0, 99.0]) == 8
    assert S.row_cap([70.0, 79.0]) == 8  # accepted by round 3's 80 ms rule, not by plan 37's 70 ms
    assert S.row_cap([49.0]) == 8 and S.row_cap([None, 49.0]) == 8  # both medians are required
    assert S.bench_concurrency([16, 16], 4) == 128 and S.bench_concurrency([16, 8], 4) == 64
    assert S.bench_concurrency([8, 8], 4) == 64 and S.WARMUP_STALL_S <= 1200


def test_tree_bytes_counts_both_fp8_fields():
    import pytest

    torch = pytest.importorskip("torch")
    from merlin.serving.glm5_flash.neuron.ops.common import Fp8W

    try:
        from merlin.serving.glm5_flash.neuron.engine.engine import _tree_bytes
    except Exception as exc:  # noqa: BLE001 - the engine module imports the Neuron runtime
        pytest.skip(f"engine module not importable here: {exc}")
    w = {"a": Fp8W(torch.zeros(256, 128, dtype=torch.float8_e4m3fn), torch.zeros(2, 1)),
         "b": [torch.zeros(3, dtype=torch.bfloat16), {"c": torch.zeros(2, dtype=torch.int32)}], "d": 7}
    assert _tree_bytes(w) == 256 * 128 + 2 * 4 + 3 * 2 + 2 * 4
