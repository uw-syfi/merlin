"""StripeMap.rank_pages by ranges/slices and decode_index per-step memoization (one page walk per (page table,
last page): a verify block's n + 1 rows share it) produce bitwise-equal index tensors."""

import random

import pytest

torch = pytest.importorskip("torch")


def _ref_rank_pages(sm, gpages, end, g, u):
    from merlin.serving.ergo.neuron.engine.stripes import PAGE
    last = (end - 1) // PAGE
    rj, rl, sj, sl = [], [], [], []
    for j in range(g, min(last + 1, sm.j0), sm.cp):
        rj.append(j)
        rl.append(gpages[j] // sm.cp)
    if sm.sp > 1:
        s = g + sm.cp * u
        first = max(sm.j0, 0)
        first += (s - first) % sm.ns
        for j in range(first, last + 1, sm.ns):
            sj.append(j)
            sl.append(sm.R + (gpages[j] - sm.cp * sm.R) // sm.ns)
    return rj, rl, sj, sl


def _same(a, b, path="ix"):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), (path, sorted(a), sorted(b))
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)


def _smaps():
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    # C32's gated split (v1cpsg8-c32 at 3600 pages), a small gated map, and a plain CP map (no split)
    return [StripeMap(4, 3599, 2, 2048, 3131), StripeMap(4, 255, 2, 64, 100), StripeMap(4, 511)]


def _gated_pages(sm, npg: int, rid: int) -> list:
    cur, out = {}, []
    for j in range(npg):
        k = sm.key(j)
        n = cur.get(k, 0)
        cur[k] = n + 1
        out.append(sm.page_id(k, (n + rid * 61) % sm.size(k)))
    return out


def _pages(sm, npg, rid):
    if sm.sp > 1:
        return _gated_pages(sm, npg, rid)
    per = sm.P // sm.cp
    return [(j % sm.cp) + sm.cp * ((j // sm.cp + rid * 7) % per) for j in range(npg)]


def _max_ctx(sm):
    return (sm.R * sm.cp + (sm.P - sm.cp * sm.R) // sm.ns * sm.ns) * 128 if sm.sp > 1 else sm.P // sm.cp * sm.cp * 128


def test_rank_pages_matches_the_reference_loop():
    rng = random.Random(0)
    for sm in _smaps():
        top = min(_max_ctx(sm), 700_000)
        for _ in range(300):
            end = rng.randrange(1, top)
            gp = _pages(sm, (end - 1) // 128 + 1, rng.randrange(50))
            for g in range(sm.cp):
                for u in range(max(1, sm.sp)):
                    assert sm.rank_pages(gp, end, g, u) == _ref_rank_pages(sm, gp, end, g, u), (end, g, u)


@pytest.mark.parametrize("spec,fixed", [(False, 0), (True, 0), (True, 2048)])
def test_decode_index_memo_is_bitwise(spec, fixed, monkeypatch):
    """Verify blocks (n + 1 rows of one rid, one page table, crossing page boundaries and the gate) next to plain rows:
    every index tensor of decode_index equal with and without the memo, on every rank."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.batch import SeqRows
    rng = random.Random(1)
    for sm in _smaps():
        top = min(_max_ctx(sm), 700_000) - 8
        for trial in range(6):
            B = rng.choice([8, 16, 24, 32])
            per_group = []
            for gg in range(sm.cp):
                rows = []
                while len(rows) < B - 4:
                    rid = gg * 100 + len(rows)
                    end0 = rng.choice([
                        rng.randrange(1, top),
                        sm.j0 * 128 - 2 if sm.sp > 1 else 129,
                        128 * rng.randrange(1, 40),
                    ])
                    end0 = max(1, min(end0, top))
                    gp = _pages(sm, (end0 + 4 - 1) // 128 + 1, rid)
                    if spec and rng.random() < 0.7:  # a verify block: n + 1 = 4 consecutive one-token rows
                        rows += [SeqRows(rid, gg, end0 + t - 1, [5], gp, 0, [0], True) for t in range(4)]
                    else:
                        rows.append(SeqRows(rid, gg, end0 - 1, [5], gp, 0, [0], True))
                per_group.append(rows[:B])
            for g in range(sm.cp):
                for u in range(max(1, sm.sp)):
                    for device in (False, True):
                        monkeypatch.setattr(CPA, "RP_MEMO", False)
                        ref = CPA.decode_index(per_group, B, sm, g, u, sm.P + 1, device, fixed_pages=fixed, spec=spec)
                        monkeypatch.setattr(CPA, "RP_MEMO", True)
                        new = CPA.decode_index(per_group, B, sm, g, u, sm.P + 1, device, fixed_pages=fixed, spec=spec)
                        _same(ref, new, f"trial {trial} g {g} u {u} dev {device}")
