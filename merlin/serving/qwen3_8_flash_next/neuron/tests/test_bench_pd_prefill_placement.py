"""CPU: plan 69's bench_pd_prefill pieces: --placement / --routes-dump (parse, route counting on held records, the
ranks' dump summed by the parent, the parent passing each arm its table) and the expert-stage skew S."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_prefill as B
from merlin.serving.qwen3_8_flash_next.neuron.bench import moe_placement_fit as F

E = F.E


# ------------------------------------------------------------------------------------------- placement options
def test_parse_placement():
    pls = B.parse_placement("P0=moe_placement.json,P1=/x/moe_placement_P1.json")
    assert pls == {"P0": {"table": "moe_placement.json"}, "P1": {"table": "/x/moe_placement_P1.json"}}
    with pytest.raises(AssertionError):
        B.parse_placement("Q=moe_placement.json")
    with pytest.raises(AssertionError):
        B.parse_placement("P0=a.json,P0=b.json")
    assert B.ARMS["P0"] == B.ARMS["P1"] == {}


class _Eng:
    """prefill_windows' contract as _prefill_sessions uses it: held route records of each step's own rows."""

    def __init__(self, layers=3, window=4, own=8, seed=0):
        self.window, self.own_rows, self.layers = window, own, layers
        self.g = torch.Generator().manual_seed(seed)
        self.calls, self.snaps, self.n = [], [], 0

    def new_request(self, group):
        self.n += 1
        return SimpleNamespace(rid=self.n, group=group)

    def snapshot(self, r):
        self.snaps.append(r.rid)
        return 7

    def prefill_windows(self, wins, hold=()):
        self.calls.append(hold)
        env = {}
        for nm in hold:
            ids = torch.randint(0, E, (self.own_rows, 10), generator=self.g)
            env[nm] = torch.cat([ids.float(), torch.rand(self.own_rows, 10, generator=self.g)], 1)
        return None, env


def test_prefill_sessions_count_held_records():
    eng = _Eng()
    names = [f"L{i}.moe.rec_own" for i in range(eng.layers)]
    seqs = [list(range(40)), list(range(40))]  # T = 16: 2 full steps and one of 8 tokens (half windows: skipped)
    sess, snaps, routes = B._prefill_sessions(eng, seqs, 2, 4, 16, names, snap_depth=32)
    assert len(eng.calls) == 3 and all(c == tuple(names) for c in eng.calls)
    assert routes["steps"] == 2 and routes["skipped_steps"] == 1 and routes["rows"] == 2 * eng.own_rows
    assert set(routes["phys"]) == {0, 1, 2} and all(sum(c) == 2 * eng.own_rows * 10 for c in routes["phys"].values())
    assert set(snaps[0]) == {32} and len(eng.snaps) == 2
    _, _, none = B._prefill_sessions(_Eng(), seqs, 2, 4, 16)
    assert none is None


def test_merge_routes_and_counts_from_dump(tmp_path):
    rng = np.random.default_rng(1)
    pl = {i: rng.permutation(E) for i in range(2)}
    (tmp_path / "t.json").write_text(json.dumps(F.table_doc(pl, 16, "test")))
    logical = {i: rng.integers(0, 50, E) for i in range(2)}
    phys = {i: logical[i][pl[i]] for i in range(2)}  # slot p holds global expert pl[p]
    half = {i: phys[i] // 2 for i in range(2)}
    rows = [dict(routes={"B": dict(rows=8, steps=3, phys={str(i): half[i].tolist() for i in range(2)})}),
            dict(routes={"B": dict(rows=8, steps=3, phys={str(i): (phys[i] - half[i]).tolist() for i in range(2)})})]
    doc = B.merge_routes(rows, str(tmp_path / "t.json"))
    assert doc["format"] == F.COUNTS_FORMAT and doc["sets"]["B"]["rows"] == 16 and doc["sets"]["B"]["ranks"] == 2
    back = F.counts_from_dump(json.loads(json.dumps(doc)))
    assert all(np.array_equal(back["B"][i], logical[i]) for i in range(2))


def test_expert_skew():
    names = ["L0.attn", "L0.moe.router", "L0.moe.experts", "L1.moe.experts"]
    per = {0: [1.0, 0.2, 2.0, 1.0], 1: [1.0, 0.2, 1.0, 1.0], 2: [5.0, 0.2, 3.0, 4.0]}
    sk = B.expert_skew(names, per)
    assert sk["layers"] == 2 and sk["total_ms"] == pytest.approx((3.0 - 2.0) + (4.0 - 2.0))
    assert sk["max_ms"] == pytest.approx(7.0)


# ------------------------------------------------------------------------------------------- the parent's flow
def test_main_attrib_passes_tables_and_sums_dumps(tmp_path, monkeypatch):
    """The parent's flow (process groups stubbed): each run gets its arm's table, the ranks' route counts are summed
    into routes_{tag}.json under that table, and the run ends with summary.json."""
    layers, seen = 3, []
    tab0, tab1 = tmp_path / "ident.json", tmp_path / "rev.json"
    tab0.write_text(json.dumps(F.table_doc({i: np.arange(E) for i in range(layers)}, 16, "identity")))
    tab1.write_text(json.dumps(F.table_doc({i: np.arange(E)[::-1].copy() for i in range(layers)}, 16, "reversed")))
    rng = np.random.default_rng(3)

    def spawn(target, cores, a, hb, stall, label):
        seen.append((a.tag, a.placement_files.get(a.arm)))
        for r in range(16):
            routes = {"B": dict(rows=512, steps=4, phys={str(i): rng.integers(0, 9, E).tolist() for i in range(layers)})}
            row = dict(rank=r, arm=a.arm, tag=a.tag, ctx=a.run_ctx, phase="done", fails=[], routes=routes,
                       moe_placement=a.placement_files.get(a.arm))
            (tmp_path / f"pd_{a.tag}_rank{r}.json").write_text(json.dumps(row))
        return 0

    monkeypatch.setattr(B, "spawn_watched", spawn)
    monkeypatch.setattr(B, "prepare", lambda a, out: None)
    a = SimpleNamespace(runs=B.parse_runs("P0:131072:op+layer:g0,P1:131072:op+layer:g0"), arms=[], ctx=65536,
                        routes_dump=True, placement=f"P0={tab0},P1={tab1}", cores=list(range(16)),
                        hb_dir=str(tmp_path / "hb"), stall_s=1.0)
    rc = B.main_attrib(a, tmp_path)
    assert seen == [("P0128k", str(tab0)), ("P1128k", str(tab1))]
    for t, tab in (("P0128k", tab0), ("P1128k", tab1)):
        d = json.loads((tmp_path / f"routes_{t}.json").read_text())
        assert set(d["sets"]) == {"B"} and d["sets"]["B"]["ranks"] == 16 and d["table"] == str(tab)
    assert (tmp_path / "summary.json").is_file() and rc == 0
