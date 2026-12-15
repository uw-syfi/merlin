"""CPU: plan 69's bench_pd_prefill pieces: --placement / --routes-dump (parse, fit sources, route counting on held
records, the ranks' dump, the parent's fit between the arms) and the plan69 read-out against its frozen lines."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_prefill as B
from merlin.serving.qwen3_8_flash_next.neuron.bench import moe_placement_fit as F

E = F.E


# ------------------------------------------------------------------------------------------- placement options
def test_parse_placement_and_fit_sources():
    pls = B.parse_placement("P0=moe_placement.json,P1=fit:P0")
    assert pls == {"P0": {"table": "moe_placement.json"}, "P1": {"fit": "P0"}}
    runs = B.parse_runs("P0:131072:op+layer:none,P0:262144:op+layer:g0,P1:131072:op+layer:none,"
                        "P1:262144:op+layer:g0")
    assert B.fit_source_runs(runs, pls, 131072) == {"P1": "P0128k"}
    with pytest.raises(AssertionError, match="bucket"):
        B.fit_source_runs(runs, pls, 262144)
    with pytest.raises(AssertionError, match="follow"):
        B.fit_source_runs(B.parse_runs("P1:131072:op:none,P0:131072:op:none"), pls, 131072)
    with pytest.raises(AssertionError, match="table arm"):
        B.parse_placement("P1=fit:P0")
    with pytest.raises(AssertionError):
        B.parse_placement("Q=moe_placement.json")
    assert B.ARMS["P0"] == B.ARMS["P1"] == {} and B.PLAN69["step_gran"] == "layer"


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


# ------------------------------------------------------------------------------------------- fit and read-out
def _skewed_counts(rng, layers, n):
    """Zipf-like shares, the hot experts packed on a few of the identity table's ranks."""
    out = {}
    for i in range(layers):
        p = 1.0 / np.arange(1, E + 1) ** 0.6
        order = np.concatenate([np.arange(64, 96), np.arange(224, 256), np.arange(E)])
        order = np.array(list(dict.fromkeys(order.tolist())))
        sh = np.zeros(E)
        sh[order] = p
        out[i] = rng.multinomial(n, sh / sh.sum())
    return out


def _dump(path, table, sets, pl):
    """A routes dump under `table` (pl: its phys_to_global) of logical counts per set."""
    doc = dict(format=F.COUNTS_FORMAT, table=table, sets={
        s: dict(rows=1, steps=1, ranks=16, phys={str(i): c[pl[i]].tolist() for i, c in cs.items()})
        for s, cs in sets.items()})
    path.write_text(json.dumps(doc))


def _arm(tag, S_ms, step, s4=None, table=None):
    return dict(moe_placement=table, s4=None if s4 is None else dict(passed=s4),
                op=dict(expert_skew=dict(total_ms=S_ms, mean_ms=50.0)),
                layer=dict(wall_ms_med=step, busy_ms_med=step - 5, queued_device_period_ms_med=step - 2))


@pytest.mark.parametrize("case", ["go", "kill_s", "kill_delta", "kill_s4", "park"])
def test_fit_placement_and_plan69_lines(tmp_path, case):
    rng = np.random.default_rng(2)
    layers = 3
    ident = {i: np.arange(E) for i in range(layers)}
    tab0 = tmp_path / "ident.json"
    tab0.write_text(json.dumps(F.table_doc(ident, 16, "identity")))
    A, B_ = _skewed_counts(rng, layers, 400_000), _skewed_counts(rng, layers, 800_000)
    _dump(tmp_path / "routes_P0128k.json", str(tab0), {"A": A, "B": {i: c // 2 for i, c in B_.items()}}, ident)
    _dump(tmp_path / "routes_P0256k.json", str(tab0), {"B": B_}, ident)
    path = B.fit_placement(tmp_path, "P0128k", "P1")
    doc = json.loads(open(path).read())
    pl1 = F.load_table(path)
    assert path == str((tmp_path / "moe_placement_P1.json").resolve()) and doc["fit"]["assignments"]["fit"] > 0
    assert doc["fit"]["held_out_at_fit"]["fit"]["units_max_mean"] < doc["fit"]["held_out_at_fit"]["served"][
        "units_max_mean"]
    assert set(doc["fit"]["pred_units_max_mean"]) == {"0", "1", "2"}  # weights.placement_summary's keys
    _dump(tmp_path / "routes_P1128k.json", path, {"B": {i: c // 2 for i, c in B_.items()}}, pl1)
    _dump(tmp_path / "routes_P1256k.json", path, {"B": B_}, pl1)
    runs = B.parse_runs("P0:131072:op+layer:none,P0:262144:op+layer:g0,P1:131072:op+layer:none,"
                        "P1:262144:op+layer:g0")
    s0, s1, d131, d262, s4 = 20.0, 6.0, 15.0, 12.0, True
    if case == "kill_s":
        s0, s1 = 7.0, 2.0
    elif case == "kill_delta":
        d131, d262 = 4.0, 3.0
    elif case == "kill_s4":
        s4 = False
    elif case == "park":
        d131 = 7.0
    S = dict(arms={"P0128k": _arm("P0128k", s0, 1000.0, table=str(tab0)),
                   "P0256k": _arm("P0256k", s0, 1500.0, True, str(tab0)),
                   "P1128k": _arm("P1128k", s1, 1000.0 - d131, table=path),
                   "P1256k": _arm("P1256k", s1, 1500.0 - d262, s4, path)})
    R = B.plan69_report(S, tmp_path, runs, {"P1": "P0128k"})
    P = R["pairs"]["P1"]
    assert P["control"] == "P0" and not P["missing"] and "pred_error" not in P, P
    assert P["ctx"][131072]["delta_step_ms"] == pytest.approx(d131)
    assert P["ctx"][131072]["S_ratio"] == pytest.approx(s1 / s0)
    for s in ("A", "B"):  # the fit beats the identity table in-sample and held out
        assert P["pred"]["P1"][s]["units_max_mean"] < P["pred"]["P0"][s]["units_max_mean"]
        assert P["gain"][s] > 0
    real = P["realized"]["P1256k"]
    assert real["logical_diff_frac_max"] == 0.0 and real["first_layer_equal"]
    assert real["units_max_mean"] < real["control_units_max_mean"]
    want = {"go": "GO", "kill_s": "KILL", "kill_delta": "KILL", "kill_s4": "KILL", "park": "PARK"}[case]
    assert P["verdict"] == want, P
    if case == "kill_s4":
        assert "safeguard-4" in P["kill_reasons"][0]
    if case == "park":
        assert P["park"] and isinstance(P["eplb_case"], bool)


def test_plan69_incomplete_without_a_run(tmp_path):
    runs = B.parse_runs("P0:131072:op+layer:none,P1:131072:op+layer:none")
    S = dict(arms={"P0128k": _arm("P0128k", 20.0, 1000.0)})
    P = B.plan69_report(S, tmp_path, runs, {"P1": "P0128k"})["pairs"]["P1"]
    assert P["verdict"] == "INCOMPLETE" and P["missing"] and "pred_error" in P


def test_main_attrib_fits_between_the_arms(tmp_path, monkeypatch):
    """The parent's flow (process groups stubbed): P0's first run prefills set A, its dump is written, P1's table is
    fitted before P1's first run and passed to it, and summary.json carries the plan69 read-out."""
    layers, seen = 3, []
    tab0 = tmp_path / "ident.json"
    tab0.write_text(json.dumps(F.table_doc({i: np.arange(E) for i in range(layers)}, 16, "identity")))
    rng = np.random.default_rng(3)

    def spawn(target, cores, a, hb, stall, label):
        seen.append((a.tag, a.fit_run, a.placement_files.get(a.arm)))
        for r in range(16):
            sets = ("A", "B") if a.fit_run else ("B",)
            routes = {s: dict(rows=512, steps=4, phys={str(i): rng.integers(0, 9, E).tolist() for i in range(layers)})
                      for s in sets}
            row = dict(rank=r, arm=a.arm, tag=a.tag, ctx=a.run_ctx, phase="done", fails=[], routes=routes,
                       moe_placement=a.placement_files.get(a.arm))
            (tmp_path / f"pd_{a.tag}_rank{r}.json").write_text(json.dumps(row))
        return 0

    monkeypatch.setattr(B, "spawn_watched", spawn)
    monkeypatch.setattr(B, "prepare", lambda a, out: None)
    a = SimpleNamespace(runs=B.parse_runs("P0:131072:op+layer:g0,P1:131072:op+layer:g0,P0:262144:op+layer:none,"
                                          "P1:262144:op+layer:none"), arms=[], ctx=65536, routes_dump=True,
                        placement=f"P0={tab0},P1=fit:P0", fit_ctx=131072, text="agentx", cores=list(range(16)),
                        hb_dir=str(tmp_path / "hb"), stall_s=1.0)
    rc = B.main_attrib(a, tmp_path)
    fitted = str((tmp_path / "moe_placement_P1.json").resolve())
    assert seen == [("P0128k", True, str(tab0)), ("P1128k", False, fitted), ("P0256k", False, str(tab0)),
                    ("P1256k", False, fitted)]
    assert a.ctx == 262144 and a.passkey_ctx == 131072  # sessions for the longest run, the passkey for the S4 runs
    assert all((tmp_path / f"routes_{t}.json").is_file() for t in ("P0128k", "P0256k", "P1128k", "P1256k"))
    d = json.loads((tmp_path / "routes_P0128k.json").read_text())
    assert set(d["sets"]) == {"A", "B"} and d["sets"]["A"]["ranks"] == 16 and d["table"] == str(tab0)
    S = json.loads((tmp_path / "summary.json").read_text())
    P = S["plan69"]["pairs"]["P1"]
    assert P["verdict"] == "INCOMPLETE" and "pred" in P and set(P["realized"]) == {"P1128k", "P1256k"}
    assert rc == 0
