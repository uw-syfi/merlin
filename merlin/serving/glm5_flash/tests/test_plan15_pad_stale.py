"""glm-agentx-uc-c64 plan 15: the start-up test of stale arena rows (service/selftest_pad.py) on a toy engine whose padded
steps read what is past the valid end exactly when `last_pos` lets them, that the engine hands every prefill DSA region the
end tensor, and bench/pad_stale_served.py's pure parts."""

import inspect
import re
from types import SimpleNamespace as NS

import pytest
import torch

from merlin.serving.glm5_flash.bench import pad_stale_served as PS
from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import selftest_pad as SP
from merlin.serving.glm5_flash.service import settings as S

POOLS = ("AGENTX_UC_C64_K2_PD_P", "AGENTX_UC_C32_PD_P")


class Toy:
    """One request's token rows and one state; fault: what is wrong with the engine."""

    last_pos = E.Engine.last_pos

    def __init__(self, ecfg, fault=None):
        self.ecfg, self.fault, self.rows, self.live, self.entries, self.n = ecfg, fault, {}, 0, {}, 0

    def run_ops(self, ops):
        assert len(ops) == self.ecfg.dp
        (kind, a, b), = ops[0]
        if kind == "restore":
            self.live = self.entries[a]
        else:
            self.entries[b] = self.live

    def prefill_launch(self, its):
        it, self.n = its[0], self.n + 1
        assert it.base == 2048 * self.ecfg.arena_cp and it.slot == SP.SLOT and len(its) == self.ecfg.dp
        n = len(it.ids)
        T, C = self.ecfg.prefill_shape([(it.start, n)])
        self.rows.update((it.start + i, t) for i, t in enumerate(it.ids))
        end = self.last_pos(it.start, n, T)
        end = it.start + T - 1 if self.fault == "unwired" else end
        seen = sum(self.rows.get(p, 0) for p in range(it.start + n, end + 1))
        seen = {"blind": 0, "restore": self.live}.get(self.fault, seen)
        self.live = sum(it.ids) + seen
        streams = torch.zeros(T // self.ecfg.tp, 4, 8)
        streams[0] = self.live % 65521
        return NS(shape=("prefill", T, C), streams=streams, ids=[self.live % 1009] * 4)

    def collect(self, h):
        return h.ids


@pytest.mark.parametrize("fault,differs,sighted", [(None, 0, True), ("unwired", 1, True), ("blind", 0, False)])
def test_the_start_up_case_sees_a_step_that_reads_past_the_end(fault, differs, sighted):
    ecfg = S.engine_config(prof=S.PROFILES[POOLS[0]])
    for T, C, st in SP.shapes(ecfg):
        eng = Toy(ecfg, fault)
        local, d = SP.case(eng, ecfg, 0, T, C, st)()
        assert (local, d["sighted"], d["start"]) == (differs, sighted, st)
        assert "last_pos" not in vars(eng)  # the served one is back


@pytest.mark.parametrize("name", POOLS)
def test_the_start_up_shapes_are_warm_and_cover_both_union_paths(name):
    ecfg = S.engine_config(prof=S.PROFILES[name])
    got, warm = SP.shapes(ecfg), S.warm_shapes(ecfg)
    assert {(T, C > dsa.CP_SEG_FROM_TOKENS) for T, C, _ in got} == {(T, seg) for T in (2048, 512) for seg in (False, True)}
    for T, C, st in got:
        assert ("prefill", T, C) in warm and dsa.union_t_on(C) and st % 2048 == 0
        assert SP.CUT[T] % 128 and SP.CUT[T] % 4  # a mixed block, an open pool


def test_the_cases_join_the_determinism_test_and_its_codes(monkeypatch):
    assert ST.PAD_STALE_INSTALLED
    name = "pad_stale_t2048_c1048576"
    for kind in ST.KINDS:
        assert ST.exit_code(name, kind) == ST.exit_code("determinism_prefill", kind)
    assert ST.tol_of(name) == 0.0 and ST.tol_of("dsa_arena") == ST.TOL
    assert SP.shapes(S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_K2_PD_D"])) == []  # (it never prefills)


def test_local_valid():
    assert [SP.local_valid(r, 8, 2048, 1470) for r in range(8)] == [256] * 5 + [190, 0, 0]
    assert sum(SP.local_valid(8 + r, 8, 512, 318) for r in range(8)) == 318


def test_every_prefill_dsa_region_takes_the_engine_s_end():
    """The meta of a prefill step holds `last_pos`' value, and every call of a DSA region passes it on."""
    src = inspect.getsource(E.Engine)
    assert src.count("end=self._i32([self.last_pos(start, n, T)])") == 1
    for f in ("_layers", "_layers_mhc_in_attn"):
        s = inspect.getsource(getattr(E.Engine, f))
        assert len(re.findall(r'meta\.get\("base"\)', s)) == len(re.findall(r'meta\.get\("end"\)', s)) > 0
    for f in (E.r_attn_dsa, E.r_attn_dsa_mhc, E.r_attn_dsa_mhc2, E.r_layer_dsa):
        assert "end=end" in inspect.getsource(f) and inspect.signature(f).parameters["end"].default is None
    assert E._ar(None, end=1) == {} and E._ar(5, end=7) == dict(base=5, nrow=1, end=7) and "end" not in E._ar(5)


def test_one_graph_for_both_arms():
    seen = []

    def backend(gm, inputs):
        seen.append(gm)
        return gm.forward

    f = torch.compile(lambda p, e: dsa.valid_end_pos(p, None, None, e) + 1, backend=backend)
    p = torch.arange(8, dtype=torch.int32)[None]
    i = lambda v: torch.tensor([v], dtype=torch.int32)  # noqa: E731
    assert f(p, i(2)).tolist() == [[1, 2, 3, 3, 3, 3, 3, 3]] and f(p, i(SP.grown(0, 3, 8))).tolist() == [list(range(1, 9))]
    assert len(seen) == 1


# ---- the bench


def test_points_follow_one_fill():
    ecfg = PS.hybrid_config(S)
    pts = PS.points(ecfg)
    pool = {s[1:3] for s in S.warm_shapes(S.engine_config(prof=S.PROFILES[POOLS[0]])) if s[0] == "prefill"}
    assert {(T, C) for T, C, _ in pts} == {s for s in pool if s[1] >= PS.SCAN[1]}  # the prefill pool's own shapes
    assert [p[2] for p in pts] == sorted(p[2] for p in pts) and pts[-1][2] == 524288
    assert set(PS.MASK_SHAPES) <= {p[:2] for p in pts} and not dsa.union_t_on(PS.SCAN[1])
    assert 2048 * ecfg.arena_cp + pts[-1][2] + 2048 <= ecfg.arena_tokens * ecfg.arena_cp
    assert ecfg.spec_n == 3 and ecfg.kda_snaps == 2 and SP.shapes(ecfg)


def test_the_text_comes_from_files_and_part_2_needs_it(tmp_path, monkeypatch, capsys):
    import numpy as np

    n = PS.SEGS * PS.SEG
    np.savez(tmp_path / "a.npz", tokens=np.arange(n - 10, dtype=np.int32).reshape(2, -1))
    (tmp_path / "b.txt").write_text("x" * 20)
    monkeypatch.setattr(PS, "tokenizer", lambda: lambda s, add_special_tokens: NS(input_ids=[7] * len(s)))
    seg = PS.text([tmp_path / "a.npz", tmp_path / "b.txt"])
    assert (len(seg), {len(s) for s in seg}) == (PS.SEGS, {PS.SEG})
    assert sum(seg, []) == [*range(n - 10), *[7] * 10]
    with pytest.raises(ValueError, match="are needed"):
        PS.text([tmp_path / "b.txt"])
    assert PS.made_up() == PS.made_up() and len(PS.made_up()) == PS.SEGS

    seen = []
    monkeypatch.setattr(PS.FL, "launch", lambda a: seen.append(a) or 3)
    monkeypatch.setattr(PS.FL, "PROFILE", None)
    monkeypatch.setattr(PS.FL, "MOD", None)
    monkeypatch.setenv("GLM_MTP", "")
    monkeypatch.setattr("sys.argv", ["pad_stale_served", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        PS.main()
    assert "part 2 needs --text" in capsys.readouterr().err and not seen
    monkeypatch.setattr("sys.argv", ["pad_stale_served", "--out", str(tmp_path), "--text", str(tmp_path / "b.txt")])
    assert PS.main() == 3 and seen[0].extra_argv[-2:] == ("--text", str(tmp_path / "b.txt"))


def test_the_wave_ends_in_mixed_blocks_past_the_scan():
    w = PS.wave(32)
    assert len(w) == 32 and w == PS.wave(32)
    for full, cut, segs in w:
        assert full * 2048 >= 32768 and 0 < cut < 2048 and cut % 128
        assert len(segs) * 4096 >= full * 2048 + cut + 2 and len(set(segs)) == len(segs)
    ecfg = PS.hybrid_config(S)
    P = PS.ROWS // ecfg.spec_n
    per = [sum((f + 1) * 2048 + 4 * 2048 * ecfg.arena_cp for f, _, _ in w[g::4]) for g in range(4)]
    assert P * 4 == 32 and max(per) <= ecfg.arena_tokens * ecfg.arena_cp


OK = dict(union=True, graphs=0, repeat=[], contents=True, full=[], fixed=[], grown=["kda"])
SAME = dict(requests=2, states=0, texts=0, first=[])


@pytest.mark.parametrize("change,runs,want", [
    ({}, None, "PASS, the flaw is seen at a"), (dict(grown=[]), None, "NOT SHOWN"),
    (dict(fixed=["export"]), None, "KILL a: (a)"), (dict(full=["ids"]), None, "KILL a: (b)"),
    (dict(union=False), None, "KILL a: stale rows move a scan"), (dict(graphs=1), None, "INVALID a: the grown arm compiled"),
    (dict(repeat=["kda"]), None, "INVALID a: a repeat"), (dict(contents=False), None, "INVALID a: the contents"),
    ({}, dict(repeat=SAME, fixed=dict(SAME, texts=1)), "KILL part 2: (a)"),
    ({}, dict(repeat=dict(SAME, states=1), fixed=SAME), "INVALID part 2"),
    ({}, dict(repeat=SAME, fixed=SAME), "PASS")])
def test_verdicts(change, runs, want):
    assert PS.verdict({"a": dict(OK, **change)}, runs).startswith(want)


def test_compare_runs():
    a = {0: dict(state=["x"], tokens=[1, 2, 3]), 1: dict(state=["y"], tokens=[4, 5, 6])}
    b = {0: dict(state=["z"], tokens=[1, 2, 9]), 1: dict(state=["y"], tokens=[4, 5, 6])}
    assert PS.compare_runs(a, b) == dict(requests=2, states=1, texts=1, first=[2])
    assert PS.decode_summary([a, b, a, a, a, a, b])["grown"][0]["texts"] == 1


@pytest.mark.parametrize("T,row_tp", [(2048, 8), (512, 1)])
def test_mask_diff(T, row_tp):
    P, n = 64, SP.CUT[T]
    g = torch.Generator().manual_seed(3)
    sel = torch.rand(T, P, generator=g) < 0.3
    sel[:n, 50:] = False
    other = sel.clone()
    other[5, 7] ^= True
    other[5, 8] ^= True
    other[n - 1, 0] ^= True
    other[n, 3] ^= True  # a padded row's: not counted

    def pack(m):
        t = dsa.pack_rows_t(m)  # (chunk order) -> the gather's order
        nblk = T // 128
        t = t.view(nblk, P, 16)
        order = [k * row_tp + r for r in range(row_tp) for k in range(nblk // row_tp)]
        return t[order].reshape(-1, 16).to(torch.uint8)

    d = PS.mask_diff(pack(other), pack(sel), T, n, 50, row_tp)
    assert d == dict(valid_rows=2, max_pools=2, past_end=int(other[n:, 50:].sum()), past_end_valid=0)


class ToyRank(Toy):
    """The rank side's engine: two KDA layers, an arena, the hand-off spill and a verify step that accepts no real draft."""

    def __init__(self, ecfg, fault=None):
        super().__init__(ecfg, fault)
        self.layers, self.host, self.dev, self.graph = (0, 1), {}, "cpu", set()
        self.sconv = self.sssm = {0: None, 1: None}
        self.lat = torch.zeros(PS.PAGES * 2048, 4)
        self.pk, self.ring = torch.zeros(PS.PAGES * 512, 2), torch.zeros(ecfg.slots, 8, 2)
        self.kda = {}

    def _arena_lists(self):
        return [self.lat], [self.pk]

    def _ring_lists(self):
        return [self.ring], [self.ring]

    def _i32(self, x):
        return torch.tensor(x, dtype=torch.int32)

    def _compiled(self, name, fn):
        assert name == "kda_gather"
        return lambda c, s, src: (torch.full((2, 1, 3), float(self.kda.get(("e", int(src[0])), 0))),) * 2

    def run_ops(self, ops):
        (op, *a), = ops[0]
        if op == "snap":
            self.kda["e", a[1]] = self.kda.get(("s", a[0]), 0)
        elif op == "restore":
            self.kda["s", a[1]] = self.kda["e", a[0]]
        else:
            assert op == "spill"
            p, = a[2]
            lat, pk = self.lat[p * 2048:(p + 1) * 2048], self.pk[p * 512:(p + 1) * 512]
            self.host[a[0]] = {a[1]: (lat[None].clone(), pk[None].clone())}

    def prefill_launch(self, its):
        it, = its
        n, at = len(it.ids), it.base + it.start
        T, C = self.ecfg.prefill_shape([(it.start, n)])
        self.lat[at:at + n] = torch.tensor(it.ids, dtype=torch.float32)[:, None]
        end = self.last_pos(it.start, n, T)
        seen = self.lat[at + n:it.base + end + 1].sum() if dsa.union_t_on(C) else 0
        x = float((sum(it.ids) + float(seen) + (self.kda.get(("s", it.slot), 0) if it.start else 0)) % 65521)
        self.kda["s", it.slot] = x
        return NS(shape=("prefill", T, C), streams=torch.full((T, 4, 8), x), ids=[int(x) % 1009])

    def spec_launch(self, plan):
        return plan

    def spec_read(self, plan):
        sp = plan.spec  # (a planned acceptance: the prompt-tail pair)
        return [[(a if use else 0,) + (int(self.kda.get(("s", i + 1), 0)) % 1000 + 5,) * self.ecfg.spec_n
                 for i, (a, use) in enumerate(zip(sp["a_in"][0], sp["use"][0]))]]


def test_the_rank_side_on_a_toy_engine(monkeypatch, tmp_path):
    """Part 1 and part 2 end to end on one rank: the flaw is seen, the fixed arm is clean, the verdict passes."""
    import dataclasses

    monkeypatch.setattr(PS.FL, "graphs", lambda: 0)
    monkeypatch.setattr(PS, "MASK_SHAPES", ())
    ecfg = dataclasses.replace(PS.hybrid_config(S), tp=1, world=1, arena_cp=1, arena_tokens=600 * 2048)
    monkeypatch.setattr(PS, "PAGES", 600)
    monkeypatch.setattr(PS, "points", lambda e: [(2048, 32768, 0), (2048, 65536, 32768), (512, 131072, 65536)])
    r = object.__new__(PS.Rank)
    r.a, r.eng, r.ecfg = NS(rank=0, out=str(tmp_path), max_tokens=8), ToyRank(ecfg), ecfg
    r.say, r.gather, r.kda, r.base, r.Z, r.SPARE, r.seg = (lambda *x: None), (lambda v: [v]), [0, 1], 2048, 1, 2, PS.made_up()
    monkeypatch.setattr(r, "spread", lambda x: PS.norms(x, x), raising=False)
    shapes = r.part1()
    assert list(shapes) == ["2048x32768", "2048x65536", "512x131072"]
    r.tok = NS(decode=str)
    summary, runs = r.part2()
    assert PS.verdict(shapes, summary).startswith("PASS, the flaw is seen at 2048x65536, 512x131072"), (shapes, summary)
    assert summary["grown"][0]["states"] > 0 and len(runs) == len(PS.RUNS)
    assert all(len(x["tokens"]) == 8 for x in runs[0].values())
    assert "gaps" not in summary and PS.verdict({}, summary) == "PASS, the flaw is seen at part 2"


def test_a_repeat_that_differs_is_read_at_its_first_difference(monkeypatch):
    """One text of the repeated run parts at token 3: the third run gives the top two of that token's row."""
    r = object.__new__(PS.Rank)
    r.say, said = lambda x: said.append(x), []
    r.set_arena = lambda *x: None
    run = {q: dict(tokens=[q] * 8, state=[0]) for q in range(2)}
    other = {0: run[0], 1: dict(tokens=[1, 1, 1, 9, 9, 9, 9, 9], state=[0])}
    r.serve = lambda reqs, arm, moved, gaps: {q: dict(x, top2=[(q, 9, 0.1 * i) for i in range(8)]) for q, x in run.items()}
    out = r.first_gaps([], [], 1, [run, run, run, other, run, run, run])
    assert list(out) == ["repeat"] and len(said) == 1
    assert out["repeat"] == [dict(request=1, at=3, tokens=[1, 9], top2=(1, 9, 0.1 * 3))]


@pytest.mark.parametrize("moved", [0, 1])
def test_every_request_has_pages_and_the_group_it_was_given(moved):
    """j45: without continuous admission the scheduler gave every request base 0 and ignored the placement."""
    from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

    ecfg = PS.hybrid_config(S)
    n = PS.ROWS // ecfg.spec_n * ecfg.dp
    reqs = [[1] * (full * 2048 + cut + 2) for full, cut, _ in PS.wave(n)]
    got = {}
    for cont in (True, False):
        s = ReplicaScheduler(ecfg, S.EOS_IDS, chunk=2048, max_rows=8, spec=dict(mode="real", al=1.0, k=2), continuous=cont)
        s.apply_events([("add", r, reqs[r], 256, True) for r in PS.admission(n, ecfg.dp, moved)])
        got[cont] = s
    s = got[True]
    ext = PS.check_extents(s.groups, moved, s.gran, s.arena, 256 + PS.K)
    assert sorted(x[0] for g in ext for x in g) == list(range(n)) and all(len(g) == 8 for g in ext)
    assert all(x.slot == x.rid // ecfg.dp + 1 for g in s.groups for x in g)
    with pytest.raises(RuntimeError, match="runs in group"):
        PS.check_extents(s.groups, moved + 1, s.gran, s.arena, 256)
    with pytest.raises(RuntimeError, match="the extent before"):
        PS.check_extents(got[False].groups, moved, s.gran, s.arena, 256)
