"""bench/reload_answers.py (glm-agentx-uc-c64 plan 14: answers after a host-tier reload) on CPU: its prompts, its phases
against the real prefix cache, its lines, its planted faults, and the whole bench on the real multi-process stub service."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from merlin.serving.glm5_flash.bench import reload_answers as B
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import HOST_MIN, PAGE, PrefixCache

SMALL = dict(S=9, M=11, L=17)


class Tok:
    """A word-level tokenizer: equal words, equal ids."""

    def __init__(self):
        self.v = {}

    def __call__(self, text, add_special_tokens=False):
        one = lambda t: [self.v.setdefault(w, len(self.v) + 5) for w in re.findall(r"<[^>]*>|\w+|\W", t)]  # noqa: E731
        return types.SimpleNamespace(input_ids=one(text) if isinstance(text, str) else [one(t) for t in text])


@pytest.fixture(scope="module")
def docs():
    t = Tok()
    return {(g, s): B.Doc(t, 1000 * g + 10 * i, n) for i, (s, n) in enumerate(SMALL.items()) for g in B.GROUPS}


def test_every_question_shares_the_reuse_point_and_one_chunk(docs):
    for d in docs.values():
        for r, ps in ((d.r, [d.first, *d.qs]), (d.r3, [d.turn, *d.next])):
            assert {len(p.ids) for p in ps} == {r + B.N + 2} and len({tuple(p.ids) for p in ps}) == len(ps)
            assert len({tuple(p.ids[:r + 1]) for p in ps}) == 1  # (the token at r too: the hit's rule)
            assert all(0 <= p.page < r // PAGE for p in ps)
        assert d.next[0].ids[:d.r + 1] == d.qs[0].ids[:d.r + 1]
        assert d.next[0].page < d.r // PAGE <= d.next[1].page  # (one from the first generation, one from the second)
    assert docs[0, "S"].qs[0].ids[:PAGE] != docs[1, "S"].qs[0].ids[:PAGE]


def test_the_served_sizes_reload_in_one_and_two_waves():
    from merlin.serving.glm5_flash.service.pd_sched import FILL_WAVE_CHUNKS
    from merlin.serving.glm5_flash.service.prefix_cache import HOST_PAGES

    wave = FILL_WAVE_CHUNKS * HOST_PAGES * 8
    assert B.PAGES["S"] < B.PAGES["M"] <= wave < B.PAGES["L"] and B.PAGES["S"] * PAGE >= HOST_MIN
    p = S.PROFILES[S.PROFILES["AGENTX_UC_C64"].pd[0]]
    assert B.unfit("AGENTX_UC_C64") == [] and not p.pd


def test_a_profile_that_the_phases_do_not_fit_is_refused(monkeypatch, tmp_path):
    import dataclasses

    name = S.PROFILES["AGENTX_UC_C64"].pd[0]
    monkeypatch.setattr(S, "PROFILES", {**S.PROFILES, name: dataclasses.replace(S.PROFILES[name], kda_snaps=B.FILLERS)})
    assert B.unfit("AGENTX_UC_C64") == ["snapshot slots < fillers"] and B.unfit("AGENTX_UC_C32_COLO")
    a = argparse.Namespace(out=str(tmp_path / "o"), profile="AGENTX_UC_C64")
    assert B.main(a) == 2 and not (tmp_path / "o" / "service.log").exists()


def test_the_small_tier_keeps_the_served_proportions(monkeypatch):
    name = S.PROFILES["AGENTX_UC_C64"].pd[0]
    old = S.PROFILES[name]
    monkeypatch.setattr(S, "PROFILES", dict(S.PROFILES))
    monkeypatch.setenv(B.TIER_ENV, "32")
    B.small_tier()
    new = S.PROFILES[name]
    f = 32 / old.host_pool_gb
    assert (new.host_pool_gb, new.host_node_gb, new.host_tier_gb) == (32, old.host_node_gb * f, old.host_tier_gb * f)
    import dataclasses

    assert dataclasses.replace(new, host_pool_gb=old.host_pool_gb, host_node_gb=old.host_node_gb,
                               host_tier_gb=old.host_tier_gb) == old


class _Served:
    """The bench's client against one real PrefixCache in the served unit costs: requests of an `_all` are live together."""

    def __init__(self, tier_gb):
        gib = tier_gb * 2 ** 30
        self.c = PrefixCache(4, 156 * 8 * PAGE, 16, align=PAGE, gran=8 * PAGE, page_bytes=26738688, snap_bytes=18452480,
                             host_bytes=gib / 16, host_pool_bytes=gib / 8, host_node_bytes=gib / 16, host_nodes=(1, 1, 0, 0))
        self.rid, self.answers, self.sent = 0, [], B.collections.Counter()
        self.dropped, self.reused = set(), set()  # groups that freed a host entry; that spilled after it
        self.rec = types.SimpleNamespace(read=lambda ranks=False: None, bufs={}, faults=[], drops=0)

    def server(self):
        s = self.c.stats
        return dict(misses=s["misses"], host_hits=s["host_hits"], device_hits=s["inplace"] + s["copies"])

    def _all(self, reqs, n):
        out, live = [], []
        for ids, salt, g in reqs:
            self.rid += 1
            need = -(-(len(ids) + 4) // (8 * PAGE)) * 8 * PAGE
            d = self.c.admit(self.rid, ids, salt, len(ids) - 2, need, lambda k, g=g: k == g)
            assert d.kind != "wait"
            if salt.startswith(B.FAULT):
                spec = json.loads(salt[len(B.FAULT):])
                (h,) = [h for h in self.c.hosts[g].values() if h.salt == spec["salt"] and h.valid == spec["valid"]]
                pages = len(range(spec["rank"], h.npages, 8))
                assert spec["index"] < pages > 1 and len(self.c.hosts[g]) > 1
                self.rec.faults.append(dict(changed=True))
            live.append((d, len(ids)))
            self.sent[{"miss": "misses", "host": "host_hits"}.get(d.kind, "device_hits")] += 1
            out.append(d)
        for d, ln in live:
            if (at := (ln - 2) // PAGE * PAGE) > d.r:
                assert self.c.snapshot(d.entry, at) is not None
        for d, _ in live:
            self.c.release(d.entry)
        for g, ops in enumerate(self.c.take_ops()):
            for op in ops:
                self.dropped |= {g} if op[0] == "hdrop" else set()
                self.reused |= {g} if op[0] == "spill" and g in self.dropped else set()
        self.c.check()
        self.rec.drops = self.c.stats["host_drops"]
        return out

    plain = lambda self, reqs: self._all(reqs, 1)  # noqa: E731

    def ask(self, arm, way, cases):
        got = self._all([(p.ids, salt, g) for g, _, p, salt, _ in cases], 96)
        for (g, name, p, _, r), d in zip(cases, got, strict=True):
            self.answers.append(dict(arm=arm, way=way, case=f"g{g} {name}", g=g, tokens=p.ids[-5:], ok=True, kind=d.kind, r=d.r,
                                     want_r=0 if arm == "C" else r, group=d.group, cached=d.r, place=[g, g],
                                     chunks=[[d.r, B.N, 2048, 65536]]))


def test_the_phases_are_admitted_as_the_lines_need_on_the_served_cache():
    """The served document sizes, arena, snapshot slots and unit costs at the job's tier size: every C a miss, every D a
    device hit, every H a reload, at r; the host tier drops entries before the documents' reloads."""
    t = Tok()
    docs = {(g, s): B.Doc(t, 1000 * g + 10 * i, n) for i, (s, n) in enumerate(B.PAGES.items()) for g in B.GROUPS}
    c = _Served(32)
    res = dict(stub=True, counters={}, seconds={}, faults=[], floor=None, host=None)
    B.run(c, docs, res, True, lambda: None)
    assert [(f["group"], f["fault"], f["changed"], f["kind"], f["at"]) for f in res["faults"]] == [
        (g, k, True, "host", None) for g in B.GROUPS for k in ("page", "kda")]
    assert c.reused == set(B.GROUPS)
    assert B.invalid(res, c.answers) == []
    out = B.verdict(res, c.answers)
    assert out["verdict"] == "PASS", out
    n = {w: out["ways"][w]["pairs"] for w in out["ways"]}
    assert n["alone"] == 2 * 2 * 36 and min(n.values()) > 0, n
    assert res["host"]["drops"] > 0 and c.c.stats["host_node_drops"] > 0
    two = [a for a in B.pick(c.answers, "H", "all")]
    assert len(two) == 48 and all(a["kind"] == "host" for a in two)


def _res():
    """A clean result: 4 groups, one case each."""
    ans = []

    def add(arm, way, n, kind, r=4096):
        for g in range(4):
            name = "S next0" if arm in ("Db", "Da", "Ha") else "S q0"
            for _ in range(n):
                ans.append(dict(arm=arm, way=way, case=f"g{g} {name}", g=g, tokens=[g, 1, 2], ok=True, kind=kind, r=r, want_r=r,
                                group=g, cached=r, place=[g, g], chunks=[[r, B.N, 2048, 65536]]))
    add("C", "four", 2, "miss", 0)
    for w in B.WAYS:
        add("D", w, 2, "copy"), add("H", w, 2, "host")
    add("Db", "alone", 2, "inplace"), add("Da", "alone", 1, "inplace"), add("Ha", "alone", 2, "host")
    res = dict(stub=False, counters={"H": dict(sent={"a": 1}, server={"a": 1})},
               host=dict(drops=3, reused={r: 5 for r in range(32)}),
               faults=[dict(fault=k, changed=True, kind="host", at=3) for k in ("page", "kda") for _ in range(4)])
    return res, ans


def _set(ans, arm, way, i=0, **kw):
    B.pick(ans, arm, way)[i].update(kw)


@pytest.mark.parametrize("change, want", [
    (lambda r, a: None, "PASS"),
    (lambda r, a: _set(a, "H", "alone", tokens=[0, 1, 9]), "FAIL"),
    (lambda r, a: _set(a, "H", "all", tokens=[0, 1]), "FAIL"),
    (lambda r, a: _set(a, "Ha", "alone", tokens=[7]), "FAIL"),
    (lambda r, a: _set(a, "Da", "alone", tokens=[7]), "FAIL"),
    (lambda r, a: _set(a, "D", "four", tokens=[0, 1, 9]), "INCONCLUSIVE"),  # (its line is OPEN, the others hold)
    (lambda r, a: (_set(a, "D", "four", tokens=[0, 1, 9]), _set(a, "H", "four", tokens=[8], ok=False)), "FAIL"),
    (lambda r, a: (_set(a, "D", "four", tokens=[0, 1, 9]), _set(a, "H", "four", tokens=[8])), "INCONCLUSIVE"),
    (lambda r, a: _set(a, "C", "four", tokens=[0, 1, 9]), "INCONCLUSIVE"),  # (the chain compares two cold prefills)
    (lambda r, a: _set(a, "D", "alone", tokens=[0, 1, 9]), "FAIL"),  # (a plain repeat: plan 15)
    (lambda r, a: _set(a, "Db", "alone", tokens=[0, 1, 9]), "FAIL"),
    (lambda r, a: [x.update(ok=False) for x in B.pick(a, "D")], "FAIL"),
    (lambda r, a: _set(a, "H", "alone", kind="miss"), "INVALID"),
    (lambda r, a: _set(a, "H", "alone", r=2048), "INVALID"),
    (lambda r, a: _set(a, "D", "alone", kind="host"), "INVALID"),
    (lambda r, a: _set(a, "H", "alone", place=[0, 1]), "INVALID"),
    (lambda r, a: _set(a, "H", "alone", chunks=[[4096, 1000, 2048, 65536], [5096, 200, 2048, 65536]]), "INVALID"),
    (lambda r, a: r["counters"].update(D=dict(sent={"a": 1}, server={"a": 2})), "INVALID"),
    (lambda r, a: r["host"].update(drops=0), "INVALID"),
    (lambda r, a: r["host"]["reused"].update({5: 0}), "INVALID"),
    (lambda r, a: r["host"]["reused"].pop(5), "INVALID"),
    (lambda r, a: r.update(error="x"), "INVALID"),
    (lambda r, a: [f.update(at=None) for f in r["faults"][:3]], "INCONCLUSIVE"),
    (lambda r, a: [f.update(changed=False) for f in r["faults"][4:7]], "INCONCLUSIVE"),
])
def test_verdicts(change, want):
    res, ans = copy.deepcopy(_res())
    change(res, ans)
    res["floor"] = B.floor(ans)
    got = B.verdict(res, ans)
    assert got["verdict"] == want and bool(got["why"]) == (want != "PASS"), got


def test_the_plain_repeats_are_judged_and_printed(capsys):
    _, ans = copy.deepcopy(_res())
    assert B.repeats(ans)["result"] == "PASS" and B.repeats([])["result"].startswith("NONE")
    _set(ans, "D", "all", tokens=[0, 1, 9], text="other")
    rep = B.repeats(ans)
    assert rep["result"] == "PASS" and [(d["case"], d["at"]) for d in rep["all"]["differ"]] == [("g0 S q0", 2)]
    _set(ans, "D", "alone", tokens=[0, 1, 9])
    rep = B.repeats(ans)
    assert rep["result"] == "FAIL" and rep["why"] == ["repeats alone: 1 of 4 differ"]
    B.show(ans, rep)
    out = capsys.readouterr().out
    assert "REPEAT alone 4 pairs, 1 differ" in out and "TEXT C g0 S q0 right" in out and "REPEATS FAIL" in out


def test_a_planted_fault_changes_one_rank_of_one_entry():
    torch = pytest.importorskip("torch")
    c = PrefixCache(4, 64 * 8 * PAGE, 4, align=PAGE, gran=8 * PAGE, host_bytes=1 << 40, page_bytes=1, snap_bytes=1)
    for rid, salt in ((1, "x"), (2, "g0a")):
        d = c.admit(rid, list(range(rid, 20002 + rid)), salt, 20000, 16 * PAGE, lambda g: g == 0)
        c.snapshot(d.entry, 18432), c.release(d.entry), c._evict(d.entry)
    ex = ThreadPoolExecutor(1)

    def rank(t, g=0):
        store = {h: {"pages": {0: [torch.full((4,), 10. * h), torch.full((4,), 10. * h + 1)]}, "kda": [torch.full((2,), -1. * h)]}
                 for h in (1, 2)}
        return types.SimpleNamespace(g=g, t=t, pool=lambda: ex, host=types.SimpleNamespace(
            lanes={g: types.SimpleNamespace(store=store)}))

    spec = dict(group=0, salt="g0a", valid=18432, rank=3, index=1)
    for fault in ("page", "kda"):
        x = rank(3)
        assert B.plant(c, x, dict(spec, fault=fault)) == dict(planted=fault, hid=2, changed=True)
        s = x.host.lanes[0].store
        assert [p[0].item() for p in s[2]["pages"][0]] == ([20, 20] if fault == "page" else [20, 21])
        assert s[2]["kda"][0][0].item() == (-2 if fault == "page" else -1) and s[1]["pages"][0][0][0].item() == 10
        assert B.plant(c, rank(2), dict(spec, fault=fault)) is None and B.plant(c, rank(3, 1), dict(spec, fault=fault)) is None


def test_the_bench_on_the_real_stub_service(tmp_path, monkeypatch):
    """Both pools as processes, the bench's entry points, every phase over HTTP. The stub engine checks each prefill chunk's
    arena prefix and KDA state against the prompt, so a wrong reload stops it."""
    pytest.importorskip("aiohttp")
    if not os.path.isdir(os.environ.get("GLM_MODEL_DIR", "/model")):
        pytest.skip("no tokenizer")
    for k, v in dict(GLM_SERVICE_TEST_STUB="1", GLM_STUB_PREFILL_MS="0", GLM_STUB_DECODE_MS="0", GLM_STUB_DECODE16_MS="0",
                     GLM_RANK_THREADS="1").items():
        monkeypatch.setenv(k, v)
    a = argparse.Namespace(out=str(tmp_path / "o"), profile="AGENTX_UC_C64", tier_gb=0.3125, ready_s=900,
                           pages=",".join(map(str, SMALL.values())))
    rc = B.main(a)
    r = json.loads((tmp_path / "o" / "result.json").read_text())
    assert r["repeats"]["result"] == "PASS" and all(r["repeats"][k]["pairs"] for k in B.REPEATS)
    assert rc == 0 and r["result"]["verdict"] == "PASS", (r["result"], r.get("error"),
                                                         (tmp_path / "o" / "service.log").read_text()[-3000:])
    assert set(r["floor"]["lines"].values()) == {"EXACT"} and r["host"]["drops"] > 0
    rows = [json.loads(x) for x in (tmp_path / "o" / "answers.jsonl").read_text().splitlines()]
    assert all(len(x["tokens"]) == B.NEW for x in rows)
