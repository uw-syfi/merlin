"""bench/reload_answers.py (glm-agentx-uc-c64 plan 14: answers after a host-tier reload) on CPU: its prompts, its phases
against the real prefix cache, its lines, its planted faults, and the whole bench on the real multi-process stub service."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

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


TOK = Tok()


@pytest.fixture(scope="module")
def docs():
    return B.documents(TOK, SMALL)


@pytest.fixture(scope="module")
def served():
    """The documents at the job's sizes."""
    return B.documents(TOK, B.PAGES)


def test_every_question_shares_the_reuse_point_and_one_chunk(docs):
    for d in docs.values():
        for r, ps in ((d.r, [d.first, *d.qs]), (d.r3, [d.turn, *d.next, d.free])):
            assert {len(p.ids) for p in ps} == {r + B.N + 2} and len({tuple(p.ids) for p in ps}) == len(ps)
            assert len({tuple(p.ids[:r + 1]) for p in ps}) == 1  # (the token at r too: the hit's rule)
            assert all(0 <= p.page < r // PAGE for p in ps)
        assert d.next[0].ids[:d.r + 1] == d.qs[0].ids[:d.r + 1]
        assert d.next[0].page < d.r // PAGE <= d.next[1].page  # (one from the first generation, one from the second)
    copy_ = TOK("Copy").input_ids[0]  # a question's first word: no question before the prompt's own, so no reply to copy
    assert all(p.ids.count(copy_) == 1 for d in docs.values() for p in [d.first, *d.qs, d.turn, *d.next])
    assert all(copy_ not in d.free.ids and d.free.want is None for d in docs.values())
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
    """The bench's client against one real PrefixCache in the served unit costs, over modeled bytes: requests of an `_all` are
    live together, in a build the first one a step ahead of the others (as j53's rank logs show; it did so in some of the cold
    asks too, where the answers stayed equal: here those start together); each group runs one chunk a step, in the
    engine's compiled shape. A page's value and the KDA state hash everything the chunk read: the pages [0, start) in the
    arena, the state, its tokens and, on a full chunk, the compiled shape (a rounding that depends on it). Pages and states move
    by the cache's own ops, through per-rank host stores that `B.plant` can damage. An answer hashes what its last chunk left,
    so one wrong byte anywhere changes it. wrong: a fault planted before the first measured reload of its entry."""

    def __init__(self, tier_gb, wrong=None, moves=()):
        gib = tier_gb * 2 ** 30
        self.c = PrefixCache(4, 156 * 8 * PAGE, 16, align=PAGE, gran=8 * PAGE, page_bytes=26738688, snap_bytes=18452480,
                             host_bytes=gib / 16, host_pool_bytes=gib / 8, host_node_bytes=gib / 16, host_nodes=(1, 1, 0, 0))
        self.ecfg = S.engine_config(prof=S.PROFILES[S.PROFILES["AGENTX_UC_C64"].pd[0]])
        self.rid, self.answers, self.sent, self.calls = 0, [], B.collections.Counter(), 0
        self.dropped, self.reused = set(), set()  # groups that freed a host entry; that spilled after it
        self.rec = types.SimpleNamespace(read=lambda ranks=False: None, bufs={}, faults=[], drops=0)
        self.arena, self.snaps = [{} for _ in B.GROUPS], [{} for _ in B.GROUPS]  # page -> value; slot -> each rank's state
        self.store = [[{} for _ in range(8)] for _ in B.GROUPS]
        self.ex, self.wrong, self.moves = ThreadPoolExecutor(1), wrong, moves

    def server(self):
        s = self.c.stats
        return dict(misses=s["misses"], host_hits=s["host_hits"], device_hits=s["inplace"] + s["copies"])

    def _op(self, g, op, q=None):
        ar, st, k = self.arena[g], self.store[g], self.c.host_pages
        if op[0] == "copy":
            ar.update(dict(zip(op[2], [ar[p] for p in op[1]], strict=True)))
        elif op[0] == "restore":
            q["kda"] = [v.clone() for v in self.snaps[g][op[1]]]
        elif op[0] == "spill":
            for i, p in enumerate(op[3], op[2] * k):
                st[i % 8].setdefault(op[1], dict(pages={}, kda=None))["pages"].setdefault(op[2], []).append(ar[p].clone())
            self.reused |= {g} if g in self.dropped else set()
        elif op[0] == "spill_snap":
            for t, v in enumerate(self.snaps[g][op[2]]):
                st[t].setdefault(op[1], dict(pages={}, kda=None))["kda"] = [v.clone()]
        elif op[0] == "fill":
            for i, p in enumerate(op[3]):
                ar[p] = st[i % 8][op[1]]["pages"][op[2]][i // 8].clone()
        elif op[0] == "fill_snap":
            q["kda"] = [e[op[1]]["kda"][0].clone() for e in st]
        else:
            assert op[0] == "hdrop"
            self.dropped |= {g}
            for e in st:
                e.pop(op[1], None)

    def _ops(self):
        for g, ops in enumerate(self.c.take_ops()):
            for op in ops:
                self._op(g, op)

    def _plant(self, spec):
        lanes = lambda t: {spec["group"]: types.SimpleNamespace(store=self.store[spec["group"]][t])}  # noqa: E731
        got = [B.plant(self.c, types.SimpleNamespace(g=g, t=t, pool=lambda: self.ex, host=types.SimpleNamespace(
            lanes=lanes(t) if g == spec["group"] else {})), spec) for g in B.GROUPS for t in range(8)]
        (one,) = [x for x in got if x]
        return one

    def _chunk(self, q, n, shape):
        g, a, base = q["g"], q["at"], q["d"].entry.base // PAGE
        read = [int(self.arena[g][base + i]) for i in range(a // PAGE)] + [int(v) for v in q["kda"]]
        key = repr((read, q["ids"][a:a + n], shape if n == PAGE else None)).encode()
        val = lambda *x: torch.tensor([int.from_bytes(hashlib.blake2b(key + repr(x).encode(), digest_size=6).digest())])  # noqa: E731
        self.arena[g][base + a // PAGE], q["kda"] = val("page"), [val("kda", t) for t in range(8)]
        q["at"] += n
        q["chunks"].append([a, n, *shape])
        if q["at"] == q["safe"]:
            slot = self.c.snapshot(q["d"].entry, q["at"])
            assert slot is not None
            self._ops()
            self.snaps[g][slot] = [v.clone() for v in q["kda"]]

    def _all(self, reqs, n):
        live = []
        for ids, salt, g in reqs:
            self.rid += 1
            need = -(-(len(ids) + 4) // (8 * PAGE)) * 8 * PAGE
            d = self.c.admit(self.rid, ids, salt, len(ids) - 2, need, lambda k, g=g: k == g)
            assert d.kind != "wait"
            self._ops()
            if salt.startswith(B.FAULT):
                spec = json.loads(salt[len(B.FAULT):])
                (h,) = [h for h in self.c.hosts[g].values() if h.salt == spec["salt"] and h.valid == spec["valid"]]
                pages = len(range(spec["rank"], h.npages, 8))
                assert spec["index"] < pages > 1 and len(self.c.hosts[g]) > 1
                self.rec.faults.append(self._plant(spec))
            w = self.wrong
            if w and d.kind == "host" and (g, salt, d.r) == (w["group"], w["salt"], w["valid"]) and n > 1:
                assert self._plant(w)["changed"]
                self.wrong = None
            q = dict(g=g, ids=ids, d=d, at=d.r, end=len(ids) - 2, kda=[torch.zeros(1, dtype=torch.int64)] * 8, chunks=[])
            q["safe"] = q["end"] // PAGE * PAGE
            for op in d.ops:
                self._op(g, op, q)
            live.append(q)
            self.sent[{"miss": "misses", "host": "host_hits"}.get(d.kind, "device_hits")] += 1
        self.calls += 1
        ahead = [live[self.calls * 3 % len(live)]] if len(live) > 1 and n == 1 else []  # (whichever request arrived first)
        while left := [q for q in live if q["at"] < q["end"]]:
            step = {q["g"]: q for q in reversed(ahead or left)}.values()
            ahead = []
            ns = [min(PAGE, (q["safe"] if q["at"] < q["safe"] else q["end"]) - q["at"]) for q in step]
            shape = self.ecfg.prefill_shape([(q["at"], n) for q, n in zip(step, ns, strict=True)])
            for q, n in zip(list(step), ns, strict=True):
                self._chunk(q, n, shape)
        for q in live:
            self.c.release(q["d"].entry)
        self._ops()
        self.c.check()
        self.rec.drops = self.c.stats["host_drops"]
        return live

    def plain(self, reqs):
        return [dict(kind=q["d"].kind, r=q["d"].r, chunks=q["chunks"]) for q in self._all(reqs, 1)]

    def ask(self, arm, way, cases):
        got = self._all([(p.ids, salt, g) for g, _, p, salt, _ in cases], 96)
        for (g, name, p, _, r), q in zip(cases, got, strict=True):
            d, case = q["d"], f"g{g} {name}"
            self.answers.append(dict(arm=arm, way=way, case=case, g=g, ok=True, kind=d.kind, r=d.r, rid=self.rid,
                                     tokens=[int(v) for v in q["kda"]] + [(case, way) in self.moves],
                                     want_r=0 if arm == "C" else r, group=d.group, cached=d.r, place=[g, g],
                                     chunks=q["chunks"]))


@pytest.fixture
def k2(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", S.PROFILES["AGENTX_UC_C64"].mtp_k)


def test_the_free_question_counts_for_no_record():
    """Its answers hold no code: the 90% line leaves them out; one that moves is a difference like any other."""
    res, ans = copy.deepcopy(_res())
    more = [dict(a, case=f"g{a['g']} M free", ok=None) for a in ans if a["arm"] in ("Db", "Dc", "Da", "Ha")]
    res["floor"] = B.floor(ans + more)
    assert B.repeats(ans + more)["right"] == B.repeats(ans)["right"] and B.verdict(res, ans + more)["verdict"] == "PASS"
    next(a for a in more if a["arm"] == "Ha")["tokens"] = [9]
    assert B.verdict(res, ans + more)["verdict"] == "FAIL"


def _bench(docs, at_once=1, faults=True, **kw):
    c = _Served(32, **kw)
    res = dict(stub=True, counters={}, seconds={}, faults=[], builds=[], floor=None, host=None)
    B.run(c, docs, res, faults, lambda: None, at_once)
    return c, res


def test_the_phases_are_admitted_as_the_lines_need_on_the_served_cache(served, k2):
    """The served document sizes, arena, snapshot slots and unit costs at the job's tier size: every C a miss, every D a
    device hit, every H a reload, at r; the host tier drops entries before the documents' reloads. All 8 planted faults
    change their answer."""
    c, res = _bench(served)
    assert [(f["group"], f["fault"], f["changed"], f["kind"], f["at"] is not None) for f in res["faults"]] == [
        (g, k, True, "host", True) for g in B.GROUPS for k in ("page", "kda")]
    assert c.reused == set(B.GROUPS)
    assert B.invalid(res, c.answers) == []
    out = B.verdict(res, c.answers)
    assert out["verdict"] == "PASS", out
    assert out["mates"] == {"four": {}, "all": {}} and set(res["floor"]["lines"].values()) == {"EXACT"}
    n = {w: out["ways"][w]["pairs"] for w in out["ways"]}
    assert n == dict(alone=2 * 2 * 36, four=2 * 4 * 12, all=2 * 5 * 24, chain=3 * 3 * 20), n
    assert res["host"]["drops"] > 0 and c.c.stats["host_node_drops"] > 0
    two = [a for a in B.pick(c.answers, "H", "all")]
    assert len(two) == 48 and all(a["kind"] == "host" for a in two)


def test_a_prompt_that_moves_without_a_reload_is_no_reload_failure(served, k2):
    """j53's g1 L q2, asked 24 at once: its device hits moved too. Reported on its own; the way stays without a verdict."""
    c, res = _bench(served, faults=False, moves={("g1 L q2", "all")})
    out = B.verdict(res, c.answers)
    assert out["mates"] == {"four": {}, "all": {"g1 L q2": [1, 1, 1]}} and out["ways"]["all"]["lost"] == []
    assert {w: v["result"] for w, v in out["ways"].items()} == dict(alone="EQUAL", four="EQUAL", all="OPEN", chain="EQUAL")


def test_the_long_questions_are_the_reference_s(docs):
    """One long document for every group; its questions hold the file's own rule, chosen on the reference alone."""
    ref = B.reference()
    by = {x["record"]: x for x in ref["asked"] if "prompt" in x}
    assert ref["pages"] == B.PAGES["L"] and ref["seed"] == 20 and len(set(ref["questions"])) == 3
    assert all(by[i]["right"] and by[i]["min_margin"] >= ref["margin"] for i in ref["questions"])
    assert {id(docs[g, "L"]) for g in B.GROUPS} == {id(docs[0, "L"])} and docs[0, "S"].qs[0].ids != docs[1, "S"].qs[0].ids
    path = os.environ.get("GLM_MODEL_DIR", "/model")
    if not os.path.isdir(path):
        pytest.skip("no tokenizer")
    from transformers import AutoTokenizer

    long = B.documents(AutoTokenizer.from_pretrained(path), B.PAGES, ref)[3, "L"]
    assert B.unlike(ref, long) == [] and B.unlike(dict(ref, questions=[1159, 98, 11005]), long) == [98]


def test_builds_four_at_once_differ_without_a_fault(served, k2):
    """j53's chain: the group that went first crossed into the next context bucket a chunk later, so the salts' builds and
    their answers differ with no wrong byte. The bench refuses such builds; built alone they are equal."""
    c, res = _bench(served, at_once=4, faults=False)
    bad = B.invalid(res, c.answers)
    assert any("other chunks or compiled shapes" in b for b in bad) and B.verdict(res, c.answers)["verdict"] == "INVALID"
    ref = {a["case"]: a["tokens"] for a in B.pick(c.answers, "Db")}
    built = {}
    for x in res["builds"]:
        built.setdefault((x["salt"], x["case"]), []).append(x["chunks"])
    off = {k for s, k in built if s == "a" and built["a", k] != built["b", k]}
    assert off and {a["case"][:4] for a in B.pick(c.answers, "Ha") if a["tokens"] != ref[a["case"]]} == off
    c, res = _bench(served, faults=False)
    assert B.builds_off(res["builds"]) == [] and set(res["floor"]["lines"].values()) == {"EXACT"}


@pytest.mark.parametrize("fault", ["page", "kda"])
@pytest.mark.parametrize("gen, g", [("first", 2), ("long", 1), *(("second", g) for g in B.GROUPS)])  # (second: the job's 8)
def test_a_reload_that_returns_wrong_bytes_fails(served, k2, g, fault, gen):
    """Each planted fault, in the entry of a measured reload (of the first generation, of the long document that the groups
    share, or of the chain's second): FAIL, in the way that read it, with nothing else off."""
    d = served[g, "L" if gen == "long" else "S" if fault == "page" else "M"]
    r, q = (d.r3, d.next[0]) if gen == "second" else (d.r, d.qs[0])
    c, res = _bench(served, faults=False, wrong=dict(fault=fault, group=g, salt=f"g{g}a", valid=r, index=q.page // 8,
                                                      rank=q.page % 8 if fault == "page" else (2 * g + 1) % 8))
    assert c.wrong is None and B.invalid(res, c.answers) == []
    out = B.verdict(res, c.answers)
    hit = {w for w, v in out["ways"].items() if v["result"] == "FAIL"}
    assert out["verdict"] == "FAIL" and ("chain" if gen == "second" else "alone") in hit and hit <= (
        {"alone", "four", "all", "chain"} if gen != "second" else {"chain"}), out
    assert {x["case"][:2] for w in hit for x in out["ways"][w]["which"]} == {f"g{g}"}


def _res():
    """A clean result: 4 groups, one case each."""
    ans = []

    def add(arm, way, n, kind, r=4096):
        for g in range(4):
            name = "S next0" if arm in ("Db", "Dc", "Da", "Ha") else "S q0"
            for _ in range(n):
                ans.append(dict(arm=arm, way=way, case=f"g{g} {name}", g=g, tokens=[g, 1, 2], ok=True, kind=kind, r=r, want_r=r,
                                group=g, cached=r, place=[g, g], chunks=[[r, B.N, 2048, 65536]]))
    add("C", "four", 2, "miss", 0)
    for w in B.WAYS:
        add("D", w, 2, "copy"), add("H", w, 2, "host")
    add("Db", "alone", 2, "inplace"), add("Dc", "alone", 1, "inplace"), add("Da", "alone", 1, "inplace"), add("Ha", "alone", 2, "host")
    res = dict(stub=False, counters={"H": dict(sent={"a": 1}, server={"a": 1})},
               host=dict(drops=3, reused={r: 5 for r in range(32)}),
               faults=[dict(fault=k, changed=True, kind="host", at=3) for k in ("page", "kda") for _ in range(4)])
    res["builds"] = [dict(salt=s, case=f"g{g} S", what=w, r=x, want_r=x, mates=0, chunks=[[x, 2048, 2048, 32768]],
                          kind="miss" if w == "first" else "host" if s == "a" else "inplace")
                     for w, x in (("first", 0), ("turn", 4096)) for s in B.SALTS for g in range(4)]
    return res, ans


def _set(ans, arm, way, i=0, **kw):
    B.pick(ans, arm, way)[i].update(kw)


@pytest.mark.parametrize("change, want", [
    (lambda r, a: None, "PASS"),
    (lambda r, a: _set(a, "H", "alone", tokens=[0, 1, 9]), "FAIL"),
    (lambda r, a: _set(a, "H", "all", tokens=[0, 1]), "FAIL"),
    (lambda r, a: _set(a, "Ha", "alone", tokens=[7]), "FAIL"),
    (lambda r, a: _set(a, "Da", "alone", tokens=[7]), "FAIL"),
    (lambda r, a: _set(a, "D", "four", tokens=[0, 1, 9]), "INCONCLUSIVE"),  # (moved without a reload)
    (lambda r, a: (_set(a, "D", "four", tokens=[0, 1, 9]), _set(a, "H", "four", tokens=[8], ok=False)), "FAIL"),
    (lambda r, a: (_set(a, "D", "four", tokens=[0, 1, 9]), _set(a, "H", "four", tokens=[8])), "INCONCLUSIVE"),
    (lambda r, a: (_set(a, "D", "four", tokens=[0, 1, 9]), _set(a, "H", "four", 2, tokens=[8])), "FAIL"),  # (another prompt)
    (lambda r, a: [_set(a, "D", "four", i, tokens=[0, 1, 9]) for i in (0, 2)], "INCONCLUSIVE"),  # (2 of 4: OPEN)
    (lambda r, a: _set(a, "C", "four", tokens=[0, 1, 9]), "INCONCLUSIVE"),  # (the chain's line rests on it)
    (lambda r, a: _set(a, "Dc", "alone", tokens=[0, 1, 9]), "INCONCLUSIVE"),  # (two equal builds differ: chain OPEN)
    (lambda r, a: r["builds"][0].update(chunks=[[0, 2048, 2048, 65536]]), "INVALID"),
    (lambda r, a: r["builds"][0].update(mates=3), "INVALID"),
    (lambda r, a: r["builds"][12].update(kind="copy"), "INVALID"),  # (a's next turn: not from a reload)
    (lambda r, a: r["builds"].clear(), "INVALID"),
    (lambda r, a: _set(a, "H", "alone", chunks=[[4096, B.N, 2048, 131072]]), "INVALID"),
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
    assert B.repeats(ans)["right_by_size"] == {"S": [32, 32], "S next turn": [8, 8]}
    _set(ans, "D", "all", tokens=[0, 1, 9], text="other")
    rep = B.repeats(ans)
    assert rep["result"] == "PASS" and [(d["case"], d["at"]) for d in rep["all"]["differ"]] == [("g0 S q0", 2)]
    _set(ans, "D", "alone", tokens=[0, 1, 9])
    rep = B.repeats(ans)
    assert rep["result"] == "FAIL" and rep["why"] == ["repeats alone: 1 of 4 differ"]
    B.show(ans, rep)
    out = capsys.readouterr().out
    assert "MATES all g0 S q0 moved without a reload" in out
    assert "REPEAT alone 4 pairs, 1 differ" in out and "TEXT C g0 S q0 right" in out and "REPEATS FAIL" in out


def test_a_planted_fault_changes_one_rank_of_one_entry():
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


BYTE_FAULTS = {}


def _byte_fault(fn):
    BYTE_FAULTS[fn.__name__] = fn
    return fn


@_byte_fault
def planted_page(mp, H, lane, plant):
    plant("page")
    return ["1"]


@_byte_fault
def planted_kda(mp, H, lane, plant):
    plant("kda")
    return ["kda"]


@_byte_fault
def stale_conv_of_one_layer(mp, H, lane, plant):
    """The host copy of one KDA layer's convolution rows (not the larger state) is another entry's."""
    lane.store[2]["kda"][0][1].copy_(lane.store[1]["kda"][0][1])
    return ["kda"]


@_byte_fault
def kda_scatter_lost(mp, H, lane, plant):
    mp.setattr(H.DeviceStore, "scatter_kda", lambda self, slot: (None, []))
    return ["kda"]


@_byte_fault
def kda_into_another_slot(mp, H, lane, plant):
    orig = H.DeviceStore.scatter_kda
    mp.setattr(H.DeviceStore, "scatter_kda", lambda self, slot: orig(self, slot - 1))
    return ["kda"]


@_byte_fault
def last_wave_lost(mp, H, lane, plant):
    orig, n = H.DeviceStore.scatter_pages, []
    mp.setattr(H.DeviceStore, "scatter_pages",
               lambda self, bufs, phys: n.append(1) or (orig(self, bufs, phys) if len(n) < 2 else (None, [])))
    return ["2"]


@_byte_fault
def pages_swapped(mp, H, lane, plant):
    orig = H.DeviceStore.scatter_pages
    mp.setattr(H.DeviceStore, "scatter_pages", lambda self, bufs, phys: orig(self, bufs, phys[::-1]))
    return ["0", "1"]


@_byte_fault
def one_number_of_a_page(mp, H, lane, plant):
    lane.store[2]["pages"][1][0][-1] += 1
    return ["2"]


@_byte_fault
def memory_given_out_early(mp, H, lane, plant):
    """The entry's host memory overwritten by a later spill before the reload has read it."""
    orig = H.Lane._copy_in

    def copy_in(self, src, wave, kda):
        src.result()["pages"][0][0].copy_(self.store[1]["pages"][0][0])
        return orig(self, src, wave, kda)

    mp.setattr(H.Lane, "_copy_in", copy_in)
    return ["0"]


def _reload_rig(monkeypatch, fault=None):
    """One rank's lane over CPU pools and the engine's own regions: two entries of 3 pages and a KDA state spilled, the
    second one reloaded twice in two waves -> (what the read-back said, the bad parts expected)."""
    from test_plan10_host_tier import _host_shell

    from merlin.serving.glm5_flash.service import host_tier as H
    from merlin.serving.glm5_flash.service import pd_sched, pd_xfer

    monkeypatch.setattr(pd_sched, "FILL_WAVE_CHUNKS", 1)
    monkeypatch.setattr(H, "WAVE_PAGES", 2)
    eng = _host_shell(31, pages=14)
    gen = torch.Generator().manual_seed(5)
    for pool in (eng.lat, eng.pk, eng.sconv, eng.sssm):
        for t in pool.values():
            t.copy_(torch.randn(t.shape, generator=gen).to(t.dtype))
    rx = pd_xfer.RankXfer(eng, eng.ecfg, 1, lambda *_: None, arenas=[None])
    lane, said = H.HostTier(rx, eng.ecfg).lanes[0], []
    B.ReadBack(lane, 1, said.append)
    for hid, lo in ((1, 1), (2, 4)):
        lane.run(H._chunks(rx.cp, "spill", hid, lo, 3) + [("spill_snap", hid, hid)])
    rx.drain()

    def plant(kind):
        c = types.SimpleNamespace(hosts=[{h: types.SimpleNamespace(hid=h, salt=f"e{h}", valid=9) for h in (1, 2)}])
        x = types.SimpleNamespace(g=0, t=1, pool=rx.pool, host=types.SimpleNamespace(lanes={0: lane}))
        assert B.plant(c, x, dict(group=0, rank=1, salt="e2", valid=9, fault=kind, index=1))["changed"]

    want = BYTE_FAULTS[fault](monkeypatch, H, lane, plant) if fault else []
    for rid in (7, 8, 9):
        lane.run([("fill_open", rid, 2)])
        for w in H._waves(rx.cp, 2, 8, 3, 2 + rid % 2):
            lane.run([("fill_issue", rid) + w])
            lane.run([("fill_land", rid)])
    rx.drain()
    rx.pool().shutdown()
    return said, want


def _reads(said, ranks=range(8)):
    return [dict(said, rank=t, bad=said["bad"] if t == 1 else []) for t in ranks]


HIT = [dict(kind="host", g=0, hid=2)]


def test_a_reload_s_bytes_are_the_spill_s(monkeypatch):
    said, _ = _reload_rig(monkeypatch)
    assert [(e["rid"], e["hid"], e["pages"], e["bad"], e["forced"]) for e in said] == [(7, 2, 3, [], False), (9, 2, 3, [], False)]
    reads = [x for e in said for x in _reads(e)]
    planted = [dict(fault="kda", group=0, rank=1, index=0, rid=12)]
    seen = _reads(dict(said[0], rid=12, forced=True, bad=["kda"]))
    assert B.bytes_result(HIT, reads + seen, planted)["result"] == "PASS"
    assert B.bytes_result(HIT, reads, planted)["result"] == B.bytes_result(HIT, reads, [])["result"] == "INCONCLUSIVE"
    assert B.bytes_result(HIT, reads + _reads(dict(seen[1], bad=["0", "kda"])), planted)["result"] == "INCONCLUSIVE"
    assert B.bytes_result(HIT, _reads(said[0], range(7)) + seen, planted)["result"] == "INVALID"
    assert B.bytes_result(HIT + [dict(HIT[0], hid=3)], reads + seen, planted)["result"] == "INVALID"


@pytest.mark.parametrize("fault", BYTE_FAULTS)
def test_a_reload_of_wrong_bytes_fails_whatever_the_answer_says(monkeypatch, fault):
    """Each fault, in a reload that counts: FAIL, naming the page or the KDA state, with no answer looked at."""
    said, want = _reload_rig(monkeypatch, fault)
    assert said[0]["bad"] == want, said
    got = B.bytes_result(HIT, [x for e in said for x in _reads(e)], [])
    assert got["result"] == "FAIL" and got["wrong"][0]["rank"] == 1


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
    got = r["bytes"]
    assert (got["wrong"], got["short"], got["result"]) == ([], [], "INCONCLUSIVE") and got["reads"] >= got["entries"] > 0
    rows = [json.loads(x) for x in (tmp_path / "o" / "answers.jsonl").read_text().splitlines()]
    assert all(len(x["tokens"]) == B.NEW for x in rows)
