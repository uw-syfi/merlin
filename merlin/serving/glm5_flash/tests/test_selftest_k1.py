"""glm-agentx-uc-c64 plan 1 (CPU): the start-up self-test at 2 verify rows per request (service/selftest_k1.py): its
case lists, the rule that a served one-program site without a case stops the start, and the cases' verdicts."""

from __future__ import annotations

import dataclasses
import functools
import types

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import selftest_k1 as K
from merlin.serving.glm5_flash.service import settings as S

BUCKETS = tuple(131072 * i for i in range(1, 9))
SITE = tuple((B, C) for B in (16, 24) for C in BUCKETS[1:])  # Pl >= 8192: 262,144 up


def _ecfg(monkeypatch, k: int = 1, **kw):
    """C64's decode pool at MTP k with its rows fused, and the dsa state `Engine.__init__` sets from it."""
    monkeypatch.setattr(S, "MTP_K", 3)
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_PD_D"]), mtp_k=k, **kw)
    monkeypatch.setattr(dsa, "CP_FUSE", e.dsa_cp_fuse)
    monkeypatch.setattr(dsa, "CP_FUSE_ROWS", frozenset((B, e.spec_n) for B in e.dsa_cp_fuse_rows))
    return e


def _names(e) -> list[str]:
    """The CP site cases `device_cases` registers for the config: the fused-site cases and `cp_r2_combine_cases`'."""
    eng = types.SimpleNamespace(ecfg=e, tp_rank=0)
    E = types.SimpleNamespace(_tp_gather=None, _tp_rs=None)
    return [c.name for c in ST.cp_r2_combine_cases(eng, 8, None, None, None, None, E)] + [
        ST.cp_decode_fuse_case_name(B, C, e.spec_n) for B, C in ST.cp_decode_fuse_cases(e)]


def test_every_served_2_row_site_has_its_bitwise_case(monkeypatch):
    e = _ecfg(monkeypatch)
    assert K.cp_site_n2_cases(e) == SITE and K.served_sites(e) == tuple((B, 2, C) for B, C in SITE)
    names = _names(e)
    assert {K.cp_site_n2_case_name(B, C) for B, C in SITE} <= set(names) and len(set(names)) == len(names)
    assert not any(n.startswith(("dsa_cp_site_r2_", "dsa_cp_combine_b")) for n in names)  # (4-row inputs)
    K.check_site_coverage(ST, e, names)


@pytest.mark.parametrize("drop", ["dsa_cp_site_n2_b24_786432", "dsa_cp_site_n2_b16_262144"])
def test_a_served_site_without_its_case_stops_the_start(monkeypatch, drop):
    """The fused-site case of the same shape (a tolerance against the unfused site) does not stand in for it."""
    e = _ecfg(monkeypatch)
    names = [n for n in _names(e) if n != drop]
    assert drop.replace("site_n2_b", "decode_fuse_n2_b") in names
    with pytest.raises(RuntimeError, match="without a self-test case"):
        K.check_site_coverage(ST, e, names)


def test_device_cases_applies_the_rule(monkeypatch):
    """`install`'s `device_cases`: the parent's list, refused when a served shape is missing from it."""
    e = _ecfg(monkeypatch)
    built = []
    g = dict(__name__=ST.__name__, cp_r2_combine_cases=lambda *a: [],
             cp_decode_fuse_case_run=None,
             device_cases=lambda *a: [ST.Case(n, "dsa_arena", lambda: 0.0) for n in built])
    K.install(g)
    eng = types.SimpleNamespace(ecfg=e)
    with pytest.raises(RuntimeError, match="without a self-test case"):
        g["device_cases"](eng, 0, 32, None)
    built += _names(e)
    assert [c.name for c in g["device_cases"](eng, 0, 32, None)] == built
    assert ST.K1_INSTALLED and ST.device_cases.__wrapped__ is not ST.device_cases


def test_4_row_engines_keep_their_cases(monkeypatch, r2_table):
    e = _ecfg(monkeypatch, k=3)
    assert K.cp_site_n2_cases(e) == K.cp_combine_n2_cases(e) == ()
    names = _names(e)
    assert [n for n in names if n.startswith("dsa_cp_site_r2_")] == [
        ST.cp_site_r2_case_name(B, C) for B, C in ST.cp_site_r2_cases(e)]
    assert K.served_sites(e) == tuple((B, 4, C) for B, C in SITE)
    K.check_site_coverage(ST, e, names)
    with pytest.raises(RuntimeError):
        K.check_site_coverage(ST, e, [n for n in names if n != "dsa_cp_decode_fuse_b24_786432"])
    for lvl in (0, 2):  # no one-program site: nothing to cover
        monkeypatch.setattr(dsa, "CP_FUSE", lvl)
        K.check_site_coverage(ST, e, [])


def test_combine_cases_cover_each_served_form(monkeypatch):
    e = _ecfg(monkeypatch, dsa_cp_combine_buckets=((24, 786432),))
    assert K.cp_combine_n2_cases(e) == ((24, 4, 786432),)  # (the served forms alone)
    more = dataclasses.replace(e, dsa_cp_combine_buckets=((24, 786432), (24, 262144), (24, 131072), (16, 786432)))
    assert K.cp_combine_n2_cases(more) == ((16, 4, 786432), (24, 0, 131072), (24, 4, 262144))
    assert K.cp_combine_n2_cases(dataclasses.replace(e, dsa_cp_combine_buckets=())) == ()
    assert K.cp_combine_n2_cases(dataclasses.replace(e, dsa_cp_combine="xla")) == ()


def test_case_inputs():
    q, q_idx, _, _, pk, base_r, start = K.case_inputs(ST, 8, 8, 3, 1, 131072, 16, "equal")
    zero = (q_idx.float().abs().sum((1, 2)) == 0).view(8, 2)
    assert zero.all(1).tolist() == [True, False] * 4 and (~zero).all(1).tolist() == [False, True] * 4
    assert base_r.view(8, 2)[:, 0].tolist() == base_r.view(8, 2)[:, 1].tolist() and len(set(base_r.tolist())) == 8
    assert start.view(8, 2).diff(dim=1).view(-1).tolist() == [1] * 8
    ties = K.case_inputs(ST, 8, 8, 3, 1, 131072, 16, "ties")[4]
    assert bool((ties[1024:1724] == ties[0]).all()) and not bool((ties[1000] == ties[0]).all())
    assert K.case_inputs(ST, 8, 8, 3, 1, 131072, 16, "short")[6].tolist()[:4] == [0, 1, 37, 38]


@pytest.mark.parametrize("bad,want", [(None, 0.0), ("one_bit", float("inf")), ("nan", float("inf"))])
def test_site_case_verdict(monkeypatch, bad, want):
    """A single flipped bit of o, on one kind only, or a non-finite o fails the case; so does a shape that does not run
    both levels."""
    _ecfg(monkeypatch)
    ran, logs = [], []

    def compile_fn(region):
        def f(*args):
            fuse = region.keywords["fuse"]
            ran.append(fuse)
            o = torch.ones(24, 8, 256, dtype=torch.bfloat16)
            if bad == "one_bit" and fuse == 4 and ran.count(4) == 2:  # ("ties")
                o.view(torch.int16)[23, 7, 255] ^= 1
            if bad == "nan":
                o[0, 0, 0] = float("nan")
            return o, o.float()
        return f

    w = dict(w_uk=torch.zeros(8, 1))
    run = lambda C: K.cp_site_n2_case_run(ST, 8, 0, w, compile_fn, "cpu", logs.append, None, None, C, 24)  # noqa: E731
    assert run(262144) == want and ran == [2, 4] * 3
    assert run(131072) == float("inf") and "SETUP" in logs[-1] and len(ran) == 6  # (Pl 4096: no fused site)


def test_reference_reads_its_scores_by_row(monkeypatch):
    """The unfused n 2 region alone, at Pl 4096 and 8192, sees the 1-row scores; they are the 2-row ones bit for bit and
    the served function is back after each call, also when the region raises."""
    served, seen = dsa.arena_scores, []
    g = torch.Generator().manual_seed(0)
    q, w = torch.randn(4, 32, 128, generator=g).to(torch.bfloat16), torch.rand(4, 32, generator=g)
    pk = torch.randn(3 * 8192, 128, generator=g).to(torch.bfloat16)
    base = torch.tensor([0, 0, 8192, 8192], dtype=torch.int32)

    def region(P, boom=False, *, fuse):
        seen.append((fuse, dsa.arena_scores is served))
        if boom:
            raise ValueError("boom")
        return dsa.arena_scores(q, w, pk, base, P, 2)

    comp = K.reference_by_row(lambda f: f)
    ref, fused = (comp(functools.partial(region, fuse=k)) for k in (0, 4))
    for P in (4096, 8192):
        assert torch.equal(ref(P), fused(P)) and dsa.arena_scores is served
    assert seen == [(0, False), (4, True)] * 2
    with pytest.raises(ValueError):
        ref(8192, True)
    assert dsa.arena_scores is served


@pytest.mark.parametrize("level", [0, 4])
@pytest.mark.parametrize("bad,want", [(None, 0.0), ("o_bit", float("inf")), ("lat_bit", float("inf")),
                                      ("nan", float("inf"))])
def test_combine_case_verdict(monkeypatch, level, bad, want):
    """A wrong NKI combine (one flipped bit of o or o_lat, on one kind of input only) or a non-finite o fails the case at
    both levels. At level 0 (Pl 4096) both arms' regions, and only those, are traced with the by-row scores."""
    _ecfg(monkeypatch)
    served, ran, by_row = dsa.arena_scores, [], []

    def compile_fn(region):
        def f(*args):
            impl = region.keywords["combine"]
            assert region.keywords["fuse"] == level
            ran.append(impl)
            by_row.append(dsa.arena_scores is not served)
            o = torch.ones(16, 8, 256, dtype=torch.bfloat16)
            lat = torch.ones(16, 8, 512)
            if impl == "nki" and ran.count("nki") == 4:  # ("short")
                if bad == "o_bit":
                    o.view(torch.int16)[15, 7, 255] ^= 1
                elif bad == "lat_bit":
                    lat.view(torch.int32)[15, 7, 511] ^= 1
            if bad == "nan":
                o[0, 0, 0] = float("nan")
            return o, lat
        return f

    w = dict(w_uk=torch.zeros(8, 1))
    C = 131072 if level == 0 else 262144
    assert K.cp_combine_n2_case_run(ST, 8, 0, w, compile_fn, "cpu", lambda *a: None, None, None, C, 16, level) == want
    assert ran == ["xla", "nki"] * 4 and by_row == [level == 0] * 8 and dsa.arena_scores is served


def test_only_2_row_cases_take_the_reference_form(monkeypatch):
    got = []
    g = dict(__name__=ST.__name__, cp_r2_combine_cases=None, device_cases=None,
             cp_decode_fuse_case_run=lambda cp, rank, w, compile_fn, *a, **k: got.append(compile_fn))
    K.install(g)
    mine = lambda f: f  # noqa: E731
    g["cp_decode_fuse_case_run"](8, 0, None, mine, "cpu", B=24, n=4)
    g["cp_decode_fuse_case_run"](8, 0, None, mine, "cpu", B=4)
    g["cp_decode_fuse_case_run"](8, 0, None, mine, "cpu", B=24, n=2)
    assert got[:2] == [mine, mine] and got[2] is not mine


@pytest.mark.parametrize("B", [16, 24])
@pytest.mark.parametrize("wrong", [None, "bit", "weight", "order"])
def test_level_0_combine_case_on_eight_ranks(monkeypatch, B, wrong):
    """The level-0 combine case itself (Pl 4096, its real inputs, the by-row scores, 8 rank threads with the TP
    collectives' contract): 0.0 on every rank with the program's torch contract; a program that flips one bit, weights
    by a neighbour head's lse or swaps two of its row pieces fails it."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_combine as TC
    from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import _weights

    monkeypatch.setattr(dsa, "arena_scores", dsa.arena_scores)  # (the rank threads swap it concurrently: restore it)
    pieces = []

    def program(la, lse_r, *ps):
        pieces.append(len(ps))
        if wrong == "weight":
            lse_r = lse_r.roll(1, -1)
        if wrong == "order":
            ps = (ps[1], ps[0]) + ps[2:]
        c = dsa.cp_combine_reference(la, lse_r, *ps)
        if wrong == "bit":  # (each rank's largest weighted partial: it survives the reduce-scatter's sum)
            c.view(-1).view(torch.int32)[int(c.abs().view(-1).argmax())] ^= 1 << 20
        return c

    logs = []
    res = TC._eight_ranks(lambda r, ag, rs: K.cp_combine_n2_case_run(
        ST, 8, r, _weights(TC.HL, r), lambda f: f, "cpu", logs.append, ag, rs, 131072, B, 0), program, monkeypatch)
    assert set(pieces) == {B // 4} and len(pieces) == 8 * len(K.COMBINE_KINDS), (pieces, logs[-2:])
    assert (res == [0.0] * 8) if wrong is None else (float("inf") in res and set(res) <= {0.0, float("inf")}), res
