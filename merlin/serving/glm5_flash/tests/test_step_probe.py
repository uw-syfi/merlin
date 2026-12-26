"""bench/step_probe.py, bench/step_forms.py and block_gate's k 3 arms on the CPU (no NKI SDK, no device)."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from merlin.serving.glm5_flash.bench import block_gate as BG
from merlin.serving.glm5_flash.bench import step_forms as SF
from merlin.serving.glm5_flash.bench import step_probe as P
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "merlin/serving/glm5_flash"


@pytest.fixture(scope="module")
def draws():
    return P.public_draws()


def test_public_draws_keep_the_recorded_loads(draws):
    assert draws.shape == (P.DRAWS, 42, P.ROWS, 8) and draws.max() < PL.N_EXPERTS
    assert all(len(set(r)) == 8 for r in draws[0, 5].tolist())
    for j in (0, 1):  # layer 3 takes recorded layer 3, layer 4 recorded layer 44; so do layers 5 and 6
        assert sorted(P.items(draws[2, j], 3 + j)) == sorted(P.items(draws[2, j + 2], 5 + j))
        assert P.items(draws[2, j], 3 + j) == P.items(draws[2, j + 2], 5 + j)


def test_draws_file(tmp_path, draws):
    np.savez(tmp_path / "a.npz", ids=draws[:3])
    assert np.array_equal(P.draws_of(tmp_path / "a.npz"), draws[:3])
    np.savez(tmp_path / "b.npz", ids=draws[:, :1])
    with pytest.raises(SystemExit, match="not"):
        P.draws_of(tmp_path / "b.npz")


@pytest.mark.parametrize("B", [24, 16, 8])
def test_even_calls_have_the_replayed_sum_on_every_rank(B, draws):
    calls = P.calls_of(draws[:1], B)
    rec, even, sums = calls["replay"][0], calls["even"][0], [0.0, 0.0]
    assert set(rec) == set(even) == {*PL.MOE_LAYERS, P.MTP_LAYER}
    for L in rec:
        for x in (rec[L], even[L]):
            assert x.shape == (4 * B, 8) and all(len(set(r)) == 8 for r in x.tolist())
        n, m = P.items(rec[L], L), P.items(even[L], L)
        assert min(m) == max(m) and abs(m[0] - sum(n) / 32) <= 1
        sums[0] += sum(n) / 32
        sums[1] += m[0]
    assert abs(sums[0] - sums[1]) <= 0.5
    np.testing.assert_array_equal(rec[3][B:2 * B], draws[0, 0, 24:24 + B])


def test_zero_owner_map_and_lift():
    """noitem: with own_po 0 no slot is a rank's own (own = flags @ own_po). The lifted bias picks the replayed experts."""
    po = PL.owner_map(3, 0).float()
    assert (torch.ones(4, 97) @ po).abs().sum() > 0 and (torch.ones(4, 97) @ torch.zeros_like(po)).abs().sum() == 0
    ids = np.stack([np.random.default_rng(i).permutation(288)[:8] for i in range(32)])
    b = P.lift(ids, 128)
    top = (torch.rand(32, 288) + b[:32]).topk(8).indices
    assert b.shape == (128, 288) and [set(x) for x in top.tolist()] == [set(x) for x in ids.tolist()]


@pytest.mark.parametrize("study", P.STUDIES)
def test_config_and_extents(study, monkeypatch):
    from merlin.serving.glm5_flash.service import settings as S

    st = P.STUDIES[study]
    e = dataclasses.replace(BG.k3_config(S, "k3srv", 0, 0), **st.config)
    assert S.PROFILES[P.PROFILE].mtp_k == 3 and e.spec_n == 4 and 3 * (P.ITERS + 1) + 4 <= P.START_BACK
    for shape in st.static:
        B, C = shape
        assert B in e.spec_rows and C in e.spec_buckets
        assert dsa._site_ok(B, e.spec_n, dsa.cp_local_pages(C, e.arena_cp) * dsa.PK_PAGE)
        for r in range(-3, 6):
            end = dsa.stripe(e.arena_cp)  # (the scratch stripe is nobody's)
            for base, ext, start in P.layout(e, shape, r):
                assert base == end and 0 < start <= ext - P.START_BACK
                end = base + ext
            assert end <= e.arena_tokens * e.arena_cp
            sp = P.plan_of(e, shape, r).spec
            assert C - 131072 <= max(f[0] for f in sp["fresh"][0]) <= C
            ring = [k for x in sp["kall"][0] for k in x]
            assert 0 not in ring + list(sp["slots"][0]) and len(set(ring)) == len(ring) and max(ring) < e.kda_slots
    if study == "c32":  # block_gate prices the probe's own config
        for arm, shape in (("c32n", (8, 262144)), ("c32n", (8, 786432)), ("c32q", (8, 262144)), ("c32x", (16, 786432))):
            g = BG.k3_config(S, arm, *shape)
            assert dataclasses.replace(e, dsa_cp_combine_buckets=g.dsa_cp_combine_buckets) == g
            assert (shape in g.dsa_cp_combine_buckets) == (shape in e.dsa_cp_combine_buckets) == (arm != "c32x")


MS = dict(base=52.0, base2=52.1, even=50.0, noitem=38.0, xh=51.5, bf=51.0)


def _run(study="c64", rounds=8, recompiles=0, **ms):
    st = P.STUDIES[study]
    v = [dict(round=r, shape=P.name(s), arm=a, rr_med_ms={**MS, **ms}[a] + 0.01 * (r % 2)) for r in range(rounds)
         for s in st.static for a in P.visit_order(st.arms, r)]
    return st, v, [dict(round=r, counts=True, recompiles=recompiles) for r in range(rounds)]


@pytest.mark.parametrize("study", P.STUDIES)
def test_the_parts_add_up(study):
    s = P.summarize(*_run(study))
    c = s["shapes"]["16x786432"]
    assert s["verdict"] == "MEASURED" and sum(c["parts"].values()) == pytest.approx(c["ms"]["base"], abs=0.01)
    assert c["base_minus"]["base2"]["ms"] == -0.1 and c["parts"]["items"] == 12 and c["parts"]["waits"] == 2


def test_invalid_runs():
    assert "5 counting" in P.summarize(*_run(rounds=4))["invalid"][0]
    assert P.summarize(*_run(base2=52.5))["verdict"] == P.summarize(*_run(recompiles=1))["verdict"] == "INVALID"
    assert P.summarize(*_run(), done=False)["verdict"] == P.summarize(P.STUDIES["c32"], [], [])["verdict"] == "INVALID"


def test_no_served_file_knows_the_benches():
    for d in ("neuron/engine", "neuron/ops", "service"):
        for f in (PKG / d).rglob("*.py"):
            assert not any(x in f.read_text() for x in ("step_forms", "tp32", "dsa_qlat")), f


def test_a_form_is_in_force_only_inside_a_decode_block():
    mod = types.ModuleType("m")
    mod.g = "served"
    eng = types.SimpleNamespace(_compiled=lambda name, fn: fn)
    forms = SF.Forms(eng, dict(served=[], xh=[(mod, "g", "other")]))
    see = lambda: mod.g  # noqa: E731
    assert eng._compiled("dblk_KKK", see)() == "served"
    forms.use("xh")
    assert (eng._compiled("dblk_KKK", see)(), mod.g, eng._compiled("spec_prep", see)()) == ("other", "served", "served")

    def fail():
        raise KeyError

    with pytest.raises(KeyError):
        eng._compiled("dblk_DK", fail)()
    assert mod.g == "served" and forms.launched == dict(served=1, xh=2)


def test_dry_run(tmp_path, study="c32"):  # (one study: they share the code, and a launch takes minutes on a small runner)
    env = dict(os.environ, PYTHONPATH=str(ROOT), GLM_SERVICE_TEST_STUB="1", GLM_STUB_WORLD="8", GLM_STUB_TP="2",
               NEURON_RT_VISIBLE_CORES="0-7")
    env.pop("GLM_MTP", None)  # (tests/conftest.py's 0; the launcher sets the profile's k)
    r = subprocess.run([sys.executable, "-m", P.MOD, "--study", study, "--world", "8", "--out", str(tmp_path), "--rounds",
                        "1", "--max-rounds", "1", "--gate-line", "1000", "--gate-max-wait-s", "20"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    res = json.loads((tmp_path / "result.json").read_text())
    st = P.STUDIES[study]
    assert res["done"] and res["study"] == study and len(res["visits"]) == 2 * len(st.static) * len(st.arms)
