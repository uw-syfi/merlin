"""CPU: bench_pd_prefill's window packer and its profile analysis (launch-order map with the count and offset
self-checks; probe-0a's rule: nc_exec_running events carry no model name)."""

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_prefill as B


def test_packer_fills_windows_in_order():
    p = B.Packer(2, 4, 512)
    p.add(0, "a", "ra", list(range(1300)))  # 3 chunks
    p.add(0, "b", "rb", list(range(600)))   # 2 chunks
    p.add(1, "c", "rc", list(range(100)))
    steps = list(p.steps())
    assert len(steps) == 2
    g0 = [(c[0], c[3], len(c[2])) if c else None for st in steps for c in st[0]]
    assert g0 == [("a", 0, 512), ("a", 512, 512), ("a", 1024, 276), ("b", 0, 512), ("b", 512, 88), None, None, None]
    assert [c and c[0] for c in steps[0][1]] == ["c", None, None, None] and steps[1][1] == [None] * 4


def _rank(n=13, reps=4, shift=0.0, drop=0):
    ex, rec, t, h = [], [], 1000.0, 5_000_000_000
    for i in range(2 * reps):
        for k in range(n):
            if i < reps and k == 0:
                h_launch = h + i * 50_000_000
                rec.append((h_launch, h_launch + 7, "r0"))
                t = h_launch / 1e6 + 3.0 + (shift if i == 2 else 0.0)
            else:
                rec.append((h + i * 50_000_000 + k, 0, f"r{k}"))
            ex.append((t, t + 2.0 + k * 0.1, 1.9 + k * 0.1, None))
            t += 2.5 + k * 0.1
    ex = ex[:len(ex) - drop]
    return dict(rank=0, timing={"65536": dict(sync_wall_ms=[45.0] * reps, queued_wall_ms_per_step=40.0,
                                               queued_launch_ms=5.0)},
                profiles={"65536": dict(executions=ex, launches=2 * reps * n, rec=rec, marks=[("queued", 0, 1)],
                                        n_regions=n, reps=reps)})


def test_profile_map_checks():
    ok = B.analyze_rank(_rank(), "65536")
    assert "error" not in ok, ok
    s = ok["sync"]
    assert len(s["region_ms"]) == 13 and abs(s["region_ms"][0] - 1.9) < 1e-9 and s["gap_before_ms"][0] is None
    assert abs(s["gap_before_ms"][1] - 0.5) < 1e-6 and abs(s["wall_ms"] - 45.0) < 1e-9
    assert "count check" in B.analyze_rank(_rank(drop=1), "65536")["error"]
    assert "offset check" in B.analyze_rank(_rank(shift=4.0), "65536")["error"]


def test_summarize_attrib(tmp_path):
    """--arms summary: op regions mapped to terms (per rank sums, median over ranks), plan 42's groups, B - A."""
    import json
    from types import SimpleNamespace

    names = ["s.embed.embed", "L0.attn_mix", "L0.attn.ag", "L0.gdn", "L0.attn.ar", "L0.mlp_mix", "L0.moe.ag",
             "L0.moe.router", "L0.moe.map", "L0.moe.experts", "L0.moe.combine", "L0.moe.shared", "L0.moe.epi",
             "L0.moe.rs", "L3.qsa_proj.w0", "L3.qsa_scores.w0", "L3.qsa_select.w0", "L3.qsa_cat", "L3.qsa_back",
             "lm_head"]
    kinds = [["embed"], ["hc_mix"], ["all_gather"], ["gdn_prefill"], ["all_reduce"], ["hc_combine_mix"],
             ["all_gather"], ["moe_router"], ["moe_map"], ["moe_experts"], ["moe_combine"], ["moe_shared"],
             ["moe_epilogue"], ["reduce_scatter"], ["qsa_proj"], ["qsa_scores"], ["qsa_select"], ["qsa_cat"],
             ["qsa_prefill_back"], ["lm_head_argmax"]]
    terms = [B.region_term(n, k) for n, k in zip(names, kinds)]
    assert terms == ["embed", "hc", "coll.ag", "gdn", "coll.rs", "hc", "a2a.ag", "moe.router", "moe.map",
                     "moe.experts", "moe.combine", "moe.shared", "moe.epilogue", "a2a.rs", "qsa_front.proj",
                     "qsa_front.scores", "qsa_sel", "qsa_sel.cat", "qsa_back", "head"]
    n = len(names)
    for arm in ("A", "B"):
        for r in range(16):
            d = _rank(n=n)
            d["rank"] = r
            p, t = d["profiles"].pop("65536"), d["timing"].pop("65536")
            p.update(region_names=names, region_kinds=kinds)
            d["profiles"] = {"op": p, "block": dict(p)}
            d["timing"] = {"op": t, "block": t}
            d.update(phase="done", fails=[], s4=dict(passed=True) if r == 0 else None)
            (tmp_path / f"pd_{arm}_rank{r}.json").write_text(json.dumps(d))
    a = SimpleNamespace(ctx=65536)
    S = B.summarize_attrib(tmp_path, 16, a, {"A": 0, "B": 0})
    op = S["arms"]["A"]["op"]
    assert op["ranks_ok"] == 16 and op["n_regions"] == n
    assert abs(op["terms"]["hc"]["med"] - (2.0 + 2.4)) < 1e-9 and op["terms"]["hc"]["n_regions"] == 2
    moe = op["vs_plan42"]["moe"]
    assert abs(moe["measured_med"] - sum(1.9 + k * 0.1 for k in range(7, 13))) < 1e-9 and moe["plan42"] == 200.9
    assert set(op["vs_plan42"]) == set(B.PLAN42_TERMS) | {"host+entry"}
    assert all(abs(v) < 1e-12 for v in S["b_minus_a_ms"].values()) and S["block_b_minus_a_ms"]["wall"] == 0
    assert S["arms"]["A"]["block"]["regions"][0]["name"] == "s.embed.embed" and S["fails"] == []


def test_parse_runs():
    runs = B.parse_runs("I:100352@131072:block:all,I:65536:op+layer+mixer+block:none,B:100352@131072:block:none")
    assert [r["tag"] for r in runs] == ["I98k", "I64k", "B98k"]
    assert runs[1]["grans"] == ["op", "layer", "mixer", "block"] and runs[0]["s4"] == "all"
    with pytest.raises(AssertionError):
        B.parse_runs("I:65536:block:none,I:65536:op:none")  # one run per (arm, ctx)
    with pytest.raises(AssertionError, match="power of two"):
        B.parse_runs("I:100352:block:none")
    with pytest.raises(AssertionError):
        B.parse_runs("I:65536:blocks:none")
    assert [(r["ctx"], r["bucket"]) for r in runs] == [(100352, 131072), (65536, 65536), (100352, 131072)]
    m = B.parse_runs("M:100352@131072:block:none")[0]  # I on PD_PREFILL_4C_MTP: the MTP window step's per-step cost
    assert m["tag"] == "M98k" and B.ARMS["M"] == B.ARMS["I"] and B.ARM_PROFILE["M"] == "PD_PREFILL_4C_MTP"
    assert (m["ctx"], m["bucket"]) == (100352, 131072)
    with pytest.raises(AssertionError, match="power of two"):
        B.parse_runs("I:100352@114688:block:none")  # j209: the fused front's kernels need NL / 16 a power of two


def test_moe_imbalance_and_region_excess():
    names = ["L0.attn", "L0.moe.ag", "L0.moe.router", "L0.moe.experts", "L0.moe.rs", "L1.moe.ag", "L1.moe.experts",
             "L1.moe.rs"]
    per = {0: [1.0, 0.5, 0.2, 1.0, 2.0, 0.4, 3.0, 0.3], 1: [1.0, 0.6, 0.2, 2.0, 1.0, 0.5, 1.0, 2.0]}
    m = B.moe_imbalance(names, per)["total"]
    assert m["layers"] == 2
    assert m["comp_max"] == pytest.approx(2.2 + 3.0) and m["comp_min"] == pytest.approx(1.2 + 1.0)
    assert m["ag_min"] == pytest.approx(0.9) and m["rs_min"] == pytest.approx(1.3)
    assert m["critical_path"] == pytest.approx(0.9 + 5.2 + 1.3)
    ex = B.region_excess(names, per, ["L0.attn..L0.moe.rs", "L1.moe.ag..L1.moe.rs"], {0: [5.7, 3.7], 1: [5.0, 4.0]})
    assert ex[0]["n_ops"] == 5 and ex[0]["excess_ms_med"] == pytest.approx(0.5 * ((5.7 - 4.7) + (5.0 - 4.8)))
    assert ex[1]["excess_ms_med"] == pytest.approx(0.5 * (0.0 + 0.5))
