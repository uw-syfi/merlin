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


@pytest.mark.parametrize("off", ["W", "A"])
def test_summarize_esplit_vs_served(tmp_path, off):
    """--runs E / W at one context (E / A before the switch, as j250): the arm's startup self-test rows, step ms
    ON - OFF per granularity, and the step outputs (each window's last-row logits per group) on the same inputs."""
    import json
    from types import SimpleNamespace

    import torch

    n = 13
    for tag, slow in (("E64k", 0.0), (off + "64k", 0.5)):
        for r in range(16):
            d = _rank(n=n)
            d["rank"] = r
            p, t = d["profiles"].pop("65536"), d["timing"].pop("65536")
            if slow:  # every region of OFF 0.5 ms longer on the device
                p["executions"] = [(s, e + slow, ms + slow, x) for s, e, ms, x in p["executions"]]
            p.update(region_names=[f"r{k}" for k in range(n)], region_kinds=[["x"]] * n)
            d.update(profiles={"layer": p}, timing={"layer": t}, phase="done", fails=[], ctx=65536,
                     impls=dict(moe_routed="fp8_esplit_pd" if tag[0] == "E" else "fp8_ws_dq"))
            if tag[0] == "E":
                d["esplit_pd_self_test"] = dict(
                    nmb=264, secs=30.0 + r, k1=dict(rows_differ=r % 2, w_maxabs=1e-6), k2=dict(stage_rows=100 + r),
                    es_dr=[dict(rel=5e-3, rel_fp32=0.06), dict(rel=4e-3, rel_fp32=0.05)],
                    layer=dict(rel=0.05 + r * 1e-4))
            (tmp_path / f"pd_{tag}_rank{r}.json").write_text(json.dumps(d))
    g = torch.Generator().manual_seed(0)
    for grp in range(4):
        base = torch.randn(4, 1000, generator=g)
        ids = [int(x) for x in base.argmax(1)]
        on = base * 1.01
        on_ids = list(ids)
        if grp == 2:
            on_ids[1] = ids[1] + 1  # one next id flipped
        torch.save(dict(group=grp, ids=ids, logits=base.bfloat16()), tmp_path / f"pd_{off}64k_out_g{grp}.pt")
        torch.save(dict(group=grp, ids=on_ids, logits=on.bfloat16()), tmp_path / f"pd_E64k_out_g{grp}.pt")
    S = B.summarize_attrib(tmp_path, 16, SimpleNamespace(ctx=65536), {"E64k": 0, off + "64k": 0})
    st = S["arms"]["E64k"]["esplit_self_test"]
    assert st["ranks"] == 16 and st["layer_rel_max"] == pytest.approx(0.05 + 15e-4) and st["nmb"] == 264
    assert st["es_dr_rel_fp32_max"] == 0.06 and st["k2_stage_rows_max"] == 115
    assert "esplit_self_test" not in S["arms"][off + "64k"]
    pr = S["esplit_vs_served"]["64k"]
    assert pr["moe_routed"] == dict(on="fp8_esplit_pd", off="fp8_ws_dq")
    assert pr["layer"]["delta_busy"] == pytest.approx(-0.5 * n * 1, rel=1e-6)
    o = pr["outputs"]
    assert o["rows"] == 16 and o["ids_agree"] == 15 and o["flips"][0]["group"] == 2 and o["within_tol"]
    assert 0.005 < o["logits_rel_max"] < 0.02
    (tmp_path / "pd_E64k_out_g3.pt").unlink()
    assert "missing" in B.compare_outputs(tmp_path, "E64k", off + "64k", 4)["error"]


# ------------------------------------------------------------------------------------------------ plan 72
def _pb_varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _pb_event(typ, phase, pid, attrs):
    """One ntrace event as NRT writes it: field 7 the type, 14 the phase, 15 the pair id, 12 the attributes."""
    m = _pb_varint(7 << 3) + _pb_varint(typ) + _pb_varint(14 << 3) + _pb_varint(phase)
    m += _pb_varint(15 << 3) + _pb_varint(pid)
    for k, v in attrs.items():
        kv = _pb_varint(1 << 3 | 2) + _pb_varint(len(k)) + k.encode() + _pb_varint(2 << 3 | 2)
        kv += _pb_varint(len(v)) + v.encode()
        m += _pb_varint(12 << 3 | 2) + _pb_varint(len(kv)) + kv
    import struct

    return struct.pack("<I", len(m)) + m


def _ntrace(path, regions, reps, cc_of):
    """2 x reps steps of `regions` (names): two physical-core exec events per execution, cc_of(name) -> [(offset us,
    dur us)] collectives; region k of step i spans 1000 + 10 k us."""
    import gzip

    b, pid, t, eid = bytearray(), 0, 10**9, 500
    for i in range(2 * reps):
        for k, nm in enumerate(regions):
            dur = (1000 + 10 * k) * 1000
            for core, skew in ((4, 0), (5, 300)):
                b += _pb_event(7, 1, pid, dict(exec_id=str(eid), device_core_idx=str(core),
                                               nc_timestamp_ns=str(t + skew)))
                b += _pb_event(7, 2, pid, dict(nc_timestamp_ns=str(t + dur - skew)))
                pid += 1
            for o, d in cc_of(nm):
                b += _pb_event(8, 1, pid, dict(exec_id=str(eid), op_id="1", nc_timestamp_ns=str(t + int(o * 1000))))
                b += _pb_event(8, 2, pid, dict(nc_timestamp_ns=str(t + int((o + d) * 1000))))
                pid += 1
            b += _pb_event(9, 1, pid, dict(size="2"))  # another event type: skipped
            pid += 1
            t += dur + 50_000
            eid += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(bytes(b))


def test_cc_offsets_from_ntrace(tmp_path):
    """Per region kind (GDN / QSA layers masked apart), over sync steps 1 .. reps - 1: the device span and each
    collective's start offset and duration (us)."""
    regions = ["L0.attn_mix..L0.mlp_mix", "L0.moe.router..L0.moe.post", "L3.moe.router..L3.moe.post", "lm_head"]
    cc = {"L0.moe.router..L0.moe.post": [(20.0, 60.0), (85.0, 125.0), (700.0, 260.0)],
          "L3.moe.router..L3.moe.post": [(40.0, 60.0), (105.0, 125.0), (900.0, 260.0)],
          "L0.attn_mix..L0.mlp_mix": [(5.0, 50.0)]}
    _ntrace(tmp_path / "i-1" / "s" / "ntrace.pb.gz", regions, 3, lambda nm: cc.get(nm, []))
    names = regions * 6
    r = B.cc_offsets(tmp_path, names, len(regions), 3, {3})
    assert set(r) == {"Lg.attn_mix..Lg.mlp_mix", "Lg.moe.router..Lg.moe.post", "Lq.moe.router..Lq.moe.post"}
    g = r["Lg.moe.router..Lg.moe.post"]
    assert g["n"] == 2 and g["span_us"] == 1010.0 and g["cc"] == [[20.0, 60.0], [85.0, 125.0], [700.0, 260.0]]
    assert r["Lq.moe.router..Lq.moe.post"]["cc"][2] == [900.0, 260.0]
    with pytest.raises(RuntimeError, match="executions in the ntrace"):
        B.cc_offsets(tmp_path, names[:-1], len(regions), 3, {3})


def _plan72_files(tmp_path, f_region_ms=2.6, f_step_gain=20.0, sha_bad=(), logit_bad=False, st_fail=()):
    """E128k / F128k rank files at "layer": 4 layers (L3 QSA), each MoE region 2.9 ms (E) / f_region_ms (F), the rest
    of the step f_step_gain ms faster in F; each rank's out_sha, k2_timing, self-test, the groups' logits."""
    import json

    import torch

    names = ["L0.attn_mix..L0.mlp_mix", "L0.moe.ag..L0.moe.post", "L1.attn_mix..L1.mlp_mix", "L1.moe.ag..L1.moe.post",
             "L2.attn_mix..L2.mlp_mix", "L2.moe.ag..L2.moe.post", "L3.attn_mix..L3.qsa_front",
             "L3.qsa_back..L3.mlp_mix", "L3.moe.ag..L3.moe.post", "lm_head"]
    moe = ["all_gather", "moe_router", "all_gather", "moe_map", "moe_experts", "reduce_scatter"]
    kinds = [["gdn_prefill"], moe, ["gdn_prefill"], moe, ["gdn_prefill"], moe, ["qsa_prefill_front"],
             ["qsa_prefill_back"], moe, ["lm_head_argmax"]]
    n, reps = len(names), 4
    for tag in ("E128k", "F128k"):
        f = tag[0] == "F"
        ms = [(f_region_ms if f else 2.9) if "moe_experts" in k else (5.0 - (f_step_gain / 6 if f else 0.0))
              for k in kinds]
        for r in range(16):
            d = _rank(n=n, reps=reps)
            p, t = d["profiles"].pop("65536"), d["timing"].pop("65536")
            ex, i = [], 0
            for s in range(2 * reps):
                t0 = 1e6 + s * 1e3
                for k in range(n):
                    ex.append((t0, t0 + ms[k], ms[k], None))
                    t0 += ms[k] + 0.01
            rec = [(0, 0, names[k % n]) for k in range(2 * reps * n)]
            for s in range(reps):  # the launch records: region 0's host time 3 ms before its device start
                h = int((ex[s * n][0] - 3.0) * 1e6)
                rec[s * n] = (h, h + 7, names[0])
            p.update(executions=ex, rec=rec, region_names=names, region_kinds=kinds,
                     cc={"Lg.moe.ag..Lg.moe.post": dict(n=6, span_us=ms[1] * 1e3,
                                                        cc=[[30.0, 60.0], [95.0, 120.0], [2000.0, 600.0]])})
            wall = sum(ms) + 3.0
            t.update(sync_wall_ms=[wall] * reps)
            d.update(rank=r, profiles={"layer": p}, timing={"layer": t}, phase="done", fails=[], ctx=131072,
                     out_sha="ab" * 16 if not (f and r in sha_bad) else "cd" * 16, out_sha_repeat_equal=True,
                     k2_timing=dict(T=8192, tables_equal=True, k2_us=415.0, k2v2_us=260.0 + r))
            d["esplit_pd_self_test"] = dict(fails=[])
            if f:
                d["esplit_pd_self_test"]["x8"] = dict(fails=list(st_fail) if r == 5 else [])
            (tmp_path / f"pd_{tag}_rank{r}.json").write_text(json.dumps(d))
    g = torch.Generator().manual_seed(0)
    for grp in range(4):
        base = torch.randn(4, 100, generator=g).bfloat16()
        ids = [int(x) for x in base.float().argmax(1)]
        torch.save(dict(group=grp, ids=ids, logits=base), tmp_path / f"pd_E128k_out_g{grp}.pt")
        on = base.clone()
        if logit_bad and grp == 1:
            on.view(torch.int16)[0, 0] ^= 1
        torch.save(dict(group=grp, ids=ids, logits=on), tmp_path / f"pd_F128k_out_g{grp}.pt")


@pytest.mark.parametrize("case", ["go", "between", "kill_region", "kill_sha", "kill_logits", "kill_selftest"])
def test_plan72_pair(tmp_path, case):
    """Summary "x8_vs_e": F vs E at 131k against PLAN72's frozen lines: GO (region <= 2.75, step <= E - 18,
    bitwise everywhere), KILL (region > 2.95, any non-bitwise output, any self-test failure), else BETWEEN."""
    from types import SimpleNamespace

    kw = dict(go={}, between=dict(f_step_gain=10.0), kill_region=dict(f_region_ms=3.0), kill_sha=dict(sha_bad=(7,)),
              kill_logits=dict(logit_bad=True), kill_selftest=dict(st_fail=("k2v2",)))[case]
    _plan72_files(tmp_path, **kw)
    S = B.summarize_attrib(tmp_path, 16, SimpleNamespace(ctx=131072), {"E128k": 0, "F128k": 0})
    P = S["x8_vs_e"]["128k"]
    want = {"go": "GO", "between": "BETWEEN"}.get(case, "KILL")
    assert P["verdict"] == want, P
    reg = P["moe_region_gdn_ms_F128k"]
    assert reg["layers"] == 3 and reg["median"] == pytest.approx(kw.get("f_region_ms", 2.6))
    assert P["moe_region_qsa_ms_E128k"]["layers"] == 1 and P["moe_region_gdn_ms_E128k"]["median"] == pytest.approx(2.9)
    gain = kw.get("f_step_gain", 20.0)
    assert P["step_delta_wall_ms"] == pytest.approx(4 * (kw.get("f_region_ms", 2.6) - 2.9) - gain)
    assert P["k2"]["k2_us_med"] == 415.0 and P["k2"]["k2v2_us_max"] == 275.0 and P["k2"]["tables_equal"]
    assert P["cc_offsets_us"]["F128k"]["Lg.moe.ag..Lg.moe.post"]["cc"][1] == [95.0, 120.0]
    o = P["outputs"]
    assert o["bitwise"] == (case not in ("kill_sha", "kill_logits"))
    assert o["differ"] == ([7] if case == "kill_sha" else []) and o["repeat_equal"] == {"E128k": True, "F128k": True}
    assert P["self_test"]["pass"] == (case != "kill_selftest") and P["self_test"]["ranks"] == 16


def test_k2_timing_glue(tmp_path, monkeypatch):
    """K2 / K2 v2 timed alone: T = the world rows of the largest prefill bucket, both on the same records, the
    tables compared, device us per label from the profile (kernels and the profiler stood in)."""
    from types import SimpleNamespace

    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import profile as PR
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A

    seen = []

    def tables(rec, w, world, variant="k2"):
        seen.append((variant, tuple(rec.shape), world))
        return tuple(torch.zeros(2) for _ in range(7))

    monkeypatch.setattr(A, "tables", tables)
    monkeypatch.setattr(A, "tables8", lambda rec, w, world: tables(rec, w, world, A.X8_PREP))
    monkeypatch.setattr(rt, "compile", lambda fn, **kw: fn)

    def prof(fn, iters, labels, prof_dir=None, warm=2):
        fn()
        return dict(ok=True, per_label={"k2": [0.41] * iters, "k2v2": [0.26] * iters})

    monkeypatch.setattr(PR, "profile_calls", prof)
    w = {"f_w_gu": torch.zeros(32, 1), "expert_start": torch.tensor([64]), "f_e0": torch.zeros(1)}
    eng = SimpleNamespace(static_env={"w.head": {}, "w.L0.moe": w}, world=16, dev="cpu",
                          ecfg=SimpleNamespace(prefill_buckets=(2048,), tp=4))
    r = B.k2_timing(eng, tmp_path / "k2")
    assert r == dict(T=8192, iters=10, tables_equal=True, k2_us=410.0, k2v2_us=260.0)
    assert {v for v, _, _ in seen} == {"k2", A.X8_PREP} and all(s == (8192, 20) and wd == 16 for _, s, wd in seen)
