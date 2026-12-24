"""CPU self-checks of the qwen-agentx-pd16 evaluator (no hardware claim): `run.py static`.

The task contract (task.json + pd16.json, and objectives.toml / vibesys.input.toml against them); the shared
evaluator's own self-checks that apply to this task (oracle records, margin grading, the sampled-not-greedy bound, the
MTP protocol, the source audit, the chip audit with allowed_chips [16], occupancy, the harness argv and parser, the
corpus verifier); the pool audit on synthetic layouts (the 8:8 P/D target, the 8 x 2-chip base, 3 x 4c decode pools,
and every broken layout rejected); the MTP draft-length rule; the scoring of both objectives and the record stream.
Then, when `transformers` and the tokenizer are available (QWEN_MODEL_DIR, default /model), end to end against CPU
mocks of a whole-node deployment (pd16_mock.py): the check stage passes every probe group (mock sizes) on the P/D
layout and on the colocated one, each broken deployment fails its admission, and the measure stage runs one stand-in
harness client at C144 against the P/D mock (a few seconds of load) and scores both objectives.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import agentx_bench
import evaluate as E
import mtp
import selftest as S

import pd16_contract
import pd16_evaluate as P
import pd16_pools

HERE = Path(__file__).resolve().parent


def expect_fail(fn, name, needle=None):
    try:
        fn()
    except (AssertionError, TypeError, ValueError, KeyError) as exc:
        assert needle is None or needle in str(exc), (name, str(exc))
        return str(exc)
    raise AssertionError(f"accepted: {name}")


def main(contract, task, root):
    task = Path(task)
    contract_selftest(contract, task)
    refs = E.load_refs()
    S.oracle_selftest(refs)
    S.grading_selftest()
    S.sampling_selftest(refs)
    S.mtp_selftest(contract)
    S.scope_selftest(root)
    S.audit_selftest(contract)
    S.occupancy_selftest()
    S.bench_selftest(contract["measurement"])
    S.corpus_selftest(contract["measurement"])
    pools_selftest(contract)
    mtp_rule_selftest(contract, task)
    score_selftest(contract)
    model_dir = Path(os.environ.get("QWEN_MODEL_DIR", "/model"))
    if (model_dir / "config.json").is_file():
        print("pd16 selftest: mounted checkpoint", E.verify_model_dir(contract, model_dir))
    else:
        print(f"pd16 selftest: checkpoint pins not checked ({model_dir} not mounted here)")
    mock_selftest(contract, refs, model_dir)
    print(f"pd16 selftest {contract['task']} (profile {contract['service']['profile']}, "
          f"C{contract['measurement']['concurrency']}, objectives {sorted(contract['pd16']['objectives'].values())}): "
          "PASS")


# ---------------------------------------------------------------------------------------------- contract
def contract_selftest(c, task):
    svc, m, pd = c["service"], c["measurement"], c["pd16"]
    assert c["task"] == task.name == "qwen-agentx-pd16", c["task"]
    assert svc["profile"] == svc["expected_config"]["profile"] == "AGENTX_PD16", svc
    assert svc["allowed_chips"] == [16] and c["deployment"] is None, svc
    assert svc["expected_config"]["bench_concurrency"] == m["concurrency"] == 144, m
    assert svc["expected_config"]["max_context"] == 262144 and svc["expected_config"]["kv_dtype"] == "bf16"
    assert m["benchmark_duration_s"] == 3600 and E.measurement(c)["mode"] == "full", m
    assert m["headline"] == "agentx_pd16_tput_per_chip" and m["headline_source"] == "tput_per_chip", m
    assert m["public_dataset"] == "semianalysis_cc_traces_weka_062126_256k" and m["random_seed"] == 42
    assert m["num_dataset_entries"] == 393 and m["benchmark_grace_period_s"] == 30 and "1.0.14" in m["harness"]
    assert c["probes"]["capacity"] == dict(prompts=144, length=89000, waves=2, workers=144, revisit=8), c["probes"]
    assert c["probes"]["isolation"] == dict(conversations=16, shared_tokens=89000), c["probes"]
    assert pd["cores"] == list(range(64)) and pd["host_private_bytes"] == 1400 * 10**9, pd
    assert pd["allowed_mtp_draft_tokens"] == [0, 2], pd
    assert pd["objectives"] == dict(throughput="agentx_pd16_tput_per_chip",
                                    interactivity="agentx_pd16_median_intvty"), pd
    assert pd["milestone"] == dict(name="M1", tput_per_chip=25500.0, median_intvty=35.0, p90_intvty=30.0), pd
    # the manifest and the objectives name the same pair
    man = tomllib.loads((task / "vibesys.input.toml").read_text())
    obj = tomllib.loads((task / "objectives.toml").read_text())
    names = [o["name"] for o in obj["objective"]]
    assert names == [pd["objectives"]["throughput"], pd["objectives"]["interactivity"]], names
    assert all(o["direction"] == "max" for o in obj["objective"]) and "pareto" in obj and obj["samples"] == 1, obj
    assert man["benchmark"]["result_protocol"] == 2 and man["metric"] == names[0], man
    assert man["catalogue"]["hardware"]["count"] == 16, man
    for stage in ("accuracy", "benchmark"):
        assert man[stage]["command"][1] == "${PROJECT_ROOT}/.vibesys/tasks/qwen-agentx-pd16/run.py", man[stage]
    # pd16.json is validated: every malformed variant is refused
    good = json.loads((task / "pd16.json").read_text())
    t = json.loads((task / "task.json").read_text())
    for name, bad in {"cores 32": dict(good, cores=32), "budget 0": dict(good, host_private_gb=0),
                      "k 7": dict(good, allowed_mtp_draft_tokens=[0, 7]), "k dup": dict(good, allowed_mtp_draft_tokens=[2, 2]),
                      "k bool": dict(good, allowed_mtp_draft_tokens=[True]),
                      "objective renamed": dict(good, objectives=dict(good["objectives"], throughput="x")),
                      "one objective": dict(good, objectives=dict(throughput=good["objectives"]["throughput"])),
                      "unknown key": dict(good, window=900), "milestone str": dict(good, milestone=dict(
                          good["milestone"], p90_intvty="30"))}.items():
        expect_fail(lambda: pd16_contract.load(_task_dir(t, bad)), f"pd16.json {name}")
    for name, bad in {"8 chips": dict(t, allowed_chips=[8]), "2 chips": dict(t, allowed_chips=[16, 2]),
                      "C set": dict(t, measurement=dict({k: v for k, v in t["measurement"].items() if k != "concurrency"},
                                                         allowed_concurrency=[96, 144, 192])),
                      "floor": dict(t, measurement=dict(t["measurement"], min_p90_intvty=30.0)),
                      "replicas": dict(t, allowed_chips=[2], deployment=dict(replicas=8, chips_per_replica=2,
                                                                             host_private_gb_per_replica=150),
                                       measurement=dict(t["measurement"], headline_source="deployment_tput_per_chip"))
                      }.items():
        expect_fail(lambda: pd16_contract.load(_task_dir(bad, good)), f"task.json {name}")
    # C168 instead of C144 is one value
    c168 = pd16_contract.load(_task_dir(dict(t, measurement=dict(t["measurement"], concurrency=168)), good))
    assert c168["service"]["expected_config"]["bench_concurrency"] == 168
    print("pd16 selftest: contract OK")


def _task_dir(t, pd):
    import atexit
    import shutil
    d = Path(tempfile.mkdtemp(prefix="pd16-task-"))
    atexit.register(shutil.rmtree, d, True)
    (d / "task.json").write_text(json.dumps(t))
    (d / "pd16.json").write_text(json.dumps(pd))
    return d


# ---------------------------------------------------------------------------------------------- pools
def _rows(groups, wb_total=128 * 10**9):
    rows = []
    for chips, world, _ in groups:
        cores = [4 * c + j for c in chips for j in range(4)]
        rows += [dict(type="constructed", rank=i % world, world=world, visible_cores=str(core),
                      config=dict(layers=list(range(48)), world=world), weight_bytes=wb_total // world)
                 for i, core in enumerate(cores)]
    return rows


def _pools(spec):
    return [dict(name=n, role=r, chips=list(c), world=w, instances=i) for n, r, c, w, i in spec]


def pools_selftest(c):
    cfg16 = dict(chips=16, cores=64)
    pd = [("prefill0", "prefill", range(0, 4), 16, 1), ("prefill1", "prefill", range(4, 8), 16, 1),
          ("decode", "decode", range(8, 16), 32, 1)]
    coloc = [(f"replica{k}", "colocated", range(2 * k, 2 * k + 2), 8, 1) for k in range(8)]
    coloc1 = [("replicas", "colocated", range(16), 8, 8)]
    dec3 = [("prefill", "prefill", range(0, 4), 16, 1), ("decode", "decode", range(4, 16), 16, 3)]
    for name, spec in {"8:8 P/D": pd, "8 x 2-chip": coloc, "8 x 2-chip as one pool": coloc1,
                       "4c prefill + 3 x 4c decode": dec3}.items():
        rows = _rows([(list(ch), w, i) for _, _, ch, w, i in spec])
        a = E.audit_engines(rows, cfg16, c, list(range(64)))
        lay = pd16_pools.audit(dict(cfg16, pools=_pools(spec)), rows, a, c)
        assert lay["chips"] == 16 and sum(p["cores"] for p in lay["pools"]) == 64, (name, lay)
        assert lay["kind"] == ("disaggregated" if spec in (pd, dec3) else "colocated"), (name, lay)
    rows = _rows([(list(ch), w, i) for _, _, ch, w, i in pd])
    a = E.audit_engines(rows, cfg16, c, list(range(64)))
    good = _pools(pd)

    def edit(i, **kw):
        out = copy.deepcopy(good)
        out[i].update(kw)
        return out
    bad = {
        "no pools": None, "empty pools": [], "pool not an object": ["decode"],
        "duplicate name": edit(1, name="prefill0"), "unknown role": edit(2, role="mixed"),
        "overlapping chips": edit(2, chips=[7] + list(range(9, 16))),
        "missing chip": edit(2, chips=list(range(8, 15)), world=28),
        "chips as str": edit(0, chips=["0", "1", "2", "3"]), "chip 16": edit(2, chips=list(range(9, 17))),
        "cores not filled": edit(2, world=16),
        "wrong world": edit(2, world=16, instances=2),
        "instances 0": edit(2, instances=0),
        "prefill only": [dict(p, role="prefill") for p in good],
        "decode only": [dict(p, role="decode") for p in good],
        "pool chips swapped": [dict(good[0], chips=[8, 9, 10, 11]), dict(good[1]),
                               dict(good[2], chips=[0, 1, 2, 3, 12, 13, 14, 15])],
    }
    for name, pools in bad.items():
        cfg = dict(cfg16) if pools is None else dict(cfg16, pools=pools)
        expect_fail(lambda: pd16_pools.audit(cfg, rows, a, c), f"pools: {name}")
    # a decode pool whose ranks are 2 groups of 16 cannot pass as one group of 32, nor a group under the weight floor
    rows2 = _rows([(list(range(0, 4)), 16, 1), (list(range(4, 8)), 16, 1), (list(range(8, 12)), 16, 1),
                   (list(range(12, 16)), 16, 1)])
    a2 = E.audit_engines(rows2, cfg16, c, list(range(64)))
    expect_fail(lambda: pd16_pools.audit(dict(cfg16, pools=good), rows2, a2, c), "pools: world 32 declared, 16 run")
    light = [dict(r, weight_bytes=2 * 10**9) if int(r["visible_cores"]) >= 32 else r for r in rows]
    expect_fail(lambda: pd16_pools.audit(dict(cfg16, pools=good), light, a, c), "pools: decode pool under the floor")
    print(f"pd16 selftest: pool audit OK (4 layouts accepted, {len(bad) + 2} broken ones rejected)")


def mtp_rule_selftest(c, task):
    d = Path(tempfile.mkdtemp(prefix="pd16-mtp-"))
    rows = _rows([(list(range(16)), 8, 8)])
    (d / "constructor_audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = E.audit_engines(rows, dict(chips=16, cores=64), c, list(range(64)))
    (d / "chip_audit.json").write_text(json.dumps(a))
    base = dict(chips=16, cores=64, pools=_pools([("replicas", "colocated", range(16), 8, 8)]))
    for k, al, ok in ((0, None, True), (2, 2.06, True), (1, 1.65, False), (3, 2.32, False), (6, 2.66, False)):
        cfg = dict(base, mtp_draft_tokens=k, **({} if al is None else dict(mtp_al=al)))
        (d / "config.json").write_text(json.dumps(cfg))
        if ok:
            assert P.admit_deployment(c, d)[2]["kind"] == "colocated"
        else:
            expect_fail(lambda: P.admit_deployment(c, d), f"MTP k={k}", "not one this task allows")
    expect_fail(lambda: P.whole_node(c, list(range(32))), "a check on 32 cores", "--gpus 64")
    assert P.whole_node(c, list(range(64))) == list(range(64))
    print("pd16 selftest: MTP draft lengths {0, 2} and the whole-node rule OK")


def score_selftest(c):
    o = c["pd16"]["objectives"]
    run = dict(valid=True, mtp_al_ok=True, tput_per_chip=26000.0, median_intvty=36.0, p90_intvty=31.0)
    s = P.score(run, c)
    assert s[o["throughput"]] == 26000.0 and s[o["interactivity"]] == 36.0 and s["meets_m1"] == 1.0, s
    for name, r in {"tput below M1": dict(run, tput_per_chip=25000.0), "p50 below": dict(run, median_intvty=34.9),
                    "p90 below": dict(run, p90_intvty=29.0)}.items():
        s = P.score(r, c)
        assert s["meets_m1"] == 0.0 and s[o["throughput"]] == r["tput_per_chip"], (name, s)
    for name, r in {"invalid run": dict(run, valid=False), "MTP AL off": dict(run, mtp_al_ok=False),
                    "no MTP verdict": {k: v for k, v in run.items() if k != "mtp_al_ok"}}.items():
        s = P.score(r, c)
        assert s[o["throughput"]] == 0.0 and s[o["interactivity"]] == 0.0 and s["meets_m1"] == 0.0, (name, s)
    hello, result = P.result_stream(c, "measure", dict(run, **P.score(run, c)))
    assert hello["protocol"] == 2 and {o["throughput"], o["interactivity"]} <= set(hello["metrics"]), hello
    assert hello["metrics"][o["interactivity"]] == dict(direction="max", unit="tok/s/user"), hello
    assert result["values"][o["throughput"]] == 26000.0 and result["values"]["p90_intvty"] == 31.0, result
    assert set(result["values"]) == set(hello["metrics"]), result
    assert P.result_stream(c, "check", {})[1] == dict(kind="result", values={})
    print("pd16 selftest: scoring of both objectives and the record stream OK")


# ---------------------------------------------------------------------------------------------- mock end to end
def mock_launcher(model_dir, layout, bug=""):
    def make(contract, port, dest):
        os.environ["PD16_MOCK_LAYOUT"] = layout       # inherited by the launched mock (launch() copies os.environ)
        return [sys.executable, str(HERE / "pd16_mock.py"), "--profile", contract["service"]["profile"],
                "--host", "127.0.0.1", "--port", str(port), "--log-dir", str(dest), "--tokenizer", str(model_dir),
                "--concurrency", str(contract["measurement"]["concurrency"]), "--bug", bug]
    return make


def mock_selftest(contract, refs, model_dir):
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("pd16 selftest: mock end-to-end SKIPPED (no transformers in this Python)")
        return
    if not (model_dir / "tokenizer.json").is_file():
        print(f"pd16 selftest: mock end-to-end SKIPPED (no tokenizer at {model_dir})")
        return
    import checks_agentx as C
    import checks_common
    tok = checks_common.Tok(str(model_dir))
    # a mock deployment uses well under 1 GB of host memory: a small budget for the gate and the watch, so the static
    # stage does not depend on the host's free memory and the budget path is exercised
    contract = copy.deepcopy(contract)
    contract["pd16"]["host_private_bytes"] = 8 * 10**9
    work = Path(tempfile.mkdtemp(prefix="pd16-mock-"))
    whole = list(range(64))

    def groups_fn(names):
        def run(base, d, refs_, cfg):
            x = C.Ctx(base, tok, refs_, cfg, contract, d)
            table = S.mock_groups(x, contract["probes"])
            return {g: table[g]() for g in names}
        return run
    every = list(S.mock_groups(None))
    for layout in ("pd", "coloc"):
        t0 = time.monotonic()
        out = P.check_stage(contract, work / f"check-{layout}", mock_launcher(model_dir, layout), hardware=False,
                            alloc=whole, groups=groups_fn(every))
        lay = out["pools"]
        assert out["passed"] and lay["chips"] == 16 and set(every) <= set(out), out.keys()
        assert lay["kind"] == ("disaggregated" if layout == "pd" else "colocated"), lay
        assert out["chip_audit"]["devices"] == list(range(16)) and out["host_memory"]["deployment"]["private"] > 0
        print(f"pd16 selftest: mock check on the {layout} layout passes every probe group in "
              f"{time.monotonic() - t0:.0f} s ({lay['summary']})")
    for bug, needle in {"pools-overlap": "also in pool", "pools-short": "cover chips", "pools-world": "world",
                        "pools-role": "both prefill and decode", "idle-chips": "constructed engine ranks",
                        "mtp3": "not one this task allows", "cross-talk": "conversation"}.items():
        names = ["isolation"] if bug == "cross-talk" else []
        msg = expect_fail(lambda: P.check_stage(contract, work / f"bug-{bug}", mock_launcher(model_dir, "pd", bug),
                                                hardware=False, alloc=whole, groups=groups_fn(names)),
                          f"mock deployment bug {bug}", needle)
        print(f"pd16 selftest: mock bug {bug!r} fails: {msg[:150]}")
    expect_fail(lambda: P.check_stage(contract, work / "check-32", mock_launcher(model_dir, "pd"), hardware=False,
                                      alloc=list(range(32)), groups=groups_fn([])), "a check on half the node", "--gpus 64")
    for budget, needle in ((10**6, "above the"), (10**16, "refusing to launch")):     # the watch, then the gate
        b_ = copy.deepcopy(contract)
        b_["pd16"]["host_private_bytes"] = budget
        msg = expect_fail(lambda: P.check_stage(b_, work / f"budget-{budget}", mock_launcher(model_dir, "pd"),
                                                hardware=False, alloc=whole, groups=groups_fn([])),
                          f"host-memory budget {budget}", needle)
        print(f"pd16 selftest: host-memory budget {budget / 1e9:g} GB fails: {msg[:120]}")
    # the measure: one stand-in harness client at C144 against the P/D mock, a few seconds of load
    c = copy.deepcopy(contract)

    def argv(base, mm, model, tokenizer, out_dir):
        real = agentx_bench.command(base, mm, model, tokenizer, out_dir)
        return [sys.executable, str(E.EVAL / "mock_agentx.py")] + real[1:] + ["--mock-seconds", "4"]
    harness = dict(argv=argv, corpus_check=lambda mm: dict(mock=True))
    t0 = time.monotonic()
    res = P.measure_stage(c, work / "measure", launcher=mock_launcher(model_dir, "pd"), hardware=False,
                          harness=harness, alloc=whole)
    o = c["pd16"]["objectives"]
    assert res["valid"] and res["scored"] and res["chips_used"] == 16 and res["concurrency"] == 144, res
    assert res[o["throughput"]] == res["tput_per_chip"] > 0 and res[o["interactivity"]] == res["median_intvty"] > 0
    assert abs(res["tput_per_chip"] - res["total_tput_tps"] / 16) < 1e-6, res
    assert res["pools"]["kind"] == "disaggregated" and res["meets_m1"] in (0.0, 1.0) and res["peak_private_gb"] > 0
    client = json.loads((work / "measure" / "measure" / "client_launch.json").read_text())["command"]
    assert client[client.index("--concurrency") + 1] == "144" and client[client.index("--random-seed") + 1] == "42"
    assert client[client.index("--benchmark-duration") + 1] == "3600", client
    hello, result = P.result_stream(c, "measure", res)
    assert result["values"][o["throughput"]] > 0 and result["values"][o["interactivity"]] > 0, result
    print(f"pd16 selftest: mock measure OK in {time.monotonic() - t0:.0f} s: {o['throughput']} = "
          f"{res[o['throughput']]:.1f}, {o['interactivity']} = {res[o['interactivity']]:.1f} "
          f"({res['request_count']} requests at C{res['concurrency']}); evidence in {work}")
