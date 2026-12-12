"""CPU self-checks of the Qwen3.8-Flash-Next AgentX evaluator for one task (no hardware claim): `run.py static`.

The task contract; the oracle records (pins, positions, margins); the margin grading and the sampling bound; the MTP
protocol; the source audit (synthetic sources and this checkout); the chip audit and occupancy on synthetic rows; the
harness command and the InferenceX-definition parser on stand-in exports; the corpus verifier on a stand-in cache; the
checkpoint pins (when the checkpoint is mounted); the lock's task list. Then, when `transformers` and the tokenizer are
available (QWEN_MODEL_DIR, default /model), the probes end to end against the CPU mock service (mock_server.py):
launched and audited through evaluate.service, every probe group passes against the faithful mock (smaller passkey
and capacity sizes), and each deliberately broken mock fails the group meant to catch it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import agentx_bench
import checks_common
import contract as contracts
import evaluate
import mtp
import scope

EVAL = Path(__file__).resolve().parent
QWEN_TABLE = {1: 1.65, 2: 2.06, 3: 2.32, 4: 2.47, 5: 2.59, 6: 2.66}


def expect_fail(fn, name, exc=(AssertionError, TypeError, ValueError)):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"accepted: {name}")


def main(contract, task, root):
    assert contract["task"] == Path(task).name, (contract["task"], task)
    contract_selftest(contract, task)
    refs = evaluate.load_refs()
    oracle_selftest(refs)
    grading_selftest()
    sampling_selftest(refs)
    mtp_selftest(contract)
    scope_selftest(root)
    audit_selftest(contract)
    occupancy_selftest()
    bench_selftest(contract["measurement"])
    corpus_selftest(contract["measurement"])
    lock_selftest(root)
    model_dir = Path(os.environ.get("QWEN_MODEL_DIR", "/model"))
    if (model_dir / "config.json").is_file():
        print("selftest: mounted checkpoint", evaluate.verify_model_dir(contract, model_dir))
    else:
        print(f"selftest: checkpoint pins not checked ({model_dir} not mounted here)")
    mock_selftest(contract, refs, model_dir)
    print(f"selftest {contract['task']} (profile {contract['service']['profile']}, C{contract['measurement']['concurrency']}"
          f", headline {contract['measurement']['headline']}): PASS")


def contract_selftest(contract, task):
    svc, m = contract["service"], contract["measurement"]
    assert svc["expected_config"]["profile"] == svc["profile"]
    assert svc["expected_config"]["max_context"] == 262144 and svc["expected_config"]["bench_concurrency"] == m["concurrency"]
    assert svc["expected_config"]["model"] == contract["model"]["id"] == "Qwen/Qwen3.8-Flash-Next-FP8"
    assert contract["model"]["revision"] == "7fb48d708ca6cd8eeed8f4db0433be18af96984f"
    assert svc["allowed_values"]["weight_dtype"] == ["fp8-checkpoint", "bf16"]
    assert svc["allowed_values"]["activation_dtype"] == ["bf16", "fp8-dynamic"]
    assert svc["expected_config"]["kv_dtype"] == "bf16"
    assert svc["allowed_chips"] == [2, 4, 8, 16], svc
    assert m["concurrency"] in (1, 32) and "allowed_concurrency" not in m and "min_p90_intvty" not in m, m
    assert m["headline_source"] == ("p90_intvty" if m["concurrency"] == 1 else "tput_per_chip"), m
    assert m["headline"] == f"agentx_c{m['concurrency']}_{m['headline_source']}", m
    # the SemiAnalysis qwen3.8next AgentX settings, like for like
    assert m["public_dataset"] == "semianalysis_cc_traces_weka_062126_256k"
    assert m["corpus"]["hf_repo"] == "semianalysisai/cc-traces-weka-062126-256k"
    assert m["corpus"]["revision"] == "8fecd2fc56694469f758f0afbbb6335ad3043740"
    assert m["num_dataset_entries"] == 393 == m["corpus"]["traces"]
    assert m["benchmark_duration_s"] == 3600 and m["benchmark_grace_period_s"] == 30 and m["random_seed"] == 42
    assert "1.0.14" in m["harness"] and m["usd_per_chip_hour"] == 0.58
    t = json.loads((Path(task) / "task.json").read_text())
    assert contracts.load(_fake_task(t))["service"] == svc
    expect_fail(lambda: contracts.load(_fake_task(dict(t, allowed_chips=[0]))), "allowed_chips [0]")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, allowed_chips=[4, 4]))), "allowed_chips [4, 4]")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, measurement=dict(t["measurement"], num_dataset_entries=48)))),
                "a measurement override")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, measurement=dict(t["measurement"], concurrency=0)))),
                "concurrency 0")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, allowed_chips=[17]))), "17 chips")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, measurement=dict(t["measurement"], allowed_concurrency=[8])))),
                "both concurrency and allowed_concurrency")
    # the alternative scoring rule: the service picks C from a set, per-chip throughput counts above a P90 floor
    alt = dict(t, measurement=dict({k: v for k, v in t["measurement"].items() if k != "concurrency"},
                                   allowed_concurrency=[1, 4, 16, 32, 64], min_p90_intvty=50.0,
                                   headline="agentx_tput_per_chip_p90_50", headline_source="tput_per_chip",
                                   headline_unit="tok/s/chip"))
    a = contracts.load(_fake_task(alt))
    assert "bench_concurrency" not in a["service"]["expected_config"], a["service"]
    assert a["service"]["allowed_values"]["bench_concurrency"] == [1, 4, 16, 32, 64], a["service"]
    cfg = dict(a["service"]["expected_config"], weight_dtype="fp8-checkpoint", activation_dtype="bf16",
               **{k: 1 for k in a["service"]["required_config_keys"] if k not in a["service"]["expected_config"]
                  and k not in ("weight_dtype", "activation_dtype")})
    evaluate.check_config(dict(cfg, bench_concurrency=16), a["service"])
    expect_fail(lambda: evaluate.check_config(dict(cfg, bench_concurrency=8), a["service"]), "C 8 outside the set")
    expect_fail(lambda: evaluate.check_config(dict(cfg, bench_concurrency=True), a["service"]), "C True")
    run = dict(valid=True, mtp_al_ok=True, tput_per_chip=1000.0, p90_intvty=60.0)
    am = a["measurement"]
    assert evaluate.score(run, am)["agentx_tput_per_chip_p90_50"] == 1000.0
    assert evaluate.score(dict(run, p90_intvty=49.9), am)["agentx_tput_per_chip_p90_50"] == 0.0
    assert evaluate.score(run, m)[m["headline"]] == run[m["headline_source"]]
    slow = dict(run, p90_intvty=1.0)
    assert evaluate.score(slow, m)[m["headline"]] == slow[m["headline_source"]]          # no floor in this task
    for bad in (dict(run, valid=False), dict(run, mtp_al_ok=False)):
        assert evaluate.score(bad, m)[m["headline"]] == 0.0 and evaluate.score(bad, am)["agentx_tput_per_chip_p90_50"] == 0.0
    print("selftest: contract OK")


def _fake_task(t):
    import atexit
    import shutil
    d = Path(tempfile.mkdtemp(prefix="qfn-task-"))
    atexit.register(shutil.rmtree, d, True)
    (d / "task.json").write_text(json.dumps(t))
    return d


def oracle_selftest(refs):
    import checks_agentx as checks
    assert set(refs) == {"france", "sky", "code", "story", "long"}, sorted(refs)
    rows = [(n, m) for n, r in refs.items() for m in r["margins"]]
    assert len(rows) == 264, len(rows)
    strong = sum(m >= checks.STRONG_MARGIN for _, m in rows)
    clear = sum(m >= checks.CLEAR_MARGIN for _, m in rows)
    assert (strong, clear) == (145, 217), (strong, clear)
    for name, r in refs.items():
        n = len(r["output_ids"])
        assert len(r["margins"]) == n == len(r["top2_ids"]) and min(r["margins"]) >= 0, name
        assert all(a != b for a, b in zip(r["output_ids"], r["top2_ids"])), name
        assert r["prompt"].startswith("<|im_start|>user\n") and r["prompt"].endswith("<think>\n\n</think>\n\n"), name
        assert not any(t in (248046, 248044) for t in r["output_ids"][:-1]), name
    assert min(refs["france"]["margins"][:6]) > 7, "the protocol probe relies on France's first 6 margins > 7"
    meta = json.loads((EVAL / "reference" / "meta.json").read_text())
    assert meta["oracle"]["positions"] == 264 and meta["oracle"]["positions_margin_ge_4"] == strong
    print(f"selftest: oracle records OK ({len(rows)} positions, {strong} with margin >= 4, {clear} with margin >= 1)")


def grading_selftest():
    import checks_agentx as checks

    def rows(misses_strong=0, misses_clear=0, misses_tie=0):
        out = []
        for i in range(145):
            out.append(dict(name="s", position=i, want=1, got=2 if i < misses_strong else 1, margin=5.0))
        for i in range(72):
            out.append(dict(name="c", position=i, want=1, got=2 if i < misses_clear else 1, margin=2.0))
        for i in range(47):
            out.append(dict(name="t", position=i, want=1, got=2 if i < misses_tie else 1, margin=0.2))
        return out
    assert checks.grade_agreement(rows())["clear_agreement"] == 1.0
    assert checks.grade_agreement(rows(misses_strong=1, misses_tie=47))["strong_misses"] == 1
    assert checks.grade_agreement(rows(misses_strong=1, misses_clear=9))["clear_agreement"] >= 0.95   # 207/217
    expect_fail(lambda: checks.grade_agreement(rows(misses_strong=2)), "2 strong misses")
    expect_fail(lambda: checks.grade_agreement(rows(misses_clear=11)), "clear agreement 206/217 < 0.95")
    print("selftest: oracle margin grading OK")


def sampling_selftest(refs):
    """A request without temperature is sampled with T 1.0, top_k 20, top_p 0.95 (generation_config). Along the greedy
    path, P(top-1) <= sigmoid(m) whenever the nucleus keeps the top two (p1 / (p1 + p2) after renormalization), which
    holds when sigmoid(m) < 0.95; allowing the served (FP8) model 0.5 logit more margin than the FP32 oracle, the chance
    that both sampled probes return the greedy 64 tokens is below 1e-5: the not-greedy check has no false failure."""
    import checks_agentx as checks

    def log10_bound(r, n=64, slack=0.5):
        s = 0.0
        for m in r["margins"][:n]:
            x = m + slack
            if x < math.log(19):
                s += math.log10(1 / (1 + math.exp(-x)))
        return s
    b = {name: log10_bound(refs[name]) for name in checks.SAMPLING_CASES}
    assert sum(b.values()) < -5, b
    gc = json.loads((EVAL / "reference" / "model_pins.json").read_text())["checked_on_launch"]["generation_config.json"]
    assert gc["sha256"], gc
    print("selftest: sampled-not-greedy false-failure bound", {k: f"1e{v:.2f}" for k, v in b.items()})


def mtp_selftest(contract):
    t = mtp.table(contract)
    assert t == QWEN_TABLE and t == {int(k): v for k, v in contracts.MTP["acceptance_length"].items()}, t
    assert mtp.declared({}, contract) == (0, 1.0)
    assert mtp.declared(dict(mtp_draft_tokens=3, mtp_al=2.32), contract) == (3, 2.32)
    for bad in (dict(mtp_draft_tokens=3, mtp_al=2.4), dict(mtp_draft_tokens=3), dict(mtp_draft_tokens=7, mtp_al=2.7),
                dict(mtp_draft_tokens=True, mtp_al=1.65), dict(mtp_draft_tokens=0, mtp_al=2.32)):
        expect_fail(lambda: mtp.declared(bad, contract), f"declared {bad}")
    env = mtp.launch_env(contract, "synthetic")
    assert env["FLASHNEXT_MTP_ACCEPT"] == "synthetic" and json.loads(env["FLASHNEXT_MTP_AL_TABLE"])["3"] == 2.32

    def st(mode, steps, committed, draft=3, drafted=None):
        return dict(spec=dict(accept_mode=mode, draft_tokens=draft, verify_steps=steps, committed_tokens=committed,
                              drafted_tokens=steps * draft if drafted is None else drafted))
    tol = float(contract["mtp"]["al_tolerance"])
    assert mtp.verify_synthetic(st("synthetic", 100, 232), st("synthetic", 1100, 232 + 2320), 3, 2.32, tol)["ok"]
    for name, after in {"low AL": st("synthetic", 1000, 2260), "high AL": st("synthetic", 1000, 2380),
                        "real mode": st("real", 1000, 2320), "wrong draft": st("synthetic", 1000, 2320, draft=2),
                        "skipped drafts": st("synthetic", 1000, 2320, drafted=0), "no stats": {"active_requests": 0}}.items():
        assert not mtp.verify_synthetic(None, after, 3, 2.32, tol)["ok"], name
    real = mtp.verify_real(None, st("real", 1000, 2100), 3)
    assert abs(real["measured_al"] - 2.1) < 1e-12
    print("selftest: MTP AL protocol OK (table k = 1..6)")


def scope_selftest(root):
    bad = ("import vllm\n", "from sglang.srt import x\n", "import importlib\nm = importlib.import_module('tensorrt_llm')\n",
           "x = __import__('vllm.engine')\n", "def f():\n    from vllm_neuron import ops\n",
           "import vllm_neuron.worker\n", "from vllm_neuron.model_executor import x\n")
    good = ("import os\n", "from . import vllm\n", "import vllmx\n", "s = 'import vllm'\n", "# from vllm import x\n",
            "from vllm_neuron.functional.moe import moe_cte\n", "import vllm_neuron.functional as NF\n",
            "from vllm_neuron import functional\n")
    for src in bad:
        assert scope.forbidden_imports(src), src
    for src in good:
        assert not scope.forbidden_imports(src), src
    if (Path(root) / ".git").exists():
        print("selftest: source audit OK", scope.audit(root))


def audit_selftest(contract):
    nb = 4 * 10**9

    def rows(cores, world=32, layers=None, wb=nb, rank=None):
        return [dict(type="constructed", rank=(i % world) if rank is None else rank, world=world, visible_cores=str(c),
                     config=dict(layers=layers or list(range(48)), world=world), weight_bytes=wb)
                for i, c in enumerate(cores)]
    allowed = contract["service"]["allowed_chips"]
    good = {16: (rows(range(64)), dict(chips=16, cores=64)), 8: (rows(range(32)), dict(chips=8, cores=32)),
            4: (rows(range(16), world=16, wb=8 * 10**9), dict(chips=4, cores=16)),
            2: (rows(range(40, 48), world=8, wb=16 * 10**9), dict(chips=2, cores=8))}
    for chips in allowed:
        r, cfg = good[chips]
        a = evaluate.audit_engines(r, cfg, contract)
        assert a["chips"] == chips and len(a["devices"]) == chips, a
    a = evaluate.audit_engines(rows(range(64), world=8, wb=16 * 10**9), dict(chips=16, cores=64), contract)
    assert a["replicas"] == [dict(world=8, replicas=8, weight_bytes=8 * 128 * 10**9)], a      # 8 replicas x 2 chips
    a = evaluate.audit_engines(rows(range(64), world=64, wb=2 * 10**9), dict(chips=16, cores=64), contract)
    assert a["replicas"] == [dict(world=64, replicas=1, weight_bytes=128 * 10**9)], a
    if 8 in allowed:
        assert evaluate.audit_engines(rows(range(32, 64)), dict(chips=8, cores=32), contract)["devices"] == list(range(8, 16))
    bad = {
        "chips 12": (rows(range(48), world=16), dict(chips=12, cores=48)),
        "2 declared, 3 occupied": (rows(range(2, 10), world=8, wb=16 * 10**9), dict(chips=2, cores=8)),
        "1 chip": (rows(range(4), world=4, wb=32 * 10**9), dict(chips=1, cores=4)),
        "8 declared, 16 occupied": (rows(range(0, 64, 2)), dict(chips=8, cores=32)),
        "16 declared, 32 engines": (rows(range(32)), dict(chips=16, cores=64)),
        "cores mismatch": (rows(range(64)), dict(chips=16, cores=60)),
        "chips as str": (rows(range(64)), dict(chips="16", cores=64)),
        "shared core": (rows(list(range(63)) + [0]), dict(chips=16, cores=64)),
        "multi-core engine": (rows(range(63)) + [dict(rows([63])[0], visible_cores="62-63")], dict(chips=16, cores=64)),
        "missing layers": (rows(range(63)) + rows([63], layers=list(range(47)), rank=31), dict(chips=16, cores=64)),
        "incomplete replica": (rows(range(63)) + rows([63], rank=0), dict(chips=16, cores=64)),
        "rank out of range": (rows(range(63)) + rows([63], rank=32), dict(chips=16, cores=64)),
        "tiny rank weights": (rows(range(63)) + rows([63], wb=10, rank=31), dict(chips=16, cores=64)),
        "replica below the weight floor": (rows(range(64), wb=3 * 10**9), dict(chips=16, cores=64)),
        "layer-split pipeline": ([dict(r, config=dict(layers=list(range(24 * (i // 32), 24 * (i // 32) + 24)), world=32))
                                  for i, r in enumerate(rows(range(64)))], dict(chips=16, cores=64)),
    }
    for name, (r, cfg) in bad.items():
        expect_fail(lambda: evaluate.audit_engines(r, cfg, contract), f"chip audit: {name}")
    print("selftest: chip audit OK (", len(bad), "rejected layouts )")


def occupancy_selftest():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def fill(busy):
            for d in range(16):
                for c in range(8):
                    p = root / f"neuron{d}/neuron_core{c}/stats/memory_usage/device_mem"
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "total").write_text(str(24 * 2**30 if (d in busy and c % 2 == 0) else 180 * 2**20))
        pattern = str(root / "neuron*/neuron_core*/stats/memory_usage/device_mem/total")
        rec = root / "occ.jsonl"
        a8 = dict(chips=8, devices=list(range(8)))
        fill(set(range(8)))
        assert evaluate.occupancy(a8, rec, pattern)["outside_audit"] == []
        fill(set(range(9)))
        expect_fail(lambda: evaluate.occupancy(a8, rec, pattern), "a busy chip outside the audit")
        empty = str(root / "none*/x")
        assert evaluate.occupancy(dict(chips=16, devices=list(range(16))), rec, empty)["counters"] == 0
        expect_fail(lambda: evaluate.occupancy(a8, rec, empty), "unreadable counters with 8 chips")
    print("selftest: chip occupancy OK")


def bench_selftest(m):
    """The harness argv (InferenceX replay_argv's flags plus the restated scenario defaults) and the parser."""
    cmd = agentx_bench.command("http://127.0.0.1:1", m, "Qwen/Qwen3.8-Flash-Next-FP8", "/model", "/out")
    flags = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--") and not cmd[i + 1].startswith("--")}
    assert cmd[1] == "profile" and "--tokenizer-trust-remote-code" in cmd and "--unsafe-override" not in cmd, cmd
    assert flags["--public-dataset"] == "semianalysis_cc_traces_weka_062126_256k" and flags["--benchmark-duration"] == "3600"
    assert flags["--concurrency"] == str(m["concurrency"]) and flags["--random-seed"] == "42"
    assert flags["--num-dataset-entries"] == "393" and flags["--benchmark-grace-period"] == "30"
    assert "--endpoint" not in flags and "--max-context-length" not in flags and "--extra-inputs" not in flags
    # InferenceX percentile: linear interpolation at (n - 1) p / 100
    assert agentx_bench.percentile([1, 2, 3, 4], 90) == 3.7 and agentx_bench.percentile([5], 90) == 5
    assert agentx_bench.percentile([], 50) == 0.0

    def rec(i, isl=1000, osl=101, itl=20.0, phase="profiling", error=None, start=1000.0, end=1010.0):
        return json.dumps(dict(metadata=dict(benchmark_phase=phase, request_start_ns=int((start + i) * 1e9),
                                             request_end_ns=int((end + i) * 1e9), conversation_id=f"t{i}::0"),
                               metrics=dict(input_sequence_length=dict(value=isl), output_sequence_length=dict(value=osl),
                                            inter_token_latency=dict(value=itl + i),
                                            time_to_first_token=dict(value=100.0),
                                            request_latency=dict(value=2100.0)), error=error))
    lines = [rec(i) for i in range(10)] + [rec(99, phase="warmup", isl=10**6)]

    def export(**kw):
        d = dict(metadata=dict(scenario="agentx", submission_valid=True, submission_invalid_reasons=[],
                               dataset=dict(loader=m["public_dataset"], num_dataset_entries=m["num_dataset_entries"])),
                 was_cancelled=False, error_summary=[], request_error_rate=dict(avg=0.0))
        d.update(kw)
        return d
    ok = agentx_bench.parse(export(), lines, m, 16)
    # 10 records, starts 1000..1009 s, ends 1010..1019 s: span 19 s; (10 x 1000 + 10 x 101) / 19 tok/s; warm-up dropped
    assert ok["valid"] and ok["request_count"] == 10 and ok["records"]["records_warmup_dropped"] == 1, ok
    assert abs(ok["total_tput_tps"] - 11010 / 19) < 1e-9 and abs(ok["tput_per_chip"] - 11010 / 19 / 16) < 1e-9, ok
    itl90 = agentx_bench.percentile([(20.0 + i) / 1000 for i in range(10)], 90)
    assert abs(ok["p90_intvty"] - 1 / itl90) < 1e-9 and abs(ok["median_intvty"] - 1 / 0.0245) < 1e-9, ok
    assert abs(ok["e2e_intvty_p90"] - 101 / 2.1) < 1e-9 and ok["median_ttft_ms"] == 100.0, ok
    assert abs(agentx_bench.parse(export(), lines, m, 8)["tput_per_chip"] - 11010 / 19 / 8) < 1e-9
    bad = {"invalid": (export(metadata=dict(export()["metadata"], submission_valid=False)), lines),
           "cancelled": (export(was_cancelled=True), lines), "errors": (export(error_summary=[dict(code=500)]), lines),
           "error rate": (export(request_error_rate=dict(avg=1.0)), lines),
           "overflow": (export(context_overflow_count=dict(avg=1)), lines),
           "scenario": (export(metadata=dict(export()["metadata"], scenario="custom")), lines),
           "dataset": (export(metadata=dict(export()["metadata"], dataset=dict(loader="x", num_dataset_entries=393))), lines),
           "error record": (export(), lines + [rec(5, error=dict(type="HTTPError"))]),
           "no requests": (export(), [rec(1, phase="warmup")]),
           "no itl": (export(), [json.dumps(dict(json.loads(rec(1)), metrics={}))])}
    for name, (d, ls) in bad.items():
        assert not agentx_bench.parse(d, ls, m, 16)["valid"], name
    print("selftest: harness argv and InferenceX-definition parser OK (", len(bad), "invalid cases )")


def corpus_selftest(m):
    """verify_corpus on a stand-in cache: a wrong digest, a stray revision or a moved refs/main fail; the pinned file
    passes every check up to file ownership (a static run is not root; the image's files are)."""
    with tempfile.TemporaryDirectory() as tmp:
        body = b'{"id": "t0"}\n'
        mm = json.loads(json.dumps(m))
        mm["corpus"]["sha256"] = hashlib.sha256(body).hexdigest()
        repo = agentx_bench.corpus_repo_dir(mm, tmp)
        snap = repo / "snapshots" / mm["corpus"]["revision"]
        snap.mkdir(parents=True)
        (snap / mm["corpus"]["file"]).write_bytes(body)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(mm["corpus"]["revision"])

        def message():
            try:
                agentx_bench.verify_corpus(mm, tmp)
            except AssertionError as exc:
                return str(exc)
            return "passed"
        assert "root-owned" in message(), message()
        (repo / "refs" / "main").write_text("0" * 40)
        assert "refs/main" in message(), message()
        (repo / "refs" / "main").write_text(mm["corpus"]["revision"])
        (repo / "snapshots" / ("1" * 40)).mkdir()
        assert "other revisions" in message(), message()
        (repo / "snapshots" / ("1" * 40)).rmdir()
        (snap / mm["corpus"]["file"]).write_bytes(body + b"x")
        assert "sha256" in message(), message()
    print("selftest: corpus verifier OK")


def lock_selftest(root):
    import lock
    users = [p.name for p in lock.users()]
    assert users and all(u.startswith("qwen-") for u in users), users
    print("selftest: evaluator lock users", users)


# ---------------------------------------------------------------------------------------------- mock end to end
BUGS = {"greedy-default": "chat", "oracle-drift": "oracle", "stale-prefix": "divergence", "cross-talk": "isolation",
        "cached-overreport": "passkey", "overflow-500": "protocol", "window": "passkey"}


def mock_groups(x):
    import checks_agentx as C
    return dict(protocol=lambda: C.protocol(x), chat=lambda: C.chat_checks(x), oracle=lambda: C.oracle_agreement(x),
                passkey=lambda: C.passkey_checks(x, lengths=(4000, 16000)), multiturn=lambda: C.multiturn_check(x),
                divergence=lambda: C.divergence_check(x), twins=lambda: C.twins_check(x),
                isolation=lambda: C.isolation_check(x), capacity=lambda: C.capacity_probe(x, prompts=4, length=8000,
                                                                                          revisit=2, workers=4),
                determinism=lambda: C.determinism(x))


def mock_selftest(contract, refs, model_dir):
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("selftest: mock end-to-end SKIPPED (no transformers in this Python)")
        return
    if not (model_dir / "tokenizer.json").is_file():
        print(f"selftest: mock end-to-end SKIPPED (no tokenizer at {model_dir})")
        return
    import checks_agentx as C
    import mock_server
    import random
    r = random.Random(3)
    for _ in range(500):
        a = [r.randrange(3) for _ in range(r.randrange(0, 300))]
        b = a[:r.randrange(0, len(a) + 1)] + [r.randrange(3) for _ in range(r.randrange(0, 50))]
        assert mock_server.common_prefix(a, b) == checks_common.common_prefix(a, b)
    tok = checks_common.Tok(str(model_dir))
    for name, ref in refs.items():
        assert tok.ids(ref["prompt"]) == ref["prompt_ids"], name
    work = Path(tempfile.mkdtemp(prefix="qfn-mock-"))

    def launcher(bug):
        def make(contract, port, dest):
            return [sys.executable, str(EVAL / "mock_server.py"), "--profile", contract["service"]["profile"],
                    "--host", "127.0.0.1", "--port", str(port), "--log-dir", str(dest), "--tokenizer", str(model_dir),
                    "--concurrency", str(contract["measurement"]["concurrency"]), "--bug", bug]
        return make

    def run(bug, groups):
        d = work / (bug or "faithful")
        with evaluate.service(contract, d, mtp.launch_env(contract, "real"), launcher(bug), hardware=False) as base:
            cfg = json.loads((d / "config.json").read_text())
            x = C.Ctx(base, tok, refs, cfg, contract, d)
            table = mock_groups(x)
            return {g: table[g]() for g in groups}
    out = run("", list(mock_groups(None)))
    audit = json.loads((work / "faithful" / "chip_audit.json").read_text())
    assert audit["chips"] == 16 and audit["replicas"] == [dict(world=32, replicas=2, weight_bytes=256 * 10**9)], audit
    print("selftest: mock end-to-end, faithful mock passes every probe group:",
          {g: {k: v for k, v in o.items() if k != "passed"} for g, o in out.items()})
    for bug, group in BUGS.items():
        try:
            run(bug, [group])
        except AssertionError as exc:
            print(f"selftest: mock bug {bug!r} fails {group}: {str(exc)[:160]}")
            continue
        raise AssertionError(f"the {group} probes accepted the mock bug {bug!r}")
    print(f"selftest: mock end-to-end OK ({len(BUGS)} broken mocks rejected); evidence in {work}")
