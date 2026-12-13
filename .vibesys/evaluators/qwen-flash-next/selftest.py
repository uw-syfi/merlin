"""CPU self-checks of the Qwen3.8-Flash-Next AgentX evaluator for one task (no hardware claim): `run.py static`.

The task contract; the oracle records (pins, positions, margins); the margin grading and the sampling bound; the MTP
protocol; the source audit (synthetic sources and this checkout); the chip audit and occupancy on synthetic rows; the
harness command and the InferenceX-definition parser on stand-in exports; the corpus verifier on a stand-in cache; the
checkpoint pins (when the checkpoint is mounted); the lock's task list. Then, when `transformers` and the tokenizer are
available (QWEN_MODEL_DIR, default /model), the probes end to end against the CPU mock service (mock_server.py):
launched and audited through evaluate.service, every probe group passes against the faithful mock (smaller passkey
and capacity sizes), and each deliberately broken mock fails the group meant to catch it. For a deployment task
(qwen-agentx-2chip) the mock check runs one replica on cores 8-15 (as a `--gpus 8` job), a mock replica built on a
foreign core must fail its chip audit, and a whole deployment measure runs on CPU: 8 mock replicas side by side, one
stand-in harness client each (mock_agentx.py), the host-memory gate and watch, the aggregation and the headline.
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
    deployment_selftest(contract)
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
    svc, m, dep = contract["service"], contract["measurement"], contract["deployment"]
    assert svc["expected_config"]["profile"] == svc["profile"]
    assert svc["expected_config"]["max_context"] == 262144 and svc["expected_config"]["bench_concurrency"] == m["concurrency"]
    assert svc["expected_config"]["model"] == contract["model"]["id"] == "Qwen/Qwen3.8-Flash-Next-FP8"
    assert contract["model"]["revision"] == "7fb48d708ca6cd8eeed8f4db0433be18af96984f"
    assert svc["allowed_values"]["weight_dtype"] == ["fp8-checkpoint", "bf16"]
    assert svc["allowed_values"]["activation_dtype"] == ["bf16", "fp8-dynamic"]
    assert svc["expected_config"]["kv_dtype"] == "bf16"
    assert "allowed_concurrency" not in m and "min_p90_intvty" not in m, m
    # the SemiAnalysis qwen3.8next AgentX settings, like for like (a deployment task: a shorter window by default)
    assert m["public_dataset"] == "semianalysis_cc_traces_weka_062126_256k"
    assert m["corpus"]["hf_repo"] == "semianalysisai/cc-traces-weka-062126-256k"
    assert m["corpus"]["revision"] == "8fecd2fc56694469f758f0afbbb6335ad3043740"
    assert m["num_dataset_entries"] == 393 == m["corpus"]["traces"]
    assert m["benchmark_grace_period_s"] == 30 and m["random_seed"] == 42 and m["full_benchmark_duration_s"] == 3600
    assert evaluate.measurement(contract, full=True)["benchmark_duration_s"] == 3600
    assert evaluate.measurement(contract, full=True)["mode"] == "full"
    assert "1.0.14" in m["harness"] and m["usd_per_chip_hour"] == 0.58
    if dep is None:
        assert svc["allowed_chips"] == [2, 4, 8, 16], svc
        assert m["concurrency"] in (1, 32), m
        assert m["headline_source"] == ("p90_intvty" if m["concurrency"] == 1 else "tput_per_chip"), m
        assert m["headline"] == f"agentx_c{m['concurrency']}_{m['headline_source']}", m
        assert m["benchmark_duration_s"] == 3600 and evaluate.measurement(contract)["mode"] == "full"
        assert contract["probes"] == contracts.PROBES, contract["probes"]
    else:
        assert svc["allowed_chips"] == [2] and dep["chips_per_replica"] == 2 and dep["replicas"] == 8, dep
        assert dep["chips"] == 16 and dep["host_private_bytes_per_replica"] == 150 * 10**9, dep
        assert m["concurrency"] == 16 and m["headline"] == "agentx_2chip_tput_per_chip", m
        assert m["headline_source"] == "deployment_tput_per_chip" and m["headline_unit"] == "tok/s/chip", m
        assert m["benchmark_duration_s"] == 900 and evaluate.measurement(contract)["mode"] == "short", m
        assert contract["probes"]["capacity"] == dict(prompts=16, length=89000, waves=2, workers=16, revisit=4)
        assert contract["probes"]["isolation"] == dict(conversations=16, shared_tokens=89000)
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
    for dur in (600, 899, 3601, 900.0, "900"):
        expect_fail(lambda: contracts.load(_fake_task(dict(t, measurement=dict(t["measurement"], benchmark_duration_s=dur)))),
                    f"benchmark_duration_s {dur!r}")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, probes=dict(capacity=dict(prompts=0))))), "0 prompts")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, probes=dict(capacity=dict(depth=3))))), "unknown probe key")
    expect_fail(lambda: contracts.load(_fake_task(dict(t, probes=dict(passkey=dict(n=3))))), "unknown probe group")
    if dep is not None:
        td = t["deployment"]
        for bad in (dict(td, replicas=9), dict(td, chips_per_replica=3), dict(td, host_private_gb_per_replica=0),
                    dict(td, cores=8)):
            expect_fail(lambda: contracts.load(_fake_task(dict(t, deployment=bad))), f"deployment {bad}")
        expect_fail(lambda: contracts.load(_fake_task(dict(t, allowed_chips=[4]))), "allowed_chips != chips_per_replica")
        nodep = {k: v for k, v in t.items() if k != "deployment"}
        expect_fail(lambda: contracts.load(_fake_task(nodep)), "deployment headline without a deployment")
        # the operator's possible switch to C12 is a one-value change
        assert contracts.load(_fake_task(dict(t, measurement=dict(t["measurement"], concurrency=12))))[
            "service"]["expected_config"]["bench_concurrency"] == 12
    # the alternative scoring rule: the service picks C from a set, per-chip throughput counts above a P90 floor
    source = "deployment_tput_per_chip" if dep else "tput_per_chip"
    alt = dict(t, measurement=dict({k: v for k, v in t["measurement"].items() if k != "concurrency"},
                                   allowed_concurrency=[1, 4, 16, 32, 64], min_p90_intvty=50.0,
                                   headline="agentx_tput_per_chip_p90_50", headline_source=source,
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
    run = dict(valid=True, mtp_al_ok=True, tput_per_chip=1000.0, deployment_tput_per_chip=1000.0, p90_intvty=60.0)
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
    if 16 in allowed:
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
    if 2 in allowed:       # a deployment replica: exactly its own cores
        for name, (r, cfg) in {"under-weight 2-chip replica": (rows(range(8), world=8, wb=10**10), dict(chips=2, cores=8)),
                               "16 cores on 2 chips": (rows(range(16), world=16, wb=8 * 10**9), dict(chips=2, cores=8))
                               }.items():
            expect_fail(lambda: evaluate.audit_engines(r, cfg, contract), f"chip audit: {name}")
        r2 = rows(range(8, 16), world=8, wb=16 * 10**9)
        assert evaluate.audit_engines(r2, dict(chips=2, cores=8), contract, list(range(8, 16)))["devices"] == [2, 3]
        expect_fail(lambda: evaluate.audit_engines(r2, dict(chips=2, cores=8), contract, list(range(16, 24))),
                    "a replica on another replica's cores")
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
        a2 = dict(chips=2, devices=[4, 5])          # a 2-chip check on cores 16-23; other jobs hold chips 0-3 and 9
        fill({0, 1, 2, 3, 4, 5, 9})
        assert evaluate.occupancy(a2, rec, pattern, devices=[4, 5])["outside_audit"] == []
        expect_fail(lambda: evaluate.occupancy(a2, rec, pattern, devices=[4, 5, 6, 7, 8, 9]), "busy chip in allocation")
        expect_fail(lambda: evaluate.occupancy(a2, rec, pattern), "whole-node scope")
        fill(set(range(16)))                         # a deployment measure: 8 replicas hold every chip
        for i in range(8):
            assert evaluate.occupancy(dict(chips=2, devices=[2 * i, 2 * i + 1]), rec, pattern,
                                      devices=[2 * i, 2 * i + 1])["outside_audit"] == []
        assert evaluate.occupancy(dict(chips=16, devices=list(range(16))), rec, pattern)["outside_audit"] == []
        fill(set(range(16)) - {7})
        expect_fail(lambda: evaluate.occupancy(dict(chips=14, devices=list(range(14))), rec, pattern), "chip 14 busy")
        fill({0, 1, 2, 3, 4, 5, 9})
        seen, busy, _ = __import__("device_gate").busy_cores(pattern, devices=[6, 7])
        assert seen == 16 and busy == [], (seen, busy)
        assert len(__import__("device_gate").busy_cores(pattern, devices=[4, 5])[1]) == 8
    print("selftest: chip occupancy OK")


def deployment_selftest(contract):
    """The pieces of a deployment task (and of a check on part of the node): the allocation and replica slots, the
    per-chip hardware lease, the host-memory gate and watch, the checkpoint mapping and mount checks, and the
    replica aggregation and its scoring, on synthetic inputs."""
    import subprocess
    import threading
    import time
    from hardware_lock import hardware_lease
    E = evaluate
    assert E.parse_cores("8-15") == list(range(8, 16)) and E.parse_cores("0,1, 2,3") == [0, 1, 2, 3]
    assert E.allocation({}) == list(range(64)) and E.allocation({"NEURON_RT_VISIBLE_CORES": "16-23"}) == list(range(16, 24))
    expect_fail(lambda: E.allocation({"NEURON_RT_VISIBLE_CORES": "60-67"}), "cores beyond 63")
    slots = E.replica_slots(list(range(64)), 8, 2)
    assert slots == [list(range(8 * i, 8 * i + 8)) for i in range(8)], slots
    assert [E.chips_of(c) for c in slots] == [[2 * i, 2 * i + 1] for i in range(8)]
    assert E.replica_slots(list(range(16, 24)), 1, 2) == [list(range(16, 24))]
    expect_fail(lambda: E.replica_slots(list(range(2, 10)), 1, 2), "a check on cores 2-9 (straddles 3 chips)")
    expect_fail(lambda: E.replica_slots(list(range(4)), 1, 2), "a check with --gpus 4")
    expect_fail(lambda: E.replica_slots(list(range(32)), 8, 2), "8 replicas on half the node")
    assert E.core_range(list(range(8, 16))) == "8-15"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # per-chip leases: disjoint chips run side by side, overlapping chips wait
        done = {}

        def take(name, chips):
            with hardware_lease(chips, tmp):
                done[name] = time.monotonic()
        with hardware_lease([0, 1], tmp):
            a = threading.Thread(target=take, args=("disjoint", [2, 3]), daemon=True)
            b = threading.Thread(target=take, args=("overlap", [1, 2]), daemon=True)
            a.start()
            a.join(10)
            assert "disjoint" in done, "a lease on chips 2-3 waited for one on chips 0-1"
            b.start()
            b.join(0.5)
            assert "overlap" not in done, "a lease on chips 1-2 did not wait for one on chips 0-1"
            released = time.monotonic()
        b.join(10)
        assert done.get("overlap", 0) >= released, "the overlapping lease never ran"
        def no_cache():
            with hardware_lease([0], tmp / "missing"):
                pass
        expect_fail(no_cache, "a lease without the shared cache", (RuntimeError,))
        # host memory gate
        dep = dict(host_private_bytes_per_replica=150 * 10**9)
        mi = tmp / "meminfo"
        mi.write_text("MemTotal: 2097117040 kB\nMemAvailable: 1300000000 kB\n")
        assert E.host_memory_gate(8, dep, tmp / "hm.json", mi)["ok"]
        mi.write_text("MemTotal: 2097117040 kB\nMemAvailable: 1100000000 kB\n")
        expect_fail(lambda: E.host_memory_gate(8, dep, tmp / "hm.json", mi), "8 x 150 GB on 1.1 TB available")
        assert E.host_memory_gate(1, dep, tmp / "hm.json", mi)["ok"]
        # memory watch: a process tree's private memory against the budget
        child = subprocess.Popen([sys.executable, "-c", "import time; b = bytes(range(256)) * (256 << 10); "
                                  "print('ready', flush=True); time.sleep(60)"],
                                 stdout=subprocess.PIPE, start_new_session=True)
        try:
            assert child.stdout.readline().strip() == b"ready"
            with E.memory_watch({"r0": child.pid}, 2 * 10**9, tmp / "mem.jsonl", period=0.2) as peaks:
                time.sleep(0.5)
            assert peaks["r0"]["private"] >= 60 * 2**20 and peaks["r0"]["processes"] == 1, peaks
            def over():
                with E.memory_watch({"r0": child.pid}, 32 * 2**20, tmp / "mem.jsonl", period=0.2):
                    time.sleep(0.3)
            expect_fail(over, "64 MB private against a 32 MB budget")
        finally:
            child.kill()
            child.wait()
        # checkpoint mappings: a read-only shared mapping is seen with its device and inode
        import mmap
        f = tmp / "model-ngram.safetensors"
        f.write_bytes(b"\0" * 65536)
        with open(f, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            assert mm[0] == 0
            maps = E.file_mappings(os.getpid(), str(tmp))
        (perms, dev, ino), = maps["model-ngram.safetensors"]
        assert "w" not in perms and ino == f.stat().st_ino, maps
        same = {"r0": maps, "r1": maps}
        assert E.checkpoint_mapping_audit(same, {"model-ngram.safetensors"})["ngram_host_mapped"]
        expect_fail(lambda: E.checkpoint_mapping_audit({"r0": maps, "r1": {"model-ngram.safetensors": {(perms, dev, ino + 1)}}},
                                                       set()), "two replicas map different host files")
        expect_fail(lambda: E.checkpoint_mapping_audit({"r0": {"x.safetensors": {("rw-p", dev, ino)}}}, set()),
                    "a writable checkpoint mapping")
    info = dict(model_dir="/model", mount=dict(root="/scratch/models/Qwen3.8-Flash-Next-FP8",
                                               mount_point="/vibesys/mounts/qwen-model", options="ro,relatime",
                                               fstype="xfs", source="/dev/nvme1n1"),
                ngram_shards=[dict(file="model-00001.safetensors", dev=1, ino=2, bytes=3, writable=False)])
    assert E.mount_check(info)["ok"]
    for bad in (dict(info, mount=None), dict(info, mount=dict(info["mount"], options="rw,relatime")),
                dict(info, mount=dict(info["mount"], fstype="overlay")),
                dict(info, ngram_shards=[dict(info["ngram_shards"][0], writable=True)]), dict(info, ngram_shards=[])):
        expect_fail(lambda: E.mount_check(bad), f"mount {bad}")
    if (Path(E.MODEL_DIR) / "model.safetensors.index.json").is_file():
        mi = E.model_mount()
        assert mi["ngram_shards"], mi
        print("selftest: checkpoint mount here:", mi["mount"], len(mi["ngram_shards"]), "n-gram shard(s)")
    # aggregation and scoring over replicas
    m = contract["measurement"]

    def replica(i, valid=True, scale=1.0):
        lines = [json.dumps(dict(metadata=dict(benchmark_phase="profiling", request_start_ns=int((1000 + k) * 1e9),
                                               request_end_ns=int((1010 + k) * 1e9)),
                                 metrics=dict(input_sequence_length=dict(value=int(1000 * scale)),
                                              output_sequence_length=dict(value=100),
                                              inter_token_latency=dict(value=20.0 + i),
                                              time_to_first_token=dict(value=100.0),
                                              request_latency=dict(value=2100.0)))) for k in range(10)]
        export = dict(metadata=dict(scenario="agentx", submission_valid=valid, submission_invalid_reasons=[],
                                    dataset=dict(loader=m["public_dataset"], num_dataset_entries=m["num_dataset_entries"])),
                      was_cancelled=False, error_summary=[], request_error_rate=dict(avg=0.0))
        r = agentx_bench.parse(export, lines, m, 2)
        r.update(mtp_al_ok=True)
        return r, lines
    reps = [replica(i, scale=1.0 + 0.01 * i) for i in range(8)]
    agg = E.aggregate_replicas([r for r, _ in reps], [ls for _, ls in reps], 2)
    total = sum(r["total_tput_tps"] for r, _ in reps)
    assert agg["valid"] and agg["chips_used"] == 16 and abs(agg["deployment_tput_per_chip"] - total / 16) < 1e-9, agg
    assert len(agg["replicas"]) == 8 and agg["request_count"] == 80, agg
    assert abs(agg["replica_tput_per_chip_min"] - reps[0][0]["total_tput_tps"] / 2) < 1e-9, agg
    assert 0 < agg["replica_spread_rel"] < 0.05 and agg["replica_p90_intvty_min"] > 0, agg
    itl90 = agentx_bench.percentile([(20.0 + i) / 1000 for i in range(8) for _ in range(10)], 90)
    assert abs(agg["p90_intvty"] - 1 / itl90) < 1e-9, agg                     # pooled over every replica's requests
    sm = dict(m, headline_source="deployment_tput_per_chip", headline="h")
    assert E.score(dict(agg, mtp_al_ok=True), sm)["h"] == agg["deployment_tput_per_chip"]
    for k, bad in ((3, replica(3, valid=False)), (5, (dict(reps[5][0], mtp_al_ok=False), reps[5][1])),
                   (6, (dict(valid=False, invalid_reasons=["harness client failed"]), []))):
        rs = [r for r, _ in reps]
        ls = [l for _, l in reps]
        rs[k], ls[k] = bad
        a = E.aggregate_replicas(rs, ls, 2)
        assert not a["valid"] and a["invalid_reasons"] and E.score(a, sm)["h"] == 0.0, (k, a["invalid_reasons"])
    stream = E.result_stream(contract, "measure", dict(agg, **{m["headline"]: 1.0}))
    names = set(stream[0]["metrics"])
    assert m["headline"] in names and ("replica_spread_rel" in names) == (contract["deployment"] is not None), names
    print("selftest: allocation, per-chip lease, host memory, checkpoint mapping and replica aggregation OK")


def bench_selftest(m):
    """The harness argv (InferenceX replay_argv's flags plus the restated scenario defaults) and the parser."""
    cmd = agentx_bench.command("http://127.0.0.1:1", m, "Qwen/Qwen3.8-Flash-Next-FP8", "/model", "/out")
    flags = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--") and not cmd[i + 1].startswith("--")}
    assert cmd[1] == "profile" and "--tokenizer-trust-remote-code" in cmd and "--unsafe-override" not in cmd, cmd
    assert flags["--public-dataset"] == "semianalysis_cc_traces_weka_062126_256k"
    assert flags["--benchmark-duration"] == str(m["benchmark_duration_s"]) and m["benchmark_duration_s"] in (900, 3600)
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


def mock_groups(x, probes=None):
    """The probe groups at sizes a CPU mock serves in minutes: passkeys to 16k, capacity with 8k prompts (the task's
    waves, so a 2-wave capacity probe runs as such), isolation with the task's number of conversations on a 4k prefix."""
    import checks_agentx as C
    probes = probes or contracts.PROBES
    cap, iso = probes["capacity"], probes["isolation"]
    return dict(protocol=lambda: C.protocol(x), chat=lambda: C.chat_checks(x), oracle=lambda: C.oracle_agreement(x),
                passkey=lambda: C.passkey_checks(x, lengths=(4000, 16000)), multiturn=lambda: C.multiturn_check(x),
                divergence=lambda: C.divergence_check(x), twins=lambda: C.twins_check(x),
                isolation=lambda: C.isolation_check(x, iso["conversations"], 4000),
                capacity=lambda: C.capacity_probe(x, prompts=4, length=8000, revisit=2, workers=4, waves=cap["waves"]),
                determinism=lambda: C.determinism(x))


def mock_launcher(model_dir, bug="", bug_replica=None):
    def make(contract, port, dest):
        b = bug if bug_replica in (None, dest.name) else ""
        return [sys.executable, str(EVAL / "mock_server.py"), "--profile", contract["service"]["profile"],
                "--host", "127.0.0.1", "--port", str(port), "--log-dir", str(dest), "--tokenizer", str(model_dir),
                "--concurrency", str(contract["measurement"]["concurrency"]), "--bug", b]
    return make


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
    dep = contract["deployment"]
    # a deployment task's check: one replica on the job's allocation, here as if vibesys-cli gave cores 8-15
    cores = evaluate.replica_slots(list(range(8, 16)), 1, dep["chips_per_replica"])[0] if dep else None

    def run(bug, groups):
        d = work / (bug or "faithful")
        with evaluate.service(contract, d, mtp.launch_env(contract, "real"), mock_launcher(model_dir, bug),
                              hardware=False, cores=cores) as h:
            cfg = json.loads((d / "config.json").read_text())
            x = C.Ctx(h["base"], tok, refs, cfg, contract, d)
            table = mock_groups(x, contract["probes"])
            return {g: table[g]() for g in groups}
    out = run("", list(mock_groups(None)))
    audit = json.loads((work / "faithful" / "chip_audit.json").read_text())
    if dep:
        assert audit["chips"] == 2 and audit["devices"] == [2, 3] and audit["cores"] == list(range(8, 16)), audit
        assert audit["replicas"] == [dict(world=8, replicas=1, weight_bytes=128 * 10**9)], audit
        assert out["capacity"]["waves"] == 2 and out["isolation"]["conversations"] == 16, out
    else:
        assert audit["chips"] == 16 and audit["replicas"] == [dict(world=32, replicas=2, weight_bytes=256 * 10**9)], audit
    print("selftest: mock end-to-end, faithful mock passes every probe group:",
          {g: {k: v for k, v in o.items() if k != "passed"} for g, o in out.items()})
    bugs = dict(BUGS, **({"wrong-cores": "launch"} if dep else {}))
    for bug, group in bugs.items():
        try:
            run(bug, [group] if group != "launch" else [])
        except AssertionError as exc:
            print(f"selftest: mock bug {bug!r} fails {group}: {str(exc)[:160]}")
            continue
        raise AssertionError(f"the {group} probes accepted the mock bug {bug!r}")
    print(f"selftest: mock end-to-end OK ({len(bugs)} broken mocks rejected); evidence in {work}")
    if dep:
        mock_deployment(contract, model_dir, work)


def mock_deployment(contract, model_dir, work):
    """A deployment measure end to end on CPU: `replicas` mock replicas launched at once on their own core ranges of
    the whole node, each admitted and audited on exactly its chips, the host-memory gate and watch (with a budget scaled
    to the mock), one stand-in harness client per replica at the task's concurrency (mock_agentx.py, a few seconds of
    load instead of the window), the aggregation and the headline; then the same with one replica built on a core
    outside its range, which must fail the chip audit."""
    import copy
    dep = contract["deployment"]
    c = copy.deepcopy(contract)
    c["deployment"]["host_private_bytes_per_replica"] = 4 * 10**9      # a mock replica uses well under 1 GB
    m = evaluate.measurement(c)

    def argv(base, mm, model, tokenizer, out_dir):
        real = agentx_bench.command(base, mm, model, tokenizer, out_dir)
        return [sys.executable, str(EVAL / "mock_agentx.py")] + real[1:] + ["--mock-seconds", "4"]
    harness = dict(argv=argv, corpus_check=lambda mm: dict(mock=True))
    t0 = __import__("time").monotonic()
    res = evaluate.measure_deployment(c, work / "deployment", launcher=mock_launcher(model_dir), hardware=False,
                                      harness=harness, alloc=list(range(64)))
    n = dep["replicas"]
    assert res["valid"] and res["replica_count"] == n and res["chips_used"] == n * dep["chips_per_replica"], res
    total = sum(r["total_tput_tps"] for r in res["replicas"])
    assert abs(res[m["headline"]] - total / res["chips_used"]) < 1e-6 and res[m["headline"]] > 0, res
    assert [a["devices"] for a in res["chip_audits"]] == [[2 * i, 2 * i + 1] for i in range(n)], res["chip_audits"]
    assert all(res["host_memory"][f"replica{i}"]["private"] > 0 for i in range(n)), res["host_memory"]
    assert res["window_s"] == m["benchmark_duration_s"] and res["mode"] == m["mode"], res
    urls, starts = set(), set()
    for i in range(n):
        rd = work / "deployment" / "measure" / f"replica{i}"
        client = json.loads((rd / "client_launch.json").read_text())["command"]
        server = json.loads((rd / "launch.json").read_text())
        assert client[client.index("--concurrency") + 1] == str(m["concurrency"]), client
        assert client[client.index("--random-seed") + 1] == "42", client
        port = server["command"][server["command"].index("--port") + 1]
        assert client[client.index("--url") + 1] == f"http://127.0.0.1:{port}", (client, server)
        urls.add(port)
        starts.add(server["cores"][0])
    assert len(urls) == n and starts == {8 * i for i in range(n)}, (urls, starts)
    print(f"selftest: mock deployment measure OK in {__import__('time').monotonic() - t0:.0f} s: {n} replicas, "
          f"{m['headline']} = {res[m['headline']]:.1f} (sum {total:.1f} tok/s over {res['chips_used']} chips), "
          f"replica spread {res['replica_spread_rel']:.3f}, peak private {res['peak_private_gb_max']:.2f} GB")
    try:
        evaluate.measure_deployment(c, work / "deployment-wrong-cores", launcher=mock_launcher(model_dir, "wrong-cores",
                                                                                              "replica5"),
                                    hardware=False, harness=harness, alloc=list(range(64)))
    except AssertionError as exc:
        print(f"selftest: mock deployment with replica5 on a foreign core fails: {str(exc)[:160]}")
    else:
        raise AssertionError("a deployment with a replica outside its own chips was accepted")
