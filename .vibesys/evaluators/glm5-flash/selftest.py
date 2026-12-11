"""CPU self-checks of the GLM-5.3-Flash evaluator for one task (no hardware claim): `run.py static`.

The campaign's g2-mtp1 and axu1 self-tests (oracle hashes and margins, MTP protocol; for AgentX the long-oracle
self-consistency, very-long cases, chip audit, occupancy and harness-export parser), plus the task contract and the
source audit of the checkout.
"""
import json
import tempfile
from pathlib import Path

import checks_common
import contract as contracts
import evaluate
import mtp
import scope

LONG = ("d16k_needle", "d16k_rid_a", "d16k_rid_b", "d64k_t1", "d64k_t2", "d64k_div", "d200k_needle")


def main(contract, task, root):
    assert contract["task"] == Path(task).name, (contract["task"], task)
    for key in ("service", "measurement", "model", "mtp"):
        assert key in contract, key
    assert contract["service"]["expected_config"]["profile"] == contract["service"]["profile"]
    refs, long_refs = evaluate.load_refs(contract)
    assert refs, "no oracle records"
    for name, r in refs.items():
        assert checks_common.high_margin_prefix(r) >= 2, f"{name}: too few high-margin steps"
    mtp_selftest(contract)
    isolation_selftest()
    scope_selftest(root)
    if contract["suite"] == "agentx":
        agentx_selftest(contract, long_refs)
    else:
        m = contract["measurement"]
        assert m["allowed_concurrency"] and float(m["target_median_intvty"]) > 0, m
        assert contract["service"]["expected_config"]["cores"] == 64
        assert m["headline"] == "tput_per_chip_8k1k", m
    print(f"selftest {contract['task']} ({contract['suite']}, profile {contract['service']['profile']}): contract, "
          f"oracle hashes and margins OK; {len(refs)} short + {len(long_refs)} long oracle records")


def scope_selftest(root):
    """The forbidden-import scan on synthetic sources, and the source audit of this checkout when it is a git tree."""
    bad = ("import vllm\n", "import vllm_neuron.functional as F\n", "from sglang.srt import x\n",
           "import importlib\nm = importlib.import_module('tensorrt_llm')\n", "x = __import__('vllm.engine')\n",
           "def f():\n    from vllm_neuron import ops\n")
    good = ("import os\n", "from . import vllm\n", "import vllmx\n", "s = 'import vllm'\n", "# from vllm import x\n")
    for src in bad:
        assert scope.forbidden_imports(src), src
    for src in good:
        assert not scope.forbidden_imports(src), src
    if (Path(root) / ".git").exists():
        a = scope.audit(root)
        print("selftest: source audit OK", a)


def agentx_selftest(contract, long_refs):
    m = contract["measurement"]
    assert m["concurrency"] in (1, 32) and m["num_dataset_entries"] >= m["concurrency"], m
    assert m["concurrency"] == 1 or m["num_dataset_entries"] >= 48, m
    assert m["benchmark_duration_s"] >= 900 and m["random_seed"] == 42, m
    assert m["benchmark_grace_period_s"] >= (300 if m["concurrency"] == 1 else 30), m
    assert m["public_dataset"] == "semianalysis_cc_traces_weka_062126", m
    assert m["corpus"]["hf_repo"] == "semianalysisai/cc-traces-weka-062126", m
    assert m["headline"] in ("agentx_uc_c1_p90_intvty", "agentx_uc_c32_tput_per_chip"), m
    assert contract["service"]["min_config"]["max_context"] >= 1048576
    allowed = contract["service"]["allowed_chips"]
    assert allowed and set(allowed) <= {8, 16} and (m["concurrency"] != 1 or allowed == [16]), allowed
    assert "cores" not in contract["service"]["expected_config"]
    import checks_agentx as checks
    assert set(long_refs) == set(LONG), sorted(long_refs)
    chat_steps, answer_cases = {}, []
    for name, r in long_refs.items():
        k = checks.long_checked_steps(r)
        if checks.answer_rule(r):      # first answer token a near-tie: judged by the answer, which the oracle gives
            text = r["output_text"]
            assert r["answer"] in text and all(r["tf_agree"]), (name, text)
            assert min(r["margins"][1:] + r["margins_tf"][1:]) >= 0 and k < checks.MIN_LONG_STEPS
            answer_cases.append(name)
        else:
            assert r["tf_agree"][:k] == [True] * k
        other = long_refs.get(checks.FORBIDDEN.get(name))
        assert other is None or other["answer"] not in r["output_text"], name
        chat_steps[name] = checks.long_checked_steps(r["chat"])
        cp = r["chat"]["prompt_ids"]
        assert 0 < len(cp) < len(r["prompt_ids"]) and cp == r["prompt_ids"][:len(cp)], f"{name}: chat twin not a prefix"
        assert len(r["prompt_ids"]) + len(r["output_ids"]) <= contract["service"]["min_config"]["max_context"]
    assert long_refs["d16k_rid_a"]["prompt_text"].replace(long_refs["d16k_rid_a"]["rid"], "X") == \
        long_refs["d16k_rid_b"]["prompt_text"].replace(long_refs["d16k_rid_b"]["rid"], "X"), "rid twins differ elsewhere"
    det = long_refs[checks.DETERMINISM_CASE]
    assert min(det["margins"] + det["margins_tf"]) >= checks.LONG_MARGIN, "determinism case has a near-tie"
    t1, t2, dv = (long_refs[k]["prompt_ids"] for k in ("d64k_t1", "d64k_t2", "d64k_div"))
    assert t2[:len(t1)] == t1, "the follow-up turn must extend turn 1"
    shared = next(i for i, (a, b) in enumerate(zip(t1, dv)) if a != b)
    assert 0.5 * len(t1) < shared < 0.7 * len(t1), shared
    assert len(long_refs["d200k_needle"]["prompt_ids"]) >= 200000
    print("selftest: chat-twin checked steps", chat_steps, "; cases judged by their answer:", answer_cases)
    assert len(answer_cases) <= 3, answer_cases
    vlong_selftest(contract)
    audit_selftest(contract)
    occupancy_selftest()
    parse_selftest(m)


def parse_selftest(m):
    """agentx_bench.parse on synthetic exports: a valid run, then each invalidating condition."""
    import agentx_bench

    def export(**kw):
        d = dict(metadata=dict(scenario="agentx", submission_valid=True, submission_invalid_reasons=[],
                               dataset=dict(loader=m["public_dataset"], num_dataset_entries=m["num_dataset_entries"])),
                 was_cancelled=False, error_summary=[],
                 inter_token_latency=dict(p50=20.0, p90=25.0), total_token_throughput=dict(avg=32000.0),
                 request_count=dict(avg=50.0), request_error_rate=dict(avg=0.0),
                 e2e_normalized_interactivity_p75=dict(avg=30.0), e2e_normalized_interactivity_p90=dict(avg=20.0))
        d.update(kw)
        return d
    ok = agentx_bench.parse(export(), m, 16)
    assert ok["valid"] and ok["median_intvty"] == 50.0 and ok["p90_intvty"] == 40.0 and ok["tput_per_chip"] == 2000.0, ok
    assert agentx_bench.parse(export(), m, 8)["tput_per_chip"] == 4000.0
    bad = {"invalid": dict(metadata=dict(scenario="agentx", submission_valid=False, submission_invalid_reasons=["x"],
                                         dataset=dict(loader=m["public_dataset"],
                                                      num_dataset_entries=m["num_dataset_entries"]))),
           "cancelled": dict(was_cancelled=True), "errors": dict(error_summary=[dict(code=500, count=1)]),
           "error rate": dict(request_error_rate=dict(avg=1.0)), "overflow": dict(context_overflow_count=dict(avg=1)),
           "no requests": dict(request_count=dict(avg=0)), "no tpot": dict(inter_token_latency={})}
    for name, kw in bad.items():
        assert not agentx_bench.parse(export(**kw), m, 16)["valid"], name
    print("selftest: AgentX export parser OK (", len(bad), "invalid cases )")


def vlong_selftest(contract):
    """The very-long cases match their pins, fit max_context, and their answers are unambiguous."""
    import vlong
    cases = vlong.load_cases()
    assert set(cases) == {"v400k_t1", "v400k_t2", "v900k_needle", "v900k_passkey"}, sorted(cases)
    limit = contract["service"]["min_config"]["max_context"]
    for name, c in cases.items():
        t = c["prompt_text"]
        assert c["prompt_tokens"] + vlong.NEW_TOKENS <= limit, name
        assert len(c["answer"]) == 6 and c["answer"].isdigit() and c["answer"] in t, name
        assert all(f in t and f != c["answer"] for f in c["forbidden"]), name
        assert t.count(c["answer"]) == (2 if name == "v900k_passkey" else 1), name
    assert 380000 <= cases["v400k_t1"]["prompt_tokens"] <= 420000
    assert 880000 <= min(cases["v900k_needle"]["prompt_tokens"], cases["v900k_passkey"]["prompt_tokens"]) <= 920000
    assert cases["v400k_t2"]["prompt_text"].startswith(cases["v400k_t1"]["prompt_text"])
    assert cases["v400k_t2"]["prompt_tokens"] - cases["v400k_t1"]["prompt_tokens"] < 10000
    # the asked needle sits far back: more than 262,144 tokens of context after it in every case (chars / 3.4 bound)
    for name, needle in (("v400k_t1", "vault TUNDRA is"), ("v400k_t2", "vault VIOLET is"),
                         ("v900k_needle", "vault ZEPHYR is"), ("v900k_passkey", "The pass key is")):
        t = cases[name]["prompt_text"]
        tail = len(t) - t.index(needle)
        assert tail / len(t) * cases[name]["prompt_tokens"] > 300000, (name, tail)
    print("selftest: vlong cases", {k: v["prompt_tokens"] for k, v in cases.items()})


def audit_selftest(contract):
    """The chip audit on synthetic constructor-audit rows."""
    nb = contract["model"]["min_weight_bytes_per_rank"] + 1

    def rows(cores, layers=None, wb=nb):
        return [dict(type="constructed", visible_cores=str(c), config=dict(layers=layers or list(range(45))),
                     weight_bytes=wb) for c in cores]
    allowed = contract["service"]["allowed_chips"]
    good = {16: (rows(range(64)), dict(chips=16, cores=64)), 8: (rows(range(32)), dict(chips=8, cores=32))}
    for chips in allowed:
        r, cfg = good[chips]
        a = evaluate.audit_engines(r, cfg, contract)
        assert a["chips"] == chips and len(a["devices"]) == chips, a
    if 8 in allowed:
        a = evaluate.audit_engines(rows(range(32, 64)), dict(chips=8, cores=32), contract)
        assert a["devices"] == list(range(8, 16)), a
    bad = {
        "chips 12": (rows(range(48)), dict(chips=12, cores=48)),
        "chips 4": (rows(range(16)), dict(chips=4, cores=16)),
        "8 declared, 16 occupied": (rows(range(0, 64, 2)), dict(chips=8, cores=32)),
        "16 declared, 32 engines": (rows(range(32)), dict(chips=16, cores=64)),
        "cores mismatch": (rows(range(64)), dict(chips=16, cores=60)),
        "no chips key": (rows(range(64)), dict(cores=64)),
        "chips as str": (rows(range(64)), dict(chips="16", cores=64)),
        "shared core": (rows(list(range(63)) + [0]), dict(chips=16, cores=64)),
        "multi-core engine": (rows(range(63)) + [dict(type="constructed", visible_cores="63-64",
                                                     config=dict(layers=list(range(45))), weight_bytes=nb)],
                              dict(chips=16, cores=64)),
        "core out of range": (rows(list(range(63)) + [64]), dict(chips=16, cores=64)),
        "missing layers": (rows(range(63)) + rows([63], layers=list(range(44))), dict(chips=16, cores=64)),
        "small weights": (rows(range(63)) + rows([63], wb=10), dict(chips=16, cores=64)),
    }
    if allowed == [16]:
        bad["8 chips not allowed"] = good[8]
    for name, (r, cfg) in bad.items():
        try:
            evaluate.audit_engines(r, cfg, contract)
        except (AssertionError, TypeError, ValueError):
            continue
        raise AssertionError(f"chip audit accepted: {name}")
    print("selftest: chip audit OK (", len(bad), "rejected layouts )")


def occupancy_selftest():
    """occupancy() on a fake sysfs tree: chips outside the audit must be idle; unreadable counters fail below 16."""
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
        try:
            evaluate.occupancy(a8, rec, pattern)
        except AssertionError:
            pass
        else:
            raise AssertionError("occupancy accepted a busy chip outside the audit")
        empty = str(root / "none*/x")
        assert evaluate.occupancy(dict(chips=16, devices=list(range(16))), rec, empty)["counters"] == 0
        try:
            evaluate.occupancy(a8, rec, empty)
        except AssertionError:
            pass
        else:
            raise AssertionError("occupancy accepted unreadable counters with 8 chips")
    print("selftest: chip occupancy OK")


def isolation_selftest():
    keys = ["12345", "54321", "11111"]
    assert checks_common.isolation_verdict(0, keys, " 12345.")["match"] == "exact"
    assert checks_common.isolation_verdict(0, keys, " 12346.")["match"] == "slip"
    for text in (" 99999.", " 54321.", " 12345 54321"):
        try:
            checks_common.isolation_verdict(0, keys, text)
        except AssertionError:
            continue
        raise AssertionError(f"isolation verdict accepted {text!r}")


def mtp_selftest(contract):
    """The AL protocol on fake /config and /state stats (no hardware)."""
    t = mtp.table(contract)
    assert t == {1: 1.86, 2: 2.52, 3: 3.00, 4: 3.35, 5: 3.60, 6: 3.79, 7: 3.93, 8: 3.99}, t
    assert t == {int(k): v for k, v in contracts.MTP["acceptance_length"].items()}
    assert mtp.declared({}, contract) == (0, 1.0)
    assert mtp.declared(dict(mtp_draft_tokens=0, mtp_al=1.0), contract) == (0, 1.0)
    assert mtp.declared(dict(mtp_draft_tokens=5, mtp_al=3.6), contract) == (5, 3.6)
    for bad in (dict(mtp_draft_tokens=5, mtp_al=3.7), dict(mtp_draft_tokens=5), dict(mtp_draft_tokens=9, mtp_al=4.0),
                dict(mtp_draft_tokens=True, mtp_al=1.86), dict(mtp_draft_tokens=0, mtp_al=3.6)):
        try:
            mtp.declared(bad, contract)
        except AssertionError:
            continue
        raise AssertionError(f"declared() accepted {bad}")
    env = mtp.launch_env(contract, "synthetic")
    assert env["GLM_MTP_ACCEPT"] == "synthetic" and json.loads(env["GLM_MTP_AL_TABLE"])["5"] == 3.6

    def st(mode, steps, committed, draft=5, drafted=None):
        return dict(spec=dict(accept_mode=mode, draft_tokens=draft, verify_steps=steps, committed_tokens=committed,
                              drafted_tokens=steps * draft if drafted is None else drafted))
    tol = float(contract["mtp"]["al_tolerance"])
    before = st("synthetic", 100, 360)
    ok = mtp.verify_synthetic(before, st("synthetic", 1100, 360 + 3600), 5, 3.6, tol)       # exact AL
    assert ok["ok"] and abs(ok["measured_al"] - 3.6) < 1e-12, ok
    assert mtp.verify_synthetic(None, st("synthetic", 1000, 3560), 5, 3.6, tol)["ok"]         # -1.1%
    cases = {"low AL": st("synthetic", 1000, 3520),                                          # -2.2%
             "high AL": st("synthetic", 1000, 3680),                                         # +2.2%
             "real mode": st("real", 1000, 3600),
             "wrong draft": st("synthetic", 1000, 3600, draft=4),
             "skipped drafts": st("synthetic", 1000, 3600, drafted=0),
             "too many committed": st("synthetic", 100, 700),
             "no steps": st("synthetic", 0, 0),
             "no stats": {"active_requests": 0}}
    for name, after in cases.items():
        r = mtp.verify_synthetic(None, after, 5, 3.6, tol)
        assert not r["ok"] and r["reason"], (name, r)
    assert not mtp.verify_synthetic(st("synthetic", 2000, 7200), st("synthetic", 1000, 3600), 5, 3.6, tol)["ok"]
    real = mtp.verify_real(None, st("real", 1000, 2900), 5)
    assert real["accept_mode"] == "real" and abs(real["measured_al"] - 2.9) < 1e-12
    try:
        mtp.verify_real(None, st("synthetic", 1000, 3600), 5)
    except AssertionError:
        pass
    else:
        raise AssertionError("verify_real accepted synthetic acceptance")
    print("selftest: MTP AL protocol OK (", len(cases) + 2, "negative cases )")
