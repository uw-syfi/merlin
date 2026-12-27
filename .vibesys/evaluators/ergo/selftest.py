"""CPU self-checks of the Ergo AgentX evaluator (no hardware claim)."""
import json
import os
import random
import tempfile
from pathlib import Path

import acceptance
import agentx_bench
import answers
import checks
import contract as contracts
import evaluate
import hostwatch
import padded
import precision
import scope
import weights
from ergo_tok import ErgoTokenizer, split_ids, split_text

HERE = Path(__file__).resolve().parent
LONG_EXPECTED = {"d16k_needle", "d16k_rid", "d64k_needle", "d200k_needle"}


def main(contract, task, root):
    m, svc = contract["measurement"], contract["service"]
    c = m["concurrency"]
    assert task.name == f"ergo-agentx-uc-c{c}", task.name
    assert (m["num_dataset_entries"], m["benchmark_duration_s"], m["benchmark_grace_period_s"], m["random_seed"]) \
        == (393, 3600, 30, 42), m
    assert svc["min_config"]["max_context"] == 1048576 and svc["allowed_chips"] == [16], svc
    refs, long_refs = evaluate.load_refs()
    assert set(long_refs) == LONG_EXPECTED == set(padded.LONG_CUTS), sorted(long_refs)
    tok = ErgoTokenizer(weights.checkpoint_dir())
    oracle_selftest(tok, refs, long_refs)
    tf_selftest(refs, long_refs)
    answers_selftest(tok, contract)
    padded_selftest(tok, refs, long_refs)
    audit_selftest(contract)
    kv_selftest(contract)
    score_selftest(contract)
    parse_selftest(m)
    isolation_selftest()
    env_selftest()
    acceptance_selftest()
    precision_selftest(contract)
    hostwatch_selftest()
    scope_selftest(root)
    pin = weights.load_pin()
    assert pin["checkpoint"] == "fp8-row-kn" and pin["manifest_files_verified"] == 191, pin["checkpoint"]
    assert pin["source"]["revision"] == contracts.REVISION
    exact = ["shards-v1-c32-exact", "shards-v1-c32-e4m1-exact"]     # what the C1 / C32 profiles may load
    assert pin["derived"] == ["shard-pool"] + exact, pin["derived"]
    open_ok = weights.allowed_paths(pin)
    layout = lambda d: dict(type="layout", path=os.path.realpath(f"{weights.MOUNT}/{d}/shards.json"))
    assert len(weights.check_layouts([layout(d) for d in exact])) == 2
    packed = [os.path.realpath(f"{weights.MOUNT}/{exact[1]}/e4m1/rank{r:02d}.safetensors") for r in range(64)]
    assert len(set(packed)) == 64 and set(packed) <= open_ok
    for d in ("shards-v1-c1", "shards-v1-c32", "shards-v1-c32-e4m1"):       # each rounds some expert weights
        assert layout(d)["path"] not in open_ok, d
        try:
            weights.check_layouts([layout(exact[0]), layout(d)])
        except AssertionError:
            continue
        raise AssertionError(f"check_layouts accepted {d}")
    rounded = {f"{weights.MOUNT}/shards-v1-c32-e4m1/e4m1/rank{r:02d}.safetensors" for r in (0, 18, 43, 51, 55, 58)}
    assert not {os.path.realpath(p) for p in rounded} & open_ok, "rounded E4M1 shards"
    for d in pin["drafters"]:     # each pinned drafter: every file pinned, its weights included
        rels = [r for r in pin["files"] if r.startswith(d + "/")]
        assert any(r.endswith(".safetensors") for r in rels) and d + "/config.json" in rels, (d, rels)
    print("selftest: weights verify", weights.verify())
    print(f"selftest: {task.name} OK;", len(refs), "short +", len(long_refs), "long oracle records")


def padded_selftest(tok, refs, long_refs):
    """The padded group's prompts have the lengths and contents they claim, and its verdict rejects each leftover
    effect it is there for."""
    rnd = random.Random(1)
    asks = padded.own_code_asks(tok, rnd, 32)
    assert {a["length"] % padded.CHUNK for a in asks} == set(padded.RESIDUES)
    for a in asks:
        assert len(a["ids"]) == a["length"], a["record"]
        text = tok.decode(a["ids"])
        assert text.count(a["code"]) == 1 and a["stale"] not in text and padded.VAULT_RE.findall(text) == [a["vault"]], text[-300:]
        left = padded.leftover_ids(tok, rnd, a["vault"], a["stale"], a["length"] + padded.LEFTOVER_MARGIN)
        rows = tok.decode(left[a["length"]:a["length"] + 128])       # what one page past the prompt's end would say
        assert answers.needle(a["vault"], a["stale"]).strip() in rows, rows
    golden = padded.golden_asks(tok, refs, long_refs, checks.judged)
    tiers = [checks.tier(x) for a in golden for x in a["margins"]]
    assert sum(len(a["ids"]) % padded.CHUNK != 0 for a in golden) == len(golden), "a golden ask has no padding"
    assert tiers.count("A") >= 100 and tiers.count("B") >= 40, (tiers.count("A"), tiers.count("B"))

    def rows(flip=None, text=None):
        out = []
        for phase in ("alone", "batch"):
            for a in golden:
                steps = [dict(record=a["record"], step=a["cut"] + j, margin=x, tier=checks.tier(x), want="x", got="x",
                              match=True) for j, x in enumerate(a["margins"])]
                out.append(dict(phase=phase, kind="golden", record=a["record"], cut=a["cut"], length=len(a["ids"]),
                                residue=1, text="", steps=steps, got_ids=list(a["want"])))
            for a in asks:
                out.append(dict(phase=phase, kind="own", record=a["record"], cut=None, length=a["length"], residue=1,
                                text=f" {a['code']}.", code=a["code"], leftover_code=a["stale"]))
        if flip:
            hit = next(s for r in out if r["phase"] == flip and r["kind"] == "golden" for s in r["steps"]
                       if s["tier"] == "A")
            hit["match"] = False
        if text:
            r = next(r for r in out if r["phase"] == "batch" and r["kind"] == "own")
            r["text"] = text(r, asks)
        return out
    quiet = lambda *a: None  # noqa: E731
    good = padded.verdict(rows(), quiet, checks)
    assert good["passed"] and not good["differ_alone_vs_batch"], good
    padded.verdict(rows(text=lambda r, _: f" {r['code'][:-1]}{(int(r['code'][-1]) + 1) % 10}."), quiet, checks)   # a slip
    bad = dict(alone=rows(flip="alone"), batch=rows(flip="batch"), leftover=rows(text=lambda r, _: f" {r['leftover_code']}."),
               other=rows(text=lambda r, a: f" {r['code']} {a[5]['code']}."), none=rows(text=lambda r, _: " unknown"))
    for name, r in bad.items():
        try:
            padded.verdict(r, quiet, checks)
        except AssertionError:
            continue
        raise AssertionError(f"the padded verdict accepted: {name}")
    print("selftest: padded group OK;", len(golden), "golden asks,", tiers.count("A"), "tier-A and", tiers.count("B"),
          "tier-B steps per phase,", len(bad), "rejected cases")


def score_selftest(contract):
    m = contract["measurement"]
    r = contracts.score(dict(valid=True, tput_per_chip=1414.2, p90_intvty=2.61), m)
    assert r[m["tput_objective"]] == 1414.2 and r[m["p90_objective"]] == 2.61 and abs(r["mtok_per_usd"] - 8.78) < 0.01, r
    assert r["on_frontier_vs_h200"] == 0.0 and r["on_frontier_vs_h100"] == 0.0, r
    r = contracts.score(dict(valid=True, tput_per_chip=2400.0, p90_intvty=10.0), m)      # 14.9M tok/$: past H200's C16
    assert r["on_frontier_vs_h200"] == 1.0 and r["on_frontier_vs_h100"] == 1.0, r
    r = contracts.score(dict(valid=False, tput_per_chip=2400.0, p90_intvty=99.0), m)
    assert r[m["tput_objective"]] == r[m["p90_objective"]] == r["on_frontier_vs_h200"] == 0.0, r
    hello, values = evaluate.result_stream(contract, "measure", r)
    assert list(hello["metrics"])[:2] == [m["tput_objective"], m["p90_objective"]] and set(hello["metrics"]) == set(values["values"])
    print("selftest: objectives, zero on an invalid run, frontier flags OK")


def env_selftest():
    old = dict(os.environ)
    bad = dict(ERGO_PROFILE_OVERRIDES="dspark_n=0", ERGO_MOE_DEC_RED_BF16="1", NEURON_RT_ENABLE_DGE_NOTIFICATIONS="1",
               NEURON_RT_DBG_RDH_DOUBLE_BUF="1", NEURON_RT_INSPECT_ENABLE="1", NEURON_RT_VISIBLE_CORES="0")
    os.environ.update(bad, NEURON_COMPILE_CACHE_URL="/cache/compile")
    try:
        env = evaluate.service_env("/tmp/audit.jsonl", 12345, "synthetic")
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert not set(bad) & set(env) and env["NEURON_COMPILE_CACHE_URL"] == "/cache/compile", sorted(env)
    assert env["NEURON_RT_ROOT_COMM_ID"] == "127.0.0.1:12345" and env["ERGO_DSPARK_DIR"].endswith("/dspark"), env
    assert env["ERGO_DSPARK_ACCEPT"] == "synthetic" and json.loads(env["ERGO_DSPARK_AL_TABLE"]) == contracts.GOLDEN_AL
    print("selftest: service environment OK")


def spec_answer(mode, rows):
    """A /state answer from {draft length: (verify steps, accepted, committed)}."""
    by = {str(n): dict(zip(acceptance.COUNTERS, r)) for n, r in rows.items()}
    return dict(spec=dict(accept_mode=mode, by_draft_tokens=by, drafted_tokens=sum(n * r[0] for n, r in rows.items()),
                          **{c: sum(r[c] for r in by.values()) for c in acceptance.COUNTERS}))


def acceptance_selftest():
    table, tol = contracts.GOLDEN_AL, contracts.GOLDEN_AL_TOLERANCE
    zero = spec_answer("synthetic", {})

    def run(rows, mode="synthetic", before=zero, edit=None):
        after = spec_answer(mode, rows)
        if edit:
            edit(after["spec"])
        return acceptance.forced(before, after, table, tol)
    good = run({3: (1000, 2010, 3000), 6: (500, 1440, 1935)})
    assert good["ok"] and abs(good["golden_acceptance_length"] - (3.01 * 1000 + 3.88 * 500) / 1500) < 1e-9, good
    assert abs(good["mix"]["3"] - 2 / 3) < 1e-9 and good["by_draft_tokens"]["6"]["acceptance_length"] == 3.88, good
    assert run({3: (1000, 2010, 3010)}, before=spec_answer("synthetic", {3: (10, 21, 31)}))["ok"]
    bad = dict(
        above=run({3: (1000, 2200, 3200)}), below=run({3: (1000, 1900, 2900)}),
        hidden_in_the_mix=run({3: (1000, 2200, 3200), 6: (1000, 2690, 3690)}),
        real_mode=run({3: (1000, 2010, 3010)}, mode="real"), no_steps=run({}),
        uncommitted=run({3: (1000, 2010, 1950)}), too_many=run({3: (1000, 2010, 3400)}),
        beyond_the_draft=run({1: (1000, 1500, 2500)}), backwards=run({3: (5, 10, 15)}, before=spec_answer("synthetic", {3: (10, 21, 30)})),
        total=run({3: (1000, 2010, 3010)}, edit=lambda s: s.update(verify_steps=900)),
        drafted=run({3: (1000, 2010, 3010)}, edit=lambda s: s.update(drafted_tokens=6000)),
        length_nine=run({9: (1000, 3000, 4000)}), absent=acceptance.forced({}, {}, table, tol))
    assert not any(r["ok"] or not r["reason"] for r in bad.values()), {k: r for k, r in bad.items() if r["ok"]}
    acceptance.delta(spec_answer("real", {}), spec_answer("real", {3: (10, 25, 35)}), "real")   # no length is imposed
    try:
        acceptance.delta(zero, spec_answer("synthetic", {3: (100, 201, 301)}), "real")
    except AssertionError:
        pass
    else:
        raise AssertionError("a check accepted forced acceptance")
    print("selftest: forced acceptance OK;", len(bad), "rejected cases")


def precision_selftest(contract):
    src = ("import torch.distributed as dist\nfrom torch.distributed import _functional_collectives as fc\n"
           "class Coll:\n    def ar(self, t):\n        return fc.all_reduce(t, 'SUM', 1)\n"
           "def f(t):\n    dist.all_reduce(torch.zeros(1))\n    dist.all_gather([t], t)\n    return t.sum()\n")
    assert precision.raw_sums(src, True) == [] and precision.raw_sums(src) == [5], precision.raw_sums(src)
    assert precision.raw_sums(src + "def g(t):\n    dist.reduce_scatter(t, t)\n", True) == [11]
    assert precision.raw_sums("from torch.distributed import all_reduce as x\n") == [1]
    assert precision.verdict(dict(precision.WANT)) == []
    for k, v in precision.WANT.items():
        assert precision.verdict({**precision.WANT, k: "accepted" if v == "refused" else "refused"}), k
    no_e4m1 = {k: v for k, v in precision.WANT.items() if not k.startswith("e4m1")}
    assert precision.verdict({"e4m1 load rounded": "refused"}) and not precision.verdict(no_e4m1)
    kept = "kept in fp8"
    assert not precision.verdict({**precision.WANT, "e4m1 load rounded": kept, "e4m1 load exact": kept})
    assert precision.verdict({**precision.WANT, "e4m1 shard rounded": kept})
    engines = dict(cores=[str(c) for c in range(64)], engines=64)
    rows = [dict(type="drafter", window=contracts.DRAFT_WINDOW, visible_cores=str(c)) for c in range(64)]
    assert evaluate.audit_drafters(rows, engines)["drafters"] == 64
    for bad in (rows[:63], [], [dict(rows[0], window=4096)] + rows[1:]):
        try:
            evaluate.audit_drafters(bad, engines)
        except AssertionError:
            continue
        raise AssertionError("the drafter audit accepted a missing or cut drafter")
    print("selftest: precision audit rules OK")


def hostwatch_selftest():
    killed = []
    with tempfile.TemporaryDirectory() as tmp:
        values = iter([500 << 30, 300 << 30, 50 << 30, 90 << 30, 50 << 30, 40 << 30, 30 << 30])
        w = hostwatch.HostWatch(1234, Path(tmp) / "m.json", read=lambda: next(values), kill=lambda pid, sig: killed.append(pid))
        for _ in range(5):
            w.sample()
        assert not killed, "one low sample must not stop the service"
        w.check()
        w.sample()
        assert killed == [1234] and w.stop()["lowest_available_gib"] == 30.0
        try:
            w.check()
        except AssertionError:
            pass
        else:
            raise AssertionError("the memory watch tripped but its check passed")
    assert hostwatch.mem_available() > 0
    print("selftest: host-memory watch OK")


def oracle_selftest(tok, refs, long_refs):
    """Records tokenize / template exactly; the chat split of the oracle tokens equals the split of their text."""
    for name, r in list(refs.items()) + list(long_refs.items()):
        assert tok.ids(r["prompt_text"]) == r["prompt_ids"], name
        ids = tok.chat_ids(r["messages"], tools=r.get("tools"), **(r.get("chat_kwargs") or {}))
        assert ids == r["prompt_ids"][:len(ids)], name
        a = split_ids(tok.decode, r["output_ids"], checks.thinking(r))
        out = r["output_ids"]
        out = out[:next((i for i, t in enumerate(out) if t in (1, 248)), len(out))]
        b = split_text(tok.decode(out), checks.thinking(r))
        assert checks.norm(a["reasoning"]) == checks.norm(b["reasoning"]), (name, a, b)
        assert checks.norm(a["content"]) == checks.norm(b["content"]), (name, a, b)
        assert checks.calls_equal(a["tool_calls"], b["tool_calls"]), (name, a, b)
    assert split_ids(tok.decode, refs["agent_tool"]["output_ids"], True)["tool_calls"], "agent_tool has no tool call"
    assert any(r.get("stopped_on_eos") and checks.tier(checks.judged(r)[-1]) == "A" for r in refs.values()), \
        "no short record ends in a tier-A EOS"
    rt = refs["reason_train"]      # the stand-in's tie_prefix regression (a near-tie whose text extends the oracle's)
    assert rt["output_ids"][218] == 251316 and rt["topk_ids"][218][1] == 697 and checks.tier(checks.judged(rt)[218]) == "C"
    assert checks.tier(checks.judged(rt)[219]) == "A" and tok.decode([697]).startswith(tok.decode([251316]))
    lead = {n: checks.lead_a(r) for n, r in list(refs.items()) + list(long_refs.items())}
    print("selftest: oracle records consistent; leading tier-A steps", lead)
    bf16_selftest(refs)


def bf16_selftest(refs):
    """The gate against the reference's own BF16-activation runs (reference/bf16_flips.json: the flipped positions of 6
    runs): each must pass with room to spare."""
    data = json.loads((HERE / "reference" / "bf16_flips.json").read_text())
    pos = checks.tf_positions(refs, {})
    tiers = {(p["record"], p["step"]): p["tier"] for p in pos}
    nb = sum(t == "B" for t in tiers.values())
    budget = checks.tf_budget(nb)
    worst = 0
    for run, flips in data["runs"].items():
        t = [tiers[("oracle/" + rec, step)] for rec, step in flips]
        assert t.count("A") == 0, (run, flips)
        worst = max(worst, t.count("B"))
    assert worst + 3 <= budget, (worst, budget)
    print(f"selftest: {len(data['runs'])} reference BF16 runs: worst {worst} tier-B flips, budget {budget} "
          f"({nb} short tier-B positions), 0 tier-A flips")


def tf_selftest(refs, long_refs):
    import ast
    src = (Path(__file__).parent / "standin.py").read_text()
    line = next(x for x in src.splitlines() if x.startswith("TF_A, TF_B, TF_FLOOR, TF_FRAC = "))
    stand = ast.literal_eval(line.split("=", 1)[1].split("#")[0].strip())
    assert stand == (checks.TF_MARGIN_A, checks.TF_MARGIN_B, checks.TF_B_FLOOR, checks.TF_B_FRAC), stand
    pos = checks.tf_positions(refs, long_refs)
    tiers = {k: sum(p["tier"] == k for p in pos) for k in "ABC"}
    assert tiers["A"] >= 500 and tiers["B"] >= 100, tiers
    print("selftest: teacher-forced positions", tiers, "tier-B budget", checks.tf_budget(tiers["B"]))

    def rows(flip_a=0, flip_b=0):
        out, na, nb = [], 0, 0
        for p in pos:
            ok = True
            if p["tier"] == "A" and na < flip_a:
                ok, na = False, na + 1
            elif p["tier"] == "B" and nb < flip_b:
                ok, nb = False, nb + 1
            elif p["tier"] == "C":
                ok = False
            out.append(dict(record=p["record"], step=p["step"], margin=p["margin"] or 0.0, tier=p["tier"], want="x",
                            got="x" if ok else "y", match=ok))
        return out
    nb = sum(p["tier"] == "B" for p in pos)
    budget = checks.tf_budget(nb)
    s = checks.tf_verdict(rows(0, budget))
    assert s["flips"]["A"] == 0 and s["flips"]["B"] == budget, s
    for fa, fb in ((1, 0), (0, budget + 1)):
        try:
            checks.tf_verdict(rows(fa, fb))
        except AssertionError:
            continue
        raise AssertionError(f"tf_verdict passed {fa} tier-A / {fb} tier-B flips")


def answers_selftest(tok, contract):
    cases = answers.load_cases(tok)
    assert set(cases) == {"m64k_t1", "m64k_t2", "m64k_div", "v400k_t1", "v400k_t2", "v900k_needle", "v900k_passkey"}
    limit = contract["service"]["min_config"]["max_context"]
    for name, c in cases.items():
        t = c["prompt_text"]
        assert c["prompt_tokens"] + answers.NEW_TOKENS <= limit, name
        assert len(c["answer"]) == 6 and c["answer"].isdigit() and c["answer"] in t, name
        assert all(f in t and f != c["answer"] for f in c["forbidden"]) or name == "m64k_div", name
        assert t.count(c["answer"]) == (2 if name == "v900k_passkey" else 1), name
    assert 60000 <= cases["m64k_t1"]["prompt_tokens"] <= 70000
    assert 380000 <= cases["v400k_t1"]["prompt_tokens"] <= 420000
    assert 880000 <= min(cases["v900k_needle"]["prompt_tokens"], cases["v900k_passkey"]["prompt_tokens"]) <= 920000
    for t1, t2 in (("m64k_t1", "m64k_t2"), ("v400k_t1", "v400k_t2")):
        assert cases[t2]["prompt_text"].startswith(cases[t1]["prompt_text"])
        assert cases[t2]["prompt_tokens"] - cases[t1]["prompt_tokens"] < 10000
    # the asked code sits far back: more than 262,144 tokens after it in every deep case (char-proportional estimate)
    for name, nd in (("v400k_t1", "vault TUNDRA is"), ("v400k_t2", "vault VIOLET is"),
                     ("v900k_needle", "vault ZEPHYR is"), ("v900k_passkey", "The pass key is")):
        t = cases[name]["prompt_text"]
        tail = len(t) - t.index(nd)
        assert tail / len(t) * cases[name]["prompt_tokens"] > 300000, (name, tail)
    keys, prompts = answers.passkey_prompts(tok, 4, 2000, 7)
    assert all(k in p for k, p in zip(keys, prompts)) and len(set(keys)) == 4
    print("selftest: answer cases", {k: v["prompt_tokens"] for k, v in cases.items()})


def kv_selftest(contract):
    allowed = contract["service"]["kv_dtype_allowed"]
    fp8_global = {"local": "bfloat16", "global": "fp8_e4m3"}
    c32 = contract["measurement"]["concurrency"] == 32
    for ok in ("bfloat16", {"local": "bfloat16", "global": "bfloat16"}, *([fp8_global] if c32 else [])):
        evaluate.kv_dtype_ok(ok, allowed)
    for bad in (*([] if c32 else [fp8_global]), "fp8_e4m3", {"local": "fp8_e4m3", "global": "fp8_e4m3"},
                {"global": "fp8_e4m3"},
                {"local": "bfloat16", "global": "int8"}, None):
        try:
            evaluate.kv_dtype_ok(bad, allowed)
        except AssertionError:
            continue
        raise AssertionError(f"kv_dtype accepted {bad!r}")
    print("selftest: kv_dtype rule OK (global layers:", " or ".join(allowed["global"]) + ")")


def audit_selftest(contract):
    def rows(cores, mod="merlin.serving.ergo.neuron.engine.neuron_ops", cls="NeuronOps"):
        return [dict(type="constructed", visible_cores=str(c), ops_module=mod, ops_class=cls, layout={}) for c in cores]
    cfg = dict(chips=16, cores=64)
    a = evaluate.audit_engines(rows(range(64)), cfg, contract)
    assert a["chips"] == 16 and len(a["devices"]) == 16 and a["engines"] == 64, a
    bad = {
        "chips 8": (rows(range(32)), dict(chips=8, cores=32)),
        "60 engines": (rows(range(60)), cfg),
        "65 engines": (rows(list(range(64)) + [0]), cfg),
        "cores mismatch": (rows(range(64)), dict(chips=16, cores=60)),
        "no chips key": (rows(range(64)), dict(cores=64)),
        "chips as str": (rows(range(64)), dict(chips="16", cores=64)),
        "shared core": (rows(list(range(63)) + [0]), cfg),
        "multi-core engine": (rows(range(63)) + [dict(type="constructed", visible_cores="63,64", ops_module="x")], cfg),
        "core out of range": (rows(list(range(63)) + [64]), cfg),
        "reference ops": (rows(range(64), mod="merlin.serving.ergo.reference.model", cls="X"), cfg),
        "RefOps": (rows(range(64), mod="merlin.serving.ergo.neuron.engine.model", cls="RefOps"), cfg),
        "no engines": ([], cfg),
    }
    for name, (r, c) in bad.items():
        try:
            evaluate.audit_engines(r, c, contract)
        except (AssertionError, TypeError, ValueError):
            continue
        raise AssertionError(f"engine audit accepted: {name}")
    print("selftest: engine audit OK (", len(bad), "rejected layouts )")


def parse_selftest(m):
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
    bad = {"invalid": dict(metadata=dict(scenario="agentx", submission_valid=False, submission_invalid_reasons=["x"],
                                         dataset=dict(loader=m["public_dataset"],
                                                      num_dataset_entries=m["num_dataset_entries"]))),
           "cancelled": dict(was_cancelled=True), "errors": dict(error_summary=[dict(code=500, count=1)]),
           "error rate": dict(request_error_rate=dict(avg=1.0)), "overflow": dict(context_overflow_count=dict(avg=1)),
           "no requests": dict(request_count=dict(avg=0)), "no tpot": dict(inter_token_latency={})}
    for name, kw in bad.items():
        assert not agentx_bench.parse(export(**kw), m, 16)["valid"], name
    print("selftest: AgentX export parser OK (", len(bad), "invalid cases )")
    tiny_error_selftest(m, export)
    recount_selftest()


def recount_selftest():
    """InferenceX's aggregation: slow subagent requests move the P90; warm-up and failed records do not count."""
    def row(itl, depth=0, phase="profiling", start=0, **meta):
        return dict(metadata=dict(benchmark_phase=phase, agent_depth=depth, request_start_ns=start * 10**9,
                                  request_end_ns=(start + 10) * 10**9, root_correlation_id="r", **meta),
                    metrics={k: dict(value=v) for k, v in dict(inter_token_latency=itl, input_sequence_length=1500,
                                                               output_sequence_length=100).items()})
    main = [row(20.0, start=i) for i in range(8)]
    sub = [row(200.0, depth=1, start=30) for _ in range(4)]
    noise = [row(900.0, phase="warmup"), row(900.0, was_cancelled=True), dict(row(900.0), error=dict(type="x"))]
    r = agentx_bench.recount(main + sub + noise, 16)
    assert (r["requests"], r["subagent_requests"], r["first_subagent_s"], r["span_s"]) == (12, 4, 30.0, 40.0), r
    assert r["p90_intvty"] == 5.0 and r["p90_intvty_main_agent"] == 50.0 and r["tput_per_chip_over_span"] == 30.0, r
    assert abs(agentx_bench.percentile([1, 2, 3, 4], 0.9) - 3.7) < 1e-9
    print("selftest: per-record recount OK (subagents count in the P90)")


def tiny_error_selftest(m, export):
    """The tolerated tiny-request no-content error: exempt only on max_tokens <= 2, within the cap, nothing else."""
    msg = ("InvalidInferenceResultError('Invalid inference result: No responses with actual content were received "
           "from the server (only usage/metadata, null/empty data, or [DONE] markers)')")

    def run(errs, n_prof=1000, summary_count=None, etype="InvalidInferenceResultError", records=True):
        summary = [dict(error_details=dict(type=etype, message=msg), count=len(errs) if summary_count is None
                        else summary_count)] if errs else []
        d = export(error_summary=summary, request_error_rate=dict(avg=100.0 * len(errs) / n_prof))
        recs = (n_prof, [dict(type=etype, message=msg, max_tokens=mt, source=("t", 0, None)) for mt in errs])
        return agentx_bench.parse(d, m, 16, recs if records else None)
    cases = {
        "exempt tiny-request error (max_tokens 1)": (run([1]), True),
        "two exempt errors (max_tokens 1, 2)": (run([1, 2]), True),
        "same error on a max_tokens 3 request": (run([3]), False),
        "same error on a request that cannot be tied to the corpus": (run([None]), False),
        "over the cap (6 > max(2, 0.5% of 1000))": (run([1] * 6), False),
        "at the cap (5)": (run([1] * 5), True),
        "over the floor cap (3 > 2 with 100 profiled)": (run([1] * 3, n_prof=100), False),
        "a different error type": (run([1], etype="ServerError"), False),
        "no per-record export": (run([1], records=False), False),
        "summary and per-record counts differ": (run([1], summary_count=2), False),
    }
    for name, (out, want) in cases.items():
        assert out["valid"] is want, (name, out["invalid_reasons"])
    assert run([1])["tolerated_tiny_no_content_errors"] == 1
    # the per-record export ties an error to its request; the corpus lookup is stubbed here
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "profile_export.jsonl"
        rows = [dict(metadata=dict(benchmark_phase="warmup", source_trace_id="a", source_outer_idx=0),
                     error=dict(type="InvalidInferenceResultError", message=msg)),
                dict(metadata=dict(benchmark_phase="profiling", source_trace_id="a", source_outer_idx=3), metrics={}),
                dict(metadata=dict(benchmark_phase="profiling", source_trace_id="a", source_outer_idx=4,
                                   source_inner_idx=1), error=dict(type="InvalidInferenceResultError", message=msg))]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        real = agentx_bench.corpus_max_tokens
        agentx_bench.corpus_max_tokens = lambda mm, wanted: {k: 2 for k in wanted if k == ("a", 4, 1)}
        try:
            n, errs = agentx_bench.profiled_records(f, m)
        finally:
            agentx_bench.corpus_max_tokens = real
        assert n == 2 and len(errs) == 1 and errs[0]["max_tokens"] == 2 and errs[0]["source"] == ("a", 4, 1), errs
    snap = Path(agentx_bench.HF_HOME) / agentx_bench.CORPUS_SNAPSHOT / m["corpus"]["revision"] / m["corpus"]["file"]
    if snap.is_file():   # in the task image: the real corpus (first trace, first request: out 20)
        got = agentx_bench.corpus_max_tokens(m, {("002001296e8a8c38ad9d7cc436d691afc602", 0, None)})
        assert got == {("002001296e8a8c38ad9d7cc436d691afc602", 0, None): 20}, got
    print("selftest: tiny-request no-content exemption OK (", len(cases), "cases )")


def isolation_selftest():
    keys = ["12345", "54321", "11111"]
    assert checks.isolation_verdict(0, keys, " 12345.")["match"] == "exact"
    assert checks.isolation_verdict(0, keys, " 12346.")["match"] == "slip"
    for text in (" 99999.", " 54321.", " 12345 54321"):
        try:
            checks.isolation_verdict(0, keys, text)
        except AssertionError:
            continue
        raise AssertionError(f"isolation verdict accepted {text!r}")


def scope_selftest(root):
    for src, bad in (("import vllm\n", True), ("from sglang.srt import x\n", True), ("import vllmx\n", False),
                     ("def f():\n    from neuronx_distributed_inference.models import m\n", True),
                     ("import importlib\nimportlib.import_module('tensorrt_llm.x')\n", True),
                     ("import neuronx_distributed\n", False), ("# import vllm in a comment\n", False)):
        assert bool(scope.forbidden_imports(src)) == bad, src
    print("selftest: source audit", scope.audit(root))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "f.bin"
        p.write_bytes(bytes(range(256)) * 50000)
        pin = dict(checkpoint="x", manifest_sha256="0", files={"f.bin": dict(bytes=p.stat().st_size,
                                                                             spot=weights.spot_hash(p, p.stat().st_size))})
        weights.verify(pin, tmp)
        p.write_bytes(bytes(range(256)) * 49999 + bytes(256))
        try:
            weights.verify(pin, tmp)
        except AssertionError:
            pass
        else:
            raise AssertionError("weights.verify accepted a changed file")
        # the model-file audit sees a file of the mount that this session holds open and is not pinned
        held = open(p, "rb")
        try:
            pa = weights.ProcAudit(os.getsid(0), Path(tmp) / "audit.json", pin=dict(files={}), mount=tmp, period=60)
            pa.scan()
            assert os.path.realpath(p) in pa.violations, pa.summary()
            pa2 = weights.ProcAudit(os.getsid(0), Path(tmp) / "audit2.json", pin=pin, mount=tmp, period=60)
            pa2.scan()
            assert not pa2.violations, pa2.summary()
        finally:
            held.close()
    print("selftest: import scan, weights verify and model-file audit OK")


if __name__ == "__main__":
    main()
