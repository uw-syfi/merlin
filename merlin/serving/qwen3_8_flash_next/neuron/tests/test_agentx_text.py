"""CPU: AgentX session text for the prefill bench (plan 69, bench/agentx_text.py): the committed coding pool
reproduces the harness's block offsets, trace prompts from hash ids, disjoint trace sets and sessions, and the
pinned corpus check."""

import json

import numpy as np
import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import agentx_text as X


def test_committed_pool_reproduces_the_harness_probe():
    p = X._read_pool(X.POOL_FILE)  # raises unless the offset rule gives the harness's own check value
    assert len(p["pool"]) > 100_000 and "agentx-harness" in p["versions"]
    blk = X.block_tokens(p["pool"], p["base_seed"], "t0", 5)
    assert blk.shape == (X.BLOCK,) and np.array_equal(blk, X.block_tokens(p["pool"], p["base_seed"], "t0", 5))
    assert not np.array_equal(blk, X.block_tokens(p["pool"], p["base_seed"], "t1", 5))  # hash ids scoped per trace
    q = X.load_pool("/nonexistent-model", python="/nonexistent/python")  # no harness: the committed dump
    assert q["source"].startswith("committed") and np.array_equal(q["pool"], p["pool"])


def _trace(tid, ins, n_sub=1):
    reqs = [dict(t=float(i), type="s", hash_ids=list(range(100 * i, 100 * i + (n + 63) // 64)), **{"in": n})
            for i, n in enumerate(ins)]
    reqs += [dict(t=99.0, type="subagent", requests=n_sub)]
    return dict(id=tid, requests=reqs)


def test_trace_prompt_sessions_and_sets():
    pool = np.arange(10_000, dtype=np.int64)
    t = _trace("b", [70, 300, 130])
    assert X.main_request(t)["in"] == 300
    ids = X.trace_prompt(t, pool, 3)
    hid = X.main_request(t)["hash_ids"]
    assert len(ids) == 300 and np.array_equal(ids[:64], X.block_tokens(pool, 3, "b", hid[0]))
    traces = sorted([_trace(f"t{k:02d}", [200 + 50 * k]) for k in range(10)], key=lambda x: x["id"])
    sets = X.split_sets(traces)
    assert [x["id"] for x in sets["A"]] == [f"t{k:02d}" for k in range(0, 10, 2)]
    assert not {x["id"] for x in sets["A"]} & {x["id"] for x in sets["B"]}
    ss, used = X.sessions(sets["B"], 2, 500, lambda tr: X.trace_prompt(tr, pool, 3))
    assert [len(x) for x in ss] == [500, 500] and not set(used[0]) & set(used[1])
    assert used[0] == ["t01", "t03"]  # 250 + 350 tokens: two traces, the second cut
    with pytest.raises(ValueError, match="fewer than"):
        X.sessions(sets["B"], 4, 2000, lambda tr: X.trace_prompt(tr, pool, 3))


def test_agentx_sessions_refuse_without_the_pinned_corpus(tmp_path):
    with pytest.raises(FileNotFoundError, match="pinned trace corpus"):
        X.agentx_sessions("/m", {"B": (1, 10)}, hf_home=str(tmp_path))
    f = X.traces_file(str(tmp_path))
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(_trace("x", [100])) + "\n")
    with pytest.raises(ValueError, match="sha256"):
        X.agentx_sessions("/m", {"B": (1, 10)}, hf_home=str(tmp_path))
