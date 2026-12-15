"""CPU: bench_pd_chunk_step (plan 70 job 3): the rank flow (`_arm_steps`: warm-up, sessions with a snapshot per fork
depth, per context the profiled quiet step, the held onset runs and the logits, the op split at --op-ctx) on a fake
engine and synthetic system profiles, then the parent's summary (C - S per bucket, the FINAL-2 mix and the frozen
GO / KILL lines, onsets, S vs C first difference, the op split per QSA stage)."""

import json
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_chunk_step as B
from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_prefill as PP

CTXS = [65536, 131072, 262144]
SAVED = 30.0  # ms per QSA region (2 per step: L3, Lmtp) -> 60 ms per step at every bucket

LAYER = (["s.embed..s.embed", "L0.attn_mix..L0.mlp_mix", "L0.moe.ag..L0.out.combine", "L3.attn_mix..L3.mlp_mix",
          "L3.moe.ag..L3.out.combine", "Lmtp.attn_mix..Lmtp.mlp_mix", "lm_head"],
         [["embed"], ["hc_mix"], ["all_gather"], ["hc_mix"], ["all_gather"], ["hc_mix"], ["lm_head_argmax"]])
OP = {"S": (["L3.qsa_proj.w0", "L3.qsa_proj.w1", "L3.qsa_scores.w0", "L3.qsa_select.w0", "L3.qsa_kv",
             "L3.qsa_back_h0.w0", "L3.qsa_back_h1.w0", "L4.gdn"],
            [["qsa_proj"], ["qsa_proj"], ["qsa_scores"], ["qsa_select"], ["qsa_kv"], ["qsa_prefill_back"],
             ["qsa_prefill_back"], ["gdn_prefill"]], [2.0, 2.0, 3.0, 4.0, 1.0, 5.0, 5.0, 6.0]),
      "C": (["L3.qsa_proj", "L3.qsa_scores", "L3.qsa_select", "L3.qsa_back_h0", "L3.qsa_back_h1", "L4.gdn"],
            [["qsa_proj"], ["qsa_scores"], ["qsa_select"], ["qsa_prefill_back"], ["qsa_prefill_back"],
             ["gdn_prefill"]], [3.0, 2.0, 3.0, 4.0, 4.0, 6.0])}


class FakeEng:
    def __init__(self, arm, rank):
        self.arm, self.rank = arm, rank
        self.ecfg = SimpleNamespace(prefill_buckets=(2048,), granularity="layer")
        self.window, self.n_groups, self.tp_rank, self.own = 512, 4, rank % 4, rank // 4
        self.state = SimpleNamespace(pools={"qsa_cache.L3": 0, "qsa_cache.Lmtp": 0, "gdn_ssm.L0": 0})
        self.runs, self.rid, self.warmed, self.snaps, self.released = 0, 0, [], [], 0
        self.live = set()  # fork slots alive (a fork copies its snapshot into a fresh slot)
        self._stages, self._region_cache, self._release, self._templates = {"k": 1}, {"k": 1}, {"k": 1}, {"k": 1}
        self.built_at = []

    def warmup(self, shapes):
        self.warmed += [(s, self.ecfg.granularity) for s in shapes]

    def new_request(self, group, prefix=None):
        self.rid += 1
        if prefix is not None:
            self.live.add(self.rid)
        return SimpleNamespace(rid=self.rid, group=group, seq_len=prefix.depth if prefix else 0,
                               blocks=list(prefix.blocks) if prefix else [], slot=prefix.slot if prefix else None)

    def prefill_windows(self, wins, C=None, advance=True, hold=(), read=True):
        assert len(wins) == 4 and all(len(ws) == 4 and all(len(t) == 512 and r.group == g for r, t in ws)
                                      for g, ws in enumerate(wins))
        if advance:  # a session step: the request grows by the step's rows
            for ws in wins:
                r = ws[0][0]
                assert r.seq_len == ws[0][1][0]  # tokens are positions (the fake corpus)
                r.seq_len += 2048
                r.blocks += list(range(len(r.blocks), len(r.blocks) + 64))
            return None, {}
        assert C in CTXS and all(ws[0][0].seq_len == C - 2048 and ws[0][1][0] == C - 2048 for ws in wins)
        assert len(self.live) == 4, self.live  # one fork per group alive: the previous run's forks released
        self.runs += 1
        env = {n: torch.tensor([float(self.rank), 1.0], dtype=torch.bfloat16) for n in hold}
        if self.arm == "S" and self.runs % 2 == 0:  # the in-context union race, from L3 on
            env["L3.out"] = env["L4.out"] = torch.tensor([float(self.rank), 2.0], dtype=torch.bfloat16)
        env["next_ids"] = env["mtp.next_ids"] = torch.zeros(4, dtype=torch.int64)
        return [[7] * 4 for _ in range(4)], env

    def snapshot(self, r):
        assert r.seq_len % 2048 == 0
        self.snaps.append(r.seq_len)
        return 100 + len(self.snaps)

    def stage_list(self, key):
        self.built_at.append(self.ecfg.granularity)
        return [SimpleNamespace(writes=["L0.out"], kind="gdn"), SimpleNamespace(writes=["L3.q", "L3.out"], kind="qsa"),
                SimpleNamespace(writes=["L4.out", "L4.x"], kind="gdn")]

    def prefill_key(self, C):
        return ("prefill", 1) + (("h2",) if C == 262144 else ())

    def set_granularity(self, g, d):
        self.ecfg.granularity = g

    def release(self, r):
        self.released += 1
        self.live.discard(r.rid)


def _fake_profiled(registry):
    def run(eng, wins, C, reps, root, prog_):
        if eng.ecfg.granularity == "op":
            names, kinds, ms = OP[eng.arm]
        else:
            names, kinds = LAYER
            q = 20.0 + C / 16384 - (SAVED if eng.arm == "C" else 0.0)
            ms = [1.0, 5.0, 4.0, q, 4.0, q, 1.0]
        n = len(names)
        ex, rec, h = [], [], 5_000_000_000
        for i in range(2 * reps):
            t = None
            for k in range(n):
                hl = h + i * 10_000_000_000 + k * 1000
                rec.append((hl, hl, names[k]))
                t = hl / 1e6 + 3.0 if k == 0 else t
                ex.append((t, t + ms[k], ms[k], None))
                t += ms[k] + 0.25
        registry[str(root)] = ex
        wall = sum(ms) + 5.0
        return (dict(sync_wall_ms=[wall] * reps, queued_wall_ms_per_step=wall, queued_launch_ms=1.0,
                     launches=2 * reps * n),
                dict(root=str(root), launches=2 * reps * n, rec=rec, marks=[("queued", 0, 1)], n_regions=n, reps=reps,
                     region_names=names, region_kinds=kinds))
    return run


@pytest.fixture
def bench(tmp_path, monkeypatch):
    import merlin.serving.qwen3_8_flash_next.neuron.engine.profile as prof

    registry = {}
    monkeypatch.setenv("PROBE_TMP_ROOT", str(tmp_path))
    monkeypatch.setattr(PP, "_barrier", lambda: None)
    monkeypatch.setattr(PP, "_profiled_steps", _fake_profiled(registry))
    monkeypatch.setattr(PP, "rows_logits", lambda eng, env, rows, T: torch.ones(len(rows), 8))
    monkeypatch.setattr(B, "_agree", lambda flag: flag)
    monkeypatch.setattr(prof, "export_executions", lambda root: registry[str(root)])
    out = tmp_path / "out"
    out.mkdir()
    return out


def _args(out, arm, **kw):
    import time

    return SimpleNamespace(arm=arm, out=str(out), ctxs=CTXS, reps=4, onset_runs=4, op_ctx=262144, op_arms=["S", "C"],
                           op_reps=2, group_t0=time.time(), op_by_s=kw.pop("op_by_s", 1e9), hb_dir=str(out / "hb"),
                           cores=list(range(16)), **kw)


def _run_arm(out, arm, tests=(), **kw):
    pack = {"sessions": [list(range(262144))] * 4}
    engs = []
    for r in range(16):
        a = _args(out, arm, **kw)
        a._row = dict(rank=r, arm=arm, ctxs=CTXS, core=r, chip=r // 4, self_tests=list(tests), s1="pass",
                      impls=dict(B.ARMS[arm]), construct_s=10.0)
        eng = FakeEng(arm, r)
        B._arm_steps(eng, pack, a, r, lambda m: None, None)
        engs.append(eng)
    return engs


def test_arm_steps_flow(bench):
    eng = _run_arm(bench, "S")[0]
    assert [w[0][2] for w in eng.warmed] == CTXS + [262144] and eng.warmed[-1][1] == "op"
    assert sorted(set(eng.snaps)) == [63488, 129024, 260096] and len(eng.snaps) == 12  # per group and fork depth
    # per context the timing forks and 4 fresh forks per onset run, the op step's forks, then the sessions
    assert eng.released == 3 * 4 + 3 * 4 * 4 + 4 + 4 and not eng.live
    assert eng.built_at[-1] == "op" and not eng._stages and not eng._region_cache and not eng._templates
    d = json.loads((bench / "pd_S_rank0.json").read_text())
    assert d["phase"] == "done" and d["qsa_layers"] == ["L3", "Lmtp"] and d["op_ran"] is True
    assert d["op_stage_kinds"] == ["gdn", "qsa"] and d["onsets"]["65536"]["fresh_forks"] is True
    assert set(d["profiles"]) == {"layer_65536", "layer_131072", "layer_262144", "op_262144"}
    assert all("executions" in p for p in d["profiles"].values())
    o = d["onsets"]["65536"]
    assert o["names"] == ["L0.out", "L3.out", "L4.out", "next_ids", "mtp.next_ids"]
    assert o["vs_run0"] == ["L3.out", None, "L3.out"]
    assert (bench / "pd_S64k_out_g0.pt").is_file() and (bench / "pd_S256k_out_g3.pt").is_file()


def test_summary_go_onsets_and_split(bench):
    _run_arm(bench, "S")
    passed = ["[rank 0] qsa chunk back self-test passed (T 2048 = 4 x 512, shard 0, 4193-block pools): {}",
              "[rank 0] qsa chunk front self-test (rows 2048, window 512, groups 8192, shard 0): {'K_SW': 'pass'}"]
    _run_arm(bench, "C", tests=passed)
    a = _args(bench, "S")
    S = B.summarize(bench, a, {"S": 0, "C": 0})
    json.dumps(S, default=str)
    b = B.brief(S)  # the SUMMARY line (j272: an "op_ran" flag broke it after summary.json was written)
    assert b["verdict"] == "GO" and set(b["arms"]["C"]["steps"]) == {f"layer_{c}" for c in CTXS} | {"op_262144"}
    for C in CTXS:
        d = S["c_vs_s"][str(C)]
        assert d["wall_ms_saved"] == pytest.approx(2 * SAVED) and d["qsa_attn_ms_saved"] == pytest.approx(2 * SAVED)
        assert d["busy_ms_saved"] == pytest.approx(2 * SAVED)
        assert d["first_diff_c_vs_s"]["counts"] == {"equal": 16}
        assert d["outputs"]["rows"] == 16 and d["outputs"]["ids_agree"] == 16
        assert {r["name"] for r in d["region_saved_top"][:2]} == {"L3.attn_mix..L3.mlp_mix",
                                                                  "Lmtp.attn_mix..Lmtp.mlp_mix"}
    assert S["mix"]["complete"] and S["mix"]["wall_ms_saved"] == pytest.approx(2 * SAVED * sum(B.MIX[c] for c in CTXS))
    assert S["verdict"] == "GO" and not S["fails"]
    assert S["arms"]["S"]["onsets"]["131072"]["counts"] == {"L3.out": 32, "equal": 16}
    assert S["arms"]["C"]["onsets"]["131072"]["counts"] == {"equal": 48}
    st = S["arms"]["C"]["self_tests"]
    assert st["chunk_back_passed_ranks"] == 16 and st["chunk_front_passed_ranks"] == 16
    sp_s = S["arms"]["S"]["op_262144"]["qsa_split"]["stage"]
    sp_c = S["arms"]["C"]["op_262144"]["qsa_split"]["stage"]
    assert sp_s["qsa_proj"]["med"] == 4.0 and sp_s["qsa_proj"]["n_regions"] == 2 and sp_s["qsa_kv"]["med"] == 1.0
    assert sp_c["qsa_select"]["med"] == 3.0 and sp_c["qsa_back_h1"]["per_layer_med"] == 2.0
    ts = S["c_vs_s"]["262144"]["op_term_saved"]
    assert ts["qsa_front.proj"] == pytest.approx(1.0) and ts["qsa_back"] == pytest.approx(2.0)
    assert ts["qsa_front.kv"] == pytest.approx(1.0)


def test_summary_kill_lines(bench):
    _run_arm(bench, "S")
    _run_arm(bench, "C", op_by_s=-1.0)  # past the op budget: the op split is skipped on every rank
    d = json.loads((bench / "pd_C_rank5.json").read_text())
    assert d["op_ran"] is False and "op_262144" not in d["profiles"]
    d["s1_error"] = "RuntimeError: qsa chunk back self-test failed"
    (bench / "pd_C_rank5.json").write_text(json.dumps(d))
    S = B.summarize(bench, _args(bench, "S"), {"S": 0, "C": 1})
    assert S["verdict"] == "KILL (self-test failure)" and any("S1 error" in f for f in S["fails"])


def test_verdict_lines():
    assert B.verdict(45.0, True) == "GO" and B.verdict(44.9, True) == "between GO and KILL"
    assert B.verdict(29.9, True).startswith("KILL") and B.verdict(80.0, False).startswith("KILL")
    assert B.verdict(60.0, True, complete=False).startswith("no verdict")
    assert B.mix_saving({65536: 49.0, 131072: 55.4, 262144: 79.8}) == pytest.approx(65.0, abs=0.2)
    assert B.qsa_stage_key("L3.qsa_back_h1.w2", ["L3"]) == "qsa_back_h1" and B.qsa_stage_key("L4.gdn", ["L3"]) is None
    x, y = (torch.tensor([1.0, z], dtype=torch.bfloat16) for z in (-0.0, 0.0))
    assert B.digest(x) == B.digest(x.clone()) and B.digest(x) != B.digest(y)  # the sign bit counts
