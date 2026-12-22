"""CPU: Engine.prefill_windows / _window_inputs host logic (PD_PREFILL_4C's varlen windows) on a device-free engine
shell: per-window inputs, block allocation over consecutive chunks of one request in one step, ngram contexts,
MoE live rows, ids per window and request advance (the forward is a stand-in returning row ids)."""

import importlib.util
import sys
import types
from types import SimpleNamespace

import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:  # CPU host: engine.py imports the runtime module (dropped again below: other tests probe for the real one)
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine, HostPieces  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


def _shell(own=1):
    ecfg = EngineConfig(**dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(65536,)))
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg, e.window, e.n_groups, e.own, e.kv_shards, e.kv_shard = ecfg, cfg, 512, 4, own, 2, 1
    e.world, e.lay, e.dev, e.ple_host, e._hold, e.forwards = 16, prog.layout_of(ecfg), "cpu", None, [], []
    # Engine.__init__'s PLE state (plan 57 Job E, c771d02 / fb750c1): no prefetch prediction, no shared rows
    e.ple_next, e.ple_prefetch_on, e.ple_shared = None, False, None
    e.state = SimpleNamespace(allocs=[Alloc(ecfg, cfg, g) for g in range(4)])
    seen = {}

    def run_regions(key, inputs, keep=False, hold=()):
        seen.update(inputs)
        W = inputs["last_row"].shape[0]
        # next ids [world, W]: group g's rows hold 1000 g + window's last_row (same on its 4 TP ranks)
        ids = torch.stack([torch.tensor([1000 * (r // 4)] * W) + inputs["last_row"] for r in range(16)])
        e._fwd = dict(phase="prefill")
        return {"next_ids": ids}

    e.run_regions = run_regions
    e._finish = lambda env, name, **k: env[name]
    return e, seen


def test_window_step_inputs_and_advance():
    e, seen = _shell(own=1)
    A = [e.state.allocs[g] for g in range(4)]
    r1, r2 = A[1].new_request(), A[1].new_request()
    r0 = A[0].new_request()
    r1.seq_len, r1.ngram_ctx = 64, [5, 6]  # continues at position 64
    t1, t2 = list(range(100, 100 + 700)), [9, 8, 7]
    wins = [[(r0, [1] * 512), None, None, None],
            [(r1, t1[:512]), (r1, t1[512:]), (r2, t2), None],
            [None] * 4, [None] * 4]
    out, env = e.prefill_windows(wins)
    W = 4
    assert seen["positions"].tolist()[:2] == [64, 65] and seen["positions"][512].item() == 64 + 512
    assert seen["positions"][1024].item() == 0 and seen["positions"][1536].item() == 0  # r2 fresh, pad window
    assert seen["seq_end"].tolist() == [64 + 512, 64 + 700, 3, 0] and seen["n_valid"].tolist() == [512, 188, 3, 0]
    assert seen["last_row"].tolist() == [511, 512 + 187, 1024 + 2, 1536]
    assert seen["slot"].tolist() == [r1.slot, r1.slot, r2.slot, 0]
    assert seen["block_table"].shape == (W, 65536 // 64) and seen["ids"].shape == (2048,)
    assert seen["ids"][512:512 + 188].tolist() == t1[512:] and seen["ids"][512 + 188:1024].eq(0).all()
    # the MoE row mask: (group, window)-major
    live = seen["moe_live"].view(4, W, 512)[:, :, 0].tolist()
    assert live == [[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    # blocks for positions [64, 764) of r1 (24 logical blocks) and 1 block of r2; owner-only per shard
    assert len(r1.blocks) == -(-764 // 32) and len(r2.blocks) == 1
    assert out[1] == [1000 + 511, 1000 + 699, 1000 + 1026, None] and out[0][0] == 511 and out[2] == [None] * 4
    assert r1.seq_len == 764 and r1.next_tok == 1000 + 699 and r2.seq_len == 3 and r0.seq_len == 512
    assert r1.ngram_ctx == t1[-2:]
    # a repeat (advance False) rebuilds the same inputs; read False returns the env unread
    before = (r1.seq_len, list(r1.blocks))
    out2, _ = e.prefill_windows([[None] * 4, [(r1, t1[:10]), None, None, None], [None] * 4, [None] * 4],
                                advance=False)
    assert (r1.seq_len, r1.blocks[:len(before[1])]) == (before[0], before[1]) and out2[1][0] == 1000 + 9
    assert seen["positions"][0].item() == 764
    none, env3 = e.prefill_windows([[None] * 4] * 4, advance=False, read=False)
    assert none is None and "next_ids" in env3


def test_window_step_nki_wy_needs_full_continued_windows():
    """gdn_prefill "nki_wy" chains a continued request inside the kernel over contiguous rows: a chunk may only
    continue its request's full previous window (the other impls take any consecutive chunks)."""
    import dataclasses

    import pytest

    for wy in (False, True):
        e, _ = _shell(own=1)  # PD_PREFILL_4C serves nki_wy (plan 48's arm I): the other case sets "nki"
        e.ecfg = dataclasses.replace(e.ecfg, impls=dict(e.ecfg.impls, gdn_prefill="nki_wy" if wy else "nki"))
        A = e.state.allocs[1]
        r1, r2 = A.new_request(), A.new_request()
        ok = [[None] * 4, [(r1, [3] * 512), (r1, [4] * 10), (r2, [5] * 7), None], [None] * 4, [None] * 4]
        e.prefill_windows(ok, advance=False)
        for bad in ([(r1, [3] * 300), (r1, [4] * 10), None, None], [(r1, [3] * 512), (r2, [5] * 7), (r1, [4]), None]):
            wins = [[None] * 4, bad, [None] * 4, [None] * 4]
            if wy:
                with pytest.raises(AssertionError, match="nki_wy"):
                    e.prefill_windows(wins, advance=False)
            else:
                e.prefill_windows(wins, advance=False)


def test_window_step_pd_mtp_inputs_and_drafts():
    """EngineConfig.pd_mtp (profile PD_PREFILL_4C_MTP): the MTP window step follows the target step with the same
    positions / seq_end / last_row / block table and MoE live rows (pad tails out); a chunk's MTP row t takes token
    t + 1: the chunk's next token, then its request's first token in the next window, then follow[rid] (its delta
    continues after the step), else the target step's sampled id of that window read on device (`mtp.fill`: index
    into next_ids [world, W]). Requests whose delta ended get r.drafts = [d1] (the MTP head's id at the window's last
    row); continuing ones []. The head's samp rows carry each window's request sampling (sample_k)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig as EC

    e, seen = _shell(own=1)
    e.ecfg = EC(**dict(PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs(), context_buckets=(65536,)))
    assert e.ecfg.pd_mtp and e.ecfg.sample_k and not e.ecfg.mtp_k
    e.hidden = "L47.out"
    calls = []

    def run_regions(key, inputs, keep=False, hold=()):
        calls.append((key[0], dict(inputs)))
        W = inputs["last_row"].shape[0]
        base = 1000 if key[0] == "prefill" else 5000
        ids = torch.stack([torch.tensor([base * (1 + r // 4)] * W) + inputs["last_row"] for r in range(16)])
        e._fwd = dict(phase=key[0], launch_ms=0.0)
        return {"next_ids" if key[0] == "prefill" else "mtp.next_ids": ids, "L47.out": torch.zeros(1)}

    e.run_regions = run_regions
    A = e.state.allocs[1]
    r1, r2, r3 = A.new_request(), A.new_request(), A.new_request()
    t1, t2, t3 = list(range(100, 100 + 600)), [9, 8, 7], list(range(300, 310))
    wins = [[None] * 4, [(r1, t1[:512]), (r1, t1[512:]), (r2, t2), (r3, t3)], [None] * 4, [None] * 4]
    out, env = e.prefill_windows(wins, follow={r3.rid: 4242}, sampling={r2.rid: (0.7, 20, 0.9, 0.25)})
    (tk, ti), (mk, mi) = calls
    assert (tk, mk) == ("prefill", "mtp_prefill")
    for k in ("positions", "seq_end", "last_row", "block_table", "moe_live"):
        assert torch.equal(ti[k], mi[k]), k
    assert mi["moe_live"].view(4, 4, 512)[1, :, :].sum(-1).tolist() == [512, 88, 3, 10]  # pad tails out
    assert mi["next_ids"] is not None and "mtp.hsrc" in mi
    ids0, fill = mi["mtp.ids0"].view(4, 512), mi["mtp.fill"].view(4, 512)
    assert ids0[0].tolist() == t1[1:512] + [t1[512]]  # continues in window 1
    assert ids0[1, :87].tolist() == t1[513:] and ids0[2, :2].tolist() == [8, 7]
    assert ids0[3, :10].tolist() == t3[1:] + [4242]  # follow: its delta continues after this step
    W = 4
    assert fill.view(-1).ge(0).nonzero().view(-1).tolist() == [512 + 87, 1024 + 2]  # deltas of r1, r2 end here
    assert fill[1, 87].item() == 1 * 4 * W + 1 and fill[2, 2].item() == 1 * 4 * W + 2  # own group 1's row g * tp
    assert torch.equal(ti["samp"], torch.tensor([[0.0] * 4, [0.0] * 4, [0.7, 20.0, 0.9, 0.25], [0.0] * 4]))
    assert r1.drafts == [5000 * 2 + 512 + 87] and r2.drafts == [5000 * 2 + 1024 + 2] and r3.drafts == []
    assert r1.next_tok == 1000 * 2 + 512 + 87 and "mtp.next_ids" in env


def test_window_step_pd_mtp_front_only_key():
    """Plan 81: the MTP window step runs prog.MTP_FRONT_KEY when no request's delta ends in the step (every request's
    last window of the step continues in follow, across every DP group), the bucket's mtp_prefill_key otherwise
    (one ending delta in any group, or a request whose chunk continues inside the step but not after it), and always
    with Engine.mtp_front_only off; the front-only step takes the same MTP inputs, its d1 are discarded (r.drafts
    []) and Engine.mtp_front_steps counts it; queued steps (read False) pick the same way."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig as EC

    assert prog.MTP_FRONT_KEY == ("mtp_prefill", 1, "front")
    e, _ = _shell(own=1)
    e.ecfg = EC(**dict(PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs(), context_buckets=(65536,)))
    e.hidden = "L47.out"
    calls = []

    def run_regions(key, inputs, keep=False, hold=()):
        calls.append((key, dict(inputs)))
        W = inputs["last_row"].shape[0]
        ids = torch.stack([torch.tensor([5000 * (1 + r // 4)] * W) + inputs["last_row"] for r in range(16)])
        e._fwd = dict(phase=key[0], launch_ms=0.0)
        return {"next_ids" if key[0] == "prefill" else "mtp.next_ids": ids, "L47.out": torch.zeros(1)}

    e.run_regions = run_regions
    A0, A1 = e.state.allocs[0], e.state.allocs[1]
    pad = [None] * 4
    cases = []  # (windows, follow, want the front key)
    r0, r1, r2 = A0.new_request(rid=10), A1.new_request(rid=11), A1.new_request(rid=12)  # unique over groups
    cases.append(([[(r0, [1] * 100), None, None, None], [(r1, [2] * 512), (r1, [3] * 512), (r2, [4] * 9), None],
                   pad, pad], {r0.rid: 11, r1.rid: 12, r2.rid: 13}, True))
    cases.append(([[(r0, [1] * 100), None, None, None], [(r1, [2] * 512), (r2, [4] * 9), None, None], pad, pad],
                  {r0.rid: 11, r1.rid: 12}, False))                       # r2's delta ends
    cases.append(([[(r0, [1] * 100), None, None, None], [(r1, [2] * 512), None, None, None], pad, pad],
                  {r1.rid: 12}, False))                                    # r0's (group 0) ends
    cases.append(([pad, [(r1, [2] * 512), (r1, [3] * 512), None, None], pad, pad], {}, False))  # r1 ends in window 1
    for wins, follow, want in cases:
        for on in (True, False):
            e.mtp_front_only, e.mtp_front_steps = on, 0
            calls.clear()
            e.prefill_windows(wins, follow=follow, advance=False)
            (tk, ti), (mk, mi) = calls
            front = want and on
            assert tk == ("prefill", 1) and mk == (prog.MTP_FRONT_KEY if front else ("mtp_prefill", 1)), (want, on)
            assert e.mtp_front_steps == int(front)
            calls.clear()
            e.mtp_front_only = False
            e.prefill_windows(wins, follow=follow, advance=False)
            for k in ("mtp.ids0", "mtp.fill", "positions", "last_row", "block_table"):  # the same MTP inputs
                assert torch.equal(mi[k], calls[1][1][k]), k
            e.mtp_front_only = on
            calls.clear()
            assert e.prefill_windows(wins, follow=follow, advance=False, read=False)[0] is None
            assert calls[1][0] == mk
    e.mtp_front_only, e.mtp_front_steps = True, 0
    wins, follow, _ = cases[0]
    out, env = e.prefill_windows(wins, follow=follow)
    assert r0.drafts == r1.drafts == r2.drafts == [] and e.mtp_front_steps == 1 and "mtp.next_ids" in env
    assert r1.seq_len == 1024 and r2.seq_len == 9


def test_mtp_front_only_self_test(monkeypatch):
    """Plan 81's startup guard (Engine.mtp_front_only_self_test) on the engine shell with a stand-in MTP step that
    writes its cache rows (this rank's KV shard, from the block table) and reads them back into d1: it runs a two-step
    prefill per DP group with the switch off then on (exactly one front-only step, the second run's blocks disjoint
    from the first's, every request released, the switch left on), and passes; a front-only program that loses or
    changes one cache row, or a final step whose d1 differs, raises RuntimeError; off: None, nothing runs."""
    import pytest

    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig as EC

    e, _ = _shell(own=1)
    e.ecfg = EC(**dict(PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs(), context_buckets=(65536,)))
    e.cfg.vocab_size, e.hidden, e.rank = 5000, "L47.out", 5
    A = e.state.allocs
    pool = {n: torch.zeros(e.ecfg.num_blocks, 32, 2) for n in ("k", "v", "raw", "comp")}
    e.state.pools = {"qsa_cache.Lmtp": pool}
    e.new_request = lambda group, rid=None, prefix=None: A[group].new_request(rid)
    e.state.release = lambda r: A[r.group].release(r)
    S, s = e.kv_shards, e.kv_shard
    mode = {"front": "ok", "d1": "ok"}
    keys = []

    def run_regions(key, inputs, keep=False, hold=(), **kw):
        keys.append(key)
        W = inputs["last_row"].shape[0]
        e._fwd = dict(phase=key[0], launch_ms=0.0)
        if key[0] == "prefill":
            ids = torch.stack([torch.tensor([1000] * W) + inputs["last_row"] for r in range(16)])
            return {"next_ids": ids, "L47.out": torch.zeros(1)}
        pos, se, bt, tok = inputs["positions"], inputs["seq_end"], inputs["block_table"], inputs["mtp.ids0"]
        Tw = pos.shape[0] // W
        d1 = torch.zeros(W, dtype=torch.int64)
        for w in range(W):
            for t in range(w * Tw, (w + 1) * Tw):
                p = int(pos[t])
                if p >= int(se[w]) or (p // 32) % S != s:
                    continue
                if key == prog.MTP_FRONT_KEY and mode["front"] == "lose" and p == 40:
                    continue
                b = int(bt[w][(p // 32) // S])
                pool["k"][b, p % 32] = float(tok[t]) + (0.5 if key == prog.MTP_FRONT_KEY and mode["front"] == "bad"
                                                        and p == 45 else 0.0)
                pool["comp"][b, p % 32 // 4] = 1
            if key != prog.MTP_FRONT_KEY:  # d1: reads every cached row of the window's blocks
                d1[w] = int(pool["k"][bt[w].long()].sum()) % 997 + (1 if mode["d1"] == "bad" and key[0] == "mtp_prefill"
                                                                       and len(keys) > 6 else 0)
        return {"mtp.next_ids": torch.stack([d1] * 16), "L47.out": torch.zeros(1)}

    def export_request(r, c0, meta):
        mine = [b // S for b in r.blocks if b % S == s]
        return meta, {"kv.mtp.k": pool["k"][mine].clone(), "kv.mtp.blocks": torch.tensor(mine) * 0}

    e.run_regions, e.export_request = run_regions, export_request
    e.mtp_front_only = False
    assert e.mtp_front_only_self_test() is None and not keys
    e.mtp_front_only, e.mtp_front_steps = True, 0
    free0 = [list(a.free_counts()) for a in A]
    logs = []
    rep = e.mtp_front_only_self_test(log=logs.append)
    assert rep["ok"] and rep["front_steps"] == 1 and rep["disjoint"] and rep["blocks"] == 1024 // 32 // S
    assert len(rep["d1"]) == 4 and all(len(d) == 1 for d in rep["d1"]) and "passed" in logs[0]
    assert keys == [("prefill", 1), ("mtp_prefill", 1)] * 2 + [("prefill", 1), prog.MTP_FRONT_KEY,
                                                               ("prefill", 1), ("mtp_prefill", 1)]
    assert [list(a.free_counts()) for a in A] == free0 and e.mtp_front_only and not any(a.requests for a in A)
    for bad in (dict(front="lose"), dict(front="bad"), dict(d1="bad")):
        mode.update(dict(front="ok", d1="ok") | bad)
        keys.clear()
        with pytest.raises(RuntimeError, match="front-only self-test"):
            e.mtp_front_only_self_test()
        assert e.mtp_front_only and not any(a.requests for a in A), bad


def test_run_regions_region_timeline_and_launch_start():
    """Engine.region_trace (the P/D prefill pool's sampled step): with lag 2 every region records its launch start
    and the end of its call ("R"), and every wait its span ("W", the lagged waits and the tail's); the forward record
    carries the launch start t0 (the pool's input-build time before it). None: nothing recorded."""
    e = Engine.__new__(Engine)
    e.ecfg = SimpleNamespace(granularity_for=lambda phase: "layer")
    e.static_env, e.timing, e.progress, e.launches = {}, None, None, 0
    e.prefill_sync_every, e.sync_every, e.prefill_wait_lag = 1, 1, 2
    names = [f"r{k}" for k in range(5)]
    regs = [prog.Region(n, [], ("x",) if k == 0 else (f"y{k - 1}",), (f"y{k}",),
                        fn=lambda x: (x + 1,)) for k, n in enumerate(names)]
    e.regions = lambda key, g, extra=(): regs
    e._release = {("layer", ("prefill", 1)): [[] for _ in regs]}
    inputs = {"x": torch.zeros(2), "positions": torch.zeros(2), "moe_live": torch.ones(2)}
    for traced in (False, True):
        e.region_trace = [] if traced else None
        t = __import__("time").perf_counter()
        env = e.run_regions(("prefill", 1), inputs)
        assert env["y4"].tolist() == [5.0, 5.0] and e._fwd["t0"] >= t
        if not traced:
            assert e.region_trace is None
            continue
        rs = [ev for ev in e.region_trace if ev[0] == "R"]
        ws = [ev for ev in e.region_trace if ev[0] == "W"]
        assert [ev[3] for ev in rs] == names and [ev[2] for ev in rs] == list(range(5))
        assert all(ev[1] == "prefill" and e._fwd["t0"] <= ev[4] <= ev[5] for ev in rs)
        assert len(ws) == 5 and all(w[2] <= w[3] for w in ws)  # every region waited on once (lag: 3 + the tail's 2)
        assert ws[-1][2] >= rs[-1][5]  # the tail's waits after the last launch


def test_run_regions_and_readback_write_the_flight_record():
    """Engine.flight (service/flight.py, plan 57 Job G'): every region launch (phase, index, name, launches in the
    step), every run_region_list wait (`<phase>:region`) and the readback (`<phase>:readback`) are recorded in the
    rank's flight record, so a rank blocked in either still names them; None records nothing."""
    from merlin.serving.qwen3_8_flash_next.service import flight

    e = Engine.__new__(Engine)
    e.ecfg = SimpleNamespace(granularity_for=lambda phase: "layer")
    e.static_env, e.timing, e.progress, e.launches, e.region_trace = {}, None, None, 0, None
    e.prefill_sync_every, e.sync_every, e.prefill_wait_lag = 1, 1, 2
    e.forwards = []
    regs = [prog.Region(f"r{k}", [], ("x",) if k == 0 else (f"y{k - 1}",), (f"y{k}",),
                        fn=lambda x: (x + 1,)) for k in range(5)]
    e.regions = lambda key, g, extra=(): regs
    e._release = {("layer", ("prefill", 1)): [[] for _ in regs]}
    inputs = {"x": torch.zeros(2), "positions": torch.zeros(2), "moe_live": torch.ones(2)}
    e.flight = None
    e.run_regions(("prefill", 1), inputs)  # no recorder: unchanged
    slot = flight.FlightSlot()
    e.flight = flight.FlightRecorder(slot)
    e.flight.step(9, "prefill")
    env = e.run_regions(("prefill", 1), inputs)
    r = flight.read_slot(slot)
    assert (r["step"], r["launches"], r["phase"], r["k"], r["region"]) == (9, 5, "prefill", 4, "r4")
    assert r["wait"] == "prefill:region" and not r["waiting"] and r["wait_s"] is not None
    ids = e._finish(env, "y4", T=2, C=0)
    r = flight.read_slot(slot)
    assert ids.tolist() == [5.0, 5.0] and r["wait"] == "prefill:readback" and not r["waiting"]
    assert e.forwards[-1]["phase"] == "prefill"


def test_run_regions_runs_host_pieces_between_launches_before_the_drain():
    """Plan 57: a prefill run_regions drains its queue before it returns (the lagged waits, then the tail's), so the
    async export's host work placed after it ran on an idle device. HostPieces `between`: one piece after each region
    launch from region `between_after` (the lag: lag + 1 regions queued) while pieces remain; every piece runs before
    the wait on the last region, and the outputs are unchanged. A plain callable (None) is one piece."""
    e = Engine.__new__(Engine)
    e.ecfg = SimpleNamespace(granularity_for=lambda phase: "layer")
    e.static_env, e.timing, e.progress, e.launches = {}, None, None, 0
    e.prefill_sync_every, e.sync_every, e.prefill_wait_lag = 1, 1, 2
    n = 8
    regs = [prog.Region(f"r{k}", [], ("x",) if k == 0 else (f"y{k - 1}",), (f"y{k}",),
                        fn=lambda x: (x + 1,)) for k in range(n)]
    e.regions = lambda key, g, extra=(): regs
    e._release = {("layer", ("prefill", 1)): [[] for _ in regs]}
    inputs = {"x": torch.zeros(2), "positions": torch.zeros(2), "moe_live": torch.ones(2)}
    e.region_trace = []
    done = []

    def piece():
        done.append(e.launches)  # regions launched so far when the piece runs
        return len(done) < 3

    bw = HostPieces(piece)
    env = e.run_regions(("prefill", 1), inputs, between=bw, between_after=e.prefill_wait_lag)
    assert env[f"y{n - 1}"].tolist() == [float(n)] * 2 and not bw.more and bw.pieces == 3
    assert done == [3, 4, 5]  # after the launches of regions 2, 3, 4 (k >= lag)
    ev = e.region_trace
    bs = [i for i, x in enumerate(ev) if x[0] == "B"]
    ws = [i for i, x in enumerate(ev) if x[0] == "W"]
    assert len(bs) == 3 and bs[-1] < ws[-1] and sum(w > bs[-1] for w in ws) >= 3  # the last waits come after
    last_launch = max(i for i, x in enumerate(ev) if x[0] == "R")
    assert bs[-1] < last_launch  # all pieces ran while regions were still being launched (and queued)
    one = []
    bw1 = HostPieces(lambda: one.append(1))  # a plain callable: one piece
    e.region_trace = None
    e.run_regions(("prefill", 1), inputs, between=bw1, between_after=0)
    assert one == [1] and not bw1.more and bw1.pieces == 1


def test_prefill_windows_defer_ple(monkeypatch):
    """EngineConfig.prefill_defer_ple (the served T4096 prefill pools') defers _ple_inputs + _ple_prefetch until the
    first region reading ple_emb; a non-empty FLASHNEXT_PREFILL_DEFER_PLE overrides the field either way."""
    from types import SimpleNamespace
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as E, program as prog

    cases = ((None, False, False), (None, True, True), ("", True, True), ("1", False, True), ("0", True, False),
             ("0", False, False))
    for var, field, on in cases:
        if var is None:
            monkeypatch.delenv(E.PREFILL_DEFER_PLE_ENV, raising=False)
        else:
            monkeypatch.setenv(E.PREFILL_DEFER_PLE_ENV, var)
        e = E.Engine.__new__(E.Engine)
        e.dev, e.window, e.n_groups, e.own, e.ple_host, e.ple_prefetch_on = torch.device("cpu"), 4, 1, 0, None, True
        e.ple_next = [(0, [1, 2, 3, 4], [0, 0])]
        e.cfg = SimpleNamespace(ngram_size=3, eos_token_id=0, ple_layer_ids=(1,))
        e.ecfg = SimpleNamespace(prefill_buckets=(4,), impls={"gdn_prefill": "nki_wy_fused"}, pad_token=0,
                                 sample_k=0, pd_mtp=False, prefill_defer_ple=field)
        e.ecfg.granularity_for = lambda _: "layer"
        e.granularity_of = lambda key, n: "layer"
        e._held_internal = lambda key, g, hold: ()
        e.prefill_key = lambda C: ("prefill", 4, C)
        e._ctx_bucket = lambda m: 64
        e._block_table_t = lambda r, C: torch.zeros(2, dtype=torch.int64)
        e.window_live = lambda wins: torch.ones(4, dtype=torch.bfloat16)
        e._group_ids = lambda x: [[0]]
        e._finish = lambda env, name, **kw: env[name]
        e.static_env, e.timing, e.progress, e.launches, e._hold, e.forwards = {}, None, None, 0, [], []
        e.prefill_sync_every, e.sync_every, e.prefill_wait_lag = 1, 1, 4
        alloc = SimpleNamespace(ensure_blocks=lambda r, n: None, assert_writable=lambda r, a, b: None,
                                advance=lambda r, tok: None)
        e.state = SimpleNamespace(allocs=[alloc])
        events = []
        e._ple_inputs = lambda toks, ctxs, shared=False: (events.append(("ple", e.launches)),
                                                          {"ple_emb": torch.full((4, 2), 7.0)})[1]
        e._ple_prefetch = lambda nxt, W: events.append(("pf", e.launches, len(nxt), W))
        regs = [
            prog.Region("r0", [], ("ids",), ("y0",), fn=lambda ids: (events.append("r0"), (ids.float(),))[1]),
            prog.Region("r1", [], ("y0",), ("y1",), fn=lambda y0: (events.append("r1"), (y0 + 1,))[1]),
            prog.Region("r2", [], ("y1", "ple_emb"), ("next_ids",),
                        fn=lambda y1, ple_emb: (events.append("r2"), (y1.sum() + ple_emb.sum(),))[1]),
        ]
        e.regions = lambda key, g, extra=(): regs
        e._release = {("layer", ("prefill", 4, 64)): [[], [], []]}
        req = SimpleNamespace(rid=1, group=0, slot=1, seq_len=0, ngram_ctx=[0, 0])
        _, env = e.prefill_windows([[(req, [1, 2, 3, 4])]], C=64)
        assert float(env["next_ids"]) == (1 + 2 + 3 + 4 + 4) + 56.0
        assert e.ple_next is None
        if on:
            assert events == ["r0", "r1", ("ple", 2), ("pf", 2, 1, 1), "r2"], (var, field, events)
        else:
            assert events == [("ple", 0), ("pf", 0, 1, 1), "r0", "r1", "r2"], (var, field, events)
