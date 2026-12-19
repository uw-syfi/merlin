"""CPU: the MTP decode step as one device chain (plan 56 job 2; program.build_chain_stages, Engine._chain_step).

- `chain_accept` (the in-graph acceptance) equals the host rule of Engine.decode_step on random verify ids, drafts,
  short draft lists, forced counts and padded requests, and gives MTP pass 1 the commit's tokens;
- `_renamed` runs a stage over renamed env names;
- the chain's stage list on PD_DECODE_8C (the FP8 checkpoint's config, no weights) is closed: every name it reads is
  made by an earlier stage, is a verify-step input, a chain input (drafts / ndrafts / acc_force / chain.moe_live) or a
  static name the MTP forward reads anyway; pass 2's names never alias pass 1's; the verify and MTP id gathers are
  dropped for the one `chain.out` gather; "step" granularity is one region and "block" keeps every forward's cuts;
- the host side (`_chain_step`) on a copy-oracle stub of the device chain commits exactly what the host-acceptance
  step commits: the MTP protocol self-test passes on it and its tokens equal the host path's.
"""

from __future__ import annotations

import json
import random

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

CHAIN_INPUTS = {"drafts", "ndrafts", "acc_force", "chain.moe_live"}


def host_rule(y, drafts, force):
    if force is not None:
        return max(0, min(force, len(drafts)))
    j = 0
    while j < len(drafts) and drafts[j] == y[j]:
        j += 1
    return j


def test_chain_accept_matches_the_host_rule():
    rnd = random.Random(3)
    for k in (1, 2, 3):
        B = 16
        ys, ds, nds, fs = [], [], [], []
        for b in range(B):
            y = [rnd.randrange(4) for _ in range(k + 1)]
            n = rnd.randrange(k + 1)  # 0 .. k real drafts (0: a padded request)
            d = [y[j] if rnd.random() < 0.6 else rnd.randrange(4) for j in range(n)]
            f = rnd.choice([None, None, rnd.randrange(k + 2)])
            ys.append(y)
            ds.append(d)
            nds.append(n)
            fs.append(f)
        dpad = torch.tensor([(d + [(d or [9])[-1]] * (k - len(d)))[:k] for d in ds], dtype=torch.int32)
        acc, tok = prog.chain_accept(torch.tensor(ys, dtype=torch.int64), dpad, torch.tensor(nds),
                                     torch.tensor([-1 if f is None else f for f in fs]), k)
        for b in range(B):
            a = host_rule(ys[b], ds[b], fs[b])
            assert int(acc[b]) == a, (k, b, ys[b], ds[b], fs[b])
            commit = ds[b][:a] + [ys[b][a]]
            assert tok[b, :a + 1].tolist() == commit  # pass 1's token at row j: the commit's token at position + 1
            assert tok[b, a + 1:].tolist() == ys[b][a + 1:]


def test_renamed_stage():
    def fn(env):
        env["out"] = env["a"] + env["w"]

    st = prog.Stage("s", "k", fn, ("a", "w"), ("out",), "mtp", "attn")
    r = prog._renamed(st, {"a": "p2.a", "out": "p2.out"}, prefix="p2.")
    assert (r.name, r.reads, r.writes) == ("p2.s", ("p2.a", "w"), ("p2.out",))
    env = {"p2.a": 1, "w": 10, "a": 100}
    r.fn(env)
    assert env["p2.out"] == 11 and "out" not in env


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    (d / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


def _weights(cfg):
    layers = {}
    for i in range(cfg.num_hidden_layers):
        lw = {"kind": "qsa" if cfg.is_attention(i) else "gdn"}
        if i in cfg.ple_layer_ids:
            lw["ple"] = {}
        layers[i] = lw
    return {"layers": layers, "mtp": {"kind": "qsa"}}


def _free(stages):
    made, free = set(), []
    for s in stages:
        for r in s.reads:
            if r not in made and r not in free:
                free.append(r)
        made.update(s.writes)
    return set(free)


@pytest.mark.parametrize("k,gdn", [(2, "nki_fused2"), (3, "nki_fused2"), (2, "g1"), (2, "g1+ple_window")])
def test_chain_stage_list_is_closed(cfg, k, gdn):
    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    pw = gdn.endswith("+ple_window")
    gdn = gdn.split("+")[0]
    imp = dict(kw["impls"], gdn_decode=gdn, qsa_decode_scores="fused_pd" if k == 2 else "nki")  # fused_pd: k 0 or 2
    ecfg = EngineConfig(**dict(kw, decode_chain="block", mtp_k=k, impls=imp, ple_window=pw, g1_drop_classic=False))
    w = _weights(cfg)
    L = k + 1
    st = prog.build_chain_stages(ecfg, cfg, w, L)
    ver = prog.build_stages(ecfg, cfg, w, "decode", L)
    mtp = prog.build_mtp_stages(ecfg, cfg, w, "mtp_decode", select_rows=False)
    mtp_static = _free(mtp) - {"mtp.ids", "mtp.hsrc", "positions", "block_tables", "moe_live"}
    assert not (mtp_static & {"ids", "slots", "out_slots", "samp"})
    free = _free(st)
    assert free <= _free(ver) | mtp_static | CHAIN_INPUTS, free - (_free(ver) | mtp_static | CHAIN_INPUTS)
    assert CHAIN_INPUTS <= free
    g1_in = {"g1_slots", "g1_crd", "g1_cwr", "g1_sel"}
    if gdn == "g1":  # G1 (plan 46): the verify's GDN layers read the window / pending pools and the g1_* inputs
        assert g1_in <= free and not any(r.startswith("gdn_conv.") for r in free)
        assert any(r.startswith("gdn_win.") for r in free) and any(r.startswith("gdn_pend.") for r in free)
        pre = _free(prog.build_stages(ecfg, cfg, w, "prefill", 1))  # the prefill hands its taps to the window
        assert any(r.startswith("gdn_win.") for r in pre) and not (g1_in & pre)
    else:
        assert not (g1_in & free)
    assert ("ple_rows" in free) == pw  # the PLE window's committed rows (the synth config has a PLE layer)
    # pass i's names are its own: no stage of pass i >= 2 writes a pass-1 name or another pass's
    names = [s.name for s in st]
    assert len(names) == len(set(names))
    writes = [w_ for s in st for w_ in s.writes]
    assert len(writes) == len(set(writes)), [x for x in writes if writes.count(x) > 1][:5]
    for i in range(2, k + 1):
        p = f"p{i}."
        assert all(all(x.startswith(p) for x in s.writes) for s in st if s.name.startswith(p))
    # one id gather (chain.out) instead of the verify's and each pass's
    assert "next_ids" not in writes and "mtp.next_ids" not in writes and "chain.out" in writes
    assert sum(1 for s in st if s.kind == "mtp_accept") == 1
    # granularities: "step" = one region; "block" cuts at every QSA back / head seg, in stage order
    one = prog.group_regions(st, "step", ("chain.out",))
    assert len(one) == 1 and one[0].outputs == ("chain.out",)
    blk = prog.group_regions(st, "block", ("chain.out",))
    assert [s.name for r in blk for s in r.stages] == names
    assert len(blk) > 13 and len(blk) < 24 + 8 * (k - 1)  # verify 13 + per MTP pass a few; no mid-step wait at k 2
    if k == 2:
        assert len(blk) < 24  # Engine.sync_every: the block-queued chain runs without a mid-step wait
    produced = set()
    for r in blk:
        assert not (set(r.inputs) & (set(writes) - produced)), r.name  # no region reads a later region's output
        produced.update(r.outputs)


def _moe_tag(fn):
    """The v2 instance tag a MoE stage function launches (through `_renamed` / `_world_compute` closures)."""
    import inspect

    cv = dict(inspect.getclosurevars(fn).nonlocals)
    cv.update({k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not p.empty})
    for k in ("fn0", "compute"):
        if k in cv:
            return _moe_tag(cv[k])
    return cv.get("tag")


def test_v2_instances_per_region(cfg):
    """moe_routed "fused_decode_v2" (plan 65 stage 2): every decode-like MoE block launches its own v2 instance,
    i(layer mod 4) for the decoder layers, m1 for MTP pass 1 and m2 for pass 2 (the renamed stages), so no "block"
    region of the chain holds two launches of one qualname. Built on the v2 MoE's pool, the 200M decode root
    PD_DECODE_8C_B16: its front ("fused_pd_v4") takes the (12, 16) buckets' rows, origin/main's "fused_pd" on
    PD_DECODE_8C does not (rows 12 / 24 / 30)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    kw = PROFILES["PD_DECODE_8C_B16"].engine_kwargs()
    imp = dict(kw["impls"], moe_routed=DP.FUSED_V2_IMPL)
    ecfg = EngineConfig(**dict(kw, decode_chain="block", mtp_k=2, impls=imp, decode_buckets=(12, 16)))
    st = prog.build_chain_stages(ecfg, cfg, _weights(cfg), 3)
    tags = {s.name: _moe_tag(s.fn) for s in st if s.kind == "moe_block"}
    n = cfg.num_hidden_layers
    want = {f"L{i}.moe": f"i{i % 4}" for i in range(n)} | {"Lmtp.moe": "m1", "p2.Lmtp.moe": "m2"}
    assert tags == want, (tags, want)
    for r in prog.group_regions(st, "block", ("chain.out",)):
        t = [tags[s.name] for s in r.stages if s.name in tags]
        assert len(t) == len(set(t)), (r.name, t)
    assert all(t in MF.V2_TAGS for t in tags.values())


def test_config_decode_chain():
    e = EngineConfig(**dict(PROFILES["PD_DECODE_8C"].engine_kwargs(), decode_chain="step"))
    assert e.granularity_for("decode_chain") == "step" and e.granularity_for("decode") == "block"
    e = EngineConfig(**dict(PROFILES["PD_DECODE_8C"].engine_kwargs(), decode_chain=None))
    assert e.decode_chain is None and e.granularity_for("decode_chain") == "block"
    with pytest.raises(AssertionError):
        EngineConfig(**dict(PROFILES["PD_DECODE_8C"].engine_kwargs(), decode_chain="step", mtp_k=0))


def _chain_oracle_engine(n_req, chain: bool, miss=7):
    """test_pd_decode's copy-oracle stub engine; chain: decode_step runs `_chain_step`, whose one device forward is
    stubbed by the same oracle (verify ids from the rows' inputs, `chain_accept`, pass 1 on the commit's tokens, pass 2
    at seq_len + acc + 1 from d1), every group's result packed as `chain.out`."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_pd_decode as T

    eng = T._oracle_engine(n_req, miss=miss)
    if not chain:
        return eng
    eng.ecfg.decode_chain = "block"
    eng.ecfg.pad_token = 0
    period, reps, seed = 13, 3, 5
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    prompts = [DP.copy_prompt(period, reps, seed + b, lo=100, hi=200) for b in range(n_req)]

    def orc(b, p):
        return prompts[b][p % period]

    def garbage(p, t):
        return 900 + (7 * p + t) % 50

    def mtp(b, p, t):  # MTP row at position p with token t (the token at p + 1) -> draft for p + 2
        if t != orc(b, p + 1):
            return garbage(p, t)
        return orc(b, p + 2) + (1 if (p + 2) % miss == 3 else 0)

    real_rr, last = eng.run_regions, {}

    def run_regions(key, inputs, keep=False, hold=()):
        if key[0] != prog.CHAIN_PHASE:
            return real_rr(key, inputs, keep, hold)
        last["chain"] = (key, inputs)
        return {}

    real_fin = eng._finish

    def finish(env, name, **kw):
        if name != "chain.out":
            return real_fin(env, name, **kw)
        (_, L), inp = last["chain"]
        B, k = kw["B"], L - 1
        ids, pos = inp["ids"].view(B, L), inp["positions"].view(B, L)
        y = torch.zeros(B, L, dtype=torch.int64)
        for b in range(min(B, n_req)):
            for j in range(L):
                p, t = int(pos[b, j]), int(ids[b, j])
                y[b, j] = orc(b, p + 1) if t == orc(b, p) else garbage(p, t)
        acc, tok = prog.chain_accept(y, inp["drafts"], inp["ndrafts"], inp["acc_force"], k)
        ds = torch.zeros(k, B, dtype=torch.int64)
        for b in range(min(B, n_req)):
            a = int(acc[b])
            m1 = [mtp(b, int(pos[b, j]), int(tok[b, j])) for j in range(L)]
            d, p = m1[a], int(pos[b, 0]) + a + 1
            ds[0, b] = d
            for i in range(1, k):
                d = mtp(b, p, d)
                ds[i, b] = d
                p += 1
        row = torch.cat([y.reshape(-1), acc, ds.reshape(-1)])
        return torch.stack([row, row])  # both groups run identical requests

    eng.run_regions, eng._finish = run_regions, finish
    return eng


def _decode_all(eng, n_req, n_tokens, accept=None):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    reqs = [[eng.new_request(group=g) for _ in range(n_req)] for g in range(2)]
    for i in range(n_req):
        eng.prefill_step([(reqs[g][i], DP.copy_prompt(13, 3, 5 + i, lo=100, hi=200)) for g in range(2)])
    em = [[[] for _ in range(n_req)] for _ in range(2)]
    steps = 0
    while min(len(e) for eg in em for e in eg) < n_tokens:
        out = eng.decode_step(reqs, B=8, accept=accept)
        for g in range(2):
            for b, o in enumerate(out[g]):
                em[g][b] += o
        steps += 1
    state = [[(r.seq_len, r.slot, r.drafts) for r in rs] for rs in reqs]
    return [[e[:n_tokens] for e in eg] for eg in em], steps, state


@pytest.mark.parametrize("n_req", [1, 2])
def test_chain_step_commits_what_the_host_step_commits(n_req):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    host = _decode_all(_chain_oracle_engine(n_req, chain=False), n_req, 30)
    eng = _chain_oracle_engine(n_req, chain=True)
    ch = _decode_all(eng, n_req, 30)
    assert ch[0] == host[0] and ch[1] == host[1]  # same tokens in the same number of steps (same acceptance)
    assert ch[2] == host[2]  # same depth, state slot and next drafts per request
    rep = DP.mtp_self_test(_chain_oracle_engine(n_req, chain=True), n_tokens=20, n_req=n_req, period=13, reps=3,
                           seed=5, log=lambda m: None)
    assert rep["passed"]


def test_chain_step_raises_on_a_device_acceptance_mismatch():
    eng = _chain_oracle_engine(1, chain=True)
    real = eng._finish

    def bad(env, name, **kw):
        t = real(env, name, **kw)
        if name == "chain.out":
            B, L = kw["B"], kw["rows"] // kw["B"]
            t = t.clone()
            t[:, B * L] = (t[:, B * L] + 1) % L  # request 0's device acceptance off by one
        return t

    eng._finish = bad
    with pytest.raises(RuntimeError, match="device acceptance"):
        _decode_all(eng, 1, 6)


def test_prefill_gdn_stage_under_g1_drop_classic(cfg, monkeypatch):
    """--drop-classic: the PD engine's prefill GDN stage (the path of the bench's context build, the MTP self-test and
    its margin oracle: all prefill_step) gives bitwise the same partial output, classic conv / ssm state and G1 window
    rows from the dropped weights (qkvzba / out rebuilt in-graph by decode_pd.g1_classic) as from the full ones, at
    the real rank dims (TP4: 4 key / 12 value heads, hidden 2560)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

    monkeypatch.setattr(G, "fusion_barrier", lambda t: t)  # the torch prefill's NKI copy barriers (exact copies)
    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    ecfg = EngineConfig(**dict(kw, impls=dict(kw["impls"], gdn_decode="g1", gdn_prefill="torch"),
                               g1_drop_classic=True))
    i = next(i for i in range(cfg.num_hidden_layers) if not cfg.is_attention(i))
    L = f"L{i}"
    stage = next(s for s in prog.build_stages(ecfg, cfg, _weights(cfg), "prefill") if s.name == f"{L}.gdn")
    dims = G.gdn_dims(cfg, ecfg.tp)
    gen = torch.Generator().manual_seed(58)

    def rn(*s, sc=1.0):
        return (torch.randn(*s, generator=gen) * sc).bfloat16()

    H, C, VD = dims.hidden, dims.conv_dim, dims.hv * dims.dv
    g = {"qkv": rn(C, H, sc=H ** -0.5), "z": rn(VD, H, sc=H ** -0.5), "b": rn(dims.hv, H, sc=H ** -0.5),
         "a": rn(dims.hv, H, sc=H ** -0.5), "conv": rn(C, 4, sc=0.3), "A_log": torch.rand(dims.hv, generator=gen) + 0.5,
         "dt_bias": torch.randn(dims.hv, generator=gen) * 0.5, "norm": rn(dims.dv) + 1, "out": rn(H, VD, sc=VD ** -0.5)}
    full = G.prepare_gdn_weights(g, "cpu")
    full.update(DP.g1_device_weights(g, dims, "cpu"))
    dropped = DP.g1_drop_classic(dict(full))
    T, S = 64, 3
    x = rn(T, H)
    outs = []
    for w in (full, dropped):
        conv, ssm = G.new_state_pools(S, dims, "cpu", torch.float32)
        win, _ = DP.g1_new_pools(S, dims, ecfg.mtp_k + 1, "cpu", torch.float32)
        env = {f"{L}.ax": x, f"w.{L}.gdn": w, f"gdn_conv.{L}": conv, f"gdn_ssm.{L}": ssm, f"gdn_win.{L}": win,
               "slot": torch.tensor([1]), "n_valid": torch.tensor([50])}
        assert set(stage.reads) <= set(env), sorted(set(stage.reads) - set(env))
        stage.fn(env)
        outs.append((env[f"{L}.ay_part"], conv, ssm, win))
    assert "qkvzba" not in dropped and outs[0][2][1].abs().sum() > 0 and outs[0][3][1].abs().sum() > 0
    for a, b in zip(*outs):
        assert torch.equal(a, b)


def test_mixed_forced_and_exact_acceptance_host_and_chain():
    """accept= with a None count: that request keeps exact acceptance (the runtime's debug "accept": "real" requests
    under synthetic acceptance), the others are forced (here 0: one token per step), on the host step and the chain
    alike."""
    acc = [[None, 0], [None, 0]]
    host = _decode_all(_chain_oracle_engine(2, chain=False), 2, 24, accept=acc)
    ch = _decode_all(_chain_oracle_engine(2, chain=True), 2, 24, accept=acc)
    exact = _decode_all(_chain_oracle_engine(2, chain=False), 2, 24)
    assert host == ch
    assert host[0][0][0] == exact[0][0][0]  # request 0 (exact): the oracle's tokens
    assert host[0][0][1] == exact[0][0][1]  # request 1 (forced 0): the same tokens, one per step
    assert host[1] >= 24 > exact[1]  # forced 0 commits one token per step: >= 24 steps for 24 tokens


def test_chain_step_calls_between_before_its_read():
    """decode_step(between=) on the chain path: called once per step, after the chain's launch and before the host
    reads chain.out (plan 57's async import rounds run there)."""
    eng = _chain_oracle_engine(1, chain=True)
    order = []
    real_fin = eng._finish

    def fin(env, name, **kw):
        if name == "chain.out":
            order.append("read")
        return real_fin(env, name, **kw)

    eng._finish = fin
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    reqs = [[eng.new_request(group=g)] for g in range(2)]
    eng.prefill_step([(reqs[g][0], DP.copy_prompt(13, 3, 5, lo=100, hi=200)) for g in range(2)])
    for _ in range(3):
        eng.decode_step(reqs, B=8, between=lambda: order.append("between"))
    assert order == ["between", "read"] * 3


def test_block_front_cuts_before_every_qsa_front():
    """"block_front": the "block" regions with one more cut before each QSA front (stage order kept); the engine runs
    a verify step at it when its MoE rows are padded (B10: 30 rows per group at tp 4), other steps at the phase's."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine

    def st(name, kind, layer, part="attn", seg=0):
        return prog.Stage(name, kind, None, (), (name,), layer, part, seg)

    stages = [st("s.embed", "embed", "embed", "embed")]
    for i in range(8):
        stages.append(st(f"L{i}.attn_mix", "hc_mix", i))
        if i % 4 == 3:
            stages += [st(f"L{i}.qsa_front", "qsa_nki_front", i), st(f"L{i}.qsa_back", "qsa_nki_back", i, seg=1)]
        else:
            stages.append(st(f"L{i}.gdn", "gdn_decode", i))
        stages.append(st(f"L{i}.moe", "moe", i, "mlp"))
    stages.append(st("lm_head", "lm_head", "final", "final"))
    blk = prog.group_regions(stages, "block", ("lm_head",))
    bf = prog.group_regions(stages, "block_front", ("lm_head",))
    assert [r.name for r in blk] == ["s.embed..L3.qsa_front", "L3.qsa_back..L7.qsa_front", "L7.qsa_back..lm_head"]
    assert [r.name for r in bf] == ["s.embed..L3.attn_mix", "L3.qsa_front", "L3.qsa_back..L7.attn_mix",
                                    "L7.qsa_front", "L7.qsa_back..lm_head"]
    assert [s.name for r in bf for s in r.stages] == [s.name for s in stages]

    eng = SimpleNamespace(ecfg=EngineConfig(**dict(PROFILES["PD_DECODE_8C"].engine_kwargs(), moe_pad_rows=True)))
    eng.lay = prog.layout_of(eng.ecfg)
    g = lambda key, n: Engine.granularity_of(eng, key, n)  # noqa: E731
    assert g(("decode", 3), 30) == "block_front" and g(("decode", 3), 24) == "block"
    assert g(("mtp_decode", 1), 30) == "block" and g(("prefill", 1), 512) == "layer"
    assert g((prog.CHAIN_PHASE, 3), 30) == "block_front" and g((prog.CHAIN_PHASE, 3), 24) == "block"
    eng.ecfg.decode_granularity = "layer"
    assert g(("decode", 3), 30) == "layer"
