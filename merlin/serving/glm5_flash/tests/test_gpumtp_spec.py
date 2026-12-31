"""gpu-mtp plan 4 stage 3: MTP k = 1 spec iterations on CPU.

1. engine/spec.py's device-side helpers (`accept_toks`, `next_state`) against plain-Python rules: real acceptance
   (d1 == g0), the synthetic override, the committed tokens, the next rows and the KDA slot rotation (= the host mirror
   `host_kslots` and the scheduler's `Seq.kj`).
2. The worker's spec loop (`worker.serve_spec`'s order: plan / launch, plan_spec_next + launch of the next iteration
   before reading this one, read, apply_spec, events) driven against the CPU stub engine's spec model (the stub MTP
   draft is wrong at every third position): real mode emits exactly the plain greedy tokens (EOS inside prompts,
   ignore_eos, max_tokens, cancels, several waves); the /state.spec counters are consistent; zombies are not counted;
   synthetic mode's committed / verify steps is within 2% of AL 1.86 and its device a equals the planned a.

    python3 -m pytest -q tests/test_gpumtp_spec.py
"""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.engine import spec as SP  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler, SynAccept  # noqa: E402
from merlin.serving.glm5_flash.service.stub import StubEngine  # noqa: E402


def t32(x):
    return torch.tensor(x, dtype=torch.int32)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n", [2, 3, 4])
def test_device_helpers(seed, n):
    """c8-mtp plan 1: blocks of n = k + 1 rows (k = 1: the C 128 pair; k = 3: prefix acceptance, ring of 4)."""
    rnd = random.Random(seed + 100 * n)
    k = n - 1
    P = rnd.choice([2, 4, 8])
    g = [rnd.randrange(6) for _ in range(n * P)]
    vids = []
    for i in range(P):
        vids += [rnd.randrange(6)] + [g[n * i + j] if rnd.random() < 0.6 else rnd.randrange(6) for j in range(k)]
    a_in = [rnd.randrange(n) for _ in range(P)]
    for use in (0, 1):
        a, toks = SP.accept_toks(t32(vids), t32(g), t32(a_in), t32([use]), n)
        for i in range(P):
            run = 0
            while run < k and vids[n * i + run + 1] == g[n * i + run]:
                run += 1
            want = a_in[i] if use else run
            assert int(a[i]) == want
            exp = tuple(vids[n * i + r + 1] if r < want else g[n * i + want] for r in range(n))
            assert tuple(toks[n * i:n * i + n].tolist()) == exp
        d = [[rnd.randrange(10) for _ in range(k)] for _ in range(P)]
        st = [rnd.randrange(100, 200) + r for _ in range(P) for r in range(n)]
        kall, kj, kout = [], [], []
        for i in range(P):
            s = i + 1
            ring = tuple(s + 16 * j for j in range(n))  # kda_ring = k + 1
            j = rnd.randrange(n)
            kall.append(ring)
            kj.append(j)
            kout += [ring[(j + 1 + r) % n] for r in range(n)]  # the last row -> the input slot in place
        vn, sn, kin_n, kout_n, info = SP.next_state(a, toks, t32(g), t32(d), t32(st), t32(kout), t32(kall), n)
        for i in range(P):
            ai = int(a[i])
            assert tuple(vn[n * i:n * i + n].tolist()) == (g[n * i + ai],) + tuple(d[i])
            assert tuple(sn[n * i:n * i + n].tolist()) == tuple(st[n * i + r] + ai + 1 for r in range(n))
            nj, ko = SP.host_kslots(kall[i], kj[i], ai)
            assert all(int(kin_n[n * i + r]) == kall[i][nj] == kout[n * i + ai] for r in range(n))
            assert tuple(kout_n[n * i:n * i + n].tolist()) == ko
            assert ko[-1] == kall[i][nj]  # the next last row stores in place
            assert nj == (kj[i] + 1 + ai) % n  # the scheduler's Seq.kj rule
            assert tuple(info[(n + 1) * i:(n + 1) * (i + 1)].tolist()) == (ai,) + tuple(toks[n * i:n * i + n].tolist())


def test_syn_accept_diffusion():
    s = SynAccept(1.86)
    n_tot = 0
    for _ in range(1000):
        a = s.plan_a(False)
        s.settle(1, a + 1, 1, a + 1)
        n_tot += a + 1
    assert abs(n_tot / 1000 - 1.86) < 2e-3


AL = {1: 1.86, 2: 2.52, 3: 3.0}
# (profile, k): the served k = 1 profiles, C32 at k = 3 (c32r1 plan 2: 4 requests x 4 rows in the 16-row
# bucket), C16 / C8 at k = 3 (c16-mtp-r1 / c8-mtp-r1 plan 2: 2 / 1 requests x 4 rows in the 8-row bucket) and
# c8-mtp plan 1's wide k = 3 ladder on R1 (spec_rows 8 .. 64); C1 on two 32-rank replicas at k = 3 ("C1dp", its profile
# before glm-8k1k-c1 plan 4 moved it to the latency layout; plan 2: one request per group, the 8-row bucket's solo form)
PK = [("R1", 1), ("R1", 2), ("C64", 1), ("C32", 1), ("C32", 3), ("C16", 3), ("C8", 3), ("R1", 3), ("C1dp", 3)]
PROFILES = {**S.PROFILES, "C1dp": S.Profile("C1dp", 1, (8,), 1, spec_rows=(8,), mtp_k=3, spec_solo=True)}


def _engine(mode, profile="R1", k=1):
    """c64-mtp plan 1: `profile` picks the spec buckets / row cap (R1: 16 requests = 32 rows per group; C64: 8 = 16);
    c8-mtp plan 1: k drafts (R1 at k 3: spec_rows 8 .. 64)."""
    prof = PROFILES[profile]
    e = S.engine_config(world=32, tp=8, prof=prof)
    rows = (24,) if k == 2 else (8, 16, 32, 64) if (k > 1 and profile == "R1") else e.spec_rows  # (k 2: 8 blocks of 3)
    e = type(e)(**{**e.__dict__, "mtp_k": k, "spec_rows": rows})
    eng = StubEngine(e, 0, 32, log=lambda *a: None)
    eng.step_s = {k_: 0.0 for k_ in eng.step_s}
    spec = {"mode": mode, "al": AL[k]}
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=S.CHUNK, max_rows=prof.rows_per_group or 16, warmed=S.warm_shapes(e),
                          strict=True, on_admit=eng.on_admit, spec=spec)
    return e, eng, sc


def _run(mode, waves, cancel_p=0.0, seed=0, profile="R1", k=1):
    """The worker's spec loop (serve_spec order) over `waves` (lists of add events), one wave after the other."""
    rnd = random.Random(seed)
    e, eng, sc = _engine(mode, profile, k)
    P = max(e.spec_rows) // (k + 1)
    sc.reset_spec_accounting()
    outs: dict[int, list] = {}
    fins: dict[int, str] = {}
    pending = list(waves)
    sc.apply_events(pending.pop(0))
    cur = None
    while True:
        if cur is not None:
            plan, h = cur
            cur = None
        else:
            plan = sc.plan()
            if plan is None:
                if not pending:
                    break
                sc.apply_events(pending.pop(0))
                continue
            h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.spec_launch(plan)
        nxt = None
        if plan.kind == "spec":
            assert plan.shape[1] <= (k + 1) * P and all(len(r) <= P for r in plan.seqs), plan.shape
            np_ = sc.plan_spec_next(plan)
            if np_ is not None:
                nxt = (np_, eng.spec_launch(np_, h))
        toks = sc.apply_tokens(plan, eng.collect(h)) if plan.kind == "prefill" else sc.apply_spec(plan, eng.spec_read(h))
        for rid, t, f in toks:
            assert rid not in fins
            outs.setdefault(rid, []).append(t)
            if f is not None:
                fins[rid] = f
        if cancel_p and plan.kind == "spec" and rnd.random() < cancel_p and sc.by_rid:
            rid = rnd.choice(sorted(sc.by_rid))
            sc.apply_events([("cancel", rid)])
            fins.setdefault(rid, "cancel")
        cur = nxt
    return sc, outs, fins


def _wave(rid0, n, rnd, eos_frac=0.3):
    out = []
    for r in range(rid0, rid0 + n):
        L = rnd.randrange(2, 40)
        p = [rnd.randrange(1000, 140000) for _ in range(L)]
        ignore = rnd.random() > eos_frac
        if not ignore and rnd.random() < 0.7:
            p[rnd.randrange(L)] = S.EOS_IDS[0]
        out.append(("add", r, p, rnd.randrange(1, 60), ignore))
    return out


def _expected(add):
    _, rid, p, mx, ignore = add
    out = []
    L = len(p)
    for k in range(mx):
        t = p[k % L]
        out.append(t)
        if t in S.EOS_IDS and not ignore:
            break
    return out


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("profile,k", PK)
def test_real_mode_equals_greedy(seed, profile, k):
    rnd = random.Random(seed)
    nw = 64 if k == 1 else 16  # k 3: <= 16 requests per replica (spec_rows up to 64 = 16 x 4 per group)
    waves = [_wave(0, nw, rnd), _wave(100, 7, rnd), _wave(200, nw // 2, rnd)]
    sc, outs, fins = _run("real", waves, profile=profile, k=k)
    for w in waves:
        for ev in w:
            assert outs[ev[1]] == _expected(ev), ev[1]
    st = sc.stats
    assert st.spec_verify_steps <= st.spec_committed_tokens <= (k + 1) * st.spec_verify_steps
    assert st.spec_drafted_tokens == k * st.spec_verify_steps
    assert st.spec_committed_tokens == sum(len(v) for v in outs.values())
    assert st.spec_accept_hist[0] > 0 and st.spec_accept_hist[1] > 0
    assert sum(st.spec_accept_hist) == st.spec_verify_steps


@pytest.mark.parametrize("profile,k", PK)
def test_real_mode_cancels(profile, k):
    rnd = random.Random(7)
    nw = 40 if k == 1 else 16
    waves = [_wave(0, nw, rnd), _wave(100, nw, rnd)]
    sc, outs, fins = _run("real", waves, cancel_p=0.05, seed=3, profile=profile, k=k)
    for w in waves:
        for ev in w:
            exp = _expected(ev)
            got = outs.get(ev[1], [])
            assert got == exp[:len(got)], ev[1]
    assert sc.idle()


@pytest.mark.parametrize("profile,k", PK)
def test_synthetic_al(profile, k):
    rnd = random.Random(11)
    waves = []
    for w in range(3):
        wave = []
        for r in range(64 if k == 1 else 16):
            L = rnd.randrange(2, 30)
            wave.append(("add", 1000 * w + r, [rnd.randrange(1000, 140000) for _ in range(L)],
                         rnd.randrange(200, 400), True))
        waves.append(wave)
    sc, outs, fins = _run("synthetic", waves, profile=profile, k=k)
    st = sc.stats
    al = st.spec_committed_tokens / st.spec_verify_steps
    assert abs(al / AL[k] - 1) <= 0.02, al
    assert st.spec_drafted_tokens == k * st.spec_verify_steps
    assert st.spec_committed_tokens == sum(len(v) for v in outs.values())
    for w in waves:
        for ev in w:
            assert len(outs[ev[1]]) == ev[3]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_r_spec_mtp_chain(monkeypatch, n):
    """c8-mtp plan 1: the draft chain of `r_spec_mtp` (tp 1, the MTP pass faked): pass 1 over every row with the
    accepted tokens; d1' = block i's row n i + a greedy id; chained pass j (2 .. k) feeds row n i only (the rest masked
    to slot 0, n_valid 0) with token d'_{j-1}, the previous pass's hz of the selected row, position c - 1 + a + j - 1,
    the request's slot (masked past cmax / dead blocks)."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E

    k = n - 1
    P, D = 3, SP.D
    B = n * P
    cmax = 1000
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(SP.mhc, "final_hidden", lambda streams, w: streams)
    calls = []

    def fake_pass(toks, h, slots, stc, nv, *a, **kw):
        calls.append(dict(toks=toks.tolist(), h=h[:, 0].tolist(), slots=slots.tolist(), pos=stc.tolist(),
                          nv=nv.tolist()))
        p = len(calls)
        ids = toks * 10 + stc + p  # greedy id of each row: a function of its inputs and the pass
        hz = torch.zeros(B, D, dtype=torch.bfloat16)
        hz[:, 0] = (ids % 251).to(torch.bfloat16)
        return hz, ids.float(), ids.to(torch.int32)

    monkeypatch.setattr(SP, "_mtp_pass", fake_pass)
    monkeypatch.setattr(SP, "_group_argmax", lambda vals, ids: ids)
    c1 = [100, 200, 995]  # block 2 runs past cmax in its chain
    st = torch.tensor([c + r for c in c1 for r in range(n)], dtype=torch.int32)
    stc = torch.clamp(st, 0, cmax - 1)
    live = [1, 0, 1]
    nv = torch.tensor([live[i] for i in range(P) for _ in range(n)], dtype=torch.int32)
    slots = torch.tensor([(i + 1) * live[i] for i in range(P) for _ in range(n)], dtype=torch.int32)
    vids = torch.tensor([5 + r for _ in range(P) for r in range(n)], dtype=torch.int32)
    g = torch.tensor([6 + r if r < k - 1 else 50 for _ in range(P) for r in range(n)], dtype=torch.int32)
    a_in = torch.tensor([1, 0, k], dtype=torch.int32)
    streams = torch.arange(B, dtype=torch.float32).view(B, 1).expand(B, D).to(torch.bfloat16)
    lrows = torch.arange(B, dtype=torch.int32)
    for use in (0, 1):
        calls.clear()
        a, toks, d = SP.r_spec_mtp(vids, g, torch.arange(B, dtype=torch.int32), st, stc, nv, slots, a_in,
                                   torch.tensor([use], dtype=torch.int32), streams, None, None, None, None, None,
                                   None, lrows, B, 1024, 1e-5, "auto", n, cmax)
        want_a = a_in.tolist() if use else [k - 1] * P  # vids d_{j+1} = 6 + j = g_j for j < k - 1
        assert a.tolist() == want_a and d.shape == (P, k) and len(calls) == k
        assert calls[0]["toks"] == toks.tolist() and calls[0]["pos"] == stc.tolist()
        ids1 = [t * 10 + p + 1 for t, p in zip(calls[0]["toks"], calls[0]["pos"])]
        for i in range(P):
            ai = want_a[i]
            assert int(d[i, 0]) == ids1[n * i + ai]
        prev_h = [ids1[n * i + want_a[i]] % 251 for i in range(P)]
        for j in range(2, k + 1):
            c = calls[j - 1]
            for i in range(P):
                pos = c1[i] + want_a[i] + j - 1  # st[n i] = c1[i] = c - 1: position c - 1 + a + j - 1
                ok = live[i] and pos < cmax
                r = n * i
                assert c["toks"][r] == int(d[i, j - 2])
                assert c["pos"][r] == min(pos, cmax - 1) and c["nv"][r] == int(ok)
                assert c["slots"][r] == ((i + 1) if ok else 0)
                assert c["h"][r] == float(torch.tensor(prev_h[i], dtype=torch.bfloat16))
                assert all(c["nv"][r + q] == 0 and c["slots"][r + q] == 0 and c["toks"][r + q] == 0
                           and c["pos"][r + q] == 0 for q in range(1, n))
                assert int(d[i, j - 1]) == c["toks"][r] * 10 + c["pos"][r] + j
            prev_h = [(c["toks"][n * i] * 10 + c["pos"][n * i] + j) % 251 for i in range(P)]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_spec_launch_glue_fake_engine(monkeypatch, k):
    """c8-mtp plan 1: `spec.spec_launch` / `spec_read` on a fake one-rank engine (tp 1, world 1, the C8 profile's
    8-row bucket; layers / head / MTP pass faked, collectives identity): a fresh then a pipelined iteration from the
    scheduler's own plans, the KDA (kin, kout[, n]) handed to the layers, the info parsed per block, the next state's
    rows fed into the pipelined launch."""
    from collections import deque

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    n = k + 1
    B = 24 if k == 2 else 8
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E, "r_embed", lambda ids, w, hc: ids.float().view(-1, 1, 1).expand(-1, hc, 4).contiguous())
    monkeypatch.setattr(SP.mhc, "final_hidden", lambda streams, w: streams[:, 0])
    monkeypatch.setattr(SP, "_group_argmax", lambda vals, ids: ids)

    def fake_pass(toks, h, slots, stc, nv, *a, **kw):
        return torch.zeros(toks.shape[0], SP.D, dtype=torch.bfloat16), toks.float(), (toks + 1).to(torch.int32)

    monkeypatch.setattr(SP, "_mtp_pass", fake_pass)
    e = S.engine_config(world=8, tp=8)
    e = type(e)(**{**e.__dict__, "world": 1, "tp": 1, "mtp_k": k, "spec_rows": (B,)})
    seen = {}

    class Eng:
        ecfg, group, tp, tp_rank, world = e, 0, 1, 0, 1
        w_head, wm, mpools = None, None, (None, None, None, None)

        class cfg:
            hc_mult, rms_norm_eps = 4, 1e-5

        _stage: dict = {}

        def _compiled(self, name, fn):
            seen.setdefault("regions", []).append(name)
            return fn

        def _i32(self, x):
            return torch.tensor(x, dtype=torch.int32)

        def _staged(self, key, values):
            return torch.tensor(list(values), dtype=torch.int32)

        def _valid_rows(self, key, sig, build):
            return build().to(torch.float32).view(-1, 1)

        _throttle = staticmethod(lambda pend, out: pend.append(out))

        def _layers(self, streams, kind, meta, pend):
            seen["kslots"] = meta["kslots"]
            seen["keep"] = meta.get("keep_all")
            return streams

        def _launch_head(self, streams, rows, pend):  # greedy = the row's own token + 1 (drafts d_j = y + j accept)
            return (streams[:, 0, 0].to(torch.int32) + 1)

    eng = Eng()
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=S.CHUNK, max_rows=1, spec={"mode": "real", "al": AL[k]})
    sc.apply_events([("add", 1, [1000, 1001, 1002, 1003], 50, True)])
    plan = sc.plan()
    assert plan.kind == "prefill"
    sc.apply_tokens(plan, [7])
    plan = sc.plan()
    assert plan.kind == "spec" and plan.shape[1] == B
    h = SP.spec_launch(eng, plan)
    assert (len(seen["kslots"]) == 2) == (k == 1) and seen["kslots"][0].shape == (B,)
    assert k == 1 or seen["kslots"][2] == n
    plan2 = sc.plan_spec_next(plan)
    h2 = SP.spec_launch(eng, plan2, h)
    info = SP.spec_read(eng, h)
    assert len(info) == 1 and len(info[0]) == B // n and all(len(b) == n + 1 for b in info[0])
    a0, toks = info[0][0][0], info[0][0][1:]
    assert a0 == 1 and toks[1] == 1003 + 1  # the prompt-tail pair: a fixed to 1, commits g1 (= prompt[-1] + 1)
    out = sc.apply_spec(plan, info)
    assert [t for _, t, _ in out] == [1004]
    info2 = SP.spec_read(eng, h2)
    b = info2[0][0]
    # the second iteration verifies (g1 = 1004, d1' ..) at c - 1 = 4: greedy of row r = its token + 1, the fake MTP
    # draft = its input token + 1, so every chained draft equals the greedy: all k drafts accepted
    assert b[0] == k and list(b[1:]) == [1005 + r for r in range(n)], b
    assert [t for _, t, _ in sc.apply_spec(plan2, info2)] == [1005 + r for r in range(n)]
    assert "spec_mtp" + ("" if k == 1 else str(n)) in seen["regions"]
