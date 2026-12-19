"""Plan 106: the decode QSA front's K_F rank split (impl qsa_front_split "rank", `qsa_decode_front_pd.front_select`
split), on CPU (no nki: the kernels are stand-ins that keep K_F's per-program / per-tile structure).

- the split's index maps: interleaved halves, whole sequences per program quarter, `_select_v4`'s tile pairs kept at
  R96 / R64 (and not at R48 / B12), the half rows as a runtime index of h;
- the reassembly: the TP all-gather of the halves is today's "kv" all-gather layout bit for bit, the own slice too;
- `front_select` with the split on four rank threads (TP group of 4, "kv" pairs) against today's on the same inputs,
  with a K_F stand-in whose slot order depends on `_select_v4`'s fallback unit (a tile pair across the two LNC2
  programs; the whole launch below two full tiles): bit for bit at R96 / R64; at R48 the halves' whole-launch
  fallback would differ (why B12 stays unsplit); every other shape keeps today's front;
- the start-up self-test (`ranksplit_self_test`) on the four threads: passes, and catches a broken reassembly;
- the impl: off by default, `ranksplit_active`'s conditions, `decode_front`'s plumbing;
- the K_F entry every launch takes (contiguous te_id / plain, paged, multi-chunk, per-layer clones, the split's
  halves).

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_front_ranksplit.py -q
"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

K = SH.K_SEL
RT = FP.SELECT_TILE_ROWS
OPS = Path(FP.__file__).resolve().parent


@pytest.fixture(autouse=True)
def ks2(monkeypatch):
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


# ------------------------------------------------------------------------------------------ stand-in kernels
def fake_kf_out(q_idx, comp_slot, seq_slots, gid, pos):
    """K_F stand-in [2, R, K] fp32: per row a deterministic function of its query, its sequence's comp_slot rows (via
    seq_slots), its position and the gid table; values sorted descending, except rows whose fallback unit fell back:
    their slot order reversed (the same set, another order: what a fallback changes). The unit is `_select_v4`'s: a
    row fails when q_idx[r, 0, 1] > 2; with >= 2 full tiles per program, tile t of program 0 and tile t of program
    1 fall back together (the sendrecv max), the tails together; below that, the whole launch."""
    R = q_idx.shape[0]
    L = R // seq_slots.shape[0]
    Rp = R // FP.PROGRAMS
    rows = torch.arange(R)
    cs = comp_slot[seq_slots.long()]  # [nseq, NLB, 8, 128]
    key = cs.reshape(cs.shape[0], cs.shape[1], -1).float().sum(1)[:, :K]  # [nseq, K]
    val = key[rows // L] * q_idx[:, 0, :1].float() + pos.float().view(R, 1) * 1e-3 + gid[:K].view(1, K) * 1e-6
    fail = q_idx[:, 0, 1].float() > 2.0
    n_full = Rp // RT
    fb = torch.zeros(R, dtype=torch.bool)
    f = fail.view(FP.PROGRAMS, Rp)
    if n_full >= 2:
        for t in range(n_full):
            if bool(f[:, t * RT:(t + 1) * RT].any()):
                for p in range(FP.PROGRAMS):
                    fb[p * Rp + t * RT:p * Rp + (t + 1) * RT] = True
        if Rp % RT and bool(f[:, n_full * RT:].any()):
            for p in range(FP.PROGRAMS):
                fb[p * Rp + n_full * RT:(p + 1) * Rp] = True
    elif bool(fail.any()):
        fb[:] = True
    v, i = val.sort(dim=1, descending=True, stable=True)
    v = torch.where(fb.view(R, 1), v.flip(1), v)
    i = torch.where(fb.view(R, 1), i.flip(1), i)
    return torch.stack([v, i.float()]).contiguous()


def fake_ks_out(cand, cand_all, pos, gid):
    """K_S stand-in: groups [R, 513] int32, vmask [R, 2052] bf16, sensitive to every bit of both inputs."""
    R = cand.shape[1]
    a = cand_all.contiguous().view(torch.int32)
    o = cand.contiguous().view(torch.int32)
    g = a[0] ^ (a[1] * 3) ^ (a[2] * 5) ^ (a[3] * 7) ^ (o[0] * 11) ^ (o[1] * 13) ^ pos.view(R, 1).to(torch.int32)
    groups = torch.cat([g, pos.view(R, 1).to(torch.int32)], 1)
    vmask = (groups.view(R, K + 1, 1) & 1).expand(R, K + 1, Q.RATIO).reshape(R, (K + 1) * Q.RATIO)
    return groups, vmask.to(torch.bfloat16)


class _Kern:
    def __init__(self, name, fn, log):
        self.name, self.fn, self.log = name, fn, log

    def __getitem__(self, grid):
        assert grid == FP.PROGRAMS

        def call(*args):
            self.log.append((self.name, args[0].shape[0] if self.name.startswith("qsa_dec_front") else None))
            return self.fn(*args)
        return call


def _paged_kf(q_idx, comp, lbt, gid, pos):
    return torch.zeros(2, q_idx.shape[0], K)


def fake_kernels(log):
    out = {}
    for L in (1, 3, 4, 5):
        for base, fn in ((f"qsa_dec_front_contig_te_l{L}_768", fake_kf_out), (f"qsa_dec_front_contig_l{L}", fake_kf_out),
                         (f"qsa_dec_front_l{L}_v4_nosb_768", _paged_kf)):
            for sfx in ("", "_c1", "_q1", "_q2"):
                out[base + sfx] = _Kern(base + sfx, fn, log)
    for ks in ("qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_compact", "qsa_dec_count_emit"):
        for sfx in ("", "_c1", "_q1", "_q2"):
            out[ks + sfx] = _Kern(ks + sfx, fake_ks_out, log)
    return out


# ------------------------------------------------------------------------------------------ 4-rank thread harness
class _Group:
    def __init__(self, n):
        self.n, self.bar, self.buf = n, threading.Barrier(n), [None] * n

    def all_gather(self, i, x):
        self.buf[i] = x
        self.bar.wait()
        out = torch.cat([self.buf[j] for j in range(self.n)], 0)
        self.bar.wait()
        return out


def run_tp4(fn):
    """fn(tp_rank, head, shard, ag_kv, ag_tp) on 4 threads: the TP group (tp_rank = 2 head + shard) and its two
    "kv" pairs (the shards of one KV head). Returns the results by tp_rank."""
    tp, kv = _Group(4), {0: _Group(2), 1: _Group(2)}
    res, err = {}, []

    def run(r):
        h, s = divmod(r, SH.KV_SHARDS)
        try:
            res[r] = fn(r, h, s, lambda x: kv[h].all_gather(s, x), lambda x: tp.all_gather(r, x))
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            tp.bar.abort()
            for g in kv.values():
                g.bar.abort()

    th = [threading.Thread(target=run, args=(r,)) for r in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if err:
        raise err[0]
    return [res[r] for r in range(4)]


def _bits(t):
    t = t.contiguous()
    return t.view({torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(t.dtype, t.dtype))


def _inputs(R, L, seed, fail_rows=(), NLB=64):
    g = torch.Generator().manual_seed(seed)
    nseq = R // L
    q = torch.randn(R, Q.IDX_HEADS, Q.IDX_DIM, generator=g).clamp(-1.9, 1.9).to(torch.bfloat16)
    for r in fail_rows:
        q[r, 0, 1] = 3.0
    pos = torch.empty(R, dtype=torch.int64)
    for b in range(nseq):
        p = 5000 + int(torch.randint(0, 3000, (1,), generator=g))
        pos[b * L:(b + 1) * L] = torch.arange(p, p + L)
    comp_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    shards = []
    for s in range(SH.KV_SHARDS):
        cs = (torch.randn(nseq + 2, NLB, SH.GPB, Q.IDX_DIM, generator=g) * 0.5).to(torch.float8_e4m3fn)
        gid = torch.arange(NLB * SH.GPB * 2, dtype=torch.float32) * 2 + s
        shards.append((cs, gid))
    lbt = torch.zeros(R, NLB, dtype=torch.int32)
    return q, pos, comp_slots, shards, lbt


def _fronts(R, L, fail_rows, monkeypatch, split=True, seed=7, inst=0):
    """today's and the split front on 4 rank threads: per tp_rank (today's 4 outputs, split's 4 outputs, K_F rows)."""
    log = []
    monkeypatch.setattr(FP, "_KERNELS", fake_kernels(log))
    q, pos, comp_slots, shards, lbt = _inputs(R, L, seed, fail_rows)

    def fn(r, h, s, ag_kv, ag_tp):
        cs, gid = shards[s]
        a_ = FP.front_select(q, None, lbt, pos, gid, ag_kv, L=L, comp_slot=cs, comp_slots=comp_slots, cands=True,
                             inst=inst)
        b_ = FP.front_select(q, None, lbt, pos, gid, ag_kv, L=L, comp_slot=cs, comp_slots=comp_slots, cands=True,
                             inst=inst, split=(torch.tensor([r]), torch.tensor([s]), ag_tp) if split else None)
        return a_, b_

    return run_tp4(fn), log


# ------------------------------------------------------------------------------------------ index maps
def test_ranksplit_ok_table():
    assert FP.ranksplit_ok(96, 4) and FP.ranksplit_ok(64, 4)
    for R, L in ((48, 4), (128, 4), (16, 1), (24, 1), (12, 1), (72, 3), (96, 3), (80, 5), (160, 5), (32, 4)):
        assert not FP.ranksplit_ok(R, L), (R, L)
    assert FP.ranksplit_rows((16, 24), 4) == (64, 96)
    assert FP.ranksplit_rows((12, 16, 24), 4) == (64, 96)
    assert FP.ranksplit_rows((12,), 4) == () and FP.ranksplit_rows((16, 24), 1) == ()


@pytest.mark.parametrize("R,L", [(96, 4), (64, 4)])
def test_half_rows_keep_tile_pairs(R, L):
    q, Rp = R // 4, R // 2
    seen = []
    for h in (0, 1):
        rows = FP.split_half_rows(R, h)
        assert rows == FP._half_index(R, torch.tensor([h]), "cpu").tolist()
        seen += rows
        # whole sequences, the half's sequences in the same order
        seqs = FP.split_half_rows(R // L, h)
        assert [r // L for r in rows[::L]] == seqs and all(r // L == rows[i - i % L] // L for i, r in enumerate(rows))
        for p in range(FP.PROGRAMS):  # the half launch's program p = today's program p's quarter h
            prog = rows[p * q:(p + 1) * q]
            assert prog == list(range(p * Rp + h * q, p * Rp + (h + 1) * q))
            for t in range(q // RT):  # its tile t = today's program p tile h q / 8 + t: the same pair
                assert prog[t * RT:(t + 1) * RT] == list(range(p * Rp + (h * q // RT + t) * RT,
                                                               p * Rp + (h * q // RT + t + 1) * RT))
    assert sorted(seen) == list(range(R))


def test_reassemble_is_today_layout():
    g = torch.Generator().manual_seed(3)
    for R in (64, 96):
        full = {s: torch.randn(2, R, K, generator=g) for s in range(SH.KV_SHARDS)}  # shard s's K_F on every row
        want = torch.cat([full[0], full[1]], 0)  # today's "kv" all-gather [2 s + c, R, K]
        halves = [full[s][:, FP.split_half_rows(R, h)] for h in range(2) for s in range(SH.KV_SHARDS)]  # r = 2h + s
        got = FP.split_reassemble(torch.cat(halves, 0), R)
        assert torch.equal(_bits(got), _bits(want))
        for s in range(SH.KV_SHARDS):
            assert torch.equal(_bits(FP.split_own(got, torch.tensor([s]))), _bits(full[s]))


# ------------------------------------------------------------------------------------------ the front, 4 ranks
@pytest.mark.parametrize("R,fail_rows", [(96, (5, 60, 47)), (96, ()), (96, tuple(range(0, 96, 7))),
                                         (64, (3,)), (64, (40, 63)), (64, ())])
def test_split_front_bitwise(R, fail_rows, monkeypatch):
    out, log = _fronts(R, 4, fail_rows, monkeypatch)
    for r, (a_, b_) in enumerate(out):
        assert len(a_) == len(b_) == 4
        for name, x, y in zip(("groups", "vmask", "cand", "cand_all"), a_, b_):
            assert torch.equal(_bits(x), _bits(y)), (R, r, name)
    kf = [n for n, rows in log if n.startswith("qsa_dec_front")]
    assert kf.count("qsa_dec_front_contig_te_l4_768") == 8  # per rank: today's + the split's
    assert sorted({rows for n, rows in log if rows}) == [R // 2, R]


def test_split_r48_would_differ_and_is_not_split(monkeypatch):
    """B12 (R48): the 12-row half programs (1 tile) fall back over the whole launch: forcing the split there
    changes the slot order of rows whose pair did not fail; front_select keeps today's front at R48."""
    log = []
    monkeypatch.setattr(FP, "_KERNELS", fake_kernels(log))
    R, L = 48, 4
    q, pos, comp_slots, shards, lbt = _inputs(R, L, 11, fail_rows=(2,))

    def fn(r, h, s, ag_kv, ag_tp):
        cs, gid = shards[s]
        k_kf = FP.kernel("qsa_dec_front_contig_te_l4_768")[FP.PROGRAMS]
        k_ks = FP.kernel("qsa_dec_count_emit_v4_fori")[FP.PROGRAMS]
        forced = FP._front_split(q, cs, comp_slots, pos, gid, lbt.shape[-1], k_kf, k_ks, torch.tensor([r]),
                                 torch.tensor([s]), ag_tp)
        today = FP.front_select(q, None, lbt, pos, gid, ag_kv, L=L, comp_slot=cs, comp_slots=comp_slots, cands=True)
        kept = FP.front_select(q, None, lbt, pos, gid, ag_kv, L=L, comp_slot=cs, comp_slots=comp_slots, cands=True,
                               split=(torch.tensor([r]), torch.tensor([s]), ag_tp))
        return forced, today, kept

    out = run_tp4(fn)
    assert any(not torch.equal(_bits(f[3]), _bits(t[3])) for f, t, _ in out)
    for _, t, k in out:
        for x, y in zip(t, k):
            assert torch.equal(_bits(x), _bits(y))


@pytest.mark.parametrize("R,L", [(24, 1), (16, 1), (48, 4)])
def test_unsplit_shapes_run_today(R, L, monkeypatch):
    out, log = _fronts(R, L, (1,), monkeypatch)
    assert {rows for n, rows in log if rows} == {R}
    for a_, b_ in out:
        for x, y in zip(a_, b_):
            assert torch.equal(_bits(x), _bits(y))


def test_split_per_layer_clone(monkeypatch):
    out, log = _fronts(96, 4, (9,), monkeypatch, inst=2)
    assert {n for n, rows in log if rows} == {"qsa_dec_front_contig_te_l4_768_q2"}
    for a_, b_ in out:
        for x, y in zip(a_, b_):
            assert torch.equal(_bits(x), _bits(y))


# ------------------------------------------------------------------------------------------ the start-up self-test
def _self_test_pools(nblk=64, C=8192):
    NLB = C // SH.TOK_PER_SB
    comp = torch.zeros(nblk, SH.GPB, Q.IDX_DIM, dtype=torch.float8_e4m3fn)
    cs = torch.zeros(26, NLB, SH.GPB, Q.IDX_DIM, dtype=torch.float8_e4m3fn)
    return dict(comp=comp, comp_slot=cs)


def _run_self_test(monkeypatch, rows=(64, 96)):
    log = []
    monkeypatch.setattr(FP, "_KERNELS", fake_kernels(log))
    pools = _self_test_pools()
    n_local = 8192 // (Q.RATIO * SH.KV_SHARDS)
    lock = threading.Lock()

    def fn(r, h, s, ag_kv, ag_tp):
        with lock:  # one rank fills the shared stand-in pools at a time (as the device's per-rank pools)
            p = {k: v.clone() for k, v in pools.items()}
        return FP.ranksplit_self_test("cpu", n_local, rows, 4, tp_rank=r, kv_shard=s, ag_kv=ag_kv, ag_tp=ag_tp,
                                      log=lambda m: None, cache=p)

    return run_tp4(fn)


def test_self_test_passes(monkeypatch):
    st = _run_self_test(monkeypatch)
    for r, x in enumerate(st):
        assert x["ok"] and x["tp_rank"] == r and x["R64"] == x["R96"] == dict(groups=None, vmask=None, cand=None,
                                                                             cand_all=None)


def test_self_test_catches_a_broken_reassembly(monkeypatch):
    good = FP.split_reassemble

    def bad(gathered, R):
        out = good(gathered, R).clone()
        out[:, [0, 1]] = out[:, [1, 0]]  # two rows swapped
        return out

    monkeypatch.setattr(FP, "split_reassemble", bad)
    with pytest.raises(RuntimeError, match="rank-split self-test failed"):
        _run_self_test(monkeypatch, rows=(96,))


def test_self_test_rejects_unsplit_rows(monkeypatch):
    with pytest.raises(ValueError, match="not a split shape"):
        _run_self_test(monkeypatch, rows=(48,))


# ------------------------------------------------------------------------------------------ flags and plumbing
def _ecfg(**kw):
    base = dict(kv_shards=2, tp=4, impls={"qsa_decode_scores": "fused_pd_v4"}, context_buckets=(16384, 262144),
                decode_buckets=(16, 24))
    return SimpleNamespace(**(base | kw))


def test_ranksplit_active():
    split = {"qsa_decode_scores": "fused_pd_v4", "qsa_front_split": "rank"}
    assert not FP.ranksplit_active(_ecfg())
    assert not FP.ranksplit_active(_ecfg(impls=dict(split, qsa_front_split="off")))
    assert FP.ranksplit_active(_ecfg(impls=split))
    assert not FP.ranksplit_active(_ecfg(impls=split, kv_shards=1))
    assert not FP.ranksplit_active(_ecfg(impls=dict(split, qsa_decode_scores="nki")))
    assert not FP.ranksplit_active(_ecfg(impls=split, context_buckets=(16400,)))  # no comp_slot pools
    with pytest.raises(ValueError, match="KV heads"):
        FP.ranksplit_active(_ecfg(impls=split, tp=8))


def test_decode_front_passes_split_only_when_given(monkeypatch):
    calls = []
    monkeypatch.setattr(SH._FPD, "decode_front_pd", lambda *a, **k: calls.append(sorted(k)) or "pd")
    assert SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", scores_impl="fused_pd_v4") == "pd"
    assert SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", scores_impl="fused_pd_v4", split=("t", "a")) == "pd"
    assert calls == [["ag", "comp_slots", "gid_tab", "inst", "write_impl"],
                     ["ag", "comp_slots", "gid_tab", "inst", "split", "write_impl"]]
    with pytest.raises(ValueError, match="fused_pd"):
        SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", scores_impl="nki", split=("t", "a"))
    with pytest.raises(ValueError, match="origin/main's front"):  # main's front ("fused_pd") has no split
        SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", scores_impl="fused_pd", split=("t", "a"))


def test_program_reads_tp_rank_only_with_the_flag():
    src = (OPS.parent / "engine" / "program.py").read_text()
    assert 'fr = ([f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", bt, "kv_shard", "qsa_gid"]' in src
    assert '+ (["tp_rank"] if self.front_rs else []))' in src
    assert '**({"split": (env["tp_rank"], _ag_tp)} if rs else {}))' in src


# ------------------------------------------------------------------------------------------ K_F entries
def _launch_names(monkeypatch, R, L, comp_dtype=torch.float8_e4m3fn, contig=True, inst=0, split=False):
    log = []
    monkeypatch.setattr(FP, "_KERNELS", fake_kernels(log))
    q, pos, comp_slots, shards, lbt = _inputs(R, L, 5)
    cs, gid = shards[0]
    cs = cs.to(comp_dtype)
    if split:
        run_tp4(lambda r, h, s, ag_kv, ag_tp: FP.front_select(
            q, None, lbt, pos, shards[s][1], ag_kv, L=L, comp_slot=shards[s][0], comp_slots=comp_slots, inst=inst,
            split=(torch.tensor([r]), torch.tensor([s]), ag_tp)))
    elif contig:
        FP.front_select(q, None, lbt, pos, gid, lambda x: torch.cat([x, x], 0), L=L, comp_slot=cs,
                        comp_slots=comp_slots, inst=inst)
    else:
        FP.front_select(q, torch.zeros(8, SH.GPB, Q.IDX_DIM), lbt.repeat(1, 32), pos, gid.repeat(16),
                        lambda x: torch.cat([x, x], 0), L=L, inst=inst)
    return [n for n, rows in log if rows]


def test_kf_launch_names(monkeypatch):
    assert set(_launch_names(monkeypatch, 96, 4)) == {"qsa_dec_front_contig_te_l4_768"}
    assert set(_launch_names(monkeypatch, 24, 1)) == {"qsa_dec_front_contig_te_l1_768"}
    assert set(_launch_names(monkeypatch, 64, 4, comp_dtype=torch.bfloat16)) == {"qsa_dec_front_contig_l4"}
    assert set(_launch_names(monkeypatch, 96, 4, inst=1)) == {"qsa_dec_front_contig_te_l4_768_q1"}
    assert _launch_names(monkeypatch, 160, 5) == ["qsa_dec_front_contig_te_l5_768", "qsa_dec_front_contig_te_l5_768_c1"]
    assert set(_launch_names(monkeypatch, 96, 4, split=True)) == {"qsa_dec_front_contig_te_l4_768"}
    assert set(_launch_names(monkeypatch, 96, 4, contig=False)) == {"qsa_dec_front_l4_v4_nosb_768"}


# ------------------------------------------------------------------------------------------ the bench's --rs-ab summary
def test_bench_rs_summary_verdicts():
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BP

    a = SimpleNamespace(main_b=24, rs_b=16, chain=("block12_fast0",), chain_buckets=(262144,))
    busy = {"262144.rs0.block12_fast0": 78.2, "262144.rs1.block12_fast0": 74.4, "262144.rs0b.block12_fast0": 78.1,
            "262144.rs1b.block12_fast0": 74.3, "262144.b16.rs0.block12_fast0": 61.0,
            "262144.b16.rs1.block12_fast0": 58.7, "262144.b16.rs0b.block12_fast0": 61.1,
            "262144.b16.rs1b.block12_fast0": 58.8}
    T = {k: dict(busy_ms_med=v, wall_ms_med=v + 4, wall_ms_rank0=v + 4, span_ms_med=v + 1, r0_r1_gap_ms_med=1.0,
                 r0_r1_gap_ms_max=1.4, submit_ms_rank0=3.0, ranks_ok=32) for k, v in busy.items()}
    st = dict(ok=True, rows=[64, 96], C=262144, s=40.0, R64={}, R96={})
    suites = dict(equal=True, cmp={"oracle_logits": dict(equal=True, steps=[9, 9])})

    def have(dig=lambda k: ["x", "y"]):
        return [dict(rank=r, qsa_ranksplit_self_test=st, rs_ab=dict(suites=suites),
                     timing={k: dict(ids_digest=dig(k)) for k in busy}) for r in range(BP.WORLD)]
    S = BP.rs_summary(dict(timing=T), have(), a)
    assert S["verdict"] == "GO" and not S["bit_differences"], S
    b24, b16 = S["batches"]["262144.b24"], S["batches"]["262144.b16"]
    assert abs(b24["busy_ms_saved"] - 3.8) < 1e-9 and abs(b16["busy_ms_saved"] - 2.3) < 1e-9
    assert b24["ids_equal"] and b24["in_pred"] and b16["in_pred"]
    S = BP.rs_summary(dict(timing=T), have(lambda k: ["x", "z"] if ".rs1." in k else ["x", "y"]), a)
    assert S["verdict"] == "KILL" and S["bit_differences"]
    T2 = {k: dict(v, busy_ms_med=v["busy_ms_med"] + (1.5 if ".rs1" in k else 0)) for k, v in T.items()}
    assert BP.rs_summary(dict(timing=T2), have(), a)["verdict"] == "KILL"  # B24 saved 2.3 < 2.5


def test_bench_analyze_decode_gap_and_submit():
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BP

    reps, n = 3, 3
    ex, rec, fw = [], [], []
    for s in range(reps):
        t0 = 100.0 * s
        ex += [(t0, t0 + 1.0, 1.0), (t0 + 2.0, t0 + 4.0, 2.0), (t0 + 4.5, t0 + 5.0, 0.5)]
        rec += [(t0 * 1e6, t0 * 1e6, f"r{i}") for i in range(n)]  # (host ns, host ns, region)
        fw.append([("decode", 0.0, 0.7, n), ("sync", 0.8, 0.9, 0)])
    d = dict(profiles={"k": dict(executions=ex, rec=rec, reps=reps, launches=reps * n)},
             timing={"k": dict(fwd=fw, wall_ms=[6.0] * reps)})
    r = BP.analyze_decode(d, "k")
    assert r["r0_r1_gap_ms"] == 1.0 and r["r0_r1_gap_ms_max"] == 1.0 and abs(r["submit_ms"] - 0.7) < 1e-9
    assert r["span_ms"] == 5.0 and r["busy_ms"] == 3.5
