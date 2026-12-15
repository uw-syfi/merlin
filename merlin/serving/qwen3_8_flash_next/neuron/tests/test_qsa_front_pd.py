"""Plan 58: the fused PD_DECODE_8C QSA decode front (`ops/qsa_decode_front_pd.py`, kernels K_F / K_S in
`ops/qsa_decode_front_pd_nki.py`) against today's chain (`qsa_sharded.decode_front`, select "radix", scores "nki"),
at kv_shards 2. Bitwise everywhere: the new kernels run today's per-element instructions in today's order.

- NKI simulator, both shards, every row class of `seq_inputs` (distinct blocks, repeated blocks: exact ties, the
  all-zero block: all-relu-zero rows, < 512 visible groups, position 0, blocks up to the pool's last, all-SINK
  padding rows), verify rows (L = 3) and MTP pass-2 rows (L = 1), C 16k / 64k / 131k:
    masked values == `qsa_decode_scores`' (premise P1: K_F's 12 moving columns give each column today's result),
    candidates == `qsa_topk512v`'s values and `select_masked4`'s gids of its ids, slot by slot,
    groups / vmask == `select_masked4` + `count_threshold` on those candidates.
- the wrapper end to end: `decode_front_pd` vs `decode_front` on both shards with a real 2-rank all-gather (threads)
  and the simulated kernels: q, gate, groups, valid bit for bit.
- neuronx-cc (task image): every entry compiles at the engine's shapes (24 / 30 / 8 rows, C 131k / 262k, pool 27,500
  blocks) with no out-of-bounds-skipping DMA, and the ablation entries' instruction counts add up to the full K_F's
  (rule D1: the scores-only and select-only variants do all of their half's work); BIRSim of K_F / K_S vs BIRSim of
  today's kernels at 24 x 16k.
- CPU: the row-count table, the gid <-> local id maps, the entries' source-hash qualnames.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_front_pd.py -q
"""

from __future__ import annotations

import re
import shutil
import threading

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v  # noqa: E402

NEURONX_CC = shutil.which("neuronx-cc") is not None
NB_ENGINE = 27500  # PD_DECODE_8C num_blocks
_SIM_LOCK = threading.Lock()


@pytest.fixture(autouse=True)
def ks2():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


def _np(t):
    import ml_dtypes

    if isinstance(t, torch.Tensor):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.contiguous().numpy()
    return t


def _t(a):
    import ml_dtypes

    a = np.asarray(a)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(a))


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch)` on the NKI simulator (one simulation at a time: shard threads)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def call(*args):
            with _SIM_LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            return tuple(_t(o) for o in out) if isinstance(out, (tuple, list)) else _t(out)
        return call


def _pool(nblk, seed=0):
    g = torch.Generator().manual_seed(seed)
    comp = (torch.randn(nblk, 8, 128, generator=g) * 0.5).to(torch.bfloat16)
    comp[5] = 0
    return comp


def _today_scores(q, comp, lbt, pos, gid):
    """`decode_masked_nki`'s column launches of `qsa_decode_scores` (simulated) -> [R, NL]."""
    sc = Sim(DK.qsa_decode_scores)
    parts = []
    for c0 in range(0, lbt.shape[1], SH.SCORES_MAX_NLB):
        c1 = min(lbt.shape[1], c0 + SH.SCORES_MAX_NLB)
        parts.append(sc[2](*SH.decode_scores_args(q, comp, lbt[:, c0:c1], pos, gid[c0 * SH.GPB:c1 * SH.GPB])))
    return torch.cat(parts, -1)


def _today_radix(masked):
    R = masked.shape[0]
    Rp = SH.radix_launch_rows(R)
    x = masked if Rp == R else torch.cat([masked, masked[:1].expand(Rp - R, -1)], 0)
    idx, val = Sim(qsa_topk512v)[2](x.contiguous())
    return val[:R], idx[:R]


def _bits_equal(a, b):
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


# ------------------------------------------------------------------------------------------ simulator, bitwise
@pytest.mark.parametrize("R,L,C,shard", [(24, 3, 16384, 0), (24, 3, 16384, 1), (8, 1, 16384, 1), (30, 3, 16384, 0),
                                         (12, 3, 65536, 1), (4, 1, 65536, 0), (24, 3, 131072, 1),
                                         (36, 3, 16384, 1), (48, 3, 16384, 0), (16, 1, 16384, 1), (12, 1, 16384, 0)])
def test_front_bitwise_sim(R, L, C, shard):
    nblk = 300
    comp = _pool(nblk)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=R + C + shard)
    NL = lbt.shape[1] * SH.GPB                                                 # C / 8 local groups at ks2
    gid = SH.gid_table(2 * NL, shard)  # longer than NL: the kernel reads its first NL entries
    cand, masked = Sim(KF.KF_DBG_ENTRIES[L])[2](q, comp, lbt, gid, pos.to(torch.int32))
    want = _today_scores(q, comp, lbt, pos, gid)
    assert _bits_equal(masked, want), int((masked != want).sum())               # P1
    lv, li = _today_radix(want)
    assert _bits_equal(cand[0], lv)
    assert torch.equal(cand[1], FP.lgid_of(li, shard))
    groups, vmask = Sim(KF.qsa_dec_count_emit)[2](cand, torch.cat([cand, cand], 0), pos.to(torch.int32), gid)
    gs, vs = SH.select_masked4(want.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]),
                               lambda x, k: (lv.view(R, 1, -1), li.view(R, 1, -1)), SH._ag_repeat, SH.count_threshold)
    assert torch.equal(groups, gs.view(R, -1).to(torch.int32))
    assert _bits_equal(vmask, vs.view(R, -1).to(torch.bfloat16))


def test_l1_entry_on_l3_rows_sim():
    """R = 12 is B4's verify (L = 3 layout) and B12's MTP pass 2 (L = 1): K_F at L = 1 on the L = 3 layout gives the
    L = 3 entry's candidates and masked values bit for bit (each row reads its own copy of its sequence's table)."""
    R, C, nblk = 12, 16384, 300
    comp = _pool(nblk, seed=8)
    q, lbt, pos = FP.seq_inputs(R, 3, C, nblk, seed=13)
    gid = SH.gid_table(lbt.shape[1] * SH.GPB, 1)
    c3, m3 = Sim(KF.KF_DBG_ENTRIES[3])[2](q, comp, lbt, gid, pos.to(torch.int32))
    c1, m1 = Sim(KF.KF_DBG_ENTRIES[1])[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert _bits_equal(m1, m3) and _bits_equal(c1, c3)


def test_count_emit_two_shards_sim():
    """K_S on two different shards' candidates (rank 0's and rank 1's K_F outputs): each rank's groups / vmask ==
    `select_masked4` with the real 2-rank all-gather; the shard-1-owned open groups' tails only on shard 1."""
    R, L, C, nblk = 24, 3, 16384, 300
    comp = _pool(nblk, seed=3)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=5)
    NL = lbt.shape[1] * SH.GPB
    kf = Sim(KF.KF_ENTRIES[L])
    gids = [SH.gid_table(NL, s) for s in (0, 1)]
    lbts = [lbt, torch.roll(lbt, 7, dims=1)]                                     # different blocks per shard
    cands = [kf[2](q, comp, lbts[s], gids[s], pos.to(torch.int32)) for s in (0, 1)]
    allc = torch.cat(cands, 0)
    ks = Sim(KF.qsa_dec_count_emit)
    masked = [_today_scores(q, comp, lbts[s], pos, gids[s]) for s in (0, 1)]
    radix = [_today_radix(m) for m in masked]
    for s in (0, 1):
        groups, vmask = ks[2](cands[s], allc, pos.to(torch.int32), gids[s])

        def ag(x, s=s):  # the real 2-rank all-gather of select_masked4's [lv, lgid] stack: rank 1 - s's radix output
            lv_o, li_o = radix[1 - s]
            other = torch.stack([lv_o.view(R, 1, -1), FP.lgid_of(li_o, 1 - s).view(R, 1, -1)], dim=-1)
            assert other.shape == x.shape, (other.shape, x.shape)
            return torch.cat([x, other] if s == 0 else [other, x], 0)

        lv, li = radix[s]
        gs, vs = SH.select_masked4(masked[s].view(R, 1, NL), pos.view(R, 1), torch.tensor([s]),
                                   lambda x, k: (lv.view(R, 1, -1), li.view(R, 1, -1)), ag, SH.count_threshold)
        assert torch.equal(groups, gs.view(R, -1).to(torch.int32)), s
        assert _bits_equal(vmask, vs.view(R, -1).to(torch.bfloat16)), s


# ------------------------------------------------------------------------------------------ wrapper end to end
class _Group:
    def __init__(self, n):
        self.n, self.bar, self.buf = n, threading.Barrier(n), [None] * n

    def all_gather(self, s, x):
        self.buf[s] = x
        self.bar.wait()
        out = torch.cat([self.buf[i] for i in range(self.n)], 0)
        self.bar.wait()
        return out


def _run2(fn):
    g, res, err = _Group(2), {}, []

    def run(s):
        try:
            res[s] = fn(s, lambda x: g.all_gather(s, x))
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            g.bar.abort()

    th = [threading.Thread(target=run, args=(s,)) for s in (0, 1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if err:
        raise err[0]
    return [res[0], res[1]]


@pytest.mark.parametrize("R,L", [(12, 3), (4, 1)])
def test_decode_front_pd_end_to_end(R, L, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import random_qsa_weights

    monkeypatch.setattr(FP, "_KERNELS", {n: Sim(getattr(KF, n)) for n in FP.ENTRIES})
    monkeypatch.setattr(SH, "_DECODE_NKI", {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v)})
    monkeypatch.setattr(SH, "_COUNT_NKI", {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS})
    C, nblk = 16384, 600
    w = random_qsa_weights(seed=2)
    ranks = [Q.shard_qsa_weights(w, r, 4) for r in range(2)]
    tab = Q.make_rope_table(C + 64)
    q_, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=9, cls=("gauss", "ties", "few", "pad"))
    x = (torch.randn(R, 2560, generator=torch.Generator().manual_seed(4)) * 0.5).to(torch.bfloat16)
    caches = []
    for s in (0, 1):
        c = Q.new_cache(nblk, 1)
        c["comp"].copy_(_pool(nblk, seed=11 + s))
        raw = torch.randn(c["raw"].shape, generator=torch.Generator().manual_seed(20 + s))
        c["raw"].copy_(raw.to(c["raw"].dtype))
        caches.append(c)
    lbts = [lbt, torch.roll(lbt, 3, dims=1)]

    def run(fused):
        def body(s, ag):
            cache = {k: v.clone() for k, v in caches[s].items()}
            args = (x, ranks[s], cache, tab, pos, lbts[s], torch.tensor([s]))
            kw = dict(ag=ag, gid_tab=SH.gid_table(C // 8 * 2, s))
            if fused:
                return FP.decode_front_pd(*args, **kw)
            return SH.decode_front(*args, **kw, select_impl="radix", scores_impl="nki")
        return _run2(body)

    new, old = run(True), run(False)
    for s in (0, 1):
        for a, b, what in zip(new[s], old[s], ("q", "gate", "groups", "valid")):
            b = b.to(torch.bfloat16) if what == "valid" else b
            assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
            assert _bits_equal(a, b), (s, what)


@pytest.mark.parametrize("rows", [48, 36])
def test_engine_self_test_b16_b12(rows, monkeypatch):
    """The engine's start-up check at B16 / B12 (Engine.decode_test_rows: max bucket x 3): `decode_self_test` at
    kv_shards 2 on the simulated kernels, the attention partials on seeded draws at `rows` rows and the fused front
    (`front_pd_self_test`: verify rows `rows` at L = 3, MTP pass-2 rows `rows` / 3 at L = 1) bitwise against today's
    chain, on one layer's empty pools (left zero)."""
    monkeypatch.setattr(FP, "_KERNELS", {n: Sim(getattr(KF, n)) for n in FP.ENTRIES})
    monkeypatch.setattr(SH, "_DECODE_NKI", {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v),
                                            "attn": Sim(DK.qsa_decode_attn)})
    monkeypatch.setattr(SH, "_COUNT_NKI", {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS})
    monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())
    pools = Q.new_cache(300, 1)
    stats = SH.decode_self_test("cpu", 2048, rows=rows, log=lambda *a: None, cache=pools, draws=2)
    assert stats["attn_draws"] == 2 + len(SH.ATTN_REGRESSION) and stats["attn_draws_rel"] <= 2e-3
    fp = stats["front_pd"]
    for R in (rows, rows // 3):
        for s in (0, 1):
            assert all(v is None for v in fp[f"R{R}_s{s}"].values()), (R, s, fp)
    assert not any(bool(t.any()) for t in pools.values())


@pytest.mark.parametrize("R,L", [(12, 3)])
def test_decode_front_delegates(R, L, monkeypatch):
    """`decode_front(..., scores_impl="fused_pd")` is `decode_front_pd` (the engine's switch)."""
    calls = []
    monkeypatch.setattr(SH._FPD, "decode_front_pd", lambda *a, **k: calls.append((len(a), sorted(k))) or "pd")
    out = SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", select_impl="radix", scores_impl="fused_pd")
    assert out == "pd" and calls == [(7, ["ag", "gid_tab"])]


def test_config_fused_pd():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    imp = dict(kw["impls"], qsa_decode_scores="fused_pd")
    cfg = EngineConfig(**dict(kw, impls=imp))
    assert cfg.sharded_decode_kernels
    for b in ((8, 10), (4,), (12, 16), (4, 8, 12, 16)):
        EngineConfig(**{**kw, "impls": imp, "decode_buckets": b})
    for bad in (dict(decode_buckets=(20,)), dict(decode_buckets=(6,)),
                dict(impls=dict(imp, qsa_decode_attn="torch_sparse")),
                dict(context_buckets=(16384, 98304))):
        with pytest.raises(ValueError):
            EngineConfig(**{**kw, "impls": imp, **bad})


# ------------------------------------------------------------------------------------------ CPU
def test_rows_per_seq():
    rows = (12, 24, 30, 36, 48, 4, 8, 10, 16)
    try:
        assert [FP.rows_per_seq(r) for r in rows] == [1, 3, 3, 3, 3, 1, 1, 1, 1]  # static: 12 in both -> L = 1
        for r in (20, 32, 6):
            with pytest.raises(ValueError):
                FP.rows_per_seq(r)
        assert set(FP.ROWS_L3) & set(FP.ROWS_L1) == {12}
        FP.configure_rows((4, 8), 3)          # no B12: B4's verify keeps L = 3
        assert [FP.rows_per_seq(r) for r in rows] == [3, 3, 3, 3, 3, 1, 1, 1, 1]
        FP.configure_rows((4, 8, 12, 16), 3)  # B4 verify and B12 pass 2 share 12 rows: L = 1 (exact for both)
        assert [FP.rows_per_seq(r) for r in rows] == [1, 3, 3, 3, 3, 1, 1, 1, 1]
        FP.configure_rows((12, 16), 3)
        assert FP.rows_per_seq(12) == 1 and FP.rows_per_seq(48) == 3
    finally:
        FP.configure_rows(None, None)


def test_gid_maps():
    li = torch.arange(32768, dtype=torch.int32)
    for s in (0, 1):
        g = FP.lgid_of(li, s)
        assert torch.equal(g.long(), SH.local_group_ids(32768, torch.tensor([s]), "cpu"))
        assert torch.equal(FP.local_of(g).long(), li.long())
        assert torch.equal(SH.gid_to_local(g)[0], li.long())


def test_source_hash_qualnames():
    h = FP.source_hash()
    assert re.fullmatch(r"[0-9a-f]{10}", h)
    if FP._KERNELS:
        assert all(getattr(KF, n).__qualname__ == f"{n}_{h}" for n in FP.ENTRIES)


def test_seq_inputs_layout():
    q, lbt, pos = FP.seq_inputs(24, 3, 16384, 300, seed=1)
    for b in range(8):
        assert all(torch.equal(lbt[3 * b], lbt[3 * b + j]) for j in (1, 2))
    assert int(pos.max()) < 16384 and int(pos.min()) >= 0
    assert bool((lbt[18:21] == 1).all()) and bool((pos[18:21] == 0).all())      # the padding sequence (class 6)


# ------------------------------------------------------------------------------------------ neuronx-cc
def _compile(fn, args, tmp_path, monkeypatch, sim=False):
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    kw = {} if sim else {"_executor": lambda *a, **k: None}
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=sim, artifacts_dir=str(tmp_path),
                                 **kw)
    out = k[2](*[_np(a) for a in args])
    stats = tmp_path / "nc00/sg00/instruction_stats.txt"
    assert stats.is_file(), sorted(p.name for p in tmp_path.rglob("*"))[:40]
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, f"{fn.__name__}: {mlir.count('oob_is_err=false')} DMAs skip OOB"
    assert mlir.count("oob_is_err=true") > 0, fn.__name__
    return out, _opcounts(stats.read_text())


def _opcounts(text):
    out = {}
    for name, n in re.findall(r"│\s*([A-Z_0-9()x]+)\s*│\s*(\d+)\s*│", text):
        out[name] = out.get(name, 0) + int(n)
    return out


def _kf_args(R, C, seed=0):
    g = torch.Generator().manual_seed(seed)
    NLB = C // SH.TOK_PER_SB
    return [torch.randn(R, 4, 128, generator=g).to(torch.bfloat16),
            torch.zeros(NB_ENGINE, 8, 128, dtype=torch.bfloat16),
            torch.randint(2, NB_ENGINE, (R, NLB), generator=g, dtype=torch.int32), SH.gid_table(32768, 1),
            torch.randint(0, C, (R,), generator=g).to(torch.int32)]


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [("qsa_dec_front_l3", 24, 131072), ("qsa_dec_front_l3", 24, 262144),
                                      ("qsa_dec_front_l3", 30, 262144), ("qsa_dec_front_l3", 12, 16384),
                                      ("qsa_dec_front_l1", 8, 262144), ("qsa_dec_front_l1", 10, 131072),
                                      ("qsa_dec_front_l3_dbg", 24, 262144), ("qsa_dec_front_l1_dbg", 8, 262144),
                                      ("qsa_dec_front_l3", 48, 262144), ("qsa_dec_front_l3", 36, 131072),
                                      ("qsa_dec_front_l3_dbg", 48, 262144), ("qsa_dec_front_l1", 16, 262144),
                                      ("qsa_dec_front_l1", 12, 131072)])
def test_kf_compiles(name, R, C, tmp_path, monkeypatch):
    _compile(getattr(KF, name), _kf_args(R, C), tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("R", [24, 30, 8, 4, 36, 48, 12, 16])
def test_ks_compiles(R, tmp_path, monkeypatch):
    cand = torch.randn(2, R, 512)
    _compile(KF.qsa_dec_count_emit, [cand, torch.cat([cand, cand]), torch.randint(0, 262144, (R,)).to(torch.int32),
                                     SH.gid_table(32768, 1)], tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
def test_ablations_add_up(tmp_path, monkeypatch):
    """Rule D1: the scores-only (N1a) and select-only (N1b) ablations together issue the full K_F's compute
    instructions (each writes a live sink, so the compiler drops none of its half)."""
    R, C = 24, 131072
    args = _kf_args(R, C)
    counts = {}
    for name, a in (("qsa_dec_front_l3", args), ("qsa_dec_front_l3_scores", args),
                    ("qsa_dec_front_sel", [torch.randn(R, C // 8), args[3]])):
        d = tmp_path / name
        d.mkdir()
        counts[name] = _compile(getattr(KF, name), a, d, monkeypatch)[1]
    full, sc, sel = (counts[n] for n in ("qsa_dec_front_l3", "qsa_dec_front_l3_scores", "qsa_dec_front_sel"))
    for op in ("MATMUL", "TENSOR_TENSOR", "TENSOR_SCALAR", "TENSOR_REDUCE", "COPY", "CAST"):
        assert sc.get(op, 0) + sel.get(op, 0) == full.get(op, 0), (op, sc.get(op), sel.get(op), full.get(op))
    assert sc["MATMUL"] >= 1024 and sel["MATMUL"] > 0


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("R,L", [(24, 3), (8, 1)])
def test_birsim_vs_today(R, L, tmp_path, monkeypatch):
    """BIRSim (the compiled instruction stream) of K_F / K_S vs BIRSim of today's three kernels, 16k, shard 1."""
    C, nblk, shard = 16384, 300, 1
    comp = _pool(nblk)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=2)
    NL = lbt.shape[1] * SH.GPB
    gid = SH.gid_table(32768, shard)
    n = iter(range(100))

    def bir(fn, args):
        d = tmp_path / f"b{next(n)}"
        d.mkdir()
        return _compile(fn, args, d, monkeypatch, sim=True)[0]

    cand, masked = (_t(o) for o in bir(KF.KF_DBG_ENTRIES[L], [q, comp, lbt, gid, pos.to(torch.int32)]))
    want = _t(bir(DK.qsa_decode_scores, list(SH.decode_scores_args(q, comp, lbt, pos, gid[:NL]))))
    assert _bits_equal(masked, want)
    Rp = SH.radix_launch_rows(R)
    x = want if Rp == R else torch.cat([want, want[:1].expand(Rp - R, -1)], 0)
    idx, val = (_t(o)[:R] for o in bir(qsa_topk512v, [x.contiguous()]))
    assert _bits_equal(cand[0], val) and torch.equal(cand[1], FP.lgid_of(idx, shard))
    groups, vmask = (_t(o) for o in bir(KF.qsa_dec_count_emit, [cand, torch.cat([cand, cand]), pos.to(torch.int32),
                                                                 gid]))
    gs, vs = SH.select_masked4(want.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]),
                               lambda x, k: (val.view(R, 1, -1), idx.view(R, 1, -1)), SH._ag_repeat,
                               SH.count_threshold)
    assert torch.equal(groups, gs.view(R, -1).to(torch.int32)) and _bits_equal(vmask, vs.view(R, -1).to(torch.bfloat16))
