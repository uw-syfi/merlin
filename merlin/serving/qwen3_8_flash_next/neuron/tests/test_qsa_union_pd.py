"""The P/D prefill engine's union back (`ops/qsa_union_pd_nki.py`, `ops/qsa_union_pd.py`; plan 45) in the NKI CPU
simulator, at the engine's per-rank layout (TP4, kv_shards 2: 12 Q heads per KV head, C / 8 local groups) and at
kv_shards 4:

- `qsa_union_prep_pd` vs a numpy reference: per 10-row tile the union of the rows' selected groups (each group once,
  words = the rows' bits, sorted by word), group rows from the block table, PADROW / word-0 padding past the union,
  the union sizes; empty unions, the largest union (10 disjoint 513-group sets), partial and empty last tiles;
- `qsa_union_plan_pd` vs a python model of the flat trip streams at KT 1024 / 2048: program p runs tiles p, p + 2,
  ... in order, max(ceil(U / (128 NSUB)), 1) trips per tile, keep 0 on a tile's first trip, the o / m / l row on its
  last, positions past the stream on the last tile's padding trip; recG in DMA-batching order; the V tiles (the
  rows' bits times the causal cut against the group's position) for every position the attention reads;
- `union_partials` (prep + plan + attention) vs `sparse_partials_ref` (host fp32, the selected tokens only) and vs
  the kv_shards 2 masked scan (`qsa_masked_attn` with the probe's 2-shard token layout, `synth._masked_kernel_any`):
  m the scan's bit for bit, o / l within rel-L2 3e-3 and within 1.5x the scan's own error, empty rows m = -1e30,
  l = o = 0; adversarial selections (`union_selection`), chunks at the bucket's end and unaligned, both shards, KT
  1024 / 2048, the batched and per-slot gathers, the round-3 hang's control forms (oob r3, gskip); the attention's
  outputs carry its sink row (NTP + 1 rows; NTP for r3); the diagnostic entries (compute only,
  gathers only) run;
- the self-test on an engine's (empty) pools passes on the simulated kernels and leaves them all zero;
- two key halves (plan 60, the 262,144 bucket): `merge_halves` is the exact LSE join and returns half 0's (o, m, l)
  bit for bit where half 1 saw nothing (half 1's where half 0 did); the host reference split into halves (half 1's
  positions shifted) and merged equals the full-width reference, shallow rows bit for bit; the plan kernel with a
  negative pbase (half 1 of a chunk below C / 2); the two-half self-test (`union_pd_self_test` at C 262,144:
  shallow, straddling and deep chunks on both shards, the halves vs the host reference at HALF_TOL and the shallow
  rows bitwise the one-pass union of the 131,072 bucket) passes on the simulated kernels;
- the mask generators: j94's re-shard to kv_shards 2 keeps every bit, and the fitted masks' per-tile unions follow
  the fit;
- every kernel lowers to BIR and compiles with neuronx-cc (trn2, LNC2) at the engine's shapes, in a fresh temp dir:
  no PSUM tile accessed in more than one block (NCC_IBIR092) and the Scalar engine runs only what the masked scan
  runs there (NCC_IINAR001); no DMA skips out of bounds (`oob_is_err=false` in the lowered MLIR) except in the
  control forms r3 / gskip; the diagnostic entries keep the full kernel's instruction counts on the
  engines they keep (rule D1).

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_union_pd.py -q -n 2
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd_nki as UK  # noqa: E402

_LOCK = threading.Lock()  # the simulator's backend is process-global: one simulated launch at a time


def _np(t):
    import ml_dtypes

    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


def _t(o):
    import ml_dtypes

    a = np.ascontiguousarray(np.asarray(o))
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(a)


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch tensors)` in the NKI CPU simulator (torch tensors out, bf16 too)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def call(*args):
            with _LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            return tuple(_t(o) for o in out) if isinstance(out, (tuple, list)) else _t(out)
        return call


SIMS = {n: Sim(getattr(UK, n)) for n in UP.KERNELS}
SIM = {n: k[2] for n, k in SIMS.items()}


def _scan_ks2():
    """The masked scan with kv_shards 2's token layout, simulated: the kernel's own kv_shards 2 entry
    (`qsa_masked_attn_s2`, the P/D prefill engine's) where it has one, else the probe's source substitution."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_masked_nki as MK

    if hasattr(MK, "qsa_masked_attn_s2"):
        return Sim(MK.qsa_masked_attn_s2)[2]
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import synth

    src = Path(importlib.util.find_spec(
        "merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded_masked_nki").origin).read_text()
    for old, new in synth._MASKED_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new.format(tps=64, ks=2))
    f = Path(tempfile.mkdtemp(prefix="qsa_masked_ks2_")) / "qsa_masked_nki_ks2_test.py"
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("qsa_masked_nki_ks2_test", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return Sim(mod.qsa_masked_attn)[2]


def _scan_partials(scan, q12, cache, lbt, pos, gb, shard):
    """The kv_shards 2 scan's (o, m, l) on the union's inputs (`masked_prep` with the 2-shard layout)."""
    T = q12.shape[0]
    K = Q.gather_context(cache["k"], lbt)[0, :, 0]
    V = Q.gather_context(cache["v"], lbt)[0, :, 0]
    S_ = K.shape[0]
    KB = min(SH.KB_NKI, S_)
    nit = S_ // KB
    qT = (q12 * (1.0 / 16)).to(torch.bfloat16).permute(1, 2, 0).contiguous()
    p = pos.view(T).to(torch.int32)
    prel = (p - shard.view(1).to(torch.int32) * 32).to(torch.float32).view(T, 1)
    top = p.view(-1, 128).amax(dim=-1, keepdim=True)
    nt = (torch.div(top - shard.view(1, 1).to(torch.int32) * 32, 2 * KB, rounding_mode="floor") + 1).clamp(1, nit)
    return scan(qT, SH.key_tiles(K), V.reshape(nit, KB, 256).contiguous(), gb.reshape(T, nit, KB // 4), prel,
                nt.to(torch.int32))


def _words(sel):
    """bool [T, NL] -> int64 [NTP, NL]: per tile the rows' bits."""
    T, NL = sel.shape
    NT, NTP, K, RT = UK.prep_geometry(T, NL)
    W = np.zeros((NTP, NL), np.int64)
    for t in range(NT):
        for r in range(min(UK.TR, T - UK.TR * t)):
            W[t] |= sel[UK.TR * t + r].astype(np.int64) << r
    return W


def _check_prep(sel, lbt, rec, ucnt):
    T, NL = sel.shape
    NT, NTP, K, RT = UK.prep_geometry(T, NL)
    W = _words(sel)
    U = (W > 0).sum(1)
    assert np.array_equal(ucnt[:, 0], U), (ucnt[:, 0], U)
    rec = rec.reshape(NTP, RT, 128, 2)
    for t in range(NTP):
        sl = rec[t].reshape(-1, 2)
        wd, g, row = sl[:, 1] & 1023, sl[:, 1] >> 10, sl[:, 0]
        u = U[t]
        assert (wd[:u] > 0).all() and (wd[u:] == 0).all(), t
        assert sorted(g[:u].tolist()) == np.nonzero(W[t])[0].tolist(), t
        assert np.array_equal(wd[:u], W[t][g[:u]]) and (np.diff(wd[:u]) <= 0).all(), t
        assert np.array_equal(row[:u], lbt[0][g[:u] >> 3] * 8 + (g[:u] & 7)), t
        assert (row[u:] == UK.PADROW).all() and (g < NL).all(), t
    return U


@pytest.mark.parametrize("T,NL", [(128, 1024), (64, 2048), (512, 8192), (30, 1024), (2048, 16384)])
def test_prep_kernel(T, NL):
    rng = np.random.default_rng(T + NL)
    sel = rng.random((T, NL)) < (0.02 if NL < 16384 else 0.016)
    if T >= 40:
        sel[0:10] = False                                    # an empty union
        sel[10:20] = False
        sel[10:20, rng.integers(0, NL, 3)] = True            # three groups
        sel[20:30, :min(NL, 513)] = True                     # one 513-group set on every row
        for r in range(30, 40):                              # disjoint 513-group sets: the largest union
            sel[r] = False
            sel[r, (np.arange(513) * 10 + r - 30) % NL] = True
    lbt = torch.from_numpy(rng.integers(1, 9000, (1, NL // 8)).astype(np.int32))
    gb = torch.from_numpy(np.where(sel, 0.0, 2.0 ** 22).astype(np.float32)).to(torch.bfloat16)
    rec, ucnt = SIM["qsa_union_prep_pd"](gb, lbt)
    U = _check_prep(sel, lbt.numpy(), rec.numpy(), ucnt.numpy())
    if T >= 40:
        assert U[0] == 0 and U[1] == 3 and U[3] == min(NL, 5130)


@pytest.mark.parametrize("lookup", UK.PREP_LOOKUPS)
@pytest.mark.parametrize("T,NL", [(128, 16384), (512, 8192)])
def test_prep_kernel_lookups(lookup, T, NL):
    """Plan 56: every block lookup of the prep kernel (the original gather, separate tensors with an explicit
    dependency, 512-column chunks) gives the reference records on random selections and tables (several chunks:
    NL / 8 = 2,048 / 1,024 table entries)."""
    rng = np.random.default_rng(7 * T + NL)
    sel = rng.random((T, NL)) < 0.03
    sel[20:30, rng.integers(0, NL, 600)] = True
    lbt = torch.from_numpy(rng.integers(1, 30000, (1, NL // 8)).astype(np.int32))
    gb = torch.from_numpy(np.where(sel, 0.0, 2.0 ** 22).astype(np.float32)).to(torch.bfloat16)
    rec, ucnt = Sim(UK.prep_variant(lookup))[2](gb, lbt)
    _check_prep(sel, lbt.numpy(), rec.numpy(), ucnt.numpy())


def _plan_model(ucnt, RT, U, NSUB):
    """Python model of qsa_union_plan_pd's streams: per program [(trip row, tile, keep, o / m / l row)] over KF
    positions, and n_iter."""
    NTP = len(ucnt)
    SPT = 128 * NSUB
    trips = [max(-(-u // SPT), 1) for u in ucnt]
    NJ, TMX, NIT, KF = UK.plan_geometry(NTP, RT, U, NSUB)
    out = []
    for p in range(2):
        s = [(t * TMX + i, t, int(i > 0), t if i == trips[t] - 1 else NTP) for t in range(p, NTP, 2)
             for i in range(trips[t])]
        last = NTP - 2 + p
        s += [(last * TMX + TMX - 1, last, 1, NTP)] * (KF - len(s))
        out.append(s)
    return out, -(-max(sum(trips[0::2]), sum(trips[1::2])) // U)


def _vtile(pk, base, NSUB):
    """V [10, KT] of a trip (key (s, tok, slot)) from its slots' packed values (g << 10) | word, shards 2."""
    g, wd = pk >> 10, pk & 1023
    kpos = 64 * (g >> 3) + 4 * (g & 7)
    V = np.zeros((10, NSUB, 4, 128), np.float32)
    for r in range(10):
        for tok in range(4):
            V[r, :, tok, :] = (((wd >> r) & 1) * (kpos + tok <= base + r)).reshape(NSUB, 128)
    return V.reshape(10, -1)


def test_prep_barrier_and_delay_variants_keep_the_records():
    """Plan 62: the prep with its core barrier (served, PREP_BARRIER), without it (Job D's), and with program 1 delayed
    (the test-only skew, both barrier settings) writes the same records on the simulator, which runs the programs in
    turn (so no race here: the device job checks the race)."""
    assert UK.PREP_BARRIER is True
    rng = np.random.default_rng(11)
    T, NL = 128, 2048
    sel = rng.random((T, NL)) < 0.03
    lbt = torch.from_numpy(rng.integers(1, 9000, (1, NL // 8)).astype(np.int32))
    gb = torch.from_numpy(np.where(sel, 0.0, 2.0 ** 22).astype(np.float32)).to(torch.bfloat16)
    ref = SIM["qsa_union_prep_pd"](gb, lbt)
    _check_prep(sel, lbt.numpy(), ref[0].numpy(), ref[1].numpy())
    for b, d in ((True, 0), (False, 0), (True, 16), (False, 16)):
        rec, ucnt = Sim(UK.prep_variant(UK.PREP_LOOKUP, barrier=b, delay=d))[2](gb, lbt)
        assert torch.equal(rec, ref[0]) and torch.equal(ucnt, ref[1]), (b, d)
    assert UK.prep_variant("chunk", barrier=False, delay=16).__name__ == "qsa_union_prep_pd_chunk_b0_d16"


@pytest.mark.parametrize("KT,pbase", [(1024, 100003.0 - 32), (2048, 100003.0 - 32), (1024, -288.0)])
def test_plan_kernel(KT, pbase):
    """The plan kernel's streams, recG and V tiles vs the python model; pbase -288 (start -256, shard 1: half 1 of
    a chunk straddling C / 2 at the 262,144 bucket, plan 60) gives tiles with negative and positive bases."""
    rng = np.random.default_rng(KT)
    U, NSUB = UK.RINGS[KT], KT // 512
    seen = 0.0
    for NTP, NL in ((4, 1024), (14, 4096), (206, 16384)):
        _, _, K, RT = UK.prep_geometry(NTP * 10, NL)
        ucnt = rng.integers(0, K + 1, NTP).astype(np.int32)
        ucnt[0] = K                                          # a full tile
        ucnt[1] = 0                                          # an empty one
        ucnt[-1] = 1
        rec = np.zeros((NTP, RT * 128, 2), np.int64)
        rec[..., 0] = rng.integers(0, 1 << 24, (NTP, RT * 128))
        g = rng.integers(0, NL, (NTP, RT * 128))
        wd = rng.integers(0, 1024, (NTP, RT * 128))
        rec[..., 1] = (g << 10) | wd
        rec = rec.reshape(NTP * RT, 256).astype(np.int32)
        recG, metaF, Vf, n_iter = SIM["qsa_union_plan_pd"](torch.from_numpy(rec), torch.from_numpy(ucnt).view(-1, 1),
                                                          torch.tensor([[pbase]]), UP.geom_arg(2, KT, "cpu"))
        NJ, TMX, NIT, KF = UK.plan_geometry(NTP, RT, U, NSUB)
        assert tuple(recG.shape) == (2 * NIT, 128 * U * NSUB) and tuple(metaF.shape) == (2 * NIT, U * UK.MF)
        assert tuple(Vf.shape) == (2 * KF, 10 * KT)
        want, n = _plan_model(ucnt.tolist(), RT, U, NSUB)
        assert int(n_iter.view(-1)[0]) == n and n + 3 <= NIT
        recT = rec.reshape(NTP * TMX, NSUB * 128, 2)
        mf = metaF.numpy().reshape(2, KF, UK.MF)
        UN, A = U * NSUB, 128 // (U * NSUB)
        nck = min(-(-(n + 3) * U // 128), KF // 128)         # chunks the kernel writes
        for p in range(2):
            npos = nck * 128
            rows = np.array([w[0] for w in want[p]])[:npos]
            assert np.array_equal(mf[p, :npos, :3], np.array([w[1:] for w in want[p]])[:npos]), (NTP, p)
            # recG: per iteration G[a UN + j, c] = the group row of slot (j % NSUB) 128 + c A + a of trip j // NSUB
            slots = recT[rows][..., 0].reshape(npos // U, U, NSUB, A * UN)       # [it, u, s, 128 slots]
            sl = slots.reshape(npos // U, U, NSUB, UN, A)                        # slot = c A + a: [.., c, a]
            gk = recG.numpy()[p * NIT:p * NIT + npos // U].reshape(npos // U, A, U, NSUB, UN)  # [it, a, u, s, c]
            assert np.array_equal(gk, sl.transpose(0, 4, 1, 2, 3)), (NTP, p)
            vf = Vf.float().numpy()[p * KF:p * KF + npos]
            for k in list(range(0, npos, 7)) + [npos - 1]:
                t = want[p][k][1]
                vt = _vtile(recT[rows[k]][:, 1], pbase + 10 * t, NSUB)
                assert np.array_equal(vf[k].reshape(10, -1), vt), (NTP, p, k)
                seen += vt.sum()
    assert seen > 0                                          # some keys visible (also with the negative pbase)


def _case(C, T, start, shard_i, seed, shards=2):
    g = torch.Generator().manual_seed(seed)
    NL, LB = C // (4 * shards), C // (32 * shards)
    nblk = LB + 40
    cache = {k: torch.randn(nblk, 32, 1, 256, generator=g).to(torch.bfloat16) for k in ("k", "v")}
    lbt = (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32).view(1, LB)
    lbt[0, 3] = nblk - 1
    shard = torch.tensor([shard_i])
    pos = torch.arange(start, start + T).view(1, T)
    sel = UP.union_selection(pos, shard, NL, shards, seed)
    gb = UP.group_bias_ks(sel, pos, shard, shards)
    q12 = torch.randn(T, 12, 256, generator=g).to(torch.bfloat16)
    Kf = Q.gather_context(cache["k"], lbt)[0, :, 0].float()
    Vf = Q.gather_context(cache["v"], lbt)[0, :, 0].float()
    return cache, lbt, shard, pos, gb, q12, Kf, Vf


_SCAN = []


@pytest.mark.parametrize("C,T,start,shard,KT,kernel,shards", [
    (16384, 128, 12000, 1, 1024, "full", 2), (16384, 128, 12000, 1, 2048, "full", 2),
    (65536, 512, 60001, 0, 1024, "full", 2), (65536, 256, 65280, 1, 2048, "full", 2),
    (16384, 40, 9001, 0, 1024, "full", 2), (16384, 64, 16320, 1, 2048, "full", 2),
    (65536, 128, 60001, 0, 1024, "slots", 2), (16384, 128, 12000, 3, 1024, "full", 4),
    (65536, 128, 60001, 2, 2048, "full", 4), (16384, 128, 12000, 1, 1024, "pe", 2),
    (65536, 256, 65280, 1, 2048, "pe", 2), (16384, 128, 12000, 1, 1024, "pe/r3", 2),
    (16384, 40, 9001, 0, 1024, "pe/gskip", 2), (65536, 128, 60001, 0, 1024, "full/r3", 2),
    (16384, 128, 12000, 1, 1024, "pe/sink", 2), (65536, 256, 65280, 1, 2048, "pe/actel", 2),
    (16384, 40, 9001, 0, 1024, "pe/syncpk", 2), (65536, 128, 60001, 0, 1024, "slots/act", 2),
    (16384, 128, 12000, 3, 1024, "full/act", 4)])
def test_union_partials(C, T, start, shard, KT, kernel, shards):
    cache, lbt, sh, pos, gb, q12, Kf, Vf = _case(C, T, start, shard, C + T, shards)
    kernel, oob = (kernel + "/" + UP.PD_OOB).split("/")[:2]
    raw = UP.union_kernel_outputs(q12, cache["k"], cache["v"], lbt, pos, gb, sh, shards, KT, kernels=SIM,
                                  variant=kernel, oob=oob)
    NTP = UP.prep_geometry(T, C // (4 * shards))[1]
    rows = NTP + {"r3": 0, "sink": 1, "gskip": 1}.get(oob, 2)   # the sink rows
    assert [tuple(t.shape) for t in raw] == [(rows, 120 * 256), (rows, 120), (rows, 120)], (NTP, kernel)
    o, m, l = UP.union_attn_outputs(*raw, T)
    rm, rl, ro = UP.sparse_partials_ref(q12, Kf, Vf, gb, pos, sh, shards)
    st = UP.check_partials(o, m, l, ro, rm, rl, "test")
    assert st["empty"] > 0, st
    if T % 128 == 0 and shards == 2:  # the kv_shards 2 scan on the same inputs: the same maxima, the same error
        if not _SCAN:
            _SCAN.append(_scan_ks2())
        so, smx, sl = _scan_partials(_SCAN[0], q12, cache, lbt, pos, gb, sh)
        ok = rl > 0
        assert torch.equal(m[ok], smx[ok]) and bool((smx[~ok] <= -1e28).all())
        assert st["rel_l2"] <= 1.5 * UP.partials_stats(so, smx, sl, ro, rm, rl)["rel_l2"] + 2e-4


def test_pad_rows_unselected_masks_whole_pad_rows():
    """Plan 62 (g): over W windows of consecutive positions, the rows at positions >= their window's seq_end become
    GROUP_BIAS on every column (their open group too); the real rows are unchanged; seq_end at the window's start
    masks it all."""
    T, NL = 40, 64
    gb = torch.zeros(T, NL, dtype=torch.bfloat16)
    gb[:, ::3] = SH.GROUP_BIAS
    pos = torch.cat([torch.arange(100, 120), torch.arange(500, 520)])
    out = UP.pad_rows_unselected(gb, pos.view(1, T), torch.tensor([107, 520]))
    pad = torch.zeros(T, dtype=torch.bool)
    pad[7:20] = True
    assert bool((out[pad] == SH.GROUP_BIAS).all()) and torch.equal(out[~pad], gb[~pad])
    assert bool((UP.pad_rows_unselected(gb[:20], pos[:20], torch.tensor([100])) == SH.GROUP_BIAS).all())


def _pad_case(C, start, shard, n, seed):
    """`_case` at T 40 with random ~512-group visible selections: n real rows, and two pad-row selection sets."""
    T = 40
    cache, lbt, sh, pos, _, q12, Kf, Vf = _case(C, T, start, shard, seed, 2)
    NL = C // 8
    gid = UP.local_group_ids_ks(NL, sh, 2).long()
    vis = 4 * gid[None, :] + 3 <= pos.view(T, 1)

    def pick(s):
        r = torch.rand(T, NL, generator=torch.Generator().manual_seed(s))
        return vis & (r < 512.0 / vis.sum(-1, keepdim=True).clamp_min(1))

    real = torch.arange(T).view(T, 1) < n
    sels = [torch.where(real, pick(seed + 1), pick(seed + k)) for k in (2, 3)]
    return cache, lbt, sh, pos, q12, Kf, Vf, [UP.group_bias_ks(x, pos, sh, 2) for x in sels]


@pytest.mark.parametrize("C,start,shard,n", [(16384, 12001, 0, 31), (16384, 12001, 1, 31), (65536, 60001, 0, 7),
                                             (16384, 9001, 1, 0)])
def test_pad_rows_mask_real_rows_invariant(C, start, shard, n):
    """Plan 62 (g), simulator, the served build ("pe", syncpk), one 40-row window with n real rows: unmasked, another
    pad-row selection changes real rows of the last real row's 10-row tile (shared with pads) and no others; with
    seq_end = start + n the real rows' o / m / l are bitwise invariant to the pads' selections and bitwise those of
    the host-masked selection, and the pad rows are empty. n = 0, the all-pad window: every tile's union is empty and
    the plan's n_iter (one value, both programs) is still >= 1."""
    cache, lbt, sh, pos, q12, Kf, Vf, (ga, gb) = _pad_case(C, start, shard, n, C + n)
    T = q12.shape[0]
    se = torch.tensor([start + n])

    def run(g, seq_end=None):
        raw = UP.union_kernel_outputs(q12, cache["k"], cache["v"], lbt, pos, g, sh, 2, 1024, kernels=SIM,
                                      variant="pe", oob="syncpk", seq_end=seq_end)
        return UP.union_attn_outputs(*raw, T)

    if n % UP.TR:  # the control: the real rows of the pads' tile follow the pads, the tiles before it do not
        a, b = run(ga), run(gb)
        diff = [r for r in range(n) if not all(torch.equal(x[r], y[r]) for x, y in zip(a, b))]
        assert diff and set(diff) <= set(range((n - 1) // UP.TR * UP.TR, n)), diff
    ma, mb = run(ga, se), run(gb, se)
    ref = run(UP.pad_rows_unselected(ga, pos, se))
    for x, y, z in zip(ma, mb, ref):
        assert torch.equal(x[:n], y[:n]) and torch.equal(x[:n], z[:n])
    o, m, l = ma
    assert bool((m[n:] <= -1e28).all()) and float(l[n:].abs().sum()) == 0.0 and float(o[n:].abs().sum()) == 0.0
    if n:
        rm, rl, ro = UP.sparse_partials_ref(q12[:n], Kf, Vf, UP.pad_rows_unselected(ga, pos, se)[:n], pos[:, :n],
                                            sh, 2)
        UP.check_partials(o[:n], m[:n], l[:n], ro, rm, rl, "pad rows")
    else:
        g2, lb, _, pbase = UP.union_glue(q12, lbt, pos, ga, sh, 2)
        rec, ucnt = SIM["qsa_union_prep_pd"](UP.pad_rows_unselected(g2, pos, se), lb)
        n_iter = SIM["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(2, 1024, "cpu"))[3]
        assert int(ucnt.sum()) == 0 and int(n_iter.reshape(-1)[0]) >= 1


def test_self_test_pad_rows_on_simulated_kernels(ks2, monkeypatch):
    """Plan 62 (g): union_pd_self_test(pad_rows=True) runs `_pad_rows_check` (partial and all-pad windows, real rows
    bitwise pad-selection invariant and equal to the host-masked reference, pads empty) on the simulated kernels;
    with the mask taken out it fails on the 31-row tail."""
    monkeypatch.setattr(UP, "_JIT", SIMS)
    stats = UP.union_pd_self_test("cpu", ((40, 16384),), kts=(1024,), log=lambda *a: None, variant="pe",
                                  oob="syncpk", prep_draws=0, pad_rows=True)
    st = stats["40x16384_kt1024_pad_rows"]
    assert set(st) == {f"n{n}" for n in UP.PAD_ROWS_CASES} and all(v["invariant"] for v in st.values())
    assert st["n31"]["rel_l2"] < 3e-3 and st["n0"]["pad_rows"] == 40
    monkeypatch.setattr(UP, "PAD_ROWS_CASES", (31,))
    monkeypatch.setattr(UP, "pad_rows_unselected", lambda gb, positions, seq_end: gb)
    with pytest.raises(RuntimeError, match="differ under other pad selections"):
        UP.union_pd_self_test("cpu", ((40, 16384),), kts=(1024,), log=lambda *a: None, variant="pe", oob="syncpk",
                              prep_draws=0, pad_rows=True)


@pytest.mark.parametrize("name", ["nodma", "gather"])
def test_diagnostic_kernels_run(name):
    """The compute-only and gather-only entries run on real streams and write finite sinks."""
    cache, lbt, sh, pos, gb, q12, Kf, Vf = _case(16384, 128, 12000, 1, 3)
    gbb, lb, qx, pbase = UP.union_glue(q12, lbt, pos, gb, sh, 2)
    rec, ucnt = SIM["qsa_union_prep_pd"](gbb, lb)
    plan = SIM["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(2, 1024, "cpu"))
    out = SIM["qsa_union_attn_pd"](qx, cache["k"], cache["v"], *plan, UP.variant_arg(name, "cpu"))
    for t in (out if isinstance(out, tuple) else (out,)):
        assert bool(torch.isfinite(t).all())
    if name == "gather":
        assert float(out.abs().sum()) > 0


def test_sparse_ref_is_attention_masked():
    """`sparse_partials_ref` (selected tokens only) == dense masked partials over the shard's own tokens."""
    cache, lbt, sh, pos, gb, q12, Kf, Vf = _case(16384, 40, 9001, 1, 5)
    T, NL, S_ = 40, 2048, 8192
    rm, rl, ro = UP.sparse_partials_ref(q12, Kf, Vf, gb, pos, sh, 2)
    og = UP.open_group_local_ks(pos, sh, 2).view(T, 1)
    gm = (gb == 0) & (torch.arange(NL)[None, :] != og)
    gpos = UP.local_positions_ks(S_, sh, 2)
    p = pos.view(T)
    tok = gm[:, :, None].expand(T, NL, 4).reshape(T, S_)
    tail = (gpos[None, :] >= ((p + 1) // 4 * 4)[:, None]) & (gpos[None, :] <= p[:, None])
    dm, dl, do = SH._partial(q12, Kf[None], Vf[None], tok | tail)
    ok = dl > 0
    assert torch.equal(ok, rl > 0)
    assert torch.allclose(rm[ok], dm[ok], atol=1e-4) and torch.allclose(rl, dl, rtol=1e-4, atol=1e-6)
    assert UP.partials_stats(ro, rm, rl, do, dm, dl)["rel_l2"] < 1e-5


def test_unpack_bias_roundtrip():
    sel = torch.rand(30, 1024, generator=torch.Generator().manual_seed(3)) < 0.1
    gb = UP._unpack_bias(UP._pack_mask(sel))
    assert gb.dtype == torch.bfloat16 and torch.equal(gb == 0, sel) and bool((gb[~sel] == SH.GROUP_BIAS).all())


def test_self_test_on_engine_pools(monkeypatch):
    """The engine's call on one layer's empty pools (300 blocks): passes on the simulated kernels at both KT (here
    at (128, 16384) and (40, 16384)) and leaves the pools all zero."""
    monkeypatch.setattr(UP, "_JIT", SIMS)
    pools = Q.new_cache(300, 1)
    stats = UP.union_pd_self_test("cpu", ((128, 16384), (40, 16384)), kts=(1024, 2048), log=lambda *a: None,
                                  cache=pools, prep_draws=4)
    assert stats.pop("prep") == dict(prep_draws=8, shapes=[[128, 16384], [40, 16384]])
    assert set(stats) == {f"{s}_kt{k}" for s in ("128x16384", "40x16384") for k in (1024, 2048)}
    assert all(s["rel_l2"] < 3e-3 for s in stats.values())
    assert not any(bool(t.any()) for t in pools.values())


@pytest.fixture
def ks2():
    """qsa_sharded at kv_shards 2 (the windows check's q gather and cross-shard merge are its); restored after."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    yield
    SH.configure(prev)


def test_windows_self_test_on_simulated_kernels(ks2, monkeypatch):
    """The served window back's region shape (`_windows_check`, the engine's startup call with windows > 1): three
    40-row windows at 16,384 in one region (simulated kernels, the engine's build), each window's merged output within
    WINDOWS_TOL of the host reference; the widest one-pass shape is the one taken."""
    monkeypatch.setattr(UP, "_JIT", SIMS)
    stats = UP.union_pd_self_test("cpu", ((40, 16384), (40, 8192)), kts=(1024,), log=lambda *a: None, variant="pe",
                                  oob="syncpk", windows=3)
    assert set(stats) == {"40x16384_kt1024", "40x8192_kt1024", "3x40x16384_kt1024_windows", "prep"}
    assert stats["prep"]["shapes"] == [[40, 16384], [40, 8192]]  # plan 56's prep draws at each one-pass shape
    st = stats["3x40x16384_kt1024_windows"]
    assert set(st["windows"]) == {"w0", "w1", "w2"} and st["key_rows_differ"] == 0
    print({k: round(v["rel_l2"], 6) for k, v in st["windows"].items()})
    assert st["rel_l2"] < 3e-3, st                       # bf16 output: far inside WINDOWS_TOL


def test_windows_check_catches_a_shared_window(ks2):
    """`_windows_check` fails a region whose window outputs are another window's (the j231 sharing) or empty."""
    T, C, W, shards = 40, 16384, 2, 2
    pools = Q.new_cache(C // 64 + 9, 1)
    g0 = torch.Generator().manual_seed(4)
    pools["k"].copy_(torch.randn(pools["k"].shape, generator=g0).to(torch.bfloat16))
    pools["v"].copy_(torch.randn(pools["v"].shape, generator=g0).to(torch.bfloat16))
    host = {k: pools[k] for k in ("k", "v")}
    nblk = pools["k"].shape[0]

    def run_right(q, k, v, lbt, pos, bits, shard):  # the host composition, window by window
        ag = lambda t: torch.cat([t] * shards, 0)  # noqa: E731
        rs = lambda t: t[: t.shape[0] // shards] * 1.0  # noqa: E731
        ys = []
        for w in range(q.shape[0]):
            Kf = Q.gather_context(k, lbt[w:w + 1])[0, :, 0].float()
            Vf = Q.gather_context(v, lbt[w:w + 1])[0, :, 0].float()
            rm, rl, ro = UP.sparse_partials_ref(SH._gather_q(q[w], ag), Kf, Vf, UP._unpack_bias(bits[w]),
                                                pos[w:w + 1], shard, shards)
            ys.append(SH._merge(rm, rl, ro, ag, rs).to(q.dtype))
        return torch.cat(ys, 0)

    st = UP._windows_check(T, C, W, shards, run_right, pools, host, nblk, torch.Generator().manual_seed(1), "cpu",
                           "host")
    assert st["rel_l2"] < 3e-3, st
    for bad in (lambda y: torch.cat([y[:T], y[:T]], 0), lambda y: torch.cat([y[:T], y[:T] * 0], 0)):
        with pytest.raises(RuntimeError, match="window 1"):
            UP._windows_check(T, C, W, shards, lambda *a, bad=bad: bad(run_right(*a)), pools, host, nblk,
                              torch.Generator().manual_seed(1), "cpu", "shared")


def _partials_kernel_layout(o, m, l):
    """Reference partials o [T, 12, D], m, l [T, 12] (T a multiple of 10) -> the kernels' layout o [T / 10, 120 *
    256], m, l [T / 10, 120] (`merge_halves`' operands)."""
    T = m.shape[0]
    return o.reshape(T // 10, -1), m.reshape(T // 10, -1), l.reshape(T // 10, -1)


def _bits(t):
    return t.contiguous().view(torch.int32)


def test_merge_halves_exact_and_bitwise():
    """`merge_halves`: half 0's (o, m, l) bit for bit where l1 == 0 (also -0.0 / subnormal o, m0 = NEG with l0 = 0),
    half 1's where l0 == 0, both empty -> m = NEG, l = o = 0, a sink row's NaN stays in its row; else the LSE join
    in float64 within fp32 rounding."""
    g = torch.Generator().manual_seed(5)
    N = 6
    m0, m1 = torch.randn(N, 120, generator=g) * 4, torch.randn(N, 120, generator=g) * 4
    l0, l1 = torch.rand(N, 120, generator=g) * 50 + 1, torch.rand(N, 120, generator=g) * 50 + 1
    o0, o1 = torch.randn(N, 120 * 256, generator=g) * 9, torch.randn(N, 120 * 256, generator=g) * 9
    o0.view(N, 120, 256)[0, 0, :4] = torch.tensor([-0.0, 1e-41, -1e-41, 0.0])     # -0.0 and subnormals survive
    m1[0], l1[0], o1[0] = -1e30, 0.0, 0.0                                            # row 0: half 1 empty
    m0[1], l0[1], o0[1] = -1e30, 0.0, 0.0                                            # row 1: half 0 empty
    m0[2], l0[2], o0[2], m1[2], l1[2], o1[2] = -1e30, 0.0, 0.0, -1e30, 0.0, 0.0      # row 2: both empty
    m0[3, :60] = m1[3, :60]                                                          # row 3: ties
    o1[5], m1[5], l1[5] = float("nan"), float("nan"), float("nan")                   # row 5: garbage (a sink row)
    o, m, l = UP.merge_halves(o0, m0, l0, o1, m1, l1)
    assert torch.equal(_bits(o[0]), _bits(o0[0])) and torch.equal(_bits(m[0]), _bits(m0[0]))
    assert torch.equal(_bits(l[0]), _bits(l0[0]))
    assert torch.equal(o[1], o1[1]) and torch.equal(m[1], m1[1]) and torch.equal(l[1], l1[1])
    assert bool((m[2] == -1e30).all()) and float(l[2].abs().sum()) == 0 and float(o[2].abs().sum()) == 0
    M = torch.maximum(m0, m1).double()
    a0, a1 = torch.exp(m0.double() - M), torch.exp(m1.double() - M)
    wl = l0.double() * a0 + l1.double() * a1
    wo = (o0.double().view(N, 120, 256) * a0[..., None] + o1.double().view(N, 120, 256) * a1[..., None]).view(N, -1)
    for r in (3, 4):
        assert torch.equal(m[r].double(), M[r])
        assert torch.allclose(l[r].double(), wl[r], rtol=2e-6, atol=0)
        assert torch.allclose(o[r].double(), wo[r], rtol=1e-5, atol=1e-4)
    assert bool(torch.isfinite(o[:5]).all()) and bool(torch.isnan(o[5]).all())


@pytest.mark.parametrize("name", [c[0] for c in UP.halves_cases(60, 262144)])
def test_reference_halves_merge_to_the_full_reference(name):
    """The host reference split as the kernels split it (columns, block table halves, half 1's positions shifted by
    32 shards LB / 2) and merged with `merge_halves` == the full-width reference: rows below C / 2 bit for bit (their
    half 1 is empty), the others within HALF_TOL (p rounded to bf16 at each half's max)."""
    C, T, shards = 262144, 60, 2
    _, start, shard_i = next(c for c in UP.halves_cases(T, C) if c[0] == name)
    g = torch.Generator().manual_seed(start)
    NL, LB = C // (4 * shards), C // (32 * shards)
    shard = torch.tensor([shard_i])
    pos = torch.arange(start, start + T).view(1, T)
    sel = UP.halves_selection(pos, shard, NL, shards, seed=3)
    gb = UP.group_bias_ks(sel, pos, shard, shards)
    q12 = (torch.randn(T, 12, 256, generator=g) * 2).to(torch.bfloat16)
    Kf = (torch.randn(LB * 32, 256, generator=g) * 0.5).to(torch.bfloat16).float()
    Vf = torch.randn(LB * 32, 256, generator=g).to(torch.bfloat16).float()
    rm, rl, ro = UP.sparse_partials_ref(q12, Kf, Vf, gb, pos, shard, shards)
    Sh = LB * 16
    h0 = UP.sparse_partials_ref(q12, Kf[:Sh], Vf[:Sh], gb[:, :NL // 2], pos, shard, shards)
    h1 = UP.sparse_partials_ref(q12, Kf[Sh:], Vf[Sh:], gb[:, NL // 2:], pos - 32 * shards * (LB // 2), shard, shards)
    lay = [_partials_kernel_layout(o_, m_, l_) for m_, l_, o_ in (h0, h1)]
    o, m, l = UP.merge_halves(*lay[0], *lay[1])
    o, m, l = o.view(T, 12, 256), m.view(T, 12), l.view(T, 12)
    shallow = pos.view(T) < C // 2
    assert torch.equal(h1[1][shallow], torch.zeros_like(h1[1][shallow]))           # half 1 holds nothing for them
    if bool(shallow.all()):  # whole chunks below C / 2: the same chunked reference, so bit for bit
        assert torch.equal(_bits(o), _bits(ro)) and torch.equal(_bits(m), _bits(rm)) and torch.equal(_bits(l), _bits(rl))
    st = UP.partials_stats(o, m, l, ro, rm, rl)
    assert st["key_rows_differ"] == 0 and all(st[k] <= v for k, v in UP.HALF_TOL.items()), st
    if name.startswith(("deep", "end")):  # deep chunks: both halves hold keys of the same rows
        assert bool(((h1[1] > 0) & (h0[1] > 0)).any())


def test_halves_selection_cases():
    """The two-half self-test's masks: tile 1 of a deep chunk splits its largest union between the halves (2,560 +
    2,560 groups), tile 4 holds half-1 groups only, nothing beyond each row's visible groups, <= 512 per row."""
    C, shards = 262144, 2
    NL = C // 8
    for name, start, sh in UP.halves_cases(60, C):
        pos = torch.arange(start, start + 60).view(1, 60)
        shard = torch.tensor([sh])
        sel = UP.halves_selection(pos, shard, NL, shards)
        gid = UP.local_group_ids_ks(NL, shard, shards)
        assert not bool((sel & (4 * gid[None, :] + 3 > pos.view(60, 1))).any()) and int(sel.sum(1).max()) <= 512
        u = [int(sel[10:20, h * NL // 2:(h + 1) * NL // 2].any(0).sum()) for h in (0, 1)]
        if name.startswith("deep") or name == "end_s1":
            assert u == [2560, 2560] and int(sel[40:50, :NL // 2].sum()) == 0 and int(sel[40:50].sum()) == 5120, name
        elif name.startswith("shallow"):
            assert u == [5120, 0] and int(sel[:, NL // 2:].sum()) == 0, name


@pytest.mark.parametrize("mode", ["split", "one"])
def test_halves_self_test_on_simulated_kernels(mode, monkeypatch):
    """`union_pd_self_test` at (60, 262,144) (the engine's build: KT 1024, "pe", "syncpk") on the simulated kernels,
    split (the engine's form: half 0's kernels in a region, half 1's and the join in a second) and as one region (the
    diagnostics' form): every two-half case within HALF_TOL, the rows below 131,072 bitwise the one-pass union of the
    131,072 bucket."""
    monkeypatch.setattr(UP, "_JIT", SIMS)
    stats = UP.union_pd_self_test("cpu", ((60, 262144),), kts=(1024,), log=lambda *a: None, variant="pe",
                                  oob="syncpk", halves_mode=mode)
    cases = [c[0] for c in UP.halves_cases(60, 262144)]
    assert set(stats) == {f"60x262144_kt1024_{c}" for c in cases} | {"prep"}
    assert stats["prep"]["shapes"] == [[60, 131072]]  # the prep draws at the halves' kernel shape (NL <= MAX_NL)
    for c in cases:
        st = stats[f"60x262144_kt1024_{c}"]
        assert st["rel_l2"] <= UP.HALF_TOL["rel_l2"] and st["key_rows_differ"] == 0, (c, st)
        want = {"shallow": 60, "straddle": 30}.get(c.split("_")[0], 0)
        assert st["shallow_rows"] in (want, want - 7) and st.get("shallow_bit_diff", 0) == 0, (c, st)


def test_halves_pad_rows_on_simulated_kernels(monkeypatch):
    """Plan 62 (g) on the 262,144 bucket's split back: union_pd_self_test(pad_rows=True, halves_mode "split") runs
    `_pad_rows_check` through the two regions with the mask (rows deep in key half 1, so both halves' unions see the
    pads): real rows bitwise pad-selection invariant and equal to the host-masked reference, within HALF_TOL, pads
    empty, the all-pad window included; with the mask taken out it fails on the 31-row tail (its pad rows are not
    empty; here row 30's selection leaves its rounding unmoved by these pads)."""
    monkeypatch.setattr(UP, "_JIT", SIMS)
    monkeypatch.setattr(UP, "halves_cases", lambda T, C: (("deep_s1", 15 * C // 16 - T, 1),))
    kw = dict(kts=(1024,), log=lambda *a: None, variant="pe", oob="syncpk", halves_mode="split", prep_draws=0,
              pad_rows=True)
    stats = UP.union_pd_self_test("cpu", ((40, 262144),), **kw)
    st = stats["40x262144_kt1024_pad_rows"]
    assert set(st) == {f"n{n}" for n in UP.PAD_ROWS_CASES} and all(v["invariant"] for v in st.values())
    assert st["n31"]["rel_l2"] <= UP.HALF_TOL["rel_l2"] and st["n0"]["pad_rows"] == 40
    monkeypatch.setattr(UP, "PAD_ROWS_CASES", (31,))
    monkeypatch.setattr(UP, "pad_rows_unselected", lambda gb, positions, seq_end: gb)
    with pytest.raises(RuntimeError, match="differ under other pad selections|pad rows\\): m"):
        UP.union_pd_self_test("cpu", ((40, 262144),), **kw)


def test_prep_pass_shapes_halve_the_split_contexts():
    """Plan 56's prep draws on plan 60's split back: 262,144 at kv_shards 2 (32,768 local groups > MAX_NL) launches
    its prep at 131,072, once with a 131,072 bucket of the same rows; the one-pass shapes stay."""
    assert UP.pass_shapes(((512, 262144), (512, 131072), (512, 65536)), 2) == ((512, 131072), (512, 65536))
    assert UP.pass_shapes(((60, 262144),), 2) == ((60, 131072),)
    assert UP.pass_shapes(((128, 16384),), 2) == ((128, 16384),)
    assert all(C // (Q.RATIO * 2) <= UP.MAX_NL for _, C in UP.pass_shapes(((512, 262144),), 2))


def test_prep_self_test_names_a_faulty_draw(monkeypatch):
    """Plan 56: the prep self-test's draws catch a lookup that reads block 0 for one table column on one draw (the
    decode attention's device fault): the error names the draw; the numpy check counts the rows read as g & 7."""
    calls = []

    def faulty(gb, lbt):
        calls.append(1)
        if len(calls) == 3:
            lbt = lbt.clone()
            lbt[0, 5] = 0
        return SIM["qsa_union_prep_pd"](gb, lbt)

    with pytest.raises(RuntimeError, match=r"draw T128xC16384\.d2k2 .*'rows_g7': [1-9]"):
        UP.prep_self_test("cpu", ((128, 16384),), draws=4, prep=faulty, log=lambda *a: None)
    out = UP.prep_self_test("cpu", ((128, 16384),), draws=4, prep=SIM["qsa_union_prep_pd"], log=lambda *a: None)
    assert out["prep_draws"] == 4


def test_geometry_mirrors():
    for T, NL in ((2048, 16384), (2048, 8192), (1024, 16384), (40, 1024), (1, 4096)):
        assert UP.prep_geometry(T, NL) == UK.prep_geometry(T, NL)
        _, NTP, _, RT = UK.prep_geometry(T, NL)
        for KT, U in UK.RINGS.items():
            assert UP.plan_geometry(NTP, RT, U, KT // 512) == UK.plan_geometry(NTP, RT, U, KT // 512)
    assert UP.RINGS == UK.RINGS and UP.MF == UK.MF and UP.KMAX == UK.KMAX
    assert UP.MAX_NL == SH.UNION_PD_MAX_NL == 1 << (24 - UK.WBITS)
    assert UP.BIG == UK.BIG and UP.PADROW == UK.PADROW


J94 = Path(__file__).resolve().parents[1] / "bench" / "data" / "qsa_masks_j94.npz"


def test_j94_reshard_keeps_every_bit():
    """kv_shards 4 -> 2: every selected (row, global group) lands on its ks2 owner exactly once. The 10-row unions
    of this layer (3) average ~1,205; plan 45's fit (1,065 at end 90,112) is the mean over j94's 12 QSA layers."""
    f = np.load(J94)
    b4 = {s: np.unpackbits(f[f"e90112_s{s}_L3"], axis=-1, bitorder="big").astype(bool) for s in range(4)}
    NL4 = b4[0].shape[1]
    tot4 = sum(int(b.sum()) for b in b4.values())
    unions = []
    tot2 = 0
    for s2 in (0, 1):
        b2 = UP.reshard_ks4_to_ks2(b4, s2, NL4)
        tot2 += int(b2.sum())
        lg2 = np.arange(2 * NL4)
        gid2 = (lg2 // 8) * 16 + 8 * s2 + lg2 % 8
        for s4 in (s2, s2 + 2):
            lg4 = np.arange(NL4)
            gid4 = (lg4 // 8) * 32 + 8 * s4 + lg4 % 8
            col = {g: i for i, g in enumerate(gid2)}
            assert np.array_equal(b2[:, [col[g] for g in gid4]], b4[s4])
        T = b2.shape[0]
        unions += [int(b2[t:t + 10].any(0).sum()) for t in range(0, T - 9, 10)]
    assert tot2 == tot4
    assert 1150 < np.mean(unions) < 1260, np.mean(unions)


def test_fitted_masks_follow_the_fit():
    """Per-tile unions of the fitted masks average the fit's mean within 6% at the bench's ends."""
    for end in (65536, 102400):
        C = 65536 if end <= 65536 else 131072
        NL = C // 8
        sel = UP.fitted_selection(2048, end, 1, 2, NL)
        u = [int(sel[t:t + 10].any(0).sum()) for t in range(0, 2040, 10)]
        want = UP.U10_J94 * (end / 90112.0) ** UP.U10_EXP
        assert abs(np.mean(u) / want - 1) < 0.06, (end, np.mean(u), want)
        assert int(sel.sum(1).max()) <= 256


# ----------------------------------------------------------------------------- BIR checks and neuronx-cc
def _bir_problems(colz):
    """What neuronx-cc rejected in j120 / j122, found in a BIR (.colz: sections of [raw size, zstd size, zstd
    frame]; section 0 the function JSON, 1 the per-block instruction counts over the programs' block lists, 8 the
    instructions' JSON objects): PSUM memory locations accessed in more than one block (NCC_IBIR092), and Scalar
    (Activation) engine instructions outside the set the masked scan runs there on the device (NCC_IINAR001). Also
    the instruction counts per (engine, opcode) for the D1 check. (Plans 19 / 23's check.)"""
    import json
    import shutil
    import struct
    import subprocess

    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed: the BIR's PSUM blocks are not checked")
    b = colz.read_bytes()
    pos, frames = 8, []
    while pos < len(b):
        _, csize = struct.unpack("<II", b[pos:pos + 8])
        frames.append(b[pos + 8:pos + 8 + csize])
        pos += 8 + csize
    secs = {i: subprocess.run(["zstd", "-d", "-c"], input=frames[i], capture_output=True, check=True).stdout
            for i in (0, 1, 8)}
    fn = json.loads(secs[0])["functions"][0]
    blocks = [x["name"] for x in fn["blocks"]]
    counts = struct.unpack(f"<{len(secs[1]) // 4}I", secs[1])
    names = [blocks[i % len(blocks)] for i, c in enumerate(counts) for _ in range(c)]
    psum = {ml["name"] for a in fn["allocations"] for ml in a.get("memorylocations", []) if ml["type"] == "PSUM"}
    blob, dec, i, k, where, act, ops_n = secs[8].decode(), json.JSONDecoder(), 0, 0, {}, set(), {}
    floats = {"bfloat16", "float32", "float16"}
    while i < len(blob):
        while i < len(blob) and blob[i] in " \n\r\t,\x00":
            i += 1
        if i >= len(blob):
            break
        ins, i = dec.raw_decode(blob, i)
        ops = ins.get("ins", []) + ins.get("outs", [])
        for o in ops:
            if o.get("memref") in psum:
                where.setdefault(o["memref"], set()).add(names[k])
        dts = {o["dtype"] for o in ops if o.get("dtype")}
        if ins.get("engine") == "Activation" and not (
                ins["opcode"] in ("Activation", "DMACopy") or (ins["opcode"] == "TensorCopy" and dts <= floats)
                or (ins["opcode"] == "TensorCopyDynamicSrc" and dts - {"uint32"} <= floats)):
            act.add((ins["opcode"], tuple(sorted(dts)), ins.get("debug", {}).get("lineno")))
        key = (ins.get("engine"), ins.get("opcode"))
        ops_n[key] = ops_n.get(key, 0) + 1
        k += 1
    assert k == len(names), (k, len(names))
    return dict(psum_multi_block={m: sorted(v)[:4] for m, v in where.items() if len(v) > 1},
                scalar_engine=sorted(act)), ops_n


NBLK = 2145  # the bench / self-test pool: one shard's blocks at C 131,072, kv_shards 2 (2,048) + 97


def kernel_args(name, T, C, KT, shards=2, nblk=NBLK, variant="full", oob="sink"):
    """numpy operands of each kernel at (T, C, KT) (the bench's and the self-test's shapes)."""
    import ml_dtypes

    bf = ml_dtypes.bfloat16
    NL = C // (4 * shards)
    NT, NTP, K, RT = UK.prep_geometry(T, NL)
    U, NSUB = UK.RINGS[KT], KT // 512
    NJ, TMX, NIT, KF = UK.plan_geometry(NTP, RT, U, NSUB)
    pool = np.zeros((nblk, Q.BLOCK_SIZE, 1, Q.HEAD_DIM), dtype=bf)
    attn = (np.zeros((NTP, 120 * 256), bf), pool, pool, np.zeros((2 * NIT, 128 * U * NSUB), np.int32),
            np.zeros((2 * NIT, U * UK.MF), np.int32), np.zeros((2 * KF, 10 * KT), bf), np.zeros((1, 1), np.int32),
            np.zeros((UP.OOB_FORMS[oob], UP.VARIANTS[variant]), np.int32))
    if name == "qsa_union_prep_pd":
        return np.zeros((T, NL), bf), np.zeros((1, NL // 8), np.int32)
    if name == "qsa_union_plan_pd":
        return (np.zeros((NTP * RT, 256), np.int32), np.zeros((NTP, 1), np.int32), np.zeros((1, 1), np.float32),
                np.zeros((shards, U, NSUB), np.int32))
    return attn


def lower(name, T, C, KT, d, neff, shards=2, variant="full", oob="sink"):
    """Trace -> MLIR -> the NKI allocation pipeline -> BIR in the fresh dir d (cwd too: neuronx-cc writes its log
    there); the BIR checks; the NEFF with neuronx-cc when `neff`. -> instruction counts per (engine, opcode)."""
    import sys
    from dataclasses import replace

    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    cwd = os.getcwd()
    os.chdir(d)
    try:
        fn = getattr(UK, name)
        k = nki.jit()(fn)[2]._to_subclass(CompileKernel, _invocation_frame=sys._getframe(0))
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=str(d / "kernel.neff"))
        args = kernel_args(name, T, C, KT, shards, variant=variant, oob=oob)
        nir = compile_kernel_to_nir(k, inputs=k._bind_args(args, {}),
                                    compile_opts=opts,
                                    frontend=k._frontend_cls(enable_backend_opt=k._enable_backend_opt),
                                    enable_cache=False)
        colz = list(d.glob("*.colz"))
        assert len(colz) == 1, colz
        mlir = (d / "module.mlir").read_text()
        skips = mlir.count("oob_is_err=false")    # DMAs that skip out of bounds (the round-3 hang: oob r3)
        assert (skips > 0) == (name == "qsa_union_attn_pd" and oob in ("r3", "gskip")), (name, variant, oob, skips)
        bad, counts = _bir_problems(colz[0])
        assert not any(bad.values()), (name, KT, bad)
        if neff:
            from nki.compiler.ncc_driver import compile_bir_to_neff

            ck = compile_bir_to_neff(opts, nir, [], [], [])
            assert os.path.getsize(ck.neff_path) > 0
        return counts
    finally:
        os.chdir(cwd)


SHAPES = [(2048, 131072), (2048, 65536), (1024, 131072), (128, 65536)]
BUILDS = [("qsa_union_prep_pd", 1024, "full"), ("qsa_union_plan_pd", 1024, "full"), ("qsa_union_plan_pd", 2048, "full"),
          ("qsa_union_attn_pd", 1024, "full"), ("qsa_union_attn_pd", 2048, "full"),
          ("qsa_union_attn_pd", 1024, "slots"), ("qsa_union_attn_pd", 1024, "pe")]


@pytest.mark.parametrize("lookup", ["sep", "chunk"])
@pytest.mark.parametrize("T,C", [(2048, 131072), (128, 65536)])
def test_prep_lookups_compile(lookup, T, C, tmp_path, monkeypatch):
    """Plan 56: the prep kernel with each block lookup lowers and compiles with neuronx-cc at the served shapes (C
    <= 131k: the union's packed slot values; 262k runs as two 131k halves, plan 60)."""
    monkeypatch.setattr(UK, "PREP_LOOKUP", lookup)
    lower("qsa_union_prep_pd", T, C, 1024, tmp_path, neff=True)


@pytest.mark.parametrize("oob", ["sink", "r3", "act", "actel", "syncpk"])
def test_oob_skip_only_in_the_control(oob, tmp_path):
    """Every store form lowers with every DMA at oob_mode error (the sink row takes the stores of non-final trips)
    except the round-3 control, which keeps its skipped stores (`lower` asserts both)."""
    lower("qsa_union_attn_pd", 2048, 131072, 1024, tmp_path, neff=False, variant="pe", oob=oob)


@pytest.mark.parametrize("KT", [1024, 2048])
@pytest.mark.parametrize("oob", ["act", "actel", "syncpk"])
def test_store_forms_compile_on_both_programs(oob, KT, tmp_path):
    """The round-4 store forms (Activation-queue stores, the fp32 m / l transpose, per-program sink rows) compile
    with neuronx-cc at the bench's largest shape, both programs with equal instruction counts opcode for opcode."""
    pytest.importorskip("neuronxcc")
    lower("qsa_union_attn_pd", 2048, 131072, KT, tmp_path, neff=True, variant="pe", oob=oob)
    per = neff_counts(tmp_path, per_program=True)
    assert len(per) == 2 and per[0] == per[1] and per[0].get("MATMUL", 0) > 0, per


@pytest.mark.parametrize("T,C", SHAPES)
@pytest.mark.parametrize("name,KT,variant", BUILDS)
def test_kernels_compile(name, KT, variant, T, C, tmp_path):
    """The device image's NKI stage and neuronx-cc without a device at the bench's shapes: BIR checks, the NEFF."""
    pytest.importorskip("neuronxcc")
    lower(name, T, C, KT, tmp_path, neff=True, variant=variant)


def test_diagnostics_keep_the_counts(tmp_path):
    """Rule D1: the compute-only entry runs the full kernel's TensorE / Scalar / Vector instructions (minus the
    gathers' index clamps it keeps) and the gather-only entry its gathers; both compile to NEFFs."""
    pytest.importorskip("neuronxcc")
    T, C, KT = 2048, 131072, 1024
    got = {}
    for v in ("full", "nodma", "gather"):
        d = tmp_path / v
        d.mkdir()
        got[v] = (lower("qsa_union_attn_pd", T, C, KT, d, neff=True, variant=v), neff_counts(d))
    (full, nf), (nodma, nn), (gat, ng) = got["full"], got["nodma"], got["gather"]
    # the BIR: every instruction but the K / V DMA (the SWDGE "DMA" queue's V gathers, the K transposes' Pool
    # DMACopy) is the full kernel's
    def compute(c):
        return {k: v for k, v in c.items() if k[0] != "DMA" and k != ("Pool", "DMACopy")}
    assert compute(full) == compute(nodma)
    assert full[("DMA", "DMACopy")] > nodma.get(("DMA", "DMACopy"), 0)
    assert full.get(("Pool", "DMACopy"), 0) > nodma.get(("Pool", "DMACopy"), 0)  # the K^T transposes
    assert sum(v for k, v in gat.items() if k[0] in ("PE", "Activation")) == 0
    # the NEFF (after neuronx-cc): the compute-only entry keeps the full kernel's TensorE / Scalar / Vector work
    # (neuronx-cc schedules a few instructions differently around the gathers: within 1% or 4 per opcode)
    print("NEFF opcodes full / nodma / gather:", {op: (nf.get(op, 0), nn.get(op, 0), ng.get(op, 0))
                                                for op in NEFF_COMPUTE})
    for op in NEFF_COMPUTE:  # neuronx-cc drops the compute-only entry's unused K^T index tiles (8 per gather call)
        slack = 3 * 8 if op == "TENSOR_SCALAR" else 0
        assert abs(nn.get(op, 0) - nf.get(op, 0)) <= max(4, 0.01 * nf.get(op, 0)) + slack, (op, nf, nn)
    assert nf.get("MATMUL", 0) > 0 and ng.get("MATMUL", 0) == 0 and ng.get("ACTIVATE", 0) == 0, ng


NEFF_COMPUTE = ("MATMUL", "LDWEIGHTS", "ACTIVATE", "TENSOR_REDUCE", "TENSOR_SCALAR", "TENSOR_TENSOR", "COPY")


def neff_counts(d, per_program=False):
    """Instructions per opcode in the compiled NEFF (neuronx-cc's per-program instruction_stats.txt tables, summed
    over both programs): {opcode: count}; per_program: [{opcode: count}] per program (nc00, nc01)."""
    import re

    per = []
    for f in sorted(d.glob("nc0*/sg00/instruction_stats.txt")):
        out = {}
        for line in f.read_text().splitlines():
            m = re.match(r"\W*([A-Z_]+(?:\(0x[0-9a-f]+\))?)\s*\W\s*(\d+)\s*\W*$", line)
            if m:
                out[m.group(1)] = out.get(m.group(1), 0) + int(m.group(2))
        per.append(out)
    if per_program:
        return per
    return {k: sum(o.get(k, 0) for o in per) for k in set().union(*per)} if per else {}
