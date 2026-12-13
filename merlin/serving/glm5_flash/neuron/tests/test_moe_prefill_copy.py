"""CPU tests (no device) of plan 14's prefill copy slot (`ops/moe_placement.py` "prefill copy slot", `ops/moe.py`
`prefill_affinities` / `ffn_fp8_prefill` / `shard_ffn`):

    python3 -m pytest -q glmflash/neuron/tests/test_moe_prefill_copy.py

- table: `moe_prefill_copies.json` validates (header; layers 3..44; 32 copies per layer, one per rank, never an expert
  the rank already holds); corrupted tables are rejected; the part indices of an expert's holders are 0..P-1;
- exactly one rank: over >= 1000 random routings (uniform, skewed toward hot experts, one expert on every row, the
  table's copied experts on every row, tiny M, n_e from 0 to M) the 32 ranks' prefill affinities scattered back to
  their global expert ids sum EXACTLY to the full routing matrix and every routed (row, expert) pair is nonzero on
  exactly one rank; a holder's rows are exactly those at chunk positions p with p mod P == j (an expert on every row:
  parts differ by at most one row per 4096-row group);
- isolation: the rank that computes a row's expert depends only on that row's routing and chunk position, never on the
  other rows of the call (every rank's affinity row is bitwise the same when the other rows change);
- the tensor mapping equals the plain-Python table mapping (`python_prefill_affinities`) bit for bit, and is
  deterministic (two evaluations bitwise equal); the per-rank mask pf_keep is a partition of the holders;
- the prefill FFN (`ffn_fp8_prefill` with a CPU stand-in kernel) of the 32 ranks with small synthetic experts sums to
  the full MoE (fp32 rounding only), the same as the parent's 9-slot path; the kernel sees E_L 10;
- the 9-slot paths are unchanged: `decode_views` gives the [:9] views (storage shared, no copy), `ffn_auto` keeps
  E_L 9 for its dispatch;
- real checkpoint (skipped without /model): `shard_ffn` stacks the 9 table experts and the copy (slot 9's FP8 bytes and
  scales equal those of the copied expert in its owner's shard), w_gu .. are views of the 10-slot stacks; with
  decode_copies=False (the latency layout's prefill halves) the same values without the 3 decode copy slots.
"""

from __future__ import annotations

import copy
import json
import os

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

R, E, K, EL = PL.EP_RANKS, PL.N_EXPERTS, moe.TOP_K, PL.EXPERTS_PER_RANK
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
LAYERS = (3, 4, 22, 44)


def slot_dict(L, r):
    return {"slot_ids": PL.slot_ids(L, r), **PL.prefill_slot_tensors(L, r)}


def routing(M, kind, g, L=3):
    """(wts [M, 8] fp32, ids [M, 8] int32) with distinct ids per row."""
    if kind == "uniform":
        sc = torch.rand(M, E, generator=g)
    elif kind == "skewed":
        sc = torch.rand(M, E, generator=g) + (torch.rand(E, generator=g) ** 8) * 3
    elif kind == "one_hot":  # one expert (a copied one) on every row
        sc = torch.rand(M, E, generator=g)
        sc[:, PL.prefill_table()[L][int(torch.randint(0, R, (1,), generator=g))]] = 10
    elif kind == "copied_all":  # the table's copied experts on every row (up to 8)
        sc = torch.rand(M, E, generator=g)
        hot = sorted(set(PL.prefill_table()[L]))[:K]
        sc[:, hot] = 10
    else:
        raise ValueError(kind)
    ids = torch.topk(sc, K, dim=-1).indices.to(torch.int32)
    wts = torch.rand(M, K, generator=g) + 0.1
    return wts / wts.sum(-1, keepdim=True) * 2.5, ids


def full_matrix(wts, ids):
    full = torch.zeros(wts.shape[0], E)
    full.scatter_(1, ids.long(), wts.float())
    return full


def scatter_ranks(wts, ids, L):
    """[R, M, E]: each rank's prefill affinities at their global expert ids."""
    out = torch.zeros(R, wts.shape[0], E)
    for r in range(R):
        aff = moe.prefill_affinities(wts, ids, slot_dict(L, r))
        assert aff.shape == (wts.shape[0], PL.PREFILL_SLOTS) and aff.dtype == torch.float32
        for s, e in enumerate(PL.prefill_experts(L, r)):
            out[r, :, e] += aff[:, s]
    return out


# --------------------------------------------------------------------------------------------- table


def test_copy_table_integrity():
    tab = PL.prefill_table()
    assert sorted(tab) == list(PL.MOE_LAYERS)
    for L, cp in tab.items():
        assert len(cp) == R
        h = PL.holders(L)
        assert sum(len(v) for v in h.values()) == E + R  # 288 table slots + 32 copies
        for r in range(R):
            assert cp[r] not in PL.experts(L, r)
            pe = PL.prefill_experts(L, r)
            assert pe[:EL] == PL.experts(L, r) and pe[EL] == cp[r] == PL.copy_expert(L, r)
            js, ps = PL.prefill_parts(L, r)
            for s, e in enumerate(pe):
                assert ps[s] == len(h[e]) and h[e][js[s]] == r
            t = PL.prefill_slot_tensors(L, r)
            assert t["pf_slot_ids"].dtype == torch.float32 and t["pf_slot_ids"].shape == (PL.PREFILL_SLOTS,)
            assert t["pf_keep"].dtype == torch.float32 and t["pf_keep"].shape == (PL.POS_PERIOD, PL.PREFILL_SLOTS)
        for e, rs in h.items():
            assert sorted(PL.prefill_parts(L, q)[0][PL.prefill_experts(L, q).index(e)] for q in rs) == list(
                range(len(rs)))
    d = json.loads(PL.PREFILL_TABLE.read_text())
    assert (d["version"], d["experts"], d["ep_ranks"], d["copy_slots_per_rank"]) == (1, 288, 32, 1)
    assert PL.validate_prefill(d) == tab


@pytest.mark.parametrize("corrupt", ["own_expert", "short", "bad_id", "missing_layer", "header", "extra_key"])
def test_corrupted_copy_tables_are_rejected(corrupt):
    d = json.loads(PL.PREFILL_TABLE.read_text())
    d = copy.deepcopy(d)
    if corrupt == "own_expert":
        d["layers"]["3"]["copy"][0] = PL.experts(3, 0)[0]
    elif corrupt == "short":
        d["layers"]["3"]["copy"] = d["layers"]["3"]["copy"][:31]
    elif corrupt == "bad_id":
        d["layers"]["5"]["copy"][7] = 288
    elif corrupt == "missing_layer":
        del d["layers"]["44"]
    elif corrupt == "header":
        d["copy_slots_per_rank"] = 2
    elif corrupt == "extra_key":
        d["layers"]["3"]["parts"] = []
    with pytest.raises(ValueError):
        PL.validate_prefill(d)


# --------------------------------------------------------------------------------------------- exactly one rank


@pytest.mark.parametrize("kind,M,n", [("uniform", 512, 300), ("skewed", 512, 300), ("one_hot", 384, 200),
                                      ("copied_all", 256, 150), ("uniform", 1, 50), ("skewed", 7, 50)])
def test_every_routed_pair_is_served_by_exactly_one_rank(kind, M, n):
    g = torch.Generator().manual_seed(sum(map(ord, kind)) * 1000 + M)
    for i in range(n):
        L = LAYERS[i % len(LAYERS)]
        wts, ids = routing(M, kind, g, L)
        per = scatter_ranks(wts, ids, L)
        full = full_matrix(wts, ids)
        assert torch.equal(per.sum(0), full)  # exact: each weight lands once, unchanged
        assert torch.equal((per != 0).sum(0), (full != 0).to(torch.int64))  # one rank per routed pair, none else


def test_parts_follow_chunk_positions():
    g = torch.Generator().manual_seed(7)
    M, L = 16384, 22
    wts, ids = routing(M, "one_hot", g, L)
    per = scatter_ranks(wts, ids, L)
    pos = torch.arange(M) % PL.POS_PERIOD
    for e, rs in PL.holders(L).items():
        if len(rs) == 1:
            continue
        for j, r in enumerate(rs):
            rows = torch.nonzero(per[r, :, e]).view(-1)
            routed = torch.nonzero((ids == e).any(1)).view(-1)
            assert torch.equal(rows, routed[pos[routed] % len(rs) == j])
        if bool((ids == e).any(1).all()):  # the expert on every row: equal parts (to one row per group)
            sizes = [int((per[r, :, e] != 0).sum()) for r in rs]
            assert max(sizes) - min(sizes) <= M // PL.POS_PERIOD, sizes


def test_keep_masks_partition_the_holders():
    for L in LAYERS:
        h = PL.holders(L)
        tot = {e: torch.zeros(PL.POS_PERIOD) for e in h}
        for r in range(R):
            k = PL.prefill_keep(L, r)
            assert k.shape == (PL.POS_PERIOD, PL.PREFILL_SLOTS) and set(k.unique().tolist()) <= {0.0, 1.0}
            for s, e in enumerate(PL.prefill_experts(L, r)):
                tot[e] += k[:, s]
        assert all(torch.equal(v, torch.ones(PL.POS_PERIOD)) for v in tot.values())


def test_rank_of_a_row_does_not_depend_on_other_rows():
    g = torch.Generator().manual_seed(11)
    M, L = 8192, 4
    wts, ids = routing(M, "skewed", g, L)
    wts2, ids2 = routing(M, "one_hot", g, L)
    keep_rows = torch.arange(0, M, 3)  # these rows stay, every other row changes
    wts2[keep_rows], ids2[keep_rows] = wts[keep_rows], ids[keep_rows]
    for r in (0, 9, 30):
        a = moe.prefill_affinities(wts, ids, slot_dict(L, r))[keep_rows]
        b = moe.prefill_affinities(wts2, ids2, slot_dict(L, r))[keep_rows]
        assert torch.equal(a, b)


@pytest.mark.parametrize("M", [16384, 4096, 1100])
def test_tensor_mapping_equals_python_mapping_and_is_deterministic(M):
    g = torch.Generator().manual_seed(M)
    wts, ids = routing(M, "skewed", g, 4)
    for r in (0, 5, 31):
        a = moe.prefill_affinities(wts, ids, slot_dict(4, r))
        b = moe.prefill_affinities(wts.clone(), ids.clone(), slot_dict(4, r))
        ref = PL.python_prefill_affinities(wts, ids, 4, r)
        assert torch.equal(a, ref) and torch.equal(a, b)


# --------------------------------------------------------------------------------------------- FFN partials


def synth_bank(H=256, I=128, seed=0):
    """Small synthetic FP8 experts (bank of 288) in the production layout: w_gu [H, 2I], w_dn [I, H] fp8 + scales."""
    g = torch.Generator().manual_seed(seed)
    gu = (torch.randn(E, H, 2 * I, generator=g) * 0.05).to(torch.float8_e4m3fn)
    dn = (torch.randn(E, I, H, generator=g) * 0.05).to(torch.float8_e4m3fn)
    gus = torch.rand(E, H // 128, 2 * I // 128, generator=g) + 0.5
    dns = torch.rand(E, I // 128, H // 128, generator=g) + 0.5
    return gu, gus, dn, dns


def cpu_kernel(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """CPU stand-in of the FP8 prefill kernel: sh + sum over slots (in slot order) of the routed expert math."""
    M, H = x.shape
    EL_ = w_gu.shape[0]
    a = aff.view(M, EL_)
    gu = moe.unrelayout_gu(w_gu.view(EL_, H, -1))  # plan 19: the kernel's argument is the [128 x 4 KiB] tile layout
    I2 = gu.shape[2]
    dn = w_dn.view(EL_, I2 // 2, H)
    out = sh.clone()
    for e in range(EL_):
        g_ = moe.dequant_blk(gu[e], w_gu_s.view(EL_, H // 128, -1)[e], torch.bfloat16).float()
        d_ = moe.dequant_blk(dn[e], w_dn_s.view(EL_, I2 // 256, -1)[e], torch.bfloat16).float()
        h = (moe.swiglu(x.float() @ g_) * a[:, e:e + 1]).to(torch.bfloat16).float()
        out = out + h @ d_
    cpu_kernel.els.append(EL_)
    return out


cpu_kernel.els = []


def rank_shard(bank, L, r, copy_slot: bool):
    gu, gus, dn, dns = bank
    slots = PL.prefill_experts(L, r) if copy_slot else PL.experts(L, r)
    w = {"w_gu" + ("10" if copy_slot else ""): gu[slots].contiguous(), "w_gu_s" + ("10" if copy_slot else ""):
         gus[slots].contiguous(), "w_dn" + ("10" if copy_slot else ""): dn[slots].contiguous(),
         "w_dn_s" + ("10" if copy_slot else ""): dns[slots].contiguous(), "slot_ids": PL.slot_ids(L, r)}
    if copy_slot:
        w.update(PL.prefill_slot_tensors(L, r))
        moe.decode_views(w)
    return w


def test_prefill_partials_sum_to_the_full_moe(monkeypatch):
    L, M, H = 22, 512, 256
    bank = synth_bank(H, I=256)  # plan 19: the kernel's gate|up tiles need I % 256 == 0 (an I-half of whole blocks)
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(M, H, generator=g)).to(torch.bfloat16)
    wts, ids = routing(M, "skewed", g, L)
    monkeypatch.setattr(moe, "router", lambda x_, w_, gate=None: (wts, ids))
    monkeypatch.setattr(moe, "shared_partial", lambda x_, w_: torch.zeros(x_.shape[0], x_.shape[1]))
    monkeypatch.setattr(moe, "prefill_tiles", lambda aff: (None, None))
    prev = moe.use_fp8_prefill_kernel(cpu_kernel)
    try:
        cpu_kernel.els.clear()
        new = sum(moe.ffn_fp8_prefill(x, {"gate": 0, **rank_shard(bank, L, r, True)}) for r in range(R))
        assert set(cpu_kernel.els) == {10}
        cpu_kernel.els.clear()
        old = sum(moe.ffn_fp8_prefill(x, {"gate": 0, **rank_shard(bank, L, r, False)}) for r in range(R))
        assert set(cpu_kernel.els) == {9}
    finally:
        moe.use_fp8_prefill_kernel(prev)
    # the full MoE: every routed (row, expert) once
    full = full_matrix(wts, ids)
    gu, gus, dn, dns = bank
    ref = torch.zeros(M, H)
    for e in range(E):
        sel = full[:, e] != 0
        if sel.any():
            g_ = moe.dequant_blk(gu[e], gus[e], torch.bfloat16).float()
            d_ = moe.dequant_blk(dn[e], dns[e], torch.bfloat16).float()
            h = (moe.swiglu(x[sel].float() @ g_) * full[sel, e:e + 1]).to(torch.bfloat16).float()
            ref[sel] += h @ d_
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    assert rel(new, ref) < 1e-6 and rel(old, ref) < 1e-6  # fp32 summation order only


def test_decode_views_share_storage_and_keep_nine_slots():
    bank = synth_bank()
    w = rank_shard(bank, 3, 0, True)
    for k in moe.COPY_KEYS:
        assert w[k].shape[0] == EL and w[k + "10"].shape[0] == PL.PREFILL_SLOTS
        assert w[k].data_ptr() == w[k + "10"].data_ptr() and w[k].is_contiguous() and w[k].storage_offset() == 0
        u8 = lambda t: t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t  # noqa: E731
        assert torch.equal(u8(w[k]), u8(w[k + "10"][:EL]))
    assert moe.prefill_weights(w)["w_gu"] is w["w_gu10"]


# --------------------------------------------------------------------------------------------- real checkpoint


@pytest.fixture(scope="module")
def ckpt():
    if not os.path.isdir(MODEL_DIR):
        pytest.skip("no checkpoint")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return Checkpoint(MODEL_DIR)


def test_shard_ffn_holds_the_copy_in_slot_9(ckpt):
    L, r = 4, 3
    w = moe.shard_ffn(ckpt, L, r, R)
    e = PL.copy_expert(L, r)
    owner = PL.owner(L)[e]
    wo = moe.shard_ffn(ckpt, L, owner, R)
    s = PL.experts(L, owner).index(e)
    for k in moe.COPY_KEYS:
        assert w[k + "10"].shape[0] == PL.PREFILL_SLOTS and w[k].shape[0] == EL
        assert w[k].data_ptr() == w[k + "10"].data_ptr()
        a, b = w[k + "10"][EL], wo[k][s]
        assert torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                           b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b)
    assert torch.equal(w["pf_slot_ids"], torch.tensor(PL.prefill_experts(L, r), dtype=torch.float32))
    assert torch.equal(w["slot_ids"], PL.slot_ids(L, r))
    nv = moe.shard_ffn(ckpt, L, r, R, views=False)
    if moe.DECODE_COPIES:  # glm-8k1k-i15-gpu plan 4: only the 13-row stacks are stored, every narrower key is a view
        assert "w_gu" not in nv and "w_gu10" not in nv and "w_gu_sc" not in nv and "w_gu13" in nv
        assert torch.equal(nv["w_gu_sc13"][:EL], w["w_gu_sc"])
        assert w["w_gu10"].data_ptr() == w["w_gu13"].data_ptr() and w["w_gu_sc"].data_ptr() == w["w_gu_sc13"].data_ptr()
        moe.decode_views(nv)
        assert torch.equal(nv["w_gu_sc"], w["w_gu_sc"]) and nv["w_gu10"].shape[0] == PL.PREFILL_SLOTS
    else:
        assert "w_gu" not in nv and "w_gu10" in nv and "w_gu_sc" in nv
        assert torch.equal(nv["w_gu_sc"], w["w_gu_sc"])


def _bits(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def _nbytes(w: dict) -> int:
    """Bytes of a shard's distinct tensor storages (views counted once)."""
    seen, n = set(), 0
    for v in w.values():
        if isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() not in seen:
            seen.add(v.untyped_storage().data_ptr())
            n += v.untyped_storage().nbytes()
    return n


def test_shard_ffn_without_decode_copies(ckpt):
    """decode_copies=False (the latency layout's prefill halves, which never decode on these shards): the 10-slot
    prefill stacks and their 9-slot views hold exactly the default shard's values, without the 3 decode copy slots and
    the owner stage's constants (3 experts' bytes per MoE layer less)."""
    L, r = 4, 3
    full = moe.shard_ffn(ckpt, L, r, R, views=False)
    lean = moe.shard_ffn(ckpt, L, r, R, views=False, decode_copies=False)
    assert moe.owner_on(full) == moe.DECODE_COPIES and not moe.owner_on(lean)
    assert "w_gu13" not in lean and "dec_slot_ids" not in lean and lean["w_gu10"].shape[0] == PL.PREFILL_SLOTS
    expert = sum(lean[k + "10"][0].nbytes for k in moe.COPY_KEYS)  # one stacked expert (FP8 bytes + block scales)
    if moe.DECODE_COPIES:
        assert _nbytes(full) - _nbytes(lean) >= PL.DECODE_COPIES * expert
        assert lean["gate_kpx"].shape[1] < full["gate_kpx"].shape[1]  # the routing kernel's 9 slots, not 12
    moe.decode_views(full)
    moe.decode_views(lean)
    for k in moe.COPY_KEYS:
        assert torch.equal(_bits(lean[k + "10"]), _bits(full[k + "10"])) and lean[k].shape[0] == EL
        assert lean[k].data_ptr() == lean[k + "10"].data_ptr()  # the 9 slots stay views (no second copy)
    for k in ("w_gu_sc", "w_dn_sc", "pf_slot_ids", "pf_keep", "slot_ids", "gate", "bias", "sh_gu", "sh_dn"):
        assert torch.equal(_bits(lean[k]), _bits(full[k])), k
