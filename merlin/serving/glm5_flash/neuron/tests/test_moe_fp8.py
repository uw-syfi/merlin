"""CPU tests (no device): the routed-row decode MoE kernel `ops/moe_fp8_nki.moe_fp8_rows_tkg` (round 4, refined in
round 7: block-interleaved stationaries + one fused scale-accumulate per PSUM tile) and its torch path
`moe.row_items` / `moe.routed_fp8_active` / `moe.ffn_fp8_active`; round 4's kernel stays as the non-default control
`ops/moe_fp8_r4_nki.moe_fp8_rows_tkg_r4` (`moe.routed_fp8_rows_r4`, `IMPLS["ffn_partial"]["fp8_rows_r4"]`). The kernels
run through the production `moe._FP8_ACTIVE[2]` / `moe._FP8_ROWS_R4[2]` calls (`wrap_nki(nki.jit(...))` on the LNC2
grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests run neuronx-cc (NKI -> BIR -> NEFF for trn2,
LNC2) and BIRSim on the compiled program, without executing anything on a device.

    python3 -m pytest -q glmflash/neuron/tests/test_moe_fp8.py          # or: python3 -m merlin.serving.glm5_flash.neuron.tests.test_moe_fp8

(m) work-item metadata (`row_items`): G / GT / affR / item_e / n equal (bitwise) a plain-Python construction by torch
    indexing, on random routings and the adversarial ones (no expert, all 9 experts on every row, one expert receiving
    all M rows, every expert receiving every row); the gather x^T G and the scatter of bf16 h by GT are exact (bitwise
    the indexed rows / columns), as the kernel computes them (bf16 operands, fp32 accumulation)
(a) synthetic kernel cases vs an fp32 dequant reference: T in {8, 32, 64} x routings {none, partial, all 9, hot expert}
(b) real weights (`shard_ffn`, layers 3 and 44, world 32; round 13: each rank's 9 experts of the placement table):
    the critical EP32 rank (most local assignments under the table) + the ranks with the fewest and the most active
    experts (others if those coincide), M in {8, 32, 64}; rank partial (router on the fp32 gate + the slot mapping on
    the rank's table `slot_ids` + kernel + shared; round 13: fp32, no final cast) vs the fp32 reference partial
    (`routed_dense_local` on fp32 input with the reference router's routing + the shared-expert shard in fp32):
    rel err <= 2e-2, routing agreement 1.0, all-active and partially active cases covered; plus a hot-expert routing
    (one expert from every row: several items) on the critical rank's real experts; one JSON row per case appended to
    logs/moe/fp8_rows.jsonl (or $GLM_MOE_FP8_ROWS)
(c) `ffn_auto` dispatch: 0 < M <= 64 -> fp8_active, 65..1024 -> dense_local, above -> fp8_prefill (round 15; cte_hybrid
    before) (dense layers: shard);
    fp8_active runs the refined kernel (`moe_fp8_nki.moe_fp8_rows_tkg`), never the control
(d) NEFF compile + BIRSim of the compiled kernel at T in {8, 32, 64} (subprocess, NKI compile cache disabled), the
    refined kernel against the fp32 reference AND against round 4's kernel compiled on identical inputs; the compiled
    program's per-item instruction mix from neuronx-cc's perf-sim of the loop body: 816 MATMULs, one fused
    scale-accumulate per PSUM tile, no GpSimd add of matmul partials, no new ScalarE compute, no compiler-inserted copy
    of a stationary
(r7) round 7's layouts and dataflow: the per-partition scale columns (`gu_scale_cols` / `dn_scale_cols`) against
    explicit loops; a numpy emulation of the refined kernel's dataflow (stride-8 stationary columns, scale columns read
    through the kernel's DMA patterns, fused fp32 accumulate order, the hs un-permute, the output DMA pattern) bitwise
    equal to an emulation of round 4's two-pass dataflow and close to the fp32 reference; the simulated refined kernel
    bitwise equal to the simulated round-4 kernel on identical inputs (synthetic and real weights)
(e) the DMA rule (HANDOFF safeguard, round 2's device fault): every runtime-offset DMA the kernel issues, recorded at
    trace time in the simulator, is an HWDGE gather from a 2-D HBM view [rows, row] with indirect_dim 0, a two-level
    pattern with a non-zero partition step that stays inside one row, and a [1, 1] int32 SBUF scalar offset: the
    counters `pos` / `pnx` for the list reads and per-item rows, the expert ids `eid` (current item: down weights and
    scales) and `enx` (next item: gate|up weights and scales) for the expert rows; no compute instruction takes a
    runtime offset; no vector offsets. Round 7 reads the per-partition scale columns exactly like round 4 read its
    replicated scale rows (same DMA form, smaller rows).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Before anything imports the lite runtime: CPU simulation of NKI calls, the trn2 / LNC2 target from the environment
# (never from the Neuron runtime, which would open a device).
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops.common import rel_err  # noqa: E402

TOL = 2e-2
ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_MOE_FP8_ROWS", ROOT / "logs/moe/fp8_rows.jsonl"))  # one JSON row per case
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
EL, H, I = 9, 4096, 2048


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_moe_fp8", kernel="moe_fp8_rows_tkg")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# --------------------------------------------------------------------------------------------- routings


def routing(T: int, kind: str, seed: int = 0, el: int = EL) -> torch.Tensor:
    """[T, el] fp32 affinities (0 = unselected, weights in [0.1, 1.1)): none, partial (5 experts), all9 (every expert
    from >= 1 row), hot (expert 4 from every row + 3 others), full (every expert from every row), random (8 of the
    local experts per row, like a rank owning many of a row's top-8)."""
    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(T, el)
    if kind == "none":
        return aff
    if kind == "full":
        return torch.rand(T, el, generator=g) + 0.1
    if kind == "random":
        for t in range(T):
            cols = torch.randperm(el, generator=g)[:min(8, el)]
            aff[t, cols] = torch.rand(len(cols), generator=g) + 0.1
        return aff
    active = {"partial": [1, 3, 5, 7, 8], "all9": list(range(el)), "hot": [0, 4, 6, 8]}[kind]
    for e in active:
        rows = torch.rand(T, generator=g) < 0.4
        rows[(3 * e) % T] = True
        if kind == "hot" and e == 4:
            rows[:] = True
        aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


# --------------------------------------------------------------------------------------------- (m) work items


def items_reference(aff: torch.Tensor, Tb: int):
    """`row_items` built with plain Python loops and torch indexing (the specification)."""
    M, el = aff.shape
    W = el * (-(-M // Tb))
    G = torch.zeros(W + 1, M, Tb)
    affs = torch.zeros(W, Tb)
    item_e = torch.zeros(W + 1, dtype=torch.int32)
    w = 0
    for e in range(el):
        rows = torch.nonzero(aff[:, e] != 0).view(-1).tolist()  # ascending rows
        for c in range(0, len(rows), Tb):
            for s, t in enumerate(rows[c:c + Tb]):
                G[w, t, s] = 1.0
                affs[w, s] = aff[t, e]
            item_e[w] = e
            w += 1
    GT = G[:W].transpose(1, 2)
    affR = affs.view(W, 1, Tb).expand(W, 128, Tb).reshape(W, 128 * Tb)
    return (G.reshape(W + 1, M * Tb).to(torch.bfloat16), GT.reshape(W, Tb * M).to(torch.bfloat16), affR,
            item_e.view(W + 1, 1), torch.tensor([[w]], dtype=torch.int32))


ITEM_CASES = [(M, kind, seed) for M in (8, 32, 64) for kind in ("none", "partial", "all9", "hot", "full", "random")
              for seed in (0, 1)]


@pytest.mark.parametrize("M,kind,seed", ITEM_CASES)
def test_row_items_match_torch_indexing(M, kind, seed):
    aff = routing(M, kind, seed=17 * M + seed)
    Tb = moe.item_rows(M)
    got = moe.row_items(aff, Tb)
    ref = items_reference(aff, Tb)
    names = ("G", "GT", "affR", "item_e", "n")
    for name, a, b in zip(names, got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape, (name, a.dtype, b.dtype, a.shape, b.shape)
        assert torch.equal(a, b), name
    n = int(got[4])
    # every assignment lands in exactly one slot, with its own weight
    assert int(got[0].float().sum()) == int((aff != 0).sum()) and not got[0][-1].any()
    slot_w = got[2].view(-1, 128, Tb)[:, 0]
    assert torch.equal(torch.sort(slot_w[slot_w != 0]).values, torch.sort(aff[aff != 0]).values)
    assert n <= got[1].shape[0] and all(int(e) == 0 for e in got[3][n:].view(-1))
    _record(dict(kind="row_items", M=M, routing=kind, seed=seed, items=n, capacity=got[1].shape[0],
                 max_rows_per_expert=int((aff != 0).sum(0).max()), bitwise_equal=True, ok=True))


def _single_slot(M: int, e: int) -> torch.Tensor:
    aff = torch.zeros(M, EL)
    aff[M // 3, e] = 0.5
    return aff


@pytest.mark.parametrize("M", [8, 32, 64])
def test_first_item_expert_is_item_e0(M):
    """i15 plan 13: the prologue key e_first (`first_item_expert`) equals `row_items`' item_e[0] bitwise (dtype, shape,
    value) on every routing kind and seed, the empty routing (n = 0 -> 0), a single active slot (each slot), and
    routings with plan 2's keep mask applied (padded rows routed nowhere, incl. every row padded)."""
    Tb = moe.item_rows(M)
    cases = [routing(M, kind, seed=31 * M + seed) for kind in ("none", "partial", "all9", "hot", "full", "random")
             for seed in range(4)]
    cases += [_single_slot(M, e) for e in range(EL)]
    g = torch.Generator().manual_seed(M)
    for kept in (0, 1, M // 2, M - 1):  # keep_routing: the engine's empty rows get weight 0 (no routed work)
        keep = torch.zeros(M, 1)
        keep[:kept] = 1.0
        cases.append(routing(M, "random", seed=kept) * keep)
        cases.append(torch.where(torch.rand(M, EL, generator=g) < 0.2, torch.rand(M, EL, generator=g) + 0.1,
                                 torch.zeros(())) * keep)
    for aff in cases:
        e_first = moe.first_item_expert(aff, Tb)
        item_e = moe.row_items(aff, Tb)[3]
        assert e_first.dtype == item_e.dtype == torch.int32 and e_first.shape == (1, 1), (e_first.dtype, e_first.shape)
        assert torch.equal(e_first, item_e[:1]), (int(e_first), int(item_e[0]))
        hit = (aff != 0).any(0).nonzero().view(-1)
        assert int(e_first) == (int(hit[0]) if len(hit) else 0)
    _record(dict(kind="first_item_expert", M=M, cases=len(cases), bitwise_equal=True, ok=True))


@pytest.mark.parametrize("M,case", [(M, c) for M in (32, 64) for c in ("none", "single", "hot", "random")])
def test_kernel_e0_matches_item_e0_path(M, case):
    """i15 plan 13: the simulated kernel keyed on e_first gives bitwise the output of the same kernel keyed on item_e[0]
    (e_first replaced by item_e[0], the parent's prologue key), incl. n = 0 and a single active slot."""
    x, w, _ = synthetic(M, "partial")
    aff = {"none": torch.zeros(M, EL), "single": _single_slot(M, 6)}.get(case)
    if aff is None:
        aff = routing(M, case, seed=5)
    args = moe.kernel_args(x, aff, w)
    parent = args[:-1] + (args[8][:1].contiguous(),)
    a = moe._FP8_ACTIVE[moe.KERNEL_PROGS](*args)
    b = moe._FP8_ACTIVE[moe.KERNEL_PROGS](*parent)
    assert torch.equal(a, b)


def test_gather_and_scatter_are_exact():
    """The kernel's one-hot gather (x^T G, bf16 operands, fp32 accumulation) and scatter (h G^T) select bf16 values
    exactly: bitwise the indexed rows / columns (fp32 matmuls of 0/1 x bf16 values add one nonzero product)."""
    g = torch.Generator().manual_seed(5)
    for M, kind in ((64, "hot"), (32, "all9"), (64, "full")):
        aff = routing(M, kind, seed=M)
        Tb = moe.item_rows(M)
        G, GT, _, item_e, n = moe.row_items(aff, Tb)
        x = (torch.randn(M, H, generator=g) * 3).to(torch.bfloat16)
        for w in range(int(n)):
            Gw = G[w].view(M, Tb).float()
            xg = (x.float().t() @ Gw)  # [H, Tb] fp32: the PSUM result
            rows = [int(torch.nonzero(Gw[:, s]).view(-1)[0]) if Gw[:, s].any() else -1 for s in range(Tb)]
            want = torch.stack([x[t].float() if t >= 0 else torch.zeros(H) for t in rows], 1)
            assert torch.equal(xg, want) and torch.equal(xg.to(torch.bfloat16).float(), xg)
            h = (torch.randn(I // 2, Tb, generator=g) * 2).to(torch.bfloat16)  # h^T of one program
            hf = h.float() @ GT[w].view(Tb, M).float()  # [I/2, M] scattered
            for s, t in enumerate(rows):
                if t >= 0:
                    assert torch.equal(hf[:, t], h[:, s].float())
            used = {t for t in rows if t >= 0}
            assert all(not hf[:, t].any() for t in range(M) if t not in used)
            assert used and all(aff[t, int(item_e[w])] != 0 for t in used)  # the item's rows route to its expert
    _record(dict(kind="gather_scatter_exact", cases=3, ok=True))


def test_replicated_scale_layouts():
    s = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
    r = moe.replicate_rows(s, parts=5)
    assert r.shape == (2, 5 * 12) and r.is_contiguous()
    for e in range(2):
        assert torch.equal(r[e].view(5, 12), s[e].reshape(1, 12).expand(5, 12))
    gs = torch.rand(EL, H // 128, 2 * I // 128)
    gr = moe.replicate_gu_scales(gs)
    KB, IBh = H // 128, I // 128 // 2
    assert gr.shape == (EL, 2 * 128 * KB * 2 * IBh) and gr.is_contiguous()
    v = gr.view(EL, 2, 128, KB, 2, IBh)
    for p in range(2):
        for g in range(2):  # program p, gate (g 0) / up (g 1) block b of its half = column g*IB + p*IBh + b
            want = gs[:, :, g * 2 * IBh + p * IBh:g * 2 * IBh + (p + 1) * IBh]
            assert torch.equal(v[:, p, 0, :, g, :], want) and torch.equal(v[:, p, 127, :, g, :], want)


def test_scale_column_layouts():
    """Round 7's per-partition scale columns against explicit loops, and the interleave property they encode: output
    partition q of a stride-8 window holds features 8q .. 8q+7 of the window, all in its 128-block q // 16."""
    g = torch.Generator().manual_seed(11)
    KB, IB, NBH = H // 128, I // 128, H // 128
    IBh = IB // 2
    gs = torch.rand(EL, KB, 2 * IB, generator=g)
    ds = torch.rand(EL, IB, NBH, generator=g)
    gc, dc = moe.gu_scale_cols(gs), moe.dn_scale_cols(ds)
    assert gc.shape == (EL, 2 * 128 * KB * 2) and dc.shape == (EL, 128 * IB * (NBH // 8))
    assert gc.is_contiguous() and dc.is_contiguous() and gc.dtype == dc.dtype == torch.float32
    gv, dv = gc.view(EL, 2, 128, KB, 2), dc.view(EL, 128, IB, NBH // 8)
    for q in range(128):
        assert all((8 * q + t) // 128 == q // 16 for t in range(8))
        for p in range(2):
            for gg in range(2):  # program p's gate (gg 0) / up (gg 1) column: block gg*IB + p*IBh + q // 16
                assert torch.equal(gv[:, p, q, :, gg], gs[:, :, gg * IB + p * IBh + q // 16])
        for G_ in range(NBH // 8):
            assert torch.equal(dv[:, q, :, G_], ds[:, :, 8 * G_ + q // 16])
    w = dict(w_gu_s=gs, w_dn_s=ds)
    r4 = moe.round4_scales(w)
    assert torch.equal(r4["w_gu_sr"], moe.replicate_gu_scales(gs)) and torch.equal(r4["w_dn_sr"], moe.replicate_rows(ds))


def _bf16(a):
    """fp32 numpy -> bf16 (round to nearest even, torch) -> fp32 numpy."""
    import numpy as np

    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def emulate_rows_kernel(x, w, aff, refined: bool):
    """Numpy emulation of one rank's routed partial as the kernel computes it, per LNC program and work item, in fp32:
    the gather, the 128x128 block partials (computed once per block row as stationary^T @ moving), the scale and the
    accumulate (fp32 multiply, then fp32 add; the first gate|up block row a scaled write), the clamped SwiGLU times the
    slot weight rounded once to bf16, the exact scatter and the down projection. refined=True follows round 7's index
    maps: stride-8 stationary columns (output partition q <- column window + 8q + t), scale columns read from
    w_gu_sc / w_dn_sc through the kernel's DMA patterns, one scale-accumulate per (kb, g) / (ib, G) tile, the hs
    un-permute (hs[s, 8q + t] <- ps_t[s, 128t + q]) and the output DMA pattern; refined=False follows round 4's natural
    block layout with the replicated scale rows. -> parts [2, H, M] fp32."""
    import numpy as np

    M = x.shape[0]
    Tb = moe.item_rows(M)
    G_, GT_, affR, item_e, n = moe.row_items(aff, Tb)
    n = int(n)
    Wgu = w["w_gu"].float().numpy().reshape(EL, H, 2 * I)  # fp8 values in fp32 (exact)
    Wdn = w["w_dn"].float().numpy().reshape(EL, I, H)
    xs = x.float().numpy()
    KB, IB, NBH = H // 128, I // 128, H // 128
    P, IBh, Ih, IL = 2, I // 256, I // 2, 8
    NGD = NBH // IL
    gsc_row, dsc_row = w["w_gu_sc"].numpy(), w["w_dn_sc"].numpy()
    gsr_row, dsr_row = w["w_gu_sr"].numpy(), w["w_dn_sr"].numpy()
    parts = np.zeros((P, H, M), np.float32)
    for p in range(P):
        acc_y = np.zeros((128, NGD, IL, M) if refined else (128, NBH, M), np.float32)
        for j in range(n):
            e = int(item_e[j])
            Gm = G_[j].float().numpy().reshape(M, Tb)
            xg = (xs.T @ Gm).astype(np.float32)  # [H, Tb] exact (one-hot selection of bf16 values)
            affs = affR[j].numpy().reshape(128, Tb)
            if refined:
                gsc = gsc_row[e, p * 128 * KB * 2:(p + 1) * 128 * KB * 2].reshape(128, KB * 2)  # the DMA pattern
                acc = np.zeros((128, 2, IL, Tb), np.float32)
            else:
                gus = gsr_row[e, p * 128 * KB * 2 * IBh:(p + 1) * 128 * KB * 2 * IBh].reshape(128, KB, 2, IBh)
                acc = np.zeros((128, 2, IBh, Tb), np.float32)
            for kb in range(KB):
                mov = xg[kb * 128:(kb + 1) * 128]  # [128 k, Tb]
                for g in range(2):
                    blk = Wgu[e, kb * 128:(kb + 1) * 128, g * I + p * Ih:g * I + (p + 1) * Ih]  # [k, i of the half]
                    part = (blk.T @ mov).astype(np.float32)  # [i, Tb]: every block partial, fp32
                    for t in range(IL if refined else IBh):
                        if refined:  # stationary(t) = columns t, t+8, ..: partition q <- feature 8q + t
                            pt, sc = part[t + IL * np.arange(128)], gsc[:, kb * 2 + g:kb * 2 + g + 1]
                        else:  # block b = t: partition r <- feature 128b + r, the block's replicated scale
                            pt, sc = part[t * 128:(t + 1) * 128], gus[:, kb, g, t:t + 1]
                        prod = (pt * sc).astype(np.float32)
                        acc[:, g, t] = prod if kb == 0 else (acc[:, g, t] + prod).astype(np.float32)
            gate, up = acc[:, 0], acc[:, 1]
            sg = np.minimum(gate, np.float32(10.0))
            sg = (sg / (np.float32(1.0) + np.exp(-sg))).astype(np.float32)  # silu (same function for both layouts)
            su = np.clip(up, np.float32(-10.0), np.float32(10.0))
            hh = _bf16((sg * su).astype(np.float32) * affs[:, None, :])  # [128, 8, Tb]: ONE bf16 rounding
            hs = np.zeros((Tb, Ih), np.float32)
            for t in range(IL):  # transposes: ps_t[s, 128t + q] = h[q, t, s]
                if refined:
                    hs[:, IL * np.arange(128) + t] = hh[:, t, :].T  # the un-permuting PSUM -> SBUF copy
                else:
                    hs[:, t * 128:(t + 1) * 128] = hh[:, t, :].T
            GTm = GT_[j].float().numpy().reshape(Tb, M)
            hf = (hs.T @ GTm).astype(np.float32)  # [Ih, M] exact scatter
            if refined:
                dsc = dsc_row[e].reshape(128, IB * NGD)[:, p * IBh * NGD:(p + 1) * IBh * NGD]  # the DMA pattern
            else:
                dns = dsr_row[e].reshape(128, IB, NBH)[:, p * IBh:(p + 1) * IBh]
            for ib in range(IBh):
                rows = Wdn[e, p * Ih + ib * 128:p * Ih + (ib + 1) * 128]  # [128 i, H]
                part = (rows.T @ hf[ib * 128:(ib + 1) * 128]).astype(np.float32)  # [H, M]
                if refined:
                    for gq in range(NGD):
                        sc = dsc[:, ib * NGD + gq:ib * NGD + gq + 1]
                        for t in range(IL):
                            pt = part[gq * 1024 + t + IL * np.arange(128)]
                            acc_y[:, gq, t] = (acc_y[:, gq, t] + (pt * sc).astype(np.float32)).astype(np.float32)
                else:
                    for nb in range(NBH):
                        prod = (part[nb * 128:(nb + 1) * 128] * dns[:, ib, nb:nb + 1]).astype(np.float32)
                        acc_y[:, nb] = (acc_y[:, nb] + prod).astype(np.float32)
        if refined:  # the output DMA: partition q -> rows 1024 G + 8q + t
            flat = parts[p].reshape(-1)
            for q in range(128):
                for gq in range(NGD):
                    off = q * IL * M + gq * 1024 * M
                    flat[off:off + IL * M] = acc_y[q, gq].reshape(-1)
        else:
            parts[p] = acc_y.transpose(1, 0, 2).reshape(H, M)
    return parts


@pytest.mark.parametrize("T,kind", [(8, "partial"), (32, "all9"), (64, "hot")])
def test_block_interleaved_dataflow_numpy(T, kind):
    """Verification step 1: the refined dataflow's index maps are a pure relabeling. Bitwise equal to round 4's
    two-pass dataflow (same fp32 operations in the same order), close to the fp32 reference."""
    x, w, aff = synthetic(T, kind, seed=5 * T + len(kind))
    new = emulate_rows_kernel(x, w, aff, refined=True)
    old = emulate_rows_kernel(x, w, aff, refined=False)
    y = torch.from_numpy(new.sum(0).T.copy())
    err = rel_err(y, routed_ref_fp32(x, w, aff))
    _record(dict(kind="numpy_emulation", T=T, routing=kind, bitwise_vs_round4=bool((new == old).all()), rel_err=err,
                 ok=bool((new == old).all()) and err <= 1e-4))
    assert (new == old).all(), float(abs(new - old).max())
    assert err <= 1e-4, err


# --------------------------------------------------------------------------------------------- (a) synthetic


def _deq(w, s):
    """[E, O, I] fp8 x [E, O/128, I/128] -> fp32 (the exact block dequant)."""
    E, O, Ii = w.shape
    no, ni = s.shape[1:]
    return (w.float().view(E, no, O // no, ni, Ii // ni) * s.view(E, no, 1, ni, 1)).view(E, O, Ii)


def synthetic(T: int, kind: str, seed: int = 0):
    """Random FP8 experts (Trainium e4m3 range |w| <= 224, block scales ~1e-3, laid out like `shard_ffn`: the round-7
    scale columns, plus round 4's replicated rows for the control kernel), rows x [T, H] bf16 and `routing(T, kind)`
    affinities."""
    g = torch.Generator().manual_seed(seed)
    f8 = lambda *s: (torch.randn(*s, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn)  # noqa: E731
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    gs = torch.rand(EL, H // 128, 2 * I // 128, generator=g) * 2e-3 + 1e-4
    ds = torch.rand(EL, I // 128, H // 128, generator=g) * 2e-3 + 1e-4
    w = dict(w_gu=f8(EL, H, 2 * I), w_gu_s=gs, w_dn=f8(EL, I, H), w_dn_s=ds,
             w_gu_sc=moe.gu_scale_cols(gs), w_dn_sc=moe.dn_scale_cols(ds))
    w.update(moe.round4_scales(w))
    return x, w, routing(T, kind, seed=seed + 1)


def routed_ref_fp32(x, w, aff):
    """fp32 reference of the routed partial: exact dequant, fp32 matmuls, clamped SwiGLU x affinity in fp32 rounded to
    bf16 once (the kernel's single rounding before the down projection), fp32 down projection and expert sum."""
    gu, dn = _deq(w["w_gu"], w["w_gu_s"]), _deq(w["w_dn"], w["w_dn_s"])
    y = torch.zeros(x.shape[0], H)
    for e in range(w["w_gu"].shape[0]):
        if not bool((aff[:, e] != 0).any()):
            continue
        a = x.float() @ gu[e]
        h = moe.swiglu(a) * aff[:, e:e + 1]
        y += h.to(torch.bfloat16).float() @ dn[e]
    return y


SYNTH = [(T, kind) for T in (8, 32, 64) for kind in ("none", "partial", "all9", "hot")]


@pytest.mark.parametrize("T,kind", SYNTH)
def test_kernel_synthetic(T, kind):
    x, w, aff = synthetic(T, kind, seed=T * 10 + len(kind))
    n_act = int((aff != 0).any(0).sum())
    items = int(moe.row_items(aff, moe.item_rows(T))[4])
    t0 = time.time()
    y = moe.routed_fp8_active(x, aff, w)  # production call: _FP8_ACTIVE[2] (refined kernel) under the NKI simulator
    sim_s = time.time() - t0
    y4 = moe.routed_fp8_rows_r4(x, aff, w)  # round 4's kernel (the control) on identical inputs
    r = routed_ref_fp32(x, w, aff)
    err = rel_err(y, r) if n_act else float(y.abs().max())
    d4 = float((y - y4).abs().max())
    _record(dict(kind="synthetic", T=T, routing=kind, n_active=n_act, items=items, rel_err=err,
                 vs_round4_max_abs=d4, vs_round4_bitwise=torch.equal(y, y4),
                 ok=err <= (1e-3 if n_act else 0.0) and torch.equal(y, y4), sim_s=round(sim_s, 1)))
    assert y.shape == (T, H) and y.dtype == torch.float32
    if n_act == 0:
        assert torch.count_nonzero(y) == 0 and torch.count_nonzero(y4) == 0  # no item: the partial is exactly 0
    else:
        assert err <= 1e-3, err  # same math as the reference up to fp32 summation order
    # the same fp32 multiply then add per partial, kb / ib ascending, items in list order: round 4's result exactly
    assert torch.equal(y, y4), d4
    if kind == "hot":  # the hot expert (all T rows) spans ceil(T / Tb) items: several when T > 16
        assert items >= n_act + (-(-T // moe.item_rows(T))) - 1 and (items > n_act or T <= moe.ITEM_ROWS)


# --------------------------------------------------------------------------------------------- (p34) ScalarE + GpSimd


def _vector_route_kernel(windows=()):
    """i15 plan 34: the kernel with DN_ACT_POOL_WINDOWS = `windows` (() = every down window on the fused VectorE
    scale-accumulate: the parent's kernel), loaded from a copy of moe_fp8_nki.py under its own file name (the NKI
    compile cache keys a kernel by file basename + source), wrapped as `moe._FP8_ACTIVE[2]` is."""
    import importlib.util
    import tempfile

    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki as K

    src = Path(K.__file__).read_text()
    old = "DN_ACT_POOL_WINDOWS = (-1,)\n"
    assert src.count(old) == 1
    tag = "vec" if not windows else "w" + "".join(str(-g) for g in windows)
    f = Path(tempfile.mkdtemp()) / f"moe_fp8_nki_p34{tag}.py"
    f.write_text(src.replace(old, f"DN_ACT_POOL_WINDOWS = {tuple(windows)!r}\n"))
    spec = importlib.util.spec_from_file_location(f"moe_fp8_nki_p34{tag}", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return wrap_nki(nki.jit(mod.moe_fp8_rows_tkg))


P34 = [(64, "all9"), (64, "hot"), (64, "none"), (64, "full"), (64, "single"), (32, "all9"), (32, "hot"),
       (8, "all9")]


@pytest.mark.parametrize("T,kind", P34)
def test_plan34_act_pool_bitwise_parent(T, kind):
    """Plan 34: the kernel (last down window on ScalarE scale + GpSimd add at M 64) is bitwise the parent's (every
    window on the fused VectorE scale-accumulate) under the NKI simulator; M 32 / 8 take the parent's route (same
    trace), so they must match too. W2 (windows 2 and 3 off VectorE) is checked at M 64 all9 / hot."""
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki as K

    assert K.DN_ACT_POOL_WINDOWS == (-1,)
    x, w, aff = synthetic(T, "all9" if kind in ("single", "full") else kind, seed=34 + T)
    if kind == "single":
        aff = _single_slot(T, 8)
    elif kind == "full":
        aff = routing(T, "full", seed=3)  # every expert from every row: 4 overflow items per expert at M 64
    args = moe.kernel_args(x, aff, w)
    new = moe._FP8_ACTIVE[moe.KERNEL_PROGS](*args)
    par = _vector_route_kernel(())(*args)
    nd = int((new.view(torch.int32) != par.view(torch.int32)).sum())
    zero_sign_only = nd > 0 and torch.equal(new, par)
    variants = {}
    if T == 64 and kind in ("all9", "hot"):
        w2 = _vector_route_kernel((-2, -1))(*args)
        variants["W2_bitwise"] = torch.equal(w2.view(torch.int32), par.view(torch.int32))
    _record(dict(kind="plan34_bitwise", T=T, routing=kind, items=int(args[9]), n_diff_bits=nd,
                 zero_sign_only=zero_sign_only, **variants, ok=nd == 0 and all(variants.values())))
    assert nd == 0, (nd, zero_sign_only)
    assert all(variants.values()), variants


# --------------------------------------------------------------------------------------------- (b) real weights


@pytest.fixture(scope="module")
def ckpt():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    return Checkpoint(cfg.model_dir), cfg


def ffn_input(ck, cfg, layer: int, M: int, seed: int = 0) -> torch.Tensor:
    """[M, 4096] bf16: post_attention_layernorm(embedding(random tokens)), as in test_moe.ffn_input."""
    from merlin.serving.glm5_flash.reference import ops as R

    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab_size, (M,), generator=g)
    e = F.embedding(ids, ck.raw("embed_tokens.weight")).float()
    return R.rms_norm(e, ck.get(f"layers.{layer}.post_attention_layernorm.weight"), cfg.rms_norm_eps).to(torch.bfloat16)


def reference_routing(ck, cfg, layer, x):
    from merlin.serving.glm5_flash.reference import ops as R

    p = f"layers.{layer}.mlp."
    return R.router(x.float(), ck.get(p + "gate.weight"), ck.get(p + "gate.e_score_correction_bias"),
                    top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=cfg.norm_topk_prob)


def pick_ranks(idx_ref, world: int, layer: int):
    """The critical rank (most local assignments; ties: more active experts, lower id) plus the ranks with the fewest
    and the most active local experts, distinct (filled up with the next-heaviest ranks); round 13: each expert on the
    rank holding it under the placement table."""
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    assert world == PL.EP_RANKS
    own = PL.owner(layer)
    owner = torch.tensor([[own[int(e)] for e in row] for row in idx_ref.tolist()])
    load = [int((owner == r).sum()) for r in range(world)]
    nact = [len(set((idx_ref[owner == r]).tolist())) for r in range(world)]
    by_load = sorted(range(world), key=lambda r: (-load[r], -nact[r], r))
    picks = [by_load[0]]
    for r in (min(range(world), key=lambda r: (nact[r], r)), max(range(world), key=lambda r: (nact[r], -load[r]))):
        if r not in picks:
            picks.append(r)
    for r in by_load:
        if len(picks) == 3:
            break
        if r not in picks:
            picks.append(r)
    return picks, load, nact


def shared_fp32(x, w):
    f32 = torch.float32
    gu = F.linear(x.float(), moe.dequant_blk(w["sh_gu"], w["sh_gu_s"], f32))
    return F.linear(moe.swiglu(gu), moe.dequant_blk(w["sh_dn"], w["sh_dn_s"], f32))


REAL = [(L, M) for L in (3, 44) for M in (8, 32, 64)]
_COVERAGE: dict = {"all_active": 0, "some_inactive": 0, "hot": 0}


@pytest.mark.parametrize("layer,M", REAL)
def test_real_weights_rank_partials(ckpt, layer, M):
    ck, cfg = ckpt
    world = 32
    x = ffn_input(ck, cfg, layer, M)
    wts_ref, idx_ref = reference_routing(ck, cfg, layer, x)
    ranks, load, nact = pick_ranks(idx_ref, world, layer)
    for r in ranks:
        w = moe.shard_ffn(ck, layer, r, world, cfg)
        assert torch.equal(w["gate_f32"], w["gate"].float())  # the decode router's load-time copy: same values
        # routing agreement: this rank's (replicated) router on the fp32 gate vs the reference router, top-8 sets
        wts, ids = moe.router(x, w, gate=w["gate_f32"])
        same = (ids.long().sort(1).values == idx_ref.sort(1).values).all(1)
        agree = same.float().mean().item()
        # reference partial: the reference routing, every local expert in fp32, + the shared shard in fp32
        aff_ref, _ = moe.local_affinities(wts_ref, idx_ref.to(torch.int32), w["slot_ids"])
        ref = moe.routed_dense_local(x.float(), aff_ref, moe.untile_gu(w)) + shared_fp32(x, w)  # plan 19: natural
        aff = moe.local_affinities_dense(wts, ids, w["slot_ids"])
        assert torch.equal(aff, moe.local_affinities(wts, ids, w["slot_ids"])[0])  # same affinities
        n_active = int((aff != 0).any(0).sum())
        items = int(moe.row_items(aff, moe.item_rows(M))[4])
        t0 = time.time()
        out = moe.ffn_fp8_active(x, w)  # router + slot mapping + work items + kernel (simulated) + shared, fp32
        sim_s = time.time() - t0
        assert "w_gu_sr" not in w and "w_dn_sr" not in w  # production shard: round 7's scale columns only
        w.update(moe.round4_scales(w))
        out4 = moe.ffn_fp8_rows_r4(x, w)  # round 4's kernel (the control) on identical inputs
        # i15 plan 21: the default routes in the NKI kernel (its own bf16-matmul choice values: on the CPU simulator
        # not bitwise torch's router); round 4's control routes in torch, so the bitwise kernel check runs the torch
        # glue (ROUTE_KERNEL off) and the routing kernel's partial is held to plan 21's 1e-5 of it
        prev_rk, moe.ROUTE_KERNEL = moe.ROUTE_KERNEL, False
        try:
            out_glue = moe.ffn_fp8_active(x, w)
        finally:
            moe.ROUTE_KERNEL = prev_rk
        if moe.owner_on(w):  # glm-8k1k-i15-gpu plan 4: the fused path computes the rank's OWNED 12 decode slots
            from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

            own = moe.route_tables(x, w, None, debug=True)[10].cpu()[0:1]
            aff12 = moe.local_affinities_dense(wts, ids, w["dec_slot_ids"]) * own
            ws = {k: w[k + "13"][PL.decode_slot_rows()] for k in moe.STACK_KEYS}
            ws[moe.GU_TILED] = w[moe.GU_TILED]
            out_own = moe.routed_fp8_active(x, aff12, ws) + moe.shared_partial(x, w)
            assert rel_err(out, out_own) <= 1e-5, (layer, M, r, rel_err(out, out_own))
            out = out_glue  # the 9-slot checks below: the torch glue over the rank's home slots
        assert rel_err(out, out_glue) <= 1e-5, (layer, M, r, rel_err(out, out_glue))
        err = rel_err(out, ref)
        row_err = ((out.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30)).max().item()
        same4 = torch.equal(out_glue, out4)
        ok = err <= TOL and agree == 1.0 and same4
        _COVERAGE["all_active"] += n_active == moe.N_EXPERTS // world
        _COVERAGE["some_inactive"] += 0 < n_active < moe.N_EXPERTS // world
        _record(dict(kind="real", layer=layer, M=M, world=world, rank=r, critical=r == ranks[0], load=load[r],
                     n_active=n_active, items=items, rel_err=err, max_row_rel_err=row_err, route_agree=agree, ok=ok,
                     vs_round4_bitwise=same4, sim_s=round(sim_s, 1), impl="fp8_active (round 7 refined)",
                     ref="routed_dense_local fp32 + shared fp32"))
        assert out.dtype == torch.float32 and out.shape == (M, H)  # round 13: the fp32 partial (no final cast)
        assert agree == 1.0, (layer, M, r, agree)
        assert err <= TOL, (layer, M, r, err)
        assert same4, float((out.float() - out4.float()).abs().max())
    if M >= 32:  # a hot expert on the critical rank's real experts: one expert routed from every row
        r = ranks[0]
        w = moe.shard_ffn(ck, layer, r, world, cfg)
        aff = routing(M, "hot", seed=layer * 100 + M)
        y = moe.routed_fp8_active(x, aff, w)
        w.update(moe.round4_scales(w))
        y4 = moe.routed_fp8_rows_r4(x, aff, w)
        from merlin.serving.glm5_flash.service.selftest import moe_reference

        err = rel_err(y, moe_reference(x, w, aff))
        items = int(moe.row_items(aff, moe.item_rows(M))[4])
        _COVERAGE["hot"] += 1
        _record(dict(kind="real_hot", layer=layer, M=M, world=world, rank=r, critical=True, items=items,
                     n_active=int((aff != 0).any(0).sum()), rel_err=err, ok=err <= 1e-3 and torch.equal(y, y4),
                     vs_round4_bitwise=torch.equal(y, y4), impl="fp8_active (round 7 refined)",
                     ref="selftest.moe_reference (fp32 dequant, one bf16 rounding of h)"))
        assert err <= 1e-3, (layer, M, err)
        assert torch.equal(y, y4), float((y - y4).abs().max())


def test_real_weights_coverage():
    """HANDOFF item 2 asks for all-active, partially active and hot-expert cases."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    if sum(_COVERAGE.values()) == 0:
        pytest.skip("run together with test_real_weights_rank_partials")
    assert _COVERAGE["all_active"] >= 1 and _COVERAGE["some_inactive"] >= 1 and _COVERAGE["hot"] >= 1, _COVERAGE


# --------------------------------------------------------------------------------------------- (c) dispatch


def test_ffn_auto_dispatch(monkeypatch):
    assert moe.IMPLS["ffn_partial"]["fp8_active"] is moe.ffn_fp8_active
    assert moe.ffn_partial is moe.ffn_auto and moe.IMPLS["ffn_partial"]["auto"] is moe.ffn_auto
    assert moe.IMPLS["ffn_partial"]["fp8_rows_r4"] is moe.ffn_fp8_rows_r4  # the control is a separate, explicit impl
    from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig

    assert EngineConfig().ffn_impl == "auto"  # the engine's default FFN impl is ffn_auto: no env flag involved
    calls = []
    for name in ("ffn_fp8_active", "ffn_dense_local", "ffn_cte_hybrid", "ffn_fp8_prefill"):
        monkeypatch.setattr(moe, name, lambda x, w, _n=name: calls.append(_n))
    moe_w = {"gate": None, "w_gu": torch.empty(EL, 1, 1)}
    expect = {1: "ffn_fp8_active", 8: "ffn_fp8_active", 32: "ffn_fp8_active", 64: "ffn_fp8_active",
              65: "ffn_dense_local", 512: "ffn_dense_local", 1024: "ffn_dense_local", 1025: "ffn_fp8_prefill",
              8192: "ffn_fp8_prefill", 16384: "ffn_fp8_prefill"}  # round 15: the prefill FP8 kernel (not cte_hybrid)
    for M, impl in expect.items():
        calls.clear()
        moe.ffn_auto(torch.empty(M, 1), moe_w)
        assert calls == [impl], (M, calls)
    calls.clear()
    moe.ffn_auto(torch.empty(32, 1), {"sh_gu": None})  # dense FFN layer: the shard only
    assert calls == ["ffn_dense_local"]


def test_default_path_runs_the_refined_kernel(monkeypatch):
    """Activation (CPU): the default decode path ffn_auto (0 < M <= 64) -> ffn_fp8_active -> routed_fp8_active runs the
    production kernel object `moe._FP8_ACTIVE`, built from the refined `moe_fp8_nki.moe_fp8_rows_tkg` (not the control),
    with round 7's scale columns as its arguments."""
    import inspect

    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki, moe_fp8_r4_nki

    assert list(inspect.signature(moe_fp8_nki.moe_fp8_rows_tkg).parameters)[:5] == [
        "x", "w_gu", "w_gu_sc", "w_dn", "w_dn_sc"]
    assert "scalar_tensor_tensor" in inspect.getsource(moe_fp8_nki.moe_fp8_rows_tkg)
    assert "scalar_tensor_tensor" not in inspect.getsource(moe_fp8_r4_nki.moe_fp8_rows_tkg_r4)
    assert moe._FP8_ACTIVE is not None and moe._FP8_ROWS_R4 is not None and moe._FP8_ACTIVE is not moe._FP8_ROWS_R4
    built = []
    real = moe._make_fp8_active_kernel

    def spy(r4=False):
        built.append(r4)
        return real(r4)

    monkeypatch.setattr(moe, "_make_fp8_active_kernel", spy)
    fresh = moe._make_fp8_active_kernel()
    assert built == [False] and fresh is not None
    calls = []

    class Grid:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def run(*args):
                calls.append((self.name, grid, [tuple(a.shape) for a in args]))
                return torch.zeros(2, args[0].shape[1], args[0].shape[0])
            return run

    monkeypatch.setattr(moe, "_FP8_ACTIVE", Grid("refined"))
    monkeypatch.setattr(moe, "_FP8_ROWS_R4", Grid("round4"))
    x, w, aff = synthetic(32, "partial")
    w.pop("w_gu_sr"), w.pop("w_dn_sr")  # the production shard carries round 7's scale columns only
    w.update(gate=torch.zeros(moe.N_EXPERTS, H, dtype=torch.bfloat16), bias=torch.zeros(moe.N_EXPERTS),
             slot_ids=torch.arange(EL, dtype=torch.float32), sh_gu=torch.zeros(128, H, dtype=torch.float8_e4m3fn),
             sh_gu_s=torch.ones(1, 32), sh_dn=torch.zeros(H, 64, dtype=torch.float8_e4m3fn), sh_dn_s=torch.ones(32, 1))
    for M in (8, 32, 64):
        calls.clear()
        moe.ffn_auto(x[:1].expand(M, H).contiguous(), w)
        assert [c[:2] for c in calls] == [("refined", moe.KERNEL_PROGS)], calls
        assert calls[0][2][2] == (EL, 2 * 128 * 32 * 2) and calls[0][2][4] == (EL, 128 * 16 * 4), calls


def test_routed_fp8_active_guards():
    for M in (0, moe.ACTIVE_MAX_M + 1):  # (glm-agentx-uc-c32 plan 34: every 0 < M <= 128 runs on its own rows,
        # `moe.kernel_rows`: test_moe_rows_pad.py)
        with pytest.raises(ValueError):
            moe.routed_fp8_active(torch.zeros(M, H, dtype=torch.bfloat16), torch.zeros(M, EL), {})
        with pytest.raises(ValueError):
            moe.routed_fp8_rows_r4(torch.zeros(M, H, dtype=torch.bfloat16), torch.zeros(M, EL), {})
    with pytest.raises(KeyError):  # the control needs round 4's replicated scale rows
        moe.routed_fp8_rows_r4(torch.zeros(8, H, dtype=torch.bfloat16), torch.zeros(8, EL), {"w_gu_sc": None})
    seen = []

    def fake(*args):  # the injection hook receives exactly the kernel's arguments
        seen.append([(tuple(a.shape), a.dtype) for a in args])
        return torch.zeros(2, args[0].shape[1], args[0].shape[0])

    prev = moe.use_fp8_active_kernel(fake)
    try:
        x, w, aff = synthetic(8, "partial")
        assert torch.count_nonzero(moe.routed_fp8_active(x, aff, w)) == 0
        f32, i32, f8, bf = torch.float32, torch.int32, torch.float8_e4m3fn, torch.bfloat16
        W = EL * 1  # M 8 -> Tb 8: one item per expert at most
        assert seen == [[((8, H), bf), ((EL, H * 2 * I), f8), ((EL, 2 * 128 * 32 * 2), f32), ((EL, I * H), f8),
                         ((EL, 128 * 16 * 4), f32), ((W + 1, 8 * 8), bf), ((W, 8 * 8), bf), ((W, 128 * 8), f32),
                         ((W + 1, 1), i32), ((1, 1), i32), ((1, 1), i32)]]
    finally:
        moe.use_fp8_active_kernel(prev)


def test_kernel_args_views():
    """The kernel inputs are views of the shard tensors (no weight copy) plus the per-call work items. Plan 19: a
    tiled shard's w_gu is passed as is; an input-major one is relaid (a copy: tests only)."""
    x, w, aff = synthetic(64, "hot")
    wt = moe.tile_gu(w)
    xr, wg, gsc, wd, dsc, G, GT, affR, item_e, n, e_first = moe.kernel_args(x, aff, wt)
    assert torch.equal(e_first, item_e[:1])  # i15 plan 13: the prologue key is item 0's expert
    assert wg.data_ptr() == wt["w_gu"].data_ptr() and wd.data_ptr() == w["w_dn"].data_ptr() and xr is x
    assert torch.equal(moe.kernel_args(x, aff, w)[1].view(torch.uint8), wg.view(torch.uint8))
    assert gsc is w["w_gu_sc"] and dsc is w["w_dn_sc"]
    a4 = moe.kernel_args(x, aff, w, r4=True)  # the control's arguments: round 4's replicated rows, same items
    assert a4[2] is w["w_gu_sr"] and a4[4] is w["w_dn_sr"] and all(torch.equal(a, b) for a, b in zip(a4[5:], (
        G, GT, affR, item_e, n)))
    assert G.shape == (EL * 4 + 1, 64 * 16) and not G[-1].any()  # capacity 9 x ceil(64/16) + the zero row
    assert int(n) == len([e for e in range(EL) for _ in range(-(-int((aff[:, e] != 0).sum()) // 16))])


# --------------------------------------------------------------------------------------------- (d) compile + BIRSim

_COMPILE = r"""
import collections, glob, json, os, re, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.moe_fp8_nki import moe_fp8_rows_tkg
from merlin.serving.glm5_flash.neuron.ops.moe_fp8_r4_nki import moe_fp8_rows_tkg_r4
from merlin.serving.glm5_flash.neuron.tests.test_moe_fp8 import synthetic, routed_ref_fp32, H
from merlin.serving.glm5_flash.neuron.ops import moe
T, kind, which = int(sys.argv[2]), sys.argv[3], sys.argv[4]
x, w, aff = synthetic(T, kind, seed=7)
r4 = which == "round4"
xr, wg, gs, wd, ds, G, GT, affR, ie, n, *e_first = moe.kernel_args(x, aff, w, r4=r4)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # the trn2 view of the bytes
names = ("w_gu_sr", "w_dn_sr") if r4 else ("w_gu_sc", "w_dn_sc")
ins = {"x": bf(xr), "w_gu": f8(wg), names[0]: gs.numpy(), "w_dn": f8(wd), names[1]: ds.numpy(), "G": bf(G),
       "GT": bf(GT), "affR": affR.numpy(), "item_e": ie.numpy(), "n_items": n.numpy()}
if e_first:  # i15 plan 13: the refined kernel's prologue key
    ins["e_first"] = e_first[0].numpy()
art = tempfile.mkdtemp(prefix=f"moe_rows_neff_{which}_T{T}_")
k = CompileKernel(func=moe_fp8_rows_tkg_r4 if r4 else moe_fp8_rows_tkg, lnc=2, target="trn2", artifacts_dir=art,
                  _enable_simulation=True)
# --enable-perf-sim: neuronx-cc's static performance simulation of the scheduled program, one JSON per block and core
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc + BIRSim at the end of compilation; nothing executes
assert os.path.getsize(opts.output_path) > 0
out = compiled.birsim_outputs
parts = torch.from_numpy(np.asarray(out[0], dtype=np.float32)).reshape(-1, H, T)
y = parts.sum(0).t()
np.save(os.path.join(sys.argv[5], f"y_{which}.npy"), y.numpy())
r = routed_ref_fp32(x, w, aff)
n_act = int((aff != 0).any(0).sum())
err = ((y - r).norm() / r.norm().clamp_min(1e-30)).item() if n_act else float(y.abs().max())
# one work item = the fori_loop body: per engine, opcodes, busy time (sum and union of the modeled intervals)
body = {}
for core in ("nc00", "nc01"):
    f = glob.glob(os.path.join(art, f"perf_sim.{core}_sg00.sg0000.Block1_LoopBody_1.json"))
    if not f:
        continue
    ev = json.load(open(f[0]))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    eng = {}
    for name, lst in ev.items():
        iv, u, cur = sorted((e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in lst), 0, None
        for a, b in iv:
            if cur is None or a > cur[1]:
                u += (cur[1] - cur[0]) if cur else 0
                cur = [a, b]
            else:
                cur[1] = max(cur[1], b)
        u += (cur[1] - cur[0]) if cur else 0
        elems = 0  # per-lane elements written by the engine's compute instructions (output AP without partitions)
        for e in lst:
            groups = re.findall(r"\{([^}]*)\}", e.get("output_aps", ""))
            if groups and name not in ("SyncDMA0", "Tensor0", "All0"):
                counts = [int(c) for _, c in re.findall(r"\[(-?\d+),(\d+)\]", groups[0])][1:]
                elems += int(np.prod(counts)) if counts else 1
        eng[name] = dict(n=len(lst), opcodes=dict(collections.Counter(e["opcode"] for e in lst)),
                         busy_us=round(sum(e["duration_ns"] for e in lst) / 1e3, 2), union_us=round(u / 1e3, 2),
                         lane_elems=elems)
    body[core] = dict(span_us=round((t1 - t0) / 1e3, 2), engines=eng)
stats = {}
for line in open(glob.glob(os.path.join(art, "nc00", "sg00", "instruction_stats.txt"))[0]):
    m = re.match(r"\W*([A-Z_]+(?:\(0x[0-9a-f]+\))?)\s*\W\s*(\d+)", line)
    if m:
        stats[m.group(1)] = int(m.group(2))
print("RESULT", json.dumps(dict(T=T, routing=kind, which=which, items=int(n), n_active=n_act, rel_err=err,
                                neff_bytes=os.path.getsize(opts.output_path), loop_body=body, instruction_stats=stats)))
"""


def _compile(T, kind, which, tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(T), kind, which, str(tmp_path)], env=env,
                            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(proc):
    out, err = proc.communicate(timeout=1500)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("T,kind", [(8, "all9"), (32, "partial"), (32, "all9"), (64, "all9"), (64, "hot"),
                                    (32, "none")])
def test_neff_compile_and_birsim(T, kind, tmp_path):
    """Both kernels compiled by neuronx-cc on identical inputs (in parallel), BIRSim run on each: the refined kernel
    against the fp32 reference and bitwise against round 4's; the loop body (one work item) of the refined program:
    816 MATMULs, one fused scale-accumulate per PSUM tile (VectorE TensorScalarPtr = scalar_tensor_tensor /
    tensor_scalar with a [128, 1] column), no GpSimd add of matmul partials, no new ScalarE compute (except at T 64,
    i15 plan 34: the last down window's 8 tiles per item, one ScalarE activation + one GpSimd add each), and no
    compiler-inserted copy (the program's COPY / CAST counts equal round 4's)."""
    pytest.importorskip("neuronxcc")
    procs = {w: _compile(T, kind, w, tmp_path) for w in ("refined", "round4")}
    res = {w: _result(p) for w, p in procs.items()}
    import numpy as np

    y, y4 = np.load(tmp_path / "y_refined.npy"), np.load(tmp_path / "y_round4.npy")
    new, old = res["refined"], res["round4"]
    n_act, err = new["n_active"], new["rel_err"]
    same4 = bool(np.array_equal(y, y4))
    body, body4 = new["loop_body"]["nc00"], old["loop_body"]["nc00"]
    eng = body["engines"]
    ops = {e: v["opcodes"] for e, v in eng.items()}
    fused = 2 + 62 + 32  # kb 0 scaled writes + gate|up and down scalar_tensor_tensor: one per PSUM tile
    _record(dict(kind="neff_birsim", T=T, routing=kind, items=new["items"], n_active=n_act, rel_err=err,
                 vs_round4_bitwise=same4, neff_bytes=new["neff_bytes"], ok=err <= (1e-3 if n_act else 0.0) and same4,
                 loop_body_span_us=body["span_us"], round4_loop_body_span_us=body4["span_us"],
                 loop_body=body["engines"], round4_loop_body=body4["engines"],
                 instruction_stats=new["instruction_stats"], round4_instruction_stats=old["instruction_stats"]))
    assert err <= (1e-3 if n_act else 0.0), err
    assert same4, float(np.abs(y - y4).max())  # the same fp32 arithmetic, so the same bits through BIRSim
    assert ops["Tensor0"] == {"Matmult": 816}, ops["Tensor0"]  # 512 gate|up + 256 down + 32 gather + 8 + 8
    # i15 plan 34: at T 64 the last down window's 8 tiles per item are scaled on ScalarE and added on GpSimd
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki as K

    n_off = 8 * len(K.DN_ACT_POOL_WINDOWS) if T == K.M_MAX else 0
    assert ops["Vector0"].get("TensorScalarPtr") == fused + 2 - n_off, ops["Vector0"]  # + the 2 SwiGLU clamps
    assert ops["Vector0"].get("TensorTensor") == 2 and ops["Vector0"].get("TensorCopy") == 3, ops["Vector0"]
    if n_off:
        assert ops["GPSIMD0"] == {"TensorTensor": n_off}, ops.get("GPSIMD0")  # plan 34's adds, nothing else
    else:
        assert "GPSIMD0" not in ops or not ops["GPSIMD0"], ops.get("GPSIMD0")  # no GpSimd add of matmul partials
    assert ops["Scalar0"] == {"Activation": 3 + n_off}, ops["Scalar0"]  # silu (+ 2 as in round 4) + plan 34's scales
    st, st4 = new["instruction_stats"], old["instruction_stats"]
    assert st["MATMUL"] == st["LDWEIGHTS"] == 32 + 816, st  # prologue gather + one loop body
    for op in ("COPY", "CAST"):  # no copy of a strided stationary (or of anything else) was inserted
        assert st.get(op, 0) == st4.get(op, 0), (op, st, st4)
    assert st.get("TENSOR_TENSOR", 0) == 2 + n_off and st.get("UNKNOWN(0x9d)", 0) == 62 + 32 - n_off, st  # 0x9d: STT


# --------------------------------------------------------------------------------------------- (e) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


def trace_kernel(T: int, kind: str):
    """Run the kernel once under the simulator, recording every nisa instruction call's arguments: -> (dma records,
    compute-instruction records with a runtime-offset operand, rel err, items)."""
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_nki as K

    dmas, bad_compute = [], []
    real = {}

    def spy_dma(dst, src, *a, **kw):
        dmas.append(dict(dst=dst, src=src, dge=kw.get("dge_mode"), engine=kw.get("engine"),
                         so=getattr(src, "_scalar_offset", None) if _dynamic(src) else None))
        return real["dma_copy"](dst, src, *a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(_dynamic(v) for v in list(a) + list(kw.values())):
                bad_compute.append(name)
            return real[name](*a, **kw)
        return spy

    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "scalar_tensor_tensor")
    real["dma_copy"] = K.nisa.dma_copy
    for nm in names:
        real[nm] = getattr(K.nisa, nm)
    try:
        nisa.dma_copy = spy_dma
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        x, w, aff = synthetic(T, kind, seed=3)
        y = moe.routed_fp8_active(x, aff, w)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    n_act = int((aff != 0).any(0).sum())
    err = rel_err(y, routed_ref_fp32(x, w, aff)) if n_act else float(y.abs().max())
    return dmas, bad_compute, err, int(moe.row_items(aff, moe.item_rows(T))[4])


@pytest.mark.parametrize("T,kind", [(8, "partial"), (32, "hot"), (64, "hot")])
def test_runtime_offset_dmas_follow_the_device_proven_forms(T, kind):
    dmas, bad_compute, err, n_items = trace_kernel(T, kind)
    assert err <= 1e-3 and not bad_compute, (err, bad_compute)
    dyn = [d for d in dmas if _dynamic(d["src"]) or _dynamic(d["dst"])]
    KB, IBh = H // 128, I // 2 // 128
    NT = KB // moe.GU_TILE_ROWS  # plan 19: one [128 x 4 KiB] gate|up tile per GU_TILE_ROWS kb rows
    prologue = 1 + NT + 1  # gate|up scale columns, the gate|up tiles, G[0] (i15 plan 13: the expert id: static read)
    per_item = 2 + 3 + IBh + 1 + NT + 1  # item_e x2, GT / affR / G, down per ib, down scale columns, gate|up, cols
    assert len(dyn) == 2 * (prologue + n_items * per_item), (len(dyn), n_items)  # 2 LNC programs
    # trigger queues: plan 19 issues every weight DMA from SP (the ScalarE keeps GT / affR / down scale columns)
    import nki.isa as nisa

    n_sp = sum(d["engine"] == nisa.engine.sync for d in dyn)
    n_act = sum(d["engine"] == nisa.engine.scalar for d in dyn)
    assert (n_sp, n_act) == (2 * (prologue + (per_item - 3) * n_items), 2 * 3 * n_items), (n_sp, n_act, n_items)
    rows = {}
    counters, eids = set(), set()
    Tb = moe.item_rows(T)
    W = EL * (-(-T // Tb))
    for d in dyn:
        src, dst = d["src"], d["dst"]
        assert not _dynamic(dst) and _buf(dst) == "sbuf", "runtime offsets only on the HBM source (gathers)"
        assert getattr(src, "_vector_offset", None) is None, "no vector-offset DMA"
        assert _buf(src) in HBM, _buf(src)
        storage = tuple(src._storage_shape)
        assert len(storage) == 2 and storage[0] in (EL, W, W + 1), storage  # a 2-D [rows, row] view
        row = storage[1]
        assert src._indirect_dim == 0 and src._indirect_stride == row, (src._indirect_dim, src._indirect_stride, row)
        pat = [list(p) for p in src.get_pattern()]
        assert len(pat) == 2 and pat[0][0] != 0 and pat[1][0] == 1, pat  # [[row_step != 0, parts], [1, n]]
        last = src.offset + (pat[0][1] - 1) * pat[0][0] + (pat[1][1] - 1) * pat[1][0]
        assert 0 <= src.offset and last < row, (src.offset, pat, row)  # inside one row: never out of bounds
        so = d["so"]
        assert _buf(so) == "sbuf" and tuple(so.shape) == (1, 1) and "int32" in str(so.dtype), so
        assert d["dge"] == K_HWDGE() and d["engine"] in K_QUEUES(), (d["dge"], d["engine"])
        rows[(storage[0], row)] = rows.get((storage[0], row), 0) + 1
        # expert rows (weights, scale columns: >= 8 Ki elements) vs the item list and per-item rows (<= 2 Ki); the
        # offset tensor is identified by its storage (one per SBUF tensor and LNC program)
        expert_row = row >= 4096
        (eids if expert_row else counters).add(id(so._storage))
        if expert_row:
            assert storage[0] == EL, storage
    # weights / scale columns by the expert ids (eid, enx); the list and per-item rows by the counters (pos, pnx): two
    # tensors each per program, never shared
    assert not (counters & eids) and len(eids) == 2 * 2 and len(counters) == 2 * 2, (len(eids), len(counters))
    assert set(rows) == {(W + 1, 1), (W + 1, T * Tb), (W, Tb * T), (W, 128 * Tb), (EL, H * 2 * I), (EL, I * H),
                         (EL, 2 * 128 * 32 * 2), (EL, 128 * 16 * 4)}, sorted(rows)
    _record(dict(kind="dma_rule_trace", T=T, routing=kind, items=n_items, runtime_offset_dmas=len(dyn),
                 sp_triggers=n_sp, act_triggers=n_act, ok=True))


def K_HWDGE():
    import nki.isa as nisa

    return nisa.dge_mode.hwdge


def K_QUEUES():
    import nki.isa as nisa

    return (nisa.engine.sync, nisa.engine.scalar)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
