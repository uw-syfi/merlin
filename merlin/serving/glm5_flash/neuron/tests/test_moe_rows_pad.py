"""glm-agentx-uc-c32 plans 11 and 34: the routed decode MoE at the decode-only replica's 24-row verify bucket (32 ranks
x 24 / 8 = 96 gathered rows), under the NKI CPU simulator (the production `wrap_nki(nki.jit(...))` calls on the LNC2
grid).

  splits   plan 34: `moe_fp8_m128_nki.psum_splits` / `act_windows`: ceil division gives 64 < M < 128 M 128's split
           (TS = SS = 2) and its down windows; M <= 64 and M 128 keep the parent's (plan 12's floor split: 1 / 1 and
           2 / 2, the same windows), and every split tile fits one PSUM bank
  rows     `moe.kernel_rows`: M itself (plan 34); an explicit m_kernel (PAD_ROWS: plan 11's padded control) >= M
  native   the block-scaled M <= 128 body at M 96 natively: each program's partial bit for bit the padded 128-row
           call's on the same work items, on every one of the 96 rows (all9 / hot / partial routings), within 1e-3 of
           the fp32 reference
  batch    the 96 rows' partials are bit for bit their partials in a 128-row batch whose 32 other rows are live (rows
           are independent), natively and on the padded control
  glue     the torch glue's tables: natively, x and G / GT on the 96 rows (`row_items` of M 96); the control, x on 128
           rows, the items of the 96 real rows, zero gather / scatter columns for the extra rows (the input affinities
           are never padded: j41's NCC_IBIR243)
  fused    `routed_fp8_active_fused` at M 96 (owner form on a real (layer, rank) decode slot table, the routing kernel
           simulated, the routed kernel recorded): natively, routing and routed kernel see the 96 rows; the control,
           128 rows with the extra rows in no work item; the output is the real rows' either way; the routing kernel's
           native tables are the control's on the real rows
  route    the owner-form routing kernel at M 96 (the served form since plan 34; the moe_m96 self-test cases run it
           there) and at M 128 with the 32 extra rows invalid (the control): `route_audit` / `owner_audit`
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops.common import rel_err  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_moe_fp8 as F8  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_moe_owner as OW  # noqa: E402

M96 = 96
sim_routed = pytest.mark.skipif(moe._FP8_ACTIVE_M128 is None, reason="nki / libtorch_neuronx_lite not importable")
sim_route = pytest.mark.skipif(moe._ROUTE_OWN is None, reason="nki / libtorch_neuronx_lite not importable")


def bits(a, b) -> bool:
    """Bitwise equality (raw bytes: -0.0 != 0.0)."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8),
                                                                      b.contiguous().view(torch.uint8))


def test_psum_splits_and_windows():
    pytest.importorskip("nki")  # the kernel module imports nki / nkilib
    from merlin.serving.glm5_flash.neuron.ops import moe_fp8_m128_nki as K

    def parent(M):  # plan 12's floor split (the parent's TS, SS)
        return max(1, K.IL * M // K.PSUM_FMAX), max(1, K.IL * M // K.PSUM_FMAX)

    served = list(range(1, 65)) + [128]
    assert all(K.psum_splits(M) == parent(M) for M in served)  # unchanged at M <= 64 and M 128
    assert [M for M in range(1, 129) if K.psum_splits(M) != parent(M)] == list(range(65, 128))
    assert {K.psum_splits(M) for M in range(65, 129)} == {(2, 2)}
    assert {K.psum_splits(M) for M in range(1, 65)} == {(1, 1)}
    for M in range(1, 129):  # the kernel's split assert: every slot / scatter tile fits one 2 KiB bank, ring >= 2
        TS, SS = K.psum_splits(M)
        assert K.IL % TS == 0 and K.IL % SS == 0, M
        assert (K.IL // TS) * M <= K.PSUM_FMAX and (K.IL // SS) * M <= K.PSUM_FMAX and K.N_PSUM - (SS - 1) >= 2, M
    assert K.psum_splits(M96) == (2, 2) and parent(M96) == (1, 1)  # floor: a [128, 8, 96] fp32 slot of 3 KiB
    # the down windows: unchanged at M <= 64 and M 128; M 96 takes M 128's (the padded call's engine route)
    assert K.act_windows(64) == K.DN_ACT_POOL_WINDOWS and K.act_windows(128) == K.DN_ACT_POOL_WINDOWS_M128
    assert all(K.act_windows(M) == () for M in range(1, 64))
    assert all(K.act_windows(M) == K.DN_ACT_POOL_WINDOWS_M128 for M in range(65, 129))


def test_kernel_rows():
    assert all(moe.kernel_rows(M) == M for M in range(1, 129))  # plan 34: every width on its own rows
    assert (moe.BLOCK_MAX_M, moe.ACTIVE_MAX_M, moe.PAD_ROWS) == (64, 128, 128)
    assert moe.kernel_rows(M96, moe.PAD_ROWS) == 128 and moe.kernel_rows(M96, M96) == M96
    for bad in (M96 - 1, moe.ACTIVE_MAX_M + 1):
        with pytest.raises(ValueError):
            moe.kernel_rows(M96, bad)
    x = torch.ones(3, 2)
    assert moe._pad_rows(x, 3) is x and torch.equal(moe._pad_rows(x, 5), torch.cat([x, torch.zeros(2, 2)]))


def _recorded(seen: dict, tag: str):
    """A routed-kernel override that runs the production M <= 128 kernel and keeps its raw [2, H, Mk] partials."""
    def fn(*args):
        parts = moe._FP8_ACTIVE_M128[moe.KERNEL_PROGS](*args)
        seen[tag] = parts.detach().clone()
        return parts

    return fn


@sim_routed
@pytest.mark.parametrize("kind", ["all9", "hot", "partial"])
def test_native_m96_is_bitwise_the_padded_call(kind):
    """The M <= 128 body at M 96 natively (TS = SS = 2, M 128's windows) against the parent's served form, the same
    work items on 128 kernel rows (`m_kernel` PAD_ROWS): every element of both programs' partials on the 96 rows is bit
    for bit equal, and the native output is within 1e-3 of the fp32 reference."""
    x, w, aff = F8.synthetic(M96, kind, seed=34 + 3 * len(kind))
    seen, ys = {}, {}
    for tag, mk in (("native", None), ("padded", moe.PAD_ROWS)):
        prev = moe.use_fp8_active_kernel(_recorded(seen, tag))
        try:
            ys[tag] = moe.routed_fp8_active(x, aff, w, m_kernel=mk)
        finally:
            moe.use_fp8_active_kernel(prev)
    assert seen["native"].shape == (moe.KERNEL_PROGS, F8.H, M96)
    assert seen["padded"].shape == (moe.KERNEL_PROGS, F8.H, moe.PAD_ROWS)
    assert bits(seen["native"], seen["padded"][..., :M96].contiguous())
    assert ys["native"].shape == (M96, F8.H) and bits(ys["native"], ys["padded"])
    err = rel_err(ys["native"], F8.routed_ref_fp32(x, w, aff))
    assert err <= 1e-3, err


@sim_routed
def test_m96_rows_are_their_128_row_batch_rows():
    x, w, aff = F8.synthetic(M96, "all9", seed=960)
    y = moe.routed_fp8_active(x, aff, w)  # natively: 96 kernel rows
    assert y.shape == (M96, F8.H) and y.dtype == torch.float32
    err = rel_err(y, F8.routed_ref_fp32(x, w, aff))
    assert err <= 1e-3, err
    x2, _, aff2 = F8.synthetic(moe.ACTIVE_MAX_M - M96, "all9", seed=961)  # 32 more LIVE rows (other experts' items)
    y128 = moe.routed_fp8_active(torch.cat([x, x2]), torch.cat([aff, aff2]), w)
    assert y128.shape == (moe.ACTIVE_MAX_M, F8.H) and bits(y, y128[:M96].contiguous())
    yp = moe.routed_fp8_active(x, aff, w, m_kernel=moe.PAD_ROWS)  # the control: 128 kernel rows (32 zero rows)
    assert yp.shape == (M96, F8.H) and bits(yp, y)


def _fake_kernel(seen: dict):
    def fake(*args):
        seen["args"] = [a.clone() if torch.is_tensor(a) else a for a in args]
        Mk = args[0].shape[0]
        return torch.arange(2 * F8.H * Mk, dtype=torch.float32).view(2, F8.H, Mk)

    return fake


def test_glue_m96_runs_its_own_rows():
    """The torch glue (`routed_fp8_active`, the self-test's moe_m96_all9 / hot region) natively: x and the work items'
    gather / scatter columns on the 96 rows, exactly `row_items` of M 96 (no padding columns)."""
    x, w, aff = F8.synthetic(M96, "all9", seed=97)
    seen = {}
    prev = moe.use_fp8_active_kernel(_fake_kernel(seen))
    try:
        y = moe.routed_fp8_active(x, aff, w)
    finally:
        moe.use_fp8_active_kernel(prev)
    xk, G, GT, affR, item_e, n, e_first = (seen["args"][i] for i in (0, 5, 6, 7, 8, 9, 10))
    Tb = moe.item_rows(M96)
    G0, GT0, affR0, item_e0, n0 = moe.row_items(aff, Tb)
    assert xk.shape == (M96, F8.H) and torch.equal(xk, x)
    assert torch.equal(G, G0) and torch.equal(GT, GT0) and torch.equal(affR, affR0) and torch.equal(item_e, item_e0)
    assert torch.equal(n, n0) and torch.equal(e_first, moe.first_item_expert(aff, Tb))
    ref = torch.arange(2 * F8.H * M96, dtype=torch.float32).view(2, F8.H, M96).sum(0).t()
    assert y.shape == (M96, F8.H) and torch.equal(y, ref)


def test_glue_m96_padded_control_runs_128_rows_with_the_extra_rows_in_no_item():
    """The padded control (m_kernel PAD_ROWS, the parent's served form): x padded to the kernel's 128 rows, the work
    items built on the 96 real rows (aff itself is never padded: neuronx-cc 2.28 fails a graph input [96, 9] fp32
    concatenated to 128 rows, NCC_IBIR243 in j41's moe_m96_all9), their gather / scatter columns widened to 128 rows
    with zero columns for rows 96 .. 127."""
    x, w, aff = F8.synthetic(M96, "all9", seed=97)
    seen = {}
    prev = moe.use_fp8_active_kernel(_fake_kernel(seen))
    try:
        y = moe.routed_fp8_active(x, aff, w, m_kernel=moe.PAD_ROWS)
    finally:
        moe.use_fp8_active_kernel(prev)
    xk, G, GT, affR, item_e, n, e_first = (seen["args"][i] for i in (0, 5, 6, 7, 8, 9, 10))
    Mk, Tb = moe.PAD_ROWS, moe.item_rows(M96)
    G0, GT0, affR0, item_e0, n0 = moe.row_items(aff, Tb)  # the real rows' items (W from M 96)
    W = G0.shape[0] - 1
    assert W == F8.EL * (-(-M96 // Tb)) and xk.shape == (Mk, F8.H)
    assert torch.equal(xk[:M96], x) and not xk[M96:].any()
    assert G.shape == (W + 1, Mk * Tb) and GT.shape == (W, Tb * Mk)
    Gv = G.view(W + 1, Mk, Tb)
    assert torch.equal(Gv[:, :M96], G0.view(W + 1, M96, Tb)) and not Gv[:, M96:].any()
    assert torch.equal(GT.view(W, Tb, Mk)[..., :M96], GT0.view(W, Tb, M96)) and not GT.view(W, Tb, Mk)[..., M96:].any()
    assert torch.equal(affR, affR0) and torch.equal(item_e, item_e0) and torch.equal(n, n0)
    assert torch.equal(e_first, moe.first_item_expert(aff, Tb))
    ref = torch.arange(2 * F8.H * Mk, dtype=torch.float32).view(2, F8.H, Mk).sum(0).t()
    assert y.shape == (M96, F8.H) and torch.equal(y, ref[:M96])
    for M in (64, moe.ACTIVE_MAX_M):  # the other served sizes: one call of M rows, the parent's tables
        x, w, aff = F8.synthetic(M, "all9", seed=M)
        prev = moe.use_fp8_active_kernel(_fake_kernel(seen))
        try:
            moe.routed_fp8_active(x, aff, w)
        finally:
            moe.use_fp8_active_kernel(prev)
        G0, GT0 = moe.row_items(aff, moe.item_rows(M))[:2]
        assert seen["args"][0].shape[0] == M and torch.equal(seen["args"][5], G0) and torch.equal(seen["args"][6], GT0)


def _fused_shard():
    L, r = 44, 31
    w = OW.shard(L, r, 7, "random")
    E13 = 13
    w.update(w_gu13=torch.zeros(E13, OW.H, 2 * moe.MOE_INTER, dtype=torch.float8_e4m3fn),
             w_dn13=torch.zeros(E13, moe.MOE_INTER, OW.H, dtype=torch.float8_e4m3fn),
             w_gu_sc13=torch.zeros(E13, 2 * 128 * 32 * 2), w_dn_sc13=torch.zeros(E13, 128 * 16 * 4))
    return w


@sim_route
@pytest.mark.parametrize("m_kernel", [None, moe.PAD_ROWS])
def test_fused_m96_rows(m_kernel):
    """`routed_fp8_active_fused` at M 96: natively (None) the routing kernel and the routed kernel see the 96 rows;
    on the padded control (PAD_ROWS) 128 rows whose 32 extra rows are invalid and in no work item. The output is the
    real rows' either way, and an invalid real row stays in no item."""
    w = _fused_shard()
    seen = {}

    def fake(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
        seen.update(x=x.clone(), G=G.clone(), n=int(n_items))
        return torch.arange(2 * OW.H * x.shape[0], dtype=torch.float32).view(2, OW.H, x.shape[0])

    x = OW.rows(M96, 5)
    keep = torch.ones(M96, 1)
    keep[7] = 0.0  # (an invalid real row stays invalid)
    prev = moe.use_fp8_active_kernel(fake)
    try:
        y = moe.routed_fp8_active_fused(x, w, keep, m_kernel=m_kernel)
    finally:
        moe.use_fp8_active_kernel(prev)
    Mk = M96 if m_kernel is None else m_kernel
    assert seen["x"].shape == (Mk, OW.H) and torch.equal(seen["x"][:M96], x) and not seen["x"][M96:].any()
    Tb = moe.item_rows(Mk)
    used = seen["G"][:seen["n"]].view(seen["n"], Mk, Tb).sum((0, 2))  # [Mk]: item slots holding each row
    assert used[M96:].sum() == 0 and used[7] == 0 and used[:M96].sum() > 0
    ref = torch.arange(2 * OW.H * Mk, dtype=torch.float32).view(2, OW.H, Mk).sum(0).t()
    assert y.shape == (M96, OW.H) and torch.equal(y, ref[:M96])


@sim_route
def test_fused_m96_native_tables_are_the_padded_tables_on_the_real_rows():
    """The routing kernel at M 96 (native) and at M 128 with the extra rows invalid (the control) choose the same work
    items: equal item lists and counts, and gather / scatter columns and slot weights equal on the real rows."""
    w = _fused_shard()
    x = OW.rows(M96, 11)
    keep = OW.pad_keep(M96)
    nat = [o.cpu() for o in moe.route_tables(x, w, keep)]
    pad = [o.cpu() for o in moe.route_tables(moe._pad_rows(x, moe.PAD_ROWS), w, moe._pad_rows(keep, moe.PAD_ROWS))]
    n = int(nat[4])
    assert n == int(pad[4]) and n > 0 and torch.equal(nat[5], pad[5])  # n_items, e_first
    assert torch.equal(nat[3][:n], pad[3][:n])  # item_e
    Tb = moe.item_rows(M96)
    assert torch.equal(nat[0][:n].view(n, M96, Tb), pad[0][:n].view(n, moe.PAD_ROWS, Tb)[:, :M96])  # G
    assert not pad[0][:n].view(n, moe.PAD_ROWS, Tb)[:, M96:].any()
    assert torch.equal(nat[1][:n].view(n, Tb, M96), pad[1][:n].view(n, Tb, moe.PAD_ROWS)[..., :M96])  # GT
    assert torch.equal(nat[2][:n], pad[2][:n])  # affR


@sim_route
@pytest.mark.parametrize("M", [M96, moe.ACTIVE_MAX_M])
def test_route_owner_form(M):
    L, r = 25, 17
    w = OW.shard(L, r, M + r, "random")
    x = OW.rows(M, 300 + M)
    k = OW.pad_keep(M)
    if M == moe.ACTIVE_MAX_M:  # plan 11's padded form of an M 96 call (the control): rows 96 .. 127 zero and invalid
        x[M96:] = 0
        k[M96:] = 0.0
    outs = [o.cpu() for o in moe.route_tables(x, w, k, debug=True)]
    assert len(outs) == 12 and outs[6].shape == (M, 12)
    a = moe.route_audit(x, w, k, outs)
    assert a["ok"] and a["local_scores_bitwise"], a
    oa = moe.owner_audit(outs, L, r, k)
    assert oa["ok"], oa
    if M == moe.ACTIVE_MAX_M:
        assert not outs[6][M96:].any()  # no affinity on the extra rows
