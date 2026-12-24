"""glm-agentx-uc-c32 plan 11: the routed decode MoE at the decode-only replica's 24-row verify bucket (32 ranks x
24 / 8 = 96 gathered rows), under the NKI CPU simulator (the production `wrap_nki(nki.jit(...))` calls on the LNC2
grid).

  rows     `moe.kernel_rows`: M itself, except between the M 64 and M 128 kernels' sizes (64 < M < 128) -> 128
  refused  the block-scaled M <= 128 body refuses M 96 itself (its down / scatter PSUM split): the reason for the rows
  padded   `routed_fp8_active` at M 96 (synthetic FP8 experts): the kernel runs 128 rows, the 96 real rows' partials are
           bit for bit their partials in a 128-row batch whose 32 other rows are live (rows are independent), within
           1e-3 of the fp32 reference
  glue     its tables (recorded kernel): x on 128 rows, the items of the 96 real rows, zero gather / scatter columns for
           the extra rows (the input affinities are never padded: j41's NCC_IBIR243)
  fused    `routed_fp8_active_fused` at M 96 (owner form on a real (layer, rank) decode slot table, the routing kernel
           simulated, the routed kernel recorded): routing and routed kernel see 128 rows, the extra rows are in no
           work item, the output is the real rows'
  route    the owner-form routing kernel at M 96 (the moe_m96 self-test's route check runs it there) and at M 128 with
           the 32 extra rows invalid (the served form): `route_audit` / `owner_audit`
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


def test_kernel_rows():
    assert [M for M in range(1, 129) if moe.kernel_rows(M) != M] == list(range(65, 128))
    assert {moe.kernel_rows(M) for M in range(65, 128)} == {moe.ACTIVE_MAX_M}
    assert (moe.BLOCK_MAX_M, moe.ACTIVE_MAX_M) == (64, 128)
    x = torch.ones(3, 2)
    assert moe._pad_rows(x, 3) is x and torch.equal(moe._pad_rows(x, 5), torch.cat([x, torch.zeros(2, 2)]))


@sim_routed
def test_block_m128_body_refuses_m96():
    x, w, aff = F8.synthetic(M96, "all9", seed=96)
    with pytest.raises(Exception, match="PSUM split"):
        moe._FP8_ACTIVE_M128[moe.KERNEL_PROGS](*moe.kernel_args(x, aff, w))


@sim_routed
def test_padded_m96_rows_are_their_128_row_batch_rows():
    x, w, aff = F8.synthetic(M96, "all9", seed=960)
    y = moe.routed_fp8_active(x, aff, w)  # 128 kernel rows (32 zero rows of affinity 0)
    assert y.shape == (M96, F8.H) and y.dtype == torch.float32
    err = rel_err(y, F8.routed_ref_fp32(x, w, aff))
    assert err <= 1e-3, err
    x2, _, aff2 = F8.synthetic(moe.ACTIVE_MAX_M - M96, "all9", seed=961)  # 32 more LIVE rows (other experts' items)
    y128 = moe.routed_fp8_active(torch.cat([x, x2]), torch.cat([aff, aff2]), w)
    assert y128.shape == (moe.ACTIVE_MAX_M, F8.H) and torch.equal(y, y128[:M96])


def test_glue_m96_runs_128_rows_with_the_extra_rows_in_no_item():
    """The torch glue (`routed_fp8_active`, the self-test's moe_m96_all9 / hot region): x padded to the kernel's 128
    rows, the work items built on the 96 real rows (aff itself is never padded: neuronx-cc 2.28 fails a graph input
    [96, 9] fp32 concatenated to 128 rows, NCC_IBIR243 in j41's moe_m96_all9), their gather / scatter columns widened
    to 128 rows with zero columns for rows 96 .. 127."""
    x, w, aff = F8.synthetic(M96, "all9", seed=97)
    seen = {}

    def fake(*args):
        seen["args"] = [a.clone() if torch.is_tensor(a) else a for a in args]
        Mk = args[0].shape[0]
        return torch.arange(2 * F8.H * Mk, dtype=torch.float32).view(2, F8.H, Mk)

    prev = moe.use_fp8_active_kernel(fake)
    try:
        y = moe.routed_fp8_active(x, aff, w)
    finally:
        moe.use_fp8_active_kernel(prev)
    xk, G, GT, affR, item_e, n, e_first = (seen["args"][i] for i in (0, 5, 6, 7, 8, 9, 10))
    Mk, Tb = moe.ACTIVE_MAX_M, moe.item_rows(M96)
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
    for M in (64, moe.ACTIVE_MAX_M):  # the served sizes: one call of M rows, the parent's tables
        x, w, aff = F8.synthetic(M, "all9", seed=M)
        prev = moe.use_fp8_active_kernel(fake)
        try:
            moe.routed_fp8_active(x, aff, w)
        finally:
            moe.use_fp8_active_kernel(prev)
        G0, GT0 = moe.row_items(aff, moe.item_rows(M))[:2]
        assert seen["args"][0].shape[0] == M and torch.equal(seen["args"][5], G0) and torch.equal(seen["args"][6], GT0)


@sim_route
def test_fused_m96_runs_128_rows_with_the_extra_rows_invalid():
    L, r = 44, 31
    w = OW.shard(L, r, 7, "random")
    E13 = 13
    w.update(w_gu13=torch.zeros(E13, OW.H, 2 * moe.MOE_INTER, dtype=torch.float8_e4m3fn),
             w_dn13=torch.zeros(E13, moe.MOE_INTER, OW.H, dtype=torch.float8_e4m3fn),
             w_gu_sc13=torch.zeros(E13, 2 * 128 * 32 * 2), w_dn_sc13=torch.zeros(E13, 128 * 16 * 4))
    seen = {}

    def fake(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
        seen.update(x=x.clone(), G=G.clone(), n=int(n_items))
        return torch.arange(2 * OW.H * x.shape[0], dtype=torch.float32).view(2, OW.H, x.shape[0])

    x = OW.rows(M96, 5)
    keep = torch.ones(M96, 1)
    keep[7] = 0.0  # (an invalid real row stays invalid)
    prev = moe.use_fp8_active_kernel(fake)
    try:
        y = moe.routed_fp8_active_fused(x, w, keep)
    finally:
        moe.use_fp8_active_kernel(prev)
    Mk = moe.ACTIVE_MAX_M
    assert seen["x"].shape == (Mk, OW.H) and torch.equal(seen["x"][:M96], x) and not seen["x"][M96:].any()
    Tb = moe.item_rows(Mk)
    used = seen["G"][:seen["n"]].view(seen["n"], Mk, Tb).sum((0, 2))  # [Mk]: item slots holding each row
    assert used[M96:].sum() == 0 and used[7] == 0 and used[:M96].sum() > 0
    ref = torch.arange(2 * OW.H * Mk, dtype=torch.float32).view(2, OW.H, Mk).sum(0).t()
    assert y.shape == (M96, OW.H) and torch.equal(y, ref[:M96])


@sim_route
@pytest.mark.parametrize("M", [M96, moe.ACTIVE_MAX_M])
def test_route_owner_form(M):
    L, r = 25, 17
    w = OW.shard(L, r, M + r, "random")
    x = OW.rows(M, 300 + M)
    k = OW.pad_keep(M)
    if M == moe.ACTIVE_MAX_M:  # the served form of an M 96 call: rows 96 .. 127 zero and invalid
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
