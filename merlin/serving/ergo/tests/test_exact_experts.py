"""Exact E4M1 / FP8 forms of MXFP4 down projections whose channels span more binary orders than the format holds."""

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.tools import exact_experts as X  # noqa: E402
from merlin.serving.ergo.weights import mxfp4 as M  # noqa: E402


def _wide(N=96, K=256, drop=14, seed=0):
    """MXFP4 [N, K]: scales within 4 binary orders, except one 32-block per 8 rows that is `drop` orders lower."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(118, 122, (N, K // 32), generator=g).to(torch.uint8)
    s[::8, 3] = s[::8, 3] - drop
    s[:, 3] -= drop // 2  # (the whole column block is small, so a column scale can lift it)
    return b, s


@pytest.mark.parametrize("fmt", ["e4m1", "fp8"])
def test_wide_channels_get_an_exact_form(fmt):
    b, s = _wide()
    ref = M.dequant(b, s)
    enc = M.decode_fp8(M.encode_fp8(b, s, "row"))
    assert not torch.equal(enc, ref)  # one scale per row is not enough
    w, ds, c = X.exact_down(b, s, fmt)
    assert int(c.max()) > 0 and int(c.min()) == 0 and bool((c % X.STEP[fmt] == 0).all())
    assert torch.equal(X.decode_down(w, ds, c), ref)
    # h * 2^-b through the stored matrix gives the products of h and the native one, bit for bit
    h = torch.rand(ref.shape[1]).to(torch.bfloat16).float()
    assert torch.equal((h * torch.exp2(-c.float()))[:, None] * w.float() * ds, h[:, None] * ref.t())


def test_narrow_channels_are_left_alone():
    b, s = _wide(drop=0)
    w, ds, c = X.exact_down(b, s, "e4m1")
    e = M.encode_fp8(b, s, "row", layout="kn")
    assert int(c.max()) == 0 and torch.equal(w.float() * ds, e.w.float() * e.scale)


def test_impossible_spread_is_reported():
    K = 64
    b = torch.full((2, K // 2), 0x22, dtype=torch.uint8)  # all 1.0
    s = torch.tensor([[120, 90], [90, 120]], dtype=torch.uint8)  # opposite spreads: no column scale helps both rows
    with pytest.raises(ValueError, match="no exact e4m1 form"):
        X.exact_down(b, s, "e4m1")
