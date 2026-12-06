"""CPU test (no device): the DSA pooled-key cache (`dsa_forward(..., pk=...)`, round 3) against the recomputing path
(`pk=None`, the pre-round-3 op) on the same inputs, real layer weights (TP rank 0 of 8).

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_pk.py

Both paths run the same step sequence on their own cache sets, which start from identical random contents in every slot
(a reused slot: stale lat/ik/ig/pk must never be read unmasked):

  prefill chunks of one request in slot 3 whose boundaries are NOT pool aligned (pools span chunks): T=1024 static,
  [0, 1022) C=1024, [1022, 2045) C=2048, [2045, 2603) C=3072 (padded rows -> scratch slot 0);
  decode steps for slot 3 (positions 2603..2622: pools 650..655 complete at 2603, 2607, ...) together with slot 5,
  whose context was host-filled, at a different pool phase, and one padded row (n_valid 0 -> slot 0); C=3072
  (> 2048 tokens: rows select the exact top-512 of up to 768 pools).

Every step compares, per valid row: the indexer scores over the visible pools (pk path vs recompute: fp32 rounding),
the selected pool sets (identical), the outputs (BF16 tolerance; identical in practice); after the sequence the pk
cache of every complete pool equals `pool_keys` recomputed from the final ik/ig cache. Both paths use the op's default
attention (round 8: the sparse NKI decode kernel under the NKI CPU simulator at T == 1, the dense path at T > 1).
"""

from __future__ import annotations

import os
from pathlib import Path

# Round 8: decode steps (T == 1) run the sparse NKI attention kernel by default; on CPU it runs under the NKI simulator
# (the trn2 / LNC2 target from the environment, never from the Neuron runtime).
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import common, dsa  # noqa: E402

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
LAYER = 3
S, CMAX = 8, 4096
SLOT, SLOT_B = 3, 5
SCORE_TOL = 1e-5  # fp32 rounding of the pooled keys (relative, over the visible scores)
Y_TOL = 2e-2


@pytest.fixture(scope="module")
def weights():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return dsa.shard_dsa(Checkpoint(MODEL_DIR), LAYER, 0, 8)


def _x(n, seed):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, dsa.HIDDEN, generator=g)
    slow = torch.randn(n // 64 + 2, dsa.HIDDEN, generator=g)
    h = h + 1.5 * slow[torch.arange(n) // 64]
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)


def _stale_caches(seed=1):
    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, CMAX, pooled=True)
    for k, v in c.items():
        c[k] = (torch.randn(v.shape, generator=g) * (3.0 if k == "ig" else 1.0)).to(v.dtype)
    return c


def _i32(v):
    return torch.tensor(v, dtype=torch.int32)


def _visible(pos, P):
    return torch.arange(P)[None, :] < ((pos + 1) // dsa.KPOOL)[:, None]


def test_pk_matches_recompute(weights):
    w = weights
    ref, new = _stale_caches(), _stale_caches()
    assert all(torch.equal(ref[k], new[k]) for k in ref)
    # slot B: a host-filled context of 2601 tokens (its pk filled the way a prefill would leave it)
    gb = torch.Generator().manual_seed(7)
    nb = 2601
    for k, d in (("lat", dsa.KV_LORA), ("ik", dsa.IDX_DIM), ("ig", dsa.IDX_DIM)):
        v = (torch.randn(nb, d, generator=gb) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
        ref[k][SLOT_B, :nb] = v
        new[k][SLOT_B, :nb] = v
    new["pk"][SLOT_B, : nb // 4 + 1] = dsa.pool_keys(new["ik"][SLOT_B:SLOT_B + 1, : (nb // 4 + 1) * 4],
                                                     new["ig"][SLOT_B:SLOT_B + 1, : (nb // 4 + 1) * 4], w["idx_ape"])[0]

    def run(c, x, slots, start, nv, C, pk):
        out = dsa.dsa_forward(x, w, c["lat"], c["ik"], c["ig"], _i32(slots), _i32(start), _i32(nv), C, debug=True,
                              pk=c["pk"] if pk else None)
        return out

    rows = []
    xs = _x(2603 + 20, seed=11)
    # prefill chunks, T = 1024 static, boundaries 1022 / 2045 (not multiples of 4)
    for s0, s1, C in ((0, 1022, 1024), (1022, 2045, 2048), (2045, 2603, 3072)):
        T = 1024
        x = torch.zeros(1, T, dsa.HIDDEN, dtype=torch.bfloat16)
        x[0, : s1 - s0] = xs[s0:s1]
        a = run(ref, x, [SLOT], [s0], [s1 - s0], C, False)
        b = run(new, x, [SLOT], [s0], [s1 - s0], C, True)
        pos = s0 + torch.arange(s1 - s0)
        vis = _visible(pos, C // 4)
        sa, sb = a["scores"][0, : s1 - s0], b["scores"][0, : s1 - s0]
        assert torch.equal(a["poolsel"][0, : s1 - s0], b["poolsel"][0, : s1 - s0])
        assert torch.equal(sa[vis], sb[vis])  # prefill recomputes in both paths: bit-identical
        assert torch.equal(a["y"][0, : s1 - s0], b["y"][0, : s1 - s0])
        rows.append(("prefill", s0, s1, C))
    # decode: slot 3 continues at 2603.., slot 5 at 2601.., plus one padded row
    n_sparse = 0
    for k in range(20):
        p3, p5 = 2603 + k, 2601 + k
        x = torch.zeros(3, 1, dsa.HIDDEN, dtype=torch.bfloat16)
        x[0, 0] = xs[2603 + k]
        x[1, 0] = _x(1, seed=100 + k)[0]
        x[2, 0] = _x(1, seed=200 + k)[0]  # padded row: garbage input, must not touch real slots
        slots, start, nv = [SLOT, SLOT_B, 0], [p3, p5, 0], [1, 1, 0]
        a = run(ref, x, slots, start, nv, 3072, False)
        b = run(new, x, slots, start, nv, 3072, True)
        pos = torch.tensor([p3, p5])
        vis = _visible(pos, 3072 // 4)
        sa, sb = a["scores"][:2, 0], b["scores"][:2, 0]
        err = ((sa - sb)[vis].norm() / sa[vis].norm()).item()
        assert err <= SCORE_TOL, (k, err)
        assert torch.equal(a["poolsel"][:2], b["poolsel"][:2]), k
        assert common.rel_err(b["y"][:2], a["y"][:2]) <= Y_TOL
        assert torch.equal(a["y"][:2], b["y"][:2]) or err > 0  # identical scores give identical outputs
        n_sparse += int((vis.sum(1) > dsa.TOPK_POOLS).sum())
        rows.append(("decode", p3, p5, err))
    assert n_sparse == 40  # every decode row selected the top 512 of > 512 visible pools
    # the pk cache holds the right value for every complete pool of both slots (stale pools beyond are masked)
    for slot, end in ((SLOT, 2603 + 20), (SLOT_B, 2601 + 20)):
        P = end // 4  # complete pools
        want = dsa.pool_keys(new["ik"][slot:slot + 1, : P * 4], new["ig"][slot:slot + 1, : P * 4], w["idx_ape"])[0]
        got = new["pk"][slot, :P]
        assert ((got - want).norm() / want.norm()).item() <= SCORE_TOL
    # the token caches of both paths are identical, and the padded rows never touched slots 1..7 other than 3 / 5
    for k in ("lat", "ik", "ig"):
        assert torch.equal(ref[k][1:], new[k][1:])
    stale = _stale_caches()
    for s in (1, 2, 4, 6, 7):
        assert torch.equal(new["pk"][s], stale["pk"][s]) and torch.equal(new["ik"][s], stale["ik"][s])
    print(rows)


def test_decode_reads_cache_not_context(weights):
    """With pk, decode scores come from the cache: poisoning ik/ig of complete pools (after the cache was filled)
    changes nothing, while the recompute path changes; poisoning pk changes the pk path."""
    w = weights
    c = _stale_caches(seed=3)
    n = 2400
    g = torch.Generator().manual_seed(5)
    for k, d in (("lat", dsa.KV_LORA), ("ik", dsa.IDX_DIM), ("ig", dsa.IDX_DIM)):
        c[k][SLOT, :n] = torch.randn(n, d, generator=g).to(torch.bfloat16)
    c["pk"][SLOT, : n // 4] = dsa.pool_keys(c["ik"][SLOT:SLOT + 1, :n], c["ig"][SLOT:SLOT + 1, :n], w["idx_ape"])[0]
    x = _x(1, seed=9).view(1, 1, -1)

    def step(cc, pk):
        cc = {k: v.clone() for k, v in cc.items()}
        return dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], _i32([SLOT]), _i32([n]), _i32([1]), 3072,
                               debug=True, pk=cc["pk"] if pk else None)["scores"]

    base_pk, base_rc = step(c, True), step(c, False)
    vis = _visible(torch.tensor([n]), 3072 // 4)[:, None, :]  # pools >= 600 are open / stale: masked downstream
    a, b = base_pk[vis], base_rc[vis]
    assert torch.equal(a, b) or ((a - b).norm() / b.norm()).item() <= SCORE_TOL
    c2 = {k: v.clone() for k, v in c.items()}
    c2["ik"][SLOT, :1000] = 0.0
    assert torch.equal(step(c2, True), base_pk)  # decode never re-pools complete pools from ik/ig
    assert not torch.equal(step(c2, False), base_rc)
    c3 = {k: v.clone() for k, v in c.items()}
    c3["pk"][SLOT, :250] = 0.0
    assert not torch.equal(step(c3, True), base_pk)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
