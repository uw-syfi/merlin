"""The latency decode layout's layer stack (engine/l64.py `r_block`) under the NKI CPU simulator on the checkpoint's
rank-0 latency shards of layers 2-4 (K with the dense FFN, D and K with the MoE: every site kind), in the fake world
(`l64._W["fake"]`: a collective's every rank copy is this rank's, so the sums are n x the local partial). Run eagerly
(no region compile), with the served kernels: `kda_hl2.ip_kernel`, the DSA decode front + production / iso attention,
the merlin decode mHC kernels, the fused 1-row router + slice MoE kernel and the R > 1 torch router + packed slice
kernel.

(a) R 2: each row bitwise the same at either position and with another batch mate (the row isolation the startup
    self-test `l64_rows` checks on device), and deterministic;
(b) R 2 vs each row decoded alone at R 1 (the 1-row path: fused router, production DSA attention, AG sums): close
    (the paths differ in rounding only: router logit sums, DSA denominators, the sums' order);
(c) the decode writes the rows' own slots only (KDA state, DSA caches); the handoff maps a TP8 owner's KDA heads onto
    this rank's two TP32 heads.

Needs the checkpoint (GLM_MODEL_DIR, default /model); importorskip-gated on torch, nki and libtorch_neuronx_lite.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_l64_decode_sim.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
    pytest.skip(f"no checkpoint at {MODEL_DIR}", allow_module_level=True)

from merlin.serving.glm5_flash.neuron.engine import l64 as L  # noqa: E402

LAYERS = (2, 3, 4)
POS = (1500, 1777)  # the two requests' positions (context bucket 2048)
S = 4  # latency slots: scratch 0 + 3


@pytest.fixture(scope="module")
def dec():
    from merlin.serving.glm5_flash.reference.config import TextConfig

    mp = pytest.MonkeyPatch()
    mp.setitem(L._W, "fake", True)
    mp.setattr(L.rt, "device", lambda i=0: torch.device("cpu"))
    cfg = TextConfig.from_model_dir(MODEL_DIR)
    d = L.L64Decode(0, L.WORLD, slots=S, cmax=9216, layers=LAYERS, log=lambda *a: None, buckets=(2048, 9216),
                    cfg=cfg)
    d.alloc_pools()
    g = torch.Generator().manual_seed(5)
    for L_ in LAYERS:  # a context of random states / caches in every slot
        for t in d.pools[L_]:
            if t.dtype == torch.float32 and t.dim() == 4 and not cfg.is_dsa(L_):
                t.copy_(torch.randn(t.shape, generator=g) * 0.05)
            else:
                t.copy_((torch.randn(t.shape, generator=g) * 0.5).to(t.dtype))
    yield d
    mp.undo()


def _pools(d):
    return {L_: tuple(t.clone() for t in d.pools[L_]) for L_ in LAYERS}


def _run(d, streams, rows, pools):
    """r_block over the layers for rows [(slot, pos)] (R > 1: the TP mask -> the all_reduce sums) -> streams."""
    R = len(rows)
    slots = torch.tensor([s for s, _ in rows], dtype=torch.int32)
    start = torch.tensor([p for _, p in rows], dtype=torch.int32)
    nv = torch.ones(R, dtype=torch.int32)
    pat = "".join("D" if d.cfg.is_dsa(L_) else "K" for L_ in LAYERS)
    Cb = d.bucket(max(p for _, p in rows))
    tpm = (d.tpm,) if R > 1 else ()
    return L.r_block(pat, streams, [d.w[L_] for L_ in LAYERS], [pools[L_] for L_ in LAYERS], slots, start, nv, Cb,
                     "bf16", d.cfg.rms_norm_eps, *tpm)


def _streams(seed, R=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(R, 4, 4096, generator=g) * 0.5).to(torch.bfloat16)


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.fixture(scope="module")
def runs(dec):
    a, b, c = _streams(1), _streams(2), _streams(3)
    out = {}
    p = _pools(dec)
    out["ab"] = (_run(dec, torch.cat([a, b]), [(1, POS[0]), (2, POS[1])], p), p)
    p = _pools(dec)
    out["ab2"] = (_run(dec, torch.cat([a, b]), [(1, POS[0]), (2, POS[1])], p), p)
    p = _pools(dec)
    out["ca"] = (_run(dec, torch.cat([c, a]), [(3, 900), (1, POS[0])], p), p)
    for k, (x, s, pos) in {"a1": (a, 1, POS[0]), "b1": (b, 2, POS[1])}.items():
        p = _pools(dec)
        out[k] = (_run(dec, x, [(s, pos)], p), p)
    return out


def test_rows_isolated_and_deterministic(runs):
    ab, ab2, ca = runs["ab"][0], runs["ab2"][0], runs["ca"][0]
    assert torch.isfinite(ab.float()).all()
    assert torch.equal(_bits(ab), _bits(ab2))
    assert torch.equal(_bits(ab[0]), _bits(ca[1]))  # row a at position 0 with mate b == at position 1 with mate c


def test_rows_close_to_one_row_path(runs):
    ab = runs["ab"][0].float()
    for i, k in enumerate(("a1", "b1")):
        one = runs[k][0].float()[0]
        rel = float((ab[i] - one).norm() / one.norm())
        assert rel < 2e-2, (k, rel)


def test_writes_own_slots_only(dec, runs):
    p0 = _pools(dec)
    _, p = runs["ab"]
    for L_ in LAYERS:
        for t, t0 in zip(p[L_], p0[L_]):
            assert torch.equal(t[0], t0[0]) and torch.equal(t[3], t0[3])  # scratch and the unused slot
            assert not torch.equal(t[1], t0[1]) and not torch.equal(t[2], t0[2])


def test_handoff_maps_the_owner_heads(dec):
    """r_handoff_kda: this rank (0 = TP32 rank 0: heads 0, 1 of TP8 rank 0) takes heads 0, 1 of its TP8 owner's 8."""
    cfg = dec.cfg
    Hp, d = cfg.kda_heads // 8, cfg.kda_head_dim
    conv_p = torch.randn(3, cfg.kda_conv - 1, 3 * Hp * d).to(torch.bfloat16)
    ssm_p = torch.randn(3, Hp, d, d)
    conv_l, ssm_l = torch.zeros(4, cfg.kda_conv - 1, 3 * 2 * d, dtype=torch.bfloat16), torch.zeros(4, 2, d, d)
    own8 = torch.zeros(8)
    own8[0] = 1.0  # fake world: every element's only source is this rank's (TP8 rank 0's) copy
    L.r_handoff_kda(conv_p, ssm_p, torch.tensor([2]), own8, conv_l, ssm_l, torch.tensor([1]), dec.h_t, dec.h_heads,
                    dec.h_conv)
    want = torch.cat([conv_p[2, :, j * Hp * d:j * Hp * d + 2 * d] for j in range(3)], -1)  # q, k, v of heads 0, 1
    assert torch.equal(conv_l[1], want) and torch.equal(ssm_l[1], ssm_p[2, 0:2])
    assert not conv_l[0].any() and not ssm_l[2].any()
