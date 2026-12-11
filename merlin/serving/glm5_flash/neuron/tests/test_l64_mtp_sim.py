"""The latency layout's MTP regions (engine/l64.py `r_vstep`, `_mtp_core`, `r_spec_draft`, `r_mtp_first`) under the NKI
CPU simulator on the checkpoint's rank-0 latency shards of layers 2-4 (K with the dense FFN, D and K with the MoE) and
of the MTP layer (layers.45), in the fake world (`l64._W["fake"]`: a collective's every rank copy is this rank's).
Run eagerly with the served kernels: the KDA chain kernel (`kda_hl2.chain_kernel`) and the 1-row in-place kernel, the
DSA decode front with the production / iso attention, the fused 1-row router + slice MoE and the MTP decoder's fused
R-row router + slice MoE (`moe_slice.route_rows_partial`).

(a) the verify (k + 1 = 4 rows of one request at consecutive positions, the KDA chain from KDA slot kin with row i's
    state into kout[i]) vs 4 sequential one-row steps (`r_step`, the KDA state in place): each row's streams and
    every layer's row-i KDA snapshot close to the sequential step's (the paths differ in rounding only: the R > 1
    DSA kernel); the input KDA slot and every other slot untouched; the DSA caches written at the rows' positions of
    the request's slot only;
(b) the MTP layer over 4 rows (`_mtp_core`, the iso DSA kernel, the rows MoE) vs each row alone at R 1: close; its
    DSA cache writes land in the request's slot at the rows' positions;
(c) `r_spec_draft` (synthetic a 2 and the real match run) and `r_mtp_first` on the device code path: deterministic,
    the next positions / KDA slots / tokens as specified, the chained steps' cache writes at start + a + i, and
    `r_mtp_first`'s chain = the same `_mtp_core` steps as `r_spec_draft`'s chain from the same row;
(d) the MTP decoder's R-row MoE is the fused rows kernel: every row bitwise the 1-row fused kernel's (a decoder
    without MTP, C2 / C4, keeps the torch router).

Needs the checkpoint (GLM_MODEL_DIR, default /model); importorskip-gated on torch, nki and libtorch_neuronx_lite.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_l64_mtp_sim.py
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
K = 3
P = 1500  # the verify's first row position (context bucket 2048)
SLOT = 1
S = 3  # latency slots: scratch 0 + 2


def i32(v):
    return torch.tensor(v, dtype=torch.int32)


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.fixture(scope="module")
def dec():
    from merlin.serving.glm5_flash.reference.config import TextConfig

    mp = pytest.MonkeyPatch()
    mp.setitem(L._W, "fake", True)
    mp.setitem(L._W, "mtp", False)  # (the decoder sets "mtp" / "rank"; restored after the module)
    mp.setitem(L._W, "rank", 0)
    mp.setattr(L.rt, "device", lambda i=0: torch.device("cpu"))
    cfg = TextConfig.from_model_dir(MODEL_DIR)
    d = L.L64Decode(0, L.WORLD, slots=S, cmax=9216, layers=LAYERS, log=lambda *a: None, buckets=(2048, 9216), cfg=cfg,
                    mtp_k=K)
    assert L._W["mtp"] and L._W["rank"] == 0
    d.alloc_pools()
    g = torch.Generator().manual_seed(5)
    for L_ in LAYERS:  # a context of random states / caches in every slot
        for t in d.pools[L_]:
            if t.dtype == torch.float32 and t.dim() == 4 and not cfg.is_dsa(L_):
                t.copy_(torch.randn(t.shape, generator=g) * 0.05)
            else:
                t.copy_((torch.randn(t.shape, generator=g) * 0.5).to(t.dtype))
    for t in d.pool_mtp:
        t.copy_((torch.randn(t.shape, generator=g) * 0.5).to(t.dtype))
    yield d
    mp.undo()


def _pools(d):
    return {L_: tuple(t.clone() for t in d.pools[L_]) for L_ in LAYERS}


def _args(d, pools, slots, start, nv, Cb):
    pat = "".join("D" if d.cfg.is_dsa(L_) else "K" for L_ in LAYERS)
    return (d.w_head, d.cfg.hc_mult, pat, [d.w[L_] for L_ in LAYERS], [pools[L_] for L_ in LAYERS], slots, start, nv,
            Cb, "bf16", d.cfg.rms_norm_eps)


IDS = [101, 202, 303, 404]


@pytest.fixture(scope="module")
def verify(dec):
    d = dec
    kin, kout = d.kslot(SLOT, 0), [d.kslot(SLOT, j) for j in range(1, K + 2)]
    p0 = _pools(d)
    pv = _pools(d)
    g, sv = L.r_vstep(i32(IDS), *_args(d, pv, i32([SLOT] * 4), i32([P + i for i in range(4)]), i32([1] * 4), 2048),
                      (i32([kin]), i32(kout)))
    ps = _pools(d)
    seq, states = [], []
    for i in range(4):
        _o, s1 = L.r_step(i32(IDS[i:i + 1]), *_args(d, ps, i32([SLOT]), i32([P + i]), i32([1]), 2048))
        seq.append(s1)
        states.append({L_: tuple(t[kin].clone() for t in ps[L_]) for L_ in LAYERS if not d.cfg.is_dsa(L_)})
    return dict(p0=p0, pv=pv, ps=ps, sv=sv, g=g, seq=seq, states=states, kin=kin, kout=kout)


def test_verify_rows_close_to_sequential_steps(verify):
    sv = verify["sv"]
    assert torch.isfinite(sv.float()).all()
    for i in range(4):
        rel = _rel(sv[i], verify["seq"][i][0])
        assert rel < 2e-2, (i, rel)


def test_verify_kda_snapshots_and_untouched_slots(dec, verify):
    pv, p0, kin, kout = verify["pv"], verify["p0"], verify["kin"], verify["kout"]
    for L_ in LAYERS:
        if dec.cfg.is_dsa(L_):
            continue
        for t, t0 in zip(pv[L_], p0[L_]):
            assert torch.equal(t[kin], t0[kin])  # the chain reads its input slot, never writes it
            for s in range(t.shape[0]):
                if s not in kout:
                    assert torch.equal(t[s], t0[s]), (L_, s)
        for i in range(4):  # row i's snapshot ~ the sequential state after row i
            for t, ref in zip(pv[L_], verify["states"][i][L_]):
                rel = _rel(t[kout[i]], ref)
                assert rel < 2e-2, (L_, i, rel)


def test_verify_dsa_writes_the_request_slot_only(dec, verify):
    pv, p0, ps = verify["pv"], verify["p0"], verify["ps"]
    for L_ in LAYERS:
        if not dec.cfg.is_dsa(L_):
            continue
        lat, lat0, lats = pv[L_][0], p0[L_][0], ps[L_][0]
        for s in range(S):
            if s != SLOT:
                assert torch.equal(lat[s], lat0[s])
        rows = slice(P, P + 4)
        assert not torch.equal(lat[SLOT, rows], lat0[SLOT, rows])
        assert torch.equal(lat[SLOT, :P], lat0[SLOT, :P]) and torch.equal(lat[SLOT, P + 4:], lat0[SLOT, P + 4:])
        assert _rel(lat[SLOT, rows], lats[SLOT, rows]) < 2e-2


def _mpools(d):
    return tuple(t.clone() for t in d.pool_mtp)


def test_mtp_core_rows_close_to_one_row(dec):
    d = dec
    g = torch.Generator().manual_seed(11)
    h = (torch.randn(4, 4096, generator=g)).to(torch.bfloat16)
    ids = i32([11, 22, 33, 44])
    starts = [P + i for i in range(4)]
    pm = _mpools(d)
    out4, z4 = L._mtp_core(ids, h, d.w_head, d.w_mtp, pm, i32([SLOT] * 4), i32(starts), i32([1] * 4), 2048,
                           d.cfg.rms_norm_eps)
    lat0 = d.pool_mtp[0]
    assert not torch.equal(pm[0][SLOT, P:P + 4], lat0[SLOT, P:P + 4])
    for s in range(S):
        if s != SLOT:
            assert torch.equal(pm[0][s], lat0[s])
    for i in range(4):  # each row alone (its own cache write; the rows above it written as the 4-row step wrote them)
        p1 = tuple(t.clone() for t in pm)
        out1, z1 = L._mtp_core(ids[i:i + 1], h[i:i + 1], d.w_head, d.w_mtp, p1, i32([SLOT]), i32([starts[i]]),
                               i32([1]), 2048, d.cfg.rms_norm_eps)
        assert _rel(z4[i], z1[0]) < 2e-2, i
    assert torch.isfinite(z4.float()).all() and out4.dtype == torch.int32


@pytest.mark.parametrize("use,a_in", [(1, 2), (0, 0)])
def test_spec_draft_and_first(dec, verify, use, a_in):
    d = dec
    vids = i32(IDS)
    g = verify["g"]
    start = i32([P + i for i in range(4)])
    kall = i32([d.kslot(SLOT, j) for j in range(d.ksnap)])
    kout = i32(verify["kout"])
    runs = []
    for _ in range(2):
        pm = _mpools(d)
        out = L.r_spec_draft(vids, g, start, kout, kall, i32([a_in]), i32([use]), verify["sv"], d.w_head, d.w_mtp, pm,
                             i32([SLOT] * 4), i32([SLOT]), 2048, d.cmax, d.cfg.rms_norm_eps)
        runs.append((out, pm))
    (acc, s2, nv2, kin2, ko2, info), pm = runs[0]
    assert all(torch.equal(x, y) for x, y in zip(runs[0][0], runs[1][0]))  # deterministic
    assert all(torch.equal(x, y) for x, y in zip(runs[0][1], runs[1][1]))
    a = int(info[0])
    m = 0
    while m < K and IDS[1 + m] == int(g[m]):
        m += 1
    assert a == (a_in if use else m)
    toks = [IDS[1 + i] if i < a else int(g[a]) for i in range(4)]
    assert info.tolist() == [a] + toks and int(acc[0]) == int(g[a]) and acc.shape == (K + 1,)
    assert s2.tolist() == [P + a + 1 + i for i in range(4)] and nv2.tolist() == [1] * 4
    assert kin2.tolist() == [verify["kout"][a]] and sorted(ko2.tolist() + kin2.tolist()) == sorted(kall.tolist())
    lat0 = d.pool_mtp[0]
    written = set(range(P, P + 4)) | {P + a + i for i in range(1, K)}  # the extend's rows, then the chained steps
    for q in range(P - 2, P + 8):
        assert torch.equal(pm[0][SLOT, q], lat0[SLOT, q]) == (q not in written), q
    if use:  # r_mtp_first's chain is the same steps from the same row: the hidden of row a, token toks[a]
        hb = torch.zeros(S, 4096, dtype=torch.bfloat16)
        hb[SLOT] = L.mhc.final_hidden(verify["sv"], d.w_head)[a]
        p2 = _mpools(d)
        L._mtp_core(i32(toks), L.mhc.final_hidden(verify["sv"], d.w_head), d.w_head, d.w_mtp, p2, i32([SLOT] * 4),
                    start, i32([1] * 4), 2048, d.cfg.rms_norm_eps)  # the extend's cache writes, as r_spec_draft's
        first = L.r_mtp_first(i32([toks[a]]), hb, i32([SLOT]), d.w_head, d.w_mtp, p2, i32([SLOT]),
                              i32([P + a]), K, 2048, d.cmax, d.cfg.rms_norm_eps)
        assert first[1:].tolist() == acc[1:].tolist()
        assert all(torch.equal(x, y) for x, y in zip(p2, pm))


@pytest.mark.parametrize("layer", [3, 4])
def test_mtp_decoder_moe_rows_bitwise_one_row(dec, monkeypatch, layer):
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    w = dec.w[layer]["ffn"]
    g = torch.Generator().manual_seed(40 + layer)
    x = (torch.randn(4, 4096, generator=g)).to(torch.bfloat16)
    used = []
    real = MS.route_rows_partial
    monkeypatch.setattr(MS, "route_rows_partial", lambda *a: used.append(1) or real(*a))
    y4 = L._ffn_partial(x, w)
    assert used
    for r in range(4):
        y1 = L._ffn_partial(x[r:r + 1], w)
        assert torch.equal(y4[r:r + 1].view(torch.int32), y1.view(torch.int32)), r
    monkeypatch.setitem(L._W, "mtp", False)  # a decoder without MTP (C2 / C4): the torch router path
    used.clear()
    yt = L._ffn_partial(x, w)
    assert not used and float((yt - y4).norm() / y4.norm()) < 2e-2
