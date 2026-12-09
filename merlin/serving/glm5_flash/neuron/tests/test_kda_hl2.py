"""The fused KDA decode kernels at Hl 2 heads per rank (`ops/kda_hl2.py`, the latency layout's KDA decode) under the
NKI CPU simulator (NKI_SIMULATOR=1) and BIRSim.

(a) the source patch: every anchor of `kda_hl2.REPL` occurs once in today's `kda_decode_fused_nki.py`, a missing or
    duplicated anchor (or cut marker) raises naming it, and the variant module is registered so the NKI compile-cache
    salt covers its text;
(b) `ip_kernel()` (stage A in place) at B 1 / 2 / 4 / 8 against the compiled-torch stand-in run from the kernel's own
    yin (`selftest.kda_decode_vs_torch_check`, the fused kernel's tight limits: state <= 1e-5, partial <= 5e-4, conv
    bitwise, the in-projection check), every other slot untouched; synthetic Hl-2 shards (and TP32 checkpoint shards
    of layer 4 when GLM_MODEL_DIR is mounted);
(c) `chain_kernel()` (the C1 MTP verify): B rows of one request from input slot s_in, per-row snapshots into slots_out,
    bitwise B sequential `ip_kernel()` steps (step b: the same B rows, row b on a working slot that carries the state,
    the other rows on scratch slots; the same moving width B as the chain, since the simulator's numpy matmuls depend
    on it): every row's partial, yin, conv and state snapshot; the input slot and every other slot unchanged, the
    snapshots distinct;
(d) neuronx-cc + BIRSim: the variant compiles for trn2 at B 1 (x^T's padded PSUM columns) and in chain mode at B 4, its
    outputs against the simulator's.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_kda_hl2.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

import torch.nn.functional as F  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import kda_hl2 as H  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import gate32  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import MODEL_DIR, synthetic_shard  # noqa: E402
from merlin.serving.glm5_flash.service import selftest as ST  # noqa: E402

HL, TP, S = 2, 32, 12


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def shard(kind: str):
    """An Hl-2 shard with its decode layouts: "sat" / "free" synthetic (gate at its lower bound / free), "r0" / "r21"
    the checkpoint's layer-4 TP32 shard of that rank (skipped without the checkpoint)."""
    if kind in ("sat", "free"):
        w = synthetic_shard(HL, seed=7, saturate=kind == "sat")
        w.update(K.decode_layouts(w))
        return w, None
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint

    ck = checkpoint()
    return K.shard_kda(ck, 4, int(kind[1:]), TP), ck.get("layers.4.input_layernorm.weight")


def inputs(B, seed, nw, n=S):
    """x [B, 4096] bf16 and n-slot pools, every slot non-zero (the checkpoint's normed rows with `nw`)."""
    if nw is not None:
        return ST.kda_decode_vs_torch_inputs(B, HL, n, seed=seed, norm_w=nw)[:3]
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(B, 4096, generator=g) + 0.5).to(torch.bfloat16)
    conv = (torch.randn(n, 3, 3 * HL * 128, generator=g) * 0.5).to(torch.bfloat16)
    return x, conv, torch.randn(n, HL, 128, 128, generator=g) * 0.05


KINDS = ["sat", "free"] + (["r0", "r21"] if os.path.exists(os.path.join(MODEL_DIR, "config.json")) else [])


# ------------------------------------------------------------------------------------------------ (a) the patch
def test_anchors_once_and_a_stale_anchor_raises():
    base = H._BASE.read_text()
    assert H.patched_source(base) == H.SOURCE
    body = H.SOURCE[:H.SOURCE.index(H._CUT)]
    assert all(body.count(b) == 1 for b in H.REPL.values())
    assert H.SOURCE[H.SOURCE.index(H._CUT):] == base[base.index(H._CUT):]  # round 17's kernel untouched
    for i, a in enumerate(H.REPL):
        with pytest.raises(RuntimeError, match=f"anchor {i} of REPL occurs 0 times"):
            H.patched_source(base.replace(a, ""))
        with pytest.raises(RuntimeError, match=f"anchor {i} of REPL occurs 2 times"):
            H.patched_source(base.replace(a, a + a, 1))
    with pytest.raises(RuntimeError, match="must occur once"):
        H.patched_source(base.replace(H._CUT, "def renamed("))


def test_variant_module_is_salted_by_its_own_text():
    from merlin.serving.glm5_flash.neuron import nki_cache_key as NK

    m = H.module()
    assert m.__name__ == H._NAME and sys.modules[H._NAME] is m and open(m.__file__).read() == H.SOURCE
    assert m.kda_decode_fused_tkg_ip_a.__module__ == H._NAME
    assert [p for _, p in NK.module_closure(H._NAME)] == [m.__file__]
    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    assert NK.source_salt(m.kda_decode_fused_tkg_ip_a) != NK.source_salt(KF.kda_decode_fused_tkg_ip_a)
    assert m.RING == 5 and KF.RING == 6


# ------------------------------------------------------------------------------------------------ (b) ip kernel
def ip_step(x, w, conv, ssm, slots):
    """One in-place step on the given pools -> (partial fp32 [B, 4096], yin bf16 [B, 3C + Hl + 256])."""
    parts, yq, yinx = H.ip_kernel()[K.DECODE_PROGS](*K.decode_fused_args(x, w, conv, ssm, slots))
    return K.sum_parts(parts), torch.cat([yq, yinx], 1)


@pytest.mark.parametrize("B", [1, 2, 4, 8])
@pytest.mark.parametrize("kind", KINDS)
def test_ip_kernel_against_compiled_torch_from_yin(kind, B):
    w, nw = shard(kind)
    x, conv0, ssm0 = inputs(B, 60 + B, nw)
    slots = (torch.randperm(S - 1, generator=torch.Generator().manual_seed(B))[:B] + 1).to(torch.int32)
    conv, ssm = conv0.clone(), ssm0.clone()
    with torch.no_grad():
        partial, yin = ip_step(x, w, conv, ssm, slots)
        with gate32():
            ro, rc, rs = K.kda_decode_from_yin(yin, w, conv0, ssm0, slots)
    inproj = ST.inproj_check(yin, F.linear(x, w["w_in"]), x, w["w_in"])
    score, d = ST.kda_decode_vs_torch_check([partial, conv[slots.long()].float(), ssm[slots.long()]],
                                            [ro.float(), rc.float(), rs], inproj)
    assert d["finite"] and d["conv_equal"] and d["ssm"] <= 1e-5 and d["out"] <= 5e-4 and d["inproj"]["ok"], d
    rest = [s for s in range(S) if s not in set(slots.tolist())]
    assert ST.bits_equal(conv[rest], conv0[rest]) and ST.bits_equal(ssm[rest], ssm0[rest])


# ------------------------------------------------------------------------------------------------ (c) chain mode
@pytest.mark.parametrize("B", [2, 4, 5, 6])
@pytest.mark.parametrize("kind", KINDS)
def test_chain_bitwise_sequential_rows(kind, B):
    w, nw = shard(kind)
    n = 18
    x, cp, sp = inputs(B, 130 + B, nw, n)
    s_in, work, outs = 3, 12, [5, 9, 7, 11, 2, 10][:B]
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    with torch.no_grad():
        cs, ss = cp.clone(), sp.clone()  # sequential: step b runs every row, row b on the working slot
        cs[work], ss[work] = cp[s_in], sp[s_in]
        ref_p, ref_y, snaps = [], [], []
        for b in range(B):
            sl = [13 + r if r < b else 12 + r for r in range(B)]
            sl[b] = work
            p, y = ip_step(x, w, cs, ss, i32(sl))
            ref_p.append(p[b])
            ref_y.append(y[b])
            snaps.append((cs[work].clone(), ss[work].clone()))
        cc, sc = cp.clone(), sp.clone()
        parts, yq, yinx = H.chain_kernel()[K.DECODE_PROGS](*H.chain_args(x, w, cc, sc, i32([s_in]), i32(outs)))
        p, y = K.sum_parts(parts), torch.cat([yq, yinx], 1)
    d = dict(partial=all(ST.bits_equal(p[b], ref_p[b]) for b in range(B)),
             yin=all(ST.bits_equal(y[b], ref_y[b]) for b in range(B)),
             conv=all(ST.bits_equal(cc[outs[b]], snaps[b][0]) for b in range(B)),
             ssm=all(ST.bits_equal(sc[outs[b]], snaps[b][1]) for b in range(B)),
             carried=rel(snaps[B - 1][1], snaps[0][1]),
             input_kept=ST.bits_equal(cc[s_in], cp[s_in]) and ST.bits_equal(sc[s_in], sp[s_in]),
             rest_kept=all(ST.bits_equal(cc[s], cp[s]) and ST.bits_equal(sc[s], sp[s])
                           for s in range(n) if s not in outs))
    assert d["partial"] and d["yin"] and d["conv"] and d["ssm"], d
    assert d["carried"] > 1e-3 and d["input_kept"] and d["rest_kept"], d


# ------------------------------------------------------------------------------------------------ (d) BIRSim
NAMES = ("x", "w_in_t", "w_b_t", "conv_rows", "ssm_rows", "slots", "conv_t", "f_bt", "g_bt", "aux", "o_proj_t")


@pytest.mark.parametrize("mode,B", [("ip", 1), ("chain", 4)])
def test_birsim_against_the_simulator(mode, B):
    pytest.importorskip("neuronxcc")
    import ml_dtypes
    import numpy as np

    from merlin.serving.glm5_flash.sim.birsim import birsim_run, has_birsim

    if not has_birsim():
        pytest.skip("nki / neuronx-cc BIRSim not installed on this host")
    w, _ = shard("free")
    x, conv, ssm = inputs(B, 200 + B, None)
    if mode == "ip":
        fn, names = H.module().kda_decode_fused_tkg_ip_a, NAMES
        a = K.decode_fused_args(x, w, conv.clone(), ssm.clone(), torch.arange(1, B + 1, dtype=torch.int32))
        sim = H.ip_kernel()[K.DECODE_PROGS](*a)
        a = K.decode_fused_args(x, w, conv.clone(), ssm.clone(), torch.arange(1, B + 1, dtype=torch.int32))
    else:
        fn, names = H.module().kda_decode_fused_tkg_ip_a_chain, NAMES[:6] + ("slots_out",) + NAMES[6:]
        mk = lambda: H.chain_args(x, w, conv.clone(), ssm.clone(), torch.tensor([3], dtype=torch.int32),  # noqa: E731
                                  torch.tensor([5, 9, 7, 11], dtype=torch.int32))
        sim = H.chain_kernel()[K.DECODE_PROGS](*mk())
        a = mk()
    np_ = lambda t: (t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
                     if t.dtype == torch.bfloat16 else t.contiguous().numpy())
    out = birsim_run(fn, 2, {n: np_(t) for n, t in zip(names, a)})
    part = torch.from_numpy(np.asarray(out[0], dtype=np.float32).reshape(2, B, 4096))
    y16 = [torch.from_numpy(np.ascontiguousarray(np.asarray(o)).view(np.int16).copy()).view(torch.bfloat16)
           for o in out[1:3]]
    assert rel(K.sum_parts(part), K.sum_parts(sim[0])) <= 1e-4
    for yb, ys in zip(y16, sim[1:3]):
        yb = yb.reshape(ys.shape)
        assert rel(yb, ys) <= 2e-3 and int((yb != ys).sum()) <= max(4, ys.numel() // 1000), (yb != ys).sum()
