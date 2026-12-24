"""Unit, static SDK 2.33 AST, `nki.simulate`, and optional `neuronx-cc` compile tests for the fused QSA decode
back kernels of impl qsa_decode_back (`qsa_decode_back_nki.py` + `qsa_decode_back.py`).

Run on CPU / Neuron image:
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/pytest \
      /home/ec2-user/merlin.worktrees/agy-dec-proj/merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_decode_back.py -q
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import pytest
import torch

pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_back as DB
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_back_nki as DBK
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

NEURONX_CC = shutil.which("neuronx-cc") is not None


# --------------------------------------------------------------------------------------------- pure-CPU AST & wrapper
def test_decode_back_static_sdk233_invariants():
    """Strict AST audit of `qsa_decode_back_nki.py` for Neuron SDK 2.33 safety rules (B01/B02/B03/B07/B08/B14)."""
    src = Path(DBK.__file__).read_text()
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "oob_mode.skip" not in src
    assert "nc_n_gather" not in attrs
    assert "fori_loop" not in attrs
    assert "power" not in attrs
    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    arith_ops = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    dma_count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        fn = node.func.attr
        kw = {k.arg: k.value for k in node.keywords}
        if fn in ("tensor_scalar", "scalar_tensor_tensor") and "op0" in kw and "op1" in kw:
            o0 = kw["op0"].attr if isinstance(kw["op0"], ast.Attribute) else ""
            o1 = kw["op1"].attr if isinstance(kw["op1"], ast.Attribute) else ""
            assert not ((o0 in bit_ops and o1 in arith_ops) or (o0 in arith_ops and o1 in bit_ops)), (
                f"mixed arith+bitwise in {fn} at L{node.lineno}: {o0}, {o1}"
            )
        if "dst" in kw and isinstance(kw["dst"], ast.Call) and isinstance(kw["dst"].func, ast.Attribute):
            assert kw["dst"].func.attr != "view", f".view() on dst= at L{node.lineno}"
        if fn == "dma_copy":
            dma_count += 1
            assert "oob_mode" in kw, f"dma_copy missing explicit oob_mode at L{node.lineno}"
            for side in ("src", "dst"):
                if side in kw:
                    for sub in ast.walk(kw[side]):
                        if isinstance(sub, ast.keyword):
                            assert sub.arg != "vector_offset", f"unexpected vector_offset at L{node.lineno}"
    assert dma_count > 0

    # B03: every specialized entry point must be a distinct top-level function with unique __qualname__
    fns = [getattr(DBK, name) for name in DB.ENTRIES]
    assert len({id(f) for f in fns}) == len(DB.ENTRIES)
    assert len({f.__qualname__ for f in fns}) == len(DB.ENTRIES)


def test_decode_back_impls(monkeypatch):
    assert DB.IMPLS == ("off", "ag1_gate", "a2a_gate_wt")
    monkeypatch.setattr(DB, "_KERNELS", {})
    assert [DB.mode(i) for i in DB.IMPLS] == ["off"] * 3  # a host without the kernels runs the unfused back
    monkeypatch.setattr(DB, "_KERNELS", {"dummy": object()})
    assert [DB.mode(i) for i in DB.IMPLS] == list(DB.IMPLS)
    for bad in ("1", "rs_fused", "ag1_fused", "a2a_gate", "invalid_mode"):
        with pytest.raises(ValueError):
            DB.mode(bad)

    o = torch.zeros(64, 12, 256, dtype=torch.float32)
    g = torch.zeros(64, 6, 256, dtype=torch.bfloat16)
    ow = torch.zeros(2560, 1536, dtype=torch.bfloat16)
    assert DB.can_use(o, g, ow, "ag1_gate", kv_shards=2, allow_cpu=True)
    assert not DB.can_use(o, g, ow, "ag1_gate", kv_shards=4, allow_cpu=True)
    assert not DB.can_use(o, g, ow, "ag1_gate", kv_shards=2)  # CPU tensors without allow_cpu
    assert not DB.can_use(o, g, ow, "off", kv_shards=2, allow_cpu=True)
    assert not DB.can_use(o[:63], g[:63], ow, "ag1_gate", kv_shards=2, allow_cpu=True)  # odd rows

    # HBM-neutral `o_w=None, o_w_t=<tensor>` support
    ow_t = ow.t().contiguous()
    assert DB.can_use(o, g, None, "a2a_gate_wt", kv_shards=2, has_a2a=True, allow_cpu=True, o_w_t=ow_t)
    assert not DB.can_use(o, g, None, "a2a_gate_wt", kv_shards=2, has_a2a=False, allow_cpu=True, o_w_t=ow_t)
    assert not DB.can_use(o, g, None, "a2a_gate_wt", kv_shards=2, has_a2a=True, allow_cpu=True, o_w_t=None)
    assert not DB.can_use(o, g, None, "ag1_gate", kv_shards=2, allow_cpu=True, o_w_t=ow_t)

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog_mod

    assert torch.equal(prog_mod._qsa_o_proj({"o_proj_t": ow_t}), ow)
    attn = torch.randn(16, 6, 256, dtype=torch.bfloat16)
    gate16 = torch.randn(16, 6, 256, dtype=torch.bfloat16)
    y_ref = Q.qsa_output(attn, gate16, ow)
    y_wt = SH._qsa_out_opt_wt(attn, gate16, None, ow_t)
    assert float((y_wt.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-30)) <= 2e-3


def test_decode_back_a2a_gate_wt_o_w_none_sim(monkeypatch):
    """Verify `a2a_gate_wt` works end-to-end with `o_w=None, o_w_t=<tensor>` (0 extra HBM pop path)."""
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DB, "_KERNELS", _build_sim_kernels(SimKernel))
    R, hl, hidden = 16, 6, 2560
    m0, l0, o0, m1, l1, o1, gate, ow = DB.make_test_partials(R, hl, hidden, seed=5150)
    ow_t = ow.t().contiguous()
    st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
    st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)
    olm0 = DB.pack_olm_s2(o0, st0)
    olm1 = DB.pack_olm_s2(o1, st1)
    _, out_ref = DB._ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate, ow, shard=1, v_scale=1.0)
    got = DB.merge_gate_output(
        m1, l1, o1, gate, None, torch.tensor([1], dtype=torch.int64),
        ag=lambda x: x, a2a=lambda x: torch.stack([olm0[1], olm1[1]], dim=0),
        stats=st1, v_scale=1.0, o_w_t=ow_t, mode_str="a2a_gate_wt",
    )
    rel = float((got.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-30))
    assert bool(torch.isfinite(got).all()) and float(got[3].abs().max()) == 0.0 and rel <= 5e-3


# --------------------------------------------------------------------------------------------- nki.simulate helpers
def _make_sim_helpers():
    nki = pytest.importorskip("nki")
    import ml_dtypes
    import numpy as np

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a))

    class SimKernel:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                out = self.sim[grid](*[to_np(a) for a in args])
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    return nki, to_np, from_np, SimKernel


def _build_sim_kernels(SimKernel):
    return {name: SimKernel(getattr(DBK, name)) for name in DB.ENTRIES}


@pytest.mark.parametrize(
    "rows,hl,v_scale",
    [
        (16, 6, 1.0),   # MTP p2/p3 TP4
        (15, 6, 1.0),   # odd rows: tests even PSUM transpose stride Re = 16
        (30, 6, 1.0),   # B10 L=3 TP4
        (48, 6, 1.0),   # B16 L=3 TP4
        (64, 6, 1.0),   # B16 L=4 TP4 (primary production target)
        (96, 6, 1.0),   # B24 L=4 TP4
        (128, 6, 1.0),  # B32 L=4 TP4 (full PMAX=128 partitions)
        (16, 6, 2.0),   # scaled FP8 V cache
        (16, 3, 1.0),   # TP8 hl=3
        (16, 12, 1.0),  # TP2 hl=12
    ],
)
def test_decode_back_kernels_parity_sim(rows, hl, v_scale, monkeypatch):
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DB, "_KERNELS", _build_sim_kernels(SimKernel))
    res = DB.back_self_test(
        torch.device("cpu"), rows=rows, hl=hl, hidden=2560, v_scale=v_scale,
        shards=(0, 1), log=lambda *a: None,
    )
    assert res["ok"], res


@pytest.mark.parametrize("mode_str", [m for m in DB.IMPLS if m != "off"])
def test_decode_back_end_to_end_2shard_sim(mode_str, monkeypatch):
    """Two-rank emulated collective test (`ag`, `a2a`) verifying `DB.merge_gate_output` matches
    `qsa_sharded._merge` + `Q.qsa_output` on BOTH shards 0 and 1 (incl. empty & extreme rows)."""
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DB, "_KERNELS", _build_sim_kernels(SimKernel))

    R, hl, hidden = 16, 6, 2560
    m0, l0, o0, m1, l1, o1, gate0, ow0 = DB.make_test_partials(R, hl, hidden, seed=4242)
    _, _, _, _, _, _, gate1, ow1 = DB.make_test_partials(R, hl, hidden, seed=4243)
    ow0_t, ow1_t = ow0.t().contiguous(), ow1.t().contiguous()
    st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
    st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)

    # Emulate synchronized 2-rank collectives across shard 0 and shard 1 (the layout it finds, sink included, goes back
    # after: later tests in the process run with it)
    prev_s, prev_sink = SH.KV_SHARDS, SH.SINK_BLOCK
    SH.configure(2, sink=True)
    try:
        # Reference baseline on both shards
        ref_outs = []
        for s, ms, ls, os_, gs, ows in ((0, m0, l0, o0, gate0, ow0), (1, m1, l1, o1, gate1, ow1)):
            _, out_r = DB._ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gs, ows, s, v_scale=1.0)
            ref_outs.append(out_r)

        # Build shard-local inputs to collectives and run DB.merge_gate_output per shard
        got_outs = []
        olm0 = DB.pack_olm_s2(o0, st0)
        olm1 = DB.pack_olm_s2(o1, st1)
        olm_all = torch.cat([olm0, olm1], dim=0)

        for s, ms, ls, os_, sts, gs, ows, owts in (
            (0, m0, l0, o0, st0, gate0, ow0, ow0_t),
            (1, m1, l1, o1, st1, gate1, ow1, ow1_t),
        ):
            def ag_fn(x, _oa=olm_all):
                return _oa

            def a2a_fn(x, _s=s, _o0=olm0, _o1=olm1):
                return torch.stack([_o0[_s], _o1[_s]], dim=0)

            got = DB.merge_gate_output(
                ms, ls, os_, gs, ows, torch.tensor([s], dtype=torch.int64),
                ag=ag_fn, a2a=a2a_fn, stats=sts, v_scale=1.0, o_w_t=owts, mode_str=mode_str,
            )
            got_outs.append(got)

        for s in (0, 1):
            rel = float((got_outs[s].float() - ref_outs[s].float()).norm()
                        / ref_outs[s].float().norm().clamp_min(1e-30))
            assert bool(torch.isfinite(got_outs[s]).all())
            assert float(got_outs[s][3].abs().max()) == 0.0
            assert rel <= 5e-3, f"mode={mode_str} shard={s} rel={rel:.3e}"
    finally:
        SH.configure(prev_s, sink=(prev_sink == 1))


def test_decode_back_kv_shard_clamp_b07_sim(monkeypatch):
    """Verify B07 SBUF clamping of `kv_shard` to `[0, 1]` prevents OOB even on bogus shard values."""
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DB, "_KERNELS", _build_sim_kernels(SimKernel))
    R, hl = 16, 6
    m0, l0, o0, m1, l1, o1, gate, _ = DB.make_test_partials(R, hl, 2560, seed=777)
    st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
    st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)
    olm_all = torch.cat([DB.pack_olm_s2(o0, st0), DB.pack_olm_s2(o1, st1)], dim=0)
    out_s0 = DB.merge_gate_s2(olm_all, gate, torch.tensor([0], dtype=torch.int64))
    out_neg = DB.merge_gate_s2(olm_all, gate, torch.tensor([-7], dtype=torch.int64))
    out_s1 = DB.merge_gate_s2(olm_all, gate, torch.tensor([1], dtype=torch.int64))
    out_hi = DB.merge_gate_s2(olm_all, gate, torch.tensor([99], dtype=torch.int64))
    assert torch.equal(out_neg, out_s0)
    assert torch.equal(out_hi, out_s1)


# --------------------------------------------------------------------------------------------- neuronx-cc compile
@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize(
    "entry,rows,hl",
    [
        ("qsa_dec_pack_olm_s2", 64, 6),
        ("qsa_dec_pack_olm_s2", 96, 6),
        ("qsa_dec_merge_gate_s2", 64, 6),
        ("qsa_dec_merge_gate_s2", 96, 6),
        ("qsa_dec_merge_gate_a2a_s2", 64, 6),
        ("qsa_dec_merge_gate_a2a_s2", 96, 6),
    ],
)
def test_decode_back_compiles_trn2(entry, rows, hl, tmp_path, monkeypatch):
    nki, to_np, _, _ = _make_sim_helpers()
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    H, D, E = 2 * hl, 256, 264
    if entry == "qsa_dec_pack_olm_s2":
        args = [torch.zeros(rows, H, D, dtype=torch.float32), torch.zeros(2, rows * H, dtype=torch.float32)]
    elif entry == "qsa_dec_merge_gate_s2":
        args = [torch.zeros(4, rows, hl, E, dtype=torch.float32), torch.zeros(rows, hl, D, dtype=torch.bfloat16),
                torch.zeros(1, 1, dtype=torch.int32)]
    elif entry == "qsa_dec_merge_gate_a2a_s2":
        args = [torch.zeros(2, rows, hl, E, dtype=torch.float32), torch.zeros(rows, hl, D, dtype=torch.bfloat16)]
    else:
        raise AssertionError(entry)

    fn = getattr(DBK, entry)
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 artifacts_dir=str(tmp_path), _executor=lambda *a, **kw: None)
    k[2](*[to_np(a) for a in args])
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, f"found oob_is_err=false in {entry}"
    assert mlir.count("oob_is_err=true") > 0, f"expected oob_is_err=true in {entry}"
