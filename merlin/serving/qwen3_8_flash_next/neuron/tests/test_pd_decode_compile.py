"""neuronx-cc (task image): every NKI kernel PD_DECODE_8C launches, at the shapes it launches them, compiles to a trn2
LNC2 NEFF, and no lowered DMA relies on out-of-bounds skipping (`oob_is_err=false` in the MLIR: plan 45, j198 / j200 —
such DMAs fault the sequencer after enough earlier kernels in a process). Each compile runs in its own fresh temp
directory (neuronx-cc writes its log into the working directory).

- plan 50's round-1 fused decode MoE kernel at EP32 (16 local experts) and T = 192 (verify / MTP pass 1: 8 groups x
  24 rows), 64 (MTP pass 2) and 256 (one slice of the bench's prefill);
- the sharded QSA decode kernels at kv_shards 2, C 131k (16,384 local groups, 2,048 local blocks) and 262k (32,768 /
  4,096: the task's max_context), the engine's pool of 27,500 blocks: scores and attention at 24 rows, the radix
  values select at 32 rows (24 padded, `radix_launch_rows`), the counting threshold at 32 rows x 2,048 candidates
  (1,024 padded, `count_pad`), gid width 15 / 16.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_pd_decode_compile.py
"""

from __future__ import annotations

import shutil

import pytest
import torch

nki = pytest.importorskip("nki")
pytestmark = pytest.mark.skipif(shutil.which("neuronx-cc") is None, reason="needs neuronx-cc (task image)")

NB = 27500  # PD_DECODE_8C num_blocks
C = 131072
ROWS = 24   # B8 x L3


def _np(args):
    import ml_dtypes

    out = []
    for t in args:
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bfloat16:
                out.append(t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16))
            elif t.dtype == torch.float8_e4m3fn:  # the standalone flow takes Trainium e4m3 (NCC_EOCP001)
                out.append(t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3))
            else:
                out.append(t.contiguous().numpy())
        else:
            out.append(t)
    return out


def _compile(fn, args, tmp_path, monkeypatch, grid=2) -> str:
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[grid](*_np(args))
    # the backend ran (instruction stats of the LNC2 NEFF), not only the NKI front end's MLIR
    assert (tmp_path / "nc00/sg00/instruction_stats.txt").is_file(), sorted(p.name for p in tmp_path.rglob("*"))[:40]
    return (tmp_path / "module.mlir").read_text()


def _no_oob_skip(mlir: str, what: str):
    assert mlir.count("oob_is_err=false") == 0, f"{what}: {mlir.count('oob_is_err=false')} DMAs skip out of bounds"
    assert mlir.count("oob_is_err=true") > 0, what


@pytest.mark.parametrize("T", [192, 64, 256])
def test_fused_moe_r1_compiles(T, tmp_path, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_decode_fused import _layer, _rows

    w = _layer(512, 16, 2560, 640, 32)
    op = MF.fused_operands(w)
    _no_oob_skip(_compile(MF.K1.moe_decode_r1_fused_gu, MF.r1_args(_rows(T, 2560), op), tmp_path, monkeypatch),
                 f"r1 T={T}")


def _qsa():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    SH.configure(2, sink=True)
    return Q, SH


@pytest.mark.parametrize("C", [131072, 262144])
def test_scores_kernel_compiles(C, tmp_path, monkeypatch):
    Q, SH = _qsa()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK

    try:
        g = torch.Generator().manual_seed(0)
        NLB = C // SH.TOK_PER_SB
        comp = torch.zeros(NB, 8, 128, dtype=torch.bfloat16)
        lbt = torch.randint(2, NB, (ROWS, NLB), generator=g, dtype=torch.int32)
        pos = torch.randint(0, C, (ROWS,), generator=g)
        q_idx = torch.randn(ROWS, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
        n = min(NLB, SH.SCORES_MAX_NLB)  # one launch's column chunk (262k at ks2: 2 chunks of 2,048 blocks)
        args = SH.decode_scores_args(q_idx, comp, lbt[:, :n], pos, SH.gid_table(C // 8, 1)[:n * SH.GPB])
        assert SH.decode_kernel_rows(ROWS) == ROWS
        _no_oob_skip(_compile(DK.qsa_decode_scores, args, tmp_path, monkeypatch), "scores")
    finally:
        SH.configure(4)


@pytest.mark.parametrize("C,lookup", [(131072, None), (262144, None), (262144, "gather"), (262144, "sep"),
                                      (262144, "chunk"), (262144, "dma")])
def test_attn_kernel_compiles(C, lookup, tmp_path, monkeypatch):
    """The attention kernel as served (lookup None: `LOOKUP`) and with each block lookup (plan 56) at 262k."""
    Q, SH = _qsa()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK

    try:
        g = torch.Generator().manual_seed(1)
        NLB = C // SH.TOK_PER_SB
        cache = {k: torch.zeros(NB, 32, 1, 256, dtype=torch.bfloat16) for k in ("k", "v")}
        lbt = torch.randint(2, NB, (ROWS, NLB), generator=g, dtype=torch.int32)
        groups = torch.randint(0, C // 8, (ROWS, 1, SH.K_SEL + 1), generator=g, dtype=torch.int32)
        valid = torch.rand(ROWS, 1, (SH.K_SEL + 1) * 4, generator=g) > 0.5
        q12 = torch.randn(ROWS, 12, 256, generator=g).to(torch.bfloat16)
        args = SH.decode_attn_args(q12, cache, lbt, groups, valid)
        fn = DK.qsa_decode_attn if lookup is None else DK.attn_variant(lookup)
        _no_oob_skip(_compile(fn, args, tmp_path, monkeypatch), "attn")
    finally:
        SH.configure(4)


@pytest.mark.parametrize("rows,C", [(80, 262144), (96, 262144), (128, 262144)])
def test_attn_kernel_large_rows_compiles(rows, C, tmp_path, monkeypatch):
    """Single-launch qsa_decode_attn for B=16 K=4 (80), B=24 K=3 (96), and B=32 K=3 (128) at C=262k:
    verifies chunked tlk, TLV ring SBUF headroom, and per-plane pl_k PSUM bank split at R=128."""
    Q, SH = _qsa()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK

    try:
        g = torch.Generator().manual_seed(rows)
        NLB = C // SH.TOK_PER_SB
        cache = {k: torch.zeros(NB, 32, 1, 256, dtype=torch.bfloat16) for k in ("k", "v")}
        lbt = torch.randint(2, NB, (rows, NLB), generator=g, dtype=torch.int32)
        groups = torch.randint(0, C // 8, (rows, 1, SH.K_SEL + 1), generator=g, dtype=torch.int32)
        valid = torch.rand(rows, 1, (SH.K_SEL + 1) * 4, generator=g) > 0.5
        q12 = torch.randn(rows, 12, 256, generator=g).to(torch.bfloat16)
        args = SH.decode_attn_args(q12, cache, lbt, groups, valid)
        _no_oob_skip(_compile(DK.qsa_decode_attn, args, tmp_path, monkeypatch), f"attn R={rows}")
    finally:
        SH.configure(4)


@pytest.mark.parametrize("B,L,tag", [(12, 4, "g0"), (12, 4, "g0b"), (16, 4, "g1"), (16, 5, "g2")])
def test_gdn_core_deep_mtp_compiles(B, L, tag, tmp_path, monkeypatch):
    """gdn_core_tkg compiles cleanly for B24 K=3 (12+12, L=4), B16/B32 K=3 (16, L=4), and B16 K=4 (16, L=5),
    verifying chunked pxt transpose (N=64/80) and per-kh pdt PSUM split (L=5) with distinct B03 tags."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_gdn_layer_nki import synth_weights

    dims = G.gdn_dims(tp=4)
    w = G.shard_gdn_weights(synth_weights(), 0, 4)
    wk = GL.prep_core_weights(w, dims, 2)
    S = 48
    conv, ssm, pend = GL.new_core_pools(S, dims, L, "cpu", torch.float32, 2)
    sl, crd, cwr, sel = GL.core_indices(torch.arange(B), torch.zeros(B, dtype=torch.long), L, S)
    x = torch.randn(B * L, dims.hidden, dtype=torch.bfloat16)
    args = [x, wk["g1_wi"], wk["g1_wo"], conv, ssm, pend, wk["g1_conv_cm"], wk["gdn_aux"], sl, crd, cwr, sel]
    fn = K.make_core_kernel("g1", tag=tag)
    _no_oob_skip(_compile(fn, args, tmp_path, monkeypatch), f"gdn B={B} L={L} {tag}")


@pytest.mark.parametrize("C", [131072, 262144])
def test_radix_values_kernel_compiles(C, tmp_path, monkeypatch):
    Q, SH = _qsa()
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v

    try:
        R = SH.radix_launch_rows(ROWS)
        assert R == 32
        x = torch.randn(R, C // 8)
        _no_oob_skip(_compile(qsa_topk512v, [x], tmp_path, monkeypatch), "radix values")
    finally:
        SH.configure(4)


@pytest.mark.parametrize("C", [131072, 262144])
def test_count_kernel_compiles(C, tmp_path, monkeypatch):
    Q, SH = _qsa()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC

    try:
        bits = SH._gid_bits(C // 8)
        assert bits == {131072: 15, 262144: 16}[C]
        v = torch.randn(ROWS, 1024)
        gid = torch.randperm(1 << bits)[:1024].float().expand(ROWS, 1024)
        vp, gp = SH.count_pad(v, gid, SH.count_launch_rows(ROWS))
        assert vp.shape == (32, 2048)
        _no_oob_skip(_compile(KC.KERNELS[bits], [vp, gp], tmp_path, monkeypatch), "count")
    finally:
        SH.configure(4)
