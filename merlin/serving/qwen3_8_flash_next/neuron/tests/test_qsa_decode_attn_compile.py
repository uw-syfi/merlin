"""neuronx-cc (task image): the sharded QSA decode attention kernel (`qsa_decode_attn`) as AGENTX_2CHIP launches it
(kv_shards 4, C 262k: 2,048 local blocks per row; the engine's 11,777-block pool; 16 rows) compiles to a trn2 LNC2
NEFF with each block lookup (plan 56: `LOOKUPS`; None = the served `LOOKUP`), and no lowered DMA relies on
out-of-bounds skipping (`oob_is_err=false` in the MLIR). Each compile runs in its own fresh temp directory.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_decode_attn_compile.py
"""

from __future__ import annotations

import shutil

import pytest
import torch

nki = pytest.importorskip("nki")
pytestmark = pytest.mark.skipif(shutil.which("neuronx-cc") is None, reason="needs neuronx-cc (task image)")

NB = 11777  # AGENTX_2CHIP num_blocks
C = 262144
ROWS = 16


def _np(args):
    import ml_dtypes

    out = []
    for t in args:
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bfloat16:
                out.append(t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16))
            else:
                out.append(t.contiguous().numpy())
        else:
            out.append(t)
    return out


@pytest.mark.parametrize("lookup", [None, "gather", "sep", "chunk", "dma"])
def test_attn_kernel_compiles(lookup, tmp_path, monkeypatch):
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK

    g = torch.Generator().manual_seed(1)
    NLB = C // SH.TOK_PER_SB
    cache = {k: torch.zeros(NB, 32, 1, 256, dtype=torch.bfloat16) for k in ("k", "v")}
    lbt = torch.randint(2, NB, (ROWS, NLB), generator=g, dtype=torch.int32)
    groups = torch.randint(0, NLB * SH.GPB, (ROWS, 1, SH.K_SEL + 1), generator=g, dtype=torch.int32)
    valid = torch.rand(ROWS, 1, (SH.K_SEL + 1) * 4, generator=g) > 0.5
    q12 = torch.randn(ROWS, 12, 256, generator=g).to(torch.bfloat16)
    args = SH.decode_attn_args(q12, cache, lbt, groups, valid)
    fn = DK.qsa_decode_attn if lookup is None else DK.attn_variant(lookup)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[SH.DECODE_PROGRAMS](*_np(args))
    assert (tmp_path / "nc00/sg00/instruction_stats.txt").is_file()
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0, lookup
