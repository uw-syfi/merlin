"""CPU & faithful LNC2 NKI-ISA verifier tests for:
  - Target 1: HC v3_st (`hc_nki.py` contiguous `[P, HC, 128, JC*RP]` & `[P, 320, 4*HH]` weights, explicit
    `dge_mode=none`, ping-pong `sig`/`pst`; hc_mix "nki_fused_v3") against main's kernels (`hc_main_nki.py`, "v2"
    layout; hc_mix "nki_fused").
  - Target 2: GDN Decode (`gdn_layer_nki.py` `d2h2`, `d2h3a`, `d2h3` 6x32KB contiguous 2D `hkv` + 3-engine ping-pong
    commit + separated conv + early PB0 evacuation, `d2p` `pkhv` 1x196KB 2D, DMA floors, ablations).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import config as cfg_mod
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    gdn as G,
    gdn_layer as GL,
    hyperconnection as HC_ops,
)
from merlin.serving.qwen3_8_flash_next.service import pd_geometry

BF16 = torch.bfloat16
F32 = torch.float32


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _synth_hc_weights(H: int = 2560, final: bool = False, seed: int = 1234) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = HC_ops.HC * H
    w = {
        "norm": torch.randn(D, generator=g) * 0.1,
        "down": torch.randn(HC_ops.RANK, D, generator=g) * 0.02,
        "up": torch.randn(D, HC_ops.RANK, generator=g) * 0.02,
        "inject": None if final else torch.randn(HC_ops.HC, D, generator=g) * 0.02,
    }
    return HC_ops.shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})


def _synth_gdn_rank_weights(H: int = 2560, hk: int = 4, hv: int = 12, seed: int = 4646) -> tuple[dict, G.GDNDims]:
    """One TP4 rank's `shard_gdn_weights` dict (HK=4, HV=12 -> Kp=2, Hp=6 per NC on LNC2)."""
    g = torch.Generator().manual_seed(seed)
    d = 128
    C = (2 * hk + hv) * d

    def rn(*s, sc):
        return (torch.randn(*s, generator=g) * sc).bfloat16()

    w = {
        "qkv": rn(C, H, sc=H ** -0.5),
        "z": rn(hv * d, H, sc=H ** -0.5),
        "b": rn(hv, H, sc=H ** -0.5),
        "a": rn(hv, H, sc=H ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(H, hv * d, sc=(hv * d) ** -0.5),
    }
    dims = G.GDNDims(hidden=H, hk=hk, hv=hv, dk=d, dv=d)
    return w, dims


# ============================================================================================= TARGET 1: HC V2 / V3
def test_hc_nki_ast_and_sdk233_invariants():
    """Verify hc_nki.py obeys SDK 2.33 invariants: explicit dge_mode on static transfers, B03 distinct entries,
    B07 zero oob_mode.skip, exact R=320 trim, DMA-first weight loading, and V3 unpadded contiguous HBM savings."""
    src_path = Path(__file__).resolve().parents[1] / "ops" / "hc_nki.py"
    src = src_path.read_text()
    tree = ast.parse(src)
    fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in ("hc_mix_kernel", "hc_combine_mix_kernel", "hc_mix_kernel_fp8", "hc_combine_mix_kernel_fp8",
                 "make_hc_kernel"):
        assert name in fns, f"Missing B03 HC entry {name}"
    assert "oob_mode.skip" not in src
    assert "dge_mode=nisa.dge_mode.none" in src
    assert "krs = [min(PMAX, R - kc * PMAX)" in src
    assert "nisa.memset(dst=lora" not in src
    assert src.index("_load_wd_w1(") < src.index("op=nl.square")

    # V3 contiguous layout saves 64 padded rows of up even in HBM (-1.31 MB/module = -127 MB/rank!)
    w = _synth_hc_weights(H=2560, final=False, seed=7)
    w_v2 = HC_ops.prep_nki(w, nprog=2, layout="v2")
    w_v3 = HC_ops.prep_nki(w, nprog=2, layout="v3")
    assert w_v3["nki_wd"].shape == (2, 4, 128, 10 * 324)
    assert w_v3["nki_up"].shape == (2, 320, 4 * 1280)
    saved_bytes = (w_v2["nki_up"].numel() - w_v3["nki_up"].numel()) * 2
    assert saved_bytes == 2 * 64 * 4 * 1280 * 2  # 1,310,720 B per module






# ============================================================================================= TARGET 2: GDN d2h2/d2h3/d2p






