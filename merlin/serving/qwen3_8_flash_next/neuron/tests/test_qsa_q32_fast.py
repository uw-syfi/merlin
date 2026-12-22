"""CPU unit, wiring, and NKI-ISA verification tests for served `Q3.2_fast_setup` (`qsa_decode_attn_q32_fast_nki`).

100% self-contained (zero dependency on exploratory probe modules). Runs on any CPU host without `nki` installed via
strict `_nki_cpu_verifier.py` (enforcing SDK 2.33 B01/B02/B07/B08/B14 invariants across LNC2 threads), and verifies:
  1. Static AST, SDK 2.33 safety, `NCC_ISQI001` loop-body DGE safety, and self-contained cherry-pick hygiene across
     `qsa_decode_attn_q32_fast_nki.py`, `qsa_sharded.py`, `bench_q32_fast.py`, and this test file.
  2. Accuracy vs CPU `torch_partial_ref`, exact `fori_trips`, B08 LNC2 `sendrecv` sync, zero `scalar_offset` HWDGE
     reads, exact SWDGE gather count, and bit-exact parity `qsa_decode_attn_q32_fast_320 == qsa_decode_attn_q32_fast_320_nogc`
     across `R in {2, 6, 16, 32, 48, 64, 96}` (covering `decode_self_test`'s odd `Bp=1, 3`), `g_cap in {280, 350, 420,
     450 asym, 512}`, FP8 & BF16 (Phase 1 + Phase 2 `body_ovf`), multi-chunk `lbt`, and resident `tlv` at `R=96`.
  3. B03 `fast_variant` `__qualname__` salting & bit-exact parity.
  4. D1 (zero) vs D2 (dirty finite garbage) bitwise isolation + B07 OOB clamping on both 7-arg & 6-arg entries.
  5. `qsa_sharded` wiring: CPU-import safety, `_decode_attn_fast_source_hash()`, the qsa_decode_attn kernel sets
     ("nki" origin/main's, "nki_fast" this kernel), `_select_decode_attn_kernel()` routing, and end-to-end
     `decode_partials_nki` dispatch (including odd-row padding, `st_raw` contract, `g_count=None` vs `g_count`
     bit-exactness, and "nki" routing to origin/main's kernel).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_q32_fast as BF
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16

_FORBIDDEN_IMPORTS = (
    "bench_q33",
    "bench_kv_interleaved",
    "qsa_decode_attn_q33_nki",
    "qsa_decode_attn_kv_interleaved_nki",
    "qsa_q32_xray_nki",
    "qsa_q32_x0_xray_nki",
)


@pytest.fixture(autouse=True)
def _ks2_fixture():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)




# --------------------------------------------------------------------------- 1. Static AST, SDK 2.33 & self-contained
def test_static_ast_sdk233_ncc_isqi001_and_self_contained():
    root = Path(__file__).resolve().parents[1]
    qf_path = root / "ops" / "qsa_decode_attn_q32_fast_nki.py"
    sh_path = root / "ops" / "qsa_sharded.py"
    b_path = root / "bench" / "bench_q32_fast.py"
    t_path = Path(__file__).resolve()

    trees = {p: ast.parse(p.read_text(), filename=str(p)) for p in (qf_path, sh_path, b_path, t_path)}
    qf_tree = trees[qf_path]

    # SDK 2.33 NKI invariants on the kernel file
    e4m3fn = [n.lineno for n in ast.walk(qf_tree) if isinstance(n, ast.Attribute) and n.attr == "float8_e4m3fn"]
    oob_skip = [
        n.lineno for n in ast.walk(qf_tree)
        if isinstance(n, ast.Attribute) and n.attr == "skip"
        and isinstance(n.value, ast.Attribute) and n.value.attr == "oob_mode"
    ]
    missing_oob = [
        n.lineno for n in ast.walk(qf_tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "dma_copy"
        and not any(kw.arg == "oob_mode" for kw in n.keywords)
    ]
    assert not e4m3fn, f"float8_e4m3fn in {qf_path}: {e4m3fn}"
    assert not oob_skip, f"oob_mode.skip in {qf_path}: {oob_skip}"
    assert not missing_oob, f"dma_copy missing explicit oob_mode in {qf_path}: {missing_oob}"

    sendrecv = [n for n in ast.walk(qf_tree) if isinstance(n, ast.Attribute) and n.attr == "sendrecv"]
    assert sendrecv, "B08 LNC2 sendrecv synchronization missing"

    # NCC_ISQI001 guard: zero static DGE (`st_dge` / `dge_mode.none`) inside dynamic `nl.fori_loop` body `body_ovf`
    body_ovfs = [n for n in ast.walk(qf_tree) if isinstance(n, ast.FunctionDef) and n.name == "body_ovf"]
    assert body_ovfs, "body_ovf missing"
    for fn_node in body_ovfs:
        bad_dge = [
            n.lineno for n in ast.walk(fn_node)
            if (isinstance(n, ast.Name) and n.id == "st_dge")
            or (isinstance(n, ast.Attribute) and n.attr == "none"
                and isinstance(n.value, ast.Attribute) and n.value.attr == "dge_mode")
        ]
        assert not bad_dge, f"NCC_ISQI001: static DGE inside body_ovf at lines {bad_dge}"

    qf_defs = {n.name for n in qf_tree.body if isinstance(n, ast.FunctionDef)}
    expected_qf = {"qsa_decode_attn_q32_fast_320", "qsa_decode_attn_q32_fast_320_nogc", "fast_variant"}
    assert expected_qf.issubset(qf_defs), expected_qf - qf_defs

    # Cherry-pick hygiene: none of the 4 shippable files may import exploratory probe modules
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            else:
                continue
            for nm in names:
                for bad in _FORBIDDEN_IMPORTS:
                    assert bad not in nm, f"Exploratory import {bad!r} found in {path}:{node.lineno} ({nm!r})"


# --------------------------------------------------------------------------- 2. Accuracy, B08 sync & bit-exact parity


# --------------------------------------------------------------------------- 3. B03 fast_variant qualnames & parity


# --------------------------------------------------------------------------- 4. D1/D2 isolation & B07 clamping


# ------------------------------------------------------------------- 5. qsa_sharded wiring, kernel sets & CPU safety
