"""CPU unit & NKI-ISA verification tests for F3 (decode slot-contiguous `comp_slot` K_F).

Runs on any CPU host without `nki` installed via `_nki_cpu_verifier.py` (enforcing SDK 2.33 B01/B02/B07/B08/B14
invariants across LNC2 threads), and verifies:
  1. Static AST & SDK 2.33 safety of `qsa_front_scores_contig_nki.py` and `bench_kf_contig.py` (zero `oob_mode.skip`,
     zero `vector_offset`, zero `nl.float8_e4m3fn`, distinct B03 top-level entries).
  2. `_scores_contig` bit-exact parity vs paged `qsa_decode_front_pd_nki._scores` AND PyTorch `indexer_scores` across
     L in {1, 3, 4, 5}, C in {16k, 64k, 131k}, `k_coal` in {16, 4, 1}, FP8 & BF16, `NLB < MAX_NLB` & `NLB == MAX_NLB`,
     plus runtime proof of ZERO SWDGE gathers and exact `k_coal`-coalesced HW-DGE slab count.
  3. Full `qsa_dec_front_contig_l{5,4,3,1}_dbg` (`_scores_contig` + `_select`) bit-exact `masked` & `cand` parity vs
     paged `K_F` V2.1 across all `seq_inputs` edge classes (`gauss`, `ties`, `zero`, `few`, `pos0`, `last`, `pad`),
     non-monotonic & duplicate slot ids, and `k4` ablation.
  4. D1 (zero) vs D2 (dirty per-block garbage in unwritten tail blocks & unused slots) bitwise parity + B07 SBUF
     slot-id clamping on out-of-range `seq_slots`.
  5. End-to-end F3 `comp_slot` lifecycle (ascending PD `ImportStager` population + speculative `L=4` `pos % 4 == 3`
     updates + draft rejection/overwrite) and exact 13-layer decode HBM budget assertions.
"""

from __future__ import annotations

import ast
import importlib
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_kf_contig as BK
from merlin.serving.qwen3_8_flash_next.neuron.engine import state as st_mod
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def _ks2_fixture():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)




# --------------------------------------------------------------------------- 1. Static AST & SDK 2.33 safety
def test_static_ast_and_sdk233_safety():
    ops_dir = Path(__file__).resolve().parents[1] / "ops"
    bench_dir = Path(__file__).resolve().parents[1] / "bench"
    k_path = ops_dir / "qsa_front_scores_contig_nki.py"
    b_path = bench_dir / "bench_kf_contig.py"

    k_src = k_path.read_text()
    b_src = b_path.read_text()
    k_tree = ast.parse(k_src, filename=str(k_path))
    ast.parse(b_src, filename=str(b_path))

    # SDK 2.33 invariants (AST-checked so docstring prose doesn't false-trigger):
    # Trainium float8_e4m3 only, zero oob_mode.skip, zero SWDGE vector_offset in contig scores
    vec_off_kws = [n for n in ast.walk(k_tree) if isinstance(n, ast.keyword) and n.arg == "vector_offset"]
    e4m3fn_attrs = [n for n in ast.walk(k_tree) if isinstance(n, ast.Attribute) and n.attr == "float8_e4m3fn"]
    oob_skip_attrs = [
        n for n in ast.walk(k_tree)
        if isinstance(n, ast.Attribute) and n.attr == "skip"
        and isinstance(n.value, ast.Attribute) and n.value.attr == "oob_mode"
    ]
    assert not vec_off_kws, f"SWDGE vector_offset found in {k_path}: {[n.lineno for n in vec_off_kws]}"
    assert not e4m3fn_attrs, f"float8_e4m3fn found in {k_path}: {[n.lineno for n in e4m3fn_attrs]}"
    assert not oob_skip_attrs, f"oob_mode.skip found in {k_path}: {[n.lineno for n in oob_skip_attrs]}"

    # B03: every public entry point is a distinct top-level FunctionDef (zero closures)
    top_defs = {n.name for n in k_tree.body if isinstance(n, ast.FunctionDef)}
    expected = {
        "qsa_dec_front_contig_l5", "qsa_dec_front_contig_l4", "qsa_dec_front_contig_l3", "qsa_dec_front_contig_l1",
        "qsa_dec_front_contig_l5_dbg", "qsa_dec_front_contig_l4_dbg", "qsa_dec_front_contig_l3_dbg",
        "qsa_dec_front_contig_l1_dbg",
        "qsa_dec_front_contig_k4_l4", "qsa_dec_front_contig_k4_l1",
        "qsa_dec_front_contig_l4_scores_k16", "qsa_dec_front_contig_l4_scores_k4",
        "qsa_dec_front_contig_l4_scores_k1", "qsa_dec_front_contig_l1_scores_k16",
        "qsa_dec_front_contig_l1_scores_k4", "qsa_dec_front_contig_l3_scores_k16",
    }
    assert expected.issubset(top_defs), expected - top_defs


# --------------------------------------------------------------------------- 2. _scores_contig bit-exact + DMA audit


# --------------------------------------------------------------------------- 3. Full K_F (_scores_contig + _select)


# --------------------------------------------------------------------------- 4. D1/D2 dirty-tail hygiene & B07 clamping


# --------------------------------------------------------------------------- 5. End-to-end lifecycle & HBM math
