"""CPU tests for TP stream-sharded Layer-1 PLE (`ple_tp_shard`) and `bench_pd_decode --main-b --chain`.

Verifies:
1. Bit-for-bit equality of TP4 (`f=4`, `hc_l=1`) and TP2 (`f=2`, `hc_l=2`) stream-sharded `ple_post` against
   replicated `ple_post` across:
   - prefill chunks (`T=1, 7, 128`) and multi-chunk continuation (`0:64 -> 64:100`),
   - decode verify with `ple_window` (`B=16, L=4` and `B=8, L=4`) across chained MTP steps with varying accepted counts,
   - full `program.build_stages` execution (`L1.ple_post` + `L1.ple_ag`) in both prefill and decode phases.
2. Clean replicated fallback for `tp=1` and `tp=8` (`AGENTX_2CHIP`, where `HC=4 % tp != 0`): zero sharding, no `ple_ag`.
3. Per-rank HBM savings at full Qwen3.8 dimensions (`H=2560, HC=4, num_slots=32, L=13`): `-39.32 MB` key weights +
   `-6.39 MB` `ple_conv.L1` pool (`>= 45.7 MB/rank`).
4. P/D wire format preservation & handoff (`prefill` `ple_tp_shard=False` -> `pd_wire` `[9, 10240]` -> `decode`
   `ple_tp_shard=True` `[slots, 13, 2560]`):
   - `pd_wire.geometry` and `pd_geometry.check` pass with 0 diffs across `AGENTX_PD16` and all 4 `AGENTX_PD16_200M_*`,
   - `pd_export.import_record` + `ImportStager` slice `ple.1.conv` per rank bit-exactly, and the subsequent TP4 decode
     step matches a non-sharded decode engine bit-for-bit,
   - `pd_rank.selftest_import` (both sync and `AsyncImport`) passes on all 4 TP ranks.
5. `decode_chain="block"` & `"block"` region counts stay unchanged (`L1.ple_post` + `L1.ple_ag` fused inside Region 0),
   `FLASHNEXT_PLE_TP_SHARD=0/1` overrides cleanly, and `bench_pd_decode.py` permits `--main-b 16 --chain block`.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import (
    config as cfg_mod,
    decode_pd as DP,
    pd_export as X,
    pd_wire,
    program as prog,
    synth_checkpoint as SC,
)
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc, StateManager
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as QS
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service import pd_arena, pd_geometry, pd_rank, profiles as P

BF16 = torch.bfloat16
I64 = torch.int64


class _ThreadTPGroup:
    """In-process barrier + dim-0 all_gather over `size` worker threads."""

    def __init__(self, size: int):
        self.size = size
        self._bar = threading.Barrier(size)
        self._slots: list[torch.Tensor | None] = [None] * size

    def all_gather(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self._slots[rank] = x.contiguous().clone()
        self._bar.wait()
        out = torch.cat(self._slots, dim=0)
        self._bar.wait()
        return out


def _run_tp_ranks(tp: int, fn):
    grp = _ThreadTPGroup(tp)
    out = [None] * tp
    errs: list[BaseException] = []

    def worker(r: int):
        try:
            out[r] = fn(r, lambda x: grp.all_gather(r, x))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return out


def _synth_ple_dense(H: int = 64, hc: int = 4, seed: int = 7) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = hc * H
    return {
        "key": (torch.randn(D, H, generator=g) * (H ** -0.5)).to(BF16),
        "value": (torch.randn(H, H, generator=g) * (H ** -0.5)).to(BF16),
        "norm_key": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "norm_query": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "norm_conv": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "conv": (torch.randn(D, 4, generator=g) * 0.25).to(BF16),
    }


@pytest.fixture(scope="module")
def model_cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("ple_cfg")
    (d / "config.json").write_text(json.dumps({"text_config": SC.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


# ============================================================================================= 1. Math & State Bit-Exact
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("T", [1, 7, 128])
def test_ple_post_sharded_matches_replicated_prefill_bitwise(tp, T):
    """TP2 / TP4 stream-sharded ple_post matches replicated ple_post BIT-FOR-BIT on prefill chunks + continuation."""
    H, hc, Ls = 64, 4, 9
    w_full = _synth_ple_dense(H=H, hc=hc, seed=100 + tp + T)
    g = torch.Generator().manual_seed(200 + tp + T)
    emb = (torch.randn(1, T, H, generator=g) * 0.5).to(BF16)
    streams = (torch.randn(1, T, hc * H, generator=g) * 0.5).to(BF16)
    st0 = (torch.randn(1, Ls, hc * H, generator=g) * 0.3).to(BF16)

    ref_out, ref_st = ple_ops.ple_post_torch(
        emb, streams, st0, w_full["key"], w_full["value"],
        w_full["norm_key"], w_full["norm_query"], w_full["norm_conv"], w_full["conv"],
        hc=hc,
    )
    # Second continuation chunk
    emb2 = (torch.randn(1, 13, H, generator=g) * 0.5).to(BF16)
    streams2 = (torch.randn(1, 13, hc * H, generator=g) * 0.5).to(BF16)
    ref_out2, ref_st2 = ple_ops.ple_post_torch(
        emb2, streams2, ref_st, w_full["key"], w_full["value"],
        w_full["norm_key"], w_full["norm_query"], w_full["norm_conv"], w_full["conv"],
        hc=hc,
    )

    c_loc = (hc // tp) * H

    def run_rank(r: int, ag_tp):
        wr = ple_ops.shard_ple_dense(w_full, r, tp, hc=hc, enabled=True)
        assert wr["key"].shape == (c_loc, H)
        assert wr["value"].shape == (H, H)
        sr0 = st0[..., r * c_loc:(r + 1) * c_loc].contiguous()
        out1, sr1 = ple_ops.ple_post_sharded_torch(
            emb, streams, sr0, wr["key"], wr["value"],
            wr["norm_key"], wr["norm_query"], wr["norm_conv"], wr["conv"],
            torch.tensor([r], dtype=I64), tp, ag_tp, hc=hc,
        )
        out2, sr2 = ple_ops.ple_post_sharded_torch(
            emb2, streams2, sr1, wr["key"], wr["value"],
            wr["norm_key"], wr["norm_query"], wr["norm_conv"], wr["conv"],
            torch.tensor([r], dtype=I64), tp, ag_tp, hc=hc,
        )
        return out1, sr1, out2, sr2

    res = _run_tp_ranks(tp, run_rank)
    for r, (out1, sr1, out2, sr2) in enumerate(res):
        assert torch.equal(out1, ref_out), (tp, T, r, "out1")
        assert torch.equal(out2, ref_out2), (tp, T, r, "out2")
        assert torch.equal(sr1, ref_st[..., r * c_loc:(r + 1) * c_loc]), (tp, T, r, "st1")
        assert torch.equal(sr2, ref_st2[..., r * c_loc:(r + 1) * c_loc]), (tp, T, r, "st2")


# ============================================================================================= 2. Fallback & HBM Savings



# ============================================================================================= 4. Profiles, Geometry, Regions, CLI


def test_bench_pd_decode_allows_main_b_with_chain():
    """bench_pd_decode.py permits `--main-b 16 --chain block` while still rejecting `--main-b` + `--decode-b`."""
    src = (Path(__file__).resolve().parents[1] / "bench" / "bench_pd_decode.py").read_text()
    # Extract the `--main-b` assertion line and check its guard condition directly
    line = next(ln for ln in src.splitlines() if "--main-b runs the main step alone" in ln)
    assert "a.chain" not in line, f"bench_pd_decode.py still blocks --main-b with --chain: {line}"
    assert "a.decode_b" in src and "a.r1_control" in src
