"""The synthetic stand-in checkpoint of device dry runs (engine/synth_checkpoint.py): its language-model layout equals
the real FP8 checkpoint's (skipped without it), and the engine's loaders read it (sparse files, no device).

  pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_synth_checkpoint.py
"""

from __future__ import annotations

import gc
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_fp8_checkpoint import writable_checkpoint_maps
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

FP8_DIR = Path("/scratch/models/Qwen3.8-Flash-Next-FP8")
needs_ckpt = pytest.mark.skipif(not (FP8_DIR / "config.json").exists(), reason="needs the FP8 checkpoint")


@needs_ckpt
def test_layout_is_the_checkpoints_language_model():
    real = {}
    for fn in sorted({f for f in json.loads((FP8_DIR / "model.safetensors.index.json").read_text())
                      ["weight_map"].values()}):
        with open(FP8_DIR / fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            for k, v in json.loads(f.read(n)).items():
                if k != "__metadata__" and not k.startswith(("mtp.", "model.visual.")):
                    real[k] = (v["dtype"], tuple(v["shape"]))
    synth = {name: (dt, tuple(shape)) for ts in S.layout().values() for name, dt, shape in ts}
    assert synth == real
    cfg = json.loads((FP8_DIR / "config.json").read_text())
    assert S.TEXT_CONFIG == cfg["text_config"]
    assert all(cfg["quantization_config"][k] == v for k, v in S.QUANT_CONFIG.items())


def test_written_checkpoint_loads(tmp_path):
    d = S.write(tmp_path / "ckpt")
    assert W.checkpoint_format(d) == "fp8"
    cfg = TextConfig.from_model_dir(d)
    assert cfg.num_hidden_layers == 48 and cfg.ple_layer_ids == (1,)
    used = sum(f.stat().st_blocks * 512 for f in d.glob("*.safetensors"))
    assert used < 64 << 20  # sparse: the 180 GB of tensor data are holes
    ck = W.Fp8Checkpoint(str(d))
    ck.expert_rows = [5, 6]
    gu = ck.get(f"{S.P}layers.3.mlp.experts.gate_up_proj")
    assert tuple(gu.w.shape) == (2, 1280, 2560) and gu.w.dtype == torch.uint8 and not gu.w.any()
    t = HostNgramTable(d, cfg, 1)
    assert t.num_rows == 128 * S.NGRAM_SHARD_ROWS and t.dim == 160
    del ck, gu
    gc.collect()
    assert writable_checkpoint_maps(d) == []  # no view of a safetensors handle outlives the load
    toks = np.array([[11, 12, 13, 14]], dtype=np.int64)
    ids = t.ids(toks, np.array([[cfg.eos_token_id] * 2], dtype=np.int64))
    assert ids.shape == (1, 4, 16) and (ids >= 0).all() and (ids < t.num_rows).all()
    e = t.embed(toks, np.array([[cfg.eos_token_id] * 2], dtype=np.int64))
    assert tuple(e.shape) == (4, 2560) and e.dtype == torch.bfloat16 and not e.any()
