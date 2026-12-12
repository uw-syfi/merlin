"""The real FP8 checkpoint through the engine's BF16 loaders, for numerics checks on real weights (bench_prefill_2chip
--model real; layers 0-7 fit 8 ranks in BF16, the whole model does not).

`patch()` replaces `engine.weights.SlicedCheckpoint` with `FP8SliceCheckpoint`: the routed experts are stacked in
the engine's layout ([E, 2I, H] gate rows first, [E, H, I]) from the checkpoint's per-expert F8_E4M3 tensors,
dequantised with their 128 x 128 block scales (w * weight_scale_inv, rounded once to BF16); every other tensor is
BF16 in the checkpoint already. The PLE n-gram table (F8 shards) keeps the probe's synthetic device slice
(synth._table_slice): the n-gram contribution is a deterministic stand-in, the same in every compared program.
"""

from __future__ import annotations

from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.reference.weights import Checkpoint

MODEL_DIR = "/scratch/models/Qwen3.8-Flash-Next-FP8"  # the job's qwen-model mount
BLOCK = 128
EXPERTS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")


class FP8SliceCheckpoint(Checkpoint):
    """Checkpoint with the engine's stacked BF16 expert tensors (only `expert_rows`, in that order)."""

    expert_rows: list[int] | None = None

    def has(self, name: str) -> bool:
        return name.endswith(EXPERTS) or super().has(name)

    def _dequant(self, name: str) -> torch.Tensor:
        w = super().get(name).float()
        s = super().get(name + "_scale_inv").float()
        s = s.repeat_interleave(BLOCK, 0)[:w.shape[0]].repeat_interleave(BLOCK, 1)[:, :w.shape[1]]
        return (w * s).to(torch.bfloat16)

    def get(self, name: str, dtype=None) -> torch.Tensor:
        if name.endswith(EXPERTS):
            pre = name.rsplit(".", 1)[0]  # {layer}.mlp.experts
            rows = self.expert_rows if self.expert_rows is not None else range(self.n_experts(pre))
            if name.endswith("gate_up_proj"):
                t = torch.stack([torch.cat([self._dequant(f"{pre}.{e}.gate_proj.weight"),
                                            self._dequant(f"{pre}.{e}.up_proj.weight")]) for e in rows])
            else:
                t = torch.stack([self._dequant(f"{pre}.{e}.down_proj.weight") for e in rows])
        else:
            t = super().get(name)
        return t.to(dtype) if dtype is not None and t.is_floating_point() else t

    def n_experts(self, pre: str) -> int:
        return sum(1 for n in self.weight_map if n.startswith(pre + ".") and n.endswith(".down_proj.weight"))

    def memmap_bf16(self, name: str):
        """PLE n-gram shards are F8: only their shapes are read (the device slice is synthetic, see module doc)."""
        if ".ple_embedding.ngram_embedding.shard_" not in name:
            return super().memmap_bf16(name)
        shape = tuple(self._header(self.weight_map[name])[1][name]["shape"])

        class _Shape:
            pass

        s = _Shape()
        s.shape = shape
        return s


def patch() -> None:
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import synth
    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as P

    W.SlicedCheckpoint = FP8SliceCheckpoint
    P.load_table_slice = synth._table_slice


def text_prompt(n: int, model_dir: str = MODEL_DIR) -> list[int]:
    """n token ids of natural text (the checkpoint's README + LICENSE, repeated as needed), the model's tokenizer."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    text = "\n\n".join((Path(model_dir) / f).read_text() for f in ("README.md", "LICENSE"))
    ids = tok.encode(text).ids
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]
