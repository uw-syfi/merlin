"""Lazy safetensors access for the Qwen3.8-Flash-Next checkpoint.

Only tensors that are asked for are read. The 102 GB PLE n-gram table is never
materialised: rows are gathered straight from ``np.memmap`` views of the
checkpoint shards.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

TEXT_PREFIX = "model.language_model."


class Checkpoint:
    """Name -> tensor access over the sharded safetensors checkpoint."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        with open(self.model_dir / "model.safetensors.index.json") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._handles: dict[str, object] = {}
        self._headers: dict[str, tuple[int, dict]] = {}

    # ------------------------------------------------------------------ basic
    def has(self, name: str) -> bool:
        return name in self.weight_map

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.weight_map if n.startswith(prefix))

    def _handle(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(str(self.model_dir / filename), framework="pt")
            self._handles[filename] = h
        return h

    def get(self, name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        if name not in self.weight_map:
            raise KeyError(f"tensor {name!r} not in checkpoint")
        t = self._handle(self.weight_map[name]).get_tensor(name)
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        return t

    def shape(self, name: str) -> list[int]:
        return list(self._handle(self.weight_map[name]).get_slice(name).get_shape())

    # ----------------------------------------------------------- raw memmaps
    def _header(self, filename: str) -> tuple[int, dict]:
        hdr = self._headers.get(filename)
        if hdr is None:
            with open(self.model_dir / filename, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                meta = json.loads(f.read(n))
            hdr = (8 + n, meta)
            self._headers[filename] = hdr
        return hdr

    def memmap_bf16(self, name: str) -> np.memmap:
        """Read-only uint16 memmap of a BF16 tensor (no copy)."""
        filename = self.weight_map[name]
        base, meta = self._header(filename)
        info = meta[name]
        if info["dtype"] != "BF16":
            raise TypeError(f"{name} is {info['dtype']}, expected BF16")
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        mm = np.memmap(
            self.model_dir / filename, dtype=np.uint16, mode="r", offset=base + start, shape=shape
        )
        assert mm.nbytes == end - start
        return mm


def bf16_from_uint16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16)


class ShardedRowTable:
    """Row gather over a table split into ``shard_{i}.weight`` checkpoint tensors.

    Fork: nvidia/ngram_embedding.py:893-916 -- shard ``i`` holds rows
    ``[i * shard_size, i * shard_size + rows_i)`` with
    ``shard_size = ceil(padded_rows / split_ngram_parts)``.
    """

    def __init__(self, ckpt: Checkpoint, prefix: str, num_shards: int):
        self.shards = [ckpt.memmap_bf16(f"{prefix}.shard_{i}.weight") for i in range(num_shards)]
        self.shard_size = self.shards[0].shape[0]
        self.dim = self.shards[0].shape[1]
        self.num_rows = sum(s.shape[0] for s in self.shards)
        for s in self.shards[:-1]:
            assert s.shape[0] == self.shard_size

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: int64 [...] -> bf16 [..., dim]."""
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        if flat.size and (flat.min() < 0 or flat.max() >= self.num_rows):
            raise IndexError("PLE row id out of range")
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        shard = flat // self.shard_size
        row = flat % self.shard_size
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            out[sel] = self.shards[int(s)][row[sel]]
        return bf16_from_uint16(out).reshape(*ids.shape, self.dim)
