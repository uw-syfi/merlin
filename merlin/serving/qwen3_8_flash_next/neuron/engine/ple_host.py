"""Host-resident PLE n-gram table of the FP8 checkpoint (EngineConfig.ple_table = "host").

The table is 320,001,536 rows x 160 E4M3 bytes (51.2 GB in 128 checkpoint shards of 2,500,012 rows) with one BF16
per-tensor `weight_scale`; a token reads 16 rows (8 bigram + 8 trigram heads): 2,560 bytes, no matmul. It stays in
the checkpoint files: every shard is a read-only np.memmap of its safetensors byte range, so every process on the
host (8 ranks per replica, up to 8 replicas) reads the same page-cache pages and holds no private copy.

Once per step the engine hashes its group's tokens to row ids on the host (`ngram_ids`, the reference hash of
reference/ops/ple.py in int64 numpy; the EOS rule as in ops/ple.py: predecessor s of token t becomes EOS iff an EOS
occurs in tok[t-s .. t-1]), gathers the rows and decodes them to BF16 (e4m3fn byte value x scale, the fp32 product
rounded once: the reference's dequantized table row in the model dtype), and feeds the [N, 2560] embedding to the
step as the region input `ple_emb`. The device runs only the dense rest of the block (ops/ple.py `ple_post`).
`prefetch` reads the table into the shared page cache in the background at startup (a cold table costs one random
disk read per row: seconds per long prompt).
"""

from __future__ import annotations

import json
import mmap
import struct
import threading
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX


def _header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def ngram_ids(tokens: np.ndarray, ctx: np.ndarray, multipliers: np.ndarray, sizes: np.ndarray, offsets: np.ndarray,
              eos: int, ngram_size: int = 3, heads_per_ngram: int = 8) -> np.ndarray:
    """tokens [B, T], ctx [B, ngram_size-1] (the tokens before each row's chunk, EOS-padded at the sequence start)
    -> table row ids int64 [B, T, (ngram_size-1) * heads_per_ngram], bigram heads first. For order n, head h:
    (XOR_{i<n} tok[t-i] * m[i]) mod size[h] + offset[h] (tok < 2^18, m < 2^45: no int64 overflow)."""
    k = ngram_size - 1
    tok = np.concatenate([np.asarray(ctx, np.int64), np.asarray(tokens, np.int64)], axis=1)
    T = tok.shape[1] - k
    shifted = [tok[:, k:]]
    clean = np.ones(shifted[0].shape, dtype=bool)
    for s in range(1, ngram_size):
        prev = tok[:, k - s: k - s + T]
        clean &= prev != eos
        shifted.append(np.where(clean, prev, eos))
    blocks = []
    for n in range(2, ngram_size + 1):
        mixed = shifted[0] * multipliers[0]
        for i in range(1, n):
            mixed = np.bitwise_xor(mixed, shifted[i] * multipliers[i])
        sl = slice((n - 2) * heads_per_ngram, (n - 1) * heads_per_ngram)
        blocks.append(np.mod(mixed[..., None], sizes[sl]) + offsets[sl])
    return np.concatenate(blocks, axis=-1)


class HostNgramTable:
    """Read-only memmaps of the n-gram table shards of PLE layer `layer` and the per-step row gather."""

    def __init__(self, model_dir, cfg, layer: int):
        model_dir = Path(model_dir)
        with open(model_dir / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        p = f"{TEXT_PREFIX}layers.{layer}.ple.ple_embedding"
        self.cfg = cfg
        headers: dict = {}
        self.shards = []
        for i in range(cfg.split_ngram_parts):
            name = f"{p}.ngram_embedding.shard_{i}.weight"
            fn = wm[name]
            if fn not in headers:
                headers[fn] = _header(model_dir / fn)
            base, meta = headers[fn]
            info = meta[name]
            if info["dtype"] != "F8_E4M3":
                raise TypeError(f"{name} is {info['dtype']}: the host table serves the FP8 checkpoint's E4M3 table")
            a, b = info["data_offsets"]
            rows, dim = info["shape"]
            assert b - a == rows * dim, name
            self.shards.append(np.memmap(model_dir / fn, dtype=np.uint8, mode="r", offset=base + a, shape=(rows, dim)))
        self.shard_rows = self.shards[0].shape[0]
        self.dim = self.shards[0].shape[1]
        assert all(s.shape[0] == self.shard_rows for s in self.shards[:-1])
        self.num_rows = sum(s.shape[0] for s in self.shards)

        def small(n):
            # a copy: get_tensor's storage is a private writable mapping of the whole shard, which a view (e.g.
            # .long().numpy() of an I64 tensor, a no-op) would keep alive for the table's life
            with safe_open(str(model_dir / wm[n]), framework="pt") as f:
                return f.get_tensor(n).clone()

        self.scale = float(small(f"{p}.ngram_embedding.weight_scale").float().reshape(-1)[0])
        self.lut = fp8_ops.decode_lut(self.scale)  # byte -> BF16 bits of byte value x scale
        self.multipliers = small(f"{p}.layer_multipliers").long().numpy()
        self.sizes = small(f"{p}.ngram_heads_vocab_sizes").long().numpy()
        self.offsets = small(f"{p}.ngram_heads_offsets").long().numpy()

    def prefetch(self) -> threading.Thread:
        """Background read of the whole table into the page cache (MADV_WILLNEED on each shard's read-only mapping;
        file-backed pages, shared by every process that maps the checkpoint)."""
        def run():
            for s in self.shards:
                s._mmap.madvise(mmap.MADV_WILLNEED)

        t = threading.Thread(target=run, name="ple-prefetch", daemon=True)
        t.start()
        return t

    def ids(self, tokens, ctx) -> np.ndarray:
        c = self.cfg
        return ngram_ids(tokens, ctx, self.multipliers, self.sizes, self.offsets, c.eos_token_id, c.ngram_size,
                         c.heads_per_ngram)

    def rows(self, ids: np.ndarray) -> torch.Tensor:
        """Row ids [..., heads] -> BF16 [..., heads * dim] (heads concatenated)."""
        flat = np.asarray(ids, np.int64).reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= self.num_rows):
            raise IndexError("PLE row id out of range")
        raw = np.empty((flat.size, self.dim), dtype=np.uint8)
        shard, row = np.divmod(flat, self.shard_rows)
        order = np.argsort(shard, kind="stable")
        bounds = np.searchsorted(shard[order], np.arange(len(self.shards) + 1))
        for s in range(len(self.shards)):
            sel = order[bounds[s]:bounds[s + 1]]
            if sel.size:
                raw[sel] = self.shards[s][row[sel]]
        out = torch.from_numpy(self.lut[raw].view(np.int16)).view(torch.bfloat16)
        return out.reshape(*np.shape(ids)[:-1], np.shape(ids)[-1] * self.dim)

    def embed(self, tokens, ctx) -> torch.Tensor:
        """tokens [B, T], ctx [B, ngram_size-1] -> BF16 [B * T, heads * dim]: the PLE embedding rows of a step."""
        e = self.rows(self.ids(tokens, ctx))
        return e.reshape(-1, e.shape[-1]).contiguous()
