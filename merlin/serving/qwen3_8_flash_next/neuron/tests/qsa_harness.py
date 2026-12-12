"""Shared QSA test/bench harness: real layer weights, CPU fp32 reference oracle, paged-cache setup."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa
from merlin.serving.qwen3_8_flash_next.reference.ops import qsa as ref
from merlin.serving.qwen3_8_flash_next.reference.ops.rope import rope_cos_sin

from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR as MODEL_DIR
LAYER = 3  # first QSA layer
EPS = 1e-6

_W_CACHE: dict = {}


def load_weights(layer: int = LAYER, dtype=torch.bfloat16) -> dict:
    key = (layer, dtype)
    if key not in _W_CACHE:
        from merlin.serving.qwen3_8_flash_next.reference.weights import Checkpoint

        ck = Checkpoint(MODEL_DIR)
        p = f"model.language_model.layers.{layer}.self_attn"
        w = {n: ck.get(f"{p}.{n}.weight", dtype) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
        w["idx_qk"] = ck.get(f"{p}.indexer.index_qk_proj.weight", dtype)
        w["idx_q_ln"] = ck.get(f"{p}.indexer.q_layernorm.weight", dtype)
        w["idx_k_ln"] = ck.get(f"{p}.indexer.k_layernorm.weight", dtype)
        _W_CACHE[key] = w
    return _W_CACHE[key]


def make_x(n: int, seed: int) -> torch.Tensor:
    """Synthetic layer inputs (bf16): unit-RMS Gaussian rows plus a shared slowly varying component so
    that indexer scores have structure (not pure noise)."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 2560, generator=g)
    slow = torch.randn(max(1, n // 512 + 1), 2560, generator=g)
    idx = torch.arange(n) // 512
    return (0.8 * base + 0.6 * slow[idx]).to(torch.bfloat16)


# ----------------------------------------------------------------------------- CPU reference
class RefQSA:
    """CPU fp32 reference using flashnext.reference.ops.qsa functions (exact semantics of qsa_block)."""

    def __init__(self, w_bf16: dict):
        self.w = {k: v.float() for k, v in w_bf16.items()}

    def context(self, x: torch.Tensor, chunk: int = 8192):
        """All tokens' K, V [S, 2, 256], raw keys [S, 128], compressed keys [S // 4, 128]."""
        w = self.w
        ks, vs, raws = [], [], []
        for i in range(0, x.shape[0], chunk):
            xc = x[i : i + chunk].float()
            cos, sin = rope_cos_sin(torch.arange(i, i + xc.shape[0]), 64, 1e7)
            # one dummy Q head: k/v are independent of q_proj
            _, k, v, _ = ref.qsa_project(xc, w["q_proj"][:512], w["k_proj"], w["v_proj"], w["q_norm"], w["k_norm"],
                                         cos, sin, 1, 2, 256, EPS)
            _, raw = ref.indexer_project(xc, w["idx_qk"], w["idx_q_ln"], cos, sin, 4, 128, EPS)
            ks.append(k), vs.append(v), raws.append(raw)
        k, v, raw = torch.cat(ks), torch.cat(vs), torch.cat(raws)
        nb = raw.shape[0] // 4
        fc, fs = rope_cos_sin(torch.arange(nb) * 4, 64, 1e7)
        comp = ref.indexer_compress(raw[: nb * 4].reshape(nb, 4, 128), fc, fs, w["idx_k_ln"], EPS)
        return k, v, raw, comp

    def query(self, x_rows: torch.Tensor, positions: torch.Tensor):
        w = self.w
        cos, sin = rope_cos_sin(positions, 64, 1e7)
        q, k, v, gate = ref.qsa_project(x_rows.float(), w["q_proj"], w["k_proj"], w["v_proj"], w["q_norm"],
                                        w["k_norm"], cos, sin, 24, 2, 256, EPS)
        q_idx, raw = ref.indexer_project(x_rows.float(), w["idx_qk"], w["idx_q_ln"], cos, sin, 4, 128, EPS)
        return q, gate, q_idx, k, v, raw

    @staticmethod
    def select(q_idx, comp, positions, seq_len):
        scores = ref.indexer_scores(q_idx, comp)
        return ref.indexer_select(scores, positions, seq_len, 4, 2048), scores

    @staticmethod
    def attention(q, K, V, indices):
        S = K.shape[0]
        rows = max(1, (1 << 28) // (24 * (S + 1) * 4))
        outs = [ref.qsa_sparse_attention(q[i : i + rows].float(), K.float(), V.float(), indices[i : i + rows])
                for i in range(0, q.shape[0], rows)]
        return torch.cat(outs)

    def output(self, attn, gate):
        return ref.qsa_output(attn.float(), gate.float(), self.w["o_proj"])


# ----------------------------------------------------------------------------- selection helpers
def ref_rows_to_sets(indices: torch.Tensor) -> list[set]:
    return [set(r[r >= 0].tolist()) for r in indices]


def dev_rows_to_sets(groups: torch.Tensor, valid: torch.Tensor) -> list[set]:
    return [set(t.tolist()) for t in qsa.selection_to_token_indices(groups.cpu(), valid.cpu())]


def overlap_stats(dev_sets, ref_sets) -> dict:
    fr = [len(a & b) / max(1, len(b)) for a, b in zip(dev_sets, ref_sets)]
    exact = sum(a == b for a, b in zip(dev_sets, ref_sets))
    return {"overlap_mean": sum(fr) / len(fr), "overlap_min": min(fr), "rows_exact": exact / len(fr), "rows": len(fr)}


def sets_to_indices(sets: list[set], width: int = 2051) -> torch.Tensor:
    out = torch.full((len(sets), max(width, max(len(s) for s in sets))), -1, dtype=torch.long)
    for i, s in enumerate(sets):
        t = torch.tensor(sorted(s), dtype=torch.long)
        out[i, : t.numel()] = t
    return out


# ----------------------------------------------------------------------------- paged cache setup
@dataclass
class Paged:
    cache: dict  # pools (CPU or device)
    block_tables: torch.Tensor  # [B, MAXB] int32
    num_blocks: int


def alloc_block_tables(lengths: list[int], C: int, shuffle_seed: int | None = 0) -> tuple[torch.Tensor, int]:
    """Disjoint blocks per request (block 0 = NULL), covering ceil(len/32) blocks (+1 for the open group);
    physical blocks shuffled so block tables are non-contiguous."""
    bs = qsa.BLOCK_SIZE
    maxb = C // bs
    need = [min(maxb, -(-(L + 4) // bs)) for L in lengths]
    total = 1 + sum(need)
    perm = torch.arange(1, total)
    if shuffle_seed is not None:
        perm = perm[torch.randperm(total - 1, generator=torch.Generator().manual_seed(shuffle_seed))]
    bt = torch.zeros(len(lengths), maxb, dtype=torch.int32)
    o = 0
    for r, n in enumerate(need):
        bt[r, :n] = perm[o : o + n].to(torch.int32)
        o += n
    return bt, total


def fill_cache(cache: dict, bt_row: torch.Tensor, k, v, raw, comp, n_tok: int, kv_heads: list[int] | None = None):
    """Host fill of tokens [0, n_tok) (and complete groups) of one request into CPU pools."""
    bs = qsa.BLOCK_SIZE
    pos = torch.arange(n_tok)
    slots = bt_row.long()[pos // bs] * bs + pos % bs
    kk, vv = (k, v) if kv_heads is None else (k[:, kv_heads], v[:, kv_heads])
    cache["k"].view(-1, *cache["k"].shape[2:])[slots] = kk[:n_tok].to(cache["k"].dtype)
    cache["v"].view(-1, *cache["v"].shape[2:])[slots] = vv[:n_tok].to(cache["v"].dtype)
    ring, R = torch.arange(n_tok // 4 * 4, n_tok), cache["raw"].shape[1]  # the ring holds the open group at n_tok
    cache["raw"].view(-1, 128)[bt_row.long()[ring // bs] * R + ring % R] = raw[ring].to(cache["raw"].dtype)
    ng = n_tok // 4
    g = torch.arange(ng)
    gpb = bs // 4
    gslots = bt_row.long()[g // gpb] * gpb + g % gpb
    cache["comp"].view(-1, 128)[gslots] = comp[:ng].to(cache["comp"].dtype)


def cache_to(cache: dict, device) -> dict:
    return {k: v.to(device) for k, v in cache.items()}


def read_context(cache_cpu: dict, bt_row: torch.Tensor, n_tok: int):
    """CPU: K, V [n_tok, Hkv, 256] of one request from pools."""
    bs = qsa.BLOCK_SIZE
    pos = torch.arange(n_tok)
    slots = bt_row.long()[pos // bs] * bs + pos % bs
    return (cache_cpu["k"].view(-1, *cache_cpu["k"].shape[2:])[slots],
            cache_cpu["v"].view(-1, *cache_cpu["v"].shape[2:])[slots])


def rel(a, b) -> float:
    a = a.detach().cpu().float()
    b = b.detach().cpu().float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def bucket(n: int, buckets=(512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)) -> int:
    for b in buckets:
        if n <= b:
            return b
    return int(math.ceil(n / 4096) * 4096)
