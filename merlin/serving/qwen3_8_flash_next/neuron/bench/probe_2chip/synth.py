"""Synthetic weights for the 2-chip timing probe: the engine's loaders, fed by a checkpoint that makes up tensors.

`patch(kv_shards)` replaces `engine.weights.SlicedCheckpoint` with `SyntheticCheckpoint`, so `Engine(...)` loads
deterministic random weights of the real shapes (dimensions from this directory's config.json, the model's
text_config) through the unchanged shard_* functions. Every tensor is a function of its name only (seed = sha256 of
the name; routed experts are seeded per expert row), so every layout shards the same full tensors and two layouts
compute the same function (the probe's cross-layout self-check relies on it).

Scales keep 8 layers numerically tame: projections ~ N(0, 1/fan_in), norm weights 1.0, GDN A_log = log U(1, 16),
dt_bias 0, router ~ N(0, 0.02) (near-uniform routing: every expert equally likely, unlike real text routing).
PLE (layer 1): the real hash constants (layer multipliers, per-head vocab sizes and offsets: model metadata copied
from the checkpoint) and random projections; the n-gram table keeps its real row ranges (128 shards of 2,500,012
rows, rows / world per rank) but each rank's device slice is a random [PLE_ROWS, 160] table: the gather reads the
same number of rows (ids outside the slice read row 0 and are zeroed, as in the engine), without 12.8 GB per rank.
On 2 chips the FP8 table (51.3 GB) is meant to live in host memory, so the device gather is itself a stand-in.

kv_shards == 2 (the sharded QSA math at TP4: each KV head's tokens split over the 2 ranks that hold it) is not an
engine layout: ops/qsa_sharded.py hard-codes KV_SHARDS = 4 and EngineConfig._check_sharded requires tp == 8. The
probe rebinds the module constants for that run only (KV_SHARDS 2, TOK_PER_SB 64) and pads the all-gathered
candidates to the 2,048 the NKI counting kernel takes (padding values are the masked value, gids beyond any real
gid, so the threshold, the tie quota and the selection are unchanged), and rewrites select_count4's 4-shard bit
math for 2 shards, and the masked prefill kernel's and its tile-skip count's token layout (32 x KV_SHARDS tokens
per super-block row, KV_SHARDS x KB positions per key tile). cpu_check.py checks the rebound ops against the unsharded reference. No tracked engine file
changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = str(HERE)  # TextConfig.from_model_dir reads config.json here
BF16 = torch.bfloat16
PLE_ROWS = 1 << 20  # rows of each rank's synthetic n-gram table slice
PLE_SHARD_ROWS = 2500012  # checkpoint shard rows (128 shards = 320,001,536 rows)
PLE_CONST = {  # Qwen3.8-Flash-Next layer-1 ple_embedding buffers (int64), from the checkpoint
    "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "ngram_heads_vocab_sizes": [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171],
    "ngram_heads_offsets": [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374,
                            180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275],
}


def _cfg() -> dict:
    return json.loads((HERE / "config.json").read_text())["text_config"]


def _seed(name: str, extra: int = 0) -> int:
    return int(hashlib.sha256(f"{name}#{extra}".encode()).hexdigest()[:15], 16)


def _randn(shape, name, std, extra=0):
    g = torch.Generator().manual_seed(_seed(name, extra))
    return (torch.randn(*shape, generator=g, dtype=torch.float32) * std).to(BF16)


class SyntheticCheckpoint:
    """Name -> tensor, like reference.weights.Checkpoint / engine.weights.SlicedCheckpoint (routed-expert tensors
    return only `expert_rows`, in that order)."""

    expert_rows: list[int] | None = None

    def __init__(self, model_dir=None):
        t = _cfg()
        self.t = t
        self.H = t["hidden_size"]
        self.V = t["vocab_size"]
        self.HC = t["hc_count"]
        self.R = t["hc_lowrank"]
        self.E = t["num_experts"]
        self.I = t["moe_intermediate_size"]
        self.Is = t["shared_expert_intermediate_size"]
        hk, hv, dk, dv = (t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"],
                          t["linear_value_head_dim"])
        self.gdn = dict(qkv=2 * hk * dk + hv * dv, z=hv * dv, hv=hv, dv=dv, kc=t["linear_conv_kernel_dim"])
        nh, nkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        self.qsa = dict(q=nh * 2 * hd, kv=nkv * hd, o=nh * hd, hd=hd,
                        idx=(t["indexer_n_heads"] + t["indexer_kv_heads"]) * t["indexer_head_dim"],
                        idim=t["indexer_head_dim"])
        self.weight_map = {}

    def has(self, name: str) -> bool:
        return True

    # --------------------------------------------------------------------------------------------- shapes
    def _spec(self, name: str):
        """(shape, kind) with kind in proj / norm / A_log / dt_bias / conv / router."""
        H, HCH, R = self.H, self.HC * self.H, self.R
        g, q = self.gdn, self.qsa
        if name in ("lm_head.weight",) or name.endswith("embed_tokens.weight"):
            return [self.V, H], "proj"
        m = re.search(r"hyper_connection(_mixer)?\.(\w+)\.weight$", name)
        if m:
            return {"hc_norm": ([HCH], "norm"), "input_mix_weight_down": ([R, HCH], "proj"),
                    "input_mix_weight_up": ([HCH, R], "proj"), "block_inject_weight": ([self.HC, HCH], "proj")}[m[2]]
        tail = name.split(".layers.")[-1].split(".", 1)[-1] if ".layers." in name else name
        table = {
            "linear_attn.in_proj_qkv.weight": ([g["qkv"], H], "proj"),
            "linear_attn.in_proj_z.weight": ([g["z"], H], "proj"),
            "linear_attn.in_proj_b.weight": ([g["hv"], H], "proj"),
            "linear_attn.in_proj_a.weight": ([g["hv"], H], "proj"),
            "linear_attn.conv1d.weight": ([g["qkv"], 1, g["kc"]], "conv"),
            "linear_attn.A_log": ([g["hv"]], "A_log"),
            "linear_attn.dt_bias": ([g["hv"]], "dt_bias"),
            "linear_attn.norm.weight": ([g["dv"]], "norm"),
            "linear_attn.out_proj.weight": ([H, g["z"]], "proj"),
            "mlp.gate.weight": ([self.E, H], "router"),
            "mlp.shared_expert.gate_proj.weight": ([self.Is, H], "proj"),
            "mlp.shared_expert.up_proj.weight": ([self.Is, H], "proj"),
            "mlp.shared_expert.down_proj.weight": ([H, self.Is], "proj"),
            "mlp.shared_expert_gate.weight": ([1, H], "proj"),
            "self_attn.q_proj.weight": ([q["q"], H], "proj"),
            "self_attn.k_proj.weight": ([q["kv"], H], "proj"),
            "self_attn.v_proj.weight": ([q["kv"], H], "proj"),
            "self_attn.o_proj.weight": ([H, q["o"]], "proj"),
            "self_attn.q_norm.weight": ([q["hd"]], "norm"),
            "self_attn.k_norm.weight": ([q["hd"]], "norm"),
            "self_attn.indexer.index_qk_proj.weight": ([q["idx"], H], "proj"),
            "self_attn.indexer.q_layernorm.weight": ([q["idim"]], "norm"),
            "self_attn.indexer.k_layernorm.weight": ([q["idim"]], "norm"),
            "ple.key_proj.weight": ([HCH, H], "proj"),
            "ple.value_proj.weight": ([H, H], "proj"),
            "ple.norm_key.weight": ([HCH], "norm"),
            "ple.norm_query.weight": ([HCH], "norm"),
            "ple.norm_conv.weight": ([HCH], "norm"),
            "ple.conv1d.weight": ([HCH, 1, g["kc"]], "conv"),
        }
        if tail in table:
            return table[tail]
        raise KeyError(f"synthetic checkpoint has no tensor {name!r}")

    def shape(self, name: str) -> list[int]:
        if name.endswith(".mlp.experts.gate_up_proj"):
            return [self.E, 2 * self.I, self.H]
        if name.endswith(".mlp.experts.down_proj"):
            return [self.E, self.H, self.I]
        return list(self._spec(name)[0])

    def memmap_bf16(self, name: str):
        """ShardedRowTable reads only the shard shapes here (the table slice itself comes from _table_slice)."""
        if ".ple_embedding.ngram_embedding.shard_" not in name:
            raise KeyError(name)

        class _Shape:
            shape = (PLE_SHARD_ROWS, 160)

        return _Shape()

    def get(self, name: str, dtype=None) -> torch.Tensor:
        for k, v in PLE_CONST.items():
            if name.endswith(f".ple_embedding.{k}"):
                return torch.tensor(v, dtype=torch.int64)
        if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            rows = self.expert_rows if self.expert_rows is not None else list(range(self.E))
            per = self.shape(name)[1:]
            std = 1.0 / math.sqrt(per[-1])
            t = torch.stack([_randn(per, name, std, extra=e) for e in rows])
        else:
            shape, kind = self._spec(name)
            if kind == "norm":
                t = torch.ones(shape, dtype=BF16)
            elif kind == "A_log":
                g = torch.Generator().manual_seed(_seed(name))
                t = torch.log(1.0 + 15.0 * torch.rand(*shape, generator=g)).to(torch.float32)
            elif kind == "dt_bias":
                t = torch.zeros(shape, dtype=torch.float32)
            elif kind == "conv":
                t = _randn(shape, name, 0.25)
            elif kind == "router":
                t = _randn(shape, name, 0.02)
            else:
                t = _randn(shape, name, 1.0 / math.sqrt(shape[-1]))
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        return t


# ------------------------------------------------------------------------------------------- kv_shards = 2 patch
def _patch_kv_shards(ks: int):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    if ks == S.KV_SHARDS:
        return
    if ks != 2:
        raise ValueError(f"the probe patches kv_shards 2 only, got {ks}")
    S.KV_SHARDS = ks
    S.TOK_PER_SB = Q.BLOCK_SIZE * ks
    orig = S.count_threshold_nki

    def count_threshold_nki_padded(cv, cg, gid_bits):
        n = cv.shape[-1]
        if n < 2048:  # pad to the kernel's 2,048 candidates: masked values, gids past every real gid
            pad = 2048 - n
            cv = torch.cat([cv, torch.full((*cv.shape[:-1], pad), Q._NEG, dtype=cv.dtype, device=cv.device)], -1)
            cg = torch.cat([cg, torch.full((*cg.shape[:-1], pad), S._GID_BIG, dtype=cg.dtype, device=cg.device)], -1)
        return orig(cv, cg, gid_bits)

    S.count_threshold_nki = count_threshold_nki_padded
    S.select_count4 = _select_count4_any(S, Q)

    def ntile(pos, shard, KB: int, nit: int):  # key tile i holds own positions >= KV_SHARDS * KB * i + 32 * shard
        top = pos.view(-1, 128).amax(dim=-1, keepdim=True)
        t = torch.div(top - shard.view(1, 1).to(torch.int32) * Q.BLOCK_SIZE, ks * KB, rounding_mode="floor") + 1
        return t.clamp(1, nit).to(torch.int32)

    S.ntile = ntile
    S._masked_kernel = _masked_kernel_any(ks)


_MASKED_SUBS = (  # qsa_sharded_masked_nki: the two places its 4-shard token layout enters the kernel
    ("nisa.iota(dst=pat, pattern=[[128, KB // 32], [1, 32]], offset=0)",
     "nisa.iota(dst=pat, pattern=[[{tps}, KB // 32], [1, 32]], offset=0)"),
    ("operand0=float(4 * KB))", "operand0=float({ks} * KB))"),
)


def _masked_kernel_any(ks: int):
    """The masked prefill kernel with its token layout for KV_SHARDS = ks: own token j of key tile i sits at global
    position i * ks * KB + 32 * shard + (j // 32) * 32 ks + j % 32 (the kernel source with those two constants
    substituted, written to a fresh temp file so nki.jit can read its source)."""
    import importlib.util
    import tempfile

    src = Path(importlib.util.find_spec(
        "merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded_masked_nki").origin).read_text()  # no nki import
    for old, new in _MASKED_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new.format(tps=32 * ks, ks=ks))
    cache = []

    def kernel():
        if not cache:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            d = Path(tempfile.mkdtemp(prefix=f"qsa_masked_ks{ks}_"))
            f = d / f"qsa_masked_nki_ks{ks}.py"
            f.write_text(src)
            spec = importlib.util.spec_from_file_location(f"qsa_masked_nki_ks{ks}", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cache.append(wrap_nki(nki.jit()(mod.qsa_masked_attn)))
        return cache[0]

    return kernel


def _select_count4_any(S, Q):
    """ops/qsa_sharded.select_count4 with its 4-shard bit math written for KV_SHARDS = 2^b (same ops, same cost):
    gid[li] = li + (KV_SHARDS - 1) (li & -8) + 8 s, og_local = ((og >> b) & -8) + (og & 7)."""
    ks = S.KV_SHARDS
    b = ks.bit_length() - 1
    assert 1 << b == ks, ks

    def select_count4(scores, positions, shard, gid, topk_fn, ag, count_fn):
        B, Tq, NL = scores.shape
        p1 = positions.to(torch.int32) + 1
        og = torch.bitwise_right_shift(p1, 2)
        sc, g = scores.view(B * Tq, 128, NL // 128), gid.view(128, NL // 128)
        masked = (sc - g * Q._TIE_EPS).masked_fill(g >= og.to(torch.float32).view(B * Tq, 1, 1), Q._NEG).view(B, Tq, NL)
        lv, li = topk_fn(masked, S.K_SEL)
        s32 = shard.to(torch.int32)
        lgid = (li + (ks - 1) * torch.bitwise_and(li, -S.GPB) + s32.view(1, 1, 1) * S.GPB).to(torch.float32)
        cv, cg = S._gather_candidates(lv, lgid, ag)
        thr, on, g_star = count_fn(cv, cg, S._gid_bits(NL))
        gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
        og_local = torch.bitwise_and(torch.bitwise_right_shift(og, b), -S.GPB) + torch.bitwise_and(og, S.GPB - 1)
        own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), ks - 1) == s32.view(1, 1)
        tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)
        groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
        lim = torch.cat([gvalid.to(torch.int32) * Q.RATIO, tail[..., None]], dim=-1)
        slot = torch.arange(Q.RATIO, device=scores.device, dtype=torch.int32)
        valid = (slot < lim[..., None]).reshape(B, Tq, (S.K_SEL + 1) * Q.RATIO)
        return groups, valid

    return select_count4


def _table_slice(table, rank: int, size: int) -> torch.Tensor:
    return _randn([PLE_ROWS, table.dim], f"ple_table_r{rank}_of_{size}", 0.05)


def patch(kv_shards: int = 1):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as P

    W.SlicedCheckpoint = SyntheticCheckpoint
    P.load_table_slice = _table_slice
    if kv_shards > 1:
        _patch_kv_shards(kv_shards)
