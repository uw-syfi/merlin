"""The frozen serving profiles. One table produces the /config JSON, the EngineConfig kwargs, the scheduler knobs and
the warm-up grid, so they cannot drift apart. No knob here is tunable.

A and B (`Profile`, 16k context, /generate): the seed scheduler (scheduler.py; whole-request reservation, MTP).
  A: attention DP8 x TP4, MTP k=1, 512-token chunks.  B: attention DP4 x TP8, no MTP, 1,024-token chunks.
X (`AgentXProfile`, 262k context, /v1/chat/completions + /generate): the AgentX scheduler (agentx_scheduler.py;
  exact prefix reuse, affinity admission, near-end snapshots, sampling). Attention DP4 x TP8, MTP off. The QSA cache
  is stored once per attention TP group (`kv_shards` 4, neuron/ops/qsa.md "Sharded QSA cache"): 8,193 local blocks
  per rank (block 0 = NULL) hold 8,192 x 4 x 32 = 1,048,576 tokens per DP group. Prefix snapshots (GDN/PLE state)
  live in a 48-entry on-device snapshot bank per rank, and in free state slots when the bank is full.
All three: 2 replicas x 32 ranks, MoE EP32 with all-gather dispatch, block regions, reduce-scatter/all-gather TP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, NamedTuple

MODEL = "Qwen/Qwen3.8-Flash-Next"
DTYPE = "bf16"
LAYERS = 48
VOCAB_SIZE = 248320
NATURAL_EOS = (248046, 248044)
REPLICAS = 2
WORLD = 32  # SPMD ranks (logical cores) per replica; rank r of replica k runs on core 32k + r
CORES = ("0-31", "32-63")
BLOCK_SIZE = 32
GENERATION_DEFAULTS = dict(temperature=1.0, top_k=20, top_p=0.95)  # the model's generation_config.json


class Grid(NamedTuple):
    """Warmed step shapes: prefill (T, C) and decode (B, C)."""
    prefill: frozenset
    decode: frozenset


@dataclass(frozen=True)
class Profile:
    agentx: ClassVar[bool] = False  # AgentX surface: chat completions, prefix cache, sampling (AgentXProfile)

    name: str
    attn_dp: int
    attn_tp: int
    max_batch_tokens: int
    prefill_buckets: tuple[int, ...]
    draft_tokens: int
    decode_buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    context_buckets: tuple[int, ...] = (2048, 4096, 8192, 16384)
    num_blocks: int = 4096          # KV blocks per rank and QSA layer (block 0 = NULL); local blocks when sharded
    num_slots: int = 72             # GDN/PLE state slots per DP group (slot 0 = scratch)
    kv_shards: int = 1              # ranks sharing one KV head's tokens (sequence-sharded, owner-only writes)
    snapshot_bank: int = 0          # on-device prefix-snapshot entries per rank
    sample_k: int = 0               # exact sampling of top_k <= sample_k (0: greedy argmax only)
    moe_ep: int = 32
    moe_dispatch: str = "all_gather"
    tp_collective: str = "reduce_scatter_all_gather"
    granularity: str = "block"
    dp_mode: str = "split"
    moe_a2a_cf: float = 0.0
    max_num_seqs: int = 16          # running requests per DP group
    min_chunk: int = 64             # seed scheduler: smallest prefill chunk (the AgentX scheduler has none)

    @property
    def gdn_tp(self) -> int:  # GDN shares the attention TP group in this engine
        return self.attn_tp

    @property
    def moe_tp(self) -> int:
        return WORLD // self.moe_ep

    @property
    def max_context(self) -> int:
        return max(self.context_buckets)

    @property
    def kv_tokens_per_group(self) -> int:
        return (self.num_blocks - 1) * self.kv_shards * BLOCK_SIZE

    def config_json(self) -> dict:
        """GET /config: exactly the contract keys, with the contract's JSON types."""
        return dict(
            profile=self.name, model=MODEL, dtype=DTYPE, layers=LAYERS, replicas=REPLICAS, cores=list(CORES),
            attn_dp=self.attn_dp, attn_tp=self.attn_tp, gdn_tp=self.gdn_tp, moe_ep=self.moe_ep, moe_tp=self.moe_tp,
            moe_dispatch=self.moe_dispatch, granularity=self.granularity, tp_collective=self.tp_collective,
            num_blocks=self.num_blocks, num_slots=self.num_slots, context_buckets=list(self.context_buckets),
            decode_buckets=list(self.decode_buckets), prefill_buckets=list(self.prefill_buckets),
            max_batch_tokens=self.max_batch_tokens, draft_tokens=self.draft_tokens,
            decode_before_prefill=True, max_prefill_chunks_per_group=1)

    def engine_kwargs(self) -> dict:
        """EngineConfig kwargs (every other EngineConfig field keeps its default)."""
        return dict(
            layers=tuple(range(LAYERS)), world=WORLD, tp=self.attn_tp, ep=self.moe_ep, dp_mode=self.dp_mode,
            moe_dispatch=self.moe_dispatch, tp_collective=self.tp_collective, moe_a2a_cf=self.moe_a2a_cf,
            granularity=self.granularity, mtp_k=self.draft_tokens, prefill_buckets=tuple(self.prefill_buckets),
            decode_buckets=tuple(self.decode_buckets), context_buckets=tuple(self.context_buckets),
            num_slots=self.num_slots, num_blocks=self.num_blocks, kv_shards=self.kv_shards,
            snapshot_bank=self.snapshot_bank, sample_k=self.sample_k)

    def scheduler_knobs(self) -> dict:
        return dict(max_num_seqs=self.max_num_seqs, max_batch_tokens=self.max_batch_tokens,
                    min_chunk=self.min_chunk)

    def warmup_shapes(self, block: int = BLOCK_SIZE) -> list[tuple]:
        """Seed serve.py's automatic warmup grid, computed for the largest reachable context (16384): every
        prefill T with C >= T and every decode B x C (the engine adds the MTP regions of each shape)."""
        max_ctx = self.max_context
        max_seqs = min(self.max_num_seqs, max(self.decode_buckets))
        shapes = []
        for T in sorted(self.prefill_buckets):
            for C in sorted(self.context_buckets):
                if C >= T and (C == min(self.context_buckets) or C // 2 < max_ctx):
                    shapes.append(("prefill", T, C))
        for B in sorted(self.decode_buckets):
            if B > max_seqs * 2 and B != min(self.decode_buckets):
                continue
            for C in sorted(self.context_buckets):
                if C // 2 < max_ctx and C >= 2 * block:
                    shapes.append(("decode", B, C))
        return shapes

    def context_error(self, prompt_len: int, max_new: int) -> str | None:
        """Why a request cannot run inside the compiled context buckets, else None.

        Admission reserves prompt + max_new + k+1 tokens of KV (seed serve.py asserts the same bound), and a final
        prefill chunk of one token can be padded to the largest prefill bucket by another group's chunk, so
        `pick_bucket` inside the SPMD loop can never raise for an accepted request."""
        need = prompt_len + max_new + self.draft_tokens + 1
        if need > self.max_context:
            return (f"prompt tokens ({prompt_len}) + max_new_tokens ({max_new}) + {self.draft_tokens + 1} "
                    f"= {need} exceeds the {self.max_context}-token context")
        if prompt_len + max(self.prefill_buckets) - 1 > self.max_context:
            return (f"prompt tokens ({prompt_len}) + largest prefill bucket ({max(self.prefill_buckets)}) - 1 "
                    f"exceeds the {self.max_context}-token context")
        return None


@dataclass(frozen=True)
class AgentXProfile(Profile):
    """A profile served by the AgentX scheduler. Its warm-up grid is exactly the shapes that scheduler can issue:
    every prefill (T, C) with C >= T, except that a bucket listed in `big_prefill` is warmed only at its listed
    context buckets (the scheduler caps every chunk of a step whose C has no warmed shape for its T), and every
    decode (B, C)."""
    agentx: ClassVar[bool] = True

    big_prefill: dict = field(default_factory=dict)  # prefill bucket T -> the context buckets T is warmed at

    def config_json(self) -> dict:
        return dict(
            super().config_json(), max_context=self.max_context, prefix_cache=True, block_size=BLOCK_SIZE,
            kv_shards=self.kv_shards, kv_tokens_per_group=self.kv_tokens_per_group, snapshot_bank=self.snapshot_bank,
            big_prefill={str(k): list(v) for k, v in sorted(self.big_prefill.items())},
            max_num_seqs=self.max_num_seqs, sample_top_k_max=self.sample_k)

    def scheduler_knobs(self) -> dict:
        return dict(max_num_seqs=self.max_num_seqs, max_batch_tokens=self.max_batch_tokens)

    def prefill_ok(self, T: int, C: int) -> bool:
        """(T, C) is a warmed prefill shape."""
        if T not in self.prefill_buckets or C not in self.context_buckets or C < T:
            return False
        return T not in self.big_prefill or C in self.big_prefill[T]

    def max_chunk_at(self, C: int) -> int:
        """Largest prefill bucket warmed at context bucket C."""
        return max(T for T in self.prefill_buckets if self.prefill_ok(T, C))

    def grid(self) -> Grid:
        pre = frozenset((T, C) for T in self.prefill_buckets for C in self.context_buckets if self.prefill_ok(T, C))
        dec = frozenset((B, C) for B in self.decode_buckets for C in self.context_buckets)
        return Grid(pre, dec)

    def warmup_shapes(self, block: int = BLOCK_SIZE) -> list[tuple]:
        """The grid, prefill first, small to large."""
        g = self.grid()
        shapes = [("prefill", T, C) for T, C in sorted(g.prefill, key=lambda tc: (tc[1], tc[0]))]
        return shapes + [("decode", B, C) for B, C in sorted(g.decode, key=lambda bc: (bc[1], bc[0]))]

    def context_error(self, prompt_len: int, max_new: int) -> str | None:
        """Why a request cannot run inside max_context, else None (AgentX classifies overflow by the phrase
        'maximum context length'). A chunk's context bucket covers only its real tokens, so no padding term."""
        if prompt_len + max_new > self.max_context:
            return (f"This model's maximum context length is {self.max_context} tokens. However, you requested "
                    f"{prompt_len + max_new} tokens ({prompt_len} in the messages, {max_new} in the completion).")
        return None


PROFILES = {
    "A": Profile("A", attn_dp=8, attn_tp=4, max_batch_tokens=512, prefill_buckets=(128, 256, 512), draft_tokens=1),
    "B": Profile("B", attn_dp=4, attn_tp=8, max_batch_tokens=1024, prefill_buckets=(128, 256, 512, 1024),
                 draft_tokens=0),
    "X": AgentXProfile("X", attn_dp=4, attn_tp=8, max_batch_tokens=2048, prefill_buckets=(128, 512, 2048),
                       draft_tokens=0, decode_buckets=(1, 4, 8),
                       context_buckets=(2048, 16384, 65536, 131072, 262144), num_blocks=8193, num_slots=32,
                       kv_shards=4, snapshot_bank=48, sample_k=64, max_num_seqs=8,
                       big_prefill={2048: (2048, 16384, 65536)}),
}


def replica_cores(replica: int, ranks: int = WORLD) -> list[int]:
    """Logical cores of `replica`: rank r runs on core 32 * replica + r."""
    return [WORLD * replica + r for r in range(ranks)]
