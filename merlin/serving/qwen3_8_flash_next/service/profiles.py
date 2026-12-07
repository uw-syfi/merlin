"""The two frozen round-1 profiles (CANDIDATE_CONTRACT.md; handoff hardware_audit.json, pool4k/mtp1 and
rate0125/tp8block). One table produces the /config JSON, the EngineConfig kwargs and the scheduler knobs, so the
three cannot drift apart. No knob here is tunable: both profiles are frozen for round 1.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL = "Qwen/Qwen3.8-Flash-Next"
DTYPE = "bf16"
LAYERS = 48
VOCAB_SIZE = 248320
NATURAL_EOS = (248046, 248044)
REPLICAS = 2
WORLD = 32  # SPMD ranks (logical cores) per replica; rank r of replica k runs on core 32k + r
CORES = ("0-31", "32-63")


@dataclass(frozen=True)
class Profile:
    name: str
    attn_dp: int
    attn_tp: int
    max_batch_tokens: int
    prefill_buckets: tuple[int, ...]
    draft_tokens: int
    # common to both profiles
    decode_buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    context_buckets: tuple[int, ...] = (2048, 4096, 8192, 16384)
    num_blocks: int = 4096
    num_slots: int = 72
    moe_ep: int = 32
    moe_dispatch: str = "all_gather"
    tp_collective: str = "reduce_scatter_all_gather"
    granularity: str = "block"
    dp_mode: str = "split"
    moe_a2a_cf: float = 0.0
    # seed serve.py scheduler defaults (--max-num-seqs, --min-chunk)
    max_num_seqs: int = 16
    min_chunk: int = 64

    @property
    def gdn_tp(self) -> int:  # GDN shares the attention TP group in this engine
        return self.attn_tp

    @property
    def moe_tp(self) -> int:
        return WORLD // self.moe_ep

    @property
    def max_context(self) -> int:
        return max(self.context_buckets)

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
        """EngineConfig kwargs, the same keyword set seed serve.py:main_rank passes (every other field default)."""
        return dict(
            layers=tuple(range(LAYERS)), world=WORLD, tp=self.attn_tp, ep=self.moe_ep, dp_mode=self.dp_mode,
            moe_dispatch=self.moe_dispatch, tp_collective=self.tp_collective, moe_a2a_cf=self.moe_a2a_cf,
            granularity=self.granularity, mtp_k=self.draft_tokens, prefill_buckets=tuple(self.prefill_buckets),
            decode_buckets=tuple(self.decode_buckets), context_buckets=tuple(self.context_buckets),
            num_slots=self.num_slots, num_blocks=self.num_blocks)

    def scheduler_knobs(self) -> dict:
        return dict(max_num_seqs=self.max_num_seqs, max_batch_tokens=self.max_batch_tokens,
                    min_chunk=self.min_chunk)

    def warmup_shapes(self, block: int) -> list[tuple]:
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


PROFILES = {
    "A": Profile("A", attn_dp=8, attn_tp=4, max_batch_tokens=512, prefill_buckets=(128, 256, 512), draft_tokens=1),
    "B": Profile("B", attn_dp=4, attn_tp=8, max_batch_tokens=1024, prefill_buckets=(128, 256, 512, 1024),
                 draft_tokens=0),
}


def replica_cores(replica: int, ranks: int = WORLD) -> list[int]:
    """Logical cores of `replica`: rank r runs on core 32 * replica + r."""
    return [WORLD * replica + r for r in range(ranks)]
