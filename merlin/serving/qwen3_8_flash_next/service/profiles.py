"""The frozen serving profiles. One table produces the /config JSON, the EngineConfig kwargs, the scheduler knobs and
the warm-up grid, so they cannot drift apart. No knob here is tunable.

A and B (`Profile`, 16k context, /generate): the seed scheduler (scheduler.py; whole-request reservation, MTP).
  A: attention DP8 x TP4, MTP k=1, 512-token chunks.  B: attention DP4 x TP8, no MTP, 1,024-token chunks.
X (`AgentXProfile`, 262k context, /v1/chat/completions + /generate): the AgentX scheduler (agentx_scheduler.py;
  exact prefix reuse, affinity admission, near-end snapshots, sampling). Attention DP4 x TP8, MTP off. The QSA cache
  is stored once per attention TP group (`kv_shards` 4, neuron/ops/qsa.md "Sharded QSA cache"): 8,193 local blocks
  per rank (block 0 = NULL) hold 8,192 x 4 x 32 = 1,048,576 tokens per DP group. Prefix snapshots (GDN/PLE state)
  live in a 48-entry on-device snapshot bank per rank, and in free state slots when the bank is full.
A, B and X: the BF16 checkpoint, 2 replicas x 32 ranks, MoE EP32 with all-gather dispatch, block regions,
reduce-scatter/all-gather TP.
AGENTX_2CHIP (`AgentXFP8Profile`, the qwen-agentx-2chip task): the FP8 checkpoint (Qwen/Qwen3.8-Flash-Next-FP8 at
/model) on ONE replica of 2 chips = 8 ranks, attention TP8 x DP1 (both KV heads' tokens sequence-sharded over their
chip's 4 cores, `kv_shards` 4), MoE EP8, FP8 routed experts read as FP8 (`moe_routed=fp8`: the active experts'
bytes at decode, the gathered FP8 kernel at prefill), the PLE n-gram table read from a read-only mapping of the
checkpoint on the host, fp32 GDN conv state, the fused GDN decode and HC kernels (`gdn_decode=nki_fused2`,
`hc_mix=nki_fused`) and the sharded QSA decode kernels (the kernel set is neuron/engine/config.py
`AGENTX_2CHIP_IMPLS`), concurrency 16, /config with the AgentX contract's keys (CONTRACT-agentx.md). Decode runs at
block granularity (13 regions per step, no mid-step wait), prefill at layer granularity (62 regions, each waited on
4 regions after its launch: `prefill_wait_lag` 4).
PD_PREFILL_4C (`PDPrefillProfile`, plan 48): the prefill engine of the 16-chip disaggregated layout, 4 chips = 16 ranks:
attention TP4 x DP4 (one DP group per chip), MoE EP16 over the 16 ranks (all-gather dispatch, reduce-scatter combine),
sharded QSA `kv_shards` 2, 4 x 512-row varlen windows per chip (`prefill_varlen` "window": T_chip 2048, 8192 rows per
step), layer regions, the FP8 checkpoint with the 2-chip prefill kernels (`PD_PREFILL_IMPLS`). Prefill only (no
decode, no /config serving): neuron/bench/bench_pd_prefill.py drives it.
AGENTX_PD16_COLOC (`AgentXNodeProfile`, the qwen-agentx-pd16 task's base): AGENTX_2CHIP's replica, unchanged, eight
times on the whole node (16 chips, cores 0-63) behind one frontend (sticky X-Correlation-ID, then prefix hint, then
least-loaded), concurrency 144, and /config `pools` (the task's deployment contract): one `colocated` pool per replica.
AGENTX_PD16 (`AgentXPD16Profile`, plan 57): the disaggregated deployment of the qwen-agentx-pd16 task: pools prefill0
(chips 0-3) and prefill1 (chips 4-7) of PD_PREFILL_4C_MTP and decode (chips 8-15) of PD_DECODE_8C, one service: three
gloo / NRT worlds, a torch-free router in the supervisor and host-staged hand-off arenas (service/pd_runtime.py).
Cores: the replicas run on NEURON_RT_VISIBLE_CORES (a range `a-b`: rank r of replica k on core a + world k + r;
cores 0.. when unset), `service_cores`.
"""

from __future__ import annotations

import dataclasses
import os
import socket
from dataclasses import dataclass, field, replace
from typing import ClassVar, NamedTuple

from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR

MODEL = "Qwen/Qwen3.8-Flash-Next"
FP8_MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
FP8_MODEL_DIR = "/model"  # the AgentX contract's read-only mount of the FP8 checkpoint
DTYPE = "bf16"
LAYERS = 48
VOCAB_SIZE = 248320
NATURAL_EOS = (248046, 248044)
REPLICAS = 2
WORLD = 32  # SPMD ranks (logical cores) per replica of A, B and X; rank r of replica k runs on core 32k + r
CORES = ("0-31", "32-63")
CORES_PER_CHIP = 4  # LNC2 logical cores per Trainium2 chip
BLOCK_SIZE = 32
WARMUP_STALL_S = 1800.0  # startup without progress (phase, log line or compiled region) for this long: fail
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
    decode_granularity: str | None = None  # decode forwards' region granularity (None: granularity)
    dp_mode: str = "split"
    moe_a2a_cf: float = 0.0
    max_num_seqs: int = 16          # running requests per DP group
    min_chunk: int = 64             # seed scheduler: smallest prefill chunk (the AgentX scheduler has none)
    host_kv_bytes: int = 0          # AgentX host-DRAM KV tier per rank (EngineConfig.host_kv_bytes; 0 = off)
    prefill_wait_lag: int = 0       # prefill waits on region k - lag after launching k (EngineConfig.prefill_wait_lag)
    world: int = WORLD              # SPMD ranks (logical cores) per replica
    replicas: int = REPLICAS
    warmup_stall_s: float = WARMUP_STALL_S  # start-up stall limit (supervisor watchdog)

    model: ClassVar[str] = MODEL

    @property
    def model_dir(self) -> str:
        return DEFAULT_MODEL_DIR

    @property
    def gdn_tp(self) -> int:  # GDN shares the attention TP group in this engine
        return self.attn_tp

    @property
    def moe_tp(self) -> int:
        return self.world // self.moe_ep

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
            layers=tuple(range(LAYERS)), world=self.world, tp=self.attn_tp, ep=self.moe_ep, dp_mode=self.dp_mode,
            moe_dispatch=self.moe_dispatch, tp_collective=self.tp_collective, moe_a2a_cf=self.moe_a2a_cf,
            granularity=self.granularity, decode_granularity=self.decode_granularity, mtp_k=self.draft_tokens,
            prefill_buckets=tuple(self.prefill_buckets), decode_buckets=tuple(self.decode_buckets),
            context_buckets=tuple(self.context_buckets), num_slots=self.num_slots, num_blocks=self.num_blocks,
            kv_shards=self.kv_shards, snapshot_bank=self.snapshot_bank, sample_k=self.sample_k,
            host_kv_bytes=self.host_kv_bytes, prefill_wait_lag=self.prefill_wait_lag)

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
    # near-end snapshot offsets below S (agentx_scheduler.near_end_of; None: NEAR_END, () the main snapshot only)
    near_end: tuple | None = None
    # host tier: a new host entry frees its unshared superseded ancestors' states (prefix_cache.HostTier `prune`)
    host_prune: bool = False
    # when host_prune is on, keep the shallowest ancestor snapshot (>= 4096 tok) on the path (pure token-prefix rule):
    # on, tuned on AgentX replays, easy to change in one place
    host_prune_keep_root: bool = True
    # minimum token gain over restored depth to take a main snapshot (None: prefill_buckets[0])
    snapshot_min_gain: int | None = None
    # pure token-prefix KV-path placement & branch-point snapshots (agentx_scheduler.branch_snapshot_of); off keeps
    # main's placement and snapshots. The 200M deployments' prefill pools turn it on (PD_BRANCH_SNAPSHOTS)
    branch_snapshot: bool = False
    branch_min_gain: int = 512  # tuned on AgentX replays, easy to change in one place
    # minimum (S - d0) gain required to emit near-end snapshots when near_end is set (0: always)
    near_end_min_gain: int = 0
    # plan 107: the main snapshot's depth (agentx_scheduler.snapshot_align_of): "off" (main's) at S, "window" at the
    # window prefill engine's window boundary below it (the served pools': PD_T4096_SNAPSHOTS)
    snapshot_align: str = "off"
    # plan 140: in-flight sibling prefix sharing (agentx_scheduler, "In-flight sharing"; off: main's; PD_T4096_CACHE)
    inflight_share: bool = False
    # plan 105's scheduler walks (agentx_scheduler.sched_rematch_of / sched_keys_of): a waiting request's device match
    # refreshed through the tries' change logs, and each request's block keys built once for its trie walks; both
    # decision-equal to main's walks. The served deployment's prefill pools turn them on (PD_T4096_SCHED_WALKS)
    sched_rematch: bool = False
    sched_keys: bool = False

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


@dataclass(frozen=True)
class AgentXFP8Profile(AgentXProfile):
    """An AgentX profile of the FP8 checkpoint under the AgentX contract (CONTRACT-agentx.md): `chips` x 4 ranks in
    one replica, the routed experts FP8 in HBM (read as FP8 by the `moe_routed` "fp8" kernels; dequantized in-graph
    under any other routed impl), the PLE n-gram table on the host (read-only
    mapping of the checkpoint, engine/ple_host.py), fp32 GDN conv state, no MTP layer, and /config with the
    contract's keys.

    AGENTX_2CHIP layout (8 ranks = 2 chips): TP8 x DP1 rather than TP4 x DP2. Sharded QSA puts KV head h on chip h
    (ranks 4h .. 4h + 3, `kv_shards` 4), so every token's K/V is stored once per replica and the per-KV-head
    collectives stay inside a chip; TP4 x DP2 would store each group's cache on 4 ranks with a whole KV head per
    rank (twice the KV bytes per token per replica: half the context capacity) and doubles the attention / GDN
    shards per rank. MoE EP8 (64 experts per rank, moe_tp 1) with the shared expert
    split over the 8 ranks: one all-reduce of the layer's partial sums per MoE, as the attention TP all-reduce.
    Prefill is sequence parallel (`tp_collective` "reduce_scatter_all_gather", neuron/engine/program.py
    `seq_parallel`): each rank mixes T / 8 of a chunk's rows through the HC kernels, the mixers all-gather their
    input and reduce-scatter their output, and the MoE all-gathers the chunk over the world and reduce-scatters its
    partials; decode keeps the replicated all-reduce path.

    HBM per rank (24 GiB = 25.77 GB; ~25.4 GB allocatable, j51 failed a 40 MiB allocation at 25.43 GB): weights
    17.71 GB (FP8 experts 15.10, HyperConnections 1.26 (replicated), GDN 0.52, embed + lm_head 0.32, QSA 0.21, router
    0.13, PLE dense 0.07, shared expert 0.06); QSA cache 11,777 local blocks x 35 KiB x 12 layers = 5.07 GB (k / v,
    raw-key ring, compressed keys: 26,880 B per replica token; 1,507,328 tokens per replica); 24 state slots + 24
    snapshot-bank entries (GDN ssm 0.68 GB, conv and PLE conv states); after warm-up 1.47 GB outside tensors: the
    shared scratchpad 1.01 GB (the largest NEFF's scratch: one layer's dequantized experts, 0.63 GB, plus the T-row
    activations), collectives 0.15, NEFF code 0.17, DMA rings 0.07. Dry run j90 (8,193 blocks): 23.58 GB peak in
    warm-up and steps on every rank; each local block adds 430,080 B, so 11,777 blocks peak at 25.12 GB, 0.31 GB
    under the allocation failure. The bucket grid is what AgentX needs and no more, because every warmed shape keeps
    its NEFFs resident (dry run j77, per shape): chunks of at most 1024 tokens (a 2048 chunk adds 0.2 GB of
    scratchpad); no 128 chunk (~42 MB per context bucket); no decode B=1 (its T=1 gather_w MoE path alone raises the
    scratchpad by 0.47 GB; one row runs padded to 4); no 2048 context bucket (dense-regime decode NEFFs carry 20-70 MB
    of DMA rings; a request's first chunk and contexts under 16,384 run in the 16,384 bucket); the 1024 chunk only up
    to C = 131,072 (`big_prefill`): at 262,144 it ran 7.8 s per step against 0.74 s for a 512 chunk (j90; its
    compile takes 400 s), so chunks there are 512 tokens.
    Prefill steps wait on every region, each 4 regions after its launch (`prefill_wait_lag` 4, Engine.prefill_wait_lag,
    program.run_region_list): a wait on the region just launched (lag 0) empties the core's queue 62 times per step,
    ~1.5 ms of idle device each (dry run j105: 1024 at C=65,536 539 ms wall over 445 ms device at lag 0, 446 ms over
    437 ms at lag 4; 1024 at 16,384 487 -> 391 ms, 512 at 262,144 573 -> 481 ms; lags 2, 4 and 8 within 1 ms of each
    other). Every region is still waited on, in order, so nothing stays held: the tensor bytes after lag steps equal
    lag 0's, where a wait every 2 regions (whose skipped regions are never waited on) leaves 197-242 MB in the runtime
    after the step until a step that waits on every region frees it (j105; ~1 GB at T 1024 before sequence-parallel
    prefill, j77). Lag 4 keeps up to 4 regions' outputs alive: the step's peak is +24 MB (24,830 MB per rank in j105),
    within the pool sizing below. The ids and the last layer's streams are bitwise those of lag 0 (j105, all ranks).
    At C16 1,507,328 tokens hold 16 sessions of up to 94,208 tokens each (the corpus median is 89.2k input + output,
    the mean 102k); admission queues the rest (whole-request KV reservation, agentx_scheduler.py).
    The routed experts are read as FP8 (`moe_routed` "fp8", AGENTX_2CHIP_IMPLS): the MoE regions' shared
    scratchpad is 67 MB (prefill: plan 15's gathered FP8 kernel, j111; decode: the active-expert kernel), where the
    8-group dequant needed <= 201 MB at prefill and the whole-layer dequant 0.67-1.54 GB (bench_moe_fp8.py, j81);
    the j90 numbers above were measured with the whole-layer dequant.
    The fused HC kernels (`hc_mix` "nki_fused") add 0.13 GB of weights per rank for their layouts (up^T
    zero-padded to 384 rows), also not in j90's numbers.

    Host DRAM per rank: an 8 GiB host KV tier (`host_kv_bytes`; engine/host_kv.py, service/prefix_cache.py "Host
    tier") keeps evicted prefix entries (all four QSA block rows of the rank's shard, 430,080 B per block, and the
    entry's 14.9 MB GDN/PLE state) for a restore instead of a recompute. The arena is a hard cap that a busy replica
    fills within minutes (its pages are committed on first write, so it does not show after warm-up). 12 GiB per rank
    (96 GiB = 103 GB private per replica) fits the task's 150 GB private budget only while the replica's other private
    memory stays <= 42 GB (150 - 103 - 5 margin); above that, 8 GiB (a CPU replay of the corpus at C16: prefix hit
    0.834 at 8 GiB, 0.847 at 12 GiB, 0.556 without the tier). The other private memory is ~51 GB per replica (dry run
    j90: RssAnon 6.2-6.6 GB per rank after warm-up), so 8 GiB: 64 GiB = 69 GB of tier, ~120 GB private in all. The
    PLE table's pages are shared page cache, not private."""
    model: ClassVar[str] = FP8_MODEL

    chips: int = 2
    bench_concurrency: int = 16
    # Decode at block granularity (13 regions per step, no mid-step wait; plan 11, decode_bench --profile), prefill at
    # the profile's `granularity`. A block decode region holds 4 MoE layers, yet the shared scratchpad stays that of
    # one layer region (0.805 GB at B 8/16 x C 16k-262k with the whole-layer dequant: the compiler reuses the buffer);
    # each block decode shape loads ~30 MB more NEFF code and DMA rings than its layer regions (j75).
    decode_granularity: str | None = "block"
    kv_dtype: str = "bf16"          # QSA k/v pool dtype ("bf16" | "fp8")
    comp_dtype: str = "bf16"        # QSA compressed indexer key pool dtype ("bf16" | "fp8")
    gdn_ssm_dtype: str = "fp32"     # GDN SSM state pool storage dtype ("fp32" | "bf16")

    @property
    def model_dir(self) -> str:
        return FP8_MODEL_DIR

    def config_json(self) -> dict:
        cfg = super().config_json()
        del cfg["dtype"]
        cfg.update(
            model=self.model, weight_dtype="fp8-checkpoint", activation_dtype="bf16", kv_dtype=self.kv_dtype,
            chips=self.chips, cores=CORES_PER_CHIP * self.chips, replicas=self.replicas,
            bench_concurrency=self.bench_concurrency, tp=self.attn_tp, dp=self.attn_dp, ep=self.moe_ep,
            gdn_state_dtype=self.gdn_ssm_dtype, ple_table="host",
            decode_granularity=self.decode_granularity or self.granularity)
        return cfg

    def engine_kwargs(self) -> dict:
        # the 2-chip kernel set (neuron/engine/config.py; imported here so the profile table stays torch-free)
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS

        return dict(super().engine_kwargs(), model_dir=self.model_dir, ple_table="host", gdn_conv_dtype="fp32",
                    gdn_ssm_dtype=self.gdn_ssm_dtype, kv_dtype=self.kv_dtype, comp_dtype=self.comp_dtype,
                    load_mtp=False, impls=dict(AGENTX_2CHIP_IMPLS))


@dataclass(frozen=True)
class PDPrefillProfile(AgentXFP8Profile):
    """The 4-chip prefill engine of the disaggregated layout (plan 48; module docstring). HBM per rank (25.4 GB
    allocatable): weights ~11.5 GB (FP8 experts 7.55 at EP16, HC 1.39 replicated, GDN 1.04, embed + lm_head 0.64, QSA
    0.42, router 0.13, shared expert, PLE dense), the KV pool 8,193 local blocks x 430,080 B = 3.52 GB (524,288
    tokens per chip; baked into the NEFFs, so a scratch misestimate shows as a number, not as a partial-OOM hang),
    16 state slots (~0.5 GB at TP4), runtime and scratch ~2.5-3.4 GB; the serving pool is sized later from the
    measured peak. Region granularity "layer" (63 regions per step): plan 48 j211 at 64k, the integrated kernels,
    layer 575.5 ms per step vs block 1253.9 (each 4-layer block region ~+50 ms over its own op regions) at the same
    host + entry cost (wall - busy 32.8 vs 32.1 ms); prefill waits lagged by 4 regions. mtp_export
    (PD_PREFILL_4C_MTP, the P/D runtime's prefill engine): the head samples y1 on device (sample_k) and the MTP layer
    runs after every window step (EngineConfig.pd_mtp), so the hand-off record carries the "mtp" layer's KV and drafts
    [d1]; + the MTP layer's weights and its KV pool (8,193 blocks x 35,840 B = 0.29 GB)."""
    chips: int = 4
    decode_granularity: str | None = None
    mtp_export: bool = False
    # the window step's PLE inputs built right before their first reader region (EngineConfig.prefill_defer_ple)
    prefill_defer_ple: bool = False
    # the host tier's arena reservation per rank (EngineConfig.host_kv_reserve_bytes; 0: host_kv_bytes): the P/D RAM
    # guard (host_budget.py) sets the serving cap within it at ready
    host_kv_reserve_bytes: int = 0
    host_kv_raw: bool = True  # host units with the raw-key ring rows (EngineConfig.host_kv_raw)
    host_kv_thp: bool = False  # MADV_HUGEPAGE on host KV reservation (EngineConfig.host_kv_thp)
    host_codec: bool = False  # plan 71's lossless coded host tier (EngineConfig.host_codec)
    pd_bulk_io: bool = False  # the hand-off's sync copies bulk-packed (EngineConfig.pd_bulk_io; PD_200M_BULK_IO)
    ple_tp_shard: bool = False  # TP4 stream-shard Layer-1 PLE dense ops (FLASHNEXT_PREFILL_PLE_TP_SHARD=0/1)
    # the proactive keep-on-device host pre-spill (pd_prefill_sched._proactive_spill): a DP group under this many free
    # blocks copies LRU entries to its host tier without dropping a host-only entry (0: off, main's), at most
    # proactive_spill_budget_blocks blocks a step (0: the host plane's SPILL_INFLIGHT chunks per shard; PD_T4096_CACHE)
    proactive_spill_free_blocks: int = 0
    proactive_spill_budget_blocks: int = 0
    # the prefill kernel set: neuron/engine/config.py PD_PREFILL_IMPLS with these (op, impl) pairs replaced
    # (PD_PREFILL_200M_IMPLS: the served deployment's)
    prefill_impls: tuple = ()
    # the window prefill's modes (the EngineConfig fields of these names; PD_PREFILL_200M_MODES: the 200M prefill
    # pools'), off in main's prefill pools
    mtp_front_only: bool = False
    mtp_split_back: bool = False
    union_pad_rows: bool = False
    ple_window_batch: bool = False
    # the regions compile through runtime.compile_direct_aot (EngineConfig.direct_aot; the T4096 pools': PD_T4096_HOST)
    direct_aot: bool = False
    # the rank parses its record payloads with msgspec (pd_rank.pd_record_parser, plan 105; PD_T4096_HOST)
    record_msgspec: bool = False
    # the async P->D export's budget (pd_prefill_sched.begin_exports / _xplan): max_chunks units per DP group, each
    # rank launching only its own group's exports (False: max_chunks shared by the pool's DP groups, main's)
    export_per_group: bool = False
    # plan 96: host-tier-sourced P->D exports in export2's final form (pd_prefill_sched._xnew, the export's rows below
    # the restored prefix read from the rank's host tier; False: every export's rows from the device, main's)
    host_export: bool = False
    # plan 173: agreed restore readiness (pd_prefill_sched "Agreed restore readiness"; PD_200M_RESTORE_AGREE): the
    # pool's ranks agree every step which due restore batches every rank issued; a group's batch that one rank could
    # not issue by the step's end waits a step on every rank (False: the full restore drain, main's).
    # restore_agree_wait_ms: the step-end drain's wait for the host-plane worker before it postpones (0-1,000 ms);
    # restore_agree_verify: every n-th released postponed batch is read back and compared (0: none)
    restore_agree: bool = False
    restore_agree_wait_ms: float = 10.0
    restore_agree_verify: int = 0
    # plans 126 / 172: the spill carry (pd_prefill_sched "Spill carry", host_kv's spill carry note;
    # PD_200M_SPILL_CARRY): the host tiers' proactive and evict spills queue their KV gathers, launched over the
    # following steps' pieces behind the fences (False: every gather launches at its decision, main's)
    spill_carry: bool = False

    def engine_kwargs(self) -> dict:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import PD_PREFILL_IMPLS, PREFILL_PLE_TP_SHARD_ENV

        ple_env = os.environ.get(PREFILL_PLE_TP_SHARD_ENV, "").strip()
        ple_shard = (ple_env != "0") if ple_env else self.ple_tp_shard
        kw = dict(super().engine_kwargs(), impls=dict(PD_PREFILL_IMPLS, **dict(self.prefill_impls)),
                  prefill_varlen="window", prefill_window=512, ple_tp_shard=ple_shard,
                  host_kv_reserve_bytes=self.host_kv_reserve_bytes, host_kv_raw=self.host_kv_raw,
                  host_kv_thp=self.host_kv_thp, host_codec=self.host_codec, pd_bulk_io=self.pd_bulk_io)
        if self.mtp_export:
            kw.update(load_mtp=True, pd_mtp=True)
        kw["prefill_defer_ple"] = self.prefill_defer_ple
        kw.update(mtp_front_only=self.mtp_front_only, mtp_split_back=self.mtp_split_back,
                  union_pad_rows=self.union_pad_rows, ple_window_batch=self.ple_window_batch)
        kw["direct_aot"] = self.direct_aot
        return kw


@dataclass(frozen=True)
class PDDecodeProfile(AgentXFP8Profile):
    """The 8-chip decode engine of the disaggregated layout (plan 56, PD_DECODE_8C): 32 ranks, attention TP4 x DP8
    (one TP group per chip), MoE EP32 (16 experts per rank) over all 32 ranks with all-gather dispatch (AG of each TP
    rank's slice of its group's rows over the world -> plan 50's fused decode MoE kernel -> reduce-scatter -> TP
    all-gather; tp_collective "all_reduce": plan 41's measured 130 us per layer), kv_shards 2 (PD_PREFILL_4C's
    head / shard mapping, so an imported request's KV needs no re-layout), MTP k = 2 on the sharded QSA path (the MTP
    layer's QSA pool is the 13th sharded pool), sampled verify with one uniform per verify row (sample_k 20: plan 51's
    top-20 head), and every discarded KV write to the SINK block (kv_sink).
    B8 per chip (decode_buckets PD_DECODE_BUCKETS = (8,), max_num_seqs 8): 24 verify rows per chip (T = 192
    gathered MoE rows, MTP pass 2 T = 64). B10 (plan 57 job C's lever: 30 rows, padded to 32 per group by moe_pad_rows, T = 256 / 96) is not served:
    plan 56 job 2 (j230) measured it at 148.1 ms per step at 131k vs B8's 70.5 (each block region 10.1 ms vs 4.07),
    2.1x the time for 1.25x the requests. The engine still takes it (EngineConfig decode_buckets (8, 10)) for the
    bench's B10 arm; a B4 bucket (12 rows -> 16) is not offered.
    HBM per rank (24 GiB = 25.77 GB; plan 56's budget): weights ~8.0 GB (x8pc FP8 experts 3.78 at EP32, HC 1.39
    replicated, GDN 1.04, embed + lm_head 0.64, QSA 0.42, router + shared + MTP + PLE 0.6), the KV pool 24,000 local
    blocks x 479,232 B (13 layers x (k, v, a ring of 8 raw keys, 8 compressed keys) per 32-token block) = 11.50 GB
    (1,535,872 tokens per chip: B10 x 153k, B8 x 192k; the task's max_context 262,144 is a context bucket: at most 5
    requests per chip at full 262k depth, the scheduler's admission bounds it; job A's 18,433 blocks were 8.83 GB;
    baked into the NEFFs, so a scratch misestimate shows as a number, not as a partial-OOM hang), 32 state slots
    (~0.94 GB at TP4: 3 candidate slots per running request, 30 at B10), runtime and scratch ~2.4 GB plus the B10
    programs. 24,000 blocks is device-proven (plan 56 job 2, j230: the engine's QSA decode self-test passed at rows 30 x
    C 262,144 on all 32 ranks, attn_rel_l2 9.8e-6; HBM peak 21.81 GB with the B8, block-chain and B10 programs).
    j233 (24,577) and j236 (rows 24 x 24,000) failed that self-test with the "gather" lookup: B01, a pattern-dependent
    fault, not the pool size (plan 56: the "chunk" lookup, 062ee5c, passed at 18,433 / 24,000 / 24,577 in j246).
    Job D serves 27,500 blocks (13.18 GB): j243's decode at 18,433 blocks peaked at 18.744 GB per core with an 8.83 GB
    pool, so 9.91 GB besides the pool (j224's set; G1's state slots +0.12 GB); j230's G1 set with the B10, chain and
    front A/B programs had 10.45 GB besides its 11.50 GB pool. 10.45 + 27,500 x 479,232 B = 23.63 GB <= 24 GiB - 0.8 GB
    = 24.97 GB (30,294 blocks would reach it). The startup self-test runs at this pool (rows 24, 32 draws + the
    regression draws); the shape has no device pass yet (decode_shapes: pd16_job warns). Pin budget 23,401 of 27,498
    blocks per shard (85.1%). Prefill (prefill_buckets (512,), layer regions) only builds bench contexts.
    Served set (plan 56 job 2, j221's S1 on device): G1 GDN decode with the PLE window (one state slot per request,
    the classic GDN in / out layouts dropped: -1.04 GB), plan 58's fused QSA front (origin/main's "fused_pd"; the
    200M pools serve "fused_pd_v4" through decode_impls); no device chain in
    Job D (j230's block chain failed its suite, unresolved; the one-region "step" chain fails neuronx-cc with
    NCC_INLA001; EngineConfig decode_chain "block" is the bench's arm), and
    B10's verify steps and chains at "block_front" (Engine.granularity_of: a cut before every QSA front, 25 regions;
    a front with four fused-MoE launches at T = 256 in one region fails NCC_INLA001)."""
    chips: int = 8
    bench_concurrency: int = 0
    # the routed-expert decode MoE: plan 50's round 1 kernel ("fused_decode", self-tested to T = 256: B8) or plan 65's
    # one-launch v2 ("fused_decode_v2", self-tested at every decode row count incl. B16's T = 384; PD_DECODE_8C_B16)
    # or plan 86's v2g ("fused_decode_v2g": the whole MoE block in one launch, self-tested against v2;
    # PD_DECODE_8C_B16_V2G)
    decode_moe: str = "fused_decode"
    # P68 decode lookahead (neuron/engine/decode_lookahead.py, service/pd_decode_lookahead.py): None = standard
    # step-by-step verify + draft; "block" = block-level chain + lookahead overlap; "block12_fast0" = the chain in
    # 12-layer blocks after a fast-ignition ramp (EngineConfig decode_chain; the 200M decode pool's).
    decode_chain: str | None = None
    # the chain's MTP pass 1 on the accepted rows only (EngineConfig.mtp_p1_compact; the 200M decode pool's)
    mtp_p1_compact: bool = False
    # the regions compile through runtime.compile_direct_aot (EngineConfig.direct_aot; the 200M decode pool's)
    direct_aot: bool = False
    # the rank parses its record payloads with msgspec (pd_rank.pd_record_parser, plan 118; the 200M decode pool's)
    record_msgspec: bool = False
    # the decode kernel set: neuron/engine/config.py PD_DECODE_IMPLS with these (op, impl) pairs replaced
    # (PD_DECODE_200M_IMPLS: the 200M decode pools'; their kernels are described there)
    decode_impls: tuple = ()
    # the G1 GDN decode kernel (EngineConfig.gdn_g1_variant): "g1_main" origin/main's kernel and launch (main's
    # profiles: PD_DECODE_8C); the campaign's pools name theirs from PD_DECODE_8C_B16's "g1" (static weights) on, e.g.
    # "d2h" dual-queue Sync+Scalar HW-DGE on "hkv" layout (j376/j378: -8.09 to -10.88 ms/step on 36 GDN layers)
    gdn_g1_variant: str = "g1_main"
    # TP stream-sharded Layer-1 PLE dense ops (`key_proj`, norms, conv, `ple_conv.L1` pool -> 4x smaller at TP4 with
    # 1 intra-chip TP all_gather; -45.8 MB HBM/rank, P/D wire format unchanged; FLASHNEXT_PLE_TP_SHARD=0/1 overrides).
    ple_tp_shard: bool = False
    # the routed experts' placement table (EngineConfig.moe_placement: a file in neuron/engine/ or a path; None:
    # moe_placement.json). Only a table fitted on non-corpus routes may be set here; the served deployment's decode
    # pool sets plan 158's (PD_200M_DECODE_PLACEMENT).
    moe_placement: str | None = None
    # plan 100's occupancy-matched decode rungs over a bucket ladder (service/decode_rungs.py; pd_rank, the scheduler)
    # and the steps that must fit a lower rung before the pool steps down (decode_rungs.RUNG_HOLD)
    decode_rungs: bool = False
    decode_rung_hold: int = 64
    # the async hand-off's import chunks per chip and decode step (pd_rank.AsyncImport; IMPORT_CHUNKS_PER_STEP 2)
    import_chunks_per_step: int = 2
    pd_bulk_io: bool = False  # the hand-off's sync copies bulk-packed (EngineConfig.pd_bulk_io; PD_200M_BULK_IO)
    # plan 165: the decode MoE world row gather's rank slice (EngineConfig.row_select): "index" (index_select on
    # tp_rank, main's) or "dma" (rank_select.rank_block on tp_index; the served deployment's decode pool,
    # PD_200M_ROW_SELECT); FLASHNEXT_ROW_SELECT overrides
    row_select: str = "index"
    # plan 151: the MTP draft heads over the world vocab slices (EngineConfig.lm_head_world): "0" (the TP slice heads,
    # main's) or "mtp" (the world-vocab draft heads; the served deployment's decode pool, PD_200M_LM_HEAD_WORLD);
    # FLASHNEXT_LM_HEAD_WORLD overrides
    lm_head_world: str = "0"

    def grid(self) -> Grid:
        """Every decode bucket at every context bucket; with plan 100's decode rungs the lower rungs only at the
        largest context bucket (decode_rungs.decode_grid; Engine.decode_grid launches a warmed shape)."""
        from .decode_rungs import decode_grid

        pre = frozenset((T, C) for T in self.prefill_buckets for C in self.context_buckets if self.prefill_ok(T, C))
        return Grid(pre, decode_grid(self.decode_buckets, self.context_buckets, self.decode_rungs))

    def engine_kwargs(self) -> dict:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import (
            LM_HEAD_WORLD_ENV, PD_DECODE_IMPLS, PLE_TP_SHARD_ENV, ROW_SELECT_ENV)

        # moe_pad_rows: a B10 bucket's 30 rows per chip are padded to 32 and sliced (T = 256); B8 is unchanged.
        # G1 with the PLE window (one state slot per request) and the classic GDN layouts dropped.
        chain = self.decode_chain
        ple_env = os.environ.get(PLE_TP_SHARD_ENV, "").strip()
        ple_shard = (ple_env != "0") if ple_env else self.ple_tp_shard
        kw = dict(super().engine_kwargs(), impls=dict(PD_DECODE_IMPLS, moe_routed=self.decode_moe,
                                                      **dict(self.decode_impls)),
                  load_mtp=True, kv_sink=True, moe_pad_rows=True, ple_window=True, ple_tp_shard=ple_shard,
                  g1_drop_classic=True, gdn_g1_variant=self.gdn_g1_variant, mtp_p1_compact=self.mtp_p1_compact,
                  direct_aot=self.direct_aot)
        if chain is not None:
            kw["decode_chain"] = chain
        if self.moe_placement is not None:
            kw["moe_placement"] = self.moe_placement
        kw["pd_bulk_io"] = self.pd_bulk_io
        # plan 165: the decode MoE world row gather's rank slice (index | dma); FLASHNEXT_ROW_SELECT overrides
        kw["row_select"] = os.environ.get(ROW_SELECT_ENV, "").strip() or self.row_select
        # plan 151: the MTP draft heads' vocab slices (0 | mtp); FLASHNEXT_LM_HEAD_WORLD overrides
        kw["lm_head_world"] = os.environ.get(LM_HEAD_WORLD_ENV, "").strip() or self.lm_head_world
        return kw


@dataclass(frozen=True)
class AgentXNodeProfile(AgentXFP8Profile):
    """A whole-node deployment of `replicas` identical AgentXFP8Profile replicas (`world` ranks = world / 4 chips each,
    filling `chips` chips) behind one frontend: the qwen-agentx-pd16 task's base. The engine, scheduler and warm-up
    grid are the replica's own; /config adds the deployment's `pools` (.vibesys/tasks/qwen-agentx-pd16/OBJECTIVE.md,
    "Deployment contract"): one `colocated` pool per replica, on the chips of the cores the supervisor gives it
    (service_cores: replica k on the k-th run of `world` cores)."""

    def pools(self, env=None) -> list[dict]:
        cores = service_cores(self.replicas * self.world, env)
        out = []
        for k in range(self.replicas):
            chips = sorted({c // CORES_PER_CHIP for c in replica_cores(k, self.world, cores)})
            out.append(dict(name=f"replica{k}", role="colocated", chips=chips, world=self.world, instances=1,
                            tp=self.attn_tp, dp=self.attn_dp, ep=self.moe_ep, max_num_seqs=self.max_num_seqs,
                            kv_tokens_per_group=self.kv_tokens_per_group, host_kv_bytes=self.host_kv_bytes,
                            draft_tokens=self.draft_tokens))
        return out

    def config_json(self) -> dict:
        return dict(super().config_json(), pools=self.pools())


def node_of(replica: AgentXFP8Profile, name: str, replicas: int, bench_concurrency: int) -> AgentXNodeProfile:
    """`replicas` copies of the replica profile `replica` as one whole-node deployment profile (every other field,
    hence the engine, the scheduler knobs and the warm-up grid, is the replica's)."""
    kw = {f.name: getattr(replica, f.name) for f in dataclasses.fields(replica)}
    kw.update(name=name, replicas=replicas, chips=replicas * replica.chips, bench_concurrency=bench_concurrency)
    return AgentXNodeProfile(**kw)



# AgentXPD16Profile fields that the rank processes read from their environment: (field, variable). When the supervisor
# spawns the ranks it exports each field the profile sets (not None) with os.environ.setdefault (supervisor.rank_env),
# so a variable the service was started with still wins, as an override, even when empty; pd16_job reads the same
# view (profile_env). The supervisor's own consumers take the fields as parameters, and a set variable, even an empty
# one, overrides them the same way (protocol.announce_mode: the router agrees with the decode leader). The empty-wins
# rule is for these bridged fields; a supervisor-only switch's reader keeps its documented meaning of "" (as on main:
# supervisor_gc off, decode_cpu_frac the default share; numa_place.split_roles_enabled, pd_arena.arena_bytes and
# host_budget's reserve: unset).
RANK_ENV = (
    ("announce", "FLASHNEXT_PD_ANNOUNCE"),
    ("async_handoff", "FLASHNEXT_PD_ASYNC_HANDOFF"),
    ("async_restore", "FLASHNEXT_PD_ASYNC_RESTORE"),
    ("gc_sync", "FLASHNEXT_PD_GC_SYNC"),
    ("stats_period_s", "FLASHNEXT_PD_STATS_PERIOD_S"),
    ("ple_resident", "FLASHNEXT_PLE_RESIDENT"),
    ("rank_threads", "FLASHNEXT_RANK_THREADS"),
    ("inbox_reader", "FLASHNEXT_INBOX_READER"),
    ("native_trie", "FLASHNEXT_NATIVE_TRIE"),
    ("shm_ring", "FLASHNEXT_SHM_RING"),
    ("exch_hdr_np", "FLASHNEXT_EXCH_HDR_NP"),
    ("ple_native", "FLASHNEXT_DECODE_PLE_NATIVE"),
    ("own_first", "FLASHNEXT_DECODE_OWN_FIRST"),
    ("vma_split_mb", "FLASHNEXT_PD_ARENA_SPLIT_MB"),
    ("host_relink", "FLASHNEXT_HOST_RELINK"),
    ("host_relink_verify_every", "FLASHNEXT_HOST_RELINK_VERIFY_EVERY"),
)


def env_value(v) -> str:
    """A profile value as its environment string: a bool "1" / "0", a tuple its items joined by commas, an integral
    float without its ".0"."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (tuple, list)):
        return ",".join(env_value(x) for x in v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v)


def profile_env(profile, env=None) -> dict:
    """The environment the profile's rank processes see: `env` (default os.environ) and, where it leaves them unset,
    the profile's RANK_ENV fields."""
    out = dict(os.environ if env is None else env)
    for k, v in (profile.rank_env() if hasattr(profile, "rank_env") else {}).items():
        out.setdefault(k, v)
    return out


@dataclass(frozen=True)
class PoolSpec:
    """One pool of a disaggregated deployment: its name, role ("prefill" | "decode"), the PROFILES entry of its
    engine (or an engine profile object: the test harness's), its chips (consecutive, in pool order from the service's first core) and the fields its engine profile
    overrides (dataclasses.replace)."""
    name: str
    role: str
    base: str
    chips: int
    overrides: tuple = ()


@dataclass(frozen=True)
class AgentXPD16Profile:
    """The qwen-agentx-pd16 P/D deployment (plan 57): prefill pools hand each request's KV / state / first token to the
    decode pool through host arenas (service/pd_runtime.py, pd_arena.py). Not an engine profile: every pool runs its
    own engine profile (`pool_profiles`: the base entry + overrides, resolved when the service starts, so a missing
    base fails the launch, not the import). /config: the shared contract keys with the deployment's values (chips 16,
    cores 64, max_context 262144, MTP k 2 at the frozen AL 2.06) and `pools` (the task's pool audit).

    Pool overrides: the prefill pools' host KV tier PD_HOST_KV_GIB (21) GiB per rank (32 x 22.5 GB = 722 GB; job 224's
    16 GiB tiers were full at its 1,115.7 GB private peak, so the peak scales by 34.4 GB per GiB: ~1,320 GB at 21,
    under the task's 1,400 GB host-private cap with pd16_job's 1,370 GB memory guard; the session's home between
    turns). The decode pool is PD_DECODE_8C as it is (context buckets up to the contract's 262,144; its per-chip pool
    holds 1.18 M tokens = B8 x 131k, so at most 4 requests per chip at full 262k depth: pd_decode_sched admits by
    reserved KV blocks, not by slots). Hand-off arenas: one per TP rank t of `arena_bytes` (20 GB; sparse memfds of
    the supervisor; pages committed on first write)."""
    agentx: ClassVar[bool] = True
    pd: ClassVar[bool] = True
    model: ClassVar[str] = FP8_MODEL

    name: str
    pool_specs: tuple
    bench_concurrency: int = 144
    draft_tokens: int = 2
    mtp_al: float = 2.06
    # 20 GB per TP rank's arena (Job D, was 48 GiB): j243's high water was 19,162 units x 452,608 B = 8.7 GB, so >= 2x
    # that for spilled exports holding records longer; the RAM guard subtracts the arenas at full size, so 126 GB
    # less (4 x 31.5) is +3.9 GB of host tier per prefill rank. A refused extent backpressures (the router's backlog).
    arena_bytes: int = 20 * 10**9
    first_token: str = "decode"   # y1 streams at decode admission ("prefill": at prefill end; an A/B knob)
    replicas: int = 1
    # NUMA placement (numa_place, plan 57 Job E): each rank on its Neuron device's node (CPUs + MPOL_PREFERRED: no
    # NUMA-balancing hint faults), arena halves bound to the prefill pools' nodes and prefaulted before serving.
    # FLASHNEXT_NUMA_PLACE=0 turns it off for an A/B.
    numa_place: bool = True
    # Optional disjoint per-role CPU split on shared NUMA nodes (numa_place.SPLIT_ROLES_ENV; Track A): gives decode
    # and prefill separate physical/SMT cores so prefill host work never preempts decode ranks.
    numa_split_roles: bool = False
    # the decode ranks' share of a shared node's CPUs under numa_split_roles (numa_place.decode_cpu_frac;
    # FLASHNEXT_NUMA_DECODE_CPU_FRAC overrides): None keeps numa_place.DEFAULT_DECODE_CPU_FRAC (1/3)
    numa_decode_cpu_frac: float | None = None
    # the RAM guard's reserve for serving-time growth (host_budget.guard_params; FLASHNEXT_HOST_RESERVE_GB overrides):
    # None keeps host_budget.RESERVE_GB; AGENTX_PD16 95 GB (plan 67: j243's growth 82-90 GB plus the bigger tier's
    # +2.6 GB of host-trie nodes)
    host_reserve_gb: float | None = None
    # plan 67: glibc malloc policy of every rank process (host_budget.malloc_policy: GLIBC_TUNABLES from the spawn,
    # gc + malloc_trim after each warm-up shape); None: glibc's defaults (a dynamic threshold, 8 arenas per CPU)
    malloc_arena_max: int | None = None
    malloc_mmap_threshold: int | None = None
    # plan 164: the policy's glibc trim threshold (host_budget.trim_threshold_mode; FLASHNEXT_MALLOC_TRIM_THRESHOLD
    # overrides): "B" bytes at the ranks' exec, "late:B" set after the RAM guard (the served deployment's: 8 MiB)
    malloc_trim_threshold: str | None = None
    # plan 116: the supervisor's collector at ready (supervisor.freeze_for_serving: start-up's heap frozen, CPython's
    # generation-2 threshold set to this; FLASHNEXT_SUPERVISOR_GC overrides): None keeps CPython's collector as is
    supervisor_gc: int | None = None
    # the router's placement of new requests (pd_runtime.ROUTER_PLACEMENTS): "hint" (main's: the pool of the deepest
    # hinted prefix, else the fewest queued prompt tokens) or "cost" (the 200M deployments', PD_200M_ROUTER: the least
    # queued uncached tokens plus the prompt's own past the pool's hinted prefix)
    router_placement: str = "hint"
    # the router's idle-prefill-pool watchdog (pd_runtime.PDRouter.check): seconds a live prefill pool may make no
    # step while unpinned requests wait for it before the service fails (0: off, main's; PD_200M_ROUTER: 60)
    idle_pool_s: float = 0.0
    # The rank processes' switches (RANK_ENV: exported at spawn; None leaves the variable unset, the code default):
    # - announce: when the router announces a request to the decode pool (protocol.ANNOUNCE_MODES; the router takes
    #   the field, the decode leader its variable);
    # - async_handoff: imports in rounds inside the decode steps, exports read back inside the next prefill step;
    # - async_restore: the prefill pools' host-tier restores issued in the steps' launch pieces (plan 62);
    # - gc_sync: (prefill, decode) executed steps between synchronized full collections (pd_rank.SyncGc);
    # - stats_period_s: (prefill, decode) seconds between the pool leaders' statistics emits (plan 116);
    # - ple_resident: the PLE table's residency ("populate" | "lock"; engine.py);
    # - rank_threads: torch's intra-op threads per rank (launch.py: 4);
    # - inbox_reader: the pool leaders drain their record inboxes with a reader thread (inbox.LeaderInbox, plan 97);
    # - native_trie: plan 114's native tries, ("dec",) the decode pool's retention tries and ("tier",) the prefill
    #   pools' prefix caches and host tiers (native_trie.py, native_tier.py: built at the rank's start; a host that
    #   cannot build them serves the exact Python ones);
    # - shm_ring: plan 121's shared-memory ring for each pool's ("exchange",) record exchange and ("agree",) export
    #   agree, and its ctypes binding ("cdll": every ring call releases the GIL) (shm_ring.py; the supervisor creates
    #   the rings for these parts; a pool that cannot use its ring runs on Gloo);
    # - exch_hdr_np: plan 121's numpy view of the record exchange's header (replica.header_view);
    # - ple_native: plan 141, the decode chain's host PLE rows by the native embed (engine/ple_native.py: built and
    #   self-tested at the decode ranks' start; a host that cannot build it refuses to serve);
    # - own_first: plan 141, the decode lookahead loop's own-group-first read-back (Engine._own_first; its host and
    #   device self-tests at the decode ranks' start);
    # - vma_split_mb: plan 164, the long-lived shared mappings (arenas, prompt slab, PLE table shards) in VMA pieces
    #   of this many MiB (vma_split.py; the supervisor's own mappings take it as a parameter);
    # - host_relink / host_relink_verify_every: plan 167, a snapshot's new nodes link the live host copies of its
    #   request's own evicted entries' blocks (prefix_cache "Relink"), and every Nth relink a byte-compared sample
    #   (with the host census, FLASHNEXT_HOST_CENSUS, a job's diagnostic).
    announce: str | None = None
    async_handoff: bool | None = None
    async_restore: bool | None = None
    gc_sync: tuple | None = None
    stats_period_s: tuple | None = None
    ple_resident: str | None = None
    rank_threads: int | None = None
    inbox_reader: bool | None = None
    native_trie: tuple | None = None
    shm_ring: tuple | None = None
    exch_hdr_np: bool | None = None
    ple_native: bool | None = None
    own_first: bool | None = None
    vma_split_mb: int | None = None
    host_relink: bool | None = None
    host_relink_verify_every: int | None = None
    # plan 105: the frontend appends each chat record's block hashes ("ph", which its tokenizer thread computes anyway);
    # the router places with them and the prefill ranks take them as the prompts' prefix hashes (decision-equal: without
    # them each computes its own)
    record_hashes: bool = False
    # The supervisor's host paths (its consumers take the fields; their variables override them; None: off):
    # - prompt_slab: plan 121's prompt slab, prompts by reference (prompt_slab.py; FLASHNEXT_PROMPT_SLAB);
    # - tokenize_memo: plan 142's exact memoized chat tokenization in the frontend (tokenize_memo.py;
    #   FLASHNEXT_TOKENIZE_MEMO).
    prompt_slab: bool | None = None
    tokenize_memo: bool | None = None

    def rank_env(self) -> dict:
        """RANK_ENV's variables for the fields this profile sets."""
        return {k: env_value(getattr(self, f)) for f, k in RANK_ENV if getattr(self, f) is not None}

    # ------------------------------------------------------------------------------------------ pools
    def pool_profiles(self) -> list:
        """[(PoolSpec, engine profile)] in pool order; raises KeyError naming a missing base profile."""
        out = []
        for ps in self.pool_specs:
            if isinstance(ps.base, str) and ps.base not in PROFILES:
                raise KeyError(f"{self.name}: pool {ps.name} needs engine profile {ps.base}, absent from this "
                               f"checkout (PROFILES: {sorted(PROFILES)})")
            base = PROFILES[ps.base] if isinstance(ps.base, str) else ps.base
            prof = replace(base, name=f"{base.name}@{self.name}.{ps.name}", **dict(ps.overrides))
            assert prof.world == CORES_PER_CHIP * ps.chips, (ps, prof.world)
            out.append((ps, prof))
        return out

    def pool_profile(self, role: str):
        """The engine profile of the first pool of `role`."""
        return next(p for ps, p in self.pool_profiles() if ps.role == role)

    @property
    def chips(self) -> int:
        return sum(ps.chips for ps in self.pool_specs)

    @property
    def world(self) -> int:
        return CORES_PER_CHIP * self.chips

    def groups(self, env=None) -> list[dict]:
        """The engine groups the supervisor spawns: per pool its name, role, engine profile, world and cores (pool k on
        the next run of its world's cores of the service's cores, `service_cores`)."""
        cores = service_cores(self.world, env)
        out, at = [], 0
        for ps, prof in self.pool_profiles():
            mine = tuple(cores[at:at + prof.world])
            at += prof.world
            out.append(dict(name=ps.name, role=ps.role, profile=prof, world=prof.world, cores=mine,
                            chips=sorted({c // CORES_PER_CHIP for c in mine})))
        return out

    def pools(self, env=None) -> list[dict]:
        """/config `pools` (the qwen-agentx-pd16 pool audit): one instance per pool."""
        out = []
        for g in self.groups(env):
            p = g["profile"]
            out.append(dict(name=g["name"], role=g["role"], chips=g["chips"], world=g["world"], instances=1,
                            engine=p.name, tp=p.attn_tp, dp=p.attn_dp, ep=p.moe_ep, kv_shards=p.kv_shards,
                            max_num_seqs=p.max_num_seqs, kv_tokens_per_group=p.kv_tokens_per_group,
                            host_kv_bytes=p.host_kv_bytes, draft_tokens=p.draft_tokens, sample_k=p.sample_k,
                            prefill_buckets=list(p.prefill_buckets), decode_buckets=list(p.decode_buckets),
                            context_buckets=list(p.context_buckets)))
        return out

    # ------------------------------------------------------------------------------------------ serving surface
    @property
    def warmup_stall_s(self) -> float:
        return max(p.warmup_stall_s for _, p in self.pool_profiles())

    @property
    def model_dir(self) -> str:
        return FP8_MODEL_DIR

    @property
    def max_context(self) -> int:
        """The longest request every pool can hold (prefill: prompt; decode: prompt + output + MTP rows)."""
        return min(p.max_context for _, p in self.pool_profiles())

    @property
    def sample_k(self) -> int:
        """Exact sampling holds for top_k <= the smallest pool head's sample_k (the prefill samples y1, decode the
        rest)."""
        return min(p.sample_k for _, p in self.pool_profiles())

    @property
    def kv_shards(self) -> int:
        return self.pool_profile("decode").kv_shards

    @property
    def kv_tokens_per_group(self) -> int:
        return self.pool_profile("decode").kv_tokens_per_group

    def context_error(self, prompt_len: int, max_new: int) -> str | None:
        need = prompt_len + max_new + self.draft_tokens + 1
        if need > self.max_context:
            return (f"prompt tokens ({prompt_len}) + max_new_tokens ({max_new}) + {self.draft_tokens + 1} "
                    f"= {need} exceeds the {self.max_context}-token context")
        return None

    def config_json(self) -> dict:
        from . import pd_arena

        pre, dec = self.pool_profile("prefill"), self.pool_profile("decode")
        arena_b = pd_arena.arena_bytes(self) if os.environ.get(pd_arena.ARENA_ENV) else self.arena_bytes
        return dict(
            profile=self.name, model=self.model, layers=LAYERS, weight_dtype="fp8-checkpoint", activation_dtype="bf16",
            kv_dtype=dec.kv_dtype, gdn_state_dtype=dec.gdn_ssm_dtype, ple_table="host", chips=self.chips,
            cores=self.world,
            replicas=self.replicas, max_context=self.max_context, bench_concurrency=self.bench_concurrency,
            prefix_cache=True, block_size=BLOCK_SIZE, tp=dec.attn_tp, dp=dec.attn_dp, ep=dec.moe_ep,
            kv_shards=dec.kv_shards, prefill_buckets=list(pre.prefill_buckets),
            decode_buckets=list(dec.decode_buckets), context_buckets=list(dec.context_buckets),
            max_num_seqs=dec.max_num_seqs, kv_tokens_per_group=dec.kv_tokens_per_group,
            sample_top_k_max=self.sample_k, draft_tokens=self.draft_tokens, mtp_draft_tokens=self.draft_tokens,
            mtp_al=self.mtp_al, disaggregated=True, first_token=self.first_token, arena_bytes=arena_b,
            pools=self.pools())


# PD_DECODE_8C's decode buckets (max_num_seqs follows the largest): the one-line B10 switch of plan 57 job C. (8, 10)
# serves B10 while a chip holds 9-10 requests; (8,) is job A's B8 (j221: the B10 block region hit neuronx-cc INTERNAL,
# so B10 ships only with a variant proven to compile)
PD_DECODE_BUCKETS = (8,)  # B10 out (j230: 148 ms per step at 131k vs B8's 70.5)
# Job G's decode-batch switch (plan 65 ported onto Job F): B16 per chip (48 verify rows, T = 384) next to B8, on the v2
# decode MoE (round 1 is self-tested only to T = 256), plan 65's fused QSA front at 48 rows and G1 at B16. Off by
# default (AGENTX_PD16 serves B8) until a device run passes the decode self-test at (2, 262144, 48, 27500) and times
# the B8 / B16 steps (j293, plan 73 on the plan 65 branch at 24,000 blocks: 131k block chain 67.4 ms at B8, 88.8 ms
# at B16, i.e. 16 vs 8 requests per chip for +32% step time).
PD_DECODE_B16_BUCKETS = (8, 16)
PROFILES = {
    "A": Profile("A", attn_dp=8, attn_tp=4, max_batch_tokens=512, prefill_buckets=(128, 256, 512), draft_tokens=1),
    "B": Profile("B", attn_dp=4, attn_tp=8, max_batch_tokens=1024, prefill_buckets=(128, 256, 512, 1024),
                 draft_tokens=0),
    "X": AgentXProfile("X", attn_dp=4, attn_tp=8, max_batch_tokens=2048, prefill_buckets=(128, 512, 2048),
                       draft_tokens=0, decode_buckets=(1, 4, 8),
                       context_buckets=(2048, 16384, 65536, 131072, 262144), num_blocks=8193, num_slots=32,
                       kv_shards=4, snapshot_bank=48, sample_k=64, max_num_seqs=8,
                       big_prefill={2048: (2048, 16384, 65536)}),
    # One 2-chip replica (8 ranks) at C16: sizing in the class docstring of AgentXFP8Profile and neuron/README.md.
    "AGENTX_2CHIP": AgentXFP8Profile(
        "AGENTX_2CHIP", attn_dp=1, attn_tp=8, max_batch_tokens=1024, prefill_buckets=(512, 1024),
        draft_tokens=0, decode_buckets=(4, 8, 16), context_buckets=(16384, 65536, 131072, 262144),
        num_blocks=11777, num_slots=24, kv_shards=4, snapshot_bank=24, sample_k=64, max_num_seqs=16,
        moe_ep=8, granularity="layer", dp_mode="replicate", tp_collective="reduce_scatter_all_gather", world=8,
        replicas=1, chips=2, bench_concurrency=16, big_prefill={1024: (16384, 65536, 131072)},
        host_kv_bytes=8 << 30, prefill_wait_lag=4),
    # The 4-chip prefill engine of the disaggregated P/D layout (plan 48), 16 ranks: sizing in PDPrefillProfile.
    "PD_PREFILL_4C": PDPrefillProfile(
        "PD_PREFILL_4C", attn_dp=4, attn_tp=4, max_batch_tokens=8192, prefill_buckets=(2048,), draft_tokens=0,
        decode_buckets=(4,), context_buckets=(16384, 65536, 131072, 262144), num_blocks=8193, num_slots=16,
        kv_shards=2, snapshot_bank=0, sample_k=0, max_num_seqs=16, moe_ep=16, granularity="layer", dp_mode="split",
        tp_collective="reduce_scatter_all_gather", moe_dispatch="all_gather", world=16, replicas=1, chips=4,
        bench_concurrency=0, host_kv_bytes=0, prefill_wait_lag=4),
    # The 8-chip decode engine of the disaggregated P/D layout (plan 56), 32 ranks: sizing in PDDecodeProfile.
    "PD_DECODE_8C": PDDecodeProfile(
        "PD_DECODE_8C", attn_dp=8, attn_tp=4, max_batch_tokens=512, prefill_buckets=(512,), draft_tokens=2,
        decode_buckets=PD_DECODE_BUCKETS, context_buckets=(16384, 65536, 131072, 262144), num_blocks=27500,
        num_slots=32, kv_shards=2, snapshot_bank=0, sample_k=20, max_num_seqs=max(PD_DECODE_BUCKETS), moe_ep=32,
        granularity="layer",
        decode_granularity="block", dp_mode="split", tp_collective="all_reduce", moe_dispatch="all_gather", world=32,
        replicas=1, chips=8, bench_concurrency=0, host_kv_bytes=0, prefill_wait_lag=4),
}
# The 200M kernel set (neuron/engine/config.py describes each key; origin/main's profiles keep main's): the HC, LM head
# and QSA projection / ring choices of every 200M pool, prefill and decode (PDPrefillProfile.prefill_impls,
# PDDecodeProfile.decode_impls) ...
PD_200M_MODEL_IMPLS = (("hc_mix", "nki_fused_v3"), ("lm_head_argmax", "nki_wt"), ("qsa_proj", "packed"),
                       ("qsa_ring_gather", "2idx"))
# ... and the 200M decode pools' QSA decode: the V4 fused front on the contiguous comp_slot pools with the Q3.2_fast
# attention, the fused post-projection write and the fused merge + gate back (ag1_gate; the served pool's a2a_gate_wt)
PD_DECODE_200M_IMPLS = PD_200M_MODEL_IMPLS + (("qsa_decode_scores", "fused_pd_v4"), ("qsa_decode_attn", "nki_fast"),
                                              ("qsa_decode_write", "fused"), ("qsa_decode_back", "ag1_gate"))
# Job G's B16 decode engine (PD_DECODE_B16_BUCKETS): the same pool and knobs, buckets (8, 16), the v2 decode MoE, the
# campaign's G1 ("g1": B03-tagged launches, chunked above g1_max_batch) and the 200M decode kernel set, which every
# 200M decode pool derives from.
PROFILES["PD_DECODE_8C_B16"] = replace(PROFILES["PD_DECODE_8C"], name="PD_DECODE_8C_B16",
                                       decode_buckets=PD_DECODE_B16_BUCKETS, max_num_seqs=max(PD_DECODE_B16_BUCKETS),
                                       decode_moe="fused_decode_v2", gdn_g1_variant="g1",
                                       decode_impls=PD_DECODE_200M_IMPLS)
# Plan 86's served-form decode MoE on Job G's B16 engine (off by default: no deployment names it): one v2g launch per
# MoE block (fill + v2's routed sum with hot-expert overflow trips + the shared slice + the bf16 add) instead of v2's
# launch with its XLA glue; j304: -102.5 us per launch at T 384 on typical routes, -208.3 on hot ones. Its startup
# self-test (decode_pd.fused_self_test v2g) checks it against v2 on the device at every decode row count.
PROFILES["PD_DECODE_8C_B16_V2G"] = replace(PROFILES["PD_DECODE_8C_B16"], name="PD_DECODE_8C_B16_V2G",
                                           decode_moe="fused_decode_v2g")
# Track 1B: P68 decode lookahead + deeper MTP (K=3) + B24 decode engines (opt-in profiles).
# - PD_DECODE_8C_B16_V2G_LA: B16 v2g + P68 block-chain decode lookahead (j301 proved zero chain bug; -12..-17 ms gap).
# - PD_DECODE_8C_B16_V2G_K3: B16 K=3 (L=4) golden sweet spot: rows=64 (1 QSA front/attn launch), T=512 (1 v2g launch),
#   W6*B=112<=128 (1 GDN G1 launch), ring_width(3)=8 (zero extra KV HBM vs K=2), golden AL=2.32.
# - PD_DECODE_8C_B24_V2G_K3: SINGLE-LAUNCH v2g MoE (T=768 <= MAX_T=1024, loads local FP8 experts ONCE per layer) and
#   SINGLE-LAUNCH QSA front (R=96 <= 128), 2x G1 GDN (12+12), num_slots=48.
PROFILES["PD_DECODE_8C_B16_V2G_LA"] = replace(
    PROFILES["PD_DECODE_8C_B16_V2G"], name="PD_DECODE_8C_B16_V2G_LA", decode_chain="block")
PROFILES["PD_DECODE_8C_B16_V2G_K3"] = replace(
    PROFILES["PD_DECODE_8C_B16_V2G_LA"], name="PD_DECODE_8C_B16_V2G_K3", draft_tokens=3)
PROFILES["PD_DECODE_8C_B24_V2G_K3"] = replace(
    PROFILES["PD_DECODE_8C_B16_V2G_K3"], name="PD_DECODE_8C_B24_V2G_K3",
    decode_buckets=(12, 24), max_num_seqs=24, num_slots=48)
# The same engine for the P/D runtime (plan 57): y1 sampled on device, the MTP layer's KV and d1 in the hand-off.
PROFILES["PD_PREFILL_4C_MTP"] = replace(PROFILES["PD_PREFILL_4C"], name="PD_PREFILL_4C_MTP", sample_k=64,
                                        mtp_export=True)
# The qwen-agentx-pd16 base: the AGENTX_2CHIP replica x 8 on the whole node behind one frontend at C144 (18 sessions
# per replica against max_num_seqs 16: the rest queue at their replica).
PROFILES["AGENTX_PD16_COLOC"] = node_of(PROFILES["AGENTX_2CHIP"], "AGENTX_PD16_COLOC", replicas=8,
                                        bench_concurrency=144)
# The disaggregated deployment (plan 57; AgentXPD16Profile): 2 x 4-chip prefill + 8-chip decode at C144.
PD_HOST_KV_GIB = 21  # the prefill pools' host KV tier per rank (plan 57 job C; job 224: 16)
# plan 62: the tiers' arena reservation; the supervisor's RAM guard (host_budget.py) sets the serving cap within it at
# ready from the measured private memory (PD_HOST_KV_GIB until then, and with FLASHNEXT_HOST_GUARD=0)
PD_HOST_RESERVE_GIB = 32
# host units without the raw-key ring rows (EngineConfig.host_kv_raw False: 452,608 instead of 465,920 B per block, 2.9%
# more units in the same bytes; restores start at 32-aligned depths, so no restored ring row is ever read)
PD_HOST_TIER = (("host_kv_bytes", PD_HOST_KV_GIB << 30), ("host_kv_reserve_bytes", PD_HOST_RESERVE_GIB << 30),
                ("host_kv_raw", False))
PROFILES["AGENTX_PD16"] = AgentXPD16Profile(
    "AGENTX_PD16",
    pool_specs=(PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP", 4, PD_HOST_TIER),
                PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP", 4, PD_HOST_TIER),
                PoolSpec("decode", "decode", "PD_DECODE_8C", 8)),
    bench_concurrency=144, host_reserve_gb=95.0, malloc_arena_max=4, malloc_mmap_threshold=4 << 20)
# plan 76: the prefill pools take main snapshots only. j258: 3,885 of 7,318 snapshots were near-end (6 device
# restores), holding state slots while 449 snapshots were skipped for want of one; ~3,500 of them spilled a 29.6 MB
# state per rank to the host (~415 GB of D2H). Its replay (sim_attr replay3) without them: host-tier D2H -18 to -25%
# (2,189 -> 1,788 GB per hour at j258's tier); cache read +0.5 pt at j258's tier, +0.2 / -0.5 pt (seeds 42 / 43) at
# plan 71's x1.34 tier, where tok/s/chip is +0.7 / +0.6%
PD_PREFILL_SNAPSHOTS = (("near_end", ()),)
# The 200M prefill kernel set (PDPrefillProfile.prefill_impls over neuron/engine/config.py's PD_PREFILL_IMPLS; the
# kernels are described there): the 200M HC / LM head / QSA projection and ring set (PD_200M_MODEL_IMPLS, every FP8 KV
# prefill pool's), QSA prefill V2.7's front and union back, the v24 prefill MoE with plan 134's v26_p2_m4 experts
# kernel and the fused GDN prefill. E2E11b j754 and E2E12 served it.
PD_PREFILL_200M_IMPLS = PD_200M_MODEL_IMPLS + (
    ("qsa_front", "chunk_v27"), ("qsa_back", "chunk_v27"), ("qsa_prefill_attn", "union_v27"),
    ("moe_routed", "fp8_prefill_v24"), ("gdn_prefill", "nki_wy_fused"))
# The 200M prefill pools' window prefill modes (PDPrefillProfile fields, EngineConfig's of the same names: described
# in neuron/engine/config.py), set on every FP8 KV prefill pool: plan 81's front-only MTP step, the MTP step's split
# QSA back at the 262,144 bucket, plan 62 (g)'s union pad-row mask (j291) and the batched window PLE post. Main's
# prefill pools (PD_PREFILL_4C, PD_PREFILL_4C_MTP) keep them off and with them main's programs.
PD_PREFILL_200M_MODES = dict(mtp_front_only=True, mtp_split_back=True, union_pad_rows=True, ple_window_batch=True)
# The ancestor-state prune (host_prune) stays off here: on top of near_end=() it added +0.7 pt of cache read at j258's
# tier (seed 42) but +0.1 / -0.25 pt at plan 71's x1.34 tier (seeds 42 / 43); the field host_prune turns it on
# Plan 57 Job F (j299), the base of the deployments below (AGENTX_PD16 keeps Job E's sizing): plan 76's prefill
# snapshots, hand-off arenas 4 x 28 GB (Job E: 20; FLASHNEXT_PD_ARENA_GB overrides) and the RAM guard's reserve
# 95 -> 63 GB, so the tier per rank is unchanged (the guard subtracts the arenas at full size: +32 GB of arenas,
# -32 GB of reserve). j288 (arenas 4 x 20 GB) peaked at 97.7% of an arena (19.53 GB) with 372 refusals and 386
# requests backlogged (p90 23.5 s), while the decode pool was slot-bound (B8 full on 7-8 of 8 chips). Its private
# peak, 1,330.9 GB at the run's end, was 247.4 at ready + 80.0 arenas + 917.5 tier + 86.0 of growth against the
# 95 GB reserve. Plan 78 (HostTier._log, d73b398) frees ~1.7 GiB per prefill rank by the end (~58 GB), which leaves
# ~28 GB of growth; at Job F's ~1.25x request rate ~35 GB. Peak = 1,340 - 63 + 35 = ~1,312 GB, below the guard's
# 1,340 bound and the 1,360 kill line. If plan 78 did not hold on device, the peak would be ~1,383 GB: the job's
# memory samples (private bytes per interval) show that climb long before the end.
PD16_JOB_F = replace(
    PROFILES["AGENTX_PD16"], name="AGENTX_PD16_JOB_F",
    pool_specs=(PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP", 4, PD_HOST_TIER + PD_PREFILL_SNAPSHOTS),
                PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP", 4, PD_HOST_TIER + PD_PREFILL_SNAPSHOTS),
                PoolSpec("decode", "decode", "PD_DECODE_8C", 8)),
    host_reserve_gb=63.0, arena_bytes=28 * 10**9)
# Job G's decode-batch switch (off by default: AGENTX_PD16 is B8): the same deployment with the B16 decode pool.
PROFILES["AGENTX_PD16_B16"] = replace(
    PD16_JOB_F, name="AGENTX_PD16_B16",
    pool_specs=tuple(replace(ps, base="PD_DECODE_8C_B16") if ps.role == "decode" else ps
                     for ps in PD16_JOB_F.pool_specs))
# Plan 86 stage 2's hook (off by default): the same deployment with the v2g decode MoE, registered only when its decode
# profile PD_DECODE_8C_B16_V2G exists (kernel/qwen-moe-v2g-s2 merged after its device GO); pd16_job --decode-moe v2g
# serves it. Its decode self-test shape is B16's: v2g changes the MoE launch, not the QSA decode kernels.
if "PD_DECODE_8C_B16_V2G" in PROFILES:
    PROFILES["AGENTX_PD16_B16_V2G"] = replace(
        PD16_JOB_F, name="AGENTX_PD16_B16_V2G",
        pool_specs=tuple(replace(ps, base="PD_DECODE_8C_B16_V2G") if ps.role == "decode" else ps
                         for ps in PD16_JOB_F.pool_specs))
    # Track 1A (SemiAnalysis InferenceX FP8 KV + FP8 indexer keys + BF16 GDN SSM state):
    # - Prefill HBM: 16,000 blocks x 239,616 B = 3.834 GB KV + 16 x 14.16 MB = 0.227 GB SSM = 4.060 GB (vs baseline
    #   4.270 GB: -210 MB HBM, 1.95x device KV = 1.024M tok/chip); HostTier (host_kv_raw=False): 226,304 B/block = exact
    #   2.000x host block capacity in the same host RAM + 1.916x smaller GDN/PLE state snapshots.
    # - Decode HBM: 52,000 blocks x 252,928 B = 13.152 GB KV + 32 x 14.16 MB = 0.453 GB SSM = 13.605 GB (vs baseline
    #   14.085 GB: -480 MB HBM, 1.89x decode KV = 3.328M tok/chip, unlocking B24/B32 headroom).
    PROFILES["PD_PREFILL_4C_MTP_FP8KV"] = replace(
        PROFILES["PD_PREFILL_4C_MTP"], name="PD_PREFILL_4C_MTP_FP8KV",
        num_blocks=16000, kv_dtype="fp8", comp_dtype="fp8", gdn_ssm_dtype="bf16", prefill_impls=PD_200M_MODEL_IMPLS,
        **PD_PREFILL_200M_MODES)
    PROFILES["PD_DECODE_8C_B16_V2G_FP8KV"] = replace(
        PROFILES["PD_DECODE_8C_B16_V2G"], name="PD_DECODE_8C_B16_V2G_FP8KV",
        num_blocks=52000, kv_dtype="fp8", comp_dtype="fp8", gdn_ssm_dtype="bf16")
    PROFILES["AGENTX_PD16_B16_V2G_FP8KV"] = replace(
        PROFILES["AGENTX_PD16_B16_V2G"], name="AGENTX_PD16_B16_V2G_FP8KV",
        pool_specs=(
            PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP_FP8KV", 4, PD_HOST_TIER + PD_PREFILL_SNAPSHOTS),
            PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP_FP8KV", 4, PD_HOST_TIER + PD_PREFILL_SNAPSHOTS),
            PoolSpec("decode", "decode", "PD_DECODE_8C_B16_V2G_FP8KV", 8),
        ))
    # Track 1B deployment profiles (all opt-in; AGENTX_PD16 / _B16 / _B16_V2G remain unchanged).
    PROFILES["AGENTX_PD16_B16_V2G_LA"] = replace(
        PD16_JOB_F, name="AGENTX_PD16_B16_V2G_LA",
        pool_specs=tuple(replace(ps, base="PD_DECODE_8C_B16_V2G_LA") if ps.role == "decode" else ps
                         for ps in PD16_JOB_F.pool_specs))
    PROFILES["AGENTX_PD16_B16_V2G_K3"] = replace(
        PD16_JOB_F, name="AGENTX_PD16_B16_V2G_K3",
        draft_tokens=3, mtp_al=2.32, bench_concurrency=256,
        pool_specs=tuple(replace(ps, base="PD_DECODE_8C_B16_V2G_K3") if ps.role == "decode" else ps
                         for ps in PD16_JOB_F.pool_specs))
    PROFILES["AGENTX_PD16_B24_V2G_K3"] = replace(
        PD16_JOB_F, name="AGENTX_PD16_B24_V2G_K3",
        draft_tokens=3, mtp_al=2.32, bench_concurrency=320,
        pool_specs=tuple(replace(ps, base="PD_DECODE_8C_B24_V2G_K3") if ps.role == "decode" else ps
                         for ps in PD16_JOB_F.pool_specs))
    # Integrated 200M tok/$ campaign profiles (Track 1A FP8 KV/comp + BF16 GDN SSM x Track 1B B16/B24 K=2/3 + P68 LA;
    # prefill uses PD_PREFILL_4C_MTP_FP8KV).
    PROFILES["PD_DECODE_8C_B16_V2G_K2_FP8KV_LA"] = replace(
        PROFILES["PD_DECODE_8C_B16_V2G_FP8KV"], name="PD_DECODE_8C_B16_V2G_K2_FP8KV_LA",
        draft_tokens=2, decode_chain="block", gdn_g1_variant="d2h9_ring8", ple_tp_shard=True)
    PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"] = replace(
        PROFILES["PD_DECODE_8C_B16_V2G_FP8KV"], name="PD_DECODE_8C_B16_V2G_K3_FP8KV_LA",
        draft_tokens=3, decode_chain="block", gdn_g1_variant="d2h9_ring8", ple_tp_shard=True)
    PROFILES["PD_DECODE_8C_B24_V2G_K2_FP8KV_LA"] = replace(
        PROFILES["PD_DECODE_8C_B16_V2G_K2_FP8KV_LA"], name="PD_DECODE_8C_B24_V2G_K2_FP8KV_LA",
        decode_buckets=(12, 24), max_num_seqs=24, num_slots=48, num_blocks=48000)
    # The served 200M decode pool (E2E12's): B24 K=3 on the bucket ladder (16, 24) with plan 100's occupancy-matched
    # decode rungs (decode_rungs.py: the pool steps at B16 while its largest group holds <= 16 requests), the async
    # hand-off importing 4 chunks per chip and step, and E2E11b j754's decode switches: the block12_fast0 chain with
    # the compacted MTP pass 1, direct AOT dispatch, msgspec record parsing, the zero-spill streamed G1 in one launch
    # per layer at both rungs (d2h10_stream: gdn_layer.G1_SINGLE_LAUNCH_VARIANTS), the a2a merge + gate decode back
    # (a2a_gate_wt) and plan 106's K_F rank split (j754 and E2E12 j766 set the last three in their launch
    # environment).
    PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"] = replace(
        PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"], name="PD_DECODE_8C_B24_V2G_K3_FP8KV_LA",
        decode_buckets=(16, 24), max_num_seqs=24, num_slots=48, num_blocks=48000, decode_rungs=True,
        import_chunks_per_step=4, decode_chain="block12_fast0", mtp_p1_compact=True, direct_aot=True,
        record_msgspec=True, gdn_g1_variant="d2h10_stream",
        decode_impls=tuple(dict(PD_DECODE_200M_IMPLS, qsa_decode_back="a2a_gate_wt", qsa_front_split="rank").items()))
    # agy C11 (b8f0cddf): the 200M prefill pools place a subagent on its pure token-prefix KV path and snapshot its
    # branch point (agentx_scheduler.branch_snapshot_of); every other profile keeps main's placement and snapshots
    PD_BRANCH_SNAPSHOTS = (("branch_snapshot", True),)
    PD_200M_SNAPSHOTS = PD_PREFILL_SNAPSHOTS + PD_BRANCH_SNAPSHOTS
    _PREFILL_FP8KV_POOLS = (
        PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP_FP8KV", 4, PD_HOST_TIER + PD_200M_SNAPSHOTS),
        PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP_FP8KV", 4, PD_HOST_TIER + PD_200M_SNAPSHOTS),
    )
    # a252f6bc's router, its only one, on every 200M deployment (E2E11b j754's FLASHNEXT_PD_IDLE_POOL_S=60 and
    # _ROUTER_MIN_HINT_TOKENS=1024, now pd_runtime.ROUTER_MIN_HINT_TOKENS): the cost placement and the 60 s
    # idle-prefill-pool watchdog. Main's AGENTX_PD16 and the deployments derived from it keep main's hint placement,
    # without a watchdog
    PD_200M_ROUTER = dict(router_placement="cost", idle_pool_s=60.0)
    PROFILES["AGENTX_PD16_200M_B16_K2"] = replace(
        PROFILES["AGENTX_PD16_B16_V2G_FP8KV"], name="AGENTX_PD16_200M_B16_K2",
        draft_tokens=2, mtp_al=2.06, bench_concurrency=256, **PD_200M_ROUTER,
        pool_specs=_PREFILL_FP8KV_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B16_V2G_K2_FP8KV_LA", 8),))
    PROFILES["AGENTX_PD16_200M_B16_K3"] = replace(
        PROFILES["AGENTX_PD16_B16_V2G_FP8KV"], name="AGENTX_PD16_200M_B16_K3",
        draft_tokens=3, mtp_al=2.32, bench_concurrency=256, **PD_200M_ROUTER,
        pool_specs=_PREFILL_FP8KV_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA", 8),))
    PROFILES["AGENTX_PD16_200M_B24_K2"] = replace(
        PROFILES["AGENTX_PD16_B16_V2G_FP8KV"], name="AGENTX_PD16_200M_B24_K2",
        draft_tokens=2, mtp_al=2.06, bench_concurrency=256, **PD_200M_ROUTER,
        pool_specs=_PREFILL_FP8KV_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B24_V2G_K2_FP8KV_LA", 8),))
    PROFILES["AGENTX_PD16_200M_B24_K3"] = replace(
        PROFILES["AGENTX_PD16_B16_V2G_FP8KV"], name="AGENTX_PD16_200M_B24_K3",
        draft_tokens=3, mtp_al=2.32, bench_concurrency=256, **PD_200M_ROUTER,
        pool_specs=_PREFILL_FP8KV_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 8),))
    # Track A (j506 prefill-cache + 1x8P unified prefill + host RAM reallocation + NUMA CPU split):
    # - Prefill HBM (j506 measured 17.07 GB / 24.6 GB cap -> 7.53 GB unused on 2x4P, ~11.1 GB on 1x8P EP32):
    #   * PD_PREFILL_4C_MTP_FP8KV_V2 (2x4P): num_blocks=34,000 (+4.31 GB -> 2.176M tok/chip = 2.13x), num_slots=24
    #     (+0.12 GB), snapshot_bank=64 (+0.99 GB -> zero skipped_no_slot), host_kv_thp=True -> ~22.50 GB peak (<23.5).
    #   * PD_PREFILL_8C_MTP_FP8KV (1x8P TP4xDP8xEP32): EP32 cuts experts -3.775 GB (+0.213 GB MoE buf = -3.56 GB net),
    #     unlocking num_blocks=48,000 (+7.67 GB -> 3.072M tok/chip = 3.0x), num_slots=24, snapshot_bank=64 -> ~22.29 GB
    #     peak, AND eliminates prefill0/prefill1 pool-split misses (all 8 DP groups visible to one AgentXScheduler).
    # - Host RAM (strictly <= 1,350 GB < 1,400 GB cap; j506 arena high_water was 9.84 GB / 28 GB = 35%):
    #   * arena_bytes = 4 x 16 GB = 64 GB (-48 GB freed from arenas), host_reserve_gb = 85.0 GB (C256 growth safety),
    #     PD_HOST_TIER_V2 = 24 GiB start / 36 GiB reserve + host_kv_raw=False + host_prune=True (reclaims dead ancestor
    #     GDN states). Under a raw FP8KV tier (host_codec False), RAM guard grants ~27.5 GiB/rank
    #     (~945 GB host tier = 8.35M host tok/chip + 2.18-3.07M HBM = 10.5-11.4M tok/chip) with ~1,340 GB worst peak.
    PD_HOST_KV_V2_GIB = 24
    PD_HOST_RESERVE_V2_GIB = 36
    PD_HOST_TIER_V2 = (
        ("host_kv_bytes", PD_HOST_KV_V2_GIB << 30),
        ("host_kv_reserve_bytes", PD_HOST_RESERVE_V2_GIB << 30),
        ("host_kv_raw", False),
        ("host_prune", True),
    )
    PROFILES["PD_PREFILL_4C_MTP_FP8KV_V2"] = replace(
        PROFILES["PD_PREFILL_4C_MTP_FP8KV"], name="PD_PREFILL_4C_MTP_FP8KV_V2",
        num_blocks=34000, num_slots=24, snapshot_bank=64, host_kv_thp=True)
    # Track 3B2: T=4096/DP-group (W=8 x 512 windows, T_world=16,384 on 4P EP16 -> 320 tok/expert = 2x denser MoE
    # and 2x better GDN/QSA weight amortization!). num_blocks=31,000 (-3,000 x 239,616 B = -0.72 GB) offsets T=4096
    # extra +0.6-0.7 GB activation/MoE-buf HBM (~22.5 GB peak, >2 GB headroom under 24.6 GB cap).
    # The served deployment's prefill pools: the 200M prefill kernel set (PD_PREFILL_200M_IMPLS) at region granularity
    # "gdn_layer" (each GDN layer's MoE in its mixer's region: 111 -> 75 target regions per step, one MoE layer per
    # region), and E2E11b j754's FLASHNEXT_PD_EXPORT_PER_GROUP=1 and FLASHNEXT_PD_HOST_EXPORT=1: the async export's
    # budget per DP group and plan 96's host-sourced exports.
    PROFILES["PD_PREFILL_4C_MTP_FP8KV_T4096"] = replace(
        PROFILES["PD_PREFILL_4C_MTP_FP8KV_V2"], name="PD_PREFILL_4C_MTP_FP8KV_T4096",
        prefill_buckets=(4096,), max_batch_tokens=16384, num_blocks=31000, num_slots=24,
        snapshot_bank=64, host_kv_thp=True, granularity="gdn_layer", prefill_impls=PD_PREFILL_200M_IMPLS,
        export_per_group=True, host_export=True)
    PROFILES["PD_PREFILL_8C_MTP_FP8KV"] = replace(
        PROFILES["PD_PREFILL_4C_MTP_FP8KV_V2"], name="PD_PREFILL_8C_MTP_FP8KV",
        chips=8, world=32, attn_dp=8, attn_tp=4, moe_ep=32, max_batch_tokens=16384,
        num_blocks=48000, num_slots=24, snapshot_bank=64, host_kv_thp=True)
    _PREFILL_FP8KV_V2_POOLS = (
        PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP_FP8KV_V2", 4, PD_HOST_TIER_V2 + PD_200M_SNAPSHOTS),
        PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP_FP8KV_V2", 4, PD_HOST_TIER_V2 + PD_200M_SNAPSHOTS),
    )
    # agy C9 and C11 (E2E11b j754's FLASHNEXT_PREFILL_PLE_TP_SHARD=1 and FLASHNEXT_PREFILL_DEFER_PLE=1): the T4096
    # prefill pools stream-shard the Layer-1 PLE over TP4 and build each window step's PLE inputs right before the
    # first region that reads them
    PD_T4096_PLE = (("ple_tp_shard", True), ("prefill_defer_ple", True))
    # E2E11b j754's FLASHNEXT_NEAR_END=3072, _NEAR_END_MIN_GAIN=16384, _SNAPSHOT_MIN_GAIN=512, _SNAPSHOT_ALIGN=window
    # and _BRANCH_SNAPSHOT=1: the T4096 pools take one near-end snapshot 3,072 tokens below the main one when the
    # request computes at least 16,384 tokens, a main snapshot from 512 tokens of gain at a window boundary, and branch
    # snapshots. The near-end offset and both gains: tuned on AgentX replays, easy to change in one place
    PD_T4096_SNAPSHOTS = (("near_end", (3072,)), ("near_end_min_gain", 16384), ("snapshot_min_gain", 512),
                          ("snapshot_align", "window")) + PD_BRANCH_SNAPSHOTS
    # E2E11b j754's FLASHNEXT_INFLIGHT_SHARE=1 and FLASHNEXT_PROACTIVE_SPILL_FREE_BLOCKS / _BUDGET_BLOCKS=4096 / 3584
    # (with _SPILL_NO_DROP=1, now the proactive copies' only form): in-flight sibling sharing, and the proactive
    # pre-spill under 4,096 free blocks, 3,584 blocks a step. The watermark and the budget: tuned on AgentX replays,
    # easy to change in one place
    PD_T4096_CACHE = (("inflight_share", True), ("proactive_spill_free_blocks", 4096),
                      ("proactive_spill_budget_blocks", 3584))
    # plan 71 (j290 GO; j754 ran it through pd16_job's SERVED_ENV FLASHNEXT_HOST_CODEC=1): the served prefill pools'
    # host tier is the lossless coded one
    PD_200M_HOST_CODEC = (("host_codec", True),)
    # E2E11b j754's FLASHNEXT_DIRECT_AOT=1 and FLASHNEXT_RECORD_MSGSPEC=1 on the T4096 prefill ranks: direct AOT
    # dispatch of the regions and msgspec record parsing
    PD_T4096_HOST = (("direct_aot", True), ("record_msgspec", True))
    # E2E11b j754's hand-off copies (pd_export's bulk I/O, on by default at a252f6bc): the served deployment's pools
    # bulk-pack the sync hand-off's copies (EngineConfig.pd_bulk_io: one flat buffer per dtype group, 73 -> 1-2 state,
    # 39 -> 1-2 KV and 13 -> 1 raw copies a launch, the same bytes); every other profile keeps main's per-tensor regions
    PD_200M_BULK_IO = (("pd_bulk_io", True),)
    # plan 105's scheduler walks (E2E11b j754's launch; decision-equal)
    PD_T4096_SCHED_WALKS = (("sched_rematch", True), ("sched_keys", True))
    # plan 173 (E2E15 j796's FLASHNEXT_PD_RESTORE_AGREE=1, _WAIT_MS=0 and _VERIFY=64): the served prefill pools' ranks
    # agree each step's due restores (pd_prefill_sched "Agreed restore readiness"; its start-up self-test on every
    # rank): a group's due batch that one rank's step-end drain could not issue without waiting for the host-plane
    # worker waits a step on every rank, and every 64th released postponed batch is read back
    PD_200M_RESTORE_AGREE = (("restore_agree", True), ("restore_agree_wait_ms", 0.0), ("restore_agree_verify", 64))
    # plans 126 / 172 (E2E15 j796's FLASHNEXT_SPILL_DEFER=carry with _CARRY_BLOCKS=512, _CARRY_MAX=4096, the gate on
    # and the yield at its default: host_kv's SPILL_CARRY_BLOCKS / SPILL_CARRY_MAX, the scheduler's carry_gate /
    # carry_yield): the served prefill pools carry their spill gathers (its start-up self-test on every rank)
    PD_200M_SPILL_CARRY = (("spill_carry", True),)
    _PREFILL_FP8KV_T4096_POOLS = (
        PoolSpec("prefill0", "prefill", "PD_PREFILL_4C_MTP_FP8KV_T4096", 4,
                 PD_HOST_TIER_V2 + PD_T4096_SNAPSHOTS + PD_T4096_PLE + PD_200M_HOST_CODEC + PD_T4096_HOST
                 + PD_200M_BULK_IO + PD_T4096_SCHED_WALKS + PD_T4096_CACHE + PD_200M_RESTORE_AGREE
                 + PD_200M_SPILL_CARRY),
        PoolSpec("prefill1", "prefill", "PD_PREFILL_4C_MTP_FP8KV_T4096", 4,
                 PD_HOST_TIER_V2 + PD_T4096_SNAPSHOTS + PD_T4096_PLE + PD_200M_HOST_CODEC + PD_T4096_HOST
                 + PD_200M_BULK_IO + PD_T4096_SCHED_WALKS + PD_T4096_CACHE + PD_200M_RESTORE_AGREE
                 + PD_200M_SPILL_CARRY),
    )
    _PREFILL_FP8KV_1X8P_POOLS = (
        PoolSpec("prefill0", "prefill", "PD_PREFILL_8C_MTP_FP8KV", 8, PD_HOST_TIER_V2 + PD_200M_SNAPSHOTS),
    )
    # plan 158 (E2E12): the served decode pool places its routed experts by engine/moe_placement_decode_repo64.json, a
    # parity-64 table fitted on a decode bench's routes over this repository's own sources: no AgentX corpus, trace
    # or served run's routes (its "fit" block records the source; neuron/bench/moe_placement_fit.py rebuilds it).
    # Every other pool keeps moe_placement.json
    PD_200M_DECODE_PLACEMENT = (("moe_placement", "moe_placement_decode_repo64.json"),)
    # plan 165 route c (E2E14 j785's FLASHNEXT_ROW_SELECT=dma): the served decode pool's MoE world row gathers take
    # their rank slice by DMA (rank_select.rank_block on the tp_index input; its start-up self-test on every rank).
    # Every other pool keeps main's index_select
    PD_200M_ROW_SELECT = (("row_select", "dma"),)
    # plan 151 r6 (E2E15 j796's FLASHNEXT_LM_HEAD_WORLD=mtp): the served decode pool's MTP draft heads argmax over the
    # world vocab slices (V / 32 rows per rank, one packed world all-gather; its start-up self-test on every rank).
    # Every other pool keeps main's TP slice heads
    PD_200M_LM_HEAD_WORLD = (("lm_head_world", "mtp"),)
    PROFILES["AGENTX_PD16_200M_B16_K3_V2"] = replace(
        PROFILES["AGENTX_PD16_200M_B16_K3"], name="AGENTX_PD16_200M_B16_K3_V2",
        arena_bytes=16 * 10**9, host_reserve_gb=85.0, numa_split_roles=True,
        pool_specs=_PREFILL_FP8KV_V2_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA", 8),))
    PROFILES["AGENTX_PD16_200M_B16_K3_1X8P"] = replace(
        PROFILES["AGENTX_PD16_200M_B16_K3_V2"], name="AGENTX_PD16_200M_B16_K3_1X8P",
        pool_specs=_PREFILL_FP8KV_1X8P_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA", 8),))
    PROFILES["AGENTX_PD16_200M_B24_K3_V2"] = replace(
        PROFILES["AGENTX_PD16_200M_B24_K3"], name="AGENTX_PD16_200M_B24_K3_V2",
        arena_bytes=16 * 10**9, host_reserve_gb=85.0, numa_split_roles=True,
        pool_specs=_PREFILL_FP8KV_V2_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 8),))
    # The served 200M deployment (E2E11b j754's launch, its switches folded in): T=4096 prefill pools (PD_T4096_PLE:
    # the Layer-1 PLE over TP4, deferred PLE inputs; PD_T4096_HOST: direct AOT, msgspec records), the B24 K=3 decode
    # pool, hand-off arenas of 20 GB in whole
    # 452,608 B units (pd_arena.UNIT: the size j754 used and reported), the RAM guard's reserve at 95 GB, 0.4 of a
    # shared node's CPUs for decode, the supervisor's collector frozen at ready (threshold 30), and the rank switches:
    # the soft announce, the async hand-off and restores, synchronized full collections every 1,024 steps, decode
    # statistics every 2 s, the PLE table populated, one torch thread, the leaders' inbox reader threads, the native
    # decode tries and prefill tiers, every pool's exchange and agree through its shared-memory ring, the exchange
    # header's numpy view, the decode chain's native PLE embed and own-group-first read-back (plan 141, E2E14 j785), the
    # long-lived shared mappings in 64 MiB VMA pieces (plan 164), the prefill pools' host relink with a verify sample
    # every 64th relink (plan 167), their agreed restore readiness (plan 173, PD_200M_RESTORE_AGREE) and their spill
    # carry (plans 126 / 172, PD_200M_SPILL_CARRY); the decode pool's MoE row gathers slice by DMA (plan 165 route c,
    # PD_200M_ROW_SELECT) and its MTP draft heads argmax over the world vocab slices (plan 151,
    # PD_200M_LM_HEAD_WORLD); glibc's 8 MiB trim threshold, set after the RAM guard (plan 164 late); the frontend's chat
    # records carry their block hashes; and the supervisor's prompt slab and tokenize memo.
    PROFILES["AGENTX_PD16_200M_B24_K3_T4096"] = replace(
        PROFILES["AGENTX_PD16_200M_B24_K3_V2"], name="AGENTX_PD16_200M_B24_K3_T4096",
        pool_specs=_PREFILL_FP8KV_T4096_POOLS + (
            PoolSpec("decode", "decode", "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 8,
                     PD_200M_DECODE_PLACEMENT + PD_200M_BULK_IO + PD_200M_ROW_SELECT + PD_200M_LM_HEAD_WORLD),),
        arena_bytes=44_188 * 452_608, host_reserve_gb=95.0, numa_decode_cpu_frac=0.4, supervisor_gc=30,
        announce="soft", async_handoff=True, async_restore=True, gc_sync=(1024, 1024), stats_period_s=(0.5, 2.0),
        ple_resident="populate", rank_threads=1, inbox_reader=True, record_hashes=True, native_trie=("dec", "tier"),
        shm_ring=("exchange", "agree", "cdll"), exch_hdr_np=True, prompt_slab=True, tokenize_memo=True,
        ple_native=True, own_first=True, vma_split_mb=64, host_relink=True, host_relink_verify_every=64,
        malloc_trim_threshold="late:8388608")
    PROFILES["AGENTX_PD16_200M_B24_K3_1X8P"] = replace(
        PROFILES["AGENTX_PD16_200M_B24_K3_V2"], name="AGENTX_PD16_200M_B24_K3_1X8P",
        pool_specs=_PREFILL_FP8KV_1X8P_POOLS + (PoolSpec("decode", "decode", "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 8),))


def parse_cores(value: str) -> list[int]:
    """NEURON_RT_VISIBLE_CORES syntax: "a", "a-b" or a comma list of those -> sorted logical core ids."""
    cores = set()
    for part in value.split(","):
        a, _, b = part.strip().partition("-")
        cores.update(range(int(a), int(b or a) + 1))
    return sorted(cores)


def service_cores(n: int, env=None) -> list[int]:
    """The first n of the cores the service was given (NEURON_RT_VISIBLE_CORES; 0.. when unset). Raises ValueError
    when it was given fewer."""
    value = (os.environ if env is None else env).get("NEURON_RT_VISIBLE_CORES", "")
    cores = parse_cores(value) if value.strip() else list(range(n))
    if len(cores) < n:
        raise ValueError(f"NEURON_RT_VISIBLE_CORES={value!r} gives {len(cores)} cores; the profile needs {n}")
    return cores[:n]


# NEURON_RT_ROOT_COMM_ID: NRT also uses ports above the root port (two groups ~100 apart hung each other at NEFF load,
# glm5_flash/neuron/NOTES.md), so concurrent groups need >= 1000 between root ports, and an OS-chosen (ephemeral)
# port does not guarantee that. A replica's root port is derived from its first logical core, which no concurrent
# replica on the node shares: 1,000 apart for 8-core replicas, below the ephemeral range 32768-60999.
COMM_PORT_LOW = 20000
COMM_PORT_PER_CORE = 125


def comm_port(first_core: int) -> int:
    """NEURON_RT_ROOT_COMM_ID port of the replica whose first logical core is first_core."""
    return COMM_PORT_LOW + COMM_PORT_PER_CORE * first_core


def free_port() -> int:
    """An OS-chosen free TCP port on the loopback interface."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def replica_cores(replica: int, ranks: int = WORLD, cores: list[int] | None = None) -> list[int]:
    """Logical cores of `replica` (ranks consecutive entries of the service's cores, default 0..): rank r runs on
    cores[ranks * replica + r]."""
    cores = cores if cores is not None else list(range(ranks * (replica + 1)))
    return list(cores[ranks * replica:ranks * (replica + 1)])
