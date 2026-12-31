"""Engine configuration: layout, buckets, pool sizes. Pool sizes and buckets are compiled shapes: keep them fixed
across runs so the persistent compile cache is reused."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# gpu-mtp plan 4 stage 3d: KDA slots per request slot with the MTP k = 1 verify (the current state + the rejected-draft
# snapshot; the accepted state is stored in place). engine/spec.next_state rotates over kall [P, R]. c8-mtp plan 1:
# R = k + 1 (`EngineConfig.kda_ring`); KDA_RING is the k = 1 value, kept for old callers.
KDA_RING = 2
# The latency layout's launch (engine/l64.py WORLD): its decode replica spans this many ranks, prefilled by
# L64_WORLD / world Engines (the prefill halves).
L64_WORLD = 64


@dataclass(frozen=True)
class EngineConfig:
    world: int = 32  # ranks of one replica (one process per LNC2 logical core)
    tp: int = 8  # attention TP group size; dp = world // tp attention-DP groups
    layers: tuple[int, ...] | None = None  # None = all 45 (a truncated list is for tests)
    slots: int = 33  # request slots per DP group (slot 0 = scratch)
    cmax: int = 10240  # per-slot DSA cache length (prompt + completion <= cmax)
    prefill_buckets: tuple[int, ...] = (512, 2048)  # chunk rows per DP group (multiples of tp and of 64)
    decode_buckets: tuple[int, ...] = (8, 16, 32)  # decode rows per DP group (multiples of tp)
    context_buckets: tuple[int, ...] = (2048, 4096, 8192, 10240)  # DSA context read [:C] (multiples of 128)
    mix_dtype: str = "bf16"  # mHC projection precision ("fp32" = reference)
    ffn_impl: str = "auto"
    impls: dict = field(default_factory=dict)  # optional per-op implementation overrides
    # gpu-mtp plan 4 stage 3: MTP draft tokens per verify (0 = no MTP; 1 = the C 128 k = 1 verify, engine/spec.py).
    # With k 1 every request slot s (1 .. slots - 1) owns KDA_RING = 2 KDA slots s, s + (slots - 1) (`kda_slots`): the
    # verify reads the current one, stores the post-row-0 snapshot (a rejected draft's state) into the other and the
    # post-row-1 state back IN PLACE into the current one (stage 3d: was a ring of 3 with the input kept, +0.30 GB per
    # rank that the j16 probe's 8192-row prefill could not afford). The MTP layer (checkpoint layers.45) is loaded
    # with its own DSA caches, and the verify runs `spec_rows` rows per DP group (2 per request) (`dp_spec`). On the
    # latency layout (decode_layout "l64", 1 row: C1, k = 3) the latency decoder runs its own speculative loop instead
    # (engine/l64_spec.py): it loads the MTP layer and k + 2 KDA slots per request slot, and the prefill halves fill
    # the MTP layer's caches over every prompt.
    mtp_k: int = 0
    spec_rows: tuple[int, ...] = (16, 32)  # verify rows per DP group (2 x the pair bucket: 8 / 16 requests)
    # stage 3d: the verify iteration's DSA context buckets (() = context_buckets). Fewer compiled spec shapes: each
    # (rows, context) shape loads its own decode-block / MTP NEFFs, whose code and collective rings j18's OOM dump
    # counted at ~0.8 GiB per rank with every shape of the 9-bucket ladder loaded.
    spec_context_buckets: tuple[int, ...] = ()
    # uc-c1 plan 4 (solo-block row elision): the smallest verify row bucket (when it holds >= 2 blocks) also has a SOLO
    # form, planned when only block 0 (request slot 1) is live in every DP group: same B (the streams, MoE, mHC, head
    # and collectives keep it), but the attention sites (the verify's DSA / KDA layers, every MTP pass's DSA site) run
    # on block 0's spec_n rows only (shape ("spec", B, C, "solo"), `spec_solo_rows`).
    spec_solo: bool = False
    # AgentX stage 0: tokens of the per-layer DSA token arena (ops/dsa.py "the token arena"; 0: the per-slot
    # [slots, cmax] caches). With an arena every request owns [base, base + len) of it (the scheduler allocates bases,
    # multiples of dsa.ARENA_PAGE); slots then only index the KDA states and the ik / ig rings.
    arena_tokens: int = 0
    # AgentX stage 3a: the arena's CP stripe width (1: replicated over the TP group; tp: striped, ops/dsa.py "the
    # CP-striped arena"). arena_tokens stays the PHYSICAL arena per rank; the scheduler addresses arena_cp x
    # arena_tokens logical tokens per DP group, extents aligned to arena_cp x dsa.ARENA_PAGE.
    arena_cp: int = 1
    # issue #21: the CP decode site fusion level on a striped arena (dsa.CP_FUSE, set by the Engine beside ARENA_CP;
    # Profile.dsa_cp_fuse): 0 the unfused site; 1 / 2 fold its torch glue (2: also the indexer scores) into its kernels
    # on one-request sites (ops/dsa.md "CP decode site fusion")
    dsa_cp_fuse: int = 0
    # glm-agentx-uc-c32 plan 9 step 3: the verify row buckets (spec_rows; spec_n rows per request) whose multi-request
    # sites also run level 2 with the indexer scores in the select kernel (`dsa.set_cp_fuse` rows, `dsa._fuse_level`;
    # Profile.dsa_cp_fuse_rows); empty: only one-request sites fuse (as before)
    dsa_cp_fuse_rows: tuple = ()
    # glm-agentx-uc-c32 plan 56: the CP decode combine on a striped arena (dsa.CP_COMBINE, set by the Engine beside
    # CP_FUSE, `dsa.set_cp_combine`; Profile.dsa_cp_combine): "xla" (default) the torch ops of `dsa._cp_combine`;
    # "nki" the lse merge and the weighted partials' layout as one NKI program, bitwise them, at the (rows, context
    # bucket) pairs of dsa_cp_combine_buckets only (dsa.CP_COMBINE_BUCKETS; Profile.dsa_cp_combine_buckets: the CPU
    # compile gate's spill-equal buckets); every other bucket keeps the XLA ops
    dsa_cp_combine: str = "xla"
    dsa_cp_combine_buckets: tuple = ()
    # glm-agentx-uc-c64 plan 6 (C32 plan 49): 1 = the verify's LM head and every MTP draft pass's run vocab-parallel over
    # the world (`spec_vp`: a rank scores 1 / world of the vocab on every DP group's rows), 0 = over the TP group. The
    # ids are the same; self-tested at startup when 1 (`selftest_vp.lm_head_vp_cases`)
    lm_head_vp: int = 0
    # AgentX stage 0 (j17): a prefill step whose deepest chunk start + the full chunk (max(prefill_buckets)) passes
    # this position runs the small chunk (min(prefill_buckets) rows) at the top context bucket; every other step the
    # full chunk at its own bucket (0: the plain bucket rule). The long-context prefill DSA region's scratch is
    # dominated by its rows x 32 heads x C / 4 fp32 index scores (j14 / j16 / j17 NEFFs: 1.5-2.0 GB at 2048 x 262144,
    # 0.9 GB at 2048 x 229376): halving the rows of the widest bucket keeps the NEFF loadable.
    long_chunk_from: int = 0
    # AgentX stage 3a (1M contexts): the small chunk past long_chunk_from runs at its own context bucket instead of
    # the top one (whose indexer front would be 1,048,576 tokens wide for every deep chunk)
    long_chunk_bucketed: bool = False
    # AgentX stage 3a (1M contexts, j21: the full 1M ladder at 1024 rows did not load): past this position the step
    # runs the SMALLEST prefill bucket and the long chunk is the second smallest (0: the long chunk is the smallest)
    huge_chunk_from: int = 0
    # AgentX stage 1: KDA state snapshot slots per DP group (0: none). Every KDA layer gets a snapshot pool of
    # kda_snaps + 1 entries (entry 0 = scratch) beside its request pools (whose shapes do not change); `Engine.run_ops`
    # copies a request slot's state into an entry (snapshot) or back (restore), and copies arena pages between extents.
    kda_snaps: int = 0
    # AgentX stage 1b: small prefill row buckets (ascending; each < max(prefill_buckets)) for a step whose longest chunk
    # fits one: a short follow-up turn's suffix or a prompt's tail no longer pays a padded 2048-row step. Used only when
    # the step's context bucket is >= small_from_ctx (below it the full chunk is cheap); warmed at every such bucket.
    small_prefill: tuple[int, ...] = ()
    small_from_ctx: int = 32768
    # The routed experts' FP8 weight scales (`moe.shard_ffn` scales): "block" (the checkpoint's 128x128 block scales) or
    # "channel" (i15-gpu plan 1: re-encoded at load to one fp32 scale per output channel; the per-channel prefill /
    # decode kernels). Every MoE shard of the engine, the MTP layer's included, is built with it.
    expert_scales: str = "block"
    # glm-agentx-uc-c32 plan 38: the routed decode MoE's item-local down projection at 64 < M <= 128 gathered rows
    # (Profile.moe_local; the Engine sets moe.DECODE_LOCAL from it, `moe.set_decode_local`): "a" bitwise the M <= 128
    # body, "b" re-associated; "" (default) the M <= 128 body. M <= 64 and per-channel shards are unaffected.
    moe_local: str = ""
    # glm-agentx-uc-c64 plan 7: the prefill MoE partial at 4096 < M <= 8192 gathered rows born BF16 (kernel iprbh) in
    # place of the fp32 partial (ipz) + one cast (Profile.moe_prefill_m8192_bf16; `moe.set_prefill_m8192_bf16`)
    moe_prefill_m8192_bf16: bool = False
    # The latency layout (engine/l64.py): "dp" decodes on this layout; "l64" prefills on it and decodes on the 64-rank
    # latency replica over every core of the launch, this layout being one of its `halves` prefill halves of `world`
    # ranks; its one decode bucket is the latency decode's row bucket (`l64_rows`). The scheduler's groups are then the
    # `pgroups` = dp x halves (half, group) pairs, interleaved: scheduler group v is group v // halves of half
    # v % halves, so the least-loaded placement alternates halves and each half prefills its own requests' chunks.
    # glm-agentx-uc-c32 plan 10: "pd_prefill", the prefill-only replica of a P/D layout (`pd_prefill`): it never
    # decodes, so it loads no decode-only state (no MoE decode copy slots, no verify KDA ring or verify NEFFs); the MTP
    # layer's DSA caches are still filled over every chunk (`mtp_fill`) for the hand-off to the decode replica; every
    # chunk runs max(prefill_buckets) rows at every depth (the small buckets for tails, `prefill_shape`).
    # glm-agentx-uc-c32 plan 11: "pd_decode", the P/D design's decode-only replica: the "dp" layout's decode (its MoE
    # decode copy slots, MTP verify iterations, KDA ring) with no prefill of its own (the profile warms only verify
    # shapes; a request's caches arrive from a prefill replica).
    decode_layout: str = "dp"

    @property
    def dp_spec(self) -> bool:
        """The MTP verify iterations of this layout (engine/spec.py): mtp_k on the "dp" layout. The latency layout's MTP
        runs inside its own decoder (engine/l64_spec.py)."""
        return bool(self.mtp_k) and self.dp_decode

    @property
    def spec_n(self) -> int:
        """Verify rows per request (k + 1): request slot s's rows of a verify bucket are spec_n (s - 1) .. + k."""
        return self.mtp_k + 1

    @property
    def spec_solo_rows(self) -> int:
        """uc-c1 plan 4: the verify row bucket with a solo form (0: none): min(spec_rows) when spec_solo, MTP is on and
        that bucket holds >= 2 blocks."""
        if not (self.spec_solo and self.dp_spec and self.spec_rows):
            return 0
        B = min(self.spec_rows)
        return B if B // self.spec_n >= 2 else 0

    @property
    def kda_ring(self) -> int:
        """KDA slots per verify-capable request slot (c8-mtp plan 1: k + 1; KDA_RING = 2 at k = 1): the current state
        plus one post-row snapshot per verify row but the last, whose state is stored in place."""
        return self.mtp_k + 1 if self.dp_spec else 1

    @property
    def spec_slots(self) -> int:
        """Request slots that can sit in a verify bucket (1 .. spec_slots): max(spec_rows) / (k + 1), at most slots - 1.
        Only they own KDA ring slots (c8-mtp plan 1: k = 3 with 17 request slots would need 65 KDA slots otherwise;
        the C 128 k = 1 layout, 16 verify slots, keeps its 33)."""
        return min(self.slots - 1, max(self.spec_rows) // self.spec_n) if self.dp_spec else 0

    @property
    def kda_slots(self) -> int:
        """KDA pool slots: `slots` without MTP; with it + (kda_ring - 1) spec_slots (see `kslot`)."""
        return self.slots + (self.kda_ring - 1) * self.spec_slots

    def kslot(self, slot: int, j: int) -> int:
        """KDA slot j (0 .. kda_ring - 1) of request slot `slot` (scratch 0 -> 0): j 0 is the slot itself (the prefill
        writes it), j >= 1 the ring slots after the `slots` request slots (k = 1, 16 verify slots: slot + 16, as the
        C 128 service's stage 3d layout)."""
        if slot == 0 or j == 0:
            return slot
        assert 1 <= slot <= self.spec_slots and j < self.kda_ring, (slot, j, self.spec_slots, self.kda_ring)
        return self.slots + (j - 1) * self.spec_slots + (slot - 1)

    @property
    def spec_buckets(self) -> tuple[int, ...]:
        """The verify iteration's context buckets (spec_context_buckets, else context_buckets)."""
        return tuple(self.spec_context_buckets) or tuple(self.context_buckets)

    @property
    def dp(self) -> int:
        return self.world // self.tp

    @property
    def halves(self) -> int:
        """The launch's prefill halves: L64_WORLD / world on the latency layout (2 at world 32), else 1."""
        return L64_WORLD // self.world if self.decode_layout == "l64" else 1

    @property
    def l64_rows(self) -> int:
        """The latency decode's row bucket (every step runs this many rows, padded; 1 = C1): the layout's one decode
        bucket (the profile's concurrency)."""
        return self.decode_buckets[-1]

    @property
    def prefill_xhalf(self) -> bool:
        """The cross-half wavefront prefill (engine `_prefill_xhalf`): on the latency layout with two prefill halves and
        one decode row (C1), a two-chunk prompt prefills chunk 1 on half 0 and chunk 2 on half 1 of the same DP group
        in ONE step, a layer behind, with an exact per-layer transfer of the slot's state between the halves
        (engine.r_xfer_kda / r_xfer_dsa)."""
        return self.halves == 2 and self.l64_rows == 1

    @property
    def pgroups(self) -> int:
        """The scheduler's groups: dp per prefill half."""
        return self.dp * self.halves

    @property
    def dp_decode(self) -> bool:
        """Does this layout decode (decode_layout "dp", or plan 11's decode-only "pd_decode")? The latency layout decodes
        on its own shards (engine/l64.py), so its prefill halves load no decode-only weights (the MoE shards' decode
        copy slots)."""
        return self.decode_layout == "dp" or self.pd_decode

    @property
    def pd_decode(self) -> bool:
        """glm-agentx-uc-c32 plan 11: the P/D decode-only replica (decode_layout "pd_decode"): it decodes as "dp" and
        runs no prefill step (warm-up, self-tests: verify shapes only)."""
        return self.decode_layout == "pd_decode"

    @property
    def pd_prefill(self) -> bool:
        """glm-agentx-uc-c32 plan 10: the prefill-only replica of a P/D layout (decode_layout "pd_prefill")."""
        return self.decode_layout == "pd_prefill"

    @property
    def mtp_fill(self) -> bool:
        """The MTP layer (engine/spec.py) is loaded and its DSA caches filled over every prefill chunk: with the "dp"
        layout's verify (`dp_spec`), and on the prefill-only replica (plan 10: no verify state; the decode replica
        reads the filled caches after the hand-off). The latency layout fills its own (engine/l64_spec.py)."""
        return self.dp_spec or (bool(self.mtp_k) and self.pd_prefill)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dp"] = self.dp
        return d

    def bucket(self, buckets, n: int) -> int:
        for b in buckets:
            if n <= b:
                return b
        raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")

    def prefill_shape(self, chunks) -> tuple[int, int]:
        """Compiled (T, C) of a prefill step whose active groups run `chunks` = [(start, n_tokens)] (shared by the
        engine and the service scheduler, so the scheduler knows every shape it will launch). Plan 10: the prefill-only
        layout takes the branch below with long_chunk_from 0: the full chunk at every depth, a small bucket for a step
        whose longest chunk fits one at a context bucket >= small_from_ctx."""
        if self.long_chunk_from or self.pd_prefill:  # AgentX stage 0: two shapes only (see long_chunk_from)
            nmax = max((n for _, n in chunks), default=1)
            if self.long_prefill([s for s, _ in chunks]):
                T = self.chunk_rows([s for s, _ in chunks])
                assert nmax <= T, (chunks, T)
                if self.long_chunk_bucketed:
                    end = max((s + T for s, _ in chunks), default=T)
                    C = self.bucket(self.context_buckets, min(end, self.cmax))
                else:
                    C = self.context_buckets[-1]
                return self._small(chunks, nmax, T, C) or (T, C)
            T = max(self.prefill_buckets)
            small = self._small(chunks, nmax, T, None)
            if small:
                return small
            end = max((s + T for s, _ in chunks), default=T)
            return T, self.bucket(self.context_buckets, min(end, self.cmax))
        T = self.bucket(self.prefill_buckets, max((n for _, n in chunks), default=1))
        end = max((s + T for s, _ in chunks), default=T)
        return T, self.bucket(self.context_buckets, min(end, self.cmax))

    def _small(self, chunks, nmax: int, T: int, C) -> tuple[int, int] | None:
        """AgentX stage 1b: the smallest small_prefill bucket >= the step's longest chunk, if below T and its context
        bucket (C given, else the bucket of the chunks' ends at that size) is >= small_from_ctx; else None."""
        for t in self.small_prefill:
            if nmax <= t < T:
                c = C if C is not None else self.bucket(self.context_buckets,
                                                        min(max((s + t for s, _ in chunks), default=t), self.cmax))
                return (t, c) if c >= self.small_from_ctx else None
        return None

    def small_shapes(self) -> list[tuple[int, int]]:
        """AgentX stage 1b: every (T, C) a small bucket can launch."""
        return [(t, C) for t in self.small_prefill for C in self.context_buckets if C >= self.small_from_ctx]

    def chunk_rows(self, starts) -> int:
        """The prefill step's chunk rows for these chunk starts: max(prefill_buckets) below long_chunk_from; past it the
        long chunk (the smallest bucket, or with huge_chunk_from the second smallest); past huge_chunk_from the
        smallest."""
        bs = sorted(self.prefill_buckets)
        if not self.long_prefill(starts):
            return bs[-1]
        if self.huge_chunk_from:  # the long chunk while it ends at or before huge_chunk_from, then the smallest
            if max(starts, default=0) + bs[1] > self.huge_chunk_from:
                return bs[0]
            return bs[1]
        return bs[0]

    def long_prefill(self, starts) -> bool:
        """AgentX stage 0: a prefill step with these chunk starts runs the small chunk (long_chunk_from)."""
        return bool(self.long_chunk_from) and max(starts, default=0) + max(self.prefill_buckets) > self.long_chunk_from

    def decode_shape(self, max_rows: int, max_pos: int) -> tuple[int, int]:
        """Compiled (B, C) of a decode step: the fullest group's row count, the largest fed position of any group."""
        B = self.bucket(self.decode_buckets, max(1, max_rows))
        return B, self.bucket(self.context_buckets, min(max_pos + 1, self.cmax))
