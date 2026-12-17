# MoE op family (Trainium2, BF16)

Module `flashnext/neuron/ops/moe.py`, mirrors `flashnext/reference/ops/moe.py` (`moe_router`, `routed_experts`,
`expert_mlp`, `shared_expert`) plus `moe_block` (router + routed + shared + combine, one region). The NKI kernel of
the `active` decode impl (round 12) is `flashnext/neuron/ops/moe_active_nki.py`.
Tests `flashnext/neuron/tests/test_moe.py` (+ `moe_data.py`), bench `flashnext/neuron/bench/bench_moe.py` ->
`logs/bench/moe.jsonl`, probes `bench/probe_moe_router_kernels.py`, `bench/probe_moe_bandwidth.py`, tables
`bench/summarize_moe.py`. Raw correctness rows: `logs/moe/{correctness,shard_probe,probe}.jsonl`.

## Model facts (verified on the checkpoint)
- `mlp.gate.weight` [512, 2560]; `mlp.experts.gate_up_proj` [512, 1280, 2560] (gate rows 0..639, up 640..1279);
  `mlp.experts.down_proj` [512, 2560, 640]; shared `gate_proj`/`up_proj` [640, 2560], `down_proj` [2560, 640],
  `shared_expert_gate.weight` [1, 2560].
- Router: softmax over 512 (fp32), top-10, renormalised (`norm_topk_prob=True`); no bias, no grouping. Equivalent
  form used by the fast impls: top-10 on the logits, softmax over the 10 values (identical math).
- Real layer-0 routing on an 8192-token real-text prompt (`moe_data.py`): max expert load 1501 vs mean 160
  (9.4x), 17 of 512 experts unused. That skew is what static-capacity schemes must absorb.

## Device layout, sharding, collectives
`shard_moe_weights(weights, rank, size, ep=1, shared="split")` builds per-rank kernel-native weights:
`w_gu` [E_L, H, 2, I_l] (nkilib moe_tkg/moe_cte layout), `w_down` [E_L, I_l, H], router `gate` [512, 2560]
replicated, shared `sh_gate`/`sh_up` [H, I_s], `sh_down` [I_s, H], `sh_gate_w` [1, H], `expert_start`.
- size = ep x tp; rank -> (ep_rank = rank // tp, tp_rank = rank % tp). EP: experts [ep_rank*512/ep, ...) (512/ep
  per rank; ep in 1,2,4,8,16,...). TP: routed intermediate 640 split -> I_l = 640/tp (tp 1,2,4,5,8,10,16 divide).
- Shared expert: `"split"` (default) splits its 640 over all `size` ranks, `"tp"` over the tp ranks of ep_rank 0
  only, `"replicate"` keeps it whole on every rank.
- The op works on the local experts for a given token set: routed impls take the GLOBAL top-k ids plus
  `expert_start` (a 0-d tensor is fine, so all ranks share one NEFF); non-local slots get weight 0.
- Collective (applied by the caller, never by the op): with tokens replicated on the MoE group (decode, or prefill
  after an all-gather of the sequence-parallel input) every rank's `moe_block` output is a partial sum ->
  **all-reduce** over all `size` ranks (decode) or **reduce-scatter** along tokens (prefill back to SP). With
  all-to-all EP dispatch, each rank runs `routed_experts` on the tokens it received (+ their routing), the caller
  all-to-alls the partials back and sums (and all-reduces over the tp ranks inside an ep group when tp > 1);
  the shared expert is then added where the token lives (`shared="replicate"` or `"tp"`).
- Tested combine: every rank's shard run on device, partial outputs summed on CPU (`test_moe.run_routed`).
- Engine placement (round 9, below): in the engine, physical slot p of main layer i holds global expert
  `weights.moe_placement(i)[p]` and the router `gate` rows are in the same physical order, so the expert ranges and
  `expert_start` above are physical ids and every op here runs unchanged; the MTP layer stays contiguous.
- Engine row mask (round 10, below; every phase and every padded row since plan 49): the MoE stages pass `live` =
  the step input `moe_live` (1.0 for real rows, 0.0 for padded rows: idle groups' rows, a chunk's pad tail, decode
  padding requests). A padded row that adds an expert block (`gathered_blocks`) or an active expert
  (`active_list`) shifts which program, and in what order, accumulates a real row's experts, so without the mask a
  real row's fp32 sum, and the greedy ids, depended on the padded rows' garbage (engine/README.md "MoE row mask").

## Implementations and constraints

| op | impl | what | constraints |
|---|---|---|---|
| moe_router | `torch` | fp32 linear, softmax(512), top-10, renorm (reference order) | any T |
| moe_router | `torch_topk_first` | fp32 linear, top-10 on logits, softmax over 10 | any T; default |
| moe_router | `torch_bf16` | BF16 linear (fp32 out), top-10, softmax | may flip near-ties |
| moe_router | `nki_topk` | fp32 linear + nkilib rotational top-k kernel (`vllm_neuron.functional.topk`) + softmax | any T tested (1..8192) |
| routed_experts | `torch_dense` | every local expert on every token, masked by dense affinities | cost E_L*T MLPs; tested T<=512 |
| routed_experts | `torch_gather_w` | gather the selected experts' weights per (token, slot) | decode; T*k weight sets; tested T<=128 |
| routed_experts | `torch_gather` | static per-expert capacity C: row gather dispatch, bmm, index_add combine | C static (drops beyond C) |
| routed_experts | `torch_onehot` | same capacity scheme, dispatch/combine as one-hot matmuls | memory T*E_L*C |
| routed_experts | `nki_tkg` | nkilib moe_tkg selective-expert (`vllm_neuron.functional.moe_tkg`) | T <= 128 (kernel) |
| routed_experts | `nki_tkg_all` | nkilib moe_tkg all-expert mode (dense over local experts, rank_id 0 on local affinities) | any T |
| routed_experts | `nki_cte` | nkilib moe_cte shard_on_block (`vllm_neuron.functional.moe_cte`), blockwise mapping, skip_token + skip_weight | I_l % 16 == 0 (tp 16 impossible) |
| routed_experts | `nki_cte_noskip`, `nki_cte_b512` | moe_cte as GPT-OSS calls it (no weight skip) / 512-token blocks | as nki_cte |
| routed_experts | `nki_cte_cf2` | moe_cte with rank-level capacity 2x the uniform local share (EP prefill) | drops overflow assignments |
| routed_experts | `nki_cte_hybrid` | nkilib moe_cte shard_on_i_hybrid (`vllm_neuron.functional.moe_cte`), B=256, `num_static_block=0`: one hardware loop `fori_loop(0, sum(conditions))` over the active block prefix of the full worst-case mapping (nothing dropped); on device the mapping comes from nkilib find_nonzero_indices + indexed_flatten (round 3, bit-identical) | B % 256 == 0, `skip_weight` False, NUM_SHARDS 2 (LNC2), I_l % 16 == 0, I_l >= 128 (wrapper), 512 <= H <= 8192 |
| routed_experts | `einsum_all` | every local expert on every token as two expert-layout einsums (round 4): gate-up over `w_gu` [E_L, H, 2I], SiLU*up scaled by the fp32 dense local affinities and rounded to BF16, one (e, i) contraction with `w_down` to [T, H] that also sums the experts; the affinities come from the scatter-free `_dense_affinities_select` for T >= 32 (round 6, value-identical) and from the `dense_affinities` scatter below | any T (static shapes); intermediate [E_L, T, 2I]; not bitwise equal to `nki_tkg_all`, nor (T >= 32, round 6) to round 4: within the BF16 operator tolerance |
| routed_experts | `nki` | kernels only: `nki_tkg` for T <= 128, `nki_cte` above | |
| routed_experts | `active` | only the rank's active local experts (some token's dense affinity != 0) in the NKI kernel `moe_active_nki.moe_active_tkg` (round 12): a hardware loop of ceil(n/2) trips on each of the two LNC programs, each trip one whole expert loaded as full contiguous rows by hardware-DGE runtime-offset DMAs; fp32 gate/up, h rounded once to BF16, fp32 down and expert sums | T <= 128 (raises above); raises without the kernel (CPU-only host); E_L a multiple of 2, H and I_l multiples of 128; within the BF16 operator tolerance, not bitwise equal to `einsum_all` |
| routed_experts | `auto` | measured best exact impl: T=1 `torch_gather_w`; T <= E_L/6 `nki_tkg`; T <= 32 `active` (round 12; was `einsum_all`); T <= 256 `einsum_all` (round 4; was `nki_tkg_all`; round 6: scatter-free affinities for T >= 32); else `nki_cte_hybrid` (round 2; was `nki_cte`; T in (256, 512] since the AgentX port, was `nki_tkg_all`) | engine default |
| shared_expert | `torch` | 3 matmuls + sigmoid gate | any |
| shared_expert | `nki` | nkilib core/mlp (`vllm_neuron.functional.mlp`, no norm) + sigmoid gate in torch | `_can_use_kernel` checked (raises, no silent fallback) |
| moe_block | router/routed/shared impl triple, e.g. `torch_topk_first/auto/torch`; optional fp32 row mask `live` (round 10: the router's top-k weights x `live[:, None]`, idle rows 0) | one region | `live=None` is the retained path |

Notes on the kernel impls:
- vllm-neuron wrappers fall back to torch silently when their `_can_use_*` says no; our `nki*` impls check the
  condition and raise instead, so a row labelled nki really ran the kernel.
- moe_tkg selective gathers `affinities[t, index[t, k]]`: on an EP rank a non-local slot cannot simply point at
  local expert 0 (it would double count a token that also selected expert 0), so non-local slots point at the
  first local expert the token did NOT select (dense affinity 0).
- moe_cte reads whole token blocks: T < block_size is padded to one block (zero affinity rows).
- moe_cte `skip_weight=True` with unused blocks pointing at an out-of-range expert (E_L) skips their weight DMA.
- The vllm moe_cte wrapper refuses I_TP < 128 (silent torch fallback); calling the same kernel wrapper
  (`_torch_compatible_moe_cte_kernel`) directly works at I_l = 80 (tp 8), rel err 3.2e-3.

### Active-block prefill: `nki_cte_hybrid` (round 2, `auto` for T > 512)
Same local routing, fp32 dense affinities and `blockwise_mapping` as `nki_cte` (round 3 computes the identical
tensors on device with the NKI mapping below), at B = 256 with the default
worst-case N (no capacity factor): N = 55 / 95 / 175 at T = 1024 / 2048 / 4096 (E_L = 16, k = 10), against 335
blocks of 128 for `nki_cte` at T = 4096. `blockwise_mapping(..., return_active=True)` also returns
A = cum[-1] = sum_e ceil(load_e / B) as a 0-d device tensor (existing callers get the same 3-tuple), and
`conditions = (arange(N + 2) < A).int32`. All graph-static: no host sync, no data-dependent Python.

Pinned kernel (nkilib `core/moe/moe_cte/bwmm_shard_on_I.py`, `blockwise_mm_baseline_shard_intermediate_hybrid`,
reached through `vllm_neuron/functional/moe/moe_cte.py` -> nkilib `moe_cte.py:555-584`, LNC2 grid `[2]` at
wrapper line 364):
- `num_static_block=0` makes the static loop `nl.sequential_range(NUM_STATIC_BLOCKS)` empty (619-628). The
  kernel then DMAs the whole `conditions` tensor to SBUF, sums every entry with `nisa.tensor_reduce(op=nl.add)`
  into a register (634-640) and runs `nl.fori_loop(NUM_STATIC_BLOCKS, cond_reg, body)` (650), with the block
  index starting at 0 and incremented once per trip (641-648). `conditions[i]` is never indexed; only its sum is.
  `nl.fori_loop` is `for i in range(lower, upper)` (`nki/language/_ranges.py`), so A = 0 runs zero trips.
- Exactness: blocks are expert-contiguous (expert e owns blocks [cum[e-1], cum[e]) and its assignments fill the
  slots from the first one), so every block in [0, A) holds >= 1 assignment, every assignment sits in [0, A), and
  [A, N) hold only -1 pads. A <= N for the default N: with L <= T*k' local assignments over m <= E_L experts,
  A <= floor((L - m) / B) + m <= floor((T*k' - E_L) / B) + E_L (the uncapped N), and A <= L <= T*k' (the cap).
  The loop therefore visits exactly the blocks that hold assignments: nothing is dropped and the per-assignment
  math (POST_SCALE, SiLU, BF16 compute, accumulating) is the kernel's. A rank with no local assignment runs zero
  trips and returns the zero-initialised output (`output_initialization`, `is_tensor_update_accumulating=True`).
- `conditions` length: the kernel docstring says `[N+1]`, last entry 0 (`bwmm_shard_on_I.py:449`; nkilib
  `moe_cte.py:404` too); the public wrapper says `[N+2]`, "padded with 2 trailing zeros" (wrapper lines
  167-169). Because the kernel sums every entry (635-638), the trip count is A for any length >= A with a zero
  tail. We pass `[N+2]`, the contract of the wrapper we call, which also satisfies the kernel's trailing zero.
- Pads stay -1 with `skip_token=True` and `hidden_states` [T, H] (no [T+1, H] zero row): every token-indexed DMA
  of this path OOB-skips them. That covers the dynamic token-index load (1696), the hidden gather (memset 0 +
  skip, 814-821), the affinity gather (`max(addr, -1)` + skip, `moe_cte_utils.py:788-817`), the old-block load
  (1893-1938) and the block store (2563). The torch reference uses the same convention: skip_token <=>
  hidden [T, H] (`moe_cte_torch.py:115-117`).
- `skip_weight=False` makes the weight DMAs `oob_mode.error` (1752, 1764, 2497), so blocks past A keep in-range
  expert ids: the default `unused_block_expert` (the last expert). They are never visited.
- Asserts (`check_blockwise_mm_shard_I_kernel_compatibility`, 654-679, and 626): "Blocksize must be a multiple
  of 256"; 512 <= H <= 8192 and H % 128 == 0; I_TP % 16 == 0 and I_TP % NUM_SHARDS == 0; "DMA weight skipping is
  not yet supported by the BWMM shard on I kernel"; "shard-on-I with dynamic control flow only work on TRN2"
  (NUM_SHARDS == 2). The wrapper's `_can_use_moe_cte_kernel` (615-646) still refuses I_TP < 128, and the impl
  asserts it as `nki_cte` does. With num_static_block 0 the kernel prints "num_static_block is less than T//B,
  this may lead to performance degradation" (622-623); that message does not apply here.
- Cost: A blocks per call instead of N. A follows the rank's routed load (about 16-24 for real routing at
  T = 4096 on the most loaded rank; at least one block for every active local expert). Its device time and the
  seam/live results come from the trusted round-2 evaluation; none are recorded in this file.

### Exact NKI routing->block mapping for `nki_cte_hybrid` (round 3)
Handoff evidence (`rounds/round3/kbench-split.json`, retained round-2 code, critical EP rank, T = 4096): the
mapping preparation (local_routing, `dense_affinities`, `blockwise_mapping`, conditions) took 16.07 ms of device
time, and the hybrid kernel with a precomputed mapping took 1.28 ms (18 of N = 175 blocks active). The mapping's
cost sits in T-sized scatter/scan work: the [T, k] -> [T, E_L] `scatter_add`, `cumsum(mask, 0)` over T and the
[T*E_L] -> [N*B + 1] int64 scatter that builds `token_position_to_id`. Round 3 keeps the outputs and replaces only
that work. The kernel call, B = 256, `num_static_block=0`, `skip_weight=False`, the worst-case N and every tensor
the kernel receives are unchanged: affinities fp32 [T*E_L, 1], tpi int32 [N*B], b2e int32 [N, 1], conditions
int32 [N + 2].

- **Affinities** (`_dense_affinities_select`): the sum over the k = 10 slots of
  `where(lid[:, j] == arange(E_L), w[:, j], 0)` in fp32, with no scatter. Top-k ids are distinct, and non-local
  slots carry weight +0 at lid 0, so each (t, e) has at most one nonzero term. The sum is therefore exact in any
  order and equal bit for bit to `dense_affinities`, signed zeros included.
- **Mapping** (`_blockwise_mapping_nki`): mask, `tpe = mask.sum(0)`, bpe, `cum`, `block_to_expert`, N and
  A = cum[-1] are round 2's lines. Only tpi is new. It is built as vllm-neuron's non-sharded
  `_build_blockwise_mapping_kernel` builds it (`vllm_neuron/functional/moe/moe_blockwise.py:160-322`, kernels
  jitted at :18-19), called through `wrap_nki(...)[2]` like the other kernels here:
  `find_nonzero_indices(mask.float(), col_start_id=zeros(1), n_cols=E_L, chunk_size=T)` -> [E_L, T] int32, then
  `indexed_flatten(indices, f_len=min(128, T // 16), output_len=N*B + T, row_offsets=(cum - bpe) * (B // f_len),
  row_offsets_start=zeros(1), padding_val=-1)[:N*B]`. The kernel's own per-expert counts are not used.
  - `find_nonzero_indices` (nkilib `core/subkernels/find_nonzero_indices.py`): one chunk (`chunk_size = T`,
    `_process_chunk_single`, :148, :444). Each NC handles E_L / 2 columns on the GpSimd cores, and
    `nonzero_with_count(..., padding_val=-1)` (:524) returns each expert's token ids ascending, -1 padded. Ascending
    order is round 2's `cumsum(mask) - 1` rank, so slot j of expert e holds the same token in both versions.
  - `indexed_flatten` (nkilib `core/subkernels/indexed_flatten.py`): NC0 writes rows 0..E_L/2-1 and NC1 the rest
    (:113). Each NC initialises a private buffer to -1 (:143) and writes its rows in order
    (`nl.sequential_range`, :177), each row whole (T elements) at element offset starts[e]*B. The two buffers are
    then max-reduced (`sendrecv` + `maximum`, :213-222). Expert e's region [starts[e]*B, cum[e]*B) gets its ids
    from row e only: later rows start at or after cum[e]*B, and earlier rows' ids end inside their own regions.
    An earlier row's -1 tail is overwritten by later rows of the same NC, or loses the max to ids >= 0 from the
    other NC. Positions past a region's load stay -1. The result is round 2's tpi. Every write ends at or before
    starts[E_L-1]*B + T <= A*B + T <= N*B + T = output_len. That is inside the real region of the private buffer,
    which is over-allocated by a further T / f_len blocks (:127), so `oob_mode.skip` never drops a tile.
  - Static gate (`_nki_mapping_eligible`, Python shapes and device only). The tensor must be on a `neuron`
    device, with T % 128 == 0, 0 < T <= 16384, E_L even and, at f_len = min(128, T // 16),
    (T // f_len) % 16 == 0, B % f_len == 0 and (N*B + T) % 128 == 0. These are the kernels' asserts and
    vllm-neuron's `_can_use_find_nonzero_indices_kernel` / `_can_use_indexed_flatten_kernel` (:501-543) for a
    single chunk. At E_L = 16 and B = 256, the production shapes T = 1024 / 2048 / 4096 (f_len 64 / 128 / 128,
    N 55 / 95 / 175) are eligible. CPU tensors and every other shape run the unchanged `dense_affinities` +
    `blockwise_mapping`. The branch has no env toggle, no try/except and no host read. `col_start_id` and
    `row_offsets_start` are `torch.zeros(1, int32)` graph tensors, as in vllm-neuron's non-sharded branch, and
    `expert_start` stays a tensor input (one NEFF for all ranks).
- **CPU exactness evidence** (scratch scripts outside the repo, Neuron SDK 2.33 image packages):
  - Setup: the production helpers ran with both NKI kernels executed by the libtorch-lite HOP CPU dispatch
    (`NKI_SIMULATOR=1`, LNC2 grid). The seam's 12 routings were built as `seam/seam.py` builds them (pinned
    capture, real `/model` gate, synthetic seed 0, localhot), over all 32 EP ranks.
  - Seam: 384 / 384 rank-cases are bitwise equal to round 2 in dtype, shape and bits for the affinities, tpi,
    b2e, N, A and conditions. The exact `moe_cte` arguments of `routed_nki_cte_hybrid` (kernel stubbed) also
    match round 2.
  - Edges: 99 / 99 rank-cases pass. They cover expert loads of 0, 255, 256, 257 and T; an all-zero rank; all
    tokens on expert 0 / 7 / 8 / 15; the NC0/NC1 boundary; NC1-only experts; one token per expert; exact block
    multiples; and A = N. Each runs at ranks 0 / 13 / 31 and T = 1024 / 2048 / 4096.
  - Negative control: a mapping built from one changed assignment is detected.
  - Trace: `torch.compile(fullgraph=True)` of `routed_auto` at T = 1024 / 2048 / 4096 gives one graph with
    both NKI calls, no scatter or index_put, and a cumsum only over [E_L]. The round-2 graph has `scatter_add`,
    `scatter` and the [T, E_L] cumsum. `compile_nki` (BIR, trn2) compiled both kernels at all three shapes.
  - Device: the seam's bitwise gate checks device exactness. Device time and throughput come only from the
    trusted round-3 evaluation; none are recorded here.

### Decode all-expert einsum: `einsum_all` (round 4, `auto` for E_L/6 < T <= 256)
Handoff evidence (`rounds/round4/`): after round 3, decode steps are mostly device-bound. `nki_tkg_all` streams the
16 local experts' 157 MB (`w_gu` 105 MB + `w_down` 52 MB at E_L = 16, I_l = 640) at about 250 GB/s, while an
einsum over the expert layout reads weights at ~600-900 GB/s on one core (`logs/moe/bandwidth_probe.jsonl`, see
Timing). Round 4 keeps the all-expert semantics and changes only how the work is expressed.

- **Formulation** (`routed_einsum_all`, op for op the measured probe `dense_probe` in `rounds/round4/kbench.py`):
  `local_routing` + `dense_affinities` give the fp32 [T, E_L] affinities (0 = unselected), the operand
  `nki_tkg_all` also gets. Then `gu = einsum("th,ehj->etj", x, w_gu.reshape(E_L, H, 2I)).view(E_L, T, 2, I)`,
  `h = silu(gu[:, :, 0]) * gu[:, :, 1]`, `h = (h * aff.t().unsqueeze(-1)).to(x.dtype)` and
  `out = einsum("eti,eih->th", h, w_down)` in x.dtype. Shapes are static. There is no capacity, no host read and no
  data-dependent Python, and the BF16 weights are never upcast.
- **Exactness**: every local expert runs on every row. Unselected (token, expert) pairs and non-local slots have
  affinity exactly 0, so their h rows are 0 and add nothing. Because down is linear, each selected expert
  contributes w * down(silu(gate x) * up x), so no assignment is dropped. Only the rounding order differs from
  `nki_tkg_all`'s POST_SCALE: the affinity scales h in fp32 before the BF16 rounding of the down input, and the
  expert sum accumulates inside the one (e, i) contraction.
- **Kernel numbers** (ms, `rt.device_bench` medians, critical EP rank 0 / 6 / 6 / 6 / 20, real layer-0 weights
  and routing, EP32/TP1, one NeuronCore):

  | impl | T=16 | 32 | 64 | 128 | 256 | source |
  |---|---|---|---|---|---|---|
  | `nki_tkg_all` (round-3 `auto`) | 0.557 | 0.585 | 0.645 | 0.885 | 1.489 | `kbench-decode2.json` (`kbench-decode.json`: 0.559 / 0.586 / 0.649 / 0.886 / 1.491) |
  | einsum probe (this formulation) | 0.350 | 0.363 | 0.400 | 0.474 | 1.247 | `kbench-einsum.json` |
  | `torch_dense` | 0.542 | 0.628 | 1.651 | 2.745 | 5.135 | `kbench-decode.json` |
  | `nki_cte_hybrid` | 0.465 | 0.729 | 0.797 | 0.989 | 1.109 | `kbench-decode2.json` |
  | `nki_tkg` (selective) | 2.593 | 5.013 | 9.819 | 19.406 | - | `kbench-decode.json` |

  Against `nki_tkg_all` the probe is -37 / -38 / -38 / -46 / -16 %, for example 0.645 -> 0.400 ms at T = 64, the
  canonical Profile A decode width (8 groups x B = 4 x 2 rows). At T = 512, `nki_tkg_all` takes 2.88 ms and the
  hybrid 1.00 ms. T in (256, 512] is outside this round and stays on `nki_tkg_all`.
- **Reached shapes**: decode and MTP-decode MoE calls see the world-gathered rows, T = DP x N, or 32 x N when the
  per-group row count N is not a multiple of TP (`world_gather_rows`). Profile A (N = 2B, DP 8, TP 4) gives
  T = 64 / 32 / 64 / 128 / 256 for B = 1 / 2 / 4 / 8 / 16. Profile B decode (N = B, DP 4, TP 8) gives
  T = 32 / 64 / 128 / 32 / 64. All of them take `einsum_all`. Prefill (T = 1024 / 2048 / 4096 on
  `nki_cte_hybrid`, and Profile B's T = 512 on `nki_tkg_all`) runs unchanged code.
- **Numeric policy** (`handoff.json` `numeric_policy`): numerically preserving within the pre-existing BF16
  operator tolerance. Decode MoE is **not** bitwise identical to round 3, because the scaling and accumulation
  order changes. Prefill and T in (256, 512] are **bitwise** identical, since they run the same code. The seam
  compares its T = 1024 / 2048 / 4096 cases bitwise with the frozen round-2/3 outputs. It holds the decode cases
  (T = 16 / 64 / 128 / 256 x real / uniform / skewed / localhot) to an aggregate error below 2e-2 and a per-row
  error below 5e-2 against the CPU FP32 reference. The round-3 `nki_tkg_all` device baseline is <= 0.0052
  aggregate and <= 0.0058 per row (`r3-decode-baseline.json`).
- **CPU evidence** (editor CPU, untracked scratch scripts; these are CPU BF16 numerics, not device numerics). The setup is the production `routed_auto` -> `einsum_all` in BF16 on all 32 EP shards of the real
  layer-0 weights, summed in fp32, against `R.routed_experts`. The routings are built as the seam builds them
  (pinned capture). Aggregate / per-row max rel err:

  | T | real | uniform | skewed | localhot |
  |---|---|---|---|---|
  | 4 | 0.0030 / 0.0044 | 0.0042 / 0.0047 | 0.0045 / 0.0049 | 0.0049 / 0.0058 |
  | 16 | 0.0030 / 0.0044 | 0.0048 / 0.0058 | 0.0041 / 0.0060 | 0.0045 / 0.0061 |
  | 64 | 0.0029 / 0.0056 | 0.0042 / 0.0055 | 0.0041 / 0.0051 | 0.0042 / 0.0061 |
  | 128 | 0.0029 / 0.0056 | 0.0047 / 0.0077 | 0.0042 / 0.0059 | 0.0042 / 0.0061 |
  | 256 | 0.0029 / 0.0056 | 0.0042 / 0.0058 | 0.0042 / 0.0070 | 0.0041 / 0.0061 |

  Dropping one assignment (T = 64 real, token 0 slot 0) moves that row by 0.37. `torch.compile(fullgraph=True)`
  of `routed_auto` at T = 4..256 gives one graph with two BF16 x BF16 bmm, no host-sync op and no fp32 copy of
  the weights. Device time and throughput come only from the trusted round-4 evaluation; none are recorded here.

### Scatter-free affinities in `einsum_all` (round 6, T >= 32)
Handoff evidence (`rounds/round6/`, retained round-4 code, critical EP rank, real layer-0 weights and routing,
`rt.device_bench` medians in ms). At T = 64, `einsum_all` takes 0.400, 0.286 without the affinities (no build, no
scaling) and 0.238 as a pure weight stream. `local_routing` + the scatter `dense_affinities` alone take 0.123
(0.088 / 0.171 at T = 16 / 128; `kbench-einsum2.json`). The same affinities from `_dense_affinities_select` take
0.022 / 0.022 / 0.021 (`kbench-einsum3.json`). Round 6 changes only the affinity line of `routed_einsum_all`.
Round 5 froze the identical line under a bitwise policy and was rejected (see Numeric policy).

- **Formulation**: `aff = _dense_affinities_select(w, lid, E_L) if T >= 32 else dense_affinities(w, lid, E_L)`.
  T = `x.shape[0]` is the static row count, so the branch is Python on a shape: there is no tensor predicate, host
  read, env toggle or fallback. Everything else is the round-4 formulation, and the op sequence is that of the
  measured probe `einsum_select` in `rounds/round6/kbench.py`. The affinities are value-identical to the scatter's
  (round-3 **Affinities** bullet: top-k ids are distinct and non-local slots carry +0 at lid 0, so each (t, e) has
  at most one nonzero term). No assignment is dropped.
- **Threshold**: the probe against production `einsum_all`, in ms (T = 64 / 128 from `kbench-einsum3.json`, the
  others from `kbench-einsum4.json`):

  | T | 4 | 8 | 16 | 32 | 48 | 64 | 128 | 256 |
  |---|---|---|---|---|---|---|---|---|
  | production (round 4) | 0.344 | 0.346 | 0.351 | 0.364 | 0.384 | 0.400 | 0.474 | 1.247 |
  | `einsum_select` | 0.279 | 0.404 | 0.406 | 0.276 | 0.278 | 0.281 | 0.276 | 0.347 |
  | change | -19 % | +16 % | +16 % | -24 % | -28 % | -30 % | -42 % | -72 % |

  The select-sum is slower at T = 8 and 16, hence the rule T >= 32, and T < 32 keeps the scatter. T = 4 also gains,
  but no production decode call has T < 32 (see Reached shapes).
- **Reached shapes**: decode and MTP-decode MoE calls see T = DP x N, or 32 x N when the per-group row count N is
  not a multiple of TP (`world_gather_rows`, `Layout.sliced`), so T >= 32 for every N >= 1 and every such call takes
  the new branch: Profile A T = 64 / 32 / 64 / 128 / 256 and Profile B T = 32 / 64 / 128 / 32 / 64 for
  B = 1 / 2 / 4 / 8 / 16. Only the seam's T = 16 cases keep the scatter. Prefill (T >= 512: `nki_tkg_all` at 512,
  `nki_cte_hybrid` above) never reaches `routed_einsum_all` and runs unchanged code.
- **Numeric policy** (`handoff.json` `numeric_policy`): numerically preserving within the pre-existing BF16 operator
  tolerance. Decode is **not** bitwise identical to round 4: the affinity values are identical, but the changed
  compiled graph may round and accumulate differently. Prefill is **bitwise** identical. The gate values are the
  pre-existing ones used since round 2 and in round 4, and no new tolerance is introduced. The decode seam cases
  (T = 16 / 64 / 128 / 256 x real / uniform / skewed / localhot) must stay below 2e-2 aggregate and 5e-2 per row
  against the CPU FP32 reference, and the prefill cases (T = 1024 / 2048 / 4096) must equal the frozen round-2/3/4
  outputs bit for bit.
  - Disclosure (`rounds/round6/round5-seam-evidence.json`): round 5's hardware seam of the identical line was within
    these tolerances in all 28 cases (aggregate <= 0.00546, per row <= 0.00765). Against the round-4 outputs it was
    bitwise equal at T = 16 / 128 but not at T = 64 / 256 (max |Δ| 1.97e-3 at T = 64 real), which failed round 5's
    bitwise gate. Those 8 cases stayed at <= 0.00423 aggregate and <= 0.00611 per row. At T = 64 the errors rose
    from round 4's 0.0023-0.0037 aggregate / 0.0045-0.0059 per row (`r4-seam-baseline.json`) to
    0.0029-0.0042 / 0.0051-0.0061, which equal to four decimals the editor-CPU BF16 values of this formulation in
    the round-4 CPU table above.
- **CPU evidence** (editor CPU, untracked scratch scripts with every Neuron import blocked; CPU numerics, not device
  numerics):
  - `_dense_affinities_select` equals `dense_affinities` in values, signbits, dtype and shape in 2304 / 2304
    rank-cases: T = 16 / 32 / 48 / 64 / 128 / 256 x the seam's four routings x all 32 EP ranks x `expert_start`
    as an int, a 0-d tensor and the engine's [1] tensor. 78 / 78 edge cases also match (no local slot, zero and -0
    weights, all slots local).
  - `torch.compile(fullgraph=True)` of `routed_auto` and of `moe_block` gives one graph with no host-sync op. At
    T >= 32 it has no scatter: 1 `arange`, 10 `eq` / `where` / `scalar_tensor`, 9 `add` and their slices replace
    `zeros` + `scatter_add`, and both BF16 bmm are unchanged. At T = 4 / 8 / 16 / 31 the ATen graph equals round
    4's, `scatter_add` included.
  - The BF16 `routed_auto` on the real EP32 shards equals a1581c4's per rank and summed over ranks in
    1056 / 1056 comparisons (T = 4 / 8 / 16 / 32 / 48 / 64 / 128 / 256 x the seam's four routings), and a 1 %
    change of one local routing weight is detected. This is informative only: the device graph compiles
    differently, and the seam is the gate.
  - Device time and throughput come only from the trusted round-6 evaluation; none are recorded here.

### Static balanced expert placement (round 9, engine loader, weights only)
Handoff evidence (`rounds/round9/HANDOFF.md`, `rounds/round9/handoff.json` `measurement_evidence`; retained round-8
code 0914b38; `tick9/`). In the Tick 9 device profile of an A prefill step (254.7 ms), the MoE world reduce-scatter
takes 0.15 ms at minimum but 1.24 ms at the median (63.9 ms per step): it waits for the slowest rank's MoE compute.

- **Imbalance** (all 32 ranks, op granularity, `tick9/moe-imbalance-*.json`): per layer the slowest rank's MoE takes
  2.87 ms against a mean of 1.76 ms. Σ_L (max − mean) is 53.2 ms per A prefill step (54.1 ms for B), and the
  slowest rank changes from layer to layer.
- **Why** (`tick9/moe-load-*.json`, the world-gathered MoE rows through the production fp32 router):
  - Under the workload's random-token prompts a handful of experts per layer take 60-99 % of all 4096 tokens
    (layer 5: 3931; layer 20: 4074 and 4068), and only 370-440 of 512 experts are active.
  - The `nki_cte_hybrid` per-rank cost fits 0.94 ms + 0.065 ms per active 256-row block (R² 0.95, 1536
    rank-layers), and the contiguous ranges put several hot experts on the same ranks.
  - The skew is stable: the per-layer load correlation across three seeds and both shapes is 0.984 on average (min
    0.897), and the top-8 hot experts overlap 7.2 of 8.
- **Table** (`engine/moe_placement.json`, a byte copy of `rounds/round9/moe_placement.json`, sha256
  `b9cc027ff9593c82df3435a1329536240631869def7bfbb674947e257aa1f32a`): for each main layer 0..47, `phys_to_global[p]`
  is the global expert at physical slot p, and EP rank r owns slots [16r, 16r + 16).
  - Greedy LPT on expected active 256-row blocks, 16 experts per rank, sorted by id within a rank, built from the
    routing statistics of seeds A, A-s1 and B. The held-out seed A-s2 and the evaluator's prompts were not used.
  - The cost model predicts a critical path of 135.9 → 99.0 ms on A-s2 (−36.8 ms per step; about −40 ms on the
    training seeds).
- **Loader** (`engine/weights.py`; nothing else changes):
  - `moe_placement(layer)` returns a fresh list of the table's `phys_to_global` for layers 0..47 (the JSON next to
    `weights.py` is read once) and None otherwise.
  - For main layer i with pl = `moe_placement(i)`, rank r (ep_rank = r // moe_tp, E_L = 512 / ep,
    e0 = ep_rank·E_L) reads exactly the global expert rows `pl[e0:e0 + E_L]` of `mlp.experts.gate_up_proj` /
    `down_proj`, in that order: `SlicedCheckpoint.expert_rows`, one safetensors `get_slice` per run of consecutive
    ids, then `torch.cat`. The whole 512-expert tensor is never read.
  - The router gate rows are permuted to physical order, `gate = gate[pl]` (gate[p] = original gate[pl[p]]), so the
    unchanged router emits physical ids directly.
  - `expert_start` stays e0 (physical numbering). `local_routing`, `routed_auto`, `nki_cte_hybrid`, `einsum_all`,
    the shared expert, `shard_moe_weights`, every region and every graph are unchanged. Only weight values change,
    so no graph recompiles.
  - The MTP layer keeps the contiguous rows [e0, e0 + E_L) and its original gate.
  - There is no runtime id remap, env toggle, fallback or host synchronization.
- **Measured probe** (`ctl9-place`, the same loader change, never a candidate; block granularity, one replica,
  workload-like random prefill tokens; wall / device ms):

  | step | retained 0914b38 | placed | change |
  |---|---|---|---|
  | A prefill T=512/group, C=8192 | 258.7 / 255.4 | **219.0 / 216.4** | −15% |
  | B prefill T=1024/group, C=8192 | 297.6 / 292.5 | **259.7 / 256.4** | −13% |
  | A prefill, held-out seed s2 | 258.4 / 254.6 | **220.0 / 217.3** | −15% |
  | A decode B=4, C=16384 | 49.6 / 45.1 | 49.1 / 45.0 | unchanged |

  The all-rank MoE excess Σ(max − mean) drops 53.2 → 14.6 ms (`tick9/moe-imbalance-A-placed.json`), and every
  compile was a cache hit.
- **Expected effect** (`handoff.json` `expected_effect`): about −39 ms per A prefill step and −38 ms per B prefill
  chunk at C = 8192, about −2.7 s of prefill time per A replica (~70 prefill-containing steps). A TTFT p50 −10 to
  −13 %, B TTFT p50 −11 to −13 %, TPOT −0.5 to −1 %, A out tok/s about +3 to +5 % (subject to the ±2 %
  MTP-acceptance variability seen in round 8). Decode-only steps are unchanged.
- **Numeric policy** (`handoff.json` `numeric_policy`):
  - Selection is exact: over the permuted gate rows the router computes the same fp32 logits and selects, mapped
    back through pl, exactly the reference top-10 set.
  - Every (token, expert) contribution is the same computation; only its grouping into per-rank partial sums
    changes. The world reduce-scatter (prefill) and the decode all-expert einsum partials therefore round
    differently: within the pre-existing MoE operator tolerance (2e-2 aggregate / 5e-2 per row vs CPU FP32), not
    bitwise to round 8.
  - The 28 routed seam cases (`moe.py` unchanged) and all 10 QSA region cases (`qsa.py` unchanged) stay
    **bitwise**. No new tolerance.
  - Gate: the protected MoE seam (`seam/seam.py`, round-9 version, 42 cases) adds P1 table (the code root's
    `moe_placement` equals the frozen table), P2 selection (4096 real tokens), P3 placed routed numerics on device
    (T = 64 / 1024 / 4096 x real / uniform) and P4 loader (`load_rank_weights` gives bitwise the placed `gate` /
    `w_gu` / `w_down` and `expert_start = 16·ep_rank`; layers 0 and 5, EP ranks 0 / 13 / 31).
- **Provenance**: the table is a deployment-time placement derived from routing statistics of workload-like prompts
  with independent seeds. Correctness never depends on it: any permutation is exact in selection. For other traffic
  it stays correct but may balance less well.
- **CPU evidence** (editor CPU, untracked scratch scripts with every Neuron import blocked; checkpoint reads only):
  - P1: `moe_placement(L)` equals the frozen table for 48 / 48 layers and is None for 48.
  - P2: 0 of 4096 real layer-0 tokens select a different set. The production `torch_topk_first` router also gives
    bitwise the same weight per global id, and the placed logits equal the permuted reference logits bitwise.
  - P4 (the seam formulation on `torch.device("cpu")`): 6 / 6 cases bitwise with `expert_start = 16·r`. The rows
    are non-identity (layer 0, rank 0 holds global experts 130, 177, 181, ...), and no expert tensor is read whole.
  - The MTP layer (rank 13) loads rows [208, 224) with its original gate, bitwise equal to the 0914b38 loader.
    Against that loader (layer 0 + MTP, rank 13) only layer 0's `gate` / `w_gu` / `w_down` values change; keys,
    dtypes, shapes and scalars are equal.
  - Device time and throughput come only from the trusted round-9 evaluation; none are recorded here.

### Idle DP groups' rows get no routed-expert work (round 10, prefill `moe_block(live=...)`)
Handoff evidence (`rounds/round10/HANDOFF.md`, `rounds/round10/handoff.json` `measurement_evidence`; retained round-9
code 12e5ec8; `tick10/`). In profile B's real prefill steps one attention-DP group has a chunk (arrivals every 8 s,
one at a time per replica) and the other three run the engine's idle chunk of pad ids. All 4096 world-gathered rows
still enter the world MoE.

- **Mechanism** (`tick10/moe-load-B-g0.json`, the world-gathered rows re-routed on CPU with the placed gate):
  - The 3072 idle-group pad rows all route to the same 10–34 experts per layer, 12 blocks of 256 rows each.
  - The max-rank active-block count reaches 24–35 per layer against a mean of 11–14. With the Tick 9 cost model the
    per-rank MoE critical path over 48 layers is 138.8 ms, against 78.3 ms with only the busy group's rows.
  - In the B-occupancy device profile (rank 0, busy group) 22.1 ms of the step waits in the world reduce-scatter
    for the pad-expert ranks (`tick10/devattr-preB-g0-sg01-inherit.json`).
- **Change** (`ops/moe.py`, `engine/program.py`, `engine/engine.py`; nothing else):
  - `moe_block(x, w, router, routed, shared, live=None)`: when `live` (fp32 [T], one value per row) is given,
    `tw = tw * live[:, None]` right after the router and before `IMPLS["routed_experts"][routed]`. `live=None` is
    exactly the retained path (decode and every non-engine caller).
  - `program.moe_live_rows(lay, busy, T)` (fp32, CPU) follows `world_gather_rows`: under split DP, group-major T rows
    per group when T % tp == 0, otherwise tp copies of each group's T rows; without split DP, the group's own T
    rows. A busy group's pad tail stays 1.0; only whole idle groups are 0.0.
  - The MoE stage of the prefill-like phases (`prefill`, `mtp_prefill`) reads the step input `moe_live` and passes
    it as `live`. The decode-like closures and reads are unchanged.
  - `Engine.prefill_step` builds the mask once per step on the host from `items` (identical on every rank, no host
    sync) and passes it to the target prefill and the MTP prefill forward.
  - `run_regions` gives any prefill-like forward started without `moe_live` (warm-up idle steps, calibration /
    synthetic inputs, `decode_bench`, `precompile`) an all-ones mask of the same shape, dtype and device, so warm-up
    compiles exactly the graphs that measured steps run.
  - There is no env toggle, fallback, host synchronization, router / selection / precision change, capacity or
    dropping.
- **Why idle rows get no work**: an idle row's top-k weights become +0, so `local_routing` gives it zero local weights
  and its dense affinities (`dense_affinities` / `_dense_affinities_select`) are 0. The block mapping is built from
  `aff != 0`, so it assigns the row no block, and `nki_cte_hybrid`'s hardware loop runs only the busy rows' active
  blocks. `nki_tkg_all` (gathered rows <= 512: B at T = 128) still computes every local expert on every row, scaled
  by 0, so there the routed contribution is 0 at unchanged cost.
- **Numeric policy** (`handoff.json` `numeric_policy`):
  - Busy rows: `tw * 1.0` is bitwise `tw` (fp32) and the ids are untouched, so every busy (token, expert)
    computation is unchanged. Block positions shift, but each row of a 256-row block is computed independently of
    the rows sharing it and accumulated over its experts in the same order. Busy rows' MoE outputs, and therefore
    every request's outputs, are bitwise unchanged.
  - Idle rows' MoE output becomes the shared expert alone. Those rows are written only to scratch slot 0 / the NULL
    block and are never read by a request.
  - The 28 routed seam cases, the placement cases and all 10 QSA region cases stay bitwise. No new tolerance.
- **Compile cache**: the prefill and MTP-prefill regions that hold a MoE stage gain one input (`moe_live`) and one
  multiply, so they recompile once. Decode graphs are unchanged.
- **Gate** (protected MoE seam `seam/seam.py`, round-10 version, 47 cases): the 28 routed cases bitwise vs
  `r6-outputs-2dc4e4a`, placement P1–P4 as in round 9, and the idle cases:
  - I1–I4 (device, every one of the 32 placed EP shards): B layout 4 x 1024 rows with busy group {0} and {2}; A layout
    8 x 512 rows with busy groups {0, 3, 5} and {7}. Busy rows are real layer-0 MoE inputs; idle rows repeat one real
    row. `moe_block(..., live=mask)` busy rows must be bitwise equal to `moe_block(...)`, and idle rows bitwise equal
    to the shared expert alone.
  - I5 (CPU): `program.moe_live_rows` equals the `world_gather_rows` reference order (A / B layouts, a non-sliced T,
    all-busy, all-idle).
- **Measured probe** (`ctl10-idlemask`, the same change, never a candidate; block granularity, C = 8192; wall / device
  ms; `rounds/round10/HANDOFF.md`):

  | step | retained 12e5ec8 | probe | change |
  |---|---|---|---|
  | B prefill, 1 busy + 3 idle (B's real occupancy) | 300.6 / 297.9 | **231.2 / 226.1** | −23.1% |
  | A prefill, 1 busy + 7 idle | 267.8 / 265.5 | **189.9 / 186.5** | −29.1% |
  | B prefill, all groups busy | 258.8 / 255.3 | 257.7 / 252.9 | −0.4% |
  | A prefill, all groups busy | 218.9 / 215.5 | 218.0 / 214.4 | −0.4% |

  - Operator: for the 32 EP shards, with the busy group first and third, every busy row's MoE output is bitwise equal
    with and without the mask, per shard and summed (`tick10/idlemask-check.json`).
  - End to end (B layout with one busy group of four; A layout with three of eight, MTP): every emitted token and
    draft equals the retained engine's, B 16/16 steps (16 tokens) and A 16/16 steps (149 tokens)
    (`tick10/dump-compare.json`).
- **Expected effect** (`handoff.json` `expected_effect`): the B prefill forward at B's occupancy drops by about 69 ms
  at C = 8192 (similar absolute savings at C = 2048 / 4096). B TTFT p50 about −18 to −23 % (2.40 → about
  1.85–1.95 s), B TPOT about −2 to −4 %. A TTFT / TPOT within noise (64 of ~70 prefill forwards per replica have every
  group busy). Decode unchanged. A out tok/s is not expected to move beyond its single-tail-request variability.
- **CPU evidence** (editor CPU, scratch scripts outside the repository with every Neuron import blocked; no device):
  - I5: the seam's five `MASK_CASES` pass (verbatim reference formula). Every profile bucket gives a contiguous fp32
    CPU mask, and non-split layouts give the group's own T rows. Against the row order that `world_gather_rows` and
    the sequence-parallel world all-gather actually produce (all-gather simulated as a rank-order concatenation),
    the mask matches in 14 layouts: A / B buckets, T = 6 at tp 4, T = 12 at tp 8, all-busy and all-idle.
  - `moe_block` on one random shard (16 local experts, H 2560, I 640, `torch_dense`, also `torch_gather` and
    `einsum_all`), idle groups repeating one row and a busy group after an idle one: busy rows `torch.equal`; idle
    rows `torch.equal` to the shared expert alone (unmasked, they are not); `live=None` bitwise the default call.
  - Block mapping (`nki_cte_hybrid`'s operands on CPU, B layout 4 x 1024, busy {0}, the shard owning the idle row's
    top expert): active blocks 28 → 16, idle rows in the mapping 3072 → 0, and the 371 busy (token, expert)
    assignments are identical. `_dense_affinities_select` equals `dense_affinities`.
  - Stage lists against 12e5ec8 (A / B profile layouts, a replicate layout, the 4-layer slice): decode and MTP-decode
    stages, MoE closures (bytecode) and regions are identical. In prefill / MTP prefill only the 48 (+1 MTP) MoE
    stages read `moe_live`, and exactly the regions holding one gain that single input (13 of 15 block regions;
    template counts unchanged). The dynamo FX graph of `moe_block(live=None)` equals 12e5ec8's; with `live` it gains
    one placeholder, one index and one multiply.
  - Device time, accuracy and throughput come only from the trusted round-10 evaluation; none are recorded here.
- **Validation recipe** (CPU, no device; a copy of seam I5, run from the repository root with the Neuron imports
  stubbed out):

  ```bash
  python3 -I -c "import sys,types; sys.path.insert(0,'.')
  sys.modules['libtorch_neuronx_lite']=types.ModuleType('libtorch_neuronx_lite')
  sys.modules.update(dict.fromkeys(('vllm_neuron','nki','nkilib','torch_neuronx')))
  import torch; from flashnext.neuron.engine import program as P
  for W,tp,T,b in ((32,4,512,(0,3,5)),(32,8,1024,(2,)),(32,4,6,(1,)),(32,8,1024,(0,1,2,3)),(32,4,512,())):
      dp=W//tp; rep=T if T%tp==0 else tp*T
      ref=torch.tensor([1.0 if g in b else 0.0 for g in range(dp) for _ in range(rep)])
      got=P.moe_live_rows(P.Layout(W,tp,True),[g in b for g in range(dp)],T)
      assert got.dtype==torch.float32 and got.device.type=='cpu' and torch.equal(got,ref),(W,tp,T,b)
  print('I5 ok')"
  ```

### Decode active-expert kernel: `active` (round 12, `auto` for 2 < T <= 32)
Handoff evidence (`rounds/round12/HANDOFF.md`, `handoff.json` `measurement_evidence`; retained round-11 code f75e235;
`tick12/`). In profile B every decode forward's MoE input is T = 32 world rows: each of the 4 DP groups' single request
row, gathered as 8 TP copies (`world_gather_rows`), so only 4 distinct tokens. `einsum_all` streams all 16 local experts
for them (157 MB per rank and layer, 0.276-0.280 ms per call): 11.5 ms (41 %) of B's 28.2 ms decode device time. Real
decode routing leaves the busiest EP rank with about 3.5 of 16 active local experts, and an inactive expert (dense
affinity 0 for every token) adds exactly 0.

- **Kernel** (`moe_active_nki.moe_active_tkg(xT, w_gu, w_down, affT, act, n_half)`, a plain function; `moe.py` applies
  `nki.jit` and calls it on the LNC2 grid `[2]`, as the other NKI kernels here):
  - Operands: xT [H, T] bf16 (T <= 128); w_gu [E_L, H·2·I] and w_down [E_L, I·H] bf16, row e = expert e's [H, 2, I] /
    [I, H] block (the device layout, flattened as views); affT [E_L, T] fp32 dense local affinities; act [E_L, 1] int32,
    the active local ids in ascending order, then the inactive ones; n_half [1, 1] int32 = ceil(n / 2). Output
    parts [2, T, H] fp32 (shared HBM), program p's partial sum.
  - Loop: n_half is loaded into a register and drives `nl.fori_loop(0, n_reg, body)`, the same trip count on both
    programs. Program p keeps its list position in an SBUF counter (p, then +2 per trip) and at trip j computes the
    WHOLE expert at position 2j + p. For an odd n, program 1's last trip takes the first inactive expert, whose affinity
    column is 0. Every buffer the loop writes (x^T tiles, one expert's weight rows, expert id, counter, affinity column,
    h, h^T, all PSUM tiles, the accumulator) is allocated before the loop.
  - DMA (per trip): the expert id is read from `act` at the counter by a runtime-offset DMA. The expert's weights then
    arrive as full contiguous rows through hardware-DGE runtime-offset DMAs (`.ap(pattern, offset, scalar_offset=<id>,
    indirect_dim=0)`, `dge_mode=hwdge`), alternating the Sync and Scalar queues: one [128, 2I] gate|up load per 128-row
    H tile (20 loads of 2560 B rows) and one [128, H] down load per 128-row I tile (5 loads of 5120 B rows). Last, the
    expert's affinity row arrives as a [T, 1] column. The Tick 12 DMA microbenchmark measured this scheme at 553 GB/s
    (17.8 µs per expert, on par with einsum_all's static stream); splitting I across the programs (640 B row segments)
    reached only ~256 GB/s.
  - Math: gate and up = x @ w with the 20 x^T H tiles [128, T] stationary and the weight columns moving in chunks of
    <= 512 (one 2 KB PSUM bank of fp32; at I_l = 640 the chunks are 512 + 128 columns, gate column i and up column i in
    the same chunk), fp32 PSUM accumulation over the H tiles. h = silu(gate) * up in fp32, times the affinity column
    (fp32 per-row scalar), rounded once to BF16. h^T per 128-row I tile on the Tensor Engine (bit-exact transpose).
    down = h @ w_down per 512-column H chunk, accumulated over the 5 I tiles in fp32 PSUM and added into an fp32 SBUF
    accumulator [T, H], zeroed before the loop; after the loop the accumulator is written to parts[p].
- **Wrapper** (`routed_active`, appended after `IMPLS`, registered as `IMPLS["routed_experts"]["active"]`):
  - `local_routing` + `_dense_affinities_select` (value-identical to `dense_affinities`, no scatter) at every T.
  - The active list is built on device with static shapes, no scatter and no host read: used = `(aff != 0).any(0)`,
    n = `used.sum()`; pos[e] = `cumsum(used) - 1` for a used expert, else n + `cumsum(1 - used) - 1`;
    act[j] = Σ_e e·[pos[e] == j] (an [E_L, E_L] compare-and-sum); n_half = (n + 1) // 2.
  - Call: `_ACTIVE[2](x.t().contiguous(), w_gu.reshape(E_L, H·2·I), w_down.reshape(E_L, I·H), aff.t().contiguous(),
    act, n_half)`; the result is `parts.sum(0)` in fp32, then `.to(x.dtype)`.
  - `_ACTIVE` is built at import (`_make_active_kernel`: `wrap_nki(nki.jit(moe_active_tkg))`, None when nki or
    libtorch_neuronx_lite cannot be imported), because an nki.jit kernel cannot be defined while dynamo traces.
  - T > 128 raises ValueError and a missing kernel raises RuntimeError. There is no fallback and no env toggle.
- **Dispatch** (`routed_auto`): the one `T <= 256` line is edited in place to
  `return (routed_active if T <= 32 else routed_einsum_all)(...)`, and two docstring lines are edited in place. No line
  of moe.py before the appended section moves, so graphs that do not use the new path keep their traced line metadata.
  With E_L = 16, T = 3..32 take `active` and T = 33..256 keep `einsum_all`; T = 1 / 2 and T > 256 are unchanged.
- **Crossover** (`tick12/moeactive-hw5.json`, hardware, kernel level): the kernel costs about 0.08 ms + 0.045 ms per pair
  of active experts (0.12 / 0.17 / 0.26 / 0.40 ms at 1 / 3-4 / 8 / 13 active), against 0.276-0.280 ms for `einsum_all`
  at any count; break-even is about 8 active experts.
  - T <= 32 covers profile B's decode (T = 32 = 4 tokens x 8 copies, about 3.5 active at the busiest rank).
  - In profile A it covers the MTP decode (T = 32) and decode steps with <= 2 requests per group (T = 16 / 32). Those
    shapes carry up to 32 distinct tokens, about 8-9 active experts at the busiest rank: about break-even per call
    (±0.03 ms).
  - A's 4-request decode (T = 64, 10-13 active) keeps `einsum_all`.
- **Exactness and numeric policy** (`handoff.json` `numeric_policy`):
  - An inactive local expert has affinity exactly 0 for every token. It contributed exactly 0 in `einsum_all`, so
    skipping it changes no math.
  - Every active expert is computed exactly once: the 2·ceil(n/2) >= n trips cover list positions 0..n-1, one trip per
    position. So every token's local top-k contributions are computed and none is dropped.
  - A rank with n = 0 runs zero trips and returns the zeroed accumulator (exact zeros).
  - The rounding differs from `einsum_all`: gate/up stay fp32 through SiLU and the up product (einsum_all rounds them to
    BF16); the affinity scales h in fp32 before its BF16 rounding (as in einsum_all); the expert sums (each program's
    experts, then the two partials) accumulate in fp32 with one BF16 rounding at the end.
  - Decode outputs for 2 < T <= 32 are therefore within the pre-existing MoE operator tolerance (aggregate
    rel_err < 2e-2, per-row max < 5e-2 vs CPU FP32), not bitwise; device greedy outputs can change by near-tie flips.
    T > 32 (A's main decode, prefill) runs unchanged code and stays bitwise. No new tolerance.
  - Gate (protected MoE seam `seam/seam.py`, round-10 version, 55 cases): T = 4 / 16 / 32 x real / uniform / skewed /
    localhot within that tolerance; T = 64 ... 4096 bitwise against the 24-file subset of the r6 outputs; placement P1-P4
    and idle I1-I5 as before. Orchestrator controls: f75e235 55/55 (T <= 32 at agg 2.9-4.3e-3), the probe 55/55 (T <= 32
    at agg 1.9-3.0e-3), and a floor(n/2) trip count fails 10 of its 12 T <= 32 cases.
- **Compile cache and expected effect** (`handoff.json` `expected_effect`; probe service timelines, single runs):
  - Decode graphs with T <= 32 compile once with the new kernel (probe warm-up: B 625 -> ~1020 s, A 687 -> ~922 s).
  - B decode step 33.93 -> 29.73 ms; B TPOT p50 about -9 to -13 % (probe 37.60 -> 33.37 ms); B TTFT p50 about 0 to -3 %.
  - A TPOT and TTFT unchanged within the band; A out tok/s is not decisive.
  - Device time and throughput come only from the trusted round-12 evaluation; none are recorded here.
- **CPU evidence** (editor CPU, scratch scripts outside the repository; NKI CPU simulator and local BIR / NEFF compiles,
  no device):
  - Kernel simulation (`nki.simulate`, `NEURON_LOGICAL_NC_CONFIG=2`, H 2560, I 640, E_L 16, random BF16 weights, random
    active subsets):
    - T = 4 / 16 / 32 x n = 0 / 1 / 2 / 3 / 8 / 15 / 16 are within 3.6e-5 of an fp32 numpy reference with h rounded to
      BF16 (21 / 21), and n = 0 gives exact zeros.
    - Trip count, with every expert given a nonzero affinity so each computed position shows: parts[p] equals the sum
      over list positions {2j + p : j < ceil(n/2)} (<= 3.4e-4) and is >= 0.34 off for ceil(n/2) ± 1 trips (11 / 11).
    - A floor(n/2) trip count misses the last active expert for every odd n (9 / 9 detected, rel err 0.11-1.0).
  - Compiled form (`compile_to_bir`, trn2, LNC2):
    - At T = 4 / 16 / 32 / 64 the instruction streams of both programs (372 / 372 instructions) are field-for-field
      identical to the probe kernel's BIR in the shared NKI cache: opcodes, engines and DMA queues, DGE modes, access
      patterns and runtime-offset expressions, accumulate flags, and the 33 tensor allocations in order. The references
      are `moe_active_kernel_v4` at T = 32 / 64 and the integrated probe root's `flashnext.neuron.ops.moe_active_nki` at
      T = 4 / 16 / 32.
    - The only difference is the loop register's position in the allocation list, because the PSUM tiles are allocated
      before the loop.
    - The neuronx-cc backend compiles the kernel to a NEFF at T = 4 / 16 / 32 / 128.
  - Wrapper end to end (real layer-0 weights, the sha-pinned seam capture, shards from `shard_moe_weights(...)` on CPU,
    routings built as `seam/seam.py` builds them, `_ACTIVE` replaced by a shim running the simulated kernel):
    - T = 32 real on EP ranks 0 / 2 / 5 (n = 8 / 9 / 7) and T = 4 localhot on rank 0 (n = 15) are 2.2-2.3e-3 from
      `einsum_all` on fp32 copies of the same shard. Ranks with n = 0 return exact zeros.
    - The device-built act list and n_half are exact.
    - The production `_ACTIVE` (libtorch-lite NKI HOP, CPU dispatch with `NKI_SIMULATOR=1`) gives the shim's output
      bitwise.
  - Seam replica on CPU (all 32 EP shards through `routed_auto`, summed in fp32 vs `R.routed_experts`): the 12 decode
    cases are at aggregate 1.88-2.96e-3 and per-row max <= 3.44e-3. Where the probe's hardware run has the same case
    (`tick12/moeactive-hw*.json`), the values agree to three digits (T = 4 real 1.88e-3 / 2.51e-3, T = 32 uniform
    2.80e-3 / 3.44e-3). The busiest rank has 3 / 6 / 9 active experts for real routing at T = 4 / 16 / 32.
  - Dispatch: `routed_auto` calls `routed_active` for T = 3 / 4 / 8 / 16 / 31 / 32 and `routed_einsum_all` for
    T = 33 / 48 / 64 / 128 / 256; T = 1 / 2 / 257 / 512 / 513 / 1024 are unchanged.
  - Trace: `torch.compile(routed_auto, fullgraph=True)` at T = 4 / 16 / 32, with a torch stub for `_ACTIVE` and with
    the real HOP, gives one graph with no break.
    - Its ATen graph has no scatter, nonzero, index_put, masked op or `_local_scalar_dense`, and its cumsums run over
      [E_L].
    - At T = 64 / 128 / 256 the ATen graph of `routed_auto` equals f75e235's and the CPU outputs are bitwise equal.
- **Validation recipe** (CPU, no device; run from the repository root). The first command must show only lines 622-623
  (docstring) and 635. The second simulates the kernel (n = 0, odd n, n = 16) against the fp32 reference and checks
  the dispatch:

  ```bash
  diff <(git show f75e235:flashnext/neuron/ops/moe.py) <(head -n 711 flashnext/neuron/ops/moe.py)
  NEURON_LOGICAL_NC_CONFIG=2 python3 -I -c "import sys, math; sys.path.insert(0, '.')
  import numpy as np, ml_dtypes, nki, torch
  from flashnext.neuron.ops import moe as M
  from flashnext.neuron.ops.moe_active_nki import moe_active_tkg
  bf, H, I, E = ml_dtypes.bfloat16, 2560, 640, 16
  rng = np.random.default_rng(0)
  wg = (rng.standard_normal((E, H, 2, I), np.float32) * .02).astype(bf)
  wd = (rng.standard_normal((E, I, H), np.float32) * .02).astype(bf)
  k = nki.simulate(nki.jit(moe_active_tkg)[2])
  for T, n in ((4, 0), (4, 3), (32, 3), (32, 16)):
      a = np.sort(rng.choice(E, n, replace=False)); act = np.r_[a, np.setdiff1d(np.arange(E), a)].astype(np.int32)
      x = rng.standard_normal((T, H), np.float32).astype(bf); aff = np.zeros((E, T), np.float32)
      aff[a] = rng.uniform(.05, .5, (n, T))
      out = k(np.ascontiguousarray(x.T), wg.reshape(E, -1), wd.reshape(E, -1), aff, act.reshape(E, 1),
              np.array([[math.ceil(n / 2)]], np.int32)).sum(0)
      xf, ref = x.astype(np.float32), np.zeros((T, H), np.float32)
      for e in a:
          g, u = xf @ wg[e, :, 0].astype(np.float32), xf @ wg[e, :, 1].astype(np.float32)
          ref += (g / (1 + np.exp(-g)) * u * aff[e][:, None]).astype(bf).astype(np.float32) @ wd[e].astype(np.float32)
      err = np.linalg.norm(out - ref) / max(np.linalg.norm(ref), 1e-30)
      assert (out == 0).all() if n == 0 else err < 1e-3, (T, n, err)
      print('kernel T', T, 'n_active', n, 'rel_err', err)
  seen = []
  for nm in ('routed_active', 'routed_einsum_all'):
      setattr(M, nm, (lambda nm: lambda x, *a: (seen.append(nm), x)[1])(nm))
  for T in (4, 16, 32, 64):
      seen.clear()
      M.routed_auto(torch.zeros(T, H), torch.ones(T, 10), torch.zeros(T, 10, dtype=torch.long), torch.zeros(E, 1, 2, I), None)
      assert seen == ['routed_active' if T <= 32 else 'routed_einsum_all'], (T, seen)
  print('dispatch ok')"
  ```

### AgentX port: `nki_cte_hybrid` for T in (256, 512], decode MoE on unique rows
Two step-level changes measured at profile X (attention DP4 x TP8, EP32, `E_L` = 16) on the AgentX branch.

- **`auto` takes `nki_cte_hybrid` for 256 < T <= 512** (was `nki_tkg_all`). The reached shape is a T = 128 prefill
  chunk under split DP at TP 8: 4 groups x 128 sliced rows = 512 gathered rows (profiles B and X; profile A's
  prefill rows are >= 1,024 and its decode rows <= 256, so it never reaches this range). The kernel table above has
  `nki_tkg_all` at 2.88 ms and the hybrid at 1.00 ms for T = 512. Both are exact (every assignment computed, nothing
  dropped, the same routing and fp32 affinities, idle groups' rows masked by `live`), but different kernels: moe_tkg
  computes every local expert on every row, moe_cte only the active 256-row blocks, so the per-expert tiling and the
  order of the across-expert accumulation differ. The output is within the BF16 operator tolerance, not bitwise
  equal to `nki_tkg_all`.
- **Decode MoE on unique rows** (`program.py` `DEDUP_ROWS`, `world_block(dedup=True)`): under split DP a decode
  batch of N rows per group with N % tp != 0 is gathered "dup" (every rank's copy: world x N rows, each group's tp
  copies bitwise equal). For N = 4 (decode B = 4 at TP 8) the MoE block runs on the TP-rank-0 copy of each group
  (dp x N = 16 rows) and its partial is expanded back to the gathered layout, so the reduce-scatter returns each rank
  its group's full sum as before. The layout transform itself is exact (a CPU world simulation with a fixed routed
  impl is bitwise equal: `tests/test_moe_dedup.py`). On device `auto` then picks `active` on 16 rows instead of
  `einsum_all` on 128 rows: the AgentX branch measured 1 bf16 ulp, within the BF16 operator tolerance, not bitwise.
  N = 1 (32 rows, already `active`) and sliced batches (N % tp == 0, e.g. B = 8 at TP 8, every B at profile A) keep
  the original call.


### FP8 experts without the whole-layer dequant: `fp8` (AGENTX_2CHIP, EP8, `E_L` = 64)
Before: `moe_block` dequantized all 64 local experts of the layer to BF16 in-graph on every call (`expert_weights`,
0.63 GB written and read again per MoE layer and step, the same bytes as the NEFF's scratch transient), then ran
`routed_auto` on them. `routed_auto`'s decode thresholds were tuned at EP32 (`E_L` = 16): at `E_L` = 64 it takes
`nki_tkg` for 2 <= T <= 10, ~3x slower than `active` there (plan 3 probe, j41: 68 ms per 48-layer step at B8).

Now (`moe_routed` "fp8", engine/config.py `AGENTX_2CHIP_IMPLS`, the profile's engine kwargs): `moe_block` hands an
FP8-native impl (attribute `fp8_native`) the weight dict instead of dequantized tensors.
- **Decode, T <= 64: `routed_active_fp8`**, the NKI kernel `moe_active_fp8_nki.moe_active_fp8_tkg`: `active`'s
  on-device active list and loop (static shapes, runtime trip count), but each trip and program computes two experts
  straight from their FP8 bytes and 128 x 128 block scales. Weights stationary (FP8 [128, 128] tiles, each exactly
  one scale block), rows moving: the block scale folds into the moving rows (x * s_gu, one BF16 rounding), gate/up
  come out transposed (I on partitions), which is the down projection's moving layout, so no transposes; h = silu(g)
  * u * affinity in fp32, then h * s_dn rounded once to BF16 per (I block, H block), down accumulates over I blocks in
  PSUM and the expert sum in an fp32 SBUF accumulator. Scales and the affinity row reach every partition by a
  stream-shuffle broadcast. One accumulation group per 2 KiB PSUM bank at offset 0 (6 banks). Two experts per trip
  in separate buffers so the second expert's weights stream while the first computes. Only the active experts'
  bytes are read: B16 ~17.5 of 64 experts x 4.9 MB FP8 instead of 64 x (4.9 MB read + 9.8 MB written + 9.8 MB read).
- **Prefill, T > 64, T % 128 == 0 (every served prefill bucket): `routed_gathered_fp8`** (plan 15), the NKI kernel
  `moe_prefill_fp8_nki.moe_gathered_fp8`: each local expert's routed rows gathered into blocks of up to 128 rows,
  the expert's FP8 bytes and block scales read straight from HBM, the rows' running sums scattered back; no
  dequantized copy exists (64 MiB shared scratchpad, 3.0-3.4x faster than the grouped dequant at T = 512-1024,
  `bench/bench_moe_fp8.py` j111). Its schedule and numerics are in the kernel's module docstring;
  `tests/test_moe_prefill_fp8.py` transcribes it in torch.
- **Prefill, any other T (or a host without the NKI kernel): `routed_fp8_grouped`** (also the control impl
  "fp8_grouped"): at T >= 128 nearly every local expert is active (T = 128: 49 of 64, T >= 512: all 64); the layer
  is dequantized in FP8_PREFILL_GROUPS = 8 groups of 8 experts, each run by `routed_auto` with its own expert_start
  and summed in fp32 (same routing, every assignment once). neuronx-cc keeps the groups sequential: the region's
  shared scratchpad is one group's dequantized experts plus the routed kernel's own (table below). Two 64-row
  active-kernel calls for the 128-row bucket passed the routed-only self-test but fail to compile inside
  `moe_block` (neuronx-cc 2.28 NCC_ILSA902 LegalizeSundaAccess, j81).
- **BF16 tensors** (BF16 checkpoint, or the all-to-all stage, which dequantizes itself): `routed_auto` with the
  `E_L` = 64 decode choice, `active` for 2 <= T <= 32.
- Numerics: the FP8 kernel rounds x * s and h * affinity * s to BF16 where the dequant path rounds w * s and
  h * affinity; on real layer-1 experts (host emulation of the kernel's dataflow) it is 3.1e-3 from the fp32
  reference against the dequant path's 5.1e-3, 5.6-6.0e-3 between the two. Within the BF16 operator tolerance (2e-2),
  not bitwise.
- Checks: the engine's startup self-test `fp8_routed_self_test` (the rank's real layer weights; rows 1, the largest
  decode bucket, the smallest and largest prefill buckets (1, 16, 512, 1024 at AGENTX_2CHIP) with uniform routing,
  T = 1 with no local expert (exact 0), T = 16 with all 64 local experts active; rel < 2e-2, every row < 1e-1, exact
  0 on rows with no local expert; raises on a mismatch), `tests/test_moe_active_fp8.py` (host emulation of the
  kernel's dataflow and schedule), `bench/bench_moe_fp8.py` (device microbench of the region, current vs new, with
  each region's shared scratchpad measured alone in a fresh process), `bench/agree_moe_fp8.py` (greedy agreement of
  the engine). The self-test's reference is the host fp32 sum on the exactly dequantized bytes
  (`routed_fp8_reference`), so the test leaves nothing on the device. Both device references cost HBM for the
  process's life: dequantizing in-graph loads a NEFF whose 0.63 GB scratch sizes the shared scratchpad, and
  dequantizing in a region of its own makes the 0.63 GB layer an input of the compiled reference region, which keeps
  its inputs alive. In j88 the second form left the constructed engine 629 MB of tensors above the current path's.
- Device results (j79 / j81, one LNC2 core, layer 1, EP8 rank 0's real FP8 experts, the layer's router on random
  N(0, 1) rows; MoE region = `moe_block`: router + routed + shared expert, before the all-reduce; device time from
  the NRT system profile, median of 30 (prefill 10); shared scratchpad of the region loaded alone):

  | rows | active experts | current ms | new ms | speedup | current scratch MB | new scratch MB | new rel vs current |
  |---|---|---|---|---|---|---|---|
  | decode 1 | 2 | 10.91 | 0.173 | 63x | 1543 | 67 | 3.9e-3 |
  | decode 4 | 8 | 4.11 | 0.259 | 15.9x | 1007 | 67 | 4.7e-3 |
  | decode 8 | 12 | 4.71 | 0.308 | 15.3x | 1007 | 67 | 4.2e-3 |
  | decode 16 | 10 | 4.07 | 0.312 | 13.1x | 805 | 67 | 3.2e-3 |
  | decode 64 | 35 | 9.25 | 0.845 | 10.9x | 336 | 67 | 4.0e-3 |
  | prefill 128 | 49 | 42.70 | 2.26 | 18.9x | 671 | 67 | 2.0e-3 |
  | prefill 512 | 64 | 7.87 | 7.90 | 1.00x | 805 | 134 | 1.9e-3 |
  | prefill 2048 | 64 | 8.19 | 9.40 | 0.87x | 805 | 201 | 1.9e-3 |

  The current decode cost is the whole-layer dequant (~3.7 ms of every call): the selection fix alone (`active` on
  the dequantized layer) changes B4 / B8 / B16 by 0.09 / 0.59 / 0.00 ms. The current T = 128 prefill is
  `einsum_all` over 64 experts, whose cost grows much faster than E_L (8 groups of 8: 2.26 ms). The process's shared
  scratchpad is its largest region's: the current MoE regions put it at >= 1.54 GB once a B1 decode region loads
  (671 MB after the first warm-up shape, prefill 128, as plan 1's dry run saw); the new ones at 201 MB (T = 2048
  prefill), 67 MB for every decode region. The FP8 kernel's time grows with the active experts: ~0.09 ms fixed
  (router, shared expert, launch) + ~42 us per expert per program (two programs).
- Engine results (j91 on this branch's head, j88 before the self-test change; the AgentX FP8 profile's 8 ranks
  with the real checkpoint, QSA pool 4097 blocks, a 29-token chat prompt; `current` = moe_routed "auto", `new` =
  "fp8", run one after the other). Greedy tokens agree, all 48 of 48 at B1, in both jobs and identical across them.
  B16 rows are identical across the batch in both variants. The startup self-test passes on all 8 ranks: rel vs the
  host fp32 reference 2.8-3.3e-3 at T = 1, 3.0-3.2e-3 at T = 16, 4.7-5.0e-3 at T = 128 and 2048, 2.9-3.1e-3 with
  all experts active, and exactly 0 with no local expert. Wall time per step (the eager engine's step time, not the
  served latency): B1 553 -> 34 ms, B16 264 -> 83 ms. Rank 0, MB:

  | point | current tensors | current scratch | current total | new tensors | new scratch | new total |
  |---|---|---|---|---|---|---|
  | constructed | 20255 | 0 | 20269 | 20255 | 201 | 20484 |
  | after prefill | 20386 | 671 | 21254 | 20386 | 201 | 20706 |
  | after B1 decode | 20278 | 1543 | 22065 | 20278 | 201 | 20636 |
  | after B16 decode | 20295 | 1543 | 22173 | 20295 | 201 | 20742 |

  Peak during B16: 22259 -> 20827 MB, 1.43 GB freed per rank (shared scratchpad 1342 MB, NEFF code 65 MB). In j88
  the device self-test reference had kept 629 MB of tensors, and the freed HBM was 0.80 GB.


## Kernel limitations (exact errors)
- **nkilib router_topk (k <= 8)**: `_nki_router_impl` (the public `vllm_neuron.functional.router` has
  `_can_use_kernel` hard-wired to `return False`, "TODO: Remove this after debugging compilation issue on TRN3")
  at k=10 and k=16: `AssertionError('[INTERNAL_ERROR] [NCC_INKI016] Kernel validation exception: K (10) must be <=
  8 - ...')` (same text with 16). k=8 compiles and runs: 0.15-0.73 ms wall at T=1..2048 (`logs/moe/
  router_kernel_probe.jsonl`). Workarounds: two passes cannot work (the kernel computes logits internally; the
  only knob between passes would be a token-independent bias), "k=16 then trim" hits the same assert. The
  kernel's top-k is built on 8-wide `nisa.max8`/`nc_find_index8`; a top-10 would need a second max8 round after
  `match_replace` -- a kernel change. Used instead: `nki_topk` (logits in torch + nkilib rotational top-k kernel).
- **moe_block_tkg / rmsnorm_router_topk_tkg (fused decode)**: not usable: same router_topk (K <= 8), mandatory
  RMSNorm on the input (`gamma` required; the Flash-Next MoE input is the hyper-connection mix, already
  normalised per stream), and `kernel_assert(not has_shared_expert, "shared_expert has not been supported in
  moe_block_tkg kernel yet")`.
- **moe_tkg selective, T > 128**: `kernel_assert(T <= 128 or is_all_expert, "Currently only batch size * seq len
  <= 128 is supported (except for all-expert mode)")`.
- **moe_tkg selective, BF16 affinities**: `selective_expert_impl.py:348:17: error: 'nisa.tensor_scalar_arith' op
  'operand0' must be float32, got 'bf16'` -> affinities are passed fp32.
- **moe_tkg selective, T == 1 wrong result**: T == 1 disables token sharding (H-sharded path) and returns a wrong
  result at Flash-Next shapes (rel err 0.90 vs reference, E 512, I 640; at tp 4/5/8 it fails at run time with
  `RuntimeError: nrta status=1006`). `nki_tkg` pads T=1 to T=2 (zero-affinity copy); padded results are correct.
- **moe_cte, T < block_size**: `index range [0, 127] exceed dimension size of 64` -> padded.
- **moe_cte, I_l % 16 != 0 (tp 16, I_l = 40)**: kernel `kernel_assert(I_TP % 16 == 0, "Vector DGE expects the
  partition dimension to be either 1 or a multiple of 16. Please pad it.")`; we raise before calling.
- **torch_gather with C = T at T >= 512, E_L = 512**: `[ERROR] [NCC_EBVF030] Instructions generated by compiler
  5740608 exceeds the typical limit of 5000000` -> capacity must be < T (tests use the exact max expert load).
- Expert intermediate 640 tiles fine everywhere (moe_tkg selective/all-expert at I_l = 640, 320, 160, 128, 80, 40;
  moe_cte at 640, 320, 160, 128, 80).

## Correctness (device vs CPU fp32 reference, real layer-0 weights)

Tolerance 2e-2 (BF16). Routed impls are fed the reference router's routing (so a router near-tie flip is not counted as an expert error); `moe_router` is compared with the fp32 reference router on the same BF16-rounded input (`ids exact` = fraction of tokens with the identical top-10 set); `moe_block` runs the device router and is compared with the full fp32 reference block. Sharded rows (EPxTP) run every rank's shard on device and sum on CPU. Routing: real = layer-0 router on real hidden states; skewed = 16 hot experts take ~60 % of slots; uniform = random top-10. Capacity impls use the exact max expert load as capacity. pytest: `test_router`/`test_shared` 42 passed; `test_routed_sharded`/`synthetic`/`tp16`/`test_block` 34 passed; `test_routed_real` (56 cases, excluding torch_dense/torch_gather already covered by the CLI rows): 56 passed (log `logs/moe/pytest_real.log`).

| op | impl | ep x tp | routing | tokens ok | max rel err | not ok |
|---|---|---|---|---|---|---|
| moe_block | auto | 1x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | auto | 4x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | auto | 4x2 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | auto | 16x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | nki | 1x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | nki | 4x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | nki | 4x2 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_block | nki | 16x1 | real | 1,7,64,512,2048,8192 | 1.1e-02 |  |
| moe_router | nki_topk | 1x1 | real | 1,7,64,128,512,2048,8192 | 8.4e-07 (ids exact >= 1.000) |  |
| moe_router | torch | 1x1 | real | 1,7,64,128,512,2048,8192 | 8.2e-07 (ids exact >= 1.000) |  |
| moe_router | torch_bf16 | 1x1 | real | 1,128,512,2048,8192 | 8.4e-07 (ids exact >= 1.000) | T=7: rel 0.07; T=64: rel 0.03 |
| moe_router | torch_topk_first | 1x1 | real | 1,7,64,128,512,2048,8192 | 8.4e-07 (ids exact >= 1.000) |  |
| routed_experts | nki_cte | 1x1 | real | 1,7,64,128,512,2048,8192 | 3.9e-03 |  |
| routed_experts | nki_cte | 1x1 | skewed | 64,512 | 4.8e-03 |  |
| routed_experts | nki_cte | 1x1 | uniform | 64,512 | 4.8e-03 |  |
| routed_experts | nki_cte | 1x2 | real | 2048 | 3.4e-03 |  |
| routed_experts | nki_cte | 1x4 | real | 2048 | 3.3e-03 |  |
| routed_experts | nki_cte | 1x5 | real | 2048 | 3.2e-03 |  |
| routed_experts | nki_cte | 1x8 | real | 7,128,2048,8192 | 3.4e-03 |  |
| routed_experts | nki_cte | 1x16 | real |  |  | T=2048: refused (ValueError): I_l=40 not a multiple of 16 (moe_cte Vector DGE assert) |
| routed_experts | nki_cte | 2x2 | real | 2048 | 3.0e-03 |  |
| routed_experts | nki_cte | 4x1 | real | 2048 | 2.9e-03 |  |
| routed_experts | nki_cte | 16x1 | real | 7,128,2048,8192 | 2.9e-03 |  |
| routed_experts | nki_cte_cf2 | 4x1 | real | 2048 | 2.9e-03 |  |
| routed_experts | nki_cte_cf2 | 16x1 | real | 2048 | 2.6e-03 |  |
| routed_experts | nki_tkg | 1x1 | real | 1,7,64,128 | 5.3e-03 | T=512: refused (ValueError): selective moe_tkg kernel asserts T <= 128 outside all-expert mode; T=2048: refused (ValueError): selective moe_tkg kernel asserts T <= 128 outside all-expert mode; T=8192: refused (ValueError): selective moe_tkg kernel asserts T <= 128 outside all-expert mode |
| routed_experts | nki_tkg | 1x1 | skewed | 64 | 5.0e-03 |  |
| routed_experts | nki_tkg | 1x1 | uniform | 64 | 5.2e-03 |  |
| routed_experts | nki_tkg | 1x2 | real | 64 | 4.6e-03 |  |
| routed_experts | nki_tkg | 1x4 | real | 64 | 4.3e-03 |  |
| routed_experts | nki_tkg | 1x5 | real | 64 | 4.2e-03 |  |
| routed_experts | nki_tkg | 1x8 | real | 1,64 | 4.1e-03 |  |
| routed_experts | nki_tkg | 1x16 | real | 64 | 4.0e-03 |  |
| routed_experts | nki_tkg | 2x4 | real | 64 | 3.3e-03 |  |
| routed_experts | nki_tkg | 4x1 | real | 64 | 2.9e-03 |  |
| routed_experts | nki_tkg | 16x1 | real | 1,64 | 2.5e-03 |  |
| routed_experts | nki_tkg_all | 1x1 | real | 1,7,64,128,512,2048 | 4.5e-03 | T=8192: not run: compile > 30 min (killed); 2048 took 22 min |
| routed_experts | nki_tkg_all | 1x1 | skewed | 64,512 | 5.4e-03 |  |
| routed_experts | nki_tkg_all | 1x1 | uniform | 64,512 | 5.5e-03 |  |
| routed_experts | nki_tkg_all | 1x2 | real | 64 | 4.1e-03 |  |
| routed_experts | nki_tkg_all | 1x5 | real | 64 | 3.8e-03 |  |
| routed_experts | nki_tkg_all | 1x8 | real | 64 | 3.7e-03 |  |
| routed_experts | nki_tkg_all | 1x16 | real | 64 | 3.6e-03 |  |
| routed_experts | nki_tkg_all | 4x1 | real | 64 | 3.1e-03 |  |
| routed_experts | nki_tkg_all | 16x1 | real | 64 | 2.8e-03 |  |
| routed_experts | torch_dense | 1x1 | real | 1,7,64,128,512 | 3.3e-03 |  |
| routed_experts | torch_gather | 1x1 | real | 1,7,64,128,512 | 3.3e-03 | T=2048: not run: compile > 40 min at E_L=512, C=384 (killed); 2048 passes at ep 16 via onehot |
| routed_experts | torch_gather | 1x1 | skewed | 64,512 | 3.6e-03 |  |
| routed_experts | torch_gather | 1x1 | uniform | 64,512 | 4.2e-03 |  |
| routed_experts | torch_gather | 1x5 | real | 512 | 2.8e-03 |  |
| routed_experts | torch_gather | 4x1 | real | 512 | 2.5e-03 |  |
| routed_experts | torch_gather | 16x1 | real | 512 | 2.5e-03 |  |
| routed_experts | torch_gather_w | 1x1 | real | 1,7,64,128 | 3.3e-03 |  |
| routed_experts | torch_onehot | 4x1 | real | 7,512,2048 | 3.2e-03 |  |
| routed_experts | torch_onehot | 16x1 | real | 7,512,2048 | 3.1e-03 |  |
| shared_expert | nki | 1x1 | real | 1,7,64,128,512,2048,8192 | 3.0e-03 |  |
| shared_expert | nki | 1x4 | real | 1,7,64,128,512,2048,8192 | 2.5e-03 |  |
| shared_expert | nki | 1x16 | real | 1,7,64,128,512,2048,8192 | 2.4e-03 |  |
| shared_expert | torch | 1x1 | real | 1,7,64,128,512,2048,8192 | 2.5e-03 |  |
| shared_expert | torch | 1x4 | real | 1,7,64,128,512,2048,8192 | 2.2e-03 |  |
| shared_expert | torch | 1x16 | real | 1,7,64,128,512,2048,8192 | 2.1e-03 |  |


## Timing (device time, `runtime.device_bench`, one LNC2 core, real layer-0 weights)
`logs/bench/moe.jsonl` (`device_ms` per region; wall-clock fields alongside are inflated by host load). Rows are
keyed by `routing` ("real" layer-0 router on real hidden states, "uniform" random top-10) and time the
critical-path rank (the EP rank with the most local assignments; `rank`, `local_frac` in the row). The kernels'
time is routing-independent (static block counts / all-expert loops); capacity-based torch impls are not (their
static capacity is the max expert load: real routing is ~2.5x slower than uniform at T=8192).

Highlights (real routing, ms):

| region | impl | ep x tp | T=1 | T=64 | T=256 | T=2048 | T=8192 |
|---|---|---|---|---|---|---|---|
| moe_router | torch_topk_first | 1x1 | 0.05 | 0.04 | 0.05 | 0.16 | 0.51 |
| moe_router | torch | 1x1 | 0.05 | 0.04 | 0.06 | 0.17 | 0.55 |
| moe_router | nki_topk | 1x1 | 0.05 | 0.05 | 0.05 | 0.24 | 0.88 |
| shared_expert | torch | 1x1 | 0.04 | 0.07 | 0.06 | 0.19 | 0.70 |
| shared_expert | nki | 1x1 | 0.06 | 0.06 | 0.09 | 0.27 | 0.93 |
| routed_experts | torch_gather_w | 1x1 | 0.20 | - | - | - | - |
| routed_experts | nki_tkg | 1x1 | 0.41 | 9.69 | - | - | - |
| routed_experts | torch_dense | 1x1 | 7.74 | 35.15 | - | - | - |
| routed_experts | nki_tkg_all | 1x1 | 13.49 | 16.61 | 36.03 | - | - |
| routed_experts | nki_cte | 1x1 | - | - | 37.30 | 187.53 | 714.35 |
| routed_experts | torch_gather | 1x1 | 9.00 | - | - | - | - |
| **moe_block** | torch_topk_first/auto/torch | 1x1 | 0.35 | 9.71 | 34.19 | 188.09 | 716.02 |
| **moe_block** | torch_topk_first/nki/torch | 1x1 | 0.45 | 9.74 | 37.68 | 187.95 | 715.42 |
| routed_experts | torch_gather_w | 4x1 | 0.20 | - | - | - | - |
| routed_experts | nki_tkg | 4x1 | 0.40 | 9.81 | - | - | - |
| routed_experts | torch_dense | 4x1 | 2.08 | 11.97 | 108.73 | - | - |
| routed_experts | nki_tkg_all | 4x1 | 3.28 | 4.30 | 9.17 | - | - |
| routed_experts | nki_cte | 4x1 | - | - | 10.06 | 52.35 | 208.39 |
| routed_experts | nki_cte_cf2 | 4x1 | - | - | - | 50.22 | 201.32 |
| routed_experts | torch_onehot | 4x1 | - | - | - | 81.68 | 284.63 |
| routed_experts | torch_gather | 4x1 | 3.24 | - | - | 1274.06 | - |
| **moe_block** | torch_topk_first/auto/torch | 4x1 | 0.36 | 4.30 | 8.58 | 52.49 | 208.52 |
| **moe_block** | torch_topk_first/nki/torch | 4x1 | 0.44 | 9.85 | 10.22 | 52.06 | 206.75 |
| routed_experts | torch_gather_w | 16x1 | 0.20 | - | - | - | - |
| routed_experts | nki_tkg | 16x1 | 0.40 | 9.81 | - | - | - |
| routed_experts | torch_dense | 16x1 | 0.56 | 3.11 | 9.91 | - | - |
| routed_experts | nki_tkg_all | 16x1 | 0.84 | 1.17 | 2.57 | - | - |
| routed_experts | nki_cte | 16x1 | - | - | 3.30 | 18.36 | 73.35 |
| routed_experts | nki_cte_cf2 | 16x1 | - | - | - | 15.21 | 61.18 |
| routed_experts | torch_onehot | 16x1 | - | - | - | 13.00 | 83.35 |
| routed_experts | torch_gather | 16x1 | 0.86 | - | - | 54.37 | 417.16 |
| **moe_block** | torch_topk_first/auto/torch | 16x1 | 0.23 | 1.19 | 2.49 | 18.36 | 73.40 |
| **moe_block** | torch_topk_first/nki/torch | 16x1 | 0.43 | 9.85 | 3.33 | 18.35 | 73.40 |
| routed_experts | torch_gather_w | 1x4 | 0.10 | - | - | - | - |
| routed_experts | nki_tkg | 1x4 | 0.20 | 4.82 | - | - | - |
| routed_experts | torch_dense | 1x4 | 3.23 | - | - | - | - |
| routed_experts | nki_tkg_all | 1x4 | 4.65 | 6.02 | 15.60 | - | - |
| routed_experts | nki_cte | 1x4 | - | - | 27.08 | 177.67 | 698.39 |
| **moe_block** | torch_topk_first/auto/torch | 1x4 | 0.20 | 4.87 | 15.41 | 177.54 | 698.40 |
| **moe_block** | torch_topk_first/nki/torch | 1x4 | 0.24 | 4.86 | 27.29 | 177.52 | 698.40 |
| routed_experts | torch_gather_w | 1x8 | 0.07 | - | - | - | - |
| routed_experts | nki_tkg | 1x8 | 0.17 | 3.66 | - | - | - |
| routed_experts | nki_tkg_all | 1x8 | 3.26 | - | 9.43 | - | - |
| routed_experts | nki_cte | 1x8 | - | - | 26.69 | 176.80 | 698.19 |
| routed_experts | torch_gather_w | 4x2 | 0.13 | - | - | - | - |
| routed_experts | nki_tkg | 4x2 | 0.31 | 7.23 | - | - | - |
| routed_experts | nki_tkg_all | 4x2 | 1.69 | - | 5.97 | - | - |
| routed_experts | nki_cte | 4x2 | - | - | 7.55 | 48.79 | 198.87 |
| **moe_block** | torch_topk_first/auto/torch | 4x2 | 0.16 | 2.25 | 5.57 | 48.97 | 196.47 |
| **moe_block** | torch_topk_first/nki/torch | 4x2 | 0.34 | 7.27 | 7.51 | 48.53 | 197.64 |


What the numbers say:
- **Decode is weight-streaming bound and the kernels stream slowly.** A torch einsum over the expert layout reads
  weights at ~600-900 GB/s on one core (`logs/moe/bandwidth_probe.jsonl`); moe_tkg all-expert achieves ~125 GB/s
  (0.84 ms for 32 experts = 105 MB), selective ~220 GB/s. Selective moe_tkg costs ~0.15 ms per token at tp 1
  (10 expert loads per token, no de-duplication across tokens) and does **not** get faster with EP (non-local
  slots are still computed with weight 0): 9.8 ms at T=64 for ep 1..16. All-expert mode scales with local
  weight volume (E_L * I_l) and is nearly flat in T.
- **Best decode impl** (`auto`): T=1 `torch_gather_w` (0.20 ms at tp 1, 0.07 ms at tp 8); T <= E_L/6
  `nki_tkg`; otherwise `nki_tkg_all`. Whole block at ep16: 0.23 ms (T=1), 1.19 ms (T=64), 2.5 ms (T=256).
  Round 4 replaces `nki_tkg_all` with `einsum_all` for E_L/6 < T <= 256 (see above); these grids predate it.
- **Prefill: moe_cte is dominated by a per-block cost (~0.1-0.4 ms per 128-token block) over a static worst-case
  block count** (N = ceil((T*k - (E_L-1))/128) + E_L - 1, which assumes every assignment is local). It scales
  ~linearly with T and with E_L (EP helps ~linearly: 714 ms -> 73 ms at T=8192, ep 1 -> 16) but TP barely helps
  (tp 2/4/8 ~ 0.5x of tp 1 regardless of I_l). Weight skipping for unused blocks (`skip_weight`) is worth ~0-4 %;
  512-token blocks are slower at ep 1 and equal at ep 16. A rank-level capacity (`nki_cte_cf2`, 2x the uniform
  local share) saves 4-17 % under EP but can drop assignments.
- The whole-block region costs router (0.05-0.5 ms) + shared (0.04-0.7 ms) on top of routed; at prefill the
  routed experts are >95 % of the block.


Full grid (device_ms, real routing; latest row per key):

| kind | impl | ep x tp | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moe_block | torch_topk_first/auto/torch | 1x1 | 0.353 | 0.416 | 0.765 | 1.365 | 2.559 | 4.952 | 9.706 | 21.337 | 34.193 | 68.134 | 100.432 | 188.091 | 364.739 | 716.021 |
| moe_block | torch_topk_first/auto/torch | 1x4 | 0.204 | 0.236 | 0.451 | 0.746 | 1.337 | 2.518 | 4.871 | 10.332 | 15.414 | 28.191 | 91.395 | 177.535 | 353.777 | 698.398 |
| moe_block | torch_topk_first/auto/torch | 4x1 | 0.357 | 0.431 | 0.821 | 1.410 | 2.598 | 3.672 | 4.299 | 5.567 | 8.580 | 16.971 | 28.706 | 52.494 | 102.435 | 208.522 |
| moe_block | torch_topk_first/auto/torch | 4x2 | 0.165 | 0.336 | 0.658 | 1.105 | 1.981 | 2.040 | 2.251 | 3.388 | 5.573 | 10.698 | 24.916 | 48.969 | 97.267 | 196.474 |
| moe_block | torch_topk_first/auto/torch | 8x1 | 0.229 | 0.425 | 0.825 | 1.425 | 1.818 | 1.910 | 2.238 | 2.924 | 4.536 | 8.929 | 16.406 | 29.557 | 57.241 | 118.665 |
| moe_block | torch_topk_first/auto/torch | 16x1 | 0.228 | 0.421 | 0.804 | 0.931 | 0.959 | 1.001 | 1.193 | 1.575 | 2.495 | 4.835 | 9.606 | 18.363 | 35.272 | 73.402 |
| moe_block | torch_topk_first/nki/torch | 1x1 | 0.449 | 0.418 | 0.766 | 1.365 | 2.563 | 4.962 | 9.742 | 19.325 | 37.676 | 59.579 | 100.352 | 187.950 | 360.908 | 715.423 |
| moe_block | torch_topk_first/nki/torch | 1x4 | 0.239 | 0.233 | 0.442 | 0.736 | 1.329 | 2.515 | 4.865 | 9.574 | 27.293 | 49.012 | 91.393 | 177.524 | 350.267 | 698.402 |
| moe_block | torch_topk_first/nki/torch | 4x1 | 0.441 | 0.431 | 0.823 | 1.416 | 2.619 | 5.039 | 9.855 | 19.495 | 10.215 | 16.363 | 28.702 | 52.058 | 101.568 | 206.751 |
| moe_block | torch_topk_first/nki/torch | 4x2 | 0.340 | 0.338 | 0.640 | 1.094 | 1.976 | 3.742 | 7.270 | 14.329 | 7.507 | 13.292 | 24.912 | 48.530 | 96.395 | 197.638 |
| moe_block | torch_topk_first/nki/torch | 16x1 | 0.429 | 0.426 | 0.808 | 1.413 | 2.607 | 5.025 | 9.853 | 19.564 | 3.330 | 5.614 | 9.553 | 18.354 | 35.399 | 73.396 |
| moe_router | nki_topk | 1x1 | 0.051 | 0.053 | 0.056 | 0.061 | 0.047 | 0.046 | 0.048 | 0.050 | 0.047 | 0.093 | 0.137 | 0.245 | 0.456 | 0.884 |
| moe_router | torch | 1x1 | 0.047 | 0.050 | 0.054 | 0.058 | 0.041 | 0.041 | 0.042 | 0.044 | 0.056 | 0.071 | 0.107 | 0.170 | 0.292 | 0.551 |
| moe_router | torch_bf16 | 1x1 | 0.047 | 0.047 | 0.051 | 0.056 | 0.039 | 0.040 | 0.041 | 0.043 | 0.051 | 0.073 | 0.100 | 0.156 | 0.268 | 0.505 |
| moe_router | torch_topk_first | 1x1 | 0.048 | 0.047 | 0.052 | 0.056 | 0.040 | 0.040 | 0.042 | 0.043 | 0.051 | 0.073 | 0.100 | 0.156 | 0.268 | 0.505 |
| routed_experts | nki_cte | 1x1 |  |  |  |  |  |  |  | 26.274 | 37.295 | 59.491 | 99.988 | 187.530 | 363.910 | 714.345 |
| routed_experts | nki_cte | 1x2 |  |  |  |  |  |  |  |  |  | 50.079 |  | 179.083 |  | 699.542 |
| routed_experts | nki_cte | 1x4 |  |  |  |  |  |  |  | 16.363 | 27.081 | 48.805 | 91.388 | 177.675 | 353.656 | 698.389 |
| routed_experts | nki_cte | 1x5 |  |  |  |  |  |  |  |  |  | 48.532 |  | 176.983 |  | 697.648 |
| routed_experts | nki_cte | 1x8 |  |  |  |  |  |  |  | 15.933 | 26.692 | 48.568 | 90.647 | 176.798 | 352.962 | 698.187 |
| routed_experts | nki_cte | 2x1 |  |  |  |  |  |  |  | 13.604 | 19.194 | 30.613 | 52.242 | 98.571 | 191.091 | 377.787 |
| routed_experts | nki_cte | 4x1 |  |  |  |  |  |  |  | 6.979 | 10.063 | 16.260 | 28.541 | 52.354 | 102.444 | 208.388 |
| routed_experts | nki_cte | 4x2 |  |  |  |  |  |  |  | 4.618 | 7.548 | 13.294 | 24.873 | 48.789 | 97.197 | 198.872 |
| routed_experts | nki_cte | 8x1 |  |  |  |  |  |  |  | 3.817 | 5.523 | 9.189 | 16.177 | 29.246 | 57.330 | 117.341 |
| routed_experts | nki_cte | 16x1 |  |  |  |  |  |  |  | 2.150 | 3.301 | 5.594 | 9.578 | 18.357 | 35.649 | 73.354 |
| routed_experts | nki_cte_b512 | 1x1 |  |  |  |  |  |  |  |  |  | 81.230 |  | 210.371 |  | 737.006 |
| routed_experts | nki_cte_b512 | 16x1 |  |  |  |  |  |  |  |  |  | 6.471 |  | 18.723 |  | 72.615 |
| routed_experts | nki_cte_cf2 | 2x1 |  |  |  |  |  |  |  | 13.621 |  | 30.661 |  | 98.716 |  | 378.419 |
| routed_experts | nki_cte_cf2 | 4x1 |  |  |  |  |  |  |  | 6.807 |  | 15.610 |  | 50.216 |  | 201.319 |
| routed_experts | nki_cte_cf2 | 8x1 |  |  |  |  |  |  |  | 3.609 |  | 8.313 |  | 27.074 |  | 107.552 |
| routed_experts | nki_cte_cf2 | 16x1 |  |  |  |  |  |  |  | 1.906 |  | 4.480 |  | 15.211 |  | 61.185 |
| routed_experts | nki_cte_noskip | 1x1 |  |  |  |  |  |  |  | 26.468 | 37.590 | 59.615 | 104.022 |  |  |  |
| routed_experts | nki_tkg | 1x1 | 0.406 | 0.369 | 0.714 | 1.309 | 2.505 | 4.912 | 9.687 | 19.252 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 1x2 | 0.283 | 0.262 | 0.535 | 0.977 | 1.855 | 3.589 | 7.084 | 14.036 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 1x4 | 0.202 | 0.190 | 0.394 | 0.692 | 1.283 | 2.455 | 4.824 | 9.539 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 1x5 | 0.178 | 0.159 | 0.334 | 0.583 | 1.069 | 2.020 | 3.947 | 7.799 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 1x8 | 0.170 | 0.153 | 0.320 | 0.548 | 0.997 | 1.879 | 3.660 | 7.229 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 2x1 | 0.395 | 0.389 | 0.776 | 1.376 | 2.578 | 4.987 | 9.801 | 19.430 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 4x1 | 0.401 | 0.391 | 0.774 | 1.375 | 2.580 | 4.989 | 9.808 | 19.412 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 4x2 | 0.313 | 0.304 | 0.607 | 1.058 | 1.943 | 3.704 | 7.227 | 14.266 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 8x1 | 0.404 | 0.393 | 0.774 | 1.372 | 2.577 | 4.994 | 9.789 | 19.410 |  |  |  |  |  |  |
| routed_experts | nki_tkg | 16x1 | 0.403 | 0.392 | 0.772 | 1.376 | 2.572 | 4.980 | 9.814 | 19.373 |  |  |  |  |  |  |
| routed_experts | nki_tkg_all | 1x1 | 13.485 | 13.524 | 13.452 | 13.572 | 13.728 | 14.091 | 16.614 | 21.278 | 36.034 | 66.411 |  |  |  |  |
| routed_experts | nki_tkg_all | 1x4 | 4.652 | 4.679 | 4.704 | 4.781 | 4.832 | 5.035 | 6.019 | 8.173 | 15.597 | 29.551 |  |  |  |  |
| routed_experts | nki_tkg_all | 1x8 | 3.256 |  |  | 3.301 |  | 3.356 |  | 5.024 | 9.427 | 18.136 |  |  |  |  |
| routed_experts | nki_tkg_all | 2x1 | 6.473 |  |  | 6.759 |  | 7.175 |  | 10.855 | 17.903 | 33.106 |  |  |  |  |
| routed_experts | nki_tkg_all | 4x1 | 3.277 | 3.269 | 3.328 | 3.435 | 3.477 | 3.644 | 4.299 | 5.551 | 9.169 | 16.908 |  |  |  |  |
| routed_experts | nki_tkg_all | 4x2 | 1.685 |  |  | 1.728 |  | 1.837 |  | 3.363 | 5.972 | 11.542 |  |  |  |  |
| routed_experts | nki_tkg_all | 8x1 | 1.655 | 1.668 | 1.715 | 1.759 | 1.791 | 1.836 | 2.186 | 2.863 | 4.769 | 9.311 |  |  |  |  |
| routed_experts | nki_tkg_all | 16x1 | 0.844 | 0.860 | 0.950 | 0.967 | 0.986 | 1.032 | 1.166 | 1.546 | 2.566 | 5.012 |  |  |  |  |
| routed_experts | torch_dense | 1x1 | 7.736 |  | 7.699 | 7.784 | 13.290 |  | 35.147 |  |  |  |  |  |  |  |
| routed_experts | torch_dense | 1x4 | 3.229 |  | 2.264 |  | 7.659 |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_dense | 4x1 | 2.079 | 2.951 | 3.023 | 3.051 | 3.901 | 5.654 | 11.975 | 33.409 | 108.732 |  |  |  |  |  |
| routed_experts | torch_dense | 8x1 | 1.063 | 1.506 | 1.559 | 1.603 | 1.670 | 2.458 | 8.373 | 21.224 | 53.360 |  |  |  |  |  |
| routed_experts | torch_dense | 16x1 | 0.555 | 0.779 | 0.832 | 0.854 | 0.915 | 1.066 | 3.113 | 8.566 | 9.910 |  |  |  |  |  |
| routed_experts | torch_gather | 1x1 | 8.999 |  |  |  | 26.048 |  |  | 139.208 |  | 371.834 |  |  |  |  |
| routed_experts | torch_gather | 4x1 | 3.239 |  |  |  | 5.687 |  |  | 15.805 |  | 93.180 |  | 1274.060 |  |  |
| routed_experts | torch_gather | 16x1 | 0.861 |  |  |  | 1.540 |  |  | 3.726 |  | 12.299 |  | 54.371 |  | 417.160 |
| routed_experts | torch_gather_w | 1x1 | 0.200 | 0.333 | 0.631 | 1.366 | 2.666 |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 1x2 | 0.130 | 0.194 | 0.352 |  |  |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 1x4 | 0.098 | 0.116 | 0.202 |  |  |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 1x8 | 0.067 | 0.091 | 0.159 |  |  |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 4x1 | 0.200 | 0.332 | 0.632 | 1.370 | 2.680 |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 4x2 | 0.130 | 0.194 | 0.350 |  |  |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 8x1 | 0.200 | 0.331 | 0.628 |  |  |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_gather_w | 16x1 | 0.201 | 0.331 | 0.628 | 1.361 | 2.652 |  |  |  |  |  |  |  |  |  |
| routed_experts | torch_onehot | 4x1 |  |  |  |  |  |  |  | 4.101 |  | 27.953 |  | 81.684 |  | 284.626 |
| routed_experts | torch_onehot | 8x1 |  |  |  |  |  |  |  | 1.757 |  | 4.561 |  | 18.446 |  | 140.847 |
| routed_experts | torch_onehot | 16x1 |  |  |  |  |  |  |  | 1.125 |  | 2.954 |  | 12.997 |  | 83.351 |
| shared_expert | nki | 1x1 | 0.059 | 0.052 | 0.053 | 0.055 | 0.056 | 0.056 | 0.063 | 0.086 | 0.087 | 0.103 | 0.156 | 0.271 | 0.492 | 0.927 |
| shared_expert | nki | 1x2 | 0.046 | 0.042 | 0.043 | 0.045 | 0.046 | 0.047 | 0.055 | 0.081 | 0.085 | 0.095 | 0.129 | 0.195 | 0.322 | 0.614 |
| shared_expert | nki | 1x4 | 0.038 | 0.036 | 0.036 | 0.039 | 0.040 | 0.041 | 0.049 | 0.083 | 0.081 | 0.093 | 0.124 | 0.187 | 0.290 | 0.541 |
| shared_expert | nki | 1x5 | 0.036 | 0.033 | 0.035 | 0.036 | 0.038 | 0.040 | 0.046 | 0.081 | 0.081 | 0.092 | 0.119 | 0.182 | 0.284 | 0.530 |
| shared_expert | nki | 1x8 | 0.037 | 0.032 | 0.033 | 0.036 | 0.036 | 0.037 | 0.045 | 0.079 | 0.080 | 0.089 | 0.118 | 0.181 | 0.282 | 0.529 |
| shared_expert | nki | 1x16 | 0.034 | 0.029 | 0.030 | 0.032 | 0.033 | 0.036 | 0.044 | 0.081 | 0.080 | 0.088 | 0.117 | 0.182 | 0.276 | 0.522 |
| shared_expert | torch | 1x1 | 0.038 | 0.059 | 0.059 | 0.060 | 0.061 | 0.062 | 0.070 | 0.076 | 0.057 | 0.068 | 0.105 | 0.188 | 0.349 | 0.703 |
| shared_expert | torch | 1x2 | 0.034 | 0.035 | 0.035 | 0.035 | 0.035 | 0.042 | 0.042 | 0.044 | 0.047 | 0.055 | 0.085 | 0.139 | 0.253 | 0.521 |
| shared_expert | torch | 1x4 | 0.029 | 0.052 | 0.053 | 0.053 | 0.055 | 0.035 | 0.036 | 0.037 | 0.040 | 0.048 | 0.079 | 0.122 | 0.216 | 0.480 |
| shared_expert | torch | 1x5 | 0.025 | 0.026 | 0.027 | 0.027 | 0.028 | 0.032 | 0.032 | 0.033 | 0.034 | 0.041 | 0.063 | 0.102 | 0.166 | 0.386 |
| shared_expert | torch | 1x8 | 0.025 | 0.026 | 0.027 | 0.031 | 0.032 | 0.032 | 0.032 | 0.033 | 0.033 | 0.042 | 0.064 | 0.104 | 0.168 | 0.388 |
| shared_expert | torch | 1x16 | 0.023 | 0.026 | 0.029 | 0.029 | 0.029 | 0.030 | 0.030 | 0.031 | 0.031 | 0.041 | 0.064 | 0.104 | 0.175 | 0.397 |


## Open issues
- **moe_cte prefill is ~20-50x off the weight-streaming + compute bound** (5 GB/layer at ~600 GB/s = 8 ms at ep 1 vs 188 ms
  at T=2048). Candidates: a capacity-aware block count (needs an overflow fallback to stay exact), the
  shard_on_I hybrid variant (round 2: `nki_cte_hybrid`, active blocks only, `auto` for T > 256), or a custom
  blockwise kernel. With the current kernels the engine should prefill with high EP (ep 16: 18 ms per layer at
  T=2048).
- **Top-10 router in NKI**: nkilib router_topk asserts K <= 8 (needs a second max8/match_replace round); the
  fused moe_block_tkg is blocked by the same router plus mandatory RMSNorm and no shared expert. The torch router
  is already 0.05 ms at decode, so this only matters for fusing the whole block into one kernel.
- **moe_tkg selective T == 1 bug** (H-sharded path): wrong output / `nrta status=1006`; we pad to T=2. Worth an
  upstream report.
- **EP-aware selective decode**: selective moe_tkg computes all k slots even when most are remote (ep 16: ~0.6 of 10
  slots are local). Compacting local slots to a static K' < 10 would need an overflow policy.
- **Capacity policy** for torch_gather / torch_onehot / nki_cte_cf2: benchmarks use the exact max load of the
  routing (an oracle); real routing is 9.4x skewed at the expert level (1.45x at the rank level for ep 16).
- `auto` thresholds were fitted on these grids; tkg_all is probably also better than moe_cte for T in 512..2048
  at tp >= 4 (its cost scales with I_l, moe_cte's does not) -- not measured above T=512.
- `torch_bf16` router: at T=7/64 BF16 logits flip near-tie selections (ids exact 0.86/0.97 vs the fp32 router on
  the same input); at T >= 128 the compiled graph matched fp32 bit-for-bit (compiler-chosen matmul precision).
  `torch_topk_first` (fp32) costs the same, so it is the default.
- Block-level rel err is ~1.1e-2 (vs ~3e-3 for routed with reference routing) because the device router sees the
  BF16-rounded input: ~0.7 % of tokens select a different 10th expert than the fp32-input reference.
- Collectives are not inside these regions (by design); EP all-to-all dispatch was not benchmarked here.

