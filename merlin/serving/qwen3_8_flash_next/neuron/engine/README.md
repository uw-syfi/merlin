# Flash-Next engine (step 5: full model + serving; step 3: 4-layer slice)

The full Qwen3.8-Flash-Next (BF16) runs as an SPMD engine on 32 logical cores (8 Trainium2 chips, cores 0-31; a
second replica fits on cores 32-63): all 48 layers ([GDN x3, QSA] x12, PLE at layer 1), the final HC mixer, lm_head
+ greedy argmax, and the MTP layer for speculative decoding with k draft tokens. A minimal vLLM-like serving loop
(`serve.py`) runs on top of it with a load generator and a per-step / per-request timeline for the simulator
alignment. The step-3 slice (layers 0-3 on 8 ranks) is the same code with `layers=(0,1,2,3), tp=ep=world=8`; its
documentation is kept at the end of this file.

| file | role |
| --- | --- |
| `config.py` | `EngineConfig`: layout (`world`, `tp`, `dp_mode`, `ep`, `tp_collective`, `moe_dispatch`), `mtp_k`, buckets, pool sizes, `granularity`, `impls` |
| `weights.py` | per-rank loading (routed experts read as safetensors slices), ops' `shard_*`, MTP weights |
| `state.py` | device pools of the rank's DP group + one host `Alloc` per DP group (slots, KV blocks, requests) |
| `program.py` | stage lists (target `build_stages`, MTP `build_mtp_stages`), collectives, granularity grouping, region templates |
| `engine.py` | `Engine`: `prefill_step` / `decode_step` (per-DP-group items, MTP verify + drafting), `warmup` |
| `launch.py` | SPMD launcher (one process per core, gloo world, NRT env defaults) |
| `serve.py` | scheduler + load generator + timeline (`logs/engine/serve_*.jsonl`) |
| `summarize_serve.py` | serving tables (`--merge` for data-parallel replicas) |
| `test_full.py` / `oracle_full.py` | 48-layer greedy correctness vs the CPU reference / the reference runs |
| `decode_bench.py` | decode step wall + device per granularity (`logs/engine/full_decode_bench.jsonl`) |
| `precompile.py` | fill the persistent compile cache for a list of step shapes on a separate core range |
| `debug_split.py` | cross-DP-group consistency / per-layer error debug |
| `test_slice.py`, `oracle.py`, `calib.py`, `profile.py`, `summarize.py` | step-3 slice (below) |

How to run (the runner names the container `slice-<port>`; after killing tmux also `sudo docker kill slice-<port>`;
use comm ports >= 1000 apart for concurrent process groups):

```
.cpuenv/bin/python -m flashnext.neuron.engine.oracle_full                           # CPU reference runs -> /scratch/tmp/engine_ref_full
scripts/slice_run.sh 61000 logs/engine/full_test.log python -m flashnext.neuron.engine.test_full --cores 0-31 --mtp-k 0,1,2
scripts/slice_run.sh 62000 logs/engine/pc.log python -m flashnext.neuron.engine.precompile --cores 32-63 --mtp-k 1 \
    --granularity layer --mode compile_only --shapes prefill:2048:4096,decode:16:4096          # optional, parallel compile
scripts/slice_run.sh 61000 logs/engine/serve_x.log python -m flashnext.neuron.engine.serve --cores 0-31 --name x \
    --granularity layer --mtp-k 1 --requests 64 --arrival fixed:0.05 --input fixed:2048 --output fixed:512
.cpuenv/bin/python -m flashnext.neuron.engine.summarize_serve logs/engine/serve_*.jsonl
```

## Layout (32 ranks: attention-DP 4 x TP 8, MoE EP 32)

`world=32, tp=8, dp_mode="split", ep=32` (`EngineConfig.layout()`). Ranks form 4 contiguous TP groups (cores 8g..8g+7
= 2 chips each; strides 2/8/32 across devices are refused, contiguous groups are not). Each TP group is one
attention-DP replica that serves its own requests; the MoE and the PLE table are sharded over all 32 ranks.

| part | sharding | collectives per use (in-graph) |
| --- | --- | --- |
| embed / lm_head | vocab rows / 8 within the TP group | embed: all-reduce (TP); lm_head: local argmax, all-gather (TP) of (value, idx), combine; then all-gather (world) of the ids so every rank (and the replicated scheduler) sees every group's tokens |
| GDN (36 layers) | heads / 8 (2 K, 6 V heads per rank) | all-reduce (TP) of the out_proj partial |
| QSA (12 layers + MTP) | 3 Q heads / rank, 1 KV head / rank (4x replicated in the group), indexer replicated | all-reduce (TP) of the o_proj partial |
| MoE (48 + MTP) | EP 32: 16 experts / rank; shared expert intermediate 640 / 32 | `moe_dispatch="all_gather"` (default): all-gather (world) of the tokens (each TP rank contributes its 1/8 row slice when N % 8 == 0, else the whole group batch), local experts on all 4N (or 32N) rows, reduce-scatter (world) back to the own slice, all-gather (TP). `"all_to_all"`: route the own slice, all-to-all tokens + routing to the expert owners (S rows per destination, exact), experts, all-to-all back, combine + full shared expert locally, all-gather (TP) |
| PLE (layer 1) | n-gram table rows / 32 (4 checkpoint shards = 3.2 GB per rank) | the int32 n-gram ids are all-gathered (world) like the MoE tokens, local rows gathered, partial embeddings reduce-scattered (world) + all-gathered (TP) |
| HC | replicated (`tp_collective="all_reduce"`) or token-sharded over the TP group (`"reduce_scatter_all_gather"`: sequence parallel, mixer input all-gathered, partial outputs reduce-scattered; the PLE conv and the head gather the full chunk) | - |

`dp_mode="replicate"` (every TP group computes the same batch, MoE/PLE all-reduce over the world) is kept for
comparison; the 4-layer slice is `tp = world`.

**Per-rank memory** (neuron-monitor on a running 32-rank engine): weights 12.98 GiB (MoE 16 experts x 49 layers
7.7 GiB, PLE table 3.2 GiB, HC replicated 1.3 GiB, GDN/QSA/head 0.8 GiB, MTP fc), pools 2.05 GiB (72 GDN/PLE slots,
2048 KV blocks of 32 tokens per layer), device total 18.15 GiB of the 22 GiB a logical core can allocate (tensors
17.26, shared scratchpad 0.5, NEFF code 0.24). EP16 / 16 ranks do not fit (Sim HBM check; 24-30 GB/rank).
Two engines (cores 0-31 and 32-63) run side by side as data-parallel replicas (`serve.py --replica i --replicas 2`).

**State.** GDN conv/ssm, PLE conv: `[72 slots, ...]` per layer on each rank, for the requests of its DP group;
QSA paged KV + indexer caches: `[2048 blocks, 32, ...]` per layer (and the MTP layer). Slot 0 / block 0 are scratch /
NULL. Every rank keeps a host `Alloc` per DP group (the scheduler is replicated and deterministic, so all ranks make
the same allocations). Pool sizes are region input shapes: keep them fixed across runs so compiles are reused.

**Steps** (`Engine.prefill_step(items)`, `Engine.decode_step(batches)`; one entry per DP group):
- prefill: per group at most one request chunk (or an idle padded chunk that writes nothing); T = prefill bucket of
  the longest chunk, C = the smallest context bucket ≥ the largest real chunk end `start + n` over the busy groups
  (round 11; formerly `start + T`). An explicit `C` argument still wins.
- prefill context bucket (round 11): a busy group's padded rows (`start + n .. start + T - 1`) may run past C. Their
  positions continue, their K/V/raw writes go to the NULL block (`tvalid`) and so do their compressed-group writes
  (`gvalid`, `indexer_compress_write`); block-index gathers clamp (`token_slots`, `group_slots`); their outputs are
  never read. The smaller bucket's frozen attention policy (`qsa.prefill_attn_auto`) applies, e.g. masked dense at
  C = 8192 instead of sparse at C = 16384, so an affected step changes by attention rounding (in principle also
  top-k ties among equal scores), within the existing QSA tolerance; valid rows see the same visible groups and
  tokens. Why: profile A shares each group's 512-token step budget with its decode rows, so its chunks are 510 / 508
  tokens plus the prompt's remainder; padded to T = 512, a final chunk ending at 8192 used to land the whole step in
  C = 16384. Unchanged: the admission bound (`profiles.context_error`: prompt + largest prefill bucket - 1 within
  the largest context bucket; now more than the bucket choice needs, and it still keeps padded rows' positions
  inside the rope table) and the warm-up grid (every prefill T with C ≥ T), so no new shape is compiled.
- MoE row mask (round 10, `ops/moe.md`; every phase since plan 49): every forward takes the step input `moe_live` =
  `program.moe_live_rows(lay, live, n)`, fp32 with one value per MoE row in `world_gather_rows` order (decode: the
  deduplicated world block's order when `dedup_rows` applies). It is 1.0 for real rows and 0.0 for padded ones: an
  idle group's rows, a chunk's pad tail (rows past its tokens), a decode batch's padding requests. The MoE stage
  multiplies the router's top-k weights by it, so padded rows get no routed-expert work; real rows' weights are
  bitwise unchanged. Why the pad rows too (plan 49, j190): padded rows compute on memory nobody owns (stale KV past
  seq_end, the NULL block every non-owner shard writes, scratch slot 0), and the routed kernels' fp32 sum order for a
  real row follows the expert schedule of all rows (`moe_gathered_fp8` assigns blocks to its two programs in expert
  order, `moe_active_fp8_tkg` active-list positions), so a padded row that added an expert block regrouped real rows'
  sums: greedy ids depended on stale pool contents and drifted between processes. `prefill_step` builds the mask
  from `items`, `decode_step` and the MTP draft steps from the batches (identical on every rank); `run_regions` gives
  a forward without it (warm-up, calibration, `decode_bench`) an all-ones mask of the same shape.
- decode: per group a batch padded to the decode bucket of the largest group batch; L = k+1 rows per request.
- All groups run the same shapes (SPMD); idle rows point at slot 0 / block 0.

**MTP speculative decoding** (`mtp_k = k`; reference: `flashnext/reference/mtp.py`):
- every decode step verifies L = k+1 tokens per request ([pending, d1..dk]) as rows b*L+j: QSA handles them as
  independent rows with their own positions (the KV of the request's earlier rows is written in the same front
  region), GDN runs `gdn_decode` with L tokens per request and writes the state after token j to the request's
  candidate slot j (`out_slots`), PLE writes its conv state per row the same way;
- the longest prefix with d_{j+1} == y_j is accepted; the slot of the last accepted token becomes current; rejected
  rows' KV lies beyond `seq_len` and is overwritten later (the indexer recomputes the latest complete group per row);
- the MTP layer then catches up on the L target rows (hidden = target final streams, token = target output) and
  gives d1 at the last accepted row; k-1 single-row MTP steps give d2..dk (hidden = the previous MTP streams);
- after a prompt's final prefill chunk the MTP runs over the chunk (`mtp_prefill`, tokens shifted by one, last
  token = the target's output) and k-1 single-row steps produce the first drafts. Non-final chunks also run the MTP
  prefill so its KV cache covers the whole prompt.

**Region granularity** (`program.py`; one stage list, different cut points):

| granularity | regions per decode step (k=0) | collective regions | notes |
| --- | --- | --- | --- |
| `op` | 457 | 149 | every op / collective is a region |
| `mixer` | 111 | 99 | per block [mix + mixer + collectives + combine] |
| `layer` | 63 | 50 | one region per layer, QSA layers split front / back, head + gather split (below) |
| `block` | 14 | 14 | cut only at QSA front / back (+ the head gather): [embed..L3 front], [L3 back..L7 front], ..., [L47 back..final] |
| `layer`, `tp_collective=reduce_scatter_all_gather` | 64 | 63 | + the mixer-input all-gather per layer (when rows % 8 == 0) |

Regions with the same canonical signature share one compiled function (`compile_region(templates=...)`): 7-9
templates per step shape at layer granularity, 3 at block, 28 at op.

## Correctness (`test_full.py` -> `logs/engine/full_correctness.jsonl`)

Greedy generation (40 tokens, chat template) for 5 prompts spread over the 4 DP groups (group 0 decodes 2 requests),
compared token by token with the full fp32 CPU reference (`oracle_full.py`, `/scratch/tmp/engine_ref_full/*.json`,
which also records the top-1/top-2 logit margin at every generated position and the reference's teacher-forced MTP
drafts). Layer granularity, split DP, all_gather MoE.

| k | prompt (DP group) | prompt tokens | compared | equal prefix | first divergence | ref top-1/top-2 margin there | MTP accept (engine) | ref teacher-forced k=1 accept, same positions |
|---|---|---|---|---|---|---|---|---|
| 0 | france (0) | 24 | 8 | 8 | - | - | - | 1.00 |
| 0 | sky (1) | 23 | 40 | 40 | - | - | - | 0.72 |
| 0 | code (2) | 31 | 40 | 39 | 39 | 0.156 | - | 0.95 |
| 0 | story (3) | 37 | 40 | 15 | 15 | 0.103 | - | 0.64 |
| 0 | long (0) | 3257 | 40 | 40 | - | - | - | 0.97 |
| 1 | france (0) | 24 | 8 | 8 | - | - | 4/4 = 1.00 | 1.00 |
| 1 | sky (1) | 23 | 40 | 38 | 38 | 0.084 | 17/22 = 0.77 | 0.72 |
| 1 | code (2) | 31 | 40 | 39 | 39 | 0.156 | 20/20 = 1.00 | 0.95 |
| 1 | story (3) | 37 | 40 | 15 | 15 | 0.103 | 16/23 = 0.70 | 0.64 |
| 1 | long (0) | 3257 | 40 | 28 | 28 | 0.148 | 20/20 = 1.00 | 0.97 |
| 2 | france (0) | 24 | 8 | 8 | - | - | 6/6 = 1.00 | 1.00 |
| 2 | sky (1) | 23 | 40 | 38 | 38 | 0.084 | 22/34 = 0.65 | 0.72 |
| 2 | code (2) | 31 | 40 | 40 | - | - | 26/28 = 0.93 | 0.95 |
| 2 | story (3) | 37 | 40 | 15 | 15 | 0.103 | 18/44 = 0.41 | 0.65 |
| 2 | long (0) | 3257 | 40 | 28 | 28 | 0.148 | 26/28 = 0.93 | 0.97 |

(france stops at `<|im_end|>` after 8 tokens.)

- Every divergence is at a reference near-tie: margins 0.08-0.16 logits (BF16 logit error is ~0.1-0.3 at these
  magnitudes). Before it, the engine and the reference agree token for token; `long` (3257-token prompt, 2 prefill
  chunks, QSA sparse regime) agrees for 40 tokens at k=0. Different k change the verify-path numerics slightly
  (L-row GDN/QSA), which moves the first near-tie flip (long: 40 at k=0, 28 at k=1/2).
- MTP acceptance (accepted / drafted, greedy speculative run) vs the reference teacher-forced k=1 top-1 acceptance
  at the same positions: k=1 pooled 77/89 = 0.87 vs 0.85 (sky 0.77 vs 0.72, story 0.70 vs 0.64, code 1.0 vs 0.95,
  long 1.0 vs 0.97); the reference's 60-token sky run gave 0.71 (logs/mtp_acceptance.json). k=2: 98/140 = 0.70 per
  draft token, 2.4 tokens per verify step.
- Consistency checks: `debug_split.py` (identical prompts in all 4 groups -> identical streams in every layer;
  4-layer slice per-layer errors vs the truncated reference for all_gather, all_to_all and sequence-parallel
  layouts: 6e-3 .. 1e-2, like the step-3 slice).

## Decode step time per granularity (`decode_bench.py`, `logs/engine/full_decode_bench.jsonl`)

32 ranks, split DP, all_gather MoE, k=0, context bucket 4096, quiet host (no other device user; load average 13-39
from this job's own 32 processes). B = requests per DP group (rows = 4B). Device = rank-0 NRT busy time per step (sum
of its NEFF executions), span = first start .. last end. `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` (see below).

| gran | B/group | rows | regions (coll) | wall p50 | wall p10 | host launch | wait | device | span | load |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| layer | 1 | 4 | 62 (50) | 91.3 | 82.5 | 85.7 | 4.1 | 74.6 | 92.0 | 36 |
| layer | 4 | 16 | 62 (50) | 88.9 | 79.1 | 82.2 | 4.3 | 80.1 | 92.3 | 39 |
| layer | 16 | 64 | 62 (50) | 97.5 | 82.3 | 87.7 | 4.7 | 86.4 | 101.1 | 37 |
| block | 1 | 4 | 13 (13) | 74.5 | 67.9 | 47.8 | 26.0 | 61.6 | 61.8 | 27 |
| block | 4 | 16 | 13 (13) | 84.8 | 72.6 | 46.5 | 40.1 | 67.8 | 78.4 | 14 |
| block | 16 | 64 | 13 (13) | 77.9 | 71.0 | 39.3 | 34.9 | 71.0 | 72.7 | 13 |
| mixer | 1 | 4 | 111 (99) | 117.9 | 101.2 | 111.0 | 4.2 | 91.5 | 125.2 | 20 |
| mixer | 4 | 16 | 111 (99) | 125.1 | 95.4 | 118.1 | 4.0 | 84.7 | 108.7 | 18 |
| mixer | 16 | 64 | 111 (99) | 119.8 | 100.1 | 114.4 | 3.2 | 85.2 | 98.2 | 29 |
| op | 1 | 4 | 457 (149) | 252.6 | 159.2 | 249.5 | 0.5 | 130.6 | 248.2 | 27 |
| op | 4 | 16 | 457 (149) | 306.9 | 182.8 | 303.4 | 0.7 | 163.5 | 353.7 | 21 |
| op | 16 | 64 | 457 (149) | 269.5 | 182.4 | 265.2 | 0.5 | 165.6 | 230.6 | 19 |

(ms; measured before the head gather got its own region, i.e. 62/13 regions instead of 63/14.)

Layout variants and k=1 (same tool, layer granularity unless noted; load average 50-70 because a serving run used
cores 32-63 at the same time):

| variant | B/group | regions (coll) | wall p50 | wall p10 | device |
| --- | --- | --- | --- | --- | --- |
| moe_dispatch all_to_all, k=0 | 1 / 4 / 16 | 63 (50) | 99.9 / 100.6 / 111.3 | 92.0 / 90.4 / 104.6 | 84.9 / 95.6 / 99.1 |
| tp_collective reduce_scatter_all_gather, k=0 | 1 / 4 / 16 | 64 (63) | 101.9 / 94.8 / 129.5 | 92.8 / 79.9 / 116.7 | 81.2 / 78.5 / 116.0 |
| k=1 (verify L=2 + MTP catch-up) | 1 / 4 / 16 | 63 (50) + 4 (3) | 112.7 / 110.3 / 130.3 | 108.3 / 101.0 / 122.0 | 84.5 / 98.2 / 110.1 |
| block, k=1 | 1 / 4 / 16 | 14 (14) + 2 | 69.7 / 70.0 / 96.1 | 64.7 / 64.9 / 95.2 | 57.4 / 59.5 / 89.3 |

Prefill step (idle-group chunks, i.e. the full shape cost; `decode_bench.py --phase prefill`, C = 2048, k=0):

| gran | T per group | gathered MoE rows / rank | wall p50 | device | GDN layer region | QSA front | QSA back + MoE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| layer | 128 | 512 | 217 | 199 | 3.85 | 0.65 | 3.49 |
| layer | 512 | 2048 | 823 | 812 | 16.6 | 1.77 | 15.3 |
| layer | 2048 | 8192 | 2907 | 2896 | 59.7 | 6.7 | 53.8 |
| block | 128 / 512 / 2048 | | 181 / 786 / 2925 | 179 / 782 / 2917 | | | |

Prefill is device-bound and dominated by the per-layer MoE on the 4 groups' gathered rows (the GDN and QSA mixers
are a few ms; lane: `moe_block` ep16 T=8192 = 73 ms). Granularity does not matter at prefill. An idle DP group still
pays the full shape (SPMD), so a prefill step costs the same whether one or four groups have a chunk. (Round 10: the
shape is still paid, but idle groups' rows no longer get routed-expert work in the world MoE; see Steps.)

What the numbers say:
1. **With the NRT execution barrier off, decode is device-bound at layer and block granularity.** "host launch" is
   the time the host spends inside the launches; at layer/block it equals the device time because the host blocks
   on the NRT queue (and on the every-24-launches wait), not because launching is slow. The per-region host
   dispatch cost is visible only where the host is the bottleneck: op granularity, 457 regions in 250-300 ms =
   0.55-0.65 ms per region including Python input assembly, of which the NRT launch itself is 0.10-0.15 ms for
   plain and collective NEFFs alike (`logs/engine/probe_groups_nobarrier.jsonl`: plain 0.09-0.18, TP all-reduce
   0.10-0.21, world all-reduce 0.10-0.25 ms dispatch; 0.24-0.36 ms pipelined).
2. **Step overhead (wall - device) is 10-17 ms at layer, 7-13 ms at block** (input H2D, next-id readback, the world
   gather of the ids, Python step logic); the simulator's step_overhead_ms 4.0 and launch_coll_ms 1.25 came from
   the barrier-on slice on a loaded host and do not apply to this engine.
3. **Device time is ~linear in the number of regions at fixed work**: op 131-166 ms (149 collective NEFFs: each
   in-step collective also absorbs launch skew), mixer 85-92, layer 75-86, block 62-71 ms. Fusing 4 layers per
   region saves ~20% device time over layer granularity at decode.
4. Batch barely matters at decode (4 -> 64 rows: +8-16%): the step is weight / launch bound (MoE nki_tkg_all on
   16 local experts, GDN state traffic, per-layer collectives).
5. MTP k=1 adds ~15-25 ms per decode step (L=2 verify rows + the 4-region MTP catch-up); k=2 adds one more
   single-row MTP pass (serving: decode step p50 100 / 128 / 171 ms at k = 0 / 1 / 2).
6. Per-region device time at layer granularity, B=1: GDN layer region (HC mixes + GDN + all-reduce + MoE with world
   all-gather / reduce-scatter / TP all-gather) 1.27-1.31 ms x 35, PLE + GDN layer 1.2-2.2 ms, QSA front 0.41-0.48
   ms x 12, QSA back + MoE 1.2-1.4 ms x 12, final 0.6 ms.

## Serving (`serve.py`, `logs/engine/serve_<name>.jsonl`)

Scheduler (replicated on every rank; rank 0's clock decides arrivals and is broadcast once per step):
- FIFO waiting queue; a request is admitted to the least-loaded DP group that has a free slot group (k+1 slots),
  fewer than `max_num_seqs` (16) running requests and enough free KV blocks for prompt + max output + k+1
  (reserved at admission: no preemption is ever needed);
- each step, per group: all running requests past their prompt decode (L = k+1 rows each); then the oldest request
  still in prefill gets one chunk of min(remaining prompt, `max_batch_tokens` - decode rows, largest prefill bucket)
  tokens (skipped below `min_chunk` = 64);
- an engine step = [decode forward (+ MTP catch-up / drafts)] then [prefill forward (+ MTP prefill)], either may be
  absent; the decode and prefill forwards are separate compiled programs (no fused mixed batch);
- outputs ignore EOS (exact output lengths); prompts are random token ids (seeded); arrival times are absolute
  seconds from the run start (no rate scaling).

Timeline rows (one file per run):
- `header`: layout and knobs with the simulator's names (`attn_dp, attn_tp, gdn_tp, moe_ep, moe_tp,
  region_granularity, prefill_buckets, decode_buckets, context_buckets, max_batch_tokens, draft_tokens,
  tp_collective, moe_dispatch, ple_table_shards`), impls, pool sizes, workload, per-rank memory, host load;
- `step` (one per engine step): `kind` (decode / prefill / mixed), per-group `decode_reqs` and `prefill_tokens`,
  padded shapes (`decode_B`, `L`, `prefill_T`, `C`), `padded_tokens`, `forwards` (per forward: phase, regions,
  collective regions, host launch ms, wait ms, wall ms), `wall_ms`, `sched_ms`, `launches`, and `device_ms` /
  `device_span_ms` for the steps of the profiled window (rank-0 NRT system profile, executions attributed by launch
  count);
- `request` (one per request): arrival, admit, first token, finish (s), prompt / output length, TTFT, TPOT, ITLs;
- `summary`: throughput, TTFT / TPOT / ITL percentiles, step mix, MTP acceptance.

| run | attn_dp x tp, ep | gran | k | reqs | in/out | arrival | dur s | out tok/s | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50/p99 ms | accept | steps (dec/pre/mix) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w64_2048_512_layer_k0 | 4x8, 32 | layer | 0 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 169.3 | 193.6 | 61971/107629 | 211.1/293.5 | 101.0/3618.0 | - | 511/1/31 |
| w64_2048_512_layer_k1 | 4x8, 32 | layer | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 183.4 | 178.7 | 65186/112633 | 191.3/274.3 | 121.6/3757.4 | 0.65 | 477/1/31 |
| w64_2048_512_layer_k2 | 4x8, 32 | layer | 2 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 192.5 | 170.2 | 65251/113268 | 185.9/270.5 | 0.0/3799.0 | 0.56 | 451/1/31 |
| w64_2048_512_block_k1 | 4x8, 32 | block | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 161.6 | 202.7 | 62736/109639 | 167.4/256.3 | 100.2/3710.1 | 0.69 | 449/1/31 |
| w64_2048_512_layer_rsag_k1 | 4x8, 32 | layer | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 157.6 | 207.9 | 58898/102307 | 163.3/250.6 | 118.6/3440.2 | 0.68 | 398/1/31 |
| w64_2048_512_layer_a2a_k1 | 4x8, 32 | layer | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 197.9 | 165.6 | 77917/136562 | 216.9/324.5 | 139.9/4610.3 | 0.72 | 364/1/31 |
| w64_2048_512_layer_k0_chunk512 | 4x8, 32 | layer | 0 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 135.3 | 242.1 | 44992/74463 | 173.7/225.5 | 100.2/1075.3 | - | 511/4/76 |
| w64_2048_512_layer_k1_chunk512 | 4x8, 32 | layer | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 141.9 | 230.9 | 45392/76528 | 148.8/202.5 | 120.2/1134.7 | 0.69 | 424/4/76 |
| w64_2048_512_layer_rsag_k1_chunk512 | 4x8, 32 | layer | 1 | 64 | fixed:2048/fixed:512 | fixed:0.05 | 126.4 | 259.3 | 41984/69001 | 130.3/182.4 | 114.7/1009.4 | 0.69 | 416/4/76 |
| poisson1_512_256_layer_k0 | 4x8, 32 | layer | 0 | 64 | lognormal:512:0.6:2000/uniform:64:256 | poisson:1.0 | 106.6 | 98.6 | 5444/8863 | 349.2/557.4 | 104.6/3105.2 | - | 260/1/26 |
| poisson1_512_256_layer_k1 | 4x8, 32 | layer | 1 | 64 | lognormal:512:0.6:2000/uniform:64:256 | poisson:1.0 | 100.3 | 104.9 | 4890/6869 | 312.2/525.8 | 119.7/3229.6 | 0.67 | 203/1/24 |
| poisson1_512_256_layer_k0_chunk512 | 4x8, 32 | layer | 0 | 64 | lognormal:512:0.6:2000/uniform:64:256 | poisson:1.0 | 95.5 | 110.1 | 2093/4553 | 260.0/314.5 | 99.9/982.4 | - | 386/2/56 |
| poisson025_512_256_layer_k0 | 4x8, 32 | layer | 0 | 32 | lognormal:512:0.6:2000/uniform:64:256 | poisson:0.25 | 146.0 | 38.8 | 3135/6453 | 163.6/234.2 | 109.9/3096.6 | - | 809/1/26 |
| poisson025_512_256_layer_k1 | 4x8, 32 | layer | 1 | 32 | lognormal:512:0.6:2000/uniform:64:256 | poisson:0.25 | 135.3 | 41.9 | 3082/5556 | 102.8/129.3 | 92.4/980.9 | 0.68 | 656/2/26 |


Knobs per run (header rows):

| run | knobs | host load at start |
|---|---|---|
| w64_2048_512_layer_k0 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 0 | 36 |
| w64_2048_512_layer_k1 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 37 |
| w64_2048_512_layer_k2 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 2 | 57 |
| w64_2048_512_block_k1 | attn_dp 4, attn_tp 8, moe_ep 32, block, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 11 |
| w64_2048_512_layer_rsag_k1 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective reduce_scatter_all_gather, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 65 |
| w64_2048_512_layer_a2a_k1 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_to_all, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 18 |
| w64_2048_512_layer_k0_chunk512 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 512, prefill_buckets [128, 512], draft_tokens 0 | 61 |
| w64_2048_512_layer_k1_chunk512 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 512, prefill_buckets [128, 512], draft_tokens 1 | 52 |
| w64_2048_512_layer_rsag_k1_chunk512 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective reduce_scatter_all_gather, moe_dispatch all_gather, max_batch_tokens 512, prefill_buckets [128, 512], draft_tokens 1 | 21 |
| poisson1_512_256_layer_k0 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 0 | 53 |
| poisson1_512_256_layer_k1 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 43 |
| poisson1_512_256_layer_k0_chunk512 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 512, prefill_buckets [128, 512], draft_tokens 0 | 17 |
| poisson025_512_256_layer_k0 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 0 | 60 |
| poisson025_512_256_layer_k1 | attn_dp 4, attn_tp 8, moe_ep 32, layer, tp_collective all_reduce, moe_dispatch all_gather, max_batch_tokens 2048, prefill_buckets [128, 512, 2048], draft_tokens 1 | 41 |

Two data-parallel replicas (cores 0-31 + 32-63, requests split by rid parity, common start instant; `summarize_serve.py --merge`):

| run | reqs | dur s | out tok/s | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50/p99 ms |
|---|---|---|---|---|---|---|
| w64_2048_512_layer_k1_2rep (2 x 32 cores) | 64 | 111.5 | 294.0 | 33614/54822 | 115.9/160.8 | 107.5/3711.8 |
| w64_2048_512_layer_rsag_k2_chunk512_2rep (2 x 32 cores) | 64 | 85.8 | 381.8 | 23131/35753 | 92.4/111.5 | 0.0/989.5 |


What the serving runs say (all on one 32-core engine unless marked 2 x 32):
- **W64 (the simulator's first trace: 64 requests, 2048 in / 512 out, 50 ms apart)** is a burst: all requests
  arrive within 3.2 s, so TTFT is the prefill backlog (64 x 2048 tokens; each prefill step serves one chunk per DP
  group). With 2048-token chunks a prefill step is ~3.6 s (device-bound, MoE on 4 x 2048 gathered rows), which
  also stalls decode (ITL p99 3.6 s) and inflates TPOT to ~2x the pure decode step.
- **Chunk size (`max_batch_tokens` 512)** is the largest single win here: 4 x 512-token steps of ~0.95 s let decode
  progress between chunks: W64 k=0 169 -> 135 s, TPOT p50 211 -> 174 ms, TTFT p50 62 -> 45 s, ITL p99 3.6 -> 1.1 s;
  Poisson 1 req/s: TTFT p50 5.4 -> 2.1 s, TPOT 349 -> 260 ms.
- **MTP**: acceptance on these random-token prompts is 0.65-0.69 at k=1 (0.87 on the chat prompts of the
  correctness test) and 0.56 per draft at k=2. k=1 cuts TPOT ~10% (more at chunk 512: 174 -> 149 ms) but adds
  ~28 ms per decode step and the MTP prefill per chunk, so W64 duration grows (169 -> 183 s at chunk 2048). k=2
  adds another draft forward (decode step 171 ms) and does not pay off at this acceptance.
- **Granularity block vs layer** (k=1): decode step 101 vs 128 ms, TPOT 167 vs 191 ms, duration 162 vs 183 s
  (prefill is the same: compute-bound).
- **tp_collective reduce_scatter_all_gather** (k=1): TPOT 163 vs 191 ms, duration 158 vs 183 s; with chunk 512
  it is the best single-engine run: 126 s, 259 out tok/s, TPOT p50 130 ms, TTFT p50 42 s (baseline layer k=0 chunk
  2048: 169 s, 194 tok/s, 211 ms, 62 s -> 1.34x throughput, 1.6x TPOT).
- **moe_dispatch all_to_all** (exact capacity) is slower (198 s, TPOT 217 ms): it computes the same 4N rows per
  rank as all_gather and adds the routing / packing work; it only pays with a capacity factor, which drops tokens.
- Step-time decomposition for the simulator: every decode step row carries per-forward host launch / wait ms; in
  the profiled windows (steps 250-290 of W64, 100-140 of Poisson) device busy / step wall = 83.5 / 100 ms (k=0),
  119 / 131 ms (k=1, B=16): decode is device-bound, the remaining 10-17 ms per step are host step overhead (input
  copies, id readback, scheduling ~1 ms). Mixed / prefill steps are device-bound (launch ms ~ device time because
  the host waits on the NRT queue).
- `serve_poisson025_512_256_layer_k0.log` was overwritten by an aborted duplicate start; its jsonl is complete.
  `serve_w64_2048_512_layer_a2a_k1_ncc_irac901.log` is the first a2a attempt (compiler error, see notes.md).
  `*_before_fixes.jsonl` are the first W64 runs before the head-gather / reset fixes (timing equivalent).
- **Two 32-core replicas (16 chips)**, requests split by rid parity, both started on the same instant: layer k=1
  chunk 2048: 111 s, 294 out tok/s, TPOT p50 116 ms, TTFT p50 34 s (1.65x the single-engine k=1 run);
  layer + reduce_scatter_all_gather + k=2 + chunk 512: 86 s, 382 out tok/s, TPOT p50 92 ms, TTFT p50 23 s, i.e.
  **1.97x the throughput and 2.3x lower TPOT than the 8-chip baseline** (layer, all_reduce, all_gather, k=0,
  chunk 2048: 169 s, 194 tok/s, 211 ms). The simulator's predicted gain for its best configs (layer, RS/AG,
  all-to-all, EP32, 2 replicas, k=2-3) was 2.0-3.5x; the measured ranking agrees on RS/AG, 2 replicas, layer/block
  and MTP, but not on all-to-all (slower here with exact capacity), and the chunk size (not in the predicted set)
  matters as much as RS/AG.


## NRT / runtime findings that shape the numbers (also in notes.md)

- **Execution barrier.** NRT runs a cross-rank barrier before every collective-bearing execution; at 32 ranks it
  costs 2.3-3.5 ms of blocking host time per launch (1.0 ms at 8 ranks), i.e. the "~1 ms collective launch" of the
  step-3 calibration. `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` (launcher default; `FLASHNEXT_EXEC_BARRIER=1`
  restores it) cuts the dispatch to 0.10-0.15 ms with identical results. The device then absorbs cross-rank launch
  skew inside the collectives. Ranks that reach a collective first wait for the others, so first-call tracing /
  compiling skew must stay below NEURON_RT_EXEC_TIMEOUT (launcher: 900 s; NRT default 30 s killed runs).
- **Head gather in its own region.** With four TP groups gathering the lm_head (value, index) pairs concurrently
  inside the head region, the combine intermittently used a stale pair and emitted the runner-up token (identical
  hidden states across runs, different ids; ~1 request in 8, reproducible run to run). With the gather + combine +
  world id gather in a separate region (one extra launch per forward) 24/24 requests in 3 repeated runs were exact
  (`logs/engine/full_test_dbg*.log`, `full_correctness_dbg.jsonl`; before: `full_correctness_rep_before_h2d_fix.jsonl`).
- Waits added on the way (cheap, kept): the slot-reset launch is waited on; CPU sources of host->device input copies
  stay referenced until the next step (`Engine._h2d`).
- Compile cache: persistent only with `NEURON_LIBTORCH_CACHE_ROOT` (+ a shared `/var/tmp/nki-intermediate-cache`),
  both set by `scripts/slice_run.sh`. Compile times at layer granularity: decode shapes 0.5-1 min, prefill T=2048
  ~5 min (with MTP); block granularity prefill T=2048 ~9 min per shape. `precompile.py --mode compile_only` (native
  precompile, parallel) worked for every shape here.

## Open issues

- Prefill is MoE-bound: the gathered T = 4 x 2048 = 8192 rows go through `nki_cte` on 16 local experts per rank
  (~3.4 s device per 4 x 2048-token prefill step at layer granularity). The capacity-based `nki_cte_cf2` or a smaller
  prefill chunk under load would trade TTFT vs TPOT; not tuned.
- `moe_dispatch="all_to_all"` uses the exact capacity (S rows per destination): it moves the router to the token
  owner and halves the MoE collectives' launch count, but computes the same 4N rows per rank as all_gather. A
  capacity factor (`moe_a2a_cf`, e.g. 2) drops tokens with real routing skew (seen at S=16) and is off by default.
- Sequence parallel (`reduce_scatter_all_gather`) applies only when rows % 8 == 0 (prefill; decode B*L >= 8);
  the PLE layer and the head gather the full chunk. With one TP group (world == tp, AGENTX_2CHIP's TP8 x DP1) it
  applies to the target prefill only, without MTP (`program.seq_parallel`): each rank mixes T / 8 rows instead of
  all T, decode keeps the replicated all-reduce path. Numerics (bench_prefill_2chip on trn2, 8 layers): with
  hc_mix "nki_fused" the sequence-parallel prefill is bit-identical to the replicated one (T = 512 and 2,048).
  With hc_mix "torch" the HC mix compiled for T / 8 rows rounds ~1.5% of its outputs differently (rel 7e-4, the
  first stage that differs; reduce-scatter + all-gather itself is bit-identical to the all-reduce). On the real
  checkpoint's layers 0-7 that leaves final-logit argmax agreement 0.94-0.98 and top-5 overlap 0.95, against 0.98
  and 0.97 for a different chunking of the replicated program.
- Decode and prefill are separate forwards per engine step (two programs); a fused mixed batch would share the MoE
  weight streaming between them.
- One prefill chunk per DP group per step.
- Compile-on-first-call skew between ranks is the main fragility without the NRT barrier; warm every shape first
  (`serve.py` warm-up, `precompile.py`).


## Step 3: the 4-layer slice (8 ranks, cores 0-7)

A 4-layer slice of Qwen3.8-Flash-Next (BF16) runs as an engine on 8 logical cores (2 Trainium2 chips, cores 0-7):
layers 0-3 = GDN, GDN + PLE, GDN, QSA, plus the embedding, the HC mixers and combines, MoE with the shared expert,
the final HC mixer, and lm_head with a greedy argmax. Layers 4..47 are missing, so the output ids are not
meaningful text. Correctness is checked layer by layer against the CPU reference truncated to the same 4 layers.

| file | role |
| --- | --- |
| `config.py` | `EngineConfig`: layout (tp, ep), buckets (prefill T, decode B, context), pool sizes, `granularity`, `impls` (per-op implementation choice) |
| `weights.py` | per-rank loading: reference loaders, then the ops' `shard_*` functions, then the device |
| `state.py` | pools and per-request state (GDN slots, QSA paged KV + indexer cache, PLE conv state, n-gram context) |
| `program.py` | the step as a flat stage list; grouping into compiled regions per granularity; in-graph collectives |
| `engine.py` | `Engine`: `new_request`, `prefill` (chunked, bucketed), `decode` (batch bucketed), trace, synthetic shapes |
| `launch.py` | SPMD launcher (one process per core, gloo world), CPU barrier |
| `oracle.py` | truncated CPU reference (`FlashNextReference(layers=[0,1,2,3])`), run once per text and saved |
| `test_slice.py` | correctness scenarios, writing `logs/engine/slice_correctness.jsonl` |
| `calib.py`, `profile.py`, `summarize.py` | calibration, writing `logs/bench/engine_slice.jsonl`, plus the tables below |

How to run it (the runner names the container `slice-<port>`; after killing tmux, also run
`sudo docker kill slice-<port>`):

```
.cpuenv/bin/python -m flashnext.neuron.engine.oracle                     # CPU, ~10 s -> /scratch/tmp/engine_ref
scripts/slice_run.sh 63510 logs/engine/test.log  python -m flashnext.neuron.engine.test_slice --granularity op,layer --precompile 0
scripts/slice_run.sh 63520 logs/engine/calib.log python -m flashnext.neuron.engine.calib --granularity op,mixer,layer --precompile 0
.cpuenv/bin/python -m flashnext.neuron.engine.summarize [--lane]
```

### Layout

Every rank runs the same program: SPMD, the same sequence of steps, with tensor parallelism over all 8 ranks.

| part | sharding | collective (in-graph) |
| --- | --- | --- |
| embed / lm_head | vocab rows / 8 (`shard_head_weights`) | embed: all-reduce [N,2560]; lm_head: local argmax, then all-gather (value, idx) and `argmax_combine` |
| GDN (L0-2) | heads / 8 (2 K and 6 V heads per rank) | all-reduce of the out_proj partial |
| QSA (L3) | 3 Q heads per rank, 1 KV head per rank (4x replicated), indexer replicated | all-reduce of the o_proj partial |
| MoE | EP 8 (64 experts per rank), shared expert intermediate split 640/8 (`shared="split"`) | all-reduce (tokens are replicated) |
| PLE (L1) | n-gram table rows / 8 (16 checkpoint shards, 12.8 GB per rank), the rest replicated | all-reduce of the gathered embedding |
| HC | replicated (13 MB per module); every rank mixes and combines all tokens | none |

- Per rank this is 11 all-reduces and 1 all-gather per step.
- Weights take about 16 GB per rank, plus the pools.
- MoE EP 8 is used instead of EPxTP: in `moe.md`, ep8x1 beats 4x2 at every T ≥ 16 (up to 1.7x at T ≥ 512).
  4x2 is faster at T ≤ 8 (0.17 vs 0.23 ms at T=1), so small-batch decode could prefer EP4xTP2 (open issue).

State lives in device pools, aliased into the regions and mutated in place:
- GDN conv/ssm pools: `[slots, ...]` per layer.
- PLE conv pool: `[slots, 9, 10240]`, token-major.
- QSA paged pools `k`/`v`/`raw`/`comp`: blocks of 32 tokens.

Slot 0 is the scratch slot for padded decode rows, and block 0 is the NULL block. A request owns one slot index
across all its layers, plus a block list. Its n-gram context (the last 2 tokens, EOS-padded) lives on the host.
`new_request` zeroes its slot with a small compiled region.

**Static shapes.**
- Prefill is one request chunk of T in `prefill_buckets`. Tokens at or past `n_valid` are padding:
  - GDN masks g and beta.
  - PLE takes its conv state at `n_valid` (via `gdn._gather_rows`).
  - QSA writes padding tokens to the NULL block.
  - lm_head reads row `n_valid-1`.
- Decode is B requests in `decode_buckets`.
- The context bucket C is the smallest one that is at least the largest real chunk end `start+n` over the busy
  groups (prefill; round 11, formerly `start+T`; an explicit `C` still wins) or `max(pos)+1` (decode). It sets the
  QSA block-table width and the prefill attention impl (`qsa.prefill_attn_auto`, frozen round-7 policy): nki CTE
  when C ≤ 2048, torch_dense (masked dense) up to 8192, torch_sparse above. Padding rows of a chunk may lie past
  C: their writes go to the NULL block, gathers clamp, and their outputs are never read (see Steps).

**Implementation per op** (`EngineConfig.impls`, defaults are the lane measured-best):
- `gdn_prefill=nki`, `gdn_decode=torch`. The decode region uses `decode_region_policy` for the pool gather and
  the fusion barriers.
- QSA always runs as two regions (`QSAMixer2`), with `qsa_select=nki` and `qsa_scores=torch`. Prefill attention
  is `auto`; decode attention is `torch_sparse`.
- MoE `torch_topk_first / auto / torch`.
- `hc_mix=torch`, `lm_head_argmax=torch`.
- The 2-chip AgentX replica (TP8) runs `config.AGENTX_2CHIP_IMPLS`: these defaults with `gdn_decode=nki_fused2`
  (1.46x on the GDN decode mixer at B 16, `ops/gdn.md` "2-chip TP8") and `hc_mix=nki_fused` (the HC combine+mix
  1.23x at 16 rows, `ops/hyperconnection.md` "2-chip TP8"); the service profile `AGENTX_2CHIP` passes them in its
  `engine_kwargs`.

**Region granularity** (`EngineConfig.granularity`; one stage list, different cut points; `program.py`):

| granularity | regions per step | regions holding a collective | boundaries |
| --- | --- | --- | --- |
| `op` | 43 | 11 (each collective is its own region) | every op and every collective |
| `mixer` | 12 | 11 | [embed+AR+expand], [PLE ids+gather+AR+post], per block [hc_mix + mixer + AR + combine] and [hc_mix + MoE + AR + combine], [final mix + lm_head + AG + combine]; QSA front / back split |
| `layer` | 7 | 6 | [embed], one region per GDN layer (L1 includes PLE), QSA layer = [hc_mix + front] and [back + AR + combine + MoE block], [final head] |

The known cliffs are respected:
- QSA is always front | back: in-graph gather penalty, `qsa.md`.
- The GDN regions keep the ops' pool-access policy: `fusion_barrier` and `pool_gather_nki` inside
  `gdn_prefill` and `gdn_decode`.
- The `layer` regions compiled in 1-3 minutes each; no compile cliffs were seen at T ≤ 2048.

### Correctness (`logs/engine/slice_correctness.jsonl`)

All runs are teacher forced: every decode input is the reference text's next token. The checks are the relative
L2 error of the HC streams after each layer and of the full-vocab logits (gathered from the 8 vocab shards)
against the fp32 CPU reference truncated to layers 0-3, plus greedy-id agreement.

| scenario | granularity | rows | layer streams L0 / L1 / L2 / L3 (median; max) | logits median (max) | greedy ids equal |
| --- | --- | --- | --- | --- | --- |
| single: prefill 280 tokens (bucket 512) | op | 1 | 6.5e-3 / 7.8e-3 / 8.6e-3 / 1.07e-2 | 6.9e-3 | 100% |
| single: 16 decode steps (B=1) | op | 16 | 4.1e-3 / 5.5e-3 / 5.4e-3 / 6.2e-3 (2.2e-2) | 7.7e-3 (2.1e-2) | 100% |
| chunked: 128+128+24 prefill, then 4 decode steps | op | 7 | ≤ 1.0e-2 | ≤ 1.3e-2 | 100% |
| mixed: 3 requests (280/105/41 prompt tokens) x 8 steps in bucket 4 | op | 24 | 4.1e-3 / 5.0e-3 / 5.6e-3 / 6.1e-3 (2.2e-2) | 8.4e-3 (4.2e-2) | 100% |
| single prefill | layer | 1 | 5.8e-3 / 7.0e-3 / 7.5e-3 / 9.6e-3 | 1.0e-2 | 100% |
| single decode | layer | 16 | 3.4e-3 / 4.0e-3 / 4.1e-3 / 4.6e-3 (2.7e-2) | 7.2e-3 (2.1e-2) | 100% |
| chunked | layer | 7 | ≤ 1.6e-2 | ≤ 1.7e-2 | 100% |
| mixed | layer | 24 | 3.4e-3 / 4.0e-3 / 4.3e-3 / 5.2e-3 (3.5e-2) | 7.6e-3 (4.8e-2) | 100% |

- The errors stay at the BF16 level and do not grow across layers.
- The rare single-row maxima (2-5e-2) are consistent with the MoE router flipping a near-tie 10th expert
  (`moe.md`: block error 1.1e-2 for the same reason).
- After the `qsa.cache_write` fix below, the results are bit-identical, on cores 8-15 as well
  (`logs/engine/test2.log`).

### Calibration (`logs/bench/engine_slice.jsonl`; tables: `logs/engine/calib_summary.md`)

Each row is one (granularity, phase, tokens/batch, context) with:
- `step_device_ms`: the device busy time per step, as the sum of all NEFF executions of the step. Executions
  are attributed to regions by launch order (`profile.py`), because the same NEFF is shared by layers.
- `step_span_ms`: device time from the first start to the last end.
- `step_wall_ms`: the median wall time over 20 steps, with the samples, the p90 and the per-rank values.
- `per_region` device ms, `host_dispatch_ms` per region, and `n_regions`.
- `sum_of_isolated_ops_ms`: every op-granularity region run alone, 5 synced calls each. This is how the lane
  benches time an L1 row.
- `collective_device_ms`: the isolated all-reduce and all-gather regions.
- `collective_device_ms_step`: the same collectives inside the op-granularity step.

The grid:
- prefill T ∈ {128, 512, 2048} from position 0, plus T=512 after a 7680-token prior (context 8192);
- decode B ∈ {1, 8, 32, 64} at context buckets 4096 and 32768.

Device numbers are from rank 0. The other ranks' step device time is within 4% (median) and at most 28% of rank 0's.

Cross-check against the lane benchmarks (`summarize.py --lane`, `logs/engine/calib_lane_check.md`):
- The isolated `gdn_prefill`, `gdn_decode` and `moe_block` rows reproduce the lane rows at the same per-rank
  shape within 0-9%.
- The QSA mixer2 pair (front + back) is 1.8-2.6x the lane `qsa_mixer2` rows, because those lane rows are
  wrong, not the engine. `runtime.device_exec_ms` groups executions by `model_name`, which is None for every
  NEFF on the lite route, so a two-NEFF row reports the median over the front and back executions instead of
  their sum (also found by the sim agent; progress.md). The engine's `profile.py` attributes executions by
  launch order. Before the pool fix below, the engine front also paid a whole-pool copy (engine pools: 4096
  blocks; lane pools: B·C/32+1 blocks).

#### Step vs sum of isolated ops

The ratio is step / Σ isolated ops; median [min, max] over the grid.

| granularity | phase | regions (coll) | device / iso | wall / iso | wall p10 / device |
| --- | --- | --- | --- | --- | --- |
| op | prefill | 43 (11) | 1.04 [1.01, 1.18] | 1.37 [1.06, 2.47] | 1.04-1.6 |
| op | decode | 43 (11) | 1.12 [1.07, 1.20] | 2.64 [1.67, 4.42] | 1.2-3.8 |
| mixer | prefill | 12 (11) | 0.97 [0.92, 1.04] | 1.17 [1.06, 2.49] | 1.02-2.2 |
| mixer | decode | 12 (11) | 0.93 [0.90, 0.99] | 2.13 [1.74, 3.50] | 1.4-3.4 |
| layer | prefill | 7 (6) | 0.90 [0.82, 0.94] | 1.09 [0.97, 1.43] | 1.03-1.4 |
| layer | decode | 7 (6) | 0.87 [0.72, 0.90] | 1.76 [1.13, 2.12] | 1.3-2.5 |

Selected rows (ms):

| granularity | shape | Σ iso ops | step device | device span | wall p10 / median |
| --- | --- | --- | --- | --- | --- |
| op | decode B=1, 4k | 5.46 | 6.09 | 26.3 | 22.9 / 24.1 |
| mixer | decode B=1, 4k | 5.46 | 5.14 | 17.6 | 9.0 / 12.3 |
| layer | decode B=1, 4k | 5.46 | 3.98 | 9.5 | 9.2 / 11.6 |
| op | decode B=64, 32k | 21.8 | 23.4 | 39.5 | 39.3 / 40.2 |
| layer | decode B=64, 32k | 21.8 | 19.6 | 30.1 | 25.8 / 34.0 |
| op | prefill T=512 | 55.3 | 58.2 | 78.2 | 72.3 / 79.6 |
| layer | prefill T=512 | 55.3 | 49.6 | 59.2 | 59.1 / 60.7 |
| op | prefill T=2048 | 182.1 | 184.7 | 192.9 | 192.5 / 193.1 |
| layer | prefill T=2048 | 182.1 | 170.8 | 174.0 | 176.2 / 176.5 |

What the numbers say:
1. **Device side: composing isolated L1 rows is accurate within about ±10%, with a per-granularity factor.**
   - **op**: in-step collectives cost more than isolated ones (2.7-6.2 ms vs 1.6-4.5 ms per step, i.e. 12
     collective regions). The in-step device time of an all-reduce includes waiting for the slowest rank's launch.
   - **mixer** and **layer**: fused regions are cheaper than the sum of their ops (0.93 and 0.87-0.90). Each
     removed region boundary saves its fixed per-NEFF device overhead (about 30-40 µs per boundary at decode),
     and the in-graph collectives are cheaper than standalone collective NEFFs.
2. **Host side: the launch of a collective-bearing NEFF is the dominant overhead.**
   - A probe (`scripts/probe_launch_cc.py`, `logs/engine/probe_launch_cc.jsonl`) measured the dispatch of a
     region with one all-reduce at 1.0 ms (N=1) to 1.5 ms (N=512) of host time, against 0.075 ms for a plain
     region. Two all-reduces in one region cost no more.
   - The dispatch blocks, so collective regions serialize the host. Decode at small B is host-bound: wall is
     2-4x device, and `layer` is the fastest because it has the fewest collective regions.
   - Wall time is very sensitive to host load from other jobs (load average 10-100 during these runs): for the
     same shape, op decode B=1 measured 9 ms in a quiet smoke run (`logs/engine/calib_smoke.jsonl`) and 23-26 ms
     later.
   - The wall samples are therefore wide; `step_wall_samples` keeps them, and p10 is the less noisy statistic.
3. Device span exceeds device busy by up to 4x at op-granularity decode. These are the gaps where the device
   waits for the host, i.e. the launch cost seen from the device.

#### Composition rule for the simulator (fitted on this grid, `summarize.py`)

```
step_device = f_g * Σ_ops L1_device(op)            f_op = 1.10, f_mixer = 0.94, f_layer = 0.88  (residual ±10%)
step_wall   = Σ_regions max(f_g * Σ_{ops in r} L1_device(op), L_r) + c0
              L_r = L_coll ≈ 0.9 (p10) .. 1.25 (median) ms  if region r holds a collective
                    L_plain ≈ 0.05 .. 0.10 ms               otherwise
              c0 ≈ 4 ms per step (input H2D, the next-id readback, collective skew)
```

- **Residual**: the relative wall error has a median of 10% (p10 target) to 12% (median target). The max is
  50-60%, on mixer decode rows whose own samples spread 3x.
- **Additive alternative**: `wall ≈ Σ iso + 0.14·n_plain + 1.75·n_coll − 3.8 ms` has a median error of 11%.
- **Device-side bias**: the fused-region factor f_g is the biggest systematic term. Without it, composing
  isolated op rows over-predicts layer-granularity device time by 10-15%.
- **Recommendation**: compose L1 device rows with f_g, and model launch as a per-region host cost that is
  about 15x larger for collective-bearing regions. Treat it as a serialized host term, max(device, launch)
  per region, not as an additive device term.
- **Caveat**: re-fit L_coll on a quiet host. The intrinsic value appears to be ≤ 0.5 ms; the best mixer decode
  sample is 6.4 ms with 11 collective regions.

### Fixes and engine-side workarounds

These are also recorded in `notes.md`.
- **`ops/qsa.py cache_write`** (op bug, minimal fix, same semantics): `pool.view(-1, ...).index_copy_` made the
  compiled region copy the whole aliased KV pool on every call. The decode front measured 0.35 ms at 129 blocks
  and 1.13 ms at 16384 blocks (`logs/engine/probe_qsa_pool.log`, `scripts/probe_qsa_pool.py`). It is now
  `pool[blk, off] = v`, which does not depend on pool size.
- **PLE at decode**: `ple_ids_gather` fused fails in neuronx-cc at B = 2..64 (`[NCC_ISIS901]` on `_xor`; the PLE
  lane rows show the same failure). The engine inserts `gdn.fusion_barrier` between the hash and the gather.
- **NRT queue**: NRT caps queued executions at 63, which gave "Execution Queue Full" on long prefills.
  `Engine.run_regions` waits every 24 launches.
- **Parallel precompile**: `native_precompile` intermittently fails in 8-rank processes with `posix_spawn
  failed: Bad address`, then poisons the cache key. Use `--precompile 0`; compiling on the first call with the
  cross-process lock works.

### Open issues

- The lane `qsa_mixer2` (and any other multi-NEFF) device rows need re-deriving with per-launch attribution,
  e.g. `engine/profile.py`.
- HC is replicated. Token-sharded HC (reduce-scatter + all-gather, `hyperconnection.py`) is not implemented. For
  prefill it would cut the HC work 8x at no extra collective bytes; at decode B < 8 it is not applicable.
- The wall-clock calibration must be repeated on a quiet host, and the collective launch cost needs
  characterizing against rank count and host load.
- MoE EP uses replicated tokens with an all-reduce; all-to-all dispatch was not tried.
- Prefill attends contexts ≤ 8192 in the grid. Longer contexts (QSA sparse prefill at 32k+) are where the
  `qsa.md` cliffs live and were not exercised here.
